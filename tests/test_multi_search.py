#----------------------------------------------------------------------
# 세 갈래 검색 시험 (arag_adapters/multi_search.py) — 가짜 저장소로 돌린다 (DB · 모델 서버 없이)
# - body_text      : 접두 줄 · 제목 줄 · 표 기호를 빼고 본문 글자만
# - rrf_fuse       : 가중치 RRF 순서 · 점수
# - cross_dedupe   : 출처 다른 같은 본문은 하나만, 같은 출처 · 짧은 글은 그대로
# - MultiSearchStore : 갈래 고르기(벡터 없음 · 방식) · 문서 좁히기 나누기 · 중복 제거 · limit
# - MultiChunkStore  : doc_id 앞머리로 저장소 나누기 · 카드 순서
# - okf_search_config : 기본값 · 설정 · 덮어쓰기
# - Retrieve 블록과 이어 붙여도 중복 없이 나오는지
# - 실행 : .venv/bin/python -m pytest -q tests/test_multi_search.py
#----------------------------------------------------------------------
import asyncio

from arag_adapters import MultiChunkStore, MultiSearchStore, body_text, cross_dedupe, rrf_fuse
from arag_app.pipeline import okf_search_config
from arag_core import ChunkRef
from arag_retrieve import Retrieve, RetrieveConfig, RetrieveInput

#----------------------------------------------------------------------
# 시험용 본문 — OKF 개념과 원본 청크가 같은 표를 다른 접두 · 제목으로 갖는다 (실제 DB 모양 그대로)
#----------------------------------------------------------------------
TABLE_BODY = ("| 구 분 | 내 역 | 휴가(일) | 금액(원) | 기타 |\n|---|---|---|---|---|\n"
              "| 경 사 | 본인 결혼 | 5 | 500,000 | 화환 지급 |\n| 경 사 | 자녀 결혼 | 1 | 300,000 | 화환 지급 |\n"
              "| 경 사 | 부모 회갑 | 1 | 200,000 |  |\n| 경 사 | 부모고희(칠순) | 1 | 300,000 |  |")
OKF_TEXT = "[경조사지원규정(2012-01-01) 2 경조사 지원기준 > 본문]\n# 본문\n\n" + TABLE_BODY
ORIGINAL_TEXT = "[03.경조사지원규정_12.01.01 > 2. 경조사 지원기준]\n# 2. 경조사 지원기준\n\n" + TABLE_BODY
OTHER_TEXT = "[출장비규정 > 제5조 숙박비]\n# 제5조 숙박비\n\n차장의 해외 출장 숙박비는 하루 200달러를 한도로 하며, 부득이하게 넘으면 실비의 80%까지 지급한다."


#----------------------------------------------------------------------
# 시험용 청크 만들기
# -in : chunk_id = 'd_a:1' | 'k_company:…:0', text = 청크 글
# -out: ChunkRef
#----------------------------------------------------------------------
def make_chunk(chunk_id:str, text:str)->ChunkRef:
    doc_id, _, no_text = chunk_id.rpartition(":")
    return ChunkRef(chunk_id=chunk_id, doc_id=doc_id, doc_title="규정", no=int(no_text), section_id=1,
                    path=["제1조"], tokens=100, hash=chunk_id, body_hash=chunk_id, text=text)


#######################################################################################################
# 가짜 저장소들
#######################################################################################################
class FakeModeSearch:

    #------------------------------------------------------------------
    # 방식별로 미리 정한 결과를 돌려주는 가짜 검색 — 불린 기록(calls)을 남긴다
    # -in : hits_by_mode = {"vector": [ChunkRef…], "text": […], "hybrid": […]}
    #------------------------------------------------------------------
    def __init__(self, hits_by_mode:dict, mode:str="hybrid"):
        self.hits_by_mode = hits_by_mode
        self.mode = mode
        self.calls:list = []          # [{"mode", "doc_ids", "limit"}]
        self.closed = False

    async def search(self, query_text, query_vector, groups, *, doc_ids=None, limit=30, mode=None):
        self.calls.append({"mode": mode, "doc_ids": doc_ids, "limit": limit})
        hits = self.hits_by_mode.get(mode, [])
        return [hit.model_copy() for hit in hits[:limit]]

    async def aclose(self):
        self.closed = True


class FakeChunkStore:

    #------------------------------------------------------------------
    # 어느 저장소로 왔는지 이름을 붙여 돌려주는 가짜 청크 저장소
    #------------------------------------------------------------------
    def __init__(self, name:str):
        self.name = name

    async def section_chunks(self, doc_id, section_id):
        return [make_chunk(f'{doc_id}:0', f'[{self.name}]')]

    async def neighbor_chunks(self, doc_id, no, before, after):
        return [make_chunk(f'{doc_id}:{no}', f'[{self.name}]')]

    async def doc_cards(self, doc_ids):
        return [{"doc_id": doc_id, "title": self.name, "card": ""} for doc_id in doc_ids]   # 받은 id 마다 카드

    async def aclose(self):
        pass


class FakeEmbedder:
    model_name = "fake"
    dim = 2

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


#######################################################################################################
# 시험들
#######################################################################################################
#----------------------------------------------------------------------
# body_text — OKF · 원본의 접두 · 제목은 다르지만 본문은 같아야 한다
#----------------------------------------------------------------------
def test_body_text_strips_prefix_and_headings():
    okf_body = body_text(OKF_TEXT)
    original_body = body_text(ORIGINAL_TEXT)
    assert okf_body == original_body
    assert "본인결혼5500,000화환지급" in okf_body       # 공백 · 표 칸막이가 빠진 글자
    assert "경조사지원규정" not in okf_body              # 접두 줄은 빠짐


#----------------------------------------------------------------------
# rrf_fuse — 여러 갈래에서 위에 나온 것이 먼저, 가중치가 크면 그 갈래를 더 믿는다
#----------------------------------------------------------------------
def test_rrf_fuse_order_and_weights():
    a = make_chunk("d_a:1", "가")
    b = make_chunk("d_b:1", "나")
    c = make_chunk("k_company:c:0", "다")

    # 1) 같은 가중치 — a 는 두 갈래 1위, b 는 한 갈래 2위
    fused = rrf_fuse({"vec": [a, b], "txt": [a], "okf": [c]}, weights={"vec": 1.0, "txt": 1.0, "okf": 1.0})
    fused_ids = [hit.chunk_id for hit in fused]
    assert fused_ids[0] == "d_a:1"
    assert abs(fused[0].score - 2 / 61) < 1e-9            # 1/(60+1) × 2 갈래
    assert set(fused_ids) == {"d_a:1", "d_b:1", "k_company:c:0"}

    # 2) okf 가중치를 크게 — c 가 맨 앞
    fused = rrf_fuse({"vec": [a, b], "okf": [c]}, weights={"vec": 1.0, "okf": 3.0})
    assert fused[0].chunk_id == "k_company:c:0"

    # 3) 원래 목록의 score 는 바뀌지 않는다 (사본)
    assert a.score is None


#----------------------------------------------------------------------
# cross_dedupe — 출처 다른 같은 본문은 뒤의 것을 버리고, 같은 출처 · 다른 본문 · 짧은 글은 남긴다
#----------------------------------------------------------------------
def test_cross_dedupe_drops_cross_source_duplicate():
    okf_hit = make_chunk("k_company:regulations/경조사지원규정/지원기준:0", OKF_TEXT)
    original_hit = make_chunk("d_fc28:1", ORIGINAL_TEXT)
    other_hit = make_chunk("d_trip:5", OTHER_TEXT)

    kept, dropped = cross_dedupe([okf_hit, other_hit, original_hit])
    kept_ids = [hit.chunk_id for hit in kept]
    assert kept_ids == [okf_hit.chunk_id, "d_trip:5"]     # 앞의 OKF 개념을 남기고 원본은 버림
    assert dropped[0]["chunk_id"] == "d_fc28:1"
    assert dropped[0]["same_as"] == okf_hit.chunk_id
    assert dropped[0]["overlap"] >= 0.99


def test_cross_dedupe_keeps_same_source_and_short():
    original_a = make_chunk("d_a:1", ORIGINAL_TEXT)
    original_b = make_chunk("d_b:1", ORIGINAL_TEXT)       # 같은 출처(원본)끼리 — body_hash 쪽이 맡으므로 그대로
    short_okf = make_chunk("k_company:x:0", "[규정 > 제1조]\n짧은 글")
    short_original = make_chunk("d_c:1", "[규정 > 제1조]\n짧은 글")

    kept, dropped = cross_dedupe([original_a, original_b, short_okf, short_original])
    assert len(kept) == 4
    assert dropped == []


def test_cross_dedupe_contained_chunk():
    # OKF 조항 하나(긴 글)가 원본 청크(표 일부)를 품는 경우 — 짧은 쪽 기준 겹침이라 잡힌다
    long_okf = make_chunk("k_company:article:0", OKF_TEXT + "\n\n" + OTHER_TEXT.split("\n", 2)[2])
    part_original = make_chunk("d_fc28:1", ORIGINAL_TEXT)
    kept, dropped = cross_dedupe([long_okf, part_original])
    assert [hit.chunk_id for hit in kept] == ["k_company:article:0"]
    assert len(dropped) == 1


#----------------------------------------------------------------------
# MultiSearchStore — 세 갈래를 부르고, RRF · 중복 제거 · limit 뒤 순위를 다시 매긴다
#----------------------------------------------------------------------
def test_multi_search_three_branches_dedupe():
    okf_hit = make_chunk("k_company:regulations/경조사:0", OKF_TEXT)
    original_hit = make_chunk("d_fc28:1", ORIGINAL_TEXT)
    other_hit = make_chunk("d_trip:5", OTHER_TEXT)
    primary = FakeModeSearch({"vector": [original_hit, other_hit], "text": [other_hit, original_hit]})
    okf = FakeModeSearch({"hybrid": [okf_hit]})
    store = MultiSearchStore(primary=primary, okf=okf, branch_limit=20)

    hits = asyncio.run(store.search("결혼 축의금", [1.0, 0.0], ["all"], limit=10))
    hit_ids = [hit.chunk_id for hit in hits]

    # 1) 갈래 세 개를 각각 불렀다 (원본 벡터 · 원본 전문 · OKF 혼합)
    assert [call["mode"] for call in primary.calls] == ["vector", "text"]
    assert [call["mode"] for call in okf.calls] == ["hybrid"]
    assert primary.calls[0]["limit"] == 20

    # 2) 원본 표 청크(두 갈래 점수)가 앞이고, 같은 본문인 OKF 개념은 버려졌다
    assert hit_ids == ["d_fc28:1", "d_trip:5"]
    assert store.last_dropped[0]["chunk_id"] == "k_company:regulations/경조사:0"
    assert [hit.rank for hit in hits] == [1, 2]


def test_multi_search_no_vector_and_modes():
    primary = FakeModeSearch({"text": [make_chunk("d_a:1", OTHER_TEXT)]})
    okf = FakeModeSearch({"text": []})
    store = MultiSearchStore(primary=primary, okf=okf)

    # 1) 임베딩 실패(빈 벡터) — 원본 전문 + OKF 전문만
    asyncio.run(store.search("숙박비", [], ["all"]))
    assert [call["mode"] for call in primary.calls] == ["text"]
    assert [call["mode"] for call in okf.calls] == ["text"]

    # 2) mode='vector' — 원본 벡터 + OKF 벡터
    primary.calls.clear()
    okf.calls.clear()
    asyncio.run(store.search("숙박비", [1.0, 0.0], ["all"], mode="vector"))
    assert [call["mode"] for call in primary.calls] == ["vector"]
    assert [call["mode"] for call in okf.calls] == ["vector"]


def test_multi_search_splits_doc_ids():
    primary = FakeModeSearch({"vector": [], "text": []})
    okf = FakeModeSearch({"hybrid": []})
    store = MultiSearchStore(primary=primary, okf=okf)

    # 1) 원본 문서만 좁히면 OKF 갈래는 부르지 않는다
    asyncio.run(store.search("q", [1.0], ["all"], doc_ids=["d_a"]))
    assert primary.calls[0]["doc_ids"] == ["d_a"]
    assert okf.calls == []

    # 2) 섞여 있으면 각자 자기 id 만
    primary.calls.clear()
    asyncio.run(store.search("q", [1.0], ["all"], doc_ids=["d_a", "k_company:x"]))
    assert primary.calls[0]["doc_ids"] == ["d_a"]
    assert okf.calls[0]["doc_ids"] == ["k_company:x"]

    # 3) 닫기는 둘 다
    asyncio.run(store.aclose())
    assert primary.closed and okf.closed


#----------------------------------------------------------------------
# MultiChunkStore — doc_id 앞머리로 나누고, 카드는 처음 순서대로
#----------------------------------------------------------------------
def test_multi_chunk_store_routing():
    store = MultiChunkStore(primary=FakeChunkStore("원본"), okf=FakeChunkStore("OKF"))

    okf_chunks = asyncio.run(store.section_chunks("k_company:a", 1))
    original_chunks = asyncio.run(store.neighbor_chunks("d_a", 3, 1, 1))
    assert okf_chunks[0].text == "[OKF]"
    assert original_chunks[0].text == "[원본]"

    cards = asyncio.run(store.doc_cards(["k_company:a", "d_a", "k_company:b"]))
    assert [card["doc_id"] for card in cards] == ["k_company:a", "d_a", "k_company:b"]
    assert [card["title"] for card in cards] == ["OKF", "원본", "OKF"]


#----------------------------------------------------------------------
# okf_search_config — 기본은 꺼짐, 설정 · 덮어쓰기 순서로 바뀐다
#----------------------------------------------------------------------
def test_okf_search_config_defaults_and_overrides():
    # 1) 절이 없으면 꺼짐
    assert okf_search_config({"retrieve": {}})["enabled"] is False

    # 2) 설정 파일 값 + 덮어쓰기
    config = {"retrieve": {"okf": {"enabled": False, "db": "agentic_rag_okf_only", "dedupe_threshold": 0.7}}}
    okf_config = okf_search_config(config, overrides={"retrieve": {"okf": {"enabled": True}}})
    assert okf_config["enabled"] is True
    assert okf_config["db"] == "agentic_rag_okf_only"
    assert okf_config["dedupe_threshold"] == 0.7
    assert okf_config["weights"] == {"vec": 1.0, "txt": 1.0, "okf": 1.0}   # 기본값 채움


#----------------------------------------------------------------------
# Retrieve 블록에 끼워도 같은 본문은 한 번만 나온다
#----------------------------------------------------------------------
def test_retrieve_block_with_multi_search():
    okf_hit = make_chunk("k_company:regulations/경조사:0", OKF_TEXT)
    original_hit = make_chunk("d_fc28:1", ORIGINAL_TEXT)
    other_hit = make_chunk("d_trip:5", OTHER_TEXT)
    primary = FakeModeSearch({"vector": [other_hit, original_hit], "text": [original_hit]})
    okf = FakeModeSearch({"hybrid": [okf_hit]})
    search = MultiSearchStore(primary=primary, okf=okf)

    block = Retrieve(embedder=FakeEmbedder(), search=search, reranker=None,
                     cfg=RetrieveConfig(candidates=30, top_k=10, use_rerank=False))
    output = asyncio.run(block.run(RetrieveInput(queries=["결혼 축의금", "경조금 얼마"], groups=["all"])))

    hit_ids = [hit.chunk_id for hit in output.hits]
    assert output.status == "ok"
    assert len(hit_ids) == len(set(hit_ids))                  # 질의 둘을 합쳐도 같은 청크 한 번
    assert "k_company:regulations/경조사:0" not in hit_ids     # 원본과 같은 본문인 개념은 빠짐
    assert set(hit_ids) == {"d_fc28:1", "d_trip:5"}


#----------------------------------------------------------------------
# OKF 갈래만 비면 한 번 경고 (DB 이름이 틀려도 Mongo 는 0건만 돌려주므로)
#----------------------------------------------------------------------
def test_multi_search_warns_when_okf_empty(capsys):
    primary = FakeModeSearch({"vector": [make_chunk("d_a:1", OTHER_TEXT)], "text": []})
    okf = FakeModeSearch({"hybrid": []})
    store = MultiSearchStore(primary=primary, okf=okf)

    asyncio.run(store.search("숙박비", [1.0], ["all"]))
    asyncio.run(store.search("숙박비", [1.0], ["all"]))
    printed = capsys.readouterr().out
    assert printed.count("[warn][MultiSearchStore]") == 1      # 두 번 검색해도 경고는 한 번
    assert store.warned_empty_okf is True


#----------------------------------------------------------------------
# [bong][2026-12-11] OKF 우선 중복 제거 — 원본이 앞서도 OKF 개념이 그 자리 · 점수를 이어받는다
#----------------------------------------------------------------------
def test_cross_dedupe_prefer_okf_takes_original_slot():
    original_hit = make_chunk("d_fc28:1", ORIGINAL_TEXT).model_copy(update={"score": 0.05})
    other_hit = make_chunk("d_trip:5", OTHER_TEXT).model_copy(update={"score": 0.03})
    okf_hit = make_chunk("k_company:경조사:0", OKF_TEXT).model_copy(update={"score": 0.01})

    # 1) 기본(rank) — 앞의 원본이 남음
    kept, dropped = cross_dedupe([original_hit, other_hit, okf_hit])
    assert [hit.chunk_id for hit in kept] == ["d_fc28:1", "d_trip:5"]

    # 2) okf 우선 — OKF 개념이 원본의 1위 자리 · 점수를 이어받음, 버린 것은 원본
    kept, dropped = cross_dedupe([original_hit, other_hit, okf_hit], prefer="okf")
    assert [hit.chunk_id for hit in kept] == ["k_company:경조사:0", "d_trip:5"]
    assert kept[0].score == 0.05
    assert dropped == [{"chunk_id": "d_fc28:1", "same_as": "k_company:경조사:0", "overlap": 1.0}]

    # 3) OKF 가 먼저 오고 원본이 뒤에 오면 — 원본을 버림 (방식과 상관없이)
    kept, dropped = cross_dedupe([okf_hit, original_hit], prefer="okf")
    assert [hit.chunk_id for hit in kept] == ["k_company:경조사:0"]


def test_cross_dedupe_prefer_okf_absorbs_several_originals():
    # OKF 조항 하나(표 + 숙박비 글)가 원본 청크 두 개를 품는 경우 — 둘 다 버리고 앞 자리에 하나만
    table_original = make_chunk("d_fc28:1", ORIGINAL_TEXT)
    trip_original = make_chunk("d_trip:5", OTHER_TEXT)
    unrelated = make_chunk("d_z:1", "[다른 규정 > 제9조]\n# 제9조\n\n연차휴가는 입사 1년이 지나면 15일을 주고, 2년마다 하루씩 더한다. 최대 25일.")
    long_okf = make_chunk("k_company:article:0", OKF_TEXT + "\n\n" + OTHER_TEXT.split("\n", 2)[2])

    kept, dropped = cross_dedupe([table_original, unrelated, trip_original, long_okf], prefer="okf")
    assert [hit.chunk_id for hit in kept] == ["k_company:article:0", "d_z:1"]
    assert sorted(item["chunk_id"] for item in dropped) == ["d_fc28:1", "d_trip:5"]


def test_multi_search_prefer_okf_and_config():
    okf_hit = make_chunk("k_company:regulations/경조사:0", OKF_TEXT)
    original_hit = make_chunk("d_fc28:1", ORIGINAL_TEXT)
    primary = FakeModeSearch({"vector": [original_hit], "text": [original_hit]})
    okf = FakeModeSearch({"hybrid": [okf_hit]})
    store = MultiSearchStore(primary=primary, okf=okf, dedupe_prefer="okf")

    hits = asyncio.run(store.search("결혼 축의금", [1.0], ["all"]))
    assert [hit.chunk_id for hit in hits] == ["k_company:regulations/경조사:0"]
    assert hits[0].rank == 1

    # 설정 기본값은 rank, 덮어쓰기로 okf
    assert okf_search_config({"retrieve": {}})["dedupe_prefer"] == "rank"
    assert okf_search_config({"retrieve": {"okf": {"dedupe_prefer": "okf"}}})["dedupe_prefer"] == "okf"
