#----------------------------------------------------------------------
# 위키 nav 갈래 시험 (arag_okf/nav_search.py) — 가짜 탐색기로 돌린다 (번들 · LLM · DB 없이)
# - nav_chunk        : 연 파일 → 청크 (머리 줄 '[규정 > 조항]', doc_id 'k_nav:…', 넓히기 없음)
# - NavSearchStore   : 연 순서 · 같은 질의 한 번만 탐색 · 문서 좁히기는 탐색 없이 · 최대 수 · 탐색 오류
# - NavChunkStore    : 그 청크만 · 카드
# - MultiSearchStore : 원본 BM25 + 원본 벡터 + nav 를 RRF 로, 같은 조항이어도 둘 다 남김 (dedupe=False)
# - okf_search_config : source 기본 · nav 는 db 없이도 됨 · 틀린 source
# - 실행 : .venv/bin/python -m pytest -q tests/test_nav_search.py
#----------------------------------------------------------------------
import asyncio

import pytest

from arag_adapters import MultiChunkStore, MultiSearchStore
from arag_app.pipeline import okf_search_config
from arag_core import ChunkRef
from arag_okf.nav_search import NavChunkStore, NavSearchStore, nav_chunk

TABLE_BODY = "| 구 분 | 내 역 | 금액(원) |\n|---|---|---|\n| 경 사 | 본인 결혼 | 500,000 |\n| 경 사 | 부모 회갑 | 200,000 |"


#######################################################################################################
# 가짜 탐색기 — OkfNavigator 에서 nav 갈래가 쓰는 것만
#######################################################################################################
class FakeConcept:
    def __init__(self, title:str):
        self.title = title


class FakeNavigator:

    #------------------------------------------------------------------
    # -in : opened = navigate 가 돌려줄 파일 id 목록, fail = True 면 navigate 에서 오류
    #------------------------------------------------------------------
    def __init__(self, opened:list, fail:bool=False):
        self.opened = opened
        self.fail = fail
        self.calls:list = []
        self.visible = {"regulations/경조사지원규정/경조사-지원기준": FakeConcept("경조사 지원기준"),
                        "regulations/경조사지원규정": FakeConcept("경조사지원규정"),
                        "manuals/매뉴얼": FakeConcept("매뉴얼")}

    async def navigate(self, question:str, history:list):
        self.calls.append(question)
        await asyncio.sleep(0)
        if self.fail:
            raise RuntimeError("LLM 서버 없음")
        return list(self.opened), [{"round": 0}, {"round": 1}], {"tokens_in": 100, "tokens_out": 10}

    def split_file_id(self, file_id:str):
        concept_id, _, page = file_id.partition("#p")
        if page:
            return concept_id, int(page)
        return concept_id, 1

    def render_for_answer(self, eid:str, file_id:str)->str:
        concept_id, _ = self.split_file_id(file_id)
        title = self.visible[concept_id].title
        return f'[{eid}] 경조사지원규정 > {title} (2012-01-01)\n{TABLE_BODY}'


class FakeModeSearch:
    def __init__(self, hits_by_mode:dict):
        self.hits_by_mode = hits_by_mode
        self.mode = "hybrid"

    async def search(self, query_text, query_vector, groups, *, doc_ids=None, limit=30, mode=None):
        return [hit.model_copy() for hit in self.hits_by_mode.get(mode, [])[:limit]]

    async def aclose(self):
        pass


def original_chunk(chunk_id:str)->ChunkRef:
    doc_id, _, no_text = chunk_id.rpartition(":")
    return ChunkRef(chunk_id=chunk_id, doc_id=doc_id, doc_title="경조사지원규정", no=int(no_text), section_id=1,
                    path=["2. 경조사 지원기준"], tokens=50, hash=chunk_id, body_hash=chunk_id,
                    text="[03.경조사지원규정 > 2. 경조사 지원기준]\n# 2. 경조사 지원기준\n\n" + TABLE_BODY)


#######################################################################################################
# 시험들
#######################################################################################################
def test_nav_chunk_shape():
    navigator = FakeNavigator(opened=[])
    chunk = nav_chunk(navigator=navigator, file_id="regulations/경조사지원규정/경조사-지원기준", rank=2)
    assert chunk.chunk_id == "k_nav:regulations/경조사지원규정/경조사-지원기준:0"
    assert chunk.doc_id == "k_nav:regulations/경조사지원규정/경조사-지원기준"
    assert chunk.text.startswith("[경조사지원규정 > 경조사 지원기준 (2012-01-01)]\n| 구 분")   # '[NAV] ' 지움
    assert chunk.section_id is None                     # 넓히기 없이 이웃 = 자기 자신
    assert chunk.rank == 2 and chunk.score == 0.5
    assert chunk.doc_title == "경조사 지원기준"

    # 쪽 id 도 쪽마다 다른 문서
    page_chunk = nav_chunk(navigator=navigator, file_id="manuals/매뉴얼#p2", rank=1)
    assert page_chunk.doc_id == "k_nav:manuals/매뉴얼#p2"


def test_nav_search_order_cache_and_limit():
    navigator = FakeNavigator(opened=["regulations/경조사지원규정/경조사-지원기준", "regulations/경조사지원규정",
                                      "regulations/경조사지원규정/경조사-지원기준", "manuals/매뉴얼"])
    store = NavSearchStore(navigator=navigator, max_hits=2)

    # 1) 연 순서 · 같은 파일 한 번 · 최대 2개
    hits = asyncio.run(store.search("결혼 경조금", [], ["all"]))
    assert [hit.doc_id for hit in hits] == ["k_nav:regulations/경조사지원규정/경조사-지원기준",
                                            "k_nav:regulations/경조사지원규정"]
    assert [hit.rank for hit in hits] == [1, 2]

    # 2) 같은 질의는 다시 탐색하지 않음 (동시에 와도)
    async def twice():
        return await asyncio.gather(store.search("결혼 경조금", [], ["all"]), store.search("결혼 경조금", [], ["all"]))
    asyncio.run(twice())
    assert navigator.calls == ["결혼 경조금"]
    assert store.traces[0]["rounds"] == 1

    # 3) 문서 좁히기 — 탐색 없이 이미 연 것 중에서만
    narrowed = asyncio.run(store.search("다른 질의", [], ["all"], doc_ids=["k_nav:regulations/경조사지원규정", "k_nav:없음"]))
    assert [hit.doc_id for hit in narrowed] == ["k_nav:regulations/경조사지원규정"]
    assert navigator.calls == ["결혼 경조금"]


def test_nav_search_error_returns_empty(capsys):
    store = NavSearchStore(navigator=FakeNavigator(opened=[], fail=True))
    hits = asyncio.run(store.search("질문", [], ["all"]))
    assert hits == []
    assert "[error][NavSearchStore]" in capsys.readouterr().out


def test_nav_chunk_store():
    navigator = FakeNavigator(opened=["regulations/경조사지원규정/경조사-지원기준"])
    store = NavSearchStore(navigator=navigator)
    asyncio.run(store.search("q", [], ["all"]))
    chunk_store = NavChunkStore(nav_search=store)
    doc_id = "k_nav:regulations/경조사지원규정/경조사-지원기준"

    neighbors = asyncio.run(chunk_store.neighbor_chunks(doc_id, 0, 2, 2))
    assert [chunk.chunk_id for chunk in neighbors] == [doc_id + ":0"]
    assert asyncio.run(chunk_store.section_chunks("k_nav:없음", 1)) == []
    cards = asyncio.run(chunk_store.doc_cards([doc_id, "k_nav:없음"]))
    assert len(cards) == 1 and cards[0]["title"] == "경조사 지원기준"


def test_three_branches_keep_both_when_no_dedupe():
    original = original_chunk("d_fc28:1")
    primary = FakeModeSearch({"vector": [original], "text": [original]})
    nav_search = NavSearchStore(navigator=FakeNavigator(opened=["regulations/경조사지원규정/경조사-지원기준"]))
    store = MultiSearchStore(primary=primary, okf=nav_search, okf_mode="nav", dedupe=False)

    hits = asyncio.run(store.search("결혼 경조금", [1.0], ["all"]))
    assert [hit.chunk_id for hit in hits] == ["d_fc28:1", "k_nav:regulations/경조사지원규정/경조사-지원기준:0"]

    # 청크 저장소 — k_nav 는 nav 쪽으로
    chunks = MultiChunkStore(primary=FakeChunkPrimary(), okf=NavChunkStore(nav_search=nav_search))
    routed = asyncio.run(chunks.neighbor_chunks("k_nav:regulations/경조사지원규정/경조사-지원기준", 0, 1, 1))
    assert routed[0].text.startswith("[경조사지원규정 > 경조사 지원기준")


class FakeChunkPrimary:
    async def section_chunks(self, doc_id, section_id):
        return []

    async def neighbor_chunks(self, doc_id, no, before, after):
        return []

    async def doc_cards(self, doc_ids):
        return []

    async def aclose(self):
        pass


def test_okf_search_config_source():
    assert okf_search_config({"retrieve": {}})["source"] == "db"
    nav_config = okf_search_config({"retrieve": {"okf": {"enabled": True, "source": "nav", "db": ""}}})
    assert nav_config["source"] == "nav"                   # nav 는 db 가 비어도 됨
    with pytest.raises(AssertionError):
        okf_search_config({"retrieve": {"okf": {"enabled": True, "source": "db", "db": ""}}})
    with pytest.raises(AssertionError):
        okf_search_config({"retrieve": {"okf": {"source": "wiki"}}})
