#----------------------------------------------------------------------
# AR-003 판 상태 청크 메타 · 현행 판 우선 검색 시험
# - 무엇
#   T002 판 묶기 · valid_to 계산이 kgbuild(그래프) 결과와 같음
#   T005 필터 식(current · as_of · all), unknown 통과, 기준일 우선순위(질문 > version_today > graph.today > 오늘),
#        시행 전 판 제외 · 날짜가 닿으면 저절로 현행, 고정 기준일이면 날짜를 바꿔도 같은 결과(SC-004)
#   T011 근거 줄 판 표시
#   T012 증분 색인 — 새 판 추가 · 삭제 시 묶음 상태 다시 계산
#   실제 MongoDB — 옛 인덱스에 판 필드 더하기, 판 메타 쓰기, $vectorSearch · $search · 혼합에서 판 필터
# - 필요 : 마지막 묶음만 MongoDB(127.0.0.1:27017, mongot) — 없으면 그 시험만 건너뜀
# - 시험 DB : agentic_rag_version_test (끝나면 지움)
# - 실행 : cd AgenticRAG; .venv/bin/python -m pytest -q tests/test_version_filter.py
#----------------------------------------------------------------------
import asyncio
import time

import pytest
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

from arag_adapters import MongoIndexStore, MongoSearchStore
from arag_adapters.mongo_search import version_text_filter, version_vector_filter
from arag_app.kgbuild import link_versions
from arag_app.pipeline import VERSION_DECISION, Pipeline
from arag_app.version_policy import decide_version, fixed_date_warning, resolve_base_date, version_label
from arag_app.evaluate import eval_version_overrides
from arag_core.contracts import ChunkRef, Evidence
from arag_core.formatting import format_evidence
from arag_extract.versions import chain_versions, compute_document_versions, document_version_key, version_status
from arag_graph import GraphExpand
from arag_parse import Indexer, IndexerConfig
from arag_retrieve import Retrieve, RetrieveInput

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
MONGO_URI = "mongodb://127.0.0.1:27017/?directConnection=true"
TEST_DB = "agentic_rag_version_test"

# 온톨로지 DB 실제 제목 (판 묶음 3개 + 판 하나뿐인 규정 + 날짜 없는 문서)
REAL_DOCS = [
    {"_id": "d_club11", "title": "07.동호회규정_11.06.01"},
    {"_id": "d_club25", "title": "07.동호회규정_25.04.01"},
    {"_id": "d_bus22", "title": "27.프로젝트 교통비 지원_22.01.25"},
    {"_id": "d_bus25", "title": "27.프로젝트 교통비 지원_25.07.01"},
    {"_id": "d_work10", "title": "38_취업규칙(모코엠시스)(101102)"},
    {"_id": "d_work20", "title": "38_취업규칙(모코엠시스)(20.09.10 변경신고)"},
    {"_id": "d_family", "title": "03.경조사지원규정_12.01.01"},
    {"_id": "d_manual", "title": "Mpower 암호화 과정"},
]


#======================================================================
# T002 — 판 규칙 (공유 모듈) 이 그래프와 같은 결과
#======================================================================

#----------------------------------------------------------------------
# 공유 잇기 규칙 = kgbuild.link_versions 의 valid_to · SUPERSEDES
#----------------------------------------------------------------------
def test_chain_versions_matches_kgbuild_link_versions():
    regulations = [{"id": "reg:취업규칙@2010-11-02"}, {"id": "reg:취업규칙@2020-09-10"},
                   {"id": "reg:동호회규정@2011-06-01"}, {"id": "reg:동호회규정@2025-04-01"},
                   {"id": "reg:경조사지원규정@2012-01-01"}, {"id": "reg:취업규칙@unknown"}]
    derived, valid_to_by_reg = link_versions(regulations=regulations, articles=[])

    # 같은 묶음을 공유 함수에 직접 넣기 (시행일 모르는 판은 kgbuild 처럼 뺌)
    versions_by_group = {"취업규칙": [("2010-11-02", "reg:취업규칙@2010-11-02"), ("2020-09-10", "reg:취업규칙@2020-09-10")],
                         "동호회규정": [("2025-04-01", "reg:동호회규정@2025-04-01"), ("2011-06-01", "reg:동호회규정@2011-06-01")],
                         "경조사지원규정": [("2012-01-01", "reg:경조사지원규정@2012-01-01")]}
    shared_valid_to, supersedes = chain_versions(versions_by_group)

    assert shared_valid_to == valid_to_by_reg
    graph_pairs = {(relation["s"], relation["o"]) for relation in derived if relation["p"] == "SUPERSEDES"}
    assert set(supersedes) == graph_pairs
    assert valid_to_by_reg["reg:동호회규정@2011-06-01"] == "2025-03-31"


#----------------------------------------------------------------------
# 문서 제목 → 판 메타 : 그래프(onto DB kg_entities)의 valid_to 와 같은 날짜, 판 하나 · 날짜 없음은 모두 None
#----------------------------------------------------------------------
def test_compute_document_versions_real_titles():
    meta = compute_document_versions(REAL_DOCS)
    assert meta["d_club11"] == {"version_group": "동호회규정", "valid_from": "2011-06-01", "valid_to": "2025-03-31",
                                "superseded_by": "d_club25"}
    assert meta["d_club25"] == {"version_group": "동호회규정", "valid_from": "2025-04-01", "valid_to": None,
                                "superseded_by": None}
    assert meta["d_bus22"]["valid_to"] == "2025-06-30"            # 그래프: 프로젝트교통비지원규정@2022 valid_to 2025-06-30
    assert meta["d_work10"]["valid_to"] == "2020-09-09"           # 그래프: 취업규칙@2010-11-02 valid_to 2020-09-09
    assert meta["d_work20"]["superseded_by"] is None
    # 판 하나뿐인 규정 · 날짜 없는 문서 → 판 묶음 밖 (늘 통과)
    empty = {"version_group": None, "valid_from": None, "valid_to": None, "superseded_by": None}
    assert meta["d_family"] == empty and meta["d_manual"] == empty


def test_document_version_key_needs_date_and_name():
    assert document_version_key("07.동호회규정_25.04.01") == ("동호회규정", "2025-04-01")
    assert document_version_key("Mpower 암호화 과정") == (None, None)


#----------------------------------------------------------------------
# 판 상태 규칙 = 그래프 GraphExpand._status 와 같음 (블록끼리 import 못 해 시험으로 맞춤)
#----------------------------------------------------------------------
def test_version_status_matches_graph_status():
    cases = [("2025-04-01", None, "2026-12-01"), ("2011-06-01", "2025-03-31", "2026-12-01"),
             ("2011-06-01", "2025-03-31", "2025-03-31"), ("2025-04-01", None, "2024-12-31"),
             (None, None, "2026-12-01"), ("unknown", None, "2026-12-01")]
    for valid_from, valid_to, as_of in cases:
        assert version_status(valid_from, valid_to, as_of) == GraphExpand._status(valid_from, valid_to, as_of)


#======================================================================
# T005 — 필터 방식 · 기준일 우선순위
#======================================================================

DOCS_META = {
    "d_club11": {"version_group": "동호회규정", "valid_from": "2011-06-01", "valid_to": "2025-03-31", "chunks": 5},
    "d_club25": {"version_group": "동호회규정", "valid_from": "2025-04-01", "valid_to": None, "chunks": 6},
    "d_next": {"version_group": "의료비", "valid_from": "2027-01-01", "valid_to": None, "chunks": 2},       # 공포 · 시행 전
    "d_med": {"version_group": "의료비", "valid_from": "2017-03-14", "valid_to": "2026-12-31", "chunks": 3},
    "d_single": {"version_group": None, "valid_from": None, "valid_to": None, "chunks": 9},                 # 판 묶음 밖
}


def test_base_date_priority():
    assert resolve_base_date({"version_today": "2026-12-01"}, {"today": "2026-01-01"}, today="2027-05-05") == ("2026-12-01", "retrieve")
    assert resolve_base_date({"version_today": ""}, {"today": "2026-01-01"}, today="2027-05-05") == ("2026-01-01", "graph")
    assert resolve_base_date({}, {}, today="2027-05-05") == ("2027-05-05", "today")


def test_decide_current_excludes_superseded_and_future():
    decision = decide_version("동호회 회원 1명당 지원금 얼마야?", setting="current", base_date="2026-12-01",
                              base_source="retrieve", ready=True, docs_meta=DOCS_META)
    assert decision["filter"] == "current" and decision["date"] == "2026-12-01" and decision["source"] == "retrieve"
    # 옛 동호회 판 · 시행 전 의료비 새 판만 빠지고, 판 묶음 밖 문서(unknown)는 통과
    assert decision["excluded_docs"] == ["d_club11", "d_next"] and decision["excluded_chunks"] == 7


def test_decide_question_date_wins():
    decision = decide_version("2024년에 동호회 회원 1명당 지원금 얼마였어?", setting="current", base_date="2026-12-01",
                              base_source="retrieve", ready=True, docs_meta=DOCS_META)
    assert decision["filter"] == "as_of" and decision["date"] == "2024-12-31" and decision["source"] == "question"
    assert decision["excluded_docs"] == ["d_club25", "d_next"]


def test_decide_history_question_searches_all_versions():
    decision = decide_version("동호회 규정 예전과 뭐가 바뀌었어?", setting="current", base_date="2026-12-01",
                              base_source="today", ready=True, docs_meta=DOCS_META)
    assert decision["filter"] == "all" and decision["date"] is None and decision["excluded_docs"] == []


# 날짜 + '때도' = 그때와 지금 비교 → 모든 판. 날짜 없는 '때도' 는 그대로 current
def test_dated_comparison_words():
    dated = decide_version("2023년에 프로젝트 교통비 받을 때도 30만원 한도가 있었어?", setting="current",
                           base_date="2026-12-01", base_source="retrieve", ready=True, docs_meta=DOCS_META)
    assert dated["filter"] == "all" and dated["source"] == "question"
    plain = decide_version("결혼할 때도 휴가 줘?", setting="current", base_date="2026-12-01", base_source="retrieve",
                           ready=True, docs_meta=DOCS_META)
    assert plain["filter"] == "current"


def test_decide_all_setting_and_not_ready():
    off = decide_version("동호회 지원금?", setting="all", base_date="2026-12-01", base_source="today", ready=True,
                         docs_meta=DOCS_META)
    assert off["filter"] == "all" and off["date"] is None
    not_ready = decide_version("동호회 지원금?", setting="current", base_date="2026-12-01", base_source="today",
                               ready=False, docs_meta=DOCS_META)
    assert not_ready["filter"] == "off" and not_ready["date"] is None
    with pytest.raises(AssertionError):
        decide_version("q", setting="as_of", base_date="2026-12-01", base_source="today", ready=True)


# 시행 전 판은 기준일이 시행일에 닿으면 저절로 현행 (다시 색인 없음)
def test_future_version_becomes_current_on_effective_date():
    before = decide_version("의료비 지원 한도?", setting="current", base_date="2026-12-31", base_source="today",
                            ready=True, docs_meta=DOCS_META)
    after = decide_version("의료비 지원 한도?", setting="current", base_date="2027-01-01", base_source="today",
                           ready=True, docs_meta=DOCS_META)
    assert "d_next" in before["excluded_docs"] and "d_med" not in before["excluded_docs"]
    assert "d_next" not in after["excluded_docs"] and "d_med" in after["excluded_docs"]


# SC-004 — 기준일을 고정하면 실행 날짜(시계)를 바꿔도 걸러지는 문서가 같다. 고정 안 하면 달라진다
def test_fixed_base_date_is_reproducible_across_clock():
    excluded_by_clock:dict = {}
    for fake_today in ["2026-12-16", "2027-06-01", "2030-01-01"]:
        base_date, base_source = resolve_base_date({"version_today": "2026-12-01"}, {}, today=fake_today)
        decision = decide_version("의료비 지원 한도?", setting="current", base_date=base_date, base_source=base_source,
                                  ready=True, docs_meta=DOCS_META)
        excluded_by_clock[fake_today] = (decision["date"], tuple(decision["excluded_docs"]))
    assert len(set(excluded_by_clock.values())) == 1

    floating:set = set()
    for fake_today in ["2026-12-16", "2027-06-01"]:
        base_date, base_source = resolve_base_date({"version_today": ""}, {}, today=fake_today)
        decision = decide_version("의료비 지원 한도?", setting="current", base_date=base_date, base_source=base_source,
                                  ready=True, docs_meta=DOCS_META)
        floating.add(tuple(decision["excluded_docs"]))
    assert len(floating) == 2


def test_fixed_date_warning_only_for_default_config():
    assert fixed_date_warning("/x/config/config.toml", {"version_today": "2026-12-01"}) != ""
    assert fixed_date_warning("/x/config/config.claim.toml", {"version_today": "2026-12-01"}) == ""
    assert fixed_date_warning("/x/config/config.toml", {"version_today": ""}) == ""


def test_eval_version_overrides():
    config = {"eval": {"version_today": {"onto": "2026-12-01"}}, "retrieve": {"version_today": ""}}
    assert eval_version_overrides(config, "onto", None) == {"retrieve": {"version_today": "2026-12-01"}}
    assert eval_version_overrides(config, "v2", None) == {}
    given = {"retrieve": {"version_today": "2025-01-01"}}
    assert eval_version_overrides(config, "onto", given) == given          # 직접 준 값이 먼저
    assert eval_version_overrides({}, "onto", None) == {"retrieve": {"version_today": "2026-12-01"}}   # 설정에 없으면 기본값


# 필터 식 모양 — null(판 묶음 밖) 통과 · 시행일 ≤ d · (valid_to null 또는 ≥ d)
def test_filter_expressions():
    vector_filter = version_vector_filter("2026-12-01")
    assert vector_filter["$or"][0] == {"valid_from": None}
    assert {"valid_from": {"$lte": "2026-12-01"}} in vector_filter["$or"][1]["$and"]
    text_filter = version_text_filter("2026-12-01")
    assert text_filter["compound"]["should"][0] == {"equals": {"path": "valid_from", "value": None}}


#======================================================================
# Retrieve 블록 — version_date 를 줄 때만 검색 저장소에 넘김
#======================================================================

class RecordingSearch:
    def __init__(self):
        self.calls:list = []

    async def search(self, query_text, query_vector, groups, *, doc_ids=None, limit=30, mode=None, **kwargs):
        self.calls.append(kwargs)
        return [ChunkRef(chunk_id="d_a:1", doc_id="d_a", text="본문1", body_hash="b1")]


class OneEmbedder:
    model_name = "fake"
    dim = 2

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_retrieve_passes_version_date_only_when_set():
    search = RecordingSearch()
    block = Retrieve(embedder=OneEmbedder(), search=search)
    asyncio.run(block.run(RetrieveInput(queries=["q"])))
    asyncio.run(block.run(RetrieveInput(queries=["q"], version_date="2026-12-01")))
    assert search.calls == [{}, {"version_date": "2026-12-01"}]


#======================================================================
# 조립기 — 판 결정이 모든 Retrieve 에 들어가고, Generate 직전 근거에 판 표시 (T009 · T011)
#======================================================================

class FakeVersionStore:
    async def version_filter_ready(self):
        return True, ""

    async def list_version_docs(self):
        rows:list = []
        for doc_id, meta in DOCS_META.items():
            row = {"_id": doc_id, "counts": {"chunks": meta["chunks"]}}
            row.update({key: meta[key] for key in ["version_group", "valid_from", "valid_to"]})
            rows.append(row)
        return rows


class RecordingBlock:
    def __init__(self):
        self.inputs:list = []

    async def run(self, inp):
        self.inputs.append(inp)
        return "ran"


def make_pipeline(version_today:str="2026-12-01")->Pipeline:
    blocks:dict = {}
    for name in ["retrieve", "analyze", "generate", "summarize", "aggregate", "reason", "replan", "query", "verify"]:
        blocks[name] = RecordingBlock()
    config = {"retrieve": {"version_filter": "current", "version_today": version_today}, "analyze": {}, "agent": {}}
    pipeline = Pipeline(blocks=blocks, chunks=None, closers=[], config=config)
    pipeline.version_store = FakeVersionStore()
    return pipeline


def test_pipeline_retrieve_and_generate_use_decision():
    from arag_generate import GenerateInput

    async def scenario():
        pipeline = make_pipeline()
        decision = await pipeline._decide_version("동호회 지원금 얼마야?")
        token = VERSION_DECISION.set(decision)
        try:
            await pipeline._retrieve(RetrieveInput(queries=["동호회 지원금"]))
            evidence = [Evidence(eid="E1", doc_id="d_club25", doc_title="07.동호회규정_25.04.01", text="1만원"),
                        Evidence(eid="E2", doc_id="d_single", doc_title="경조사", text="5일")]
            await pipeline._generate(GenerateInput(question="q", evidence=evidence))
        finally:
            VERSION_DECISION.reset(token)
        return pipeline, decision

    pipeline, decision = asyncio.run(scenario())
    assert decision["filter"] == "current" and decision["source"] == "retrieve"
    assert pipeline.retrieve.inputs[0].version_date == "2026-12-01"
    generated = pipeline.generate.inputs[0].evidence
    assert generated[0].version == "2025-04-01 시행 · 현행" and generated[1].version == ""


def test_pipeline_without_version_store_is_off():
    async def scenario():
        pipeline = make_pipeline()
        pipeline.version_store = None
        decision = await pipeline._decide_version("동호회 지원금 얼마야?")
        token = VERSION_DECISION.set(decision)
        try:
            await pipeline._retrieve(RetrieveInput(queries=["q"]))
        finally:
            VERSION_DECISION.reset(token)
        return pipeline, decision

    pipeline, decision = asyncio.run(scenario())
    assert decision["filter"] == "off" and pipeline.retrieve.inputs[0].version_date is None


#======================================================================
# T011 — 근거 줄 판 표시
#======================================================================

def test_version_label_and_evidence_line():
    assert version_label(DOCS_META["d_club11"], "2026-12-01") == "2011-06-01 시행 · 대체된 이전 판"
    assert version_label(DOCS_META["d_next"], "2026-12-01") == "2027-01-01 시행 · 기준일 이후 시행"
    assert version_label(DOCS_META["d_single"], "2026-12-01") == ""
    item = Evidence(eid="E1", doc_id="d_club25", doc_title="07.동호회규정_25.04.01", path=["제5조"], text="본문",
                    version="2025-04-01 시행 · 현행")
    assert format_evidence(item).splitlines()[0] == "[E1] 07.동호회규정_25.04.01 (2025-04-01 시행 · 현행) > 제5조"
    plain = Evidence(eid="E2", doc_id="d_x", doc_title="경조사", path=["제1조"], text="본문")
    assert format_evidence(plain).splitlines()[0] == "[E2] 경조사 > 제1조"


#======================================================================
# T012 — 증분 색인 : 판 추가 · 삭제 시 묶음 전체 다시 계산 (색인기 refresh_version_meta)
#======================================================================

class MemoryVersionStore:
    def __init__(self, docs:list):
        self.docs = {doc["_id"]: dict(doc) for doc in docs}       # doc_id → 행 (판 필드 포함)

    async def list_version_docs(self):
        return [dict(row) for row in self.docs.values()]

    async def update_version_meta(self, meta_by_doc:dict):
        changed:list = []
        for doc_id, meta in meta_by_doc.items():
            row = self.docs[doc_id]
            is_same = True
            for key, value in meta.items():
                if key not in row or row[key] != value:
                    is_same = False
            if not is_same:
                row.update(meta)
                changed.append(doc_id)
        return changed


def make_indexer(store)->Indexer:
    return Indexer(parser=object(), embedder=object(), store=store,
                   config=IndexerConfig(project_root=".", roots=["dataset"]),
                   version_planner=compute_document_versions)


def test_refresh_on_new_version_and_delete():
    store = MemoryVersionStore([{"_id": "d_old", "title": "03.경조사지원규정_12.01.01"}])
    indexer = make_indexer(store)
    asyncio.run(indexer.refresh_version_meta())
    assert store.docs["d_old"]["valid_from"] is None                 # 판 하나 → 묶음 밖

    # 새 판 추가 → 옛 판이 대체됨
    store.docs["d_new"] = {"_id": "d_new", "title": "03.경조사지원규정_25.01.01"}
    changed = asyncio.run(indexer.refresh_version_meta())
    assert sorted(changed) == ["d_new", "d_old"]
    assert store.docs["d_old"]["valid_to"] == "2024-12-31" and store.docs["d_old"]["superseded_by"] == "d_new"
    assert version_status(store.docs["d_old"]["valid_from"], store.docs["d_old"]["valid_to"], "2026-12-01") == "superseded"

    # 다시 돌려도 바뀌는 것 없음
    assert asyncio.run(indexer.refresh_version_meta()) == []

    # 새 판 삭제(prune) → 옛 판이 다시 현행 (묶음 밖으로 — 늘 통과)
    del store.docs["d_new"]
    changed = asyncio.run(indexer.refresh_version_meta())
    assert changed == ["d_old"] and store.docs["d_old"]["valid_to"] is None and store.docs["d_old"]["superseded_by"] is None


#======================================================================
# 실제 MongoDB — 옛 인덱스 → 판 필드 추가, 판 메타 쓰기, 세 검색 방식 모두 판 필터
#======================================================================

def mongo_ready()->str:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        client.close()
    except Exception as e:
        return f'MongoDB 없음: {e}'
    return ""


@pytest.mark.skipif(mongo_ready() != "", reason=mongo_ready())
def test_mongo_version_filter_end_to_end():
    client = MongoClient(MONGO_URI)
    client.drop_database(TEST_DB)
    db = client[TEST_DB]
    embed_dim = 4

    # 1) 기능 도입 전 DB 흉내 — 청크에 판 필드 없음, 검색 인덱스도 옛 정의
    docs = [{"_id": "d_club11", "title": "07.동호회규정_11.06.01", "status": "ok", "counts": {"chunks": 1}},
            {"_id": "d_club25", "title": "07.동호회규정_25.04.01", "status": "ok", "counts": {"chunks": 1}},
            {"_id": "d_family", "title": "03.경조사지원규정_12.01.01", "status": "ok", "counts": {"chunks": 1}}]
    db.documents.insert_many(docs)
    chunks:list = []
    for position, doc in enumerate(docs):
        chunks.append({"_id": f'{doc["_id"]}:0', "doc_id": doc["_id"], "doc_title": doc["title"], "no": 0,
                       "text": "동호회 회원 지원금 규정", "acl_groups": ["all"],
                       "embedding": [1.0, 0.1 * position, 0.0, 0.0]})
    db.chunks.insert_many(chunks)
    old_vector = {"fields": [{"type": "vector", "path": "embedding", "numDimensions": embed_dim, "similarity": "cosine"},
                             {"type": "filter", "path": "acl_groups"}, {"type": "filter", "path": "doc_id"}]}
    old_text = {"mappings": {"dynamic": False, "fields": {"text": {"type": "string", "analyzer": "lucene.korean"},
                                                          "acl_groups": {"type": "token"}, "doc_id": {"type": "token"}}}}
    db.chunks.create_search_indexes([SearchIndexModel(definition=old_vector, name="chunks_vec", type="vectorSearch"),
                                     SearchIndexModel(definition=old_text, name="chunks_text", type="search")])

    async def scenario():
        store = MongoIndexStore(uri=MONGO_URI, db=TEST_DB)
        search = MongoSearchStore(uri=MONGO_URI, db=TEST_DB, mode="hybrid", branch_limit=10)
        results:dict = {}
        try:
            await store.wait_search_ready()
            results["ready_before"] = await store.version_filter_ready()

            # 2) 옛 인덱스에 판 필드 더하기 + 판 메타 쓰기 (versions --apply 와 같은 순서)
            results["changed_indexes"] = await store.ensure_version_filter_fields(embed_dim=embed_dim)
            meta_by_doc = compute_document_versions(await store.list_version_docs())
            results["changed_docs"] = sorted(await store.update_version_meta(meta_by_doc))
            await store.wait_search_ready()
            # mongot 가 새 필드 값을 따라올 때까지 잠깐 (검색 결과가 기대와 같아지면 멈춤)
            for mode in ["vector", "text", "hybrid"]:
                expected = {"d_club25:0", "d_family:0"}
                found:set = set()
                for attempt in range(30):
                    hits = await search.search("동호회 지원금", [1.0, 0.0, 0.0, 0.0], ["all"], limit=10, mode=mode,
                                               version_date="2026-12-01")
                    found = {hit.chunk_id for hit in hits}
                    if found == expected:
                        break
                    time.sleep(1)
                results[f'current_{mode}'] = found
            as_of_hits = await search.search("동호회 지원금", [1.0, 0.0, 0.0, 0.0], ["all"], limit=10, mode="hybrid",
                                             version_date="2024-12-31")
            results["as_of"] = {hit.chunk_id for hit in as_of_hits}
            all_hits = await search.search("동호회 지원금", [1.0, 0.0, 0.0, 0.0], ["all"], limit=10, mode="hybrid")
            results["all"] = {hit.chunk_id for hit in all_hits}
            results["ready_after"] = await store.version_filter_ready()
        finally:
            await store.aclose()
            await search.aclose()
        return results

    try:
        results = asyncio.run(scenario())
    finally:
        client.drop_database(TEST_DB)
        client.close()

    assert results["ready_before"][0] is False
    assert sorted(results["changed_indexes"]) == ["chunks_text", "chunks_vec"]
    assert results["changed_docs"] == ["d_club11", "d_club25", "d_family"]       # 묶음 밖 문서도 null 을 씀
    for mode in ["vector", "text", "hybrid"]:
        assert results[f'current_{mode}'] == {"d_club25:0", "d_family:0"}, mode     # 옛 판만 빠짐 · 묶음 밖 통과
    assert results["as_of"] == {"d_club11:0", "d_family:0"}                         # 2024년엔 옛 판이 유효
    assert results["all"] == {"d_club11:0", "d_club25:0", "d_family:0"}
    assert results["ready_after"] == (True, "")


#======================================================================
# [bong][2026-12-18] AR-004 T007 앞 판 지도 (previous_version_map) — 2판 · 3판 사슬, unknown 판 제외
#======================================================================
def test_previous_version_map_chains():
    from arag_extract.versions import previous_version_map
    docs = [{"_id": "d_club11", "title": "07.동호회규정_11.06.01"},
            {"_id": "d_club25", "title": "07.동호회규정_25.04.01"},
            {"_id": "d_bus22", "title": "27.프로젝트 교통비 지원_22.01.25"},
            {"_id": "d_bus24", "title": "27.프로젝트 교통비 지원_24.03.01"},
            {"_id": "d_bus25", "title": "27.프로젝트 교통비 지원_25.07.01"},
            {"_id": "d_bus_x", "title": "27.프로젝트 교통비 지원"},          # 시행일 미상 → 사슬 밖
            {"_id": "d_single", "title": "03.경조사지원규정_12.01.01"}]     # 판 하나뿐 → 묶음 밖
    previous_by_doc = previous_version_map(compute_document_versions(docs))
    assert previous_by_doc == {"d_club25": "d_club11", "d_bus24": "d_bus22", "d_bus25": "d_bus24"}


def test_previous_version_map_skips_unknown_and_broken_links():
    from arag_extract.versions import previous_version_map
    meta_by_doc = {
        "d_1": {"version_group": "g", "valid_from": "2020-01-01", "valid_to": "2021-12-31", "superseded_by": "d_2"},
        "d_2": {"version_group": "g", "valid_from": "2022-01-01", "valid_to": None, "superseded_by": None},
        "d_u": {"version_group": "g", "valid_from": None, "valid_to": None, "superseded_by": "d_2"},     # 미상 판 (옛 값)
        "d_3": {"version_group": "g", "valid_from": "2019-01-01", "valid_to": None, "superseded_by": "d_gone"},  # 지운 문서
        "d_4": {"version_group": "h", "valid_from": "2019-01-01", "valid_to": None, "superseded_by": "d_2"},     # 묶음 다름
        "d_m": {"version_group": None, "valid_from": None, "valid_to": None, "superseded_by": None}}
    assert previous_version_map(meta_by_doc) == {"d_2": "d_1"}
    assert previous_version_map({}) == {}
