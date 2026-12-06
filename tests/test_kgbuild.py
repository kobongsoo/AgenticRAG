#----------------------------------------------------------------------
# 온톨로지 구축 조립기 시험 (온톨로지통합 설계서 5.1 · 5.3 · 5.4)
# - 순수 함수 : 다른 규정 언급 → 최신판, 버전 연결(SUPERSEDES · valid_to · CORRESPONDS_TO), 값 상충
# - MongoGraphStore 통합 : 실제 MongoDB(시험 DB agentic_rag_kg_test) + 가짜 LLM 으로 문서 하나 추출 → 교체
#   → 다시 추출해도 중복이 없고, 공유 엔티티는 다른 문서 몫을 지키는지 — MongoDB 가 없으면 건너뜀
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests -q
#----------------------------------------------------------------------
import asyncio
import json
import os
from types import SimpleNamespace

import pytest
import yaml
from pymongo import MongoClient

from arag_adapters import MongoGraphStore
from arag_app.kgbuild import extract_one, find_amount_conflicts, link_versions, resolve_regulation_refs
from arag_core import LLMResult
from arag_extract import Extract

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONGO_URI = "mongodb://127.0.0.1:27017/?directConnection=true"
TEST_DB = "agentic_rag_kg_test"
with open(os.path.join(PROJECT_ROOT, "Plan", "ontology", "regulation_schema.yaml"), encoding="utf-8") as schema_file:
    SCHEMA = yaml.safe_load(schema_file)


#======================================================================
# 순수 함수
#======================================================================

def regulation(entity_id:str)->dict:
    return {"id": entity_id, "type": "Regulation", "name": entity_id, "props": {}}


#----------------------------------------------------------------------
# 다른 규정 언급(reg:이름) → 같은 이름(또는 포함 관계)의 가장 늦은 판
#----------------------------------------------------------------------
def test_resolve_regulation_refs():
    regulations = [regulation("reg:출장여비규정@2016-04-01"), regulation("reg:동호회규정@2011-06-01"),
                   regulation("reg:동호회규정@2025-04-01"), regulation("reg:출장여비"), regulation("reg:동호회규정"),
                   regulation("reg:없는규정")]
    pairs = sorted(resolve_regulation_refs(regulations))
    assert pairs == [("reg:동호회규정@2025-04-01", "reg:동호회규정"), ("reg:출장여비규정@2016-04-01", "reg:출장여비")]


#----------------------------------------------------------------------
# 버전 연결 — 새 판 → 앞 판 SUPERSEDES, 앞 판 valid_to = 새 판 시행일 전날, 같은 조항 제목 CORRESPONDS_TO
#----------------------------------------------------------------------
def test_link_versions():
    regulations = [regulation("reg:취업규칙@2010-11-02"), regulation("reg:취업규칙@2020-09-10"),
                   regulation("reg:경조사지원규정@2012-01-01")]
    articles = [{"id": "art:reg:취업규칙@2010-11-02:경조사휴가", "type": "Article"},
                {"id": "art:reg:취업규칙@2020-09-10:경조사휴가", "type": "Article"},
                {"id": "art:reg:취업규칙@2020-09-10:난임치료휴가", "type": "Article"}]
    derived, valid_to_by_reg = link_versions(regulations=regulations, articles=articles)
    assert valid_to_by_reg == {"reg:취업규칙@2010-11-02": "2020-09-09", "reg:취업규칙@2020-09-10": None,
                               "reg:경조사지원규정@2012-01-01": None}
    triples = {(relation["s"], relation["p"], relation["o"]) for relation in derived}
    assert triples == {("reg:취업규칙@2020-09-10", "SUPERSEDES", "reg:취업규칙@2010-11-02"),
                       ("art:reg:취업규칙@2020-09-10:경조사휴가", "CORRESPONDS_TO", "art:reg:취업규칙@2010-11-02:경조사휴가")}


#----------------------------------------------------------------------
# 값 상충 — 같은 급부 · 같은 사유 · 서로 다른 현행 규정 · 같은 단위 다른 값만
#----------------------------------------------------------------------
def test_find_amount_conflicts():
    def rule(rule_id:str, reg_id:str, valid_to=None)->dict:
        return {"id": rule_id, "type": "BenefitRule", "name": rule_id, "props": {"reg_id": reg_id, "valid_to": valid_to}}
    entities = [rule("rule:a:결혼", "reg:경조사지원규정@2012-01-01"), rule("rule:b:결혼", "reg:취업규칙@2020-09-10"),
                rule("rule:c:결혼", "reg:취업규칙@2010-11-02", valid_to="2020-09-09"),
                {"id": "amt:5day:once", "type": "Amount", "name": "", "props": {"value": 5, "unit": "day"}},
                {"id": "amt:7day:once", "type": "Amount", "name": "", "props": {"value": 7, "unit": "day"}},
                {"id": "amt:3day:once", "type": "Amount", "name": "", "props": {"value": 3, "unit": "day"}}]
    relations = []
    for rule_id, amount_id in [("rule:a:결혼", "amt:5day:once"), ("rule:b:결혼", "amt:3day:once"), ("rule:c:결혼", "amt:7day:once")]:
        relations.append({"s": "ben:경조휴가", "p": "HAS_RULE", "o": rule_id})
        relations.append({"s": rule_id, "p": "TRIGGERED_BY", "o": "evt:본인결혼"})
        relations.append({"s": rule_id, "p": "HAS_AMOUNT", "o": amount_id})
    conflicts = find_amount_conflicts(entities=entities, relations=relations)
    # 현행 두 규정(a · b)만 상충 — 대체된 2010 판(c)은 상충이 아니라 SUPERSEDES 로 설명된다
    assert [(relation["s"], relation["o"], relation["q"]["a"], relation["q"]["b"]) for relation in conflicts] == \
           [("rule:a:결혼", "rule:b:결혼", 5, 3)]


#======================================================================
# MongoGraphStore 통합 (실제 MongoDB)
#======================================================================

def mongo_available()->bool:
    try:
        MongoClient(MONGO_URI, serverSelectionTimeoutMS=1000).admin.command("ping")
        return True
    except Exception:
        return False


class FakeLLM:
    model_name = "fake"

    def __init__(self, texts):
        self.texts = list(texts)

    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        return LLMResult(text=self.texts.pop(0))


SECTION_TEXT = "[규정 > 지급]\n| 본인 결혼 | 5 | 500,000 |\n이 규정은 2012년 1월 1일부터 시행한다."
META = json.dumps({"name": "경조사지원규정", "first_effective_date": None, "effective_date": "2012-01-01"}, ensure_ascii=False)
GROUP = json.dumps({"entities": [{"key": "e1", "type": "Benefit", "name": "경조금", "props": {}},
                                 {"key": "e2", "type": "BenefitRule", "name": "본인 결혼 50만원", "props": {}},
                                 {"key": "e3", "type": "Amount", "name": "", "props": {"value": 500000, "unit": "KRW", "period": "once"}}],
                    "relations": [{"s": "REG", "p": "PROVIDES", "o": "e1", "quote": "본인 결혼"},
                                  {"s": "e1", "p": "HAS_RULE", "o": "e2", "quote": "본인 결혼 | 5 | 500,000"},
                                  {"s": "e2", "p": "HAS_AMOUNT", "o": "e3", "quote": "500,000"}]}, ensure_ascii=False)


#----------------------------------------------------------------------
# 시험 DB 에 색인 모양(documents · sections · chunks) 만들기
#----------------------------------------------------------------------
def seed_index_db():
    db = MongoClient(MONGO_URI)[TEST_DB]
    db.client.drop_database(TEST_DB)
    db.documents.insert_one({"_id": "d_a", "path": "dataset/doc/03.경조사지원규정_12.01.01.doc", "title": "03.경조사지원규정_12.01.01",
                             "format": "doc", "content_hash": "h1", "status": "ok"})
    db.documents.insert_one({"_id": "d_pdf", "path": "dataset/doc/매뉴얼.pdf", "title": "매뉴얼", "format": "pdf",
                             "content_hash": "h2", "status": "ok"})
    db.sections.insert_one({"_id": "d_a:0", "doc_id": "d_a", "section_id": 0, "path": ["지급"], "text": SECTION_TEXT, "tokens": 30})
    db.chunks.insert_one({"_id": "d_a:0", "doc_id": "d_a", "section_id": 0, "no": 0, "text": SECTION_TEXT})


@pytest.mark.skipif(not mongo_available(), reason="MongoDB 없음")
def test_graph_store_replace_is_idempotent():
    seed_index_db()

    async def scenario():
        store = MongoGraphStore(uri=MONGO_URI, db=TEST_DB)
        try:
            await store.ensure_schema()
            # 1) 대상 문서 — doc 만 (pdf 제외)
            docs = await store.list_source_documents(roots=["dataset/doc"], formats=["doc", "docx"])
            assert [doc["_id"] for doc in docs] == ["d_a"]

            # 2) 다른 문서가 이미 쓰는 공유 엔티티 (ben:경조금 — 문서 d_b)
            await store.replace_doc_graph("d_b", [{"id": "ben:경조금", "type": "Benefit", "name": "경조금", "props": {},
                                                   "aliases": ["경조금"], "doc_ids": ["d_b"]}], [], {"doc_hash": "x"})

            # 3) 같은 문서를 두 번 추출 — 관계 · 엔티티가 늘지 않아야 한다
            for _ in range(2):
                block = Extract(llm=FakeLLM([META, GROUP]))
                report = await extract_one(store=store, block=block, doc=docs[0], schema=SCHEMA, extract_version="t")
                assert report["status"] == "ok" and report["relations"] == 3
            counts = await store.counts()
            assert counts["relations"] == 3
            assert counts["entities"] == 4            # 규정 · 급부 · 지급기준 · 금액

            # 4) 공유 엔티티는 두 문서를 모두 기억
            shared = (await store.entities(["ben:경조금"]))[0]
            assert sorted(shared["doc_ids"]) == ["d_a", "d_b"]

            # 5) 문서 상태 · 이웃 조회
            states = await store.doc_states()
            assert states["d_a"]["extract_version"] == "t" and states["d_a"]["regulation"]["id"] == "reg:경조사지원규정@2012-01-01"
            neighbors = await store.neighbors(["ben:경조금"], direction="both")
            assert {relation["p"] for relation in neighbors} == {"PROVIDES", "HAS_RULE"}

            # 6) 합치기 · 고아 정리 · derived 교체
            await store.replace_doc_graph("d_c", [{"id": "ben:경조사지원금", "type": "Benefit", "name": "경조사지원금",
                                                   "props": {}, "aliases": [], "doc_ids": ["d_c"]}], [], {"doc_hash": "y"})
            await store.merge_entities(keep_id="ben:경조금", drop_id="ben:경조사지원금")
            merged = (await store.entities(["ben:경조금"]))[0]
            assert "경조사지원금" in merged["aliases"] and "d_c" in merged["doc_ids"]
            await store.remove_doc_graph("d_b")
            await store.remove_doc_graph("d_c")
            assert await store.prune_orphans() == 0     # ben:경조금 은 아직 d_a 몫이 있다
            await store.replace_derived([{"s": "a", "p": "SUPERSEDES", "o": "b", "q": {}}])
            await store.replace_derived([{"s": "c", "p": "SUPERSEDES", "o": "d", "q": {}}])
            derived = [relation for relation in await store.all_relations() if relation["source"] == "derived"]
            assert [(relation["s"], relation["o"]) for relation in derived] == [("c", "d")]
        finally:
            await store.aclose()

    try:
        asyncio.run(scenario())
    finally:
        MongoClient(MONGO_URI).drop_database(TEST_DB)
