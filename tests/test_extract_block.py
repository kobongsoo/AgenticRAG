#----------------------------------------------------------------------
# Extract 블록 단위 시험 (온톨로지통합 설계서 5.2) — 가짜 LLM 으로 (모델 서버 · DB 없이)
# - 메타 : LLM 날짜는 연도가 원문에 있어야 믿음, 아니면 파일 이름에서 추정
# - 검증 : 스키마 밖 클래스 · 관계, from/to 타입, quote 원문 대조, 금액 값 대조, 관계 없는 엔티티 버림
# - 정규화 : id 규칙, 별칭 사전(사장 → 대표이사), 지급기준의 valid_from · reg_id
# - 묶음 : 절을 토큰 상한까지 묶기, 묶음 결과 합치기
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests -q
#----------------------------------------------------------------------
import asyncio
import json
import os

import yaml

from arag_core import LLMResult, PortError
from arag_extract import (Extract, ExtractConfig, ExtractInput, ExtractSection, make_entity_id, norm_name,
                          parse_title_meta, quote_values)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PROJECT_ROOT, "Plan", "ontology", "regulation_schema.yaml"), encoding="utf-8") as schema_file:
    SCHEMA = yaml.safe_load(schema_file)

SECTION_TEXT = ("[경조사지원규정 > 2. 경조사 지원기준]\n| 구분 | 내역 | 휴가(일) | 금액(원) |\n"
                "| 경사 | 본인 결혼 | 5 | 500,000 |\n고문 및 용역은 사장이 별도로 결정\n"
                "부칙 이 규정은 2007년 9월 14일부터 시행한다. 이 규정은 2012년 1월 1일부터 개정 시행한다.")


#######################################################################################################
# 가짜 LLM — 정해 둔 답을 차례로 돌려준다
#######################################################################################################
class FakeLLM:
    model_name = "fake"

    def __init__(self, texts, fail:bool=False):
        self.texts = list(texts)
        self.fail = fail
        self.calls = 0

    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        if self.fail:
            raise PortError("llm", "down")
        self.calls += 1
        return LLMResult(text=self.texts.pop(0), tokens_in=10, tokens_out=5)


def make_input(sections=None)->ExtractInput:
    if sections is None:
        sections = [ExtractSection(section_id=2, path=["2. 경조사 지원기준"], text=SECTION_TEXT, tokens=80,
                                   chunks=[{"chunk_id": "d_a:3", "text": SECTION_TEXT}])]
    return ExtractInput(doc_id="d_a", doc_title="03.경조사지원규정_12.01.01", doc_path="dataset/doc/03.x.doc",
                        sections=sections, ontology=SCHEMA)


META_OK = json.dumps({"name": "경조사지원규정", "first_effective_date": "2007-09-14", "effective_date": "2012-01-01"},
                     ensure_ascii=False)

GROUP_OK = json.dumps({
    "entities": [
        {"key": "e1", "type": "Benefit", "name": "경조금", "props": {"category": "money", "foo": 1}},
        {"key": "e2", "type": "BenefitRule", "name": "본인 결혼 → 휴가 5일, 경조금 50만원", "props": {}},
        {"key": "e3", "type": "Event", "name": "본인 결혼", "props": {"subject": "본인"}},
        {"key": "e4", "type": "Amount", "name": "50만원", "props": {"value": 500000, "unit": "KRW", "period": "once"}},
        {"key": "e5", "type": "Role", "name": "사장", "props": {"kind": "person_role"}},
        {"key": "e6", "type": "Amount", "name": "30만원", "props": {"value": 300000, "unit": "KRW", "period": "once"}},
        {"key": "e7", "type": "Event", "name": "쓰이지 않는 사건", "props": {}},
        {"key": "e8", "type": "Holiday", "name": "스키마 밖", "props": {}},
    ],
    "relations": [
        {"s": "REG", "p": "PROVIDES", "o": "e1", "quote": "금액(원)"},
        {"s": "e1", "p": "HAS_RULE", "o": "e2", "quote": "| 본인 결혼 | 5 | 500,000 |"},
        {"s": "e2", "p": "TRIGGERED_BY", "o": "e3", "quote": "본인 결혼"},
        {"s": "e2", "p": "HAS_AMOUNT", "o": "e4", "quote": "본인 결혼 | 5 | 500,000"},
        {"s": "e2", "p": "HAS_AMOUNT", "o": "e6", "quote": "본인 결혼 | 5 | 500,000"},          # 값 어긋남 → 버림
        {"s": "e2", "p": "APPROVED_BY", "o": "e5", "q": {"type": "결정"}, "quote": "사장이 별도로 결정"},
        {"s": "e3", "p": "HAS_AMOUNT", "o": "e4", "quote": "500,000"},                          # 타입 어긋남 → 버림
        {"s": "e1", "p": "HAS_RULE", "o": "e2", "quote": "원문에 없는 문장"},                    # quote 없음 (같은 s·p·o 지만 버림)
        {"s": "e1", "p": "LIKES", "o": "e3", "quote": "본인 결혼"},                              # 스키마 밖 관계
    ],
}, ensure_ascii=False)


#----------------------------------------------------------------------
# 정규화 도우미
#----------------------------------------------------------------------
def test_normalize_helpers():
    assert norm_name("본인 결혼(배우자)") == "본인결혼배우자"
    assert quote_values("50만원 · 500,000 · 2백만원") >= {500000.0, 50.0, 2000000.0}
    assert parse_title_meta("27.프로젝트 교통비 지원_25.07.01") == ("프로젝트 교통비 지원", "2025-07-01")
    assert make_entity_id("Amount", "", {"value": 500000.0, "unit": "KRW", "period": "once"}, "amt", "d", "r") == "amt:500000KRW:once"
    assert make_entity_id("BenefitRule", "본인 결혼", {}, "rule", "d_a", "r") == "rule:d_a:본인결혼"
    assert make_entity_id("Article", "경조사 휴가", {}, "art", "d_a", "reg:x@2020-01-01") == "art:reg:x@2020-01-01:경조사휴가"


#----------------------------------------------------------------------
# 정상 추출 — 검증 · 정규화 · 버림 이유
#----------------------------------------------------------------------
def test_extract_verify_and_normalize():
    llm = FakeLLM([META_OK, GROUP_OK])
    output = asyncio.run(Extract(llm=llm).run(make_input()))
    entity_by_id = {entity.id: entity for entity in output.entities}
    triples = {(relation.s, relation.p, relation.o) for relation in output.relations}

    # 규정 엔티티 (메타)
    assert output.regulation["id"] == "reg:경조사지원규정@2012-01-01"
    regulation = entity_by_id["reg:경조사지원규정@2012-01-01"]
    assert regulation.props["effective_date"] == "2012-01-01"
    assert regulation.props["first_effective_date"] == "2007-09-14"

    # 남은 관계 — PROVIDES · HAS_RULE · TRIGGERED_BY · 맞는 HAS_AMOUNT · APPROVED_BY(별칭)
    assert ("reg:경조사지원규정@2012-01-01", "PROVIDES", "ben:경조금") in triples
    assert ("rule:d_a:본인결혼휴가5일경조금50만원", "HAS_AMOUNT", "amt:500000KRW:once") in triples
    assert ("rule:d_a:본인결혼휴가5일경조금50만원", "APPROVED_BY", "role:대표이사") in triples   # 사장 → 대표이사
    assert ("rule:d_a:본인결혼휴가5일경조금50만원", "HAS_AMOUNT", "amt:300000KRW:once") not in triples
    assert len(output.relations) == 5

    # 별칭 · 속성 정리
    assert "사장" in entity_by_id["role:대표이사"].aliases
    assert entity_by_id["ben:경조금"].props == {"category": "money"}          # 스키마 밖 속성 'foo' 는 뺌
    rule = entity_by_id["rule:d_a:본인결혼휴가5일경조금50만원"]
    assert rule.props["valid_from"] == "2012-01-01"
    assert rule.props["reg_id"] == "reg:경조사지원규정@2012-01-01"

    # 관계 없는 엔티티 · 스키마 밖은 버림
    assert "evt:쓰이지않는사건" not in entity_by_id
    assert "amt:300000KRW:once" not in entity_by_id
    reasons = [item["reason"] for item in output.rejected]
    assert any(reason.startswith("스키마에 없는 클래스") for reason in reasons)
    assert any(reason.startswith("스키마에 없는 관계") for reason in reasons)
    assert any(reason.startswith("타입 어긋남") for reason in reasons)
    assert any(reason.startswith("금액") for reason in reasons)
    assert "quote 가 원문에 없음" in reasons

    # 근거 청크 · 한정자
    approved = [relation for relation in output.relations if relation.p == "APPROVED_BY"][0]
    assert approved.chunk_id == "d_a:3" and approved.q == {"type": "결정"}
    assert output.llm_calls == 2 and output.status == "ok"


#----------------------------------------------------------------------
# 메타 — LLM 날짜의 연도가 원문에 없으면 파일 이름 날짜를 쓴다
#----------------------------------------------------------------------
def test_meta_rejects_unsupported_date():
    meta = json.dumps({"name": "경조사지원규정", "first_effective_date": None, "effective_date": "2019-03-01"})
    output = asyncio.run(Extract(llm=FakeLLM([meta, '{"entities": [], "relations": []}'])).run(make_input()))
    assert output.regulation["effective_date"] == "2012-01-01"        # 2019 는 원문에 없음 → 파일 이름 12.01.01


#----------------------------------------------------------------------
# 장애 — LLM 이 죽으면 파일 이름 메타 + 빈 그래프 + degraded
#----------------------------------------------------------------------
def test_llm_failure_degrades():
    output = asyncio.run(Extract(llm=FakeLLM([], fail=True)).run(make_input()))
    assert output.status == "degraded"
    assert "llm_failed" in output.degraded and "meta_llm_failed" in output.degraded
    assert output.regulation["id"] == "reg:경조사지원규정@2012-01-01"
    assert [entity.type for entity in output.entities] == ["Regulation"]


#----------------------------------------------------------------------
# JSON 이 아닌 답 → 그 묶음만 버림
#----------------------------------------------------------------------
def test_bad_json_group():
    output = asyncio.run(Extract(llm=FakeLLM([META_OK, "표를 읽을 수 없습니다"])).run(make_input()))
    assert "bad_json" in output.degraded
    assert output.rejected[0]["kind"] == "group"


#----------------------------------------------------------------------
# 절 묶음 — 토큰 상한까지 묶고, 묶음마다 LLM 1회
#----------------------------------------------------------------------
def test_grouping():
    sections = []
    for index in range(5):
        text = f'[규정 > {index}조]\n내용 {index} ' + "가" * 20
        sections.append(ExtractSection(section_id=index, text=text, tokens=600, chunks=[{"chunk_id": f'd_a:{index}', "text": text}]))
    block = Extract(llm=FakeLLM([]), cfg=ExtractConfig(max_group_tokens=1500))
    groups = block._make_groups(sections)
    assert [len(group) for group in groups] == [2, 2, 1]

    empty = '{"entities": [], "relations": []}'
    llm = FakeLLM([META_OK, empty, empty, empty])
    output = asyncio.run(Extract(llm=llm, cfg=ExtractConfig(max_group_tokens=1500)).run(make_input(sections)))
    assert output.groups == 3 and llm.calls == 4


# [bong][2026-12-02] 표 찾기 — '|' 줄 덩어리 하나가 표 하나, 머리글(제목 + 구분줄)과 행을 나눈다
def test_find_tables_splits_header_and_rows():
    from arag_extract import ExtractSection
    from arag_extract.block import Extract
    text = "# 2. 지원기준\n\n| 구 분 | 내 역 | 휴가(일) |\n|---|---|---|\n| 경 사 | 본인 결혼 | 5 |\n| 경 사 | 자녀 결혼 | 1 |\n\n끝"
    tables = Extract._find_tables([ExtractSection(section_id=2, text=text)])
    assert len(tables) == 1
    assert tables[0]["header"] == ["| 구 분 | 내 역 | 휴가(일) |", "|---|---|---|"]
    assert tables[0]["rows"] == ["| 경 사 | 본인 결혼 | 5 |", "| 경 사 | 자녀 결혼 | 1 |"]


# [bong][2026-12-02] 표 행 → 엔티티 · 관계 — 같은 급부는 행 사이에서 하나로, 관계 인용문은 행 원문
def test_rules_to_raw_builds_rule_event_amounts():
    from arag_extract.block import REG_KEY, Extract
    rules = [{"row": "| 경 사 | 본인 결혼 | 5 | 500,000 |", "event": "본인 결혼", "subject": "본인",
              "summary": "본인 결혼 → 경조휴가 5일, 경조금 500,000원",
              "items": [{"benefit": "경조휴가", "category": "leave", "value": 5, "unit": "day"},
                        {"benefit": "경조금", "category": "money", "value": 500000, "unit": "KRW"}],
              "conditions": ["화환 지급"]},
             {"row": "| 경 사 | 자녀 결혼 | 1 | 300,000 |", "event": "자녀 결혼", "summary": "자녀 결혼 → 경조휴가 1일",
              "items": [{"benefit": "경조휴가", "value": 1, "unit": "day"}]}]
    data = Extract._rules_to_raw(rules)
    types = [entity["type"] for entity in data["entities"]]
    assert types.count("BenefitRule") == 2 and types.count("Benefit") == 2 and types.count("Amount") == 3
    predicates = [relation["p"] for relation in data["relations"]]
    assert predicates.count("HAS_RULE") == 3 and predicates.count("PROVIDES") == 2
    assert all(relation["quote"].startswith("| 경 사") for relation in data["relations"])
    assert {"s": REG_KEY, "p": "PROVIDES", "o": "b0", "quote": rules[0]["row"]} in data["relations"]


# [bong][2026-12-02] 짧은 급부 이름은 후보가 하나일 때만 긴 이름으로 합친다
def test_merge_short_benefits_only_when_unique():
    from arag_core.contracts import KgEntity, KgRelation
    from arag_extract.block import Extract
    entities = {entity.id: entity for entity in [
        KgEntity(id="ben:휴가", type="Benefit", name="휴가", aliases=["휴가"]),
        KgEntity(id="ben:경조휴가", type="Benefit", name="경조휴가"),
        KgEntity(id="docf:휴가원", type="Document", name="휴가원")]}
    relations = [KgRelation(s="ben:휴가", p="REQUIRES_DOCUMENT", o="docf:휴가원", doc_id="d", quote="휴가원 1부")]
    Extract._merge_short_benefits(merged_entities=entities, merged_relations=relations)
    assert "ben:휴가" not in entities and "휴가" in entities["ben:경조휴가"].aliases
    assert relations[0].s == "ben:경조휴가"

    # 후보가 둘이면 그대로
    entities = {entity.id: entity for entity in [
        KgEntity(id="ben:휴가", type="Benefit", name="휴가"), KgEntity(id="ben:경조휴가", type="Benefit", name="경조휴가"),
        KgEntity(id="ben:연차휴가", type="Benefit", name="연차휴가")]}
    Extract._merge_short_benefits(merged_entities=entities, merged_relations=[])
    assert "ben:휴가" in entities


# [bong][2026-12-02] 잘린 답에서도 완성된 사실은 건지고, 사실 한 줄 → 엔티티 · 관계 모양으로 바꾼다
def test_salvage_truncated_facts_and_convert():
    from arag_extract.block import REG_KEY, Extract
    text = ('{"facts": [{"s": "REG", "p": "PROVIDES", "o": {"type": "Benefit", "name": "의료비 지원"}, "quote": "의료비를 지원"},'
            ' {"s": {"type": "Benefit", "name": "의료비 지원"}, "p": "HAS_LIMIT", '
            '"o": {"type": "Amount", "name": "", "props": {"value": 5000000, "unit": "KRW"}}, "quote": "연간 500만원"},'
            ' {"s": {"type": "Benefit", "name": "의료비')          # 마지막 사실은 잘림
    facts = Extract._salvage_facts(text)
    assert len(facts) == 2
    data = Extract._facts_to_raw(facts)
    assert [entity["type"] for entity in data["entities"]] == ["Benefit", "Amount"]     # 같은 급부는 하나로
    assert data["relations"][0] == {"s": REG_KEY, "p": "PROVIDES", "o": "f0", "q": {}, "quote": "의료비를 지원"}
    assert data["relations"][1]["s"] == "f0" and data["relations"][1]["o"] == "f1"


# [bong][2026-12-02] 점 없는 날짜 '(101102)' 도 파일 이름에서 읽는다
def test_parse_title_meta_compact_date():
    from arag_extract.normalize import parse_title_meta
    assert parse_title_meta("38_취업규칙(모코엠시스)(101102)") == ("취업규칙", "2010-11-02")
    assert parse_title_meta("03.경조사지원규정_12.01.01") == ("경조사지원규정", "2012-01-01")


# [bong][2026-12-02] 모델이 행 인용문 자리에 머리글을 넣어도, 사유 글로 실제 표 행을 찾아 인용문으로 쓴다
def test_rules_to_raw_picks_real_row_quote():
    from arag_extract.block import Extract
    piece_rows = ["| 경 사 | 본인 결혼 | 5 |", "| 경 사 | 자녀 결혼 | 1 |"]          # [bong][2026-12-02] 원문 행만 (머리글 제외)
    rules = [{"row": "| 구 분 | 내 역 | 휴가(일) |\n|---|---|---|", "event": "자녀 결혼", "summary": "자녀 결혼 → 경조휴가 1일",
              "items": [{"benefit": "경조휴가", "value": 1, "unit": "day"}]}]
    data = Extract._rules_to_raw(rules, orig_rows=piece_rows)
    assert all(relation["quote"] == "| 경 사 | 자녀 결혼 | 1 |" for relation in data["relations"])



# [bong][2026-12-02] 병합 셀 풀기 — 앞쪽 빈 칸만 위 행 값으로, 인용문은 원문 행
def test_fill_down_and_quote_original_row():
    from arag_extract.block import Extract
    rows = ["| 임원 | 가 | 300 |", "|  | 나 | 250 |"]
    filled = Extract._fill_down(rows)
    assert filled == ["| 임원 | 가 | 300 |", "| 임원 | 나 | 250 |"]
    rules = [{"row": "| 임원 | 나 | 250 |", "event": "해외 출장 나등급", "group": "임원", "summary": "임원 나등급 → 숙박비 250",
              "items": [{"benefit": "숙박비", "value": 250, "unit": "USD"}]}]
    data = Extract._rules_to_raw(rules, orig_rows=rows, filled_rows=filled)
    assert all(relation["quote"] == "|  | 나 | 250 |" for relation in data["relations"])


# [bong][2026-12-02] 표 바로 위의 '단위' 줄을 표와 함께 기억한다
def test_find_tables_keeps_unit_line():
    from arag_extract import ExtractSection
    from arag_extract.block import Extract
    text = "별표2 해외출장여비\n(단위 : 미 달러화)\n| 직급 | 등급 | 일비 |\n|---|---|---|\n| 부장 | 가 | 30 |"
    tables = Extract._find_tables([ExtractSection(section_id=1, text=text)])
    assert tables[0]["unit"] == "(단위 : 미 달러화)"
