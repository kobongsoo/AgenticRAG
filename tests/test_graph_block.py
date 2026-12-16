#----------------------------------------------------------------------
# [bong][2026-12-02] GraphExpand 블록 시험 (온톨로지 2단계) — 가짜 그래프 저장소로 블록만 돌린다
# - 기준일 풀기 · 입구(질문 글 · 근거 청크) · 지급기준 사실 · 판 거르기 · 상충 · 출처 청크
#----------------------------------------------------------------------
import asyncio

from arag_core.errors import PortError
from arag_graph import GraphExpand, GraphExpandConfig, GraphExpandInput, format_amount, graph_gate, resolve_as_of


#----------------------------------------------------------------------
# 가짜 그래프 — 동호회 지원금 2011판(월 1만원) · 2025판(월 2만원), 경조휴가 2개 규정 상충
#----------------------------------------------------------------------
ENTITIES = {
    "reg:동호회규정@2011-06-01": {"type": "Regulation", "name": "동호회규정",
                                  "props": {"effective_date": "2011-06-01", "valid_to": "2025-03-31"}},
    "reg:동호회규정@2025-04-01": {"type": "Regulation", "name": "동호회규정", "props": {"effective_date": "2025-04-01"}},
    "ben:동호회지원금": {"type": "Benefit", "name": "동호회지원금", "props": {}},
    "rule:d1:회원당월1만원": {"type": "BenefitRule", "name": "회원 1인당 월 1만원",
                             "props": {"summary": "회원 1인당 월 10,000원", "valid_from": "2011-06-01",
                                       "valid_to": "2025-03-31", "reg_id": "reg:동호회규정@2011-06-01"}},
    "rule:d2:회원당월2만원": {"type": "BenefitRule", "name": "회원 1인당 월 2만원",
                             "props": {"summary": "회원 1인당 월 20,000원", "valid_from": "2025-04-01",
                                       "reg_id": "reg:동호회규정@2025-04-01"}},
    "amt:10000KRW:per_month": {"type": "Amount", "name": "", "props": {"value": 10000, "unit": "KRW", "period": "per_month"}},
    "amt:20000KRW:per_month": {"type": "Amount", "name": "", "props": {"value": 20000, "unit": "KRW", "period": "per_month"}},
    "role:대표이사": {"type": "Role", "name": "대표이사", "props": {}},
    "docf:활동일지": {"type": "Document", "name": "활동일지", "props": {}},
}
RELATIONS = [
    {"s": "ben:동호회지원금", "p": "HAS_RULE", "o": "rule:d1:회원당월1만원", "doc_id": "d1", "chunk_id": "d1:3", "quote": "1만원"},
    {"s": "ben:동호회지원금", "p": "HAS_RULE", "o": "rule:d2:회원당월2만원", "doc_id": "d2", "chunk_id": "d2:3", "quote": "2만원"},
    {"s": "rule:d1:회원당월1만원", "p": "HAS_AMOUNT", "o": "amt:10000KRW:per_month", "doc_id": "d1", "chunk_id": "d1:3", "quote": "1만원"},
    {"s": "rule:d2:회원당월2만원", "p": "HAS_AMOUNT", "o": "amt:20000KRW:per_month", "doc_id": "d2", "chunk_id": "d2:3", "quote": "2만원"},
    {"s": "rule:d2:회원당월2만원", "p": "APPROVED_BY", "o": "role:대표이사", "q": {"type": "전결"}, "doc_id": "d2", "chunk_id": "d2:4", "quote": "대표이사 전결"},
    {"s": "ben:동호회지원금", "p": "REQUIRES_DOCUMENT", "o": "docf:활동일지", "doc_id": "d2", "chunk_id": "d2:5", "quote": "활동일지"},
]


class FakeGraphStore:
    def __init__(self, fail:bool=False, relations:list|None=None):
        self.fail = fail
        self.relations = relations if relations is not None else RELATIONS

    async def find_entities_in_text(self, text, *, types=None, limit=10):
        if self.fail:
            raise PortError("graph", "down")
        found = []
        for entity_id, entity in ENTITIES.items():
            if entity["name"] and entity["name"] in text.replace(" ", "") and (types is None or entity["type"] in types):
                found.append({"id": entity_id, **entity})
        return found[:limit]

    async def relations_by_chunks(self, chunk_ids, *, limit=200):
        return [relation for relation in self.relations if relation["chunk_id"] in chunk_ids][:limit]

    async def neighbors(self, entity_ids, *, predicates=None, direction="both", limit=200):
        rows = []
        for relation in self.relations:
            is_out = direction in ["out", "both"] and relation["s"] in entity_ids
            is_in = direction in ["in", "both"] and relation["o"] in entity_ids
            if (is_out or is_in) and (predicates is None or relation["p"] in predicates):
                rows.append(relation)
        return rows[:limit]

    async def entities(self, entity_ids):
        return [{"id": entity_id, **ENTITIES[entity_id]} for entity_id in entity_ids if entity_id in ENTITIES]


def run_block(question:str, chunk_ids=None, store=None, cfg=None):
    block = GraphExpand(store=store or FakeGraphStore(), cfg=cfg)
    return asyncio.run(block.run(GraphExpandInput(question=question, chunk_ids=chunk_ids or [], today="2026-12-02")))


# 기준일 풀기 — 연도 · 월 · 작년 · 비교 표현
def test_resolve_as_of():
    assert resolve_as_of("2024년에 지원금 얼마였어?", "2026-12-02") == ("2024-12-31", False)
    assert resolve_as_of("2025년 5월 기준으로", "2026-12-02") == ("2025-05-15", False)
    assert resolve_as_of("작년에는?", "2026-12-02") == ("2025-12-31", False)
    assert resolve_as_of("재작년에는?", "2026-12-02") == ("2024-12-31", False)   # [bong][2026-12-16] 재작년이 작년으로 잡히던 버그
    assert resolve_as_of("지난해에는?", "2026-12-02") == ("2025-12-31", False)
    assert resolve_as_of("지원금이 예전이랑 바뀌었어?", "2026-12-02") == ("2026-12-02", True)


# 금액 글
def test_format_amount():
    assert format_amount({"value": 500000, "unit": "KRW", "period": "once"}) == "500,000원"
    assert format_amount({"value": 282, "unit": "USD", "period": "per_night", "kind": "cap"}) == "1박당 상한 282달러"
    assert format_amount({"kind": "formula", "formula": "(본인부담-50만원)*50%"}) == "(본인부담-50만원)*50%"


# 오늘 기준이면 현행 판(2만원)만, 승인 · 서류도 사실에 들어가고 출처 청크가 나온다
def test_current_version_only_by_default():
    output = run_block("동호회지원금 한 달에 얼마 나와?")
    texts = "\n".join(fact.text for fact in output.facts)
    assert "20,000원" in texts and "10,000원" not in texts
    assert "대표이사(전결)" in texts and "활동일지" in texts
    assert {"doc_id": "d2", "chunk_id": "d2:3"} in output.extra_chunks
    assert output.signals["docs"] == 1 and output.template == "rule"


# 2024년 기준이면 2011판(1만원)이 현행
def test_as_of_picks_old_version():
    output = run_block("2024년에 동호회지원금 얼마였어?")
    texts = "\n".join(fact.text for fact in output.facts)
    assert "10,000원" in texts and "20,000원" not in texts


# 비교 질문이면 두 판 모두 (상태 표시)
def test_history_keeps_both_versions():
    output = run_block("동호회지원금이 예전이랑 바뀌었어?")
    texts = "\n".join(fact.text for fact in output.facts)
    assert "대체된 이전 판" in texts and "현행" in texts and output.want_history


# 근거 청크에 이미 있는 청크는 출처로 다시 더하지 않는다
def test_extra_chunks_skip_search_evidence():
    output = run_block("동호회지원금 얼마?", chunk_ids=["d2:3"])
    assert all(extra["chunk_id"] != "d2:3" for extra in output.extra_chunks)


# 상충 관계가 있으면 상충 사실과 신호
def test_conflict_fact_and_signal():
    relations = RELATIONS + [{"s": "rule:d2:회원당월2만원", "p": "CONFLICTS_WITH", "o": "rule:d1:회원당월1만원",
                              "doc_id": "", "chunk_id": "", "quote": ""}]
    output = run_block("동호회지원금 얼마?", store=FakeGraphStore(relations=relations))
    assert output.signals["conflicts"] == 1
    assert any(fact.kind == "conflict" for fact in output.facts)


# 저장소가 죽으면 사실 없이 degraded
def test_store_failure_degrades():
    output = run_block("동호회지원금 얼마?", store=FakeGraphStore(fail=True))
    assert output.status == "degraded" and output.facts == [] and output.degraded == ["graph_store"]


# 아무 입구도 없으면 사실 없음
def test_no_entry_no_facts():
    output = run_block("오늘 날씨 어때?")
    assert output.facts == [] and output.extra_chunks == []


# [bong][2026-12-02] 사유로만 2025 판 기준에 닿아도, 같은 급부의 2011 판 기준을 더해 2024년 기준을 고른다 (O012)
def test_version_sibling_added_for_past_date():
    relations = [relation for relation in RELATIONS if relation["o"] != "rule:d1:회원당월1만원" or relation["p"] == "HAS_RULE"]
    relations = relations + [{"s": "rule:d2:회원당월2만원", "p": "TRIGGERED_BY", "o": "evt:동호회가입", "doc_id": "d2", "chunk_id": "d2:3", "quote": "가입"}]
    ENTITIES["evt:동호회가입"] = {"type": "Event", "name": "동호회가입", "props": {}}
    try:
        output = run_block("2024년에 동호회가입 회원 지원 얼마였어?", store=FakeGraphStore(relations=relations))
    finally:
        del ENTITIES["evt:동호회가입"]
    texts = "\n".join(fact.text for fact in output.facts)
    assert "회원 1인당 월 10,000원" in texts and "회원 1인당 월 20,000원" not in texts


# [bong][2026-12-02] 그래프 근거를 붙일지 — 규정 2개 · 연도 · 판 비교 · 열거 · 유형, 아니면 붙이지 않음
def test_graph_gate():
    assert graph_gate("당일치기 출장도 출장비 나와?", "single", {"docs": 1}) is None
    assert graph_gate("당일치기 출장도 출장비 나와?", "single", {"docs": 2}) == "docs"
    assert graph_gate("2023년에 한도 있었어?", "single", {"docs": 1}) == "time"
    assert graph_gate("예전이랑 같아?", "calc", {}) == "time"
    assert graph_gate("자녀 관련 지원금 전부 알려줘", "single", {}) == "enum"
    assert graph_gate("두 규정 차이", "compare", {}) == "qtype"
    assert graph_gate("휴가 며칠?", "single", {"conflicts": 1}) == "conflict"
