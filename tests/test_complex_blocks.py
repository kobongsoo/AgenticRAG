#----------------------------------------------------------------------
# 3단계 complex 블록 단위 시험 (설계서 16.7) — 가짜 포트로 (모델 서버 · DB 없이)
# - Summarize : 원문 통과 · quote/숫자 원문 대조 · 요약기 장애 시 원문 통과
# - Aggregate : 같은 사실 합치기 · LLM 주제 검증 · 상충(J5)
# - Reason    : 계산 재확인 · J7 로 missing 거르기 · 충분 판정
# - Replan    : 하위 질의 · J8 문서 좁히기
#----------------------------------------------------------------------
import asyncio
import json

from arag_aggregate import Aggregate, AggregateInput, claim_overlap
from arag_core import Decision, Evidence, Fact, LLMResult, Note, PortError
from arag_reason import Reason, ReasonConfig, ReasonInput, check_calc
from arag_replan import Replan, ReplanInput
from arag_summarize import Summarize, SummarizeInput


#######################################################################################################
# 가짜 포트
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


class FakeDecider:
    model_name = "fake"

    def __init__(self, p_values=None, choice_probs=None):
        self.p_values = list(p_values or [])        # 차례로 돌려줄 yes 확률
        self.choice_probs = choice_probs or {}
        self.items_seen = []

    async def yesno_many(self, items):
        self.items_seen.extend(items)
        return [Decision(p_true=self.p_values.pop(0)) for _ in items]

    async def choice(self, state, question, options):
        return Decision(probs=self.choice_probs)


def make_evidence(eid:str, text:str, tokens:int=500, rel:float=0.5)->Evidence:
    return Evidence(eid=eid, doc_id="d_a", doc_title="경조사규정", chunk_ids=[f'd_a:{eid}'], text=text,
                    tokens=tokens, rel=rel)


TABLE_TEXT = "[경조사규정 > 지급]\n| 구분 | 휴가 | 경조금 |\n|---|---|---|\n| 본인 결혼 | 5 | 500,000 |"


#======================================================================
# Summarize
#======================================================================

# 짧고 확실한 근거는 LLM 없이 원문 통과
def test_summarize_passthrough():
    llm = FakeLLM([])
    output = asyncio.run(Summarize(llm=llm).run(SummarizeInput(
        question="q", evidence=[make_evidence("E1", TABLE_TEXT, tokens=100, rel=0.9)])))
    assert output.notes[0].passthrough and llm.calls == 0


# quote 가 원문에 없으면 사실을 버리고, 원문에 없는 숫자도 버린다
def test_summarize_verifies_quote_and_numbers():
    llm_answer = json.dumps({
        "facts": [{"claim": "본인 결혼 경조금은 50만원", "quote": "본인 결혼 | 5 | 500,000"},   # 표 칸 기호 없이도 통과
                  {"claim": "배우자 결혼은 30만원", "quote": "배우자 결혼 300,000"}],          # 원문에 없음
        "numbers": ["500,000원", "300,000원"],
    }, ensure_ascii=False)
    output = asyncio.run(Summarize(llm=FakeLLM([llm_answer])).run(SummarizeInput(
        question="q", evidence=[make_evidence("E1", TABLE_TEXT)])))
    note = output.notes[0]
    assert [fact.claim for fact in note.facts] == ["본인 결혼 경조금은 50만원"]
    assert note.numbers == ["500,000원"]
    assert len(note.rejected) == 2


# [bong][2026-12-01] 쪽 번호는 LLM 에 묻지 않는다 — 스키마에 page 가 없고, LLM 이 써도 무시하고 근거의 page_from 을 씀
def test_summarize_page_from_evidence():
    from arag_summarize import NOTE_JSON_SCHEMA
    assert "page" not in NOTE_JSON_SCHEMA["properties"]["facts"]["items"]["properties"]

    llm_answer = json.dumps({"facts": [{"claim": "본인 결혼 경조금은 50만원", "quote": "본인 결혼 | 5 | 500,000",
                                        "page": 25}]}, ensure_ascii=False)       # 지어낸 쪽 번호
    evidence = make_evidence("E1", TABLE_TEXT)
    evidence.page_from = 3
    evidence.page_to = 4
    output = asyncio.run(Summarize(llm=FakeLLM([llm_answer])).run(SummarizeInput(question="q", evidence=[evidence])))
    assert output.notes[0].facts[0].page == 3

    no_page_evidence = make_evidence("E2", TABLE_TEXT)                          # 쪽 번호 없는 문서 (docx · hwp …)
    output = asyncio.run(Summarize(llm=FakeLLM([llm_answer])).run(SummarizeInput(question="q",
                                                                                evidence=[no_page_evidence])))
    assert output.notes[0].facts[0].page is None


# 요약기가 죽으면 원문 통과 + degraded
def test_summarize_failure_passthrough():
    output = asyncio.run(Summarize(llm=FakeLLM([], fail=True)).run(SummarizeInput(
        question="q", evidence=[make_evidence("E1", TABLE_TEXT)])))
    assert output.notes[0].passthrough and output.degraded == ["no_summarizer"]


#----------------------------------------------------------------------
# [bong][2026-12-15] 출력이 max_tokens 에서 잘리면 빈 노트가 아니라 원문 통과
# => 잘린 JSON 에서 extract_json 이 안쪽 사실 {claim, quote} 하나를 돌려줘 사실 0개 노트가 되던 버그
#----------------------------------------------------------------------
class TruncatedLLM(FakeLLM):
    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        self.calls += 1
        return LLMResult(text=self.texts.pop(0), tokens_in=10, tokens_out=400, finish_reason="length")


def test_summarize_truncated_passthrough():
    # 사실 두 개를 쓰다가 두 번째 사실 중간에서 잘린 응답 (바깥 { } 가 닫히지 않음)
    truncated_answer = ('```json\n{"facts": [{"claim": "본인 결혼 경조금은 50만원", "quote": "본인 결혼 | 5 | 500,000"},'
                        ' {"claim": "본인 결혼 휴가는 5일", "quote": "본인 결')
    llm = TruncatedLLM([truncated_answer])
    output = asyncio.run(Summarize(llm=llm).run(SummarizeInput(
        question="q", evidence=[make_evidence("E1", TABLE_TEXT)])))
    note = output.notes[0]
    assert llm.calls == 1
    assert note.passthrough                                 # 근거를 잃지 않고 원문으로 넘김
    assert note.facts == []
    assert note.rejected[0]["reason"] == "JSON 잘림(length)"
    assert output.degraded == ["truncated"]


#======================================================================
# Aggregate
#======================================================================

def make_note(eid:str, facts:list)->Note:
    return Note(eid=eid, facts=[Fact(claim=claim, quote=quote, eids=[eid]) for claim, quote in facts])


# 같은 quote 는 합치고(출처 둘), 다른 근거의 숫자 다른 쌍은 J5 로 상충
def test_aggregate_merge_and_conflict():
    notes = [make_note("E1", [("휴가 30일", "휴가는 30일"), ("신청서 제출", "신청서")]),
             make_note("E2", [("휴가 30일", "휴가는 30일"), ("휴가 7일", "휴가는 7일")])]
    decider = FakeDecider(p_values=[0.9])
    output = asyncio.run(Aggregate(decider=decider, llm=None).run(AggregateInput(question="q", notes=notes)))
    assert [fact.fid for fact in output.facts] == ["F1", "F2", "F3"]
    assert output.facts[0].eids == ["E1", "E2"]
    assert len(output.conflicts) == 1 and {output.conflicts[0].a, output.conflicts[0].b} == {"F1", "F3"}


# LLM 주제 묶기 — 없는 번호는 버리고 빠진 사실은 '기타'
def test_aggregate_llm_topics_validated():
    facts = [(f'사실{index}', f'원문{index}') for index in range(8)]
    notes = [make_note("E1", facts)]
    llm_answer = json.dumps({"topics": [{"name": "가", "facts": ["F1", "F2", "F99"]}, {"name": "나", "facts": ["F2", "F3"]}]})
    output = asyncio.run(Aggregate(decider=None, llm=FakeLLM([llm_answer])).run(AggregateInput(question="q", notes=notes)))
    topic_map = {topic.name: topic.fact_ids for topic in output.topics}
    assert topic_map["가"] == ["F1", "F2"] and topic_map["나"] == ["F3"]
    assert topic_map["기타"] == ["F4", "F5", "F6", "F7", "F8"]


#======================================================================
# Reason
#======================================================================

def test_check_calc():
    assert check_calc("500,000 + 200,000 = 700,000")[:2] == (True, 700000.0)
    assert check_calc("15 × 2 = 25 (틀림)")[:2] == (False, 30.0)
    assert check_calc("근속 가산 없음")[:2] == (None, None)
    assert check_calc("__import__('os') = 1")[:2] == (None, None)        # 사칙연산이 아니면 계산하지 않음


# [bong][2026-12-01] 이어진 식 — 마디마다 확인, 천 단위 쉼표는 자르지 않음, 앞 결과가 다음 식 첫 숫자로 이어짐 (A026)
def test_check_calc_chains():
    assert check_calc("20*2=40, 40/8=5, 5*1600=8000, 8000*22=176000")[:2] == (True, 176000.0)
    assert check_calc("40km ÷ 8km = 5L × 1,600원 = 8,000원")[:2] == (True, 8000.0)
    assert check_calc("20*2=40, 40/8=6, 6*1600=9600")[0] is False          # 가운데 마디가 틀림


# [bong][2026-12-01] 식은 맞는데 결론 문장에 다른 값을 쓰면 틀림 (A026: 식 176,000 · 결론 17,600)
def test_reason_flags_claim_value_mismatch():
    llm_answer = json.dumps({"answerable": True, "conclusions": [
        {"claim": "월 유류비는 17,600원이다", "because": ["E1"], "calc": "20*2=40, 40/8=5, 5*1600=8000, 8000*22=176000"}]},
        ensure_ascii=False)
    output = asyncio.run(Reason(decider=FakeDecider(p_values=[0.8]), llm=FakeLLM([llm_answer])).run(ReasonInput(
        question="q", evidence=[make_evidence("E1", TABLE_TEXT)])))
    conclusion = output.reasoning.conclusions[0]
    assert conclusion["calc_ok"] is False and conclusion["calc_value"] == 176000.0


# [bong][2026-12-01] J6 입력에 모든 근거의 앞부분이 들어간다 (앞 근거가 길어도 — B019)
def test_reason_judge_sees_every_evidence():
    long_first = make_evidence("E1", "가" * 5000)
    gold_last = make_evidence("E2", "별표5 전무이상 임원 C(이등석)")
    decider = FakeDecider(p_values=[0.7])
    asyncio.run(Reason(decider=decider, llm=None, cfg=ReasonConfig(balanced_judge_context=True)).run(
        ReasonInput(question="q", evidence=[long_first, gold_last])))
    j6_state = decider.items_seen[0][0]
    assert "별표5 전무이상 임원" in j6_state


# J6 높음 + LLM 이 missing 을 말했지만 J7 이 근거에 있다고 하면 충분
def test_reason_missing_filtered_by_j7():
    llm_answer = json.dumps({"answerable": True,
                             "conclusions": [{"claim": "총 70만원", "because": ["E1"], "calc": "50+20=70"}],
                             "missing": ["회갑 경조금"], "plan": "합산", "conflict_policy": ""}, ensure_ascii=False)
    decider = FakeDecider(p_values=[0.8, 0.9])          # J6 0.8, J7 0.9(근거에 있음)
    output = asyncio.run(Reason(decider=decider, llm=FakeLLM([llm_answer])).run(ReasonInput(
        question="q", evidence=[make_evidence("E1", TABLE_TEXT)])))
    assert output.sufficient
    assert output.reasoning.missing == []
    assert output.reasoning.conclusions[0]["calc_ok"] is True


# JSON 을 못 꺼내면 1회 다시
def test_reason_retries_bad_json():
    good = json.dumps({"answerable": False, "conclusions": [], "missing": ["항목"]}, ensure_ascii=False)
    llm = FakeLLM(["생각해 보면…", good])
    decider = FakeDecider(p_values=[0.3, 0.1])          # J6 0.3, J7 0.1(진짜 빠짐)
    output = asyncio.run(Reason(decider=decider, llm=llm).run(ReasonInput(
        question="q", evidence=[make_evidence("E1", TABLE_TEXT)])))
    assert llm.calls == 2 and not output.sufficient and output.reasoning.missing == ["항목"]


#======================================================================
# Replan
#======================================================================

def test_replan_queries_and_doc_filter():
    cards = [{"doc_id": "d_1", "title": "경조사", "card": "…"}, {"doc_id": "d_2", "title": "출장", "card": "…"},
             {"doc_id": "d_3", "title": "학자금", "card": "…"}]
    decider = FakeDecider(choice_probs={"A": 0.1, "B": 0.85, "C": 0.05})
    output = asyncio.run(Replan(decider=decider).run(ReplanInput(query="q", missing=["회갑"], doc_cards=cards)))
    assert output.queries == ["q 회갑"]
    assert output.doc_filter == ["d_2", "d_1"]           # 1위 B, 2위 A (0.1 ≥ 0.05)


# [bong][2026-12-01] J5 후보 좁히기 — 같은 항목(낱말 겹침)만 판단, 엉뚱한 쌍은 Jev 에 보내지 않음
def test_aggregate_conflict_needs_same_item():
    assert claim_overlap("본인 결혼 휴가 5일", "본인 결혼 휴가 7일") == 1.0
    notes = [make_note("E1", [("본인 결혼 경조금 500,000원", "본인 결혼 500,000")]),
             make_note("E2", [("음식물 선물 합산 한도 100,000원", "합산 10만원")])]
    decider = FakeDecider(p_values=[])
    output = asyncio.run(Aggregate(decider=decider, llm=None).run(AggregateInput(question="q", notes=notes)))
    assert output.conflicts == [] and decider.items_seen == []


# [bong][2026-12-01] A6 — 계산이 틀린 결론은 g3 에서 틀린 값을 빼고 계산 확인 값으로
def test_generate_drops_wrong_calc_in_g3():
    from arag_core import Reasoning
    from arag_generate import Generate
    reasoning = Reasoning(conclusions=[{"claim": "월 유류비는 12,320원", "because": ["E1"],
                                        "calc": "20*2/8*1600*22=12320", "calc_ok": False, "calc_value": 176000.0}])
    g3_text = Generate._format_reasoning(reasoning, drop_wrong_calc=True)
    g2_text = Generate._format_reasoning(reasoning, drop_wrong_calc=False)
    assert "12,320" not in g3_text and "176000" in g3_text
    assert "12,320" in g2_text


# [bong][2026-12-01] 계산 결론이 있을 때만 계산 지시를 덧붙인다 (A026)
def test_generate_adds_calc_instruction_only_with_calc():
    from arag_core import Reasoning
    from arag_generate import Generate, GenerateInput
    with_calc = Reasoning(conclusions=[{"claim": "월 176,000원", "because": ["E1"], "calc": "8000*22=176000", "calc_ok": True}])
    without_calc = Reasoning(conclusions=[{"claim": "위임할 수 없다", "because": ["E1"], "calc": "", "calc_ok": None}])
    assert Generate._has_calc(with_calc) and not Generate._has_calc(without_calc) and not Generate._has_calc(None)
