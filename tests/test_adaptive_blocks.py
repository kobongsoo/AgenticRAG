#----------------------------------------------------------------------
# 4단계 블록 단위 시험 (설계서 16.7) — 가짜 포트로 (모델 서버 없이)
# - QueryAnalyze : 검색 질의(이전 질문 붙이기) · J0 잡담 문턱 · J1 유형 고르기 · Jev 장애
# - Verify       : 문장 나누기 · 인용 근거로 J9 · 거절 답은 건너뜀
# - Generate     : direct 경로 · 빼야 할 문장 지시
#----------------------------------------------------------------------
import asyncio

from arag_core import Decision, Evidence, LLMResult, PortError
from arag_generate import Generate, GenerateInput
from arag_query import QueryAnalyze, QueryAnalyzeInput
from arag_verify import Verify, VerifyInput, split_sentences


#######################################################################################################
# 가짜 포트
#######################################################################################################
class FakeDecider:
    model_name = "fake"

    def __init__(self, p_values=None, choice_probs=None, fail:bool=False):
        self.p_values = list(p_values or [])
        self.choice_probs = choice_probs or {}
        self.fail = fail
        self.items_seen = []

    async def yesno_many(self, items):
        if self.fail:
            raise PortError("jev", "down")
        self.items_seen.extend(items)
        return [Decision(p_true=self.p_values.pop(0)) for _ in items]

    async def choice(self, state, question, options):
        if self.fail:
            raise PortError("jev", "down")
        return Decision(probs=self.choice_probs)


class FakeLLM:
    model_name = "fake"

    def __init__(self, texts):
        self.texts = list(texts)
        self.messages_seen = []

    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        self.messages_seen.append(messages)
        return LLMResult(text=self.texts.pop(0))


#======================================================================
# QueryAnalyze
#======================================================================

# 이전 질문 2개 + 현재 질문, J0 낮으면 잡담 아님, J1 은 확률 가장 높은 유형
def test_query_analyze_types():
    history = [{"q": "첫 질문", "a": "답1"}, {"q": "둘째 질문", "a": "답2"}, {"q": "셋째 질문", "a": "답3"}]
    decider = FakeDecider(p_values=[0.3], choice_probs={"A": 0.1, "C": 0.7, "E": 0.2})
    output = asyncio.run(QueryAnalyze(decider=decider).run(QueryAnalyzeInput(question="그럼 배우자는?", history=history)))
    assert output.query == "둘째 질문 셋째 질문 그럼 배우자는?"
    assert not output.is_chitchat and output.qtype == "calc"
    assert "최근 대화" in decider.items_seen[0][0]


# J0 가 문턱 이상이면 잡담
def test_query_analyze_chitchat():
    decider = FakeDecider(p_values=[0.93], choice_probs={"A": 1.0})
    output = asyncio.run(QueryAnalyze(decider=decider).run(QueryAnalyzeInput(question="안녕하세요")))
    assert output.is_chitchat


# Jev 가 죽으면 잡담 아님 · 유형 모름 (검색은 그대로 한다)
def test_query_analyze_failure():
    output = asyncio.run(QueryAnalyze(decider=FakeDecider(fail=True)).run(QueryAnalyzeInput(question="q")))
    assert output.status == "degraded" and not output.is_chitchat and output.qtype is None and output.query == "q"


#======================================================================
# Verify
#======================================================================

def make_evidence(eid:str, text:str)->Evidence:
    return Evidence(eid=eid, doc_id="d_a", doc_title="규정", chunk_ids=[f'd_a:{eid}'], text=text)


def test_split_sentences():
    assert split_sentences("휴가는 5일이다 [E1]. 경조금은 50만원이다 [E2].\n- 신청서 제출") == \
        ["휴가는 5일이다 [E1].", "경조금은 50만원이다 [E2].", "- 신청서 제출"]


# [bong][2026-12-01] 마침표 뒤에 단 인용은 앞 문장에 붙는다 (줄 끝 · 같은 줄 · 여러 개) — 문장 글은 answer 의 부분 문자열
def test_split_sentences_citation_after_period():
    answer = "숙박비는 1박분만 지급됩니다. [E3]\n부장 이하는 서울 70,000원입니다. [E5][E2] 초과분은 사전 승인을 받습니다. [E4, E1]"
    sentences = split_sentences(answer)
    assert sentences == ["숙박비는 1박분만 지급됩니다. [E3]", "부장 이하는 서울 70,000원입니다. [E5][E2]",
                         "초과분은 사전 승인을 받습니다. [E4, E1]"]
    for sentence in sentences:
        assert sentence in answer                                   # 조립기가 replace 로 지울 수 있게


# 마침표 뒤 인용도 그 근거로 판단한다 (근거 전체로 가지 않음)
def test_verify_citation_after_period():
    decider = FakeDecider(p_values=[0.9, 0.9])
    evidence = [make_evidence("E1", "출장 정의"), make_evidence("E3", "1박분만 지급"), make_evidence("E5", "서울 70,000원")]
    output = asyncio.run(Verify(decider=decider).run(VerifyInput(
        answer="숙박비는 1박분만 지급됩니다. [E3]\n부장 이하는 서울 70,000원입니다. [E5]", evidence=evidence)))
    assert [row["cited"] for row in output.sentences] == [["E3"], ["E5"]]
    assert "1박분만 지급" in decider.items_seen[0][0] and "출장 정의" not in decider.items_seen[0][0]
    assert "[E3]" not in decider.items_seen[0][0]


# 문장마다 인용한 근거로 판단, 낮은 문장은 failed
def test_verify_uses_cited_evidence():
    decider = FakeDecider(p_values=[0.9, 0.2])
    evidence = [make_evidence("E1", "휴가 5일"), make_evidence("E2", "경조금 50만원")]
    output = asyncio.run(Verify(decider=decider).run(VerifyInput(
        answer="휴가는 5일이다 [E1]. 경조금은 30만원이다 [E2].", evidence=evidence)))
    assert output.verdict == "fail" and output.failed == ["경조금은 30만원이다 [E2]."]
    assert "휴가 5일" in decider.items_seen[0][0] and "경조금 50만원" not in decider.items_seen[0][0]
    assert "[E1]" not in decider.items_seen[0][0]                # 인용 번호는 떼고 판단


# 거절 답은 검증하지 않는다
def test_verify_skips_refusal():
    decider = FakeDecider()
    output = asyncio.run(Verify(decider=decider).run(VerifyInput(
        answer="제공된 문서에서 해당 내용을 찾을 수 없습니다.", evidence=[make_evidence("E1", "x")])))
    assert output.verdict == "skipped" and decider.items_seen == []


#======================================================================
# Generate — direct · 빼야 할 문장
#======================================================================

def test_generate_direct_and_avoid():
    llm = FakeLLM(["안녕하세요!"])
    output = asyncio.run(Generate(llm=llm).run(GenerateInput(question="안녕", direct=True)))
    assert output.answer == "안녕하세요!" and not output.refused

    llm = FakeLLM(["휴가는 5일이다 [E1]."])
    asyncio.run(Generate(llm=llm).run(GenerateInput(question="q", evidence=[make_evidence("E1", "휴가 5일")],
                                                    avoid_sentences=["경조금은 30만원이다"])))
    user_content = llm.messages_seen[0][-1]["content"]
    assert "[빼야 할 문장]" in user_content and "경조금은 30만원이다" in user_content
