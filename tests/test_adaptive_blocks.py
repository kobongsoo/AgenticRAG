#----------------------------------------------------------------------
# 4단계 블록 단위 시험 (설계서 16.7) — 가짜 포트로 (모델 서버 없이)
# - QueryAnalyze : 검색 질의(이전 질문 붙이기) · J0 잡담 문턱 · J1 유형 고르기 · Jev 장애
#                  · [bong][2026-12-07] 후속 질문 판정(J_FOLLOW) — 이어서 묻는 질문일 때만 앞 질문을 붙임
#                  · [bong][2026-12-07] 잡담 보강(J_SELF · J_META) — 정체 · 사용법 질문도 잡담으로
# - Verify       : 문장 나누기 · 인용 근거로 J9 · 거절 답은 건너뜀
# - Generate     : direct 경로 · 빼야 할 문장 지시
#----------------------------------------------------------------------
import asyncio

from arag_core import Decision, Evidence, LLMResult, PortError
from arag_generate import Generate, GenerateInput
from arag_query import (J_FOLLOW_QUESTION, J_META_QUESTION, J_SELF_QUESTION, QueryAnalyze, QueryAnalyzeConfig,
                        QueryAnalyzeInput)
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


#----------------------------------------------------------------------
# [bong][2026-12-07] 후속 판정 방식 설정 (follow_up, 문턱 0.2)
#----------------------------------------------------------------------
FOLLOW_CONFIG = QueryAnalyzeConfig(history_mode="follow_up", follow_up_threshold=0.2)
FOLLOW_HISTORY = [{"q": "동호회 최소 인원은?", "a": "5명입니다."}, {"q": "동호회 지원금은?", "a": "월 1만원입니다."}]


# 이어서 묻는 질문(J_FOLLOW ≥ 0.2)이면 앞 질문을 붙이고, 판정은 J0 와 같은 요청에 들어간다
def test_query_follow_up_keeps_history():
    decider = FakeDecider(p_values=[0.1, 0.45], choice_probs={"A": 1.0})          # [J0, J_FOLLOW]
    block = QueryAnalyze(decider=decider, cfg=FOLLOW_CONFIG)
    output = asyncio.run(block.run(QueryAnalyzeInput(question="그럼 신청은 어디서 해?", history=FOLLOW_HISTORY)))
    assert output.query == "동호회 최소 인원은? 동호회 지원금은? 그럼 신청은 어디서 해?"
    assert output.history_used and output.follow_up_p == 0.45
    assert output.jev_calls == 2                                                   # 요청 수는 그대로
    follow_state, follow_question = decider.items_seen[1]
    assert follow_question == J_FOLLOW_QUESTION
    assert "사용자: 동호회 지원금은?" in follow_state and "5명입니다" not in follow_state   # 판정 입력엔 답을 안 넣음


# 주제가 바뀐 질문(J_FOLLOW < 0.2)이면 지금 질문만으로 검색
def test_query_follow_up_drops_history():
    decider = FakeDecider(p_values=[0.1, 0.05], choice_probs={"A": 1.0})
    block = QueryAnalyze(decider=decider, cfg=FOLLOW_CONFIG)
    output = asyncio.run(block.run(QueryAnalyzeInput(question="Mpower 파일 암호화 알고리즘 뭐 씀?", history=FOLLOW_HISTORY)))
    assert output.query == "Mpower 파일 암호화 알고리즘 뭐 씀?"
    assert not output.history_used and output.follow_up_p == 0.05


# 첫 질문(앞 대화 없음)은 판정하지 않는다 — J0 하나만
def test_query_follow_up_skipped_without_history():
    decider = FakeDecider(p_values=[0.1], choice_probs={"A": 1.0})
    output = asyncio.run(QueryAnalyze(decider=decider, cfg=FOLLOW_CONFIG).run(QueryAnalyzeInput(question="첫 질문")))
    assert len(decider.items_seen) == 1 and output.follow_up_p is None and not output.history_used


# always 방식(예전)은 판정 없이 늘 붙인다
def test_query_always_mode_no_follow_check():
    decider = FakeDecider(p_values=[0.1], choice_probs={"A": 1.0})
    output = asyncio.run(QueryAnalyze(decider=decider).run(QueryAnalyzeInput(question="새 주제 질문", history=FOLLOW_HISTORY)))
    assert len(decider.items_seen) == 1
    assert output.query == "동호회 최소 인원은? 동호회 지원금은? 새 주제 질문"


# simple · complex 용 make_query — J_FOLLOW 하나만, 낮으면 지금 질문만
def test_query_make_query_drops_history():
    decider = FakeDecider(p_values=[0.03])
    output = asyncio.run(QueryAnalyze(decider=decider, cfg=FOLLOW_CONFIG).make_query(
        question="Mpower 파일 암호화 알고리즘 뭐 씀?", history=FOLLOW_HISTORY))
    assert output.query == "Mpower 파일 암호화 알고리즘 뭐 씀?" and output.jev_calls == 1


# Jev 가 죽으면 예전처럼 앞 질문을 붙인 채로 (멀티턴을 놓치지 않는 쪽)
def test_query_make_query_failure_keeps_history():
    output = asyncio.run(QueryAnalyze(decider=FakeDecider(fail=True), cfg=FOLLOW_CONFIG).make_query(
        question="그럼 신청은?", history=FOLLOW_HISTORY))
    assert output.status == "degraded" and output.history_used
    assert output.query == "동호회 최소 인원은? 동호회 지원금은? 그럼 신청은?"


# 새 주제의 첫 질문(topic_start)보다 앞 질문은 붙이지 않는다
def test_query_stops_at_topic_start():
    history = [{"q": "동호회 지원금은?", "a": "…", "topic_start": False},
               {"q": "Mpower 암호화는?", "a": "…", "topic_start": True}]
    decider = FakeDecider(p_values=[0.1, 0.6], choice_probs={"A": 1.0})
    output = asyncio.run(QueryAnalyze(decider=decider, cfg=FOLLOW_CONFIG).run(
        QueryAnalyzeInput(question="그럼 그 키는?", history=history)))
    assert output.query == "Mpower 암호화는? 그럼 그 키는?"
    assert "동호회" not in decider.items_seen[1][0]                 # 판정 입력에도 안 넣음


#----------------------------------------------------------------------
# [bong][2026-12-07] 잡담 보강 판정 (J_SELF 0.3 · J_META 0.4)
#----------------------------------------------------------------------
CHIT_CONFIG = QueryAnalyzeConfig(self_threshold=0.3, meta_threshold=0.4)


# J0 는 낮아도 J_SELF 가 문턱 이상이면 잡담 — 판정은 J0 와 같은 요청, 입력은 질문만
def test_query_chitchat_by_self():
    decider = FakeDecider(p_values=[0.25, 0.62, 0.3], choice_probs={"A": 1.0})    # [J0, J_SELF, J_META]
    output = asyncio.run(QueryAnalyze(decider=decider, cfg=CHIT_CONFIG).run(QueryAnalyzeInput(question="넌 누구야?")))
    assert output.is_chitchat and output.chitchat_by == "J_SELF"
    assert output.self_p == 0.62 and output.meta_p == 0.3 and output.jev_calls == 2
    assert decider.items_seen[1] == ("질문: 넌 누구야?", J_SELF_QUESTION)
    assert decider.items_seen[2] == ("질문: 넌 누구야?", J_META_QUESTION)


# J_META 만 문턱 이상이어도 잡담
def test_query_chitchat_by_meta():
    decider = FakeDecider(p_values=[0.35, 0.1, 0.45], choice_probs={"A": 1.0})
    output = asyncio.run(QueryAnalyze(decider=decider, cfg=CHIT_CONFIG).run(QueryAnalyzeInput(question="수고했어")))
    assert output.is_chitchat and output.chitchat_by == "J_META"


# 셋 다 문턱 아래면 잡담 아님 (회사 질문)
def test_query_not_chitchat_when_all_low():
    decider = FakeDecider(p_values=[0.55, 0.23, 0.32], choice_probs={"A": 1.0})   # 평가 질문 최댓값 근처
    output = asyncio.run(QueryAnalyze(decider=decider, cfg=CHIT_CONFIG).run(QueryAnalyzeInput(question="경조사 휴가는?")))
    assert not output.is_chitchat and output.chitchat_by is None


# 후속 판정과 함께 — 보낸 순서 [J0, J_FOLLOW, J_SELF, J_META] 대로 확률을 꺼낸다
def test_query_follow_and_chitchat_order():
    cfg = QueryAnalyzeConfig(history_mode="follow_up", follow_up_threshold=0.2, self_threshold=0.3, meta_threshold=0.4)
    decider = FakeDecider(p_values=[0.1, 0.05, 0.7, 0.2], choice_probs={"A": 1.0})
    output = asyncio.run(QueryAnalyze(decider=decider, cfg=cfg).run(
        QueryAnalyzeInput(question="넌 무슨 일 하는 에이전트야?", history=FOLLOW_HISTORY)))
    assert output.follow_up_p == 0.05 and not output.history_used
    assert output.self_p == 0.7 and output.chitchat_by == "J_SELF"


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
