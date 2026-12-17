#----------------------------------------------------------------------
# 멀티턴 새 주제 · 질의 다시 쓰기 · 생성 정보 시험 (2026-12-17)
# - 실행 : .venv/bin/python -m pytest -q tests/test_topic_shift.py
# - 학자금 2턴(둘 다 거절) 뒤 "할아버지 돌아가시면 유급휴가?" 를 앞 거절 답 때문에 따라 거절하던 문제의 수정
#----------------------------------------------------------------------
import asyncio
from types import SimpleNamespace

from arag_core.contracts import LLMResult
from arag_app.pipeline import Pipeline, is_new_topic, is_usable_rewrite
from arag_generate.block import GenerateOutput


#----------------------------------------------------------------------
# 새 주제 판정 — 후속 판정을 했고 "아님" 일 때만 True
#----------------------------------------------------------------------
def test_is_new_topic():
    history = [{"q": "유치원은 지원하나?", "a": "제공된 문서에서 해당 내용을 찾을 수 없습니다."}]
    # 판정 결과 이어진 질문 아님 → 새 주제
    assert is_new_topic(history=history, follow_up_p=0.19, history_used=False) is True
    # 이어진 질문 → 새 주제 아님
    assert is_new_topic(history=history, follow_up_p=0.8, history_used=True) is False
    # 판정을 못 함(Jev 실패 · 설정상 안 함) → 예전처럼 이어진 것으로
    assert is_new_topic(history=history, follow_up_p=None, history_used=False) is False
    # 앞 대화가 없음 → 새 주제 아님 (뺄 것이 없음)
    assert is_new_topic(history=[], follow_up_p=0.1, history_used=False) is False


#----------------------------------------------------------------------
# 질의 다시 쓰기 결과 거르기 — 지시문을 베낀 JSON 은 버림
#----------------------------------------------------------------------
def test_is_usable_rewrite():
    assert is_usable_rewrite("조부모 사망 시 경조휴가 일수") is True
    assert is_usable_rewrite("") is False
    assert is_usable_rewrite('{"query": "구어체·일상어는 회사 규정에 쓰일 말로 바꾼다."') is False   # 실제로 나온 출력
    assert is_usable_rewrite("구어체 · 일상어는 회사 규정에 쓰일 말로 바꾼다.") is False
    assert is_usable_rewrite('["유치원 지원"]') is False


#----------------------------------------------------------------------
# 다시 쓰기 모델 고르기 · 이전 질문 규칙 — 시험용 가짜 조립
#----------------------------------------------------------------------
class RecordLLM:
    def __init__(self, text:str):
        self.text = text
        self.prompts:list = []           # 받은 user 글 (이전 질문이 들어갔는지 보려고)

    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        self.prompts.append(messages[-1]["content"])
        return LLMResult(text=self.text, finish_reason="stop", tokens_out=5)


class FakeQuery:
    # QueryAnalyze._recent_questions 와 같은 규칙 — topic_start 턴 앞은 안 넣음 (최근 2개)
    def _recent_questions(self, history:list)->list:
        recent_questions:list = []
        for turn in reversed(history):
            if len(recent_questions) >= 2:
                break
            recent_questions.insert(0, turn.get("q", ""))
            if turn.get("topic_start", False):
                break
        return recent_questions


def make_rewrite_pipeline(large_text:str, small_text:str, rewrite_llm:str|None):
    pipeline = Pipeline.__new__(Pipeline)                 # 서버 연결 없이 필요한 칸만 채움
    pipeline.generate = SimpleNamespace(llm=RecordLLM(large_text))
    pipeline.summarize = SimpleNamespace(llm=RecordLLM(small_text))
    pipeline.query = FakeQuery()
    pipeline.routing_config = {}
    if rewrite_llm is not None:
        pipeline.routing_config["rewrite_llm"] = rewrite_llm
    return pipeline


def test_rewrite_uses_large_llm_when_set():
    pipeline = make_rewrite_pipeline(large_text="조부모 사망 경조휴가", small_text='{"query": "구어체"}', rewrite_llm="large")
    counts = {"qwen_large": 0, "qwen_small": 0}
    rewritten = asyncio.run(pipeline._rewrite_query(question="할아버지 돌아가시면 휴가?", history=[], counts=counts))
    assert rewritten == "조부모 사망 경조휴가"
    assert counts == {"qwen_large": 1, "qwen_small": 0}


def test_rewrite_small_llm_garbage_is_dropped():
    pipeline = make_rewrite_pipeline(large_text="x", small_text='{"query": "구어체·일상어는 …"}', rewrite_llm=None)   # 기본 = small
    counts = {"qwen_large": 0, "qwen_small": 0}
    rewritten = asyncio.run(pipeline._rewrite_query(question="유치원은 지원하나?", history=[], counts=counts))
    assert rewritten == ""                                  # 버리고 원 질의만 쓰게
    assert counts["qwen_small"] == 1


def test_rewrite_previous_questions_follow_topic_start():
    pipeline = make_rewrite_pipeline(large_text="질의", small_text="", rewrite_llm="large")
    history = [{"q": "대학생 입학 지원금 있나?", "a": "…", "topic_start": True},
               {"q": "출장 숙박비 한도는?", "a": "…", "topic_start": True},
               {"q": "그럼 부장은?", "a": "…", "topic_start": False}]
    asyncio.run(pipeline._rewrite_query(question="임원은?", history=history, counts={"qwen_large": 0}))
    prompt = pipeline.generate.llm.prompts[0]
    assert "출장 숙박비 한도는? / 그럼 부장은?" in prompt
    assert "대학생" not in prompt                          # 새 주제 앞 질문은 안 넣음


#----------------------------------------------------------------------
# 생성 정보 — LLM 을 안 부른 답(근거 없음 거절)은 None
#----------------------------------------------------------------------
def test_generation_none_without_llm_call():
    no_llm_output = GenerateOutput(answer="제공된 문서에서 해당 내용을 찾을 수 없습니다.", refused=True, llm_calls=0)
    result = Pipeline._base_result(query_text="q", hits=[], evidence=[], judged=[], generate_output=no_llm_output,
                                   timings={}, degraded=[], counts=Pipeline._empty_counts())
    assert result["generation"] is None

    llm_output = GenerateOutput(answer="3일 [E1]", llm_calls=1, tokens_out=10, ttft_ms=200.0, tps=40.0, model="m")
    result = Pipeline._base_result(query_text="q", hits=[], evidence=[], judged=[], generate_output=llm_output,
                                   timings={}, degraded=[], counts=Pipeline._empty_counts())
    assert result["generation"]["model"] == "m" and result["generation"]["tokens_out"] == 10


#----------------------------------------------------------------------
# 이전 대화의 거절 답은 프롬프트에서 빼고 질문만 남김
#----------------------------------------------------------------------
def test_generate_history_skips_refusal_answer():
    from arag_generate import Generate, GenerateConfig, GenerateInput
    from arag_generate.block import is_refusal_answer
    assert is_refusal_answer("제공된 문서에서 해당 내용을 찾을 수 없습니다.") is True
    assert is_refusal_answer("제공된 문서에서 대학생 입학 시 지원금에 해당하는 내용은 찾을 수 없습니다.\n\n학자금은 …") is True
    assert is_refusal_answer("조부모 사망 시 3일입니다 [E1].") is False

    history = [{"q": "대학생 입학 지원금 있나?", "a": "제공된 문서에서 해당 내용을 찾을 수 없습니다."},
               {"q": "출산 휴가는?", "a": "10일입니다 [E1]."}]
    block = Generate(llm=RecordLLM("x"), cfg=GenerateConfig())
    content = block._make_user_content(GenerateInput(question="할아버지 돌아가시면?", history=history))
    assert "사용자: 대학생 입학 지원금 있나?" in content          # 질문은 남김
    assert "찾을 수 없습니다" not in content                     # 거절 답은 뺌
    assert "도우미: 10일입니다 [E1]." in content                  # 보통 답은 그대로

    keep_block = Generate(llm=RecordLLM("x"), cfg=GenerateConfig(history_skip_refusal=False))
    keep_content = keep_block._make_user_content(GenerateInput(question="q", history=history))
    assert "찾을 수 없습니다" in keep_content                     # 끄면 예전과 같음
