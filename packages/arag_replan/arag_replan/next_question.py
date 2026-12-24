#----------------------------------------------------------------------
# NextQuestion 블록 (AR-018) — 답에 필요한데 근거로 확인되지 않은 단계 하나를 묻는 '다음 질문' 만들기
#   1) 답 생성 모델에게 질문 · 지금까지의 근거 · 이미 찾아본 질문을 주고 단계(steps)와 다음 질문을 JSON 으로 받음
#   2) 쓸 수 없는 질문은 버림 (앞서 물은 것과 같음 · 사용자에게 되물음 · JSON 아님)
# - 필요한 포트 : LLM
# - 검색은 하지 않는다 => 만든 질문으로 찾고 근거를 고르는 일은 조립기(pipeline) 몫
# - 측정 : report/AR018_US1b_모델질문효과_평가보고서_20261224.md (지시문 v2)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = NextQuestion(llm=qwen_large)
# output = await block.run(NextQuestionInput(question="차장인데 베트남 출장 숙박비 상한은?", evidence=evidence))
# output.next_question = "해외출장여비 국가 등급에서 베트남은 어느 등급에 속하는가?"  ('' 이면 더 찾을 것 없음)
#--------------------------------------------------------------------------------
import asyncio
import json
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import Contract, Evidence
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER
from arag_core.textutil import normalize_for_match

__all__ = ["NEXT_QUESTION_PROMPT", "NextQuestionConfig", "NextQuestionInput", "NextQuestionOutput", "NextQuestion"]

BLOCK_VERSION = "0.1.0"

# 지시문 => US1b 에서 연습용 10문항으로 정하고 시험용 29문항에서 통과한 v2 그대로 (예시는 평가 문항에 없는 도서관 이야기)
NEXT_QUESTION_PROMPT = """너는 문서 검색을 돕는다. 답을 쓰지 말고, [질문]에 답하는 데 꼭 필요한데 [근거]에 아직 없는 것이 있는지 보아라.

1. 답에 꼭 필요한 단계만 1~3개로 나눠라. 질문이 어떤 대상을 돌려 말했거나, 대상이 어느 분류 · 등급에 드는지 알아야 하면 그것을 확인하는 것이 앞 단계다. 더 자세한 목록 · 예외 · 다른 제도처럼 없어도 답할 수 있는 것은 단계가 아니다.
2. need 는 20자 안으로 짧게 쓴다. found 는 그 내용이 [근거]에 직접 적혀 있으면 근거 번호 하나, 없으면 "없음"만 쓴다. 상식으로 알거나 짐작한 것은 "없음"이다.
3. "없음"인 단계 중 가장 앞의 것 하나를 next_question 에 짧은 질문으로 써라.
   - 그 글만 읽어도 뜻이 통하게, 질문에 나온 사업 · 제품 · 제도 이름을 넣어라. "이 사업", "그 회의"처럼 쓰지 마라.
   - 앞 단계에서 확인한 이름이 있으면 그 이름으로 바꿔 써라.
   - 사용자에게 되묻지 마라. [이미 찾아본 질문]과 같은 것을 말만 바꿔 다시 묻지 마라. 그런 것뿐이면 ""로 두어라.
4. 꼭 필요한 단계가 모두 근거에 있으면 next_question 은 ""다.

예) 질문 "잡지를 잃어버리면 며칠 안에 신고해야 해?", 근거에 "특별자료는 3일, 일반자료는 7일 안에 신고"만 있음
{"steps": [{"need": "잡지의 자료 구분", "found": "없음"}, {"need": "분실 신고 기한", "found": "E1"}], "next_question": "도서관 자료 구분에서 잡지는 어떤 자료에 속하는가?"}
예) 질문 "도서관 회원증 재발급 비용은?", 근거에 "재발급 수수료는 2천원"이 있음
{"steps": [{"need": "재발급 비용", "found": "E1"}], "next_question": ""}

JSON 하나만 출력하라."""

# 사용자에게 되묻는 질문에 나오는 말 => 문서에서 찾을 수 없으므로 버림
ASK_BACK_WORDS = ["질문자", "사용자", "귀하", "당신"]


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class NextQuestionConfig:
    max_tokens:int = 500                # 출력 토큰 상한 (보통 30~100)
    prompt:str = NEXT_QUESTION_PROMPT   # 지시문


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class NextQuestionInput(Contract):
    schema_: Literal["arag.next_question_in/0"] = Field("arag.next_question_in/0", alias="schema")
    question: str                           # 원래 질문 (멀티턴이면 이전 질문을 붙인 질의)
    evidence: list[Evidence] = []           # 지금까지의 근거 (비어 있어도 됨)
    asked: list[str] = []                   # 이미 찾아본 다음 질문


class NextQuestionOutput(Contract):
    schema_: Literal["arag.next_question_out/0"] = Field("arag.next_question_out/0", alias="schema")
    status: Literal["ok", "error"] = "ok"   # error = 모델이 실패했거나 답을 읽을 수 없음 → 조립기는 지금 방식대로 이어 감
    error: str | None = None
    next_question: str = ""                 # '' = 더 찾을 것 없음 (dropped 가 있으면 버린 것)
    dropped: str = ""                       # 버린 이유 'same_question' | 'ask_back'
    steps: list[dict] = []                  # 모델이 나눈 단계 [{"need", "found"}] (실행 기록용)
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


#######################################################################################################
# NextQuestion 블록
#######################################################################################################
class NextQuestion:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : llm = LLM 포트 (답 생성 모델)
    # -option : cfg = NextQuestionConfig, recorder
    #------------------------------------------------------------------
    def __init__(self, llm, cfg:NextQuestionConfig|None=None, recorder=NOOP_RECORDER):
        assert llm is not None, f'llm is empty'
        if cfg is None:
            cfg = NextQuestionConfig()
        self.llm = llm
        self.cfg = cfg
        self.recorder = recorder

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "next_question", "version": BLOCK_VERSION,
                "input": "arag.next_question_in/0", "output": "arag.next_question_out/0",
                "ports": {"required": ["LLM"], "optional": ["Recorder"]}}

    #------------------------------------------------------------------
    # 실행
    # -in : inp = NextQuestionInput
    # -out: NextQuestionOutput
    #------------------------------------------------------------------
    async def run(self, inp:NextQuestionInput)->NextQuestionOutput:
        assert inp.question, f'question is empty'
        output = NextQuestionOutput()

        with self.recorder.span("next_question", stage="next_question", kind="stage") as span:
            # 1) 모델 부르기
            messages = [{"role": "system", "content": self.cfg.prompt},
                        {"role": "user", "content": self._user_text(inp=inp)}]
            try:
                output.llm_calls = 1
                result = await self.llm.chat(messages, max_tokens=self.cfg.max_tokens)
            except PortError as e:
                print(f'[error]NextQuestion.run=>{e}')
                output.status = "error"
                output.error = str(e)
                span.set(status="error", error=output.error)
                return output
            output.tokens_in = result.tokens_in
            output.tokens_out = result.tokens_out

            # 2) JSON 읽기
            data = self._read_json(result.text)
            if data is None:
                print(f'[error]NextQuestion.run=>JSON 이 아님:{result.text[:80]}')
                output.status = "error"
                output.error = "invalid_json"
                span.set(status="error", error=output.error)
                return output
            steps = data.get("steps")
            if isinstance(steps, list):
                output.steps = [step for step in steps if isinstance(step, dict)]      # 모양이 맞는 단계만

            # 3) 쓸 수 없는 질문 버리기
            text = str(data.get("next_question") or "").strip()
            output.dropped = self._drop_reason(text=text, inp=inp)
            if not output.dropped:
                output.next_question = text
            span.set(output={"next_question": output.next_question, "dropped": output.dropped, "steps": output.steps})
        return output

    #------------------------------------------------------------------
    # 모델에 줄 글 => 질문 · 근거(번호 · 문서 제목 · 글) · 이미 찾아본 질문
    #------------------------------------------------------------------
    @staticmethod
    def _user_text(inp:NextQuestionInput)->str:
        evidence_text = "(찾은 근거 없음)"
        if len(inp.evidence) > 0:
            evidence_text = "\n\n".join(f'[{item.eid}] ({item.doc_title})\n{item.text}' for item in inp.evidence)   # 근거마다 한 덩어리
        asked_text = "(없음)"
        if len(inp.asked) > 0:
            asked_text = "\n".join(f'- {text}' for text in inp.asked)
        return f'[질문]\n{inp.question}\n\n[근거]\n{evidence_text}\n\n[이미 찾아본 질문]\n{asked_text}'

    #------------------------------------------------------------------
    # 모델 답에서 JSON 꺼내기 => 앞뒤에 다른 글이 붙어도 { … } 만
    # -out: data:dict|None (못 읽으면 None)
    #------------------------------------------------------------------
    @staticmethod
    def _read_json(text:str)->dict|None:
        found = re.search(r"\{.*\}", text or "", re.S)
        if found is None:
            return None
        try:
            data = json.loads(found.group(0))
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    #------------------------------------------------------------------
    # 버릴 이유 -out: reason:str = 'same_question' | 'ask_back' | '' (써도 됨 · 빈 질문)
    #------------------------------------------------------------------
    @staticmethod
    def _drop_reason(text:str, inp:NextQuestionInput)->str:
        if not text:
            return ""
        used = [NextQuestion._letters_only(old) for old in [inp.question] + inp.asked]     # 공백 · 물음표 차이를 없앤 앞 질문들
        if NextQuestion._letters_only(text) in used:
            return "same_question"
        for word in ASK_BACK_WORDS:
            if word in text and word not in inp.question:
                return "ask_back"
        return ""

    #------------------------------------------------------------------
    # 글자 · 숫자만 남기기 => '상한은?' 과 '상한은' 을 같은 질문으로 보려고
    #------------------------------------------------------------------
    @staticmethod
    def _letters_only(text:str)->str:
        return re.sub(r"[\W_]+", "", normalize_for_match(text))

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:NextQuestionInput)->NextQuestionOutput:
        return asyncio.run(self.run(inp))
