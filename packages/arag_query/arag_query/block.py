#----------------------------------------------------------------------
# QueryAnalyze 블록 (설계서 6.1 · 4.4.3 J0 · J1)
#   1) 검색 질의 = 최근 사용자 질문 N개 + 현재 질문 (DecideRAG 규칙 — 멀티턴 Context Recall 1.000)
#   2) J0 "문서 검색 없이 답할 수 있는 인사·잡담인가?" → p ≥ chitchat_threshold 면 direct 경로
#   3) J1 질문 유형 (다중선택 5개) → 경로 선택(5장)에 쓴다
#   => 대명사 · 생략을 27B 로 다시 쓰는 것(6.1-3)은 하지 않는다 — 1번 규칙으로 2 · 3단계 평가에서 충분했다
# - 필요한 포트 : Decider (없으면 잡담 아님 · 유형 모름)
# - J0 · J1 을 한 번에: J0 는 yesno_many, J1 은 choice — 둘을 동시에 보낸다
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = QueryAnalyze(decider=jev)
# output = await block.run(QueryAnalyzeInput(question="그럼 배우자 부모님은?", history=[{"q":"…","a":"…"}]))
# output.query, output.is_chitchat, output.qtype
#--------------------------------------------------------------------------------
import asyncio
from dataclasses import dataclass
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import Contract
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER

__all__ = ["QueryAnalyzeConfig", "QueryAnalyzeInput", "QueryAnalyzeOutput", "QueryAnalyze", "QTYPES"]

BLOCK_VERSION = "0.1.0"

J0_QUESTION = "문서 검색 없이 답할 수 있는 인사·잡담인가?"
J1_QUESTION = "이 질문은 어떤 유형인가?"

# 질문 유형 — 보기 글자(Jev 슬롯) → (유형 키, 보기 글)
QTYPES = {
    "A": ("single", "단일사실"),
    "B": ("multi_doc", "여러 문서 조합"),
    "C": ("calc", "계산·조건 판단"),
    "D": ("compare", "비교·상충 확인"),
    "E": ("procedure", "절차·방법"),
}


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class QueryAnalyzeConfig:
    chitchat_threshold:float = 0.8      # J0 이상이면 잡담 (9장 jev.thresholds.chitchat)
    history_queries:int = 2             # 검색 질의에 붙일 이전 사용자 질문 수
    history_turns_for_state:int = 2     # 판단 입력에 넣을 최근 대화 턴 수


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class QueryAnalyzeInput(Contract):
    schema_: Literal["arag.query_in/0"] = Field("arag.query_in/0", alias="schema")
    question: str
    history: list[dict] = []                # [{"q","a"}]


class QueryAnalyzeOutput(Contract):
    schema_: Literal["arag.query_out/0"] = Field("arag.query_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    degraded: list[str] = []
    query: str = ""                         # 검색 질의
    chitchat_p: float | None = None         # J0
    is_chitchat: bool = False
    qtype: str | None = None                # 'single' | 'multi_doc' | 'calc' | 'compare' | 'procedure'
    qtype_probs: dict[str, float] = {}      # 유형 키 → 확률
    jev_calls: int = 0


#######################################################################################################
# QueryAnalyze 블록
#######################################################################################################
class QueryAnalyze:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -option : decider = Decider 포트, cfg, recorder
    #------------------------------------------------------------------
    def __init__(self, decider=None, cfg:QueryAnalyzeConfig|None=None, recorder=NOOP_RECORDER):
        if cfg is None:
            cfg = QueryAnalyzeConfig()
        self.decider = decider
        self.cfg = cfg
        self.recorder = recorder

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "query", "version": BLOCK_VERSION,
                "input": "arag.query_in/0", "output": "arag.query_out/0",
                "ports": {"required": [], "optional": ["Decider", "Recorder"]}}

    #------------------------------------------------------------------
    # 검색 질의 => 최근 사용자 질문 N개 + 현재 질문
    #------------------------------------------------------------------
    def _make_query(self, question:str, history:list)->str:
        previous_questions = [turn.get("q", "") for turn in history]     # 이전 사용자 질문들
        recent_questions:list = []
        if self.cfg.history_queries > 0:
            recent_questions = previous_questions[-self.cfg.history_queries:]
        return " ".join(recent_questions + [question])

    #------------------------------------------------------------------
    # 판단 입력 => 최근 대화 + 질문
    #------------------------------------------------------------------
    def _make_state(self, question:str, history:list)->str:
        recent_turns = history[-self.cfg.history_turns_for_state:] if self.cfg.history_turns_for_state > 0 else []
        if len(recent_turns) == 0:
            return f'질문: {question}'
        lines:list = []
        for turn in recent_turns:
            lines.append(f'사용자: {turn.get("q", "")}\n도우미: {turn.get("a", "")}')
        return "최근 대화:\n" + "\n".join(lines) + f'\n\n질문: {question}'

    #------------------------------------------------------------------
    # 실행
    # -in : inp = QueryAnalyzeInput
    # -out: QueryAnalyzeOutput
    #------------------------------------------------------------------
    async def run(self, inp:QueryAnalyzeInput)->QueryAnalyzeOutput:
        assert inp.question, f'question is empty'
        output = QueryAnalyzeOutput(query=self._make_query(inp.question, inp.history))
        if self.decider is None:
            return output

        with self.recorder.span("analyze_query", stage="analyze_query", kind="stage") as span:
            state = self._make_state(inp.question, inp.history)
            options = {letter: label for letter, (key, label) in QTYPES.items()}   # 보기 글자 → 보기 글
            try:
                # J0 · J1 동시에
                j0_task = self.decider.yesno_many([(state, J0_QUESTION)])
                j1_task = self.decider.choice(state, J1_QUESTION, options)
                j0_decisions, j1_decision = await asyncio.gather(j0_task, j1_task)
                output.jev_calls = 2
            except PortError as e:
                print(f'[error]QueryAnalyze.run=>{e}')
                output.degraded.append("jev")
                output.status = "degraded"
                return output

            # J0
            output.chitchat_p = j0_decisions[0].p_true
            output.is_chitchat = output.chitchat_p is not None and output.chitchat_p >= self.cfg.chitchat_threshold

            # J1 — 확률 가장 높은 유형
            for letter, probability in j1_decision.probs.items():
                if letter in QTYPES:
                    output.qtype_probs[QTYPES[letter][0]] = probability
            if len(output.qtype_probs) > 0:
                output.qtype = max(output.qtype_probs, key=output.qtype_probs.get)

            span.set(output={"chitchat_p": output.chitchat_p, "qtype": output.qtype,
                             "qtype_probs": output.qtype_probs, "query": output.query}, jev_calls=output.jev_calls)
        return output

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:QueryAnalyzeInput)->QueryAnalyzeOutput:
        return asyncio.run(self.run(inp))
