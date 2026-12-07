#----------------------------------------------------------------------
# QueryAnalyze 블록 (설계서 6.1 · 4.4.3 J0 · J1)
#   1) 검색 질의 = 최근 사용자 질문 N개 + 현재 질문 (DecideRAG 규칙 — 멀티턴 Context Recall 1.000)
#   2) J0 "문서 검색 없이 답할 수 있는 인사·잡담인가?" → p ≥ chitchat_threshold 면 direct 경로
#   3) J1 질문 유형 (다중선택 5개) → 경로 선택(5장)에 쓴다
#   => 대명사 · 생략을 27B 로 다시 쓰는 것(6.1-3)은 하지 않는다 — 1번 규칙으로 2 · 3단계 평가에서 충분했다
#   4) [bong][2026-12-07] history_mode = "follow_up" 이면 J_FOLLOW "앞 대화를 이어서 묻는 질문인가?" 가
#      follow_up_threshold 이상일 때만 1번처럼 앞 질문을 붙이고, 아니면 지금 질문만으로 검색한다
#      => 대화 중 주제를 바꾸면 앞 질문이 검색에 섞여 엉뚱한 근거가 들어오던 문제 (동호회 → Mpower 질문)
#      => J0 와 한 번에 보내므로(yesno_many) 요청 수 · 시간은 늘지 않는다
#   5) [bong][2026-12-07] 잡담 판정 보강 — J0 만으로는 "넌 누구야?" 같은 정체 · 사용법 질문을 못 잡음 (0.8 에서 40개 중 6개)
#      J_SELF "도우미 자신에 대해 묻는가?" ≥ self_threshold 또는 J_META "챗봇 · 인사 · 잡담에 관한 것인가?" ≥ meta_threshold
#      도 잡담으로 본다 (J0 와 같은 요청). 문턱이 0 이면 그 판정은 하지 않는다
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

__all__ = ["QueryAnalyzeConfig", "QueryAnalyzeInput", "QueryAnalyzeOutput", "QueryAnalyze", "QTYPES",
           "HISTORY_MODES", "J_FOLLOW_QUESTION", "J_SELF_QUESTION", "J_META_QUESTION"]

BLOCK_VERSION = "0.2.0"     # [bong][2026-12-07] 0.1.0 → 0.2.0 : 후속 질문 판정(J_FOLLOW)

J0_QUESTION = "문서 검색 없이 답할 수 있는 인사·잡담인가?"
J1_QUESTION = "이 질문은 어떤 유형인가?"
# [bong][2026-12-07] 후속 질문 판정 — v2 후속 25문항 최소 0.238, 주제 바뀐 쌍 225개 중 0.2 이상 23개 (10%)
J_FOLLOW_QUESTION = "이 질문은 앞 대화를 이어서 묻는 질문인가?"
# [bong][2026-12-07] 잡담 보강 판정 — 평가 질문 239개 최대 J_SELF 0.233 · J_META 0.321
J_SELF_QUESTION = "이 질문은 도우미(너) 자신에 대해 묻는 질문인가?"
J_META_QUESTION = "이 질문은 회사 규정·업무가 아니라 대화 상대(챗봇)나 인사·잡담에 관한 것인가?"
HISTORY_MODES = ["always", "follow_up"]     # always = 늘 앞 질문을 붙임(예전) | follow_up = 이어서 묻는 질문일 때만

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
    history_mode:str = "always"         # [bong][2026-12-07] always | follow_up (HISTORY_MODES)
    follow_up_threshold:float = 0.2     # [bong][2026-12-07] J_FOLLOW 이 이상이면 앞 질문을 붙임 (0~1, 낮출수록 더 자주 붙임)
    self_threshold:float = 0.0          # [bong][2026-12-07] J_SELF 이 이상이면 잡담 (0 = 판정 안 함)
    meta_threshold:float = 0.0          # [bong][2026-12-07] J_META 이 이상이면 잡담 (0 = 판정 안 함)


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
    self_p: float | None = None             # [bong][2026-12-07] J_SELF
    meta_p: float | None = None             # [bong][2026-12-07] J_META
    chitchat_by: str | None = None          # [bong][2026-12-07] 잡담으로 본 판정 'J0' | 'J_SELF' | 'J_META'
    qtype: str | None = None                # 'single' | 'multi_doc' | 'calc' | 'compare' | 'procedure'
    qtype_probs: dict[str, float] = {}      # 유형 키 → 확률
    jev_calls: int = 0
    follow_up_p: float | None = None        # [bong][2026-12-07] J_FOLLOW 확률 (판정 안 했으면 None)
    history_used: bool = False              # [bong][2026-12-07] 검색 질의에 앞 질문을 붙였는지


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
    # 최근 사용자 질문 N개 (history_queries)
    # [bong][2026-12-07] 턴에 "topic_start": True 가 있으면 그 턴(새 주제의 첫 질문)보다 앞 질문은 넣지 않는다
    #   => 동호회 → Mpower(새 주제) → "그럼 그 키는?" 에서 동호회 질문까지 붙던 문제
    #   => topic_start 가 없는 기록(평가셋 등)은 예전과 같다
    # -in : history = [{"q": "…", "a": "…", "topic_start": False}]
    # -out: recent_questions:list = ['둘째 질문', '셋째 질문']
    #------------------------------------------------------------------
    def _recent_questions(self, history:list)->list:
        recent_questions:list = []
        if self.cfg.history_queries <= 0:
            return recent_questions

        # 뒤에서부터 N개까지 모으되, 새 주제의 첫 질문을 만나면 거기서 멈춘다
        for turn in reversed(history):
            if len(recent_questions) >= self.cfg.history_queries:
                break
            recent_questions.insert(0, turn.get("q", ""))       # 앞쪽에 넣어서 원래 순서 유지
            if turn.get("topic_start", False):
                break
        return recent_questions

    #------------------------------------------------------------------
    # 검색 질의 => 최근 사용자 질문 N개 + 현재 질문
    #------------------------------------------------------------------
    def _make_query(self, question:str, history:list)->str:
        recent_questions = self._recent_questions(history)
        return " ".join(recent_questions + [question])

    #------------------------------------------------------------------
    # [bong][2026-12-07] 후속 질문 판정을 해야 하는가
    # => follow_up 방식이고 · 붙일 앞 질문이 있고 · 판단 모델이 있을 때만
    # -out: bool
    #------------------------------------------------------------------
    def _needs_follow_check(self, history:list)->bool:
        is_follow_mode = self.cfg.history_mode == "follow_up"             # 후속 판정 방식인지
        has_previous = len(self._recent_questions(history)) > 0           # 붙일 앞 질문이 있는지
        has_decider = self.decider is not None                            # Jev 가 있는지
        return is_follow_mode and has_previous and has_decider

    #------------------------------------------------------------------
    # [bong][2026-12-07] 후속 질문 판정 입력 => 앞 사용자 질문만 (답은 넣지 않음)
    # => 문턱(0.2)을 이 모양으로 쟀다 — 답까지 넣으면 확률이 달라질 수 있어서 같은 모양을 쓴다
    # -out: '최근 대화:\n사용자: …\n\n질문: …'
    #------------------------------------------------------------------
    def _make_follow_state(self, question:str, history:list)->str:
        lines:list = []
        for previous_question in self._recent_questions(history):
            lines.append(f'사용자: {previous_question}')
        return "최근 대화:\n" + "\n".join(lines) + f'\n\n질문: {question}'

    #------------------------------------------------------------------
    # [bong][2026-12-07] J_FOLLOW 확률로 검색 질의 정하기 => output 의 query · follow_up_p · history_used 를 채운다
    # -in : output = QueryAnalyzeOutput (query 는 앞 질문을 붙인 값으로 들어옴)
    # -in : follow_up_p = J_FOLLOW 확률 (None 이면 판정 실패 → 앞 질문을 붙인 채로 둠, 예전과 같음)
    #------------------------------------------------------------------
    def _apply_follow_up(self, output:QueryAnalyzeOutput, question:str, follow_up_p:float|None):
        output.follow_up_p = follow_up_p
        if follow_up_p is None:
            return
        if follow_up_p < self.cfg.follow_up_threshold:      # 이어서 묻는 질문이 아님 → 지금 질문만으로 검색
            output.query = question
            output.history_used = False

    #------------------------------------------------------------------
    # [bong][2026-12-07] 검색 질의만 정하기 (simple · complex 경로용 — J0 · J1 없이 J_FOLLOW 하나)
    # -in : question = 'Mpower 파일 암호화 알고리즘 뭐 씀?'
    # -in : history = [{"q": "동호회 최소 인원은?", "a": "…"}]
    # -out: QueryAnalyzeOutput (query · follow_up_p · history_used · jev_calls · degraded 만 채움)
    #------------------------------------------------------------------
    async def make_query(self, question:str, history:list)->QueryAnalyzeOutput:
        assert question, f'question is empty'
        output = QueryAnalyzeOutput(query=self._make_query(question, history))
        output.history_used = len(self._recent_questions(history)) > 0
        if not self._needs_follow_check(history):
            return output

        with self.recorder.span("follow_up", stage="analyze_query", kind="stage") as span:
            follow_up_p:float|None = None
            try:
                state = self._make_follow_state(question, history)
                decisions = await self.decider.yesno_many([(state, J_FOLLOW_QUESTION)])
                follow_up_p = decisions[0].p_true
                output.jev_calls = 1
            except PortError as e:
                # Jev 가 안 되면 예전처럼 앞 질문을 붙인 채로 검색 (멀티턴을 놓치지 않는 쪽)
                print(f'[error]QueryAnalyze.make_query=>{e}')
                output.degraded.append("jev")
                output.status = "degraded"
            self._apply_follow_up(output=output, question=question, follow_up_p=follow_up_p)
            span.set(output={"follow_up_p": output.follow_up_p, "history_used": output.history_used,
                             "query": output.query}, jev_calls=output.jev_calls)
        return output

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
        output.history_used = len(self._recent_questions(inp.history)) > 0     # [bong][2026-12-07]
        if self.decider is None:
            return output

        with self.recorder.span("analyze_query", stage="analyze_query", kind="stage") as span:
            state = self._make_state(inp.question, inp.history)
            options = {letter: label for letter, (key, label) in QTYPES.items()}   # 보기 글자 → 보기 글
            try:
                # J0 · J1 동시에
                # [bong][2026-12-07] 후속 판정(J_FOLLOW)도 J0 와 같은 요청에 넣는다 — 요청 수는 그대로
                yesno_items:list = [(state, J0_QUESTION)]
                needs_follow_check = self._needs_follow_check(inp.history)
                if needs_follow_check:
                    yesno_items.append((self._make_follow_state(inp.question, inp.history), J_FOLLOW_QUESTION))
                # [bong][2026-12-07] 잡담 보강 판정 — 입력은 질문만 (문턱을 이 모양으로 쟀다)
                question_only_state = f'질문: {inp.question}'
                if self.cfg.self_threshold > 0:
                    yesno_items.append((question_only_state, J_SELF_QUESTION))
                if self.cfg.meta_threshold > 0:
                    yesno_items.append((question_only_state, J_META_QUESTION))
                j0_task = self.decider.yesno_many(yesno_items)
                j1_task = self.decider.choice(state, J1_QUESTION, options)
                j0_decisions, j1_decision = await asyncio.gather(j0_task, j1_task)
                output.jev_calls = 2
            except PortError as e:
                print(f'[error]QueryAnalyze.run=>{e}')
                output.degraded.append("jev")
                output.status = "degraded"
                return output

            # [bong][2026-12-07] 보낸 순서대로 확률 꺼내기 — [J0, (J_FOLLOW), (J_SELF), (J_META)]
            p_by_question:dict = {}
            for (item_state, item_question), decision in zip(yesno_items, j0_decisions):
                p_by_question[item_question] = decision.p_true

            # [bong][2026-12-07] J_FOLLOW → 검색 질의 (앞 질문을 붙일지)
            if needs_follow_check:
                self._apply_follow_up(output=output, question=inp.question,
                                      follow_up_p=p_by_question.get(J_FOLLOW_QUESTION))

            # J0 + [bong][2026-12-07] J_SELF · J_META — 하나라도 문턱 이상이면 잡담
            output.chitchat_p = p_by_question.get(J0_QUESTION)
            output.self_p = p_by_question.get(J_SELF_QUESTION)
            output.meta_p = p_by_question.get(J_META_QUESTION)
            output.chitchat_by = self._chitchat_by(output)
            output.is_chitchat = output.chitchat_by is not None

            # J1 — 확률 가장 높은 유형
            for letter, probability in j1_decision.probs.items():
                if letter in QTYPES:
                    output.qtype_probs[QTYPES[letter][0]] = probability
            if len(output.qtype_probs) > 0:
                output.qtype = max(output.qtype_probs, key=output.qtype_probs.get)

            span.set(output={"chitchat_p": output.chitchat_p, "self_p": output.self_p, "meta_p": output.meta_p,
                             "chitchat_by": output.chitchat_by, "qtype": output.qtype,
                             "qtype_probs": output.qtype_probs, "query": output.query,
                             "follow_up_p": output.follow_up_p, "history_used": output.history_used},   # [bong][2026-12-07]
                     jev_calls=output.jev_calls)
        return output

    #------------------------------------------------------------------
    # [bong][2026-12-07] 어느 판정으로 잡담이 됐나 => J0 → J_SELF → J_META 순서로 처음 문턱을 넘은 것
    # -in : output = QueryAnalyzeOutput (chitchat_p · self_p · meta_p 가 채워진 것)
    # -out: 'J0' | 'J_SELF' | 'J_META' | None(잡담 아님)
    #------------------------------------------------------------------
    def _chitchat_by(self, output:QueryAnalyzeOutput)->str|None:
        checks = [("J0", output.chitchat_p, self.cfg.chitchat_threshold),
                  ("J_SELF", output.self_p, self.cfg.self_threshold),
                  ("J_META", output.meta_p, self.cfg.meta_threshold)]
        for name, probability, threshold in checks:
            is_enabled = threshold > 0                          # 문턱 0 이면 판정 안 함
            is_over = probability is not None and probability >= threshold
            if is_enabled and is_over:
                return name
        return None

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:QueryAnalyzeInput)->QueryAnalyzeOutput:
        return asyncio.run(self.run(inp))
