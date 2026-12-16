#----------------------------------------------------------------------
# Reason 블록 (설계서 6.6)
#   1) J6 "제시된 근거만으로 질문에 정확하게 답할 수 있는가?" (state = 질문 + 통합 근거)
#   2) LLM(27B) 추론 — JSON {answerable, conclusions[{claim, because, calc}], missing, plan, conflict_policy}
#      => thinking 은 기본 끔 (켜면 45~72초 — 4.5.1 측정). 27B 는 JSON 강제가 안 되어 프롬프트로 요구 → 꺼내기 → 실패 시 1회 다시
#   3) 계산 재확인: calc 의 '식 = 값' 을 앱이 다시 계산해 다르면 calc_ok=False · calc_value=맞는 값
#   4) J7: missing 항목마다 "이 항목은 근거에서 확인되는가?" → p < missing_threshold 인 것만 진짜 빠진 항목
#   5) [bong][2026-12-16] AR-001 클레임 판정 (claim_mode = "facts" 일 때만)
#      사실(Fact.claim) → J6C "근거가 이 주장을 뒷받침하는가?", 질문 열거 항목 중 대응 사실 없는 것 → J7
#      문턱 미만 클레임만 missing 앞쪽에 넣어 Replan 이 그 항목만 다시 찾게 한다
#   6) sufficient = J6 ≥ sufficient_threshold 이고 진짜 빠진 항목(부족 클레임 포함)이 없음
# - 필요한 포트 : Decider (J6 · J7 — 없으면 LLM answerable 로), LLM (없으면 J6 만)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = Reason(decider=jev, llm=qwen_large)
# output = await block.run(ReasonInput(question="…", evidence=…, notes=…, facts=…, topics=…, conflicts=…))
# output.sufficient, output.reasoning.conclusions, output.reasoning.missing
#--------------------------------------------------------------------------------
import ast
import asyncio
import operator
import re
import time
from dataclasses import dataclass
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import Claim, Conflict, Contract, Evidence, Fact, Note, Reasoning, Topic
from arag_core.errors import PortError
from arag_core.formatting import format_evidence, format_facts
from arag_core.recorder import NOOP_RECORDER
from arag_core.textutil import extract_json, extract_numbers

# [bong][2026-12-16] AR-001 클레임 만들기 (사실 · 질문 열거 항목 → 클레임)
from .claims import build_claims, select_evidence_for_item

__all__ = ["ReasonConfig", "ReasonInput", "ReasonOutput", "Reason", "check_calc", "claim_matches_value", "build_context",
           "build_claims", "J6C_QUESTION", "CLAIM_MODES"]     # [bong][2026-12-16] AR-001

BLOCK_VERSION = "0.1.0"
PROMPT_VERSION = "r1"

J6_QUESTION = "제시된 근거만으로 질문에 정확하게 답할 수 있는가?"
J7_QUESTION = "이 항목은 근거에서 확인되는가?"
# [bong][2026-12-16] AR-001 클레임 판정 질문 (J9 "이 문장은 근거로 뒷받침되는가?" 와 같은 꼴 — Jev 재학습 없이 시작)
J6C_QUESTION = "제시된 근거가 다음 주장을 그대로 뒷받침하는가?"
CLAIM_MODES = ("off", "facts")      # off = 예전 동작(J6 · J7 만), facts = 클레임 판정 켬

REASON_INSTRUCTION = (
    "다음 JSON 하나로만 답하라. 근거에 없는 내용은 만들지 마라.\n"
    '{"answerable": true 또는 false,\n'
    ' "conclusions": [{"claim": "결론 한 문장", "because": ["E1", "E3"], "calc": "계산이 있으면 식 = 값, 없으면 빈 글"}],\n'
    ' "missing": ["답하는 데 필요한데 근거에서 확인되지 않은 항목"],\n'
    ' "plan": "답변 구성 방향 한 줄",\n'
    ' "conflict_policy": "근거끼리 다르면 어떻게 안내할지, 없으면 빈 글"}\n'
    "- 숫자는 근거의 값을 그대로 쓰고, 계산하면 calc 에 '15+3=18' 처럼 식과 값을 남겨라.\n"
    "- because 에는 근거 번호(E…)만 넣어라."
)
SYSTEM_PROMPT = "너는 회사 문서 근거로 질문에 대한 결론을 정리하는 도우미다."

# 계산식에서 허용하는 연산 (안전한 사칙연산만)
ALLOWED_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


#----------------------------------------------------------------------
# 사칙연산 식 계산 (ast 로 숫자 · + - * / · 괄호만 허용 — eval 을 쓰지 않음)
# -in : expression = '(15 + 3) * 2'
# -out: value:float 또는 None (허용 안 된 식)
#----------------------------------------------------------------------
def safe_arithmetic(expression:str):
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None

    def evaluate(node):
        #-------------------------------------------------------------------
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        #-------------------------------------------------------------------
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        #-------------------------------------------------------------------
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Div) and right == 0:
                return None
            return ALLOWED_OPERATORS[type(node.op)](left, right)
        #-------------------------------------------------------------------
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = evaluate(node.operand)
            return None if value is None else -value
        return None

    return evaluate(tree)


#----------------------------------------------------------------------
# 식 조각 하나를 숫자로 => 기호를 파이썬 연산자로 바꾸고 숫자 · 연산자만 남겨 계산, 안 되면 첫 숫자
# -in : text = '5L × 1,600' | '176,000원 (월)'
# -out: value:float 또는 None
#----------------------------------------------------------------------
def evaluate_part(text:str):
    expression = text.replace("×", "*").replace("x", "*").replace("X", "*").replace("÷", "/").replace(",", "")
    cleaned_chars:list = []
    for char in expression:
        if char.isdigit() or char in "+-*/. ":
            cleaned_chars.append(char)
    expression = "".join(cleaned_chars).strip()
    if expression:
        value = safe_arithmetic(expression)
        if value is not None:
            return value
    numbers = extract_numbers(text)
    if len(numbers) > 0:
        return float(numbers[0])
    return None


#----------------------------------------------------------------------
# 계산식 재확인 => 이어진 식도 마디마다 확인 ('20*2=40, 40/8=5, 5*1600=8000, 8000*22=176000')
# [bong][2026-12-01] 첫 '=' 까지만 보던 것을 고침 — A026 에서 "20*2=40" 만 보고 '맞음' 으로 통과시켰다
#   1) 쉼표 · 세미콜론 · 줄바꿈 · '→' 로 마디를 나누고, 마디 안 'a = b = c' 는 이웃끼리 비교
#   2) 하나라도 틀리면 (False, 그 마디의 맞는 값), 모두 맞으면 (True, 마지막 값)
# -in : calc = '15+3=18 (근속 3년 가산)'
# -out: (calc_ok, calc_value, step) = (True|False|None, 값 또는 None, 틀린 마디 글 또는 '')
#       None = 식이 아니거나 읽을 수 없음 (판단 안 함)
#----------------------------------------------------------------------
def check_calc(calc:str):
    if not calc or "=" not in calc:
        return None, None, ""

    # 마디 나누기 — 숫자 사이 쉼표(1,600 의 천 단위)는 나누지 않는다
    segments = re.split(r"(?<!\d),|,(?!\d)|[;\n→]", calc)
    checked_any = False
    last_value = None
    for segment in segments:
        if "=" not in segment:
            continue
        parts = segment.split("=")
        for index in range(len(parts) - 1):
            left_value = evaluate_part(parts[index])
            right_value = evaluate_part(parts[index + 1])
            if left_value is None or right_value is None:
                continue
            checked_any = True
            is_same = abs(left_value - right_value) <= max(1e-6, abs(right_value) * 1e-6)
            # [bong][2026-12-01] '40 ÷ 8 = 5L × 1,600 = 8,000' 처럼 앞 결과가 다음 식의 첫 숫자로 이어지면 그것과도 비교
            right_numbers = extract_numbers(parts[index + 1])
            if not is_same and len(right_numbers) > 0:
                first_number = float(right_numbers[0])
                is_same = abs(left_value - first_number) <= max(1e-6, abs(first_number) * 1e-6)
            if not is_same:
                return False, left_value, f'{parts[index].strip()} = {parts[index + 1].strip()}'
            last_value = right_value

    if not checked_any:
        return None, None, ""
    return True, last_value, ""


#----------------------------------------------------------------------
# [bong][2026-12-01] 결론 문장의 숫자가 계산 결과와 맞는지 => 식은 맞는데 결론에 다른 값을 쓴 경우 (A026: 식 176,000 · 결론 17,600)
# -in : claim = '월 유류비는 17,600원', value = 176000.0
# -out: True = 결론에 계산 결과가 있음 (또는 숫자가 없어 판단 안 함), False = 결론의 숫자가 계산 결과와 다름
#----------------------------------------------------------------------
def claim_matches_value(claim:str, value)->bool:
    if value is None:
        return True
    claim_numbers = [float(number) for number in extract_numbers(claim)]     # 결론에 나온 숫자들
    if len(claim_numbers) == 0:
        return True
    for number in claim_numbers:
        if abs(number - value) <= max(1e-6, abs(value) * 1e-6):
            return True
    return False


#----------------------------------------------------------------------
# 통합 근거 글 만들기 => [통합 근거] 사실(주제별) + 상충 + [원문 근거] (사실이 없는 · 원문 통과 근거, 글자 상한까지)
# -in : evidence, notes, facts, topics, conflicts, raw_max_chars
# -out: text:str
#----------------------------------------------------------------------
# -option : per_item_chars = 근거 하나당 원문 글자 상한 (default=None — 자르지 않음)
#   [bong][2026-12-01] Jev 판단(J6 · J7) 입력용 — 이어 붙인 글을 앞 2,400자에서 자르면 앞 근거 하나가 자리를 다 차지해
#                     뒤 근거(정답이 든 E3 · E4)를 J6 가 보지 못했다 (B019). 근거마다 자리를 나눠 준다
# -option : facts_max_chars = [통합 근거] 글자 상한 (default=None)
def build_context(evidence:list, notes:list, facts:list, topics:list, conflicts:list, raw_max_chars:int,
                  per_item_chars:int|None=None, facts_max_chars:int|None=None)->str:
    parts:list = []
    if len(facts) > 0:
        facts_text = format_facts(facts=facts, topics=topics)
        if facts_max_chars is not None:
            facts_text = facts_text[:facts_max_chars]
        parts.append("[통합 근거]\n" + facts_text)
    if len(conflicts) > 0:
        conflict_lines = [f'- {conflict.a} ↔ {conflict.b}: {conflict.note}' for conflict in conflicts]   # 상충 한 줄씩
        parts.append("[상충]\n" + "\n".join(conflict_lines))

    # 원문을 넣을 근거 — 원문 통과 · 사실 0개를 먼저, 그다음 나머지 (rel 순)
    note_by_eid = {note.eid: note for note in notes}
    first_group:list = []
    second_group:list = []
    for item in evidence:
        note = note_by_eid.get(item.eid)
        needs_raw = note is None or note.passthrough or len(note.facts) == 0
        if needs_raw:
            first_group.append(item)
        else:
            second_group.append(item)

    raw_texts:list = []
    used_chars = 0
    for item in first_group + second_group:
        text = format_evidence(item)
        if per_item_chars is not None:
            text = text[:per_item_chars]           # [bong][2026-12-01] 근거마다 앞부분만
        if used_chars > 0 and used_chars + len(text) > raw_max_chars:
            continue
        raw_texts.append(text)
        used_chars += len(text)
    if len(raw_texts) > 0:
        parts.append("[원문 근거]\n" + "\n\n".join(raw_texts))
    return "\n\n".join(parts)


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class ReasonConfig:
    sufficient_threshold:float = 0.5    # J6 이상이면 충분
    missing_threshold:float = 0.5       # J7 미만이면 진짜 빠짐
    max_missing_checks:int = 4          # J7 상한
    use_llm:bool = True                 # 27B 추론을 부를지 (조립기가 유형 · 경로로 정함)
    thinking:bool = False               # thinking (4.5.1 — 끔)
    max_tokens:int = 1024               # 추론 JSON 상한 (thinking 끄면 충분)
    raw_max_chars:int = 4500            # [원문 근거] 글자 상한 (≈ 3,000토큰)
    state_max_chars:int = 2400          # Jev 입력 근거 글자 상한 (Jev 입력 ≤ 2,048토큰 — 4.4.2)
    balanced_judge_context:bool = False # [bong][2026-12-01] True 면 J6 · J7 입력을 근거마다 나눔 (B019 용으로 만들었으나
                                        #   평소 경로 선택의 J6 까지 바뀌어 simple → complex 올림이 늘고 정답률이 내려감 → 기본 끔)
    # [bong][2026-12-16] AR-001 클레임 단위 충분성 판정 — [agent] claim_mode · claim_threshold · max_claims
    claim_mode:str = "off"              # off(예전 동작) | facts(사실 클레임 판정 켬)
    claim_threshold:float = 0.5         # J6C · J7 확률이 이 미만이면 부족 클레임 → missing (0~1, AR-008 보정 전 초기값)
    # [bong][2026-12-16] 질문 항목 클레임(J7) 전용 문턱 — None 이면 claim_threshold 를 씀
    # => J7 시험지(multi 18건): Jev 는 짧은 질문 항목의 확률을 낮게 냄(있는 것도 0.2~0.5) → 0.5 면 있음 7건을 놓침, 0.2 면 0.889
    question_item_threshold:float|None = None
    max_claims:int = 6                  # 한 번에 판정할 클레임 상한 (batch 1회 ≈ 0.4초)
    claim_merge_overlap:float = 0.3     # 사실 클레임 중복 합치기 낱말 겹침 문턱 ([agent].min_claim_overlap 와 같은 값)
    use_question_items:bool = True      # 질문 열거 항목 보강(US3) 을 할지
    # [bong][2026-12-16] 질문 항목 J7 입력 — True 면 항목 낱말이 든 근거만, False 면 근거 전체 앞부분 (기본)
    # => multi 실측: 답이 J7 입력 안(260 ~ 905자)에 있어도 J7 이 0.2 ~ 0.5 로 '없음' 판정 — 잘림이 아니라 J7 판정 자체의 한계.
    #    켜면 재검색 문항이 9 → 11 로 늘어 기본 끔 (report/클레임판정_평가보고서_20261216.md 5-3절)
    item_matched_context:bool = False


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class ReasonInput(Contract):
    schema_: Literal["arag.reason_in/0"] = Field("arag.reason_in/0", alias="schema")
    question: str
    evidence: list[Evidence] = []
    notes: list[Note] = []
    facts: list[Fact] = []
    topics: list[Topic] = []
    conflicts: list[Conflict] = []
    use_llm: bool | None = None             # 이번만 27B 추론 켬/끔 (None = 설정값)
    jev_budget: int | None = None           # [bong][2026-12-16] AR-001 이번 Reason 에서 쓸 수 있는 Jev 호출 수 (None = 제한 없음)


class ReasonOutput(Contract):
    schema_: Literal["arag.reason_out/0"] = Field("arag.reason_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    error: str | None = None
    degraded: list[str] = []
    sufficient: bool = False
    p_sufficient: float | None = None       # J6
    reasoning: Reasoning = Reasoning()
    missing_checks: list[dict] = []         # [{"item","p","missing"}] (J7)
    calc_warnings: list[str] = []           # 계산이 틀린 결론
    claims: list[Claim] = []                # [bong][2026-12-16] AR-001 클레임 판정 결과 (claim_mode = off 면 빈 목록)
    claim_note: str = ""                    # [bong][2026-12-16] 클레임 판정을 못 했거나 줄인 까닭 (no_facts · budget · jev)
    jev_calls: int = 0
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    timings_ms: dict[str, float] = {}


#######################################################################################################
# Reason 블록
#######################################################################################################
class Reason:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -option : decider = Decider 포트 (J6 · J7), llm = LLM 포트 (27B), cfg, recorder
    #------------------------------------------------------------------
    def __init__(self, decider=None, llm=None, cfg:ReasonConfig|None=None, recorder=NOOP_RECORDER):
        if cfg is None:
            cfg = ReasonConfig()
        # [bong][2026-12-16] AR-001 클레임 설정 확인 — 오타(예: "fact")면 조용히 꺼지지 않게 바로 알림
        assert cfg.claim_mode in CLAIM_MODES, f'claim_mode is wrong:{cfg.claim_mode}'
        assert cfg.max_claims > 0, f'max_claims is wrong'
        assert 0.0 <= cfg.claim_threshold <= 1.0, f'claim_threshold is wrong'
        if cfg.question_item_threshold is not None:                  # [bong][2026-12-16] 질문 항목 전용 문턱
            assert 0.0 <= cfg.question_item_threshold <= 1.0, f'question_item_threshold is wrong'
        self.decider = decider
        self.llm = llm
        self.cfg = cfg
        self.recorder = recorder

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "reason", "version": BLOCK_VERSION, "prompt": PROMPT_VERSION,
                "input": "arag.reason_in/0", "output": "arag.reason_out/0",
                "ports": {"required": ["Decider"], "optional": ["LLM", "Recorder"]}}

    #------------------------------------------------------------------
    # 실행
    # -in : inp = ReasonInput
    # -out: ReasonOutput
    #------------------------------------------------------------------
    async def run(self, inp:ReasonInput)->ReasonOutput:
        assert inp.question, f'question is empty'
        output = ReasonOutput()
        context = build_context(evidence=inp.evidence, notes=inp.notes, facts=inp.facts, topics=inp.topics,
                                conflicts=inp.conflicts, raw_max_chars=self.cfg.raw_max_chars)
        # [bong][2026-12-01] Jev(J6 · J7) 용 — 근거마다 자리를 나눠 모든 근거의 앞부분이 들어가게 (B019)
        judge_context = context
        if self.cfg.balanced_judge_context:
            judge_context = self._judge_context(inp=inp)

        with self.recorder.span("reason", stage="reason", kind="stage") as span:
            # 1) J6 충분성
            start_time = time.perf_counter()
            await self._judge_sufficient(question=inp.question, context=judge_context, output=output)
            output.timings_ms["j6"] = round((time.perf_counter() - start_time) * 1000, 1)

            # 2) 27B 추론
            use_llm = self.cfg.use_llm if inp.use_llm is None else inp.use_llm
            if use_llm and self.llm is not None and len(inp.evidence) > 0:
                start_time = time.perf_counter()
                await self._llm_reason(question=inp.question, context=context, output=output)
                output.timings_ms["llm"] = round((time.perf_counter() - start_time) * 1000, 1)

            # 3) J7 빠진 항목 확인
            start_time = time.perf_counter()
            await self._check_missing(context=judge_context, output=output)
            output.timings_ms["j7"] = round((time.perf_counter() - start_time) * 1000, 1)

            #==============================================================
            # [bong][2026-12-16] AR-001 클레임 판정 — 부족 클레임만 missing 앞쪽에
            # => J7 뒤에 둔다: J7 은 LLM 이 말한 missing 만 거르고, 클레임은 J6C · J7 로 따로 판정했으니 다시 거르지 않음
            #==============================================================
            if self.cfg.claim_mode == "facts":
                start_time = time.perf_counter()
                await self._judge_claims(inp=inp, judge_context=judge_context, output=output)
                output.timings_ms["claims"] = round((time.perf_counter() - start_time) * 1000, 1)
            #==============================================================

            # 4) 충분 판정 — 부족 클레임은 위에서 missing 에 들어갔으므로 아래 규칙이 FR-004 를 그대로 만족 — J6 가 없으면 LLM answerable 로
            #-------------------------------------------------------------------
            if output.p_sufficient is not None:
                is_enough = output.p_sufficient >= self.cfg.sufficient_threshold
            #-------------------------------------------------------------------
            else:
                is_enough = output.reasoning.answerable is True
            output.sufficient = is_enough and len(output.reasoning.missing) == 0

            if len(output.degraded) > 0:
                output.status = "degraded"
            span.set(output={"p_sufficient": output.p_sufficient, "sufficient": output.sufficient,
                             "reasoning": output.reasoning.model_dump(by_alias=True),
                             "missing_checks": output.missing_checks, "calc_warnings": output.calc_warnings,
                             # [bong][2026-12-16] AR-001 클레임별 판정 (US2 — 오판 분석 · 문턱 보정용)
                             "claims": [claim.model_dump(exclude={"schema_"}) for claim in output.claims],
                             "claim_note": output.claim_note},
                     jev_calls=output.jev_calls, tokens_in=output.tokens_in, tokens_out=output.tokens_out)
        return output

    #------------------------------------------------------------------
    # [bong][2026-12-01] Jev 판단용 근거 글 => state_max_chars 를 근거 수로 나눠 근거마다 앞부분만
    #   [통합 근거](사실)가 있으면 절반까지만 쓰고 나머지를 원문 근거끼리 나눈다
    # -in : inp = ReasonInput
    # -out: text:str (≤ state_max_chars 근처)
    #------------------------------------------------------------------
    def _judge_context(self, inp:ReasonInput)->str:
        total_chars = self.cfg.state_max_chars
        facts_chars = None
        raw_chars = total_chars
        if len(inp.facts) > 0:
            facts_chars = total_chars // 2
            raw_chars = total_chars - facts_chars
        item_count = max(1, len(inp.evidence))
        per_item_chars = max(300, raw_chars // item_count)        # 근거 하나에 최소 300자
        return build_context(evidence=inp.evidence, notes=inp.notes, facts=inp.facts, topics=inp.topics,
                             conflicts=inp.conflicts, raw_max_chars=raw_chars + per_item_chars,
                             per_item_chars=per_item_chars, facts_max_chars=facts_chars)

    #------------------------------------------------------------------
    # J6 — 근거 글이 길면 앞부분만 (Jev 입력 상한)
    #------------------------------------------------------------------
    async def _judge_sufficient(self, question:str, context:str, output:ReasonOutput):
        if self.decider is None:
            return
        state = f'질문: {question}\n\n근거:\n{context[:self.cfg.state_max_chars]}'
        try:
            decisions = await self.decider.yesno_many([(state, J6_QUESTION)])
            output.jev_calls += 1
            output.p_sufficient = decisions[0].p_true
        except PortError as e:
            print(f'[error]Reason._judge_sufficient=>{e}')
            output.degraded.append("jev")

    #------------------------------------------------------------------
    # 27B 추론 — JSON 을 못 꺼내면 1회 다시
    #------------------------------------------------------------------
    async def _llm_reason(self, question:str, context:str, output:ReasonOutput):
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f'[질문] {question}\n\n{context}\n\n{REASON_INSTRUCTION}'}]
        data = None
        for attempt in range(2):
            try:
                result = await self.llm.chat(messages, max_tokens=self.cfg.max_tokens, thinking=self.cfg.thinking)
            except PortError as e:
                print(f'[error]Reason._llm_reason=>{e}')
                output.degraded.append("no_reasoner")
                return
            output.llm_calls += 1
            output.tokens_in += result.tokens_in
            output.tokens_out += result.tokens_out
            data = extract_json(result.text)
            if data is not None:
                break
        if data is None:
            output.degraded.append("reason_json")
            return
        output.reasoning = self._to_reasoning(data=data, output=output)

    #------------------------------------------------------------------
    # LLM JSON → Reasoning (+ 계산 재확인)
    #------------------------------------------------------------------
    @staticmethod
    def _to_reasoning(data:dict, output:ReasonOutput)->Reasoning:
        conclusions:list = []
        for raw in data.get("conclusions") or []:
            if not isinstance(raw, dict):
                continue
            claim = str(raw.get("claim") or "").strip()
            if claim == "":
                continue
            because = [str(eid).strip() for eid in (raw.get("because") or [])]     # 근거 번호 글로
            calc = str(raw.get("calc") or "").strip()
            calc_ok, calc_value, calc_step = check_calc(calc)
            # [bong][2026-12-01] 식이 맞아도 결론 문장의 숫자가 계산 결과와 다르면 틀림으로 (A026)
            if calc_ok is True and not claim_matches_value(claim, calc_value):
                calc_ok = False
                calc_step = f'결론의 값 → 계산 결과 {calc_value:g}'
            conclusion = {"claim": claim, "because": because, "calc": calc, "calc_ok": calc_ok,
                          "calc_value": calc_value, "calc_step": calc_step}
            if calc_ok is False:
                output.calc_warnings.append(f'{calc} → 다시 계산하면 {calc_value:g}')
            conclusions.append(conclusion)

        missing = [str(item).strip() for item in (data.get("missing") or []) if str(item).strip()]   # 빈 항목 뺌
        answerable = data.get("answerable")
        if not isinstance(answerable, bool):
            answerable = None
        return Reasoning(answerable=answerable, conclusions=conclusions, missing=missing,
                         plan=str(data.get("plan") or ""), conflict_policy=str(data.get("conflict_policy") or ""))

    #------------------------------------------------------------------
    # J7 — LLM 이 빠졌다고 한 항목이 정말 근거에 없는지
    # => 근거에 있다고 나온 항목은 missing 에서 뺀다 (헛된 재검색을 막음)
    #------------------------------------------------------------------
    async def _check_missing(self, context:str, output:ReasonOutput):
        items = output.reasoning.missing[:self.cfg.max_missing_checks]
        if len(items) == 0 or self.decider is None:
            return
        requests:list = []
        for item in items:
            requests.append((f'항목: {item}\n\n근거:\n{context[:self.cfg.state_max_chars]}', J7_QUESTION))
        try:
            decisions = await self.decider.yesno_many(requests)
            output.jev_calls += len(requests)
        except PortError as e:
            print(f'[error]Reason._check_missing=>{e}')
            output.degraded.append("jev")
            return

        still_missing:list = []
        for item, decision in zip(items, decisions):
            p_true = decision.p_true if decision.p_true is not None else 0.0
            is_missing = p_true < self.cfg.missing_threshold
            output.missing_checks.append({"item": item, "p": p_true, "missing": is_missing})
            if is_missing:
                still_missing.append(item)
        output.reasoning.missing = still_missing

    #------------------------------------------------------------------
    # [bong][2026-12-16] AR-001 클레임 판정 (FR-001 ~ FR-003, FR-007)
    #   1) 사실이 없으면(Summarize 끔 · 사실 0개) 판정하지 않고 예전 J6 · J7 판정으로 (폴백)
    #   2) 클레임 만들기 — 질문 항목 중 대응 사실 없는 것 + 사실 클레임 (≤ max_claims)
    #   3) Jev 남은 호출 수만큼만 판정, 나머지는 미판정(재검색 안 함)
    #   4) 한 번의 batch 로 판정 — 사실 클레임 J6C(그 사실의 근거로), 질문 클레임 J7(근거 전체로)
    #   5) 문턱 미만 클레임 글을 reasoning.missing 앞쪽에 넣음 (같은 글은 한 번만)
    # -in : inp = ReasonInput, judge_context = Jev 판정용 근거 글, output = ReasonOutput (claims · missing 을 채움)
    #------------------------------------------------------------------
    async def _judge_claims(self, inp:ReasonInput, judge_context:str, output:ReasonOutput):
        # 1) 폴백 — 사실이 없으면 클레임을 만들 수 없음
        if len(inp.facts) == 0:
            output.claim_note = "no_facts"
            return
        if self.decider is None:
            output.claim_note = "no_decider"
            return

        # 2) 클레임 만들기
        claims = build_claims(facts=inp.facts, question=inp.question, max_claims=self.cfg.max_claims,
                              merge_overlap=self.cfg.claim_merge_overlap,
                              use_question_items=self.cfg.use_question_items)
        output.claims = claims
        if len(claims) == 0:
            return

        # 3) Jev 남은 호출 수 — None 이면 제한 없음
        judge_count = len(claims)
        if inp.jev_budget is not None:
            remaining_calls = inp.jev_budget - output.jev_calls        # 이번 Reason 에서 J6 · J7 로 이미 쓴 것을 뺌
            if remaining_calls < judge_count:
                judge_count = max(0, remaining_calls)
                output.claim_note = "budget"
        claims_to_judge = claims[:judge_count]
        if len(claims_to_judge) == 0:
            return

        # 4) 판정 요청 만들기 — 근거 번호 → 근거 글 (사실 클레임은 자기 근거만 보면 Jev 입력이 짧고 정확함)
        evidence_by_eid:dict = {}
        for item in inp.evidence:
            evidence_by_eid[item.eid] = item
        requests:list = []
        for claim in claims_to_judge:
            #-------------------------------------------------------------------
            if claim.source == "fact":              # 사실 클레임 → J6C (그 사실이 나온 근거로)
                evidence_texts:list = []
                for eid in claim.eids:
                    if eid in evidence_by_eid:
                        evidence_texts.append(format_evidence(evidence_by_eid[eid]))
                claim_context = "\n\n".join(evidence_texts)
                if claim_context == "":
                    claim_context = judge_context   # 근거를 못 찾으면 근거 전체
                state = f'주장: {claim.text}\n\n근거:\n{claim_context[:self.cfg.state_max_chars]}'
                requests.append((state, J6C_QUESTION))
            #-------------------------------------------------------------------
            else:                                   # 질문 클레임 → J7 (그 항목이 근거에서 확인되는지)
                item_context = judge_context        # 기본: 근거 전체 (낱말이 든 근거가 없거나 설정이 꺼졌을 때)
                #==============================================================
                # [bong][2026-12-16] 항목 낱말이 든 근거만, 많이 든 것부터 — 답이 뒤쪽 근거에 있어도 잘리지 않게
                #==============================================================
                if self.cfg.item_matched_context:
                    matched_evidence = select_evidence_for_item(item=claim.text, evidence=inp.evidence)
                    if len(matched_evidence) > 0:
                        matched_texts:list = []
                        for evidence_item in matched_evidence:
                            matched_texts.append(format_evidence(evidence_item))
                        item_context = "\n\n".join(matched_texts)
                        claim.eids = [evidence_item.eid for evidence_item in matched_evidence]   # 기록용 — 어느 근거로 판정했는지
                #==============================================================
                state = f'항목: {claim.text}\n\n근거:\n{item_context[:self.cfg.state_max_chars]}'
                requests.append((state, J7_QUESTION))

        try:
            decisions = await self.decider.yesno_many(requests)
            output.jev_calls += len(requests)
        except PortError as e:
            print(f'[error]Reason._judge_claims=>{e}')
            output.degraded.append("jev")
            output.claim_note = "jev"
            return                                  # 모두 미판정 → 재검색하지 않음 (예전 판정 그대로)

        # 5) 판정 기록 · 부족 클레임 모으기
        weak_texts:list = []
        for claim, decision in zip(claims_to_judge, decisions):
            p_true = decision.p_true if decision.p_true is not None else 0.0
            claim.p = round(p_true, 4)
            claim.judged = True
            # [bong][2026-12-16] 질문 항목(J7)은 전용 문턱이 있으면 그것으로, 사실 클레임(J6C)은 claim_threshold
            threshold = self.cfg.claim_threshold
            if claim.source == "question" and self.cfg.question_item_threshold is not None:
                threshold = self.cfg.question_item_threshold
            claim.sufficient = p_true >= threshold
            if not claim.sufficient:
                weak_texts.append(claim.text)

        # 부족 클레임을 missing 앞쪽에 — Replan 이 앞에서부터 max_queries 개만 쓰므로 클레임이 먼저 다시 찾아짐
        merged_missing:list = []
        for text in weak_texts + list(output.reasoning.missing):
            if text not in merged_missing:
                merged_missing.append(text)
        output.reasoning.missing = merged_missing

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:ReasonInput)->ReasonOutput:
        return asyncio.run(self.run(inp))
