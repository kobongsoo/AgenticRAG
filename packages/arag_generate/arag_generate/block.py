#----------------------------------------------------------------------
# Generate 블록 (설계서 6.7)
#   1) 근거가 없으면 LLM 을 부르지 않고 거절 문장 (호출 절약)
#   2) simple 프롬프트 = 지시(고정, system) + [이전 대화] + [근거] + [질문]
#      => 지시를 맨 앞에 고정해 27B 접두 캐시가 맞게 (12.1)
#   3) 후처리: 인용 [E숫자] 중 없는 번호는 지움, 한자가 섞이면 1회 재생성
# - 필요한 포트 : LLM (필수)
# - complex 경로(추론 결과 · 통합 근거)는 3단계에서 더한다
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = Generate(llm=qwen_large, cfg=GenerateConfig())
# output = await block.run(GenerateInput(question="…", history=[{"q":"…","a":"…"}], evidence=analyze_output.evidence))
# output.answer, output.citations
#--------------------------------------------------------------------------------
import asyncio
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import Conflict, Contract, Evidence, Fact, Reasoning, Topic
from arag_core.errors import PortError
from arag_core.formatting import format_evidence, format_facts   # [bong][2026-12-01] 공용 서식
from arag_core.recorder import NOOP_RECORDER
from arag_core.textutil import find_foreign_chars, find_foreign_spans, is_refusal_text   # [bong][2026-12-07] has_cjk_ideograph → 근거에 없는 외국 글자만
from arag_core.textutil import split_evidence_line   # [bong][2026-12-14] 근거 먼저 고르기 (소형 SFT 3차)
from arag_core.contracts import current_sink   # [bong][2026-12-16] AR-010 답변 스트리밍 — 질문마다의 사건 받는 곳 (없으면 None)

__all__ = ["GenerateConfig", "GenerateInput", "GenerateOutput", "Generate", "REFUSAL_TEXT", "is_refusal",
           "fill_refusal_text", "PROMPTS"]

BLOCK_VERSION = "0.1.0"
PROMPT_VERSION = "g3"           # 기본 프롬프트 판 — 바꾸면 올린다 (실행 기록 versions.prompts)
                                # [bong][2026-12-01] g2: complex 입력 / g3: 정답률 개선 3회차 (아래 SYSTEM_PROMPT_G3)

REFUSAL_TEXT = "제공된 문서에서 해당 내용을 찾을 수 없습니다."
CITATION_PATTERN = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")     # [E1] 또는 [E1, E2]

# 지시문 (설계서 6.7 simple) — 바뀌지 않는 앞부분이라 system 에 둔다
SYSTEM_PROMPT = (
    "너는 회사 문서 기반 질의응답 도우미다. 아래 [근거]만 사용해 [질문]에 한국어로 답하라.\n"
    "- 질문과 관련 없는 근거는 무시하라.\n"
    "- 근거에 있는 숫자·조건·기간·적용 대상을 정확히 옮기고, 문장 끝에 근거 번호를 [E1]처럼 붙여라.\n"
    "- 근거끼리 내용이 다르면 둘 다 조건과 함께 밝혀라.\n"
    f'- 근거에 답이 없으면 추측하지 말고 정확히 "{REFUSAL_TEXT}" 라고만 답하라.\n'
    "- 5문장 이내, 필요하면 번호 목록."
)

# [bong][2026-12-01] direct 경로 (J0 잡담) — 근거 없이 짧게 (5장)
# [bong][2026-12-07] 정체 · 사용법 질문도 direct 로 오게 되어(J_SELF · J_META) 소개 · 사용법 안내를 넣음
#   => 예전 답: "넌 무슨 일을 하는 에이전트야?" 에 문서의 "배치 에이전트" 설명이 섞임 (검색으로 갔기 때문)
DIRECT_PROMPT = (
    "너는 회사 문서 기반 질의응답 도우미다. 사내 규정·제도(경조사, 출장, 복리후생 등)와 업무 매뉴얼 같은 회사 문서를 찾아 "
    "근거와 함께 답한다. 사용자의 인사·잡담에는 한국어로 한두 문장으로 짧게 답하라.\n"
    "- 너에 대해 묻거나(누구인지, 무슨 일을 하는지, 무엇을 물어볼 수 있는지, 어떻게 쓰는지) 하면 위 역할을 소개하고 "
    "예시 질문을 하나 들어라 (예: \"부장 국내 출장 숙박비 한도는?\"). 세 문장 이내.\n"
    "- 누가 만들었는지 · 어떤 모델인지 등 모르는 것은 지어내지 말고, 사내 문서 질의응답용 도우미라고만 답하라.\n"
    "- 회사 규정·제도에 대한 사실을 지어내지 마라. 그런 질문이면 구체적으로 물어봐 달라고 안내하라."
)

# [bong][2026-12-01] complex 경로에서 지시문 뒤에 더하는 말 (6.7)
COMPLEX_INSTRUCTION = (
    "- [추론 결과]와 [통합 근거]는 정리를 돕는 참고다. 원문 [근거]와 어긋나면 원문을 따르라.\n"
    "- [계산 확인]에 맞는 값이 있으면 그 값을 써라."
)

#==============================================================
# [bong][2026-12-01] g3 — 정답률 개선 3회차 (Plan/AgenticRAG_정답률개선_설계서 3장 A1 · A2 · A3 · B2)
# => 손실의 62% 가 "근거를 다 받고도 묻지 않은 것을 덧붙이거나(fp) 필수 조건을 빠뜨림(fn)" 이라
#    ① 물은 것에 대한 답을 먼저 짧게 ② 필수 조건 · 예외는 빠짐없이 목록 ③ 묻지 않은 것은 쓰지 않기
#    ④ 근거를 이어 붙이거나 계산해 답할 수 있으면 거절하지 않기 (B006 같은 거절) ⑤ 일부만 확인되면 그 부분만
#==============================================================
SYSTEM_PROMPT_G3 = (
    "너는 회사 문서 기반 질의응답 도우미다. 아래 [근거]만 사용해 [질문]에 한국어로 답하라.\n"
    "- 먼저 질문이 물은 것에 대한 답을 1~2문장으로 쓴다. 숫자·금액·기간·대상은 근거 표현 그대로 쓴다.\n"
    "- 그 답에 꼭 붙는 조건·예외·필수 요건(반드시 ~해야 함, ~는 제외 등)이 근거에 있으면 빠짐없이 짧은 목록으로 덧붙인다.\n"
    "- 질문이 묻지 않은 절차·다른 제도·해석·부연 설명은 쓰지 않는다.\n"
    "- 근거 여러 곳을 이어 붙이거나 조건을 적용하거나 계산해서 답할 수 있으면 그렇게 답한다.\n"
    "- 근거로 일부만 확인되면 확인된 부분만 답하고, 확인되지 않은 부분은 쓰지 않는다.\n"
    "- 근거끼리 내용이 다르면 둘 다 조건과 함께 밝힌다.\n"
    "- 각 문장 끝에 근거 번호를 [E1]처럼 붙인다.\n"
    f'- 근거 어디에도 질문의 대상이 없으면 추측하지 말고 정확히 "{REFUSAL_TEXT}" 라고만 답한다.\n'
    "- 조건 목록을 빼고 3문장 이내."
)
COMPLEX_INSTRUCTION_G3 = (
    "- [추론 결과]와 [통합 근거]는 정리를 돕는 참고다. 질문이 물은 것과 직접 이어진 결론만 쓰고, 중간 계산 과정은 쓰지 않는다.\n"
    "- 원문 [근거]와 어긋나면 원문을 따른다.\n"
    "- [계산 확인]에 값이 있으면 그 값을 쓴다."
)

#==============================================================
# [bong][2026-12-01] g4 — 정답률 개선 3회차 뒤 (g3 는 짧게 쓰라는 제한 때문에 정답 사실을 빠뜨려 채택 안 함)
# => g2 그대로 두고 g3 에서 효과가 확인된 것만 더한다
#    + 근거를 이어 붙이거나 조건을 적용 · 계산해 답할 수 있으면 거절하지 않기 (B2 — B006 · A026)
#    + 필수 조건 · 예외는 빠짐없이 (A1 의 fn 쪽 절반)
#    + 일부만 확인되면 확인된 부분은 답하기
#    (길이 제한 · "묻지 않은 것은 쓰지 않는다" 는 넣지 않음)
#==============================================================
SYSTEM_PROMPT_G4 = (
    "너는 회사 문서 기반 질의응답 도우미다. 아래 [근거]만 사용해 [질문]에 한국어로 답하라.\n"
    "- 질문과 관련 없는 근거는 무시하라.\n"
    "- 근거에 있는 숫자·조건·기간·적용 대상을 정확히 옮기고, 문장 끝에 근거 번호를 [E1]처럼 붙여라.\n"
    "- 답에 붙는 필수 조건·예외·구성 요건(반드시 ~해야 함, ~는 제외 등)이 근거에 있으면 빠뜨리지 마라.\n"
    "- 근거 여러 곳을 이어 붙이거나 조건을 적용하거나 계산해서 답할 수 있으면 그렇게 답하라.\n"
    "- 근거로 일부만 확인되면 확인된 부분은 답하라.\n"
    "- 근거끼리 내용이 다르면 둘 다 조건과 함께 밝혀라.\n"
    f'- 근거 어디에도 질문의 대상이 없으면 추측하지 말고 정확히 "{REFUSAL_TEXT}" 라고만 답하라.\n'
    "- 5문장 이내, 필요하면 번호 목록."
)

# [bong][2026-12-01] 계산 결론이 있을 때만 덧붙이는 지시 (정답률 개선 마무리 — A026)
CALC_INSTRUCTION = (
    "- 질문에 나온 값을 근거의 공식·기준에 넣어 계산한 결과는 근거로 확인된 답이다. "
    "이 경우 거절하지 말고 [계산 확인]이나 [추론 결과]의 계산 값과 쓰인 공식으로 답하라."
)

# [bong][2026-12-02] 그래프 근거가 있을 때만 덧붙이는 지시 (온톨로지통합 설계서 6.5 — 세 줄)
GRAPH_INSTRUCTION = (
    "- [구조화 사실] 근거는 규정 원문에서 자동 추출한 것이다. 원문 근거와 다르면 원문을 따르라.\n"
    "- 질문의 기준일에 유효한(현행) 규정으로 답하고, 대체된 이전 판은 '이전 기준' 으로만 밝혀라.\n"
    "- 상충이 표시되어 있으면 두 규정을 모두 밝히고 확인이 필요하다고 안내하라."
)

# [bong][2026-12-17] AR-004 판 간 상충 지시 — [상충] 에 '(판)' 줄이 있고 정책이 current_first 일 때만 [상충] 끝에 붙임
#   => 기본 판 규칙(GRAPH_INSTRUCTION "대체된 이전 판은 '이전 기준' 으로만") 과 같은 뜻, '확인 필요' 로만 끝나지 않게
VERSION_CONFLICT_INSTRUCTION = (
    "- 위 상충 중 (판) 이 붙은 것은 같은 규정의 다른 판이다. 현행(질문 기준일에 유효한) 판 값으로 답하고, "
    "다른 판 값은 '이전 기준' 또는 '시행 예정' 으로 시행일과 함께 밝혀라."
)

CITATION_ID_PATTERN = re.compile(r"E\d+")   # [bong][2026-12-07] 답 속 근거 번호 (고쳐 쓴 뒤 번호가 그대로인지 확인)

# [bong][2026-12-07] 답에 근거에 없는 한자 · 가나가 섞였을 때 그 부분만 고치게 하는 말
# => {spans} = 「方式进行」, 「如下」 처럼 짚은 덩어리, {answer} = 처음 답
# => 처음 대화에 이어 "다시 써라" 하면 qwen4 가 앞 답을 글자 그대로 베꼈다 (D008 확인)
#    그래서 근거 없이 짧은 교정 요청 하나로 따로 보낸다 (qwen4 4건 모두 고쳐짐, 근거 번호 유지)
FOREIGN_REWRITE_INSTRUCTION = (
    "아래 글에서 {spans} 부분은 한국어가 아니다. 그 부분만 같은 뜻의 자연스러운 한국어로 바꾸고"
    "(필요 없는 말이면 지우고), 나머지 글자 · 숫자 · [E1] 같은 번호는 그대로 두어라. 고친 글만 출력하라.\n\n{answer}"
)

# 프롬프트 판 → (지시, complex 덧붙임) — 설정 [generate].prompt 로 고른다 (비교 · 되돌리기용)
PROMPTS = {
    "g2": (SYSTEM_PROMPT, COMPLEX_INSTRUCTION),
    "g3": (SYSTEM_PROMPT_G3, COMPLEX_INSTRUCTION_G3),
    "g4": (SYSTEM_PROMPT_G4, COMPLEX_INSTRUCTION),      # complex 덧붙임은 g2 와 같게 (A3 의 "중간 계산 쓰지 않기" 도 빼서)
}
#==============================================================


#----------------------------------------------------------------------
# [bong][2026-12-07] 설정에 쓴 프롬프트 글 다듬기 => 앞뒤 빈 줄 지우고 {REFUSAL_TEXT} 자리에 거절 문장 넣기
# => 거절 판정(is_refusal_text)이 이 문장을 보고 세므로 설정 글에서도 글자를 맞춘다
# -in : prompt_text = '\n…정확히 "{REFUSAL_TEXT}" 라고만 답하라.\n'
# -out: prompt_text:str = '…정확히 "제공된 문서에서 해당 내용을 찾을 수 없습니다." 라고만 답하라.'
#----------------------------------------------------------------------
def fill_refusal_text(prompt_text:str)->str:
    return (prompt_text or "").strip().replace("{REFUSAL_TEXT}", REFUSAL_TEXT)


#----------------------------------------------------------------------
# 거절 답인지
# -in : answer = '제공된 문서에서 해당 내용을 찾을 수 없습니다.'
# -out: True/False
#----------------------------------------------------------------------
def is_refusal(answer:str)->bool:
    # [bong][2026-12-01] 거절 문장만 있을 때만 거절 — 일부만 못 찾았다고 덧붙인 답은 거절이 아님 (arag_core.textutil)
    return is_refusal_text(answer)


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class GenerateConfig:
    max_tokens:int = 600            # 답 상한 (설계서 9장 [llm.max_tokens] generate)
    prompt:str = PROMPT_VERSION     # [bong][2026-12-01] 프롬프트 판 'g2' | 'g3'
    thinking:bool = False           # simple 은 thinking 끔 (4.5.1)
    retry_on_cjk:bool = True        # 근거에 없는 한자 · 가나가 섞이면 1회 고쳐 쓰기 [bong][2026-12-07]
    history_turns:int = 2           # 이전 대화 몇 턴까지 넣을지
    # [bong][2026-12-07] config.toml [generate] 에 직접 쓴 프롬프트 글 — 비어 있으면 코드의 판(prompt)을 쓴다
    #   => 모델마다 맞는 프롬프트가 달라서 코드를 고치지 않고 설정에서 글을 바꾸려고
    system_prompt:str = ""          # 지시 (system 메시지)
    complex_prompt:str = ""         # complex 경로에서 지시 뒤에 덧붙이는 말 (비우면 g2 것)
    # [bong][2026-12-14] 답 첫 줄 '근거: E2, E4' 를 떼어 낼지 — "근거 먼저 고르기" 로 학습한 소형 모델용 (기본 끔 = 예전 그대로)
    evidence_line:bool = False
    # [bong][2026-12-17] 이전 대화의 거절 답('찾을 수 없습니다')은 프롬프트에 넣지 않음 (질문 줄만 남김)
    #   => 학자금 2턴이 모두 거절이면 다음의 전혀 다른 질문도 모델이 따라 거절하던 문제 (근거에 '조부모 3일' 이 있어도)
    #   => 질문은 남겨 두므로 "그럼 유치원은?" 같은 생략 질문의 맥락은 그대로
    history_skip_refusal:bool = True


#----------------------------------------------------------------------
# [bong][2026-12-17] 이전 답이 거절인지 => 첫 줄에 '찾을 수 없' 이 있으면 거절로 본다
#   => 거절 글(REFUSAL_TEXT) 그대로이거나 "제공된 문서에서 대학생 입학 시 지원금에 해당하는 내용은 찾을 수 없습니다." 처럼 바꿔 쓴 것
# -in : answer = '제공된 문서에서 해당 내용을 찾을 수 없습니다.'
# -out: is_refusal:bool
#----------------------------------------------------------------------
REFUSAL_MARK = "찾을 수 없"


def is_refusal_answer(answer:str)->bool:
    text = answer.strip()
    if text == "":
        return False
    first_line = text.splitlines()[0]
    return REFUSAL_MARK in first_line


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class GenerateInput(Contract):
    schema_: Literal["arag.generate_in/0"] = Field("arag.generate_in/0", alias="schema")
    question: str
    history: list[dict] = []                # [{"q": "…", "a": "…"}] 오래된 것 → 최근
    evidence: list[Evidence] = []
    # [bong][2026-12-01] complex 경로 입력 (없으면 simple 프롬프트)
    facts: list[Fact] = []
    topics: list[Topic] = []
    conflicts: list[Conflict] = []
    reasoning: Reasoning | None = None
    # [bong][2026-12-01] 4단계 — direct 경로 · Verify 뒤 다시 생성
    direct: bool = False                    # True 면 근거 없이 잡담 답 (J0)
    avoid_sentences: list[str] = []         # 근거로 확인되지 않아 빼야 할 문장 (6.8)
    prompt: str | None = None               # [bong][2026-12-01] 이번만 프롬프트 판 (None = 설정값) — 계산 유형만 g4 (거절 3문항 수정)
    graph: bool = False                     # [bong][2026-12-02] 그래프 근거가 들어 있으면 True — GRAPH_INSTRUCTION 을 덧붙인다 (온톨로지 2단계)
    # [bong][2026-12-17] AR-004 판 간 상충 답 정책 — 'current_first' 면 판 안내가 붙은 상충에 "현행 판 기준" 지시 한 줄
    #   => '' · 'ask' 면 지시 없음 (판 안내 줄만 붙고 지금처럼 확인 필요 안내)
    version_conflict_policy: str = ""
    # [bong][2026-12-18] AR-015 (선택 실험 T017) 사전에 걸린 일상어 → 규정 용어 ['할아버지 = 조부모']
    #   => 비어 있으면(기본) 프롬프트가 지금과 글자까지 같다. pipeline 이 [generate].term_hint 켬일 때만 채운다
    term_hints: list[str] = []


class GenerateOutput(Contract):
    schema_: Literal["arag.generate_out/0"] = Field("arag.generate_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    error: str | None = None
    answer: str = ""
    refused: bool = False                   # 거절 답인지
    citations: list[dict] = []              # [{"eid","doc_id","doc_title","chunk_ids","page_from","page_to"}]
    removed_citations: list[str] = []       # 근거에 없는 번호라 지운 것
    retried: bool = False                   # 한자 · 가나 때문에 고쳐 쓰게 했는지
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cached_tokens: int = 0
    llm_ms: float = 0.0
    # [bong][2026-12-07] 본 답을 만든 첫 LLM 호출의 생성 속도 (고쳐 쓰기 호출은 빼고) — 서버가 timings 를 안 주면 None
    ttft_ms: float | None = None            # 첫 토큰까지(ms)
    tps: float | None = None                # 생성 속도(토큰/초)
    prompt_version: str = PROMPT_VERSION
    selected_evidence: list[str] | None = None   # [bong][2026-12-14] 모델이 첫 줄에 먼저 고른 근거 번호 (evidence_line 켤 때만)
    # [bong][2026-12-16] AR-010 스트리밍 기록 (사건 받는 곳이 없으면 늘 False · 'derived' · [])
    streamed: bool = False                  # 본 답을 stream 으로 받았는지
    ttft_mode: str = "derived"              # 'stream' = 첫 조각 시각으로 직접 잰 TTFT, 'derived' = 요청~응답 − 생성 시간
    resets: list[str] = []                  # 이 Generate 안에서 낸 reset 사유 ['cjk'] · ['fallback']
    # [bong][2026-12-17] 본 답을 만든 LLM 모델 이름 (설정 [llm].model 그대로, 예: '/Volumes/데이터/model/qwen4-35b-a3b-reap25-ssd')
    #   => 답 끝 줄에 TTFT · TPS 와 같이 보여 주려고. 가짜 LLM 처럼 model_name 이 없으면 ''
    model: str = ""


#######################################################################################################
# Generate 블록
#######################################################################################################
class Generate:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : llm = LLM 포트 (27B)
    # -option : cfg, recorder
    #------------------------------------------------------------------
    def __init__(self, llm, cfg:GenerateConfig|None=None, recorder=NOOP_RECORDER):
        assert llm is not None, f'llm is empty'
        if cfg is None:
            cfg = GenerateConfig()
        self.llm = llm
        self.cfg = cfg
        self.recorder = recorder
        assert cfg.prompt in PROMPTS, f'generate prompt is wrong:{cfg.prompt}'

    #------------------------------------------------------------------
    # [bong][2026-12-07] 이번에 쓸 프롬프트 고르기
    # => 1) 이번만 다른 판을 달라고 했으면(inp.prompt, 계산 유형 등) 코드의 그 판
    #    2) 설정에 글(system_prompt)이 있으면 그 글
    #    3) 아니면 코드의 판(cfg.prompt)
    # -in : requested_version = inp.prompt ('' 이면 요청 없음)
    # -out: (판 이름, 지시, complex 덧붙임) — 설정 글이면 판 이름은 'config'
    #------------------------------------------------------------------
    def _pick_prompt(self, requested_version:str|None):
        if requested_version and requested_version in PROMPTS:
            system_prompt, complex_instruction = PROMPTS[requested_version]
            return requested_version, system_prompt, complex_instruction
        if self.cfg.system_prompt:
            system_prompt = fill_refusal_text(self.cfg.system_prompt)
            complex_instruction = COMPLEX_INSTRUCTION
            if self.cfg.complex_prompt:
                complex_instruction = fill_refusal_text(self.cfg.complex_prompt)
            return "config", system_prompt, complex_instruction
        system_prompt, complex_instruction = PROMPTS[self.cfg.prompt]
        return self.cfg.prompt, system_prompt, complex_instruction

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "generate", "version": BLOCK_VERSION, "prompt": PROMPT_VERSION,   # 기본 판 (실제 쓰는 판은 cfg.prompt)
                "input": "arag.generate_in/0", "output": "arag.generate_out/0",
                "ports": {"required": ["LLM"], "optional": ["Recorder"]}}

    #------------------------------------------------------------------
    # 사용자 메시지 만들기 => [이전 대화] [근거] [질문]
    # -in : inp = GenerateInput
    # -out: content:str
    #------------------------------------------------------------------
    def _make_user_content(self, inp:GenerateInput)->str:
        parts:list = []

        # 이전 대화 (최근 N 턴)
        recent_turns = inp.history[-self.cfg.history_turns:] if self.cfg.history_turns > 0 else []
        if len(recent_turns) > 0:
            lines:list = ["[이전 대화]"]
            for turn in recent_turns:
                lines.append(f'사용자: {turn.get("q", "")}')
                previous_answer = turn.get("a", "")
                # [bong][2026-12-17] 거절 답은 빼고 질문만 (history_skip_refusal)
                if self.cfg.history_skip_refusal and is_refusal_answer(previous_answer):
                    continue
                lines.append(f'도우미: {previous_answer}')
            parts.append("\n".join(lines))

        #==============================================================
        # [bong][2026-12-18] AR-015 (선택 실험) 일상어 → 규정 용어 한 줄 — 사전에 걸린 질문에만, 근거 앞에
        #   => 근거에 '조부모 사망 3일' 이 있어도 "'할아버지' 는 명시돼 있지 않다" 며 거절하던 문제 (12-17 조사)
        #==============================================================
        if len(inp.term_hints) > 0:
            parts.append("[용어]\n" + "\n".join(inp.term_hints))

        # 근거
        evidence_texts = [format_evidence(item) for item in inp.evidence]   # 근거마다 번호 붙인 글
        parts.append("[근거]\n" + "\n\n".join(evidence_texts))

        #==============================================================
        # [bong][2026-12-01] complex — 통합 근거 · 상충 · 추론 결과 · 계산 확인 (6.7)
        #==============================================================
        if len(inp.facts) > 0:
            parts.append("[통합 근거]\n" + format_facts(facts=inp.facts, topics=inp.topics))
        if len(inp.conflicts) > 0:
            #==============================================================
            # [bong][2026-12-17] AR-004 같은 규정의 다른 판끼리 상충이면 다음 줄에 판 시점 안내 '(판) …'
            #   => 판 안내가 하나도 없으면 예전과 글자까지 같다 (FR-011)
            #==============================================================
            conflict_lines:list = []
            has_version_note = False
            for conflict in inp.conflicts:
                conflict_lines.append(f'- {conflict.note}')                         # 상충 한 줄
                if conflict.version_note:
                    conflict_lines.append(f'  (판) {conflict.version_note}')        # 두 판 시행일 · 상태
                    has_version_note = True
            if has_version_note and inp.version_conflict_policy == "current_first":
                conflict_lines.append(VERSION_CONFLICT_INSTRUCTION)
            parts.append("[상충]\n" + "\n".join(conflict_lines))
            #==============================================================
        if inp.reasoning is not None and len(inp.reasoning.conclusions) > 0:
            # [bong][2026-12-01] g3 부터 A6: 계산이 틀린 결론은 틀린 값을 빼고 넘긴다
            # [bong][2026-12-01] A6 은 프롬프트 판과 상관없이 늘 적용 (틀린 값과 맞는 값이 함께 들어가면 거절함 — A026)
            parts.append(self._format_reasoning(inp.reasoning, drop_wrong_calc=True))
        #==============================================================

        # [bong][2026-12-01] Verify 에서 걸린 문장 — 빼고 다시 쓰라는 지시
        if len(inp.avoid_sentences) > 0:
            avoid_lines = [f'- {sentence}' for sentence in inp.avoid_sentences]   # 뺄 문장 목록
            parts.append("[빼야 할 문장] 아래 문장은 근거로 확인되지 않는다. 이 내용은 빼고 근거로 확인되는 내용만으로 다시 답하라.\n"
                         + "\n".join(avoid_lines))

        # 질문
        parts.append(f'[질문] {inp.question}')
        return "\n\n".join(parts)

    #------------------------------------------------------------------
    # [bong][2026-12-01] 계산이 들어간 결론이 있는지 (calc 글이 있고 다시 계산이 됨)
    # -in : reasoning = Reasoning 또는 None
    # -out: True/False
    #------------------------------------------------------------------
    @staticmethod
    def _has_calc(reasoning)->bool:
        if reasoning is None:
            return False
        for conclusion in reasoning.conclusions:
            has_calc_text = bool(conclusion.get("calc"))
            was_checked = conclusion.get("calc_ok") is not None
            if has_calc_text and was_checked:
                return True
        return False

    #------------------------------------------------------------------
    # [bong][2026-12-01] 추론 결과 글 => [추론 결과] 결론 · 근거 번호 · 계획 · 상충 안내 + [계산 확인]
    # -in : reasoning = Reasoning
    # -out: text:str
    #------------------------------------------------------------------
    # -option : drop_wrong_calc = True 면 계산이 틀린 결론의 글(틀린 값)을 빼고 "계산 확인 값" 으로 바꿔 넣는다
    #           [bong][2026-12-01] A6 — 틀린 값과 맞는 값이 둘 다 들어가 Generate 가 거절하던 것(A026) 막음
    #------------------------------------------------------------------
    @staticmethod
    def _format_reasoning(reasoning:Reasoning, drop_wrong_calc:bool=False)->str:
        lines:list = ["[추론 결과]"]
        calc_lines:list = []
        for conclusion in reasoning.conclusions:
            because = ",".join(conclusion.get("because") or [])
            calc = conclusion.get("calc") or ""
            is_wrong_calc = conclusion.get("calc_ok") is False
            #-------------------------------------------------------------------
            if is_wrong_calc and drop_wrong_calc:
                # [bong][2026-12-01] 이어진 식이면 마지막 맞는 값만 결론으로 (틀린 결론 글은 넣지 않음)
                lines.append(f'- 계산 결론: {calc} → 맞는 값 {conclusion.get("calc_value"):g} [{because}]')
            #-------------------------------------------------------------------
            else:
                lines.append(f'- {conclusion.get("claim", "")} [{because}]')
            #-------------------------------------------------------------------
            if conclusion.get("calc_ok") is False:
                calc_lines.append(f'- {conclusion.get("calc_step") or calc} → 맞는 값 {conclusion.get("calc_value"):g} (추론 결과의 값은 틀림)')
            #-------------------------------------------------------------------
            elif calc:
                calc_lines.append(f'- {calc} (확인됨)')
        if reasoning.plan:
            lines.append(f'- 답변 방향: {reasoning.plan}')
        if reasoning.conflict_policy:
            lines.append(f'- 상충 안내: {reasoning.conflict_policy}')
        if len(calc_lines) > 0:
            lines.append("[계산 확인]")
            lines.extend(calc_lines)
        return "\n".join(lines)

    #------------------------------------------------------------------
    # 실행
    # -in : inp = GenerateInput
    # -out: GenerateOutput
    #------------------------------------------------------------------
    async def run(self, inp:GenerateInput)->GenerateOutput:
        assert inp.question, f'question is empty'

        # [bong][2026-12-01] direct 경로 — 근거 없이 잡담 답
        if inp.direct:
            return await self._run_direct(inp)

        # 1) 근거가 없으면 LLM 없이 거절
        if len(inp.evidence) == 0:
            return GenerateOutput(answer=REFUSAL_TEXT, refused=True)

        # [bong][2026-12-01] complex 입력이 있으면 지시를 더한다
        is_complex = len(inp.facts) > 0 or inp.reasoning is not None
        prompt_version, base_prompt, complex_instruction = self._pick_prompt(inp.prompt)   # [bong][2026-12-07] 설정 글 우선
        system_prompt = base_prompt
        if is_complex:
            system_prompt = base_prompt + "\n" + complex_instruction
        # [bong][2026-12-01] 계산 결론이 있으면 — 공식에 질문의 값을 넣은 계산은 근거로 확인된 답 (A026 거절)
        #   => 문서에는 산정 공식만 있고 질문의 값(20km · 1,600원)이 없어 27B 가 "문서에 없다" 며 거절했다
        if self._has_calc(inp.reasoning):
            system_prompt = system_prompt + "\n" + CALC_INSTRUCTION
        # [bong][2026-12-02] 그래프 근거가 있을 때만 (온톨로지통합 설계서 6.5) — 꺼 두면 프롬프트가 지금과 같다
        has_graph_evidence = inp.graph
        for evidence_item in inp.evidence:
            if evidence_item.source == "graph":
                has_graph_evidence = True           # 근거에 그래프가 끼어 있으면 스스로 켠다 (경로마다 GenerateInput 을 고치지 않으려고)
                break
        if has_graph_evidence:
            system_prompt = system_prompt + "\n" + GRAPH_INSTRUCTION
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": self._make_user_content(inp)}]

        with self.recorder.span("generate", stage="generate", kind="stage") as span:
            output = GenerateOutput(prompt_version=prompt_version)      # [bong][2026-12-01] 실제 쓴 판
            try:
                # 2) 생성 — [bong][2026-12-16] AR-010 사건 받는 곳이 있으면 조각을 흘린다 (없으면 지금과 같은 chat())
                result = await self._chat(messages=messages, output=output, stream=True)
                #==============================================================
                # [bong][2026-12-07] 근거에 없는 한자 · 가나가 섞이면 그 부분만 고치게 1회 더
                # => 예전에는 같은 메시지를 다시 보냈는데 temperature 0 이라 같은 답이 또 나왔다 (q4p2 4문항 그대로)
                # => 근거에 원래 있는 표기(甲 · 乙)는 세지 않는다
                #==============================================================
                if self.cfg.retry_on_cjk:
                    result = await self._rewrite_foreign(result=result, evidence=inp.evidence, output=output)
            except PortError as e:
                span.set(status="error", error=str(e))
                return GenerateOutput(status="error", error=str(e))

            # 3) 인용 후처리
            raw_answer = result.text.strip()
            #==============================================================
            # [bong][2026-12-14] 근거 먼저 고르기 — 첫 줄 '근거: …' 은 떼어 따로 남기고 답만 쓴다
            # => 떼지 않으면 '근거: E2' 줄이 사용자 답 · 거절 판정 · 인용 정리에 섞인다
            #==============================================================
            if self.cfg.evidence_line:
                selected, raw_answer = split_evidence_line(raw_answer)
                output.selected_evidence = selected
            #==============================================================
            answer, removed = self._clean_citations(answer=raw_answer, evidence=inp.evidence)
            output.answer = answer
            output.removed_citations = removed
            output.refused = is_refusal(answer)
            output.citations = self._collect_citations(answer=answer, evidence=inp.evidence)

            span.set(output={"answer_chars": len(answer), "refused": output.refused,
                             "citations": [citation["eid"] for citation in output.citations],
                             "removed_citations": removed, "retried": output.retried},
                     tokens_in=output.tokens_in, tokens_out=output.tokens_out,
                     ttft_ms=output.ttft_ms, tps=output.tps,       # [bong][2026-12-07] 생성 속도
                     # [bong][2026-12-16] AR-010 obs (FR-009) — ttft_ms 의 뜻은 ttft_mode 로 구분
                     streamed=output.streamed, ttft_mode=output.ttft_mode, resets=list(output.resets))
        return output

    #------------------------------------------------------------------
    # [bong][2026-12-01] direct 경로 — 잡담에 짧게 (이전 대화 포함)
    # -in : inp = GenerateInput (direct=True)
    # -out: GenerateOutput (refused=False)
    #------------------------------------------------------------------
    async def _run_direct(self, inp:GenerateInput)->GenerateOutput:
        messages:list = [{"role": "system", "content": DIRECT_PROMPT}]
        recent_turns = inp.history[-self.cfg.history_turns:] if self.cfg.history_turns > 0 else []
        for turn in recent_turns:
            messages.append({"role": "user", "content": turn.get("q", "")})
            messages.append({"role": "assistant", "content": turn.get("a", "")})
        messages.append({"role": "user", "content": inp.question})

        output = GenerateOutput()
        with self.recorder.span("generate.direct", stage="generate", kind="stage") as span:
            try:
                result = await self._chat(messages=messages, output=output, stream=True)   # [bong][2026-12-16] AR-010 잡담도 흘림
            except PortError as e:
                return GenerateOutput(status="error", error=str(e))
            # [bong][2026-12-07] 잡담 답도 생성 속도 남김
            span.set(tokens_in=output.tokens_in, tokens_out=output.tokens_out,
                     ttft_ms=output.ttft_ms, tps=output.tps,
                     streamed=output.streamed, ttft_mode=output.ttft_mode, resets=list(output.resets))   # [bong][2026-12-16] AR-010
        output.answer = result.text.strip()
        output.refused = False
        return output

    #------------------------------------------------------------------
    # [bong][2026-12-07] 답에 근거에 없는 한자 · 가나가 섞였으면 그 부분만 한국어로 고치게 1회 더 부르기
    # => 처음 대화(근거 포함)에 잇지 않고 짧은 교정 요청 하나로 보낸다 — 이어 보내면 앞 답을 그대로 베낌
    # => 고친 글의 외국 글자가 더 적고 근거 번호가 그대로일 때만 바꾼다 (아니면 처음 답 유지)
    # -in : result = 처음 답 LLMResult
    # -in : evidence = 근거 목록 (여기 있는 글자는 써도 됨)
    # -in : output = GenerateOutput (retried · 토큰 누적)
    # -out: 고른 LLMResult (처음 답 또는 고친 답)
    #------------------------------------------------------------------
    async def _rewrite_foreign(self, result, evidence:list, output:GenerateOutput):
        # 1) 근거 글 전체 — 이 안에 있는 글자는 외국 글자로 세지 않음
        evidence_texts = [evidence_item.text for evidence_item in evidence]   # 근거마다 본문만
        allowed_text = "\n".join(evidence_texts)

        # 2) 섞인 외국 글자 덩어리 찾기 — 없으면 처음 답 그대로
        first_answer = result.text.strip()
        foreign_spans = find_foreign_spans(text=first_answer, allowed_text=allowed_text)
        if len(foreign_spans) == 0:
            return result

        # 3) 짚은 덩어리만 고치라는 교정 요청 하나로 부름
        output.retried = True
        quoted_spans = []
        for foreign_span in foreign_spans:
            quoted_spans.append(f"「{foreign_span}」")                     # 「方式进行」 처럼 짚어 줌
        rewrite_content = FOREIGN_REWRITE_INSTRUCTION.format(spans=", ".join(quoted_spans), answer=first_answer)
        rewrite_messages = [{"role": "user", "content": rewrite_content}]
        rewrite_result = await self._chat(messages=rewrite_messages, output=output)
        rewritten_answer = rewrite_result.text.strip()

        # 4) 나아졌을 때만 바꿈 — 외국 글자가 줄고 · 비지 않고 · 근거 번호 [E1] 들이 그대로
        first_count = len(find_foreign_chars(text=first_answer, allowed_text=allowed_text))
        rewritten_count = len(find_foreign_chars(text=rewritten_answer, allowed_text=allowed_text))
        has_fewer_foreign = rewritten_count < first_count
        is_not_empty = rewritten_answer != ""
        same_citations = sorted(CITATION_ID_PATTERN.findall(first_answer)) == sorted(CITATION_ID_PATTERN.findall(rewritten_answer))
        if has_fewer_foreign and is_not_empty and same_citations:
            #==============================================================
            # [bong][2026-12-16] AR-010 고친 답을 쓰기로 했으면 화면의 옛 답을 지우게 reset("cjk") → 고친 답을 통째로 보냄
            # => 고쳐 쓰기 호출은 흘리지 않는다 — 고친 답을 쓸지 끝까지 봐야 알아서 (안 쓰면 화면은 처음 답 그대로 맞음)
            #==============================================================
            await self._reset_and_send(reason="cjk", text=rewrite_result.text, output=output)
            return rewrite_result
        return result

        # 3) 앞 답을 보여 주고 고쳐 쓰라고 다시 부름
        output.retried = True
        foreign_text = " ".join(first_foreign)
        rewrite_messages = list(messages)
        rewrite_messages.append({"role": "assistant", "content": result.text})
        rewrite_messages.append({"role": "user", "content": FOREIGN_REWRITE_INSTRUCTION.format(chars=foreign_text)})
        rewrite_result = await self._chat(messages=rewrite_messages, output=output)

        # 4) 더 나아졌을 때만 바꿈
        rewrite_foreign = find_foreign_chars(text=rewrite_result.text, allowed_text=allowed_text)
        is_better = len(rewrite_foreign) < len(first_foreign) and rewrite_result.text.strip() != ""
        if is_better:
            return rewrite_result
        return result

    #------------------------------------------------------------------
    # LLM 한 번 + 출력에 토큰 · 시간 더하기
    # -in : messages, output = 누적할 GenerateOutput
    # -out: LLMResult
    # [bong][2026-12-16] AR-010 stream=True 이고 질문에 사건 받는 곳이 있으면 chat_stream 으로 조각을 흘린다
    # -option : stream = 흘려도 되는 호출인지 (본 답 · 잡담 = True, 한자 고쳐 쓰기 = False) (default=False)
    #------------------------------------------------------------------
    async def _chat(self, messages:list, output:GenerateOutput, stream:bool=False):
        sink = current_sink()                                    # 사건 받는 곳 (평가 · MCP 는 None)
        can_stream = hasattr(self.llm, "chat_stream")            # 가짜 LLM 등 chat_stream 이 없으면 한 번에
        if stream and sink is not None and can_stream:
            result = await self._chat_streaming(messages=messages, output=output, sink=sink)
        else:
            result = await self.llm.chat(messages, max_tokens=self.cfg.max_tokens, thinking=self.cfg.thinking)
        output.llm_calls += 1
        output.tokens_in += result.tokens_in
        output.tokens_out += result.tokens_out
        output.cached_tokens += result.cached_tokens
        output.llm_ms += result.service_ms
        # [bong][2026-12-07] 첫 호출(본 답)의 TTFT · TPS 만 남김 — 고쳐 쓰기 호출은 짧아서 섞으면 값이 흐려짐
        if output.llm_calls == 1:
            output.ttft_ms = result.ttft_ms
            output.tps = result.tps
            output.streamed = result.streamed                    # [bong][2026-12-16] AR-010
            output.ttft_mode = result.ttft_mode
            output.model = getattr(self.llm, "model_name", "")   # [bong][2026-12-17] 답 끝 줄에 보일 모델 이름
        return result

    #------------------------------------------------------------------
    # [bong][2026-12-16] AR-010 스트리밍 호출 하나 => 조각은 sink.token 으로, 실패해서 한 번에 받았으면 그 답을 통째로 보냄
    # -in : messages, output = GenerateOutput (resets 기록), sink = EventSink
    # -out: LLMResult
    #------------------------------------------------------------------
    async def _chat_streaming(self, messages:list, output:GenerateOutput, sink):
        # 조각을 이미 보낸 뒤 실패하면 → 화면을 비우게 reset("fallback")
        async def on_fallback():
            output.resets.append("fallback")
            await sink.reset("fallback")

        result = await self.llm.chat_stream(messages, max_tokens=self.cfg.max_tokens, thinking=self.cfg.thinking,
                                            on_token=sink.token, on_fallback=on_fallback)
        # 대체(한 번에 받기)였으면 → 받은 답을 조각 하나로 보냄 (화면에 아무것도 없거나 reset 뒤라 처음부터)
        if result.stream_fallback:
            if "stream_fallback" not in sink.degraded:
                sink.degraded.append("stream_fallback")
            await sink.token(result.text)
        sink.truncated = result.finish_reason == "length"        # max_tokens 로 잘림 → 화면 끝 '(길이 제한으로 잘림)'
        return result

    #------------------------------------------------------------------
    # [bong][2026-12-16] AR-010 답을 통째로 바꿨을 때 => reset 사건 + 새 답을 조각 하나로 (사건 받는 곳이 없으면 아무 일도 안 함)
    # -in : reason = 'cjk', text = 새 답 원문, output = GenerateOutput (resets 기록)
    #------------------------------------------------------------------
    async def _reset_and_send(self, reason:str, text:str, output:GenerateOutput):
        sink = current_sink()
        if sink is None:
            return
        output.resets.append(reason)
        await sink.reset(reason)
        await sink.token(text)

    #------------------------------------------------------------------
    # 없는 근거 번호 지우기
    # -in : answer = '… [E1][E7]', evidence = 근거 목록 (E1~E3)
    # -out: cleaned:str, removed:list = ['E7']
    #------------------------------------------------------------------
    @staticmethod
    def _clean_citations(answer:str, evidence:list):
        valid_ids = {item.eid for item in evidence}         # 있는 근거 번호 모음
        removed:list = []

        # 괄호 하나 안의 번호들을 하나씩 확인 → 남는 것만 다시 쓴다
        def replace_group(match):
            ids = [part.strip() for part in match.group(1).split(",")]   # 'E1, E7' → ['E1','E7']
            kept:list = []
            for eid in ids:
                if eid in valid_ids:
                    kept.append(eid)
                else:
                    removed.append(eid)
            if len(kept) == 0:
                return ""
            return "[" + ", ".join(kept) + "]"

        cleaned = CITATION_PATTERN.sub(replace_group, answer)
        return cleaned, removed

    #------------------------------------------------------------------
    # 답에 나온 인용 → 근거 정보
    # -in : answer, evidence
    # -out: citations:list[dict] (처음 나온 순서)
    #------------------------------------------------------------------
    @staticmethod
    def _collect_citations(answer:str, evidence:list)->list:
        evidence_by_id = {item.eid: item for item in evidence}     # eid → Evidence
        citations:list = []
        seen:set = set()
        for match in CITATION_PATTERN.finditer(answer):
            for eid in match.group(1).split(","):
                eid = eid.strip()
                if eid in seen or eid not in evidence_by_id:
                    continue
                seen.add(eid)
                item = evidence_by_id[eid]
                citations.append({"eid": eid, "doc_id": item.doc_id, "doc_title": item.doc_title,
                                  "chunk_ids": item.chunk_ids, "page_from": item.page_from, "page_to": item.page_to,
                                  "version": item.version})      # [bong][2026-12-16] AR-003 판 표시 ('' = 판 묶음 밖)
        return citations

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:GenerateInput)->GenerateOutput:
        return asyncio.run(self.run(inp))
