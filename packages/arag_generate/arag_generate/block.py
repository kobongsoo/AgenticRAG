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
from arag_core.textutil import has_cjk_ideograph

__all__ = ["GenerateConfig", "GenerateInput", "GenerateOutput", "Generate", "REFUSAL_TEXT", "is_refusal"]

BLOCK_VERSION = "0.1.0"
PROMPT_VERSION = "g2"           # 프롬프트를 바꾸면 올린다 (실행 기록 versions.prompts) — [bong][2026-12-01] g2: complex 입력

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
DIRECT_PROMPT = (
    "너는 회사 문서 기반 질의응답 도우미다. 사용자의 인사·잡담에 한국어로 한두 문장으로 짧게 답하라.\n"
    "- 회사 규정·제도에 대한 사실을 지어내지 마라. 그런 질문이면 구체적으로 물어봐 달라고 안내하라."
)

# [bong][2026-12-01] complex 경로에서 지시문 뒤에 더하는 말 (6.7)
COMPLEX_INSTRUCTION = (
    "- [추론 결과]와 [통합 근거]는 정리를 돕는 참고다. 원문 [근거]와 어긋나면 원문을 따르라.\n"
    "- [계산 확인]에 맞는 값이 있으면 그 값을 써라."
)


#----------------------------------------------------------------------
# 거절 답인지
# -in : answer = '제공된 문서에서 해당 내용을 찾을 수 없습니다.'
# -out: True/False
#----------------------------------------------------------------------
def is_refusal(answer:str)->bool:
    return "찾을 수 없습니다" in answer


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class GenerateConfig:
    max_tokens:int = 600            # 답 상한 (설계서 9장 [llm.max_tokens] generate)
    thinking:bool = False           # simple 은 thinking 끔 (4.5.1)
    retry_on_cjk:bool = True        # 한자 섞이면 1회 재생성
    history_turns:int = 2           # 이전 대화 몇 턴까지 넣을지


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


class GenerateOutput(Contract):
    schema_: Literal["arag.generate_out/0"] = Field("arag.generate_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    error: str | None = None
    answer: str = ""
    refused: bool = False                   # 거절 답인지
    citations: list[dict] = []              # [{"eid","doc_id","doc_title","chunk_ids","page_from","page_to"}]
    removed_citations: list[str] = []       # 근거에 없는 번호라 지운 것
    retried: bool = False                   # 한자 때문에 다시 생성했는지
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cached_tokens: int = 0
    llm_ms: float = 0.0
    prompt_version: str = PROMPT_VERSION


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

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "generate", "version": BLOCK_VERSION, "prompt": PROMPT_VERSION,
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
                lines.append(f'도우미: {turn.get("a", "")}')
            parts.append("\n".join(lines))

        # 근거
        evidence_texts = [format_evidence(item) for item in inp.evidence]   # 근거마다 번호 붙인 글
        parts.append("[근거]\n" + "\n\n".join(evidence_texts))

        #==============================================================
        # [bong][2026-12-01] complex — 통합 근거 · 상충 · 추론 결과 · 계산 확인 (6.7)
        #==============================================================
        if len(inp.facts) > 0:
            parts.append("[통합 근거]\n" + format_facts(facts=inp.facts, topics=inp.topics))
        if len(inp.conflicts) > 0:
            conflict_lines = [f'- {conflict.note}' for conflict in inp.conflicts]   # 상충 한 줄씩
            parts.append("[상충]\n" + "\n".join(conflict_lines))
        if inp.reasoning is not None and len(inp.reasoning.conclusions) > 0:
            parts.append(self._format_reasoning(inp.reasoning))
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
    # [bong][2026-12-01] 추론 결과 글 => [추론 결과] 결론 · 근거 번호 · 계획 · 상충 안내 + [계산 확인]
    # -in : reasoning = Reasoning
    # -out: text:str
    #------------------------------------------------------------------
    @staticmethod
    def _format_reasoning(reasoning:Reasoning)->str:
        lines:list = ["[추론 결과]"]
        calc_lines:list = []
        for conclusion in reasoning.conclusions:
            because = ",".join(conclusion.get("because") or [])
            lines.append(f'- {conclusion.get("claim", "")} [{because}]')
            calc = conclusion.get("calc") or ""
            #-------------------------------------------------------------------
            if conclusion.get("calc_ok") is False:
                calc_lines.append(f'- 식 {calc.split("=")[0].strip()} = {conclusion.get("calc_value"):g} (추론 결과의 값은 틀림)')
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
        system_prompt = SYSTEM_PROMPT
        if is_complex:
            system_prompt = SYSTEM_PROMPT + "\n" + COMPLEX_INSTRUCTION
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": self._make_user_content(inp)}]

        with self.recorder.span("generate", stage="generate", kind="stage") as span:
            output = GenerateOutput()
            try:
                # 2) 생성 (한자가 섞이면 1회 더)
                result = await self._chat(messages=messages, output=output)
                if self.cfg.retry_on_cjk and has_cjk_ideograph(result.text):
                    output.retried = True
                    result = await self._chat(messages=messages, output=output)
            except PortError as e:
                span.set(status="error", error=str(e))
                return GenerateOutput(status="error", error=str(e))

            # 3) 인용 후처리
            answer, removed = self._clean_citations(answer=result.text.strip(), evidence=inp.evidence)
            output.answer = answer
            output.removed_citations = removed
            output.refused = is_refusal(answer)
            output.citations = self._collect_citations(answer=answer, evidence=inp.evidence)

            span.set(output={"answer_chars": len(answer), "refused": output.refused,
                             "citations": [citation["eid"] for citation in output.citations],
                             "removed_citations": removed, "retried": output.retried},
                     tokens_in=output.tokens_in, tokens_out=output.tokens_out)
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
        with self.recorder.span("generate.direct", stage="generate", kind="stage"):
            try:
                result = await self._chat(messages=messages, output=output)
            except PortError as e:
                return GenerateOutput(status="error", error=str(e))
        output.answer = result.text.strip()
        output.refused = False
        return output

    #------------------------------------------------------------------
    # LLM 한 번 + 출력에 토큰 · 시간 더하기
    # -in : messages, output = 누적할 GenerateOutput
    # -out: LLMResult
    #------------------------------------------------------------------
    async def _chat(self, messages:list, output:GenerateOutput):
        result = await self.llm.chat(messages, max_tokens=self.cfg.max_tokens, thinking=self.cfg.thinking)
        output.llm_calls += 1
        output.tokens_in += result.tokens_in
        output.tokens_out += result.tokens_out
        output.cached_tokens += result.cached_tokens
        output.llm_ms += result.service_ms
        return result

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
                                  "chunk_ids": item.chunk_ids, "page_from": item.page_from, "page_to": item.page_to})
        return citations

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:GenerateInput)->GenerateOutput:
        return asyncio.run(self.run(inp))
