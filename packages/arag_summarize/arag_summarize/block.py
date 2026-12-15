#----------------------------------------------------------------------
# Summarize 블록 (설계서 6.4 · 4.6.3) — complex 경로만
# - "요약" 이 아니라 **질문 기준 근거 추출**: 근거(절)마다 질문에 필요한 사실만 JSON 노트로
#   1) 짧고 확실한 근거(토큰 ≤ passthrough_tokens 이고 rel ≥ passthrough_rel)는 부르지 않고 원문 통과
#   2) 나머지는 근거마다 LLM(Qwen3.5-4B, A30) 1회 — 한꺼번에 동시에 보낸다
#   3) 검증(규칙): quote 가 근거 원문에 실제로 있는지, numbers 의 숫자가 원문에 있는지
#      => 없으면 그 사실 · 숫자를 버린다 (요약 단계의 숫자 · 조건 왜곡을 막는 장치)
# - 필요한 포트 : LLM (없거나 실패하면 그 근거는 원문 통과, degraded=['no_summarizer'] — 4.6.4)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = Summarize(llm=qwen_small, cfg=SummarizeConfig())
# output = await block.run(SummarizeInput(question="…", evidence=analyze_output.evidence))
# output.notes   # [Note(eid="E1", facts=[…]), …]
#--------------------------------------------------------------------------------
import asyncio
import time
from dataclasses import dataclass
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import Contract, Evidence, Fact, Note
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER
from arag_core.textutil import extract_json, extract_numbers, normalize_for_match

__all__ = ["SummarizeConfig", "SummarizeInput", "SummarizeOutput", "Summarize", "NOTE_JSON_SCHEMA"]

BLOCK_VERSION = "0.1.0"
PROMPT_VERSION = "s2"          # [bong][2026-12-01] s1 → s2 : facts 에서 page 를 뺌 (아래 스키마 주석)

# 노트 JSON 모양 (4B 는 vLLM json_schema 로 강제 — A30 측정에서 동작 확인)
# [bong][2026-12-01] facts.page(정수 칸)를 뺌
#   => 4B 가 "page": 25 숫자 뒤에서 공백만 이어 쓰다 max_tokens(400)에서 잘림 — 근거 5건 중 2~3건 (report/질문흐름도_예시_20261201.md 4장-1)
#   => page 를 빼거나 문자열 칸으로 바꾸면 10/10 정상 종료 (요청마다 disable_any_whitespace 는 서버가 무시함)
#   => 근거에 쪽 번호가 없어도 모델이 지어냈고(25), 뒤 단계에서 쓰지 않음 → 사실의 page 는 근거의 page_from 으로 채움
NOTE_JSON_SCHEMA:dict = {
    "type": "object",
    "properties": {
        "facts": {"type": "array", "items": {
            "type": "object",
            "properties": {"claim": {"type": "string"}, "quote": {"type": "string"}},
            "required": ["claim", "quote"]}},
        "conditions": {"type": "array", "items": {"type": "string"}},
        "numbers": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["facts"],
}

# 지시문 (설계서 6.4) — 질문 · 근거는 뒤에 붙인다
INSTRUCTION = (
    "아래 JSON 하나로만 답하라. 근거에 없는 내용은 쓰지 마라.\n"
    "- facts: 질문과 관련된 사실. claim(한 문장), quote(근거 원문 그대로, 40자 이내)\n"   # [bong][2026-12-01] page 뺌
    "- conditions: 예외·적용 대상·기간·승인 조건 (원문 표현 유지)\n"
    "- numbers: 금액·일수·비율 등 숫자는 단위까지 원문 그대로\n"
    '- 관련 사실이 없으면 {"facts": []}'
)
SYSTEM_PROMPT = "너는 회사 문서에서 질문에 필요한 사실만 뽑는 도우미다."


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class SummarizeConfig:
    passthrough_tokens:int = 400        # 이 이하이고
    passthrough_rel:float = 0.8         # J2 가 이 이상이면 요약 없이 원문 통과 (6.4)
    max_tokens:int = 400                # 노트 출력 상한 (250 에서 잘림 1/8 → 400, A30 측정 5.3) — [bong][2026-12-15] 768 로 올렸다가 400 으로 되돌림 (768 은 이득 없이 느림, 잘리면 원문 통과)
    use_json_schema:bool = True         # 서버가 json_schema 를 받으면


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class SummarizeInput(Contract):
    schema_: Literal["arag.summarize_in/0"] = Field("arag.summarize_in/0", alias="schema")
    question: str
    evidence: list[Evidence]


class SummarizeOutput(Contract):
    schema_: Literal["arag.summarize_out/0"] = Field("arag.summarize_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    error: str | None = None
    degraded: list[str] = []
    notes: list[Note] = []                  # 근거와 같은 순서
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    timings_ms: dict[str, float] = {}


#######################################################################################################
# Summarize 블록
#######################################################################################################
class Summarize:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : llm = LLM 포트 (Qwen3.5-4B) — None 이면 모두 원문 통과
    # -option : cfg, recorder
    #------------------------------------------------------------------
    def __init__(self, llm=None, cfg:SummarizeConfig|None=None, recorder=NOOP_RECORDER):
        if cfg is None:
            cfg = SummarizeConfig()
        self.llm = llm
        self.cfg = cfg
        self.recorder = recorder

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "summarize", "version": BLOCK_VERSION, "prompt": PROMPT_VERSION,
                "input": "arag.summarize_in/0", "output": "arag.summarize_out/0",
                "ports": {"required": ["LLM"], "optional": ["Recorder"]}}

    #------------------------------------------------------------------
    # 원문 통과 대상인지 (짧고 확실한 근거)
    #------------------------------------------------------------------
    def _is_passthrough(self, item:Evidence)->bool:
        is_short = 0 < item.tokens <= self.cfg.passthrough_tokens
        is_sure = item.rel is not None and item.rel >= self.cfg.passthrough_rel
        return is_short and is_sure

    #------------------------------------------------------------------
    # 실행
    # -in : inp = SummarizeInput
    # -out: SummarizeOutput (notes 는 evidence 와 같은 순서)
    #------------------------------------------------------------------
    async def run(self, inp:SummarizeInput)->SummarizeOutput:
        assert inp.question, f'question is empty'
        output = SummarizeOutput()
        if len(inp.evidence) == 0:
            return output

        start_time = time.perf_counter()
        with self.recorder.span("summarize", stage="summarize", kind="stage") as span:
            # 1) 근거마다 작업 — 원문 통과는 바로, 나머지는 LLM 을 동시에
            tasks:list = []
            for item in inp.evidence:
                tasks.append(self._note_for(question=inp.question, item=item, output=output))
            notes = await asyncio.gather(*tasks)
            output.notes = list(notes)

            if "no_summarizer" in output.degraded:
                output.status = "degraded"
            output.timings_ms["summarize"] = round((time.perf_counter() - start_time) * 1000, 1)

            # 기록 — 노트 전체 (15.3 summarize: 근거별 노트 JSON, 버린 사실과 이유)
            span.set(output={"notes": [note.model_dump(by_alias=True) for note in output.notes],
                             "degraded": output.degraded},
                     tokens_in=output.tokens_in, tokens_out=output.tokens_out)
        return output

    #------------------------------------------------------------------
    # 근거 하나 → 노트 하나
    # -in : question, item = Evidence, output = 호출 수 · 토큰을 더할 곳
    # -out: Note
    #------------------------------------------------------------------
    async def _note_for(self, question:str, item:Evidence, output:SummarizeOutput)->Note:
        # 원문 통과
        if self.llm is None or self._is_passthrough(item):
            return Note(eid=item.eid, passthrough=True)

        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": self._make_user_content(question=question, item=item)}]
        json_schema = NOTE_JSON_SCHEMA if self.cfg.use_json_schema else None
        try:
            result = await self.llm.chat(messages, max_tokens=self.cfg.max_tokens, json_schema=json_schema,
                                         thinking=False)
        except PortError as e:
            # 요약기 장애 → 원문 통과 (27B 로 대체하지 않는다 — 4.6.4)
            print(f'[error]Summarize._note_for=>{item.eid}:{e}')
            if "no_summarizer" not in output.degraded:
                output.degraded.append("no_summarizer")
            return Note(eid=item.eid, passthrough=True)

        output.llm_calls += 1
        output.tokens_in += result.tokens_in
        output.tokens_out += result.tokens_out

        #==============================================================
        # [bong][2026-12-15] 출력이 max_tokens 에서 잘렸으면 JSON 을 꺼내 보지 않고 바로 원문 통과
        #   => 잘린 JSON 에서는 extract_json 이 바깥 { } 를 못 닫고 안쪽 사실 {"claim","quote"} 하나를 돌려줘,
        #      "facts" 키가 없으니 _verify 가 사실 0개짜리 빈 노트를 만들었다 (원문 통과도 안 됨)
        #   => qwen4 Summarize 3,304건 중 296건(9%)이 잘렸고 그중 269건이 이렇게 빈 노트가 됨
        #      (Scout/report/Scout_요약모델평가_보고서_20261215.md 7절). 사실이 많은 긴 근거일수록 잘려서 손해가 큼
        #   => arag_extract/block.py 의 [2026-12-02] 잘림 처리와 같은 문제
        #==============================================================
        was_truncated = result.finish_reason == "length"
        if was_truncated:
            if "truncated" not in output.degraded:
                output.degraded.append("truncated")     # 상태(status)는 바꾸지 않고 기록만 (답은 원문으로 계속 만든다)
            return Note(eid=item.eid, passthrough=True,
                        rejected=[{"claim": "", "quote": "", "reason": "JSON 잘림(length)"}])

        # JSON 꺼내기 — 못 꺼내면 원문 통과 (근거를 잃지 않게)
        data = extract_json(result.text)
        if data is None:
            return Note(eid=item.eid, passthrough=True,
                        rejected=[{"claim": "", "quote": "", "reason": f'JSON 아님({result.finish_reason})'}])
        return self._verify(item=item, data=data)

    #------------------------------------------------------------------
    # 사용자 메시지 => [질문] [근거 E1] 문서 > 절 (p.) 본문 + 지시
    #------------------------------------------------------------------
    @staticmethod
    def _make_user_content(question:str, item:Evidence)->str:
        header_parts = [item.doc_title] + list(item.path)
        header = " > ".join(header_parts)
        if item.page_from is not None:
            header += f' (p.{item.page_from}-{item.page_to})'
        return f'[질문] {question}\n[근거 {item.eid}] {header}\n{item.text}\n\n{INSTRUCTION}'

    #------------------------------------------------------------------
    # 검증 => quote 가 원문에 없으면 그 사실을 버리고, 원문에 없는 숫자는 numbers 에서 뺀다
    # -in : item = Evidence, data = LLM JSON
    # -out: Note
    #------------------------------------------------------------------
    @staticmethod
    def _verify(item:Evidence, data:dict)->Note:
        normalized_source = normalize_for_match(item.text)
        source_numbers = set(extract_numbers(item.text))          # 원문에 나오는 숫자 모음

        facts:list = []
        rejected:list = []
        for raw_fact in data.get("facts") or []:
            if not isinstance(raw_fact, dict):
                continue
            claim = str(raw_fact.get("claim") or "").strip()
            quote = str(raw_fact.get("quote") or "").strip()
            if claim == "":
                continue
            # quote 원문 대조 (MD 기호 · 공백을 양쪽에서 지우고)
            normalized_quote = normalize_for_match(quote)
            if normalized_quote == "" or normalized_quote not in normalized_source:
                rejected.append({"claim": claim, "quote": quote, "reason": "quote 가 원문에 없음"})
                continue
            # [bong][2026-12-01] 쪽 번호는 LLM 에 묻지 않고 근거의 시작 쪽을 씀 (없으면 None)
            page = item.page_from
            facts.append(Fact(claim=claim, quote=quote, page=page, eids=[item.eid]))

        # 숫자 — 원문에 있는 것만
        numbers:list = []
        for number_text in data.get("numbers") or []:
            number_text = str(number_text)
            found_numbers = extract_numbers(number_text)
            all_in_source = len(found_numbers) > 0 and all(number in source_numbers for number in found_numbers)
            if all_in_source:
                numbers.append(number_text)
            else:
                rejected.append({"claim": number_text, "quote": "", "reason": "숫자가 원문에 없음"})

        conditions = [str(condition) for condition in (data.get("conditions") or [])]   # 조건은 글 그대로
        return Note(eid=item.eid, facts=facts, conditions=conditions, numbers=numbers, rejected=rejected)

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:SummarizeInput)->SummarizeOutput:
        return asyncio.run(self.run(inp))
