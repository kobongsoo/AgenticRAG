#----------------------------------------------------------------------
# Verify 블록 (설계서 6.8 · 4.4.3 J9)
#   1) 답변을 문장으로 나눈다 (≤ max_sentences)
#   2) 문장마다 인용한 근거(없으면 전체 근거)와 함께 J9 "이 문장은 근거로 뒷받침되는가?"
#   3) p < fail_threshold 인 문장을 failed 로 — 어떻게 할지(다시 생성 · 지우기 · 표시만)는 조립기가 정한다
# - "찾을 수 없습니다" 거절 답은 검증하지 않는다
# - 필요한 포트 : Decider (없으면 검증 생략, degraded)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = Verify(decider=jev)
# output = await block.run(VerifyInput(answer="휴가는 5일이다 [E1].", evidence=[…]))
# output.verdict, output.failed
#--------------------------------------------------------------------------------
import asyncio
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import Contract, Evidence
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER

__all__ = ["VerifyConfig", "VerifyInput", "VerifyOutput", "Verify", "split_sentences"]

BLOCK_VERSION = "0.1.0"
J9_QUESTION = "이 문장은 근거로 뒷받침되는가?"

# 문장부호 뒤 공백 · 줄바꿈에서 자름
# [bong][2026-12-01] '다 · 요' 뒤에서도 자르던 것을 뺌 — "…이다 [E1]." 에서 인용 번호가 문장과 떨어졌다
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
CITATION_PATTERN = re.compile(r"E\d+")
CITATION_BLOCK_PATTERN = re.compile(r"\[E[^\]]*\]")


#----------------------------------------------------------------------
# 답변 → 문장 목록 (너무 짧은 조각은 뺌)
# -in : answer = '휴가는 5일이다 [E1]. 경조금은 50만원이다 [E1].'
# -out: sentences:list
#----------------------------------------------------------------------
def split_sentences(answer:str, min_chars:int=5)->list:
    sentences:list = []
    for part in SENTENCE_SPLIT_PATTERN.split(answer or ""):
        part = part.strip()
        if len(part) >= min_chars:
            sentences.append(part)
    return sentences


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class VerifyConfig:
    fail_threshold:float = 0.4          # J9 미만이면 뒷받침 안 됨 (9장 jev.thresholds.verify)
    max_sentences:int = 8               # 검증할 문장 상한 (4.4.3)
    state_max_chars:int = 2400          # 근거 글자 상한 (Jev 입력)


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class VerifyInput(Contract):
    schema_: Literal["arag.verify_in/0"] = Field("arag.verify_in/0", alias="schema")
    answer: str
    evidence: list[Evidence] = []


class VerifyOutput(Contract):
    schema_: Literal["arag.verify_out/0"] = Field("arag.verify_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    degraded: list[str] = []
    sentences: list[dict] = []              # [{"text","cited","p","ok"}]
    failed: list[str] = []                  # 뒷받침 안 되는 문장 글
    verdict: Literal["pass", "fail", "skipped"] = "skipped"
    jev_calls: int = 0


#######################################################################################################
# Verify 블록
#######################################################################################################
class Verify:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -option : decider = Decider 포트, cfg, recorder
    #------------------------------------------------------------------
    def __init__(self, decider=None, cfg:VerifyConfig|None=None, recorder=NOOP_RECORDER):
        if cfg is None:
            cfg = VerifyConfig()
        self.decider = decider
        self.cfg = cfg
        self.recorder = recorder

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "verify", "version": BLOCK_VERSION,
                "input": "arag.verify_in/0", "output": "arag.verify_out/0",
                "ports": {"required": ["Decider"], "optional": ["Recorder"]}}

    #------------------------------------------------------------------
    # 실행
    # -in : inp = VerifyInput
    # -out: VerifyOutput
    #------------------------------------------------------------------
    async def run(self, inp:VerifyInput)->VerifyOutput:
        output = VerifyOutput()
        is_refusal = "찾을 수 없습니다" in inp.answer
        if self.decider is None or is_refusal or len(inp.evidence) == 0:
            return output

        evidence_by_id = {item.eid: item for item in inp.evidence}     # eid → Evidence
        sentences = split_sentences(inp.answer)[:self.cfg.max_sentences]
        if len(sentences) == 0:
            return output

        with self.recorder.span("verify", stage="verify", kind="stage") as span:
            # 1) 문장마다 판단 입력 — 인용한 근거 글 (없으면 전체 근거)
            items:list = []
            cited_list:list = []
            for sentence in sentences:
                cited = [eid for eid in CITATION_PATTERN.findall(sentence) if eid in evidence_by_id]
                if len(cited) == 0:
                    cited = list(evidence_by_id.keys())
                evidence_text = "\n\n".join(evidence_by_id[eid].text for eid in cited)[:self.cfg.state_max_chars]
                plain_sentence = CITATION_BLOCK_PATTERN.sub("", sentence).strip()   # 인용 번호를 뗀 문장
                items.append((f'문장: {plain_sentence}\n\n근거:\n{evidence_text}', J9_QUESTION))
                cited_list.append(cited)

            # 2) J9 묶음
            try:
                decisions = await self.decider.yesno_many(items)
                output.jev_calls = len(items)
            except PortError as e:
                print(f'[error]Verify.run=>{e}')
                output.degraded.append("jev")
                output.status = "degraded"
                return output

            # 3) 결과
            for sentence, cited, decision in zip(sentences, cited_list, decisions):
                p_true = decision.p_true if decision.p_true is not None else 0.0
                is_ok = p_true >= self.cfg.fail_threshold
                output.sentences.append({"text": sentence, "cited": cited, "p": p_true, "ok": is_ok})
                if not is_ok:
                    output.failed.append(sentence)
            output.verdict = "pass" if len(output.failed) == 0 else "fail"
            span.set(output={"sentences": output.sentences, "verdict": output.verdict}, jev_calls=output.jev_calls)
        return output

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:VerifyInput)->VerifyOutput:
        return asyncio.run(self.run(inp))
