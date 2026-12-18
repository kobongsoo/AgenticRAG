#----------------------------------------------------------------------
# Verify 블록 (설계서 6.8 · 4.4.3 J9)
#   1) 답변을 문장으로 나눈다 (≤ max_sentences)
#   2) 문장마다 인용한 근거(없으면 전체 근거)와 함께 J9 "이 문장은 근거로 뒷받침되는가?"
#   3) p < fail_threshold 인 문장을 failed 로 — 어떻게 할지(다시 생성 · 지우기 · 표시만)는 조립기가 정한다
# - "찾을 수 없습니다" 거절 답은 검증하지 않는다
# - 필요한 포트 : Decider (없으면 검증 생략, degraded)
# - [bong][2026-12-17] AR-011 polarity=True 면 J9 에 걸린 문장에만 J9C "이 문장은 근거와 모순되는가?" 를 더 물어
#   걸린 문장을 contradict(근거와 반대) / unsupported(근거에 없음) 로 나눠 기록한다 — 표시만, 처리(action)는 그대로
# - [bong][2026-12-18] AR-012 conformal_threshold 를 주면 문장마다 conformal_ok(p ≥ 문턱)와 conformal_failed 를 더 낸다
#   => 지울지는 조립기(pipeline._apply_verify, action="conformal")가 정한다. None(기본)이면 결과 모양이 예전과 똑같다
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
from arag_core.textutil import is_refusal_text

__all__ = ["VerifyConfig", "VerifyInput", "VerifyOutput", "Verify", "split_sentences",
           "J9_QUESTION", "J9C_QUESTION"]     # [bong][2026-12-17] AR-011 질문 상수도 내보냄 (jev_judges · 평가가 씀)

BLOCK_VERSION = "0.1.0"
J9_QUESTION = "이 문장은 근거로 뒷받침되는가?"
# [bong][2026-12-17] AR-011 J9C — 걸린 문장이 근거와 "반대"인지 (근거에 "없는" 것과 구분)
#   => 글이 바뀌면 질문 지문이 달라져 AR-008 보정표의 J9C 항목이 자동으로 안 쓰임
J9C_QUESTION = "이 문장은 근거와 모순되는가?"

# 문장부호 뒤 공백 · 줄바꿈에서 자름
# [bong][2026-12-01] '다 · 요' 뒤에서도 자르던 것을 뺌 — "…이다 [E1]." 에서 인용 번호가 문장과 떨어졌다
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
CITATION_PATTERN = re.compile(r"E\d+")
CITATION_BLOCK_PATTERN = re.compile(r"\[E[^\]]*\]")
# [bong][2026-12-01] 조각 맨 앞의 인용 묶음 — "[E3]" · "[E3][E5]" · "[E2, E4] " (뒤 공백까지)
LEADING_CITATIONS_PATTERN = re.compile(r"^(?:\s*\[E[^\]]*\])+\s*")


#----------------------------------------------------------------------
# 답변을 조각(앞뒤 위치)으로 자르기 => 문장부호 뒤 공백 · 줄바꿈 기준
# -in : answer = '지급됩니다. [E3]\n국내는 …'
# -out: spans:list = [(시작, 끝), …] — answer[시작:끝] 이 조각 하나 (자른 공백은 빠짐)
#----------------------------------------------------------------------
def split_spans(answer:str)->list:
    spans:list = []
    piece_start = 0
    for separator in SENTENCE_SPLIT_PATTERN.finditer(answer):
        spans.append((piece_start, separator.start()))
        piece_start = separator.end()
    spans.append((piece_start, len(answer)))
    return spans


#----------------------------------------------------------------------
# 답변 → 문장 목록 (너무 짧은 조각은 뺌)
# -in : answer = '휴가는 5일이다 [E1]. 경조금은 50만원이다 [E1].'
# -option : min_chars = 이보다 짧은 조각은 문장으로 보지 않음 (default=5)
# -out: sentences:list
# [bong][2026-12-01] 마침표 뒤에 단 인용을 앞 문장에 붙임
#   => 답이 "…지급됩니다. [E3]\n…" 처럼 인용을 마침표 뒤에 달면, 예전에는 "[E3]" 이 따로 잘려(4자 < 5) 버려졌고
#      "…지급됩니다. [E3] 다음 문장." 이면 인용이 다음 문장 앞에 붙었다
#      → 문장이 인용을 잃어 근거 전체 앞부분(2,400자)으로 J9 를 판단함 (report/질문흐름도_예시_20261201.md 4장-2)
#   => 문장 글은 answer 의 원래 부분 문자열 그대로 둔다 (조립기가 걸린 문장을 answer 에서 replace 로 지우므로)
#----------------------------------------------------------------------
def split_sentences(answer:str, min_chars:int=5)->list:
    answer = answer or ""
    sentence_spans:list = []        # [[시작, 끝], …] — 문장마다 answer 안 위치

    for piece_start, piece_end in split_spans(answer):
        piece_text = answer[piece_start:piece_end]

        # 1) 조각 맨 앞의 인용 묶음 → 앞 문장 끝으로 넓힘 (앞 문장이 없으면 이 조각에 그대로 둠)
        leading_match = LEADING_CITATIONS_PATTERN.match(piece_text)
        has_previous = len(sentence_spans) > 0
        if leading_match and has_previous:
            citations_end = piece_start + len(leading_match.group(0).rstrip())   # 인용 끝 (뒤 공백 제외)
            sentence_spans[-1][1] = citations_end
            piece_start = piece_start + leading_match.end()                      # 남은 글은 인용 뒤부터

        # 2) 남은 글이 충분히 길면 새 문장
        remaining_text = answer[piece_start:piece_end].strip()
        if len(remaining_text) >= min_chars:
            sentence_spans.append([piece_start, piece_end])

    # 3) 위치 → 글 (앞뒤 공백만 정리)
    sentences:list = []
    for sentence_start, sentence_end in sentence_spans:
        sentences.append(answer[sentence_start:sentence_end].strip())
    return sentences


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class VerifyConfig:
    fail_threshold:float = 0.4          # J9 미만이면 뒷받침 안 됨 (9장 jev.thresholds.verify)
    max_sentences:int = 8               # 검증할 문장 상한 (4.4.3)
    state_max_chars:int = 2400          # 근거 글자 상한 (Jev 입력)
    # [bong][2026-12-17] AR-011 모순 판정 ([verify].polarity · contradict_threshold)
    polarity:bool = False               # True 면 J9 에 걸린 문장에만 J9C 를 더 물음 (기본 끔 → 예전과 똑같이 동작)
    contradict_threshold:float = 0.5    # J9C 이 이상이면 contradict, 미만이면 unsupported (보정 전 초기값)
    # [bong][2026-12-18] AR-012 conformal 문턱 ([verify.conformal].threshold — 조립기가 보정 켬 등을 확인한 뒤에만 넣음)
    conformal_threshold:float|None = None   # None 이면 conformal 판단 안 함 (기본 → 예전과 똑같이 동작)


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
    sentences: list[dict] = []              # [{"text","cited","p","ok"}] (+ AR-011 polarity 켬: "polarity","p_contradict")
    failed: list[str] = []                  # 뒷받침 안 되는 문장 글
    contradicted: list[str] = []            # [bong][2026-12-17] AR-011 걸린 문장 중 근거와 모순으로 본 문장 글 (polarity 꺼짐이면 늘 빈 목록)
    conformal_failed: list[str] = []        # [bong][2026-12-18] AR-012 p < conformal 문턱인 문장 글 (문턱 없으면 늘 빈 목록)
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
        is_refusal = is_refusal_text(inp.answer)     # [bong][2026-12-01] 부분 답은 검증한다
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

            #==============================================================
            # [bong][2026-12-18] AR-012 3-1) conformal 문턱 판단 — 문턱을 받았을 때만 (끔이면 문장 dict 에 키도 안 넣음)
            #   => verdict · failed 는 J9 문턱(fail_threshold) 기준 그대로 두고, conformal 결과는 따로 남김
            #==============================================================
            conformal_threshold = self.cfg.conformal_threshold
            if conformal_threshold is not None:
                self._mark_conformal(output=output, threshold=conformal_threshold)
            #==============================================================

            #==============================================================
            # [bong][2026-12-17] AR-011 4) 모순 판정 — 걸린 문장에만 J9C (켰을 때만)
            #==============================================================
            if self.cfg.polarity:
                await self._judge_polarity(output=output, items=items)
            #==============================================================

            # [bong][2026-12-18] AR-012 conformal 을 판단했을 때만 span output 에 문턱 · 걸린 수 (끔이면 예전 모양 그대로)
            span_output = {"sentences": output.sentences, "verdict": output.verdict}
            if conformal_threshold is not None:
                span_output["conformal"] = {"threshold": conformal_threshold, "failed": len(output.conformal_failed)}
            span.set(output=span_output, jev_calls=output.jev_calls)
        return output

    #------------------------------------------------------------------
    # [bong][2026-12-17] AR-011 걸린 문장의 극성 판정 => J9 를 통과한 문장은 supported, 걸린 문장은 J9C 로 contradict / unsupported
    #   => J9 때 만든 판단 입력(문장 + 인용 근거)을 그대로 쓰고 질문만 J9C 로 바꿔 yesno_many 한 번에 묶어 보냄
    #   => J9C 가 실패하면 J9 결과는 그대로 두고 걸린 문장은 unsupported, degraded 에 'jev_polarity'
    # -in : output = 3) 까지 채운 VerifyOutput (sentences · failed · jev_calls 를 고침)
    # -in : items = J9 판단 입력 [(state, J9_QUESTION), …] — output.sentences 와 같은 순서
    #------------------------------------------------------------------
    async def _judge_polarity(self, output:VerifyOutput, items:list):
        # 1) 통과 문장은 supported, 걸린 문장 자리만 모음
        failed_indexes:list = []
        for index, sentence_row in enumerate(output.sentences):
            if sentence_row["ok"]:
                sentence_row["polarity"] = "supported"
                sentence_row["p_contradict"] = None
            else:
                failed_indexes.append(index)
        if len(failed_indexes) == 0:          # 걸린 문장이 없으면 J9C 를 묻지 않음 (추가 호출 0)
            return

        # 2) 걸린 문장마다 같은 판단 입력 + J9C 질문
        polarity_items:list = []
        for index in failed_indexes:
            state_text = items[index][0]                  # '문장: …\n\n근거:\n…' (J9 와 같은 입력)
            polarity_items.append((state_text, J9C_QUESTION))

        # 3) J9C 묶음 — 실패하면 미지지로 두고 degraded
        try:
            decisions = await self.decider.yesno_many(polarity_items)
            output.jev_calls += len(polarity_items)
        except PortError as e:
            print(f'[error]Verify._judge_polarity=>{e}')
            output.degraded.append("jev_polarity")
            output.status = "degraded"
            for index in failed_indexes:
                output.sentences[index]["polarity"] = "unsupported"
                output.sentences[index]["p_contradict"] = None
            return

        # 4) 문턱으로 나눔 — p_contradict ≥ contradict_threshold 면 contradict
        for index, decision in zip(failed_indexes, decisions):
            p_contradict = decision.p_true if decision.p_true is not None else 0.0
            sentence_row = output.sentences[index]
            sentence_row["p_contradict"] = p_contradict
            if p_contradict >= self.cfg.contradict_threshold:
                sentence_row["polarity"] = "contradict"
                output.contradicted.append(sentence_row["text"])
            else:
                sentence_row["polarity"] = "unsupported"

    #------------------------------------------------------------------
    # [bong][2026-12-18] AR-012 문장마다 conformal 문턱 통과 여부 => sentences[i]["conformal_ok"], conformal_failed
    #   => p 는 Decider 가 준 확률 그대로 — 보정표를 켰으면 보정 확률 (문턱도 보정 확률 기준이어야 해서
    #      조립기가 보정 켬일 때만 문턱을 넣는다)
    #   => max_sentences 를 넘어 검사 안 한 문장은 sentences 에 없으므로 conformal 판단 대상도 아님
    # -in : output = 3) 까지 채운 VerifyOutput (sentences 를 고치고 conformal_failed 를 채움)
    # -in : threshold = 0.55
    #------------------------------------------------------------------
    @staticmethod
    def _mark_conformal(output:VerifyOutput, threshold:float):
        for sentence_row in output.sentences:
            is_conformal_ok = sentence_row["p"] >= threshold      # 문턱 이상이면 남김
            sentence_row["conformal_ok"] = is_conformal_ok
            if not is_conformal_ok:
                output.conformal_failed.append(sentence_row["text"])

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:VerifyInput)->VerifyOutput:
        return asyncio.run(self.run(inp))
