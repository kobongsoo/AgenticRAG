#----------------------------------------------------------------------
# Replan 블록 (설계서 6.6-3 · 4.4.3 J8)
#   1) 하위 질의 = 원 질의 + 빠진 항목 (항목마다 하나, 상한 max_queries)
#   2) J8 "어느 문서를 찾아봐야 하는가?" — 후보 문서 카드(≤ 8) 중 다중선택
#      => 1위, 그리고 2위 확률이 second_threshold 이상이면 2위까지 문서 좁히기
# - 필요한 포트 : Decider (없으면 문서 좁히기 없이 하위 질의만)
# - 후보 문서는 조립기가 넘긴다 (이번 라운드 검색 결과에 나온 문서 등)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = Replan(decider=jev)
# output = await block.run(ReplanInput(query="…", missing=["배우자 부모 경조금"], doc_cards=[{"doc_id":…,"title":…,"card":…}]))
# output.queries, output.doc_filter
#--------------------------------------------------------------------------------
import asyncio
import string
from dataclasses import dataclass
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import Contract
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER

__all__ = ["ReplanConfig", "ReplanInput", "ReplanOutput", "Replan"]

BLOCK_VERSION = "0.1.0"
J8_QUESTION = "어느 문서를 찾아봐야 하는가?"


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class ReplanConfig:
    max_queries:int = 3                 # 하위 질의 상한
    max_candidates:int = 8              # J8 후보 문서 상한 (4.4.3)
    second_threshold:float = 0.05       # 2위 문서도 넣는 확률 (9장 jev.thresholds.route_second)
    card_chars:int = 200                # 보기 글자 상한


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class ReplanInput(Contract):
    schema_: Literal["arag.replan_in/0"] = Field("arag.replan_in/0", alias="schema")
    query: str                              # 원 질의 (멀티턴이면 이전 질문 붙인 것)
    missing: list[str] = []                 # Reason 이 찾은 빠진 항목
    doc_cards: list[dict] = []              # [{"doc_id","title","card"}] 후보 문서


class ReplanOutput(Contract):
    schema_: Literal["arag.replan_out/0"] = Field("arag.replan_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    degraded: list[str] = []
    queries: list[str] = []                 # 다음 라운드 검색 질의
    doc_filter: list[str] | None = None     # 문서 좁히기 (None = 좁히지 않음)
    doc_probs: dict[str, float] = {}        # doc_id → J8 확률
    jev_calls: int = 0


#######################################################################################################
# Replan 블록
#######################################################################################################
class Replan:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -option : decider = Decider 포트 (J8), cfg, recorder
    #------------------------------------------------------------------
    def __init__(self, decider=None, cfg:ReplanConfig|None=None, recorder=NOOP_RECORDER):
        if cfg is None:
            cfg = ReplanConfig()
        self.decider = decider
        self.cfg = cfg
        self.recorder = recorder

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "replan", "version": BLOCK_VERSION,
                "input": "arag.replan_in/0", "output": "arag.replan_out/0",
                "ports": {"required": [], "optional": ["Decider", "Recorder"]}}

    #------------------------------------------------------------------
    # 실행
    # -in : inp = ReplanInput
    # -out: ReplanOutput
    #------------------------------------------------------------------
    async def run(self, inp:ReplanInput)->ReplanOutput:
        assert inp.query, f'query is empty'
        output = ReplanOutput()

        with self.recorder.span("replan", stage="replan", kind="stage") as span:
            # 1) 하위 질의 — 빠진 항목이 없으면 원 질의 그대로 (다른 청크를 찾게 조립기가 exclude 를 준다)
            #-------------------------------------------------------------------
            if len(inp.missing) == 0:
                output.queries = [inp.query]
            #-------------------------------------------------------------------
            else:
                for item in inp.missing[:self.cfg.max_queries]:
                    output.queries.append(f'{inp.query} {item}')

            # 2) J8 문서 좁히기
            candidates = inp.doc_cards[:self.cfg.max_candidates]
            if self.decider is not None and len(candidates) >= 2:
                await self._choose_docs(inp=inp, candidates=candidates, output=output)

            if len(output.degraded) > 0:
                output.status = "degraded"
            span.set(output={"queries": output.queries, "doc_filter": output.doc_filter,
                             "doc_probs": output.doc_probs}, jev_calls=output.jev_calls)
        return output

    #------------------------------------------------------------------
    # J8 — 보기 A, B, C … = 문서 제목 + 카드
    #------------------------------------------------------------------
    async def _choose_docs(self, inp:ReplanInput, candidates:list, output:ReplanOutput):
        letters = string.ascii_uppercase                        # 'ABCD…'
        options:dict = {}
        doc_by_letter:dict = {}
        for position, card in enumerate(candidates):
            letter = letters[position]
            options[letter] = f'{card.get("title", "")} — {card.get("card", "")}'[:self.cfg.card_chars]
            doc_by_letter[letter] = card["doc_id"]

        missing_text = ", ".join(inp.missing) if inp.missing else "(없음)"
        state = f'질문: {inp.query}\n\n더 찾아야 할 내용: {missing_text}'
        try:
            decision = await self.decider.choice(state, J8_QUESTION, options)
            output.jev_calls += 1
        except PortError as e:
            print(f'[error]Replan._choose_docs=>{e}')
            output.degraded.append("jev")
            return

        # 확률 높은 순
        ranked = sorted(decision.probs.items(), key=lambda pair: pair[1], reverse=True)
        for letter, probability in ranked:
            if letter in doc_by_letter:
                output.doc_probs[doc_by_letter[letter]] = probability
        if len(ranked) == 0 or ranked[0][0] not in doc_by_letter:
            return

        doc_filter = [doc_by_letter[ranked[0][0]]]
        has_second = len(ranked) > 1 and ranked[1][0] in doc_by_letter and ranked[1][1] >= self.cfg.second_threshold
        if has_second:
            doc_filter.append(doc_by_letter[ranked[1][0]])
        output.doc_filter = doc_filter

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:ReplanInput)->ReplanOutput:
        return asyncio.run(self.run(inp))
