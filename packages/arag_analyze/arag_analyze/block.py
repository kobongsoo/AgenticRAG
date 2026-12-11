#----------------------------------------------------------------------
# Analyze 블록 (설계서 6.3 · 4.2.4 · 4.4.3)
#   1) 청크마다 J2 "이 문서 조각에 질문에 대한 답(또는 답의 일부)이 들어 있는가?" → p < drop 이면 버림
#   2) J2 ≥ target_check_min 인 상위 N 개에 J3 "같은 대상(직급 · 제도 · 기간)을 다루는가?" → p < target 이면 rel × penalty
#   3) rel 내림차순 정렬 (같으면 검색 순위)
#   4) 위에서부터 부모 절로 넓혀 Evidence 를 만든다 — 같은 절은 하나로, 근거 수 · 토큰 합 상한까지
#      절이 없는 청크(평문 폴백 hwp 등)는 앞뒤 청크로 넓힌다
# - 필요한 포트 : Decider (필수 — 없거나 실패하면 판단 없이 검색 순서로, degraded=['jev'])
#                ChunkStore (없으면 청크 하나를 그대로 근거로)
# - 판단 요청은 한 번에 묶어 보낸다 (yesno_many — A30 왕복 27ms)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = Analyze(decider=jev, chunks=chunk_store, cfg=AnalyzeConfig())
# output = await block.run(AnalyzeInput(question="부장 숙박비 한도는?", hits=retrieve_output.hits))
# output.evidence   # [Evidence(eid="E1", …), …]
#--------------------------------------------------------------------------------
import asyncio
import time
from dataclasses import dataclass
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import ChunkRef, Contract, Evidence
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER
from arag_core.textutil import strip_prefix_line

__all__ = ["AnalyzeConfig", "AnalyzeInput", "AnalyzeOutput", "Analyze"]

BLOCK_VERSION = "0.1.0"

# Jev 질문 (설계서 4.4.3 판단 목록)
J2_QUESTION = "이 문서 조각에 질문에 대한 답(또는 답의 일부)이 들어 있는가?"
J3_QUESTION = "이 조각은 질문의 핵심 대상과 같은 대상(직급·제도·기간)을 다루는가?"


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class AnalyzeConfig:
    drop_threshold:float = 0.2          # J2 이 값 미만이면 버림
    min_keep:int = 0                    # 모두 버려져도 J2 상위 몇 개는 남길지 (0 = 다 버림 → Generate 가 거절)
    use_target_check:bool = True        # J3 쓸지
    target_check_min:float = 0.5        # J2 이 값 이상인 것만 J3
    target_check_top:int = 5            # J3 을 몇 개까지
    target_threshold:float = 0.3        # J3 이 값 미만이면 감점
    target_penalty:float = 0.5          # 감점 배수
    max_evidence:int = 3                # 근거 수 상한 (simple 3, complex 6 — 6.3)
    parent_max_tokens:int = 1200        # 근거 하나(부모 절) 토큰 상한 (4.2.4)
    total_max_tokens:int = 2000         # 근거 합 토큰 상한 (simple 경로 조건 — 5장)
    neighbor_window:int = 2             # 절 없는 청크는 앞뒤 몇 개까지
    state_max_chars:int = 1200          # 판단 입력에 넣을 청크 글 상한 (4.4.2)
    j2_question:str = J2_QUESTION       # [bong][2026-12-01] J2 문구 — 5단계 보정으로 바꿀 수 있게 (doc/보정_5단계)


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class AnalyzeInput(Contract):
    schema_: Literal["arag.analyze_in/0"] = Field("arag.analyze_in/0", alias="schema")
    question: str                           # 판단 기준 질문 (멀티턴이면 이전 질문을 붙인 질의)
    hits: list[ChunkRef]                    # Retrieve 결과 (순위 순)
    max_evidence: int | None = None         # 이번만 근거 수 바꾸기
    total_max_tokens: int | None = None     # [bong][2026-12-01] 이번만 근거 합 토큰 상한 바꾸기 (complex)
    eid_start: int = 1                      # [bong][2026-12-01] 근거 번호 시작 (재검색 라운드는 앞 라운드 뒤 번호부터)
    used_chunk_ids: list[str] = []          # [bong][2026-12-01] 앞 라운드 근거에 이미 들어간 청크 (다시 넣지 않음)
    round: int = 0                          # [bong][2026-12-01] 검색 라운드 번호 (Evidence.round 에 적음)
    drop_threshold: float | None = None     # [bong][2026-12-01] 이번만 J2 버림 문턱 바꾸기 (거절 재시도 — 정답률 개선 4회차)
    pinned_chunk_ids: list[str] = []        # [bong][2026-12-11] 예약 청크 — J2 문턱만 넘으면 근거 상한 밖에 하나 더 얹음 (Retrieve.pinned)
    order: Literal["rel", "rank"] = "rel"   # [bong][2026-12-01] 근거 고르는 순서 — rel(J2, 기본) | rank(리랭커 순위, 거절 재시도용 — C003)


class AnalyzeOutput(Contract):
    schema_: Literal["arag.analyze_out/0"] = Field("arag.analyze_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    error: str | None = None
    degraded: list[str] = []
    judged: list[dict] = []                 # 청크별 [{"chunk_id","p_j2","p_j3","rel","keep"}] (검색 순서)
    evidence: list[Evidence] = []           # 부모 절로 넓힌 근거 (rel 순, eid = E1 …)
    evidence_tokens: int = 0                # 근거 토큰 합
    jev_calls: int = 0
    timings_ms: dict[str, float] = {}       # {"j2", "j3", "expand"}


#######################################################################################################
# Analyze 블록
#######################################################################################################
class Analyze:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : decider = Decider 포트 (Jev)
    # -option : chunks = ChunkStore 포트 (부모 넓히기), cfg, recorder
    #------------------------------------------------------------------
    def __init__(self, decider, chunks=None, cfg:AnalyzeConfig|None=None, recorder=NOOP_RECORDER):
        if cfg is None:
            cfg = AnalyzeConfig()
        self.decider = decider
        self.chunks = chunks
        self.cfg = cfg
        self.recorder = recorder

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "analyze", "version": BLOCK_VERSION,
                "input": "arag.analyze_in/0", "output": "arag.analyze_out/0",
                "ports": {"required": ["Decider"], "optional": ["ChunkStore", "Recorder"]}}

    #------------------------------------------------------------------
    # 판단 입력 글 (state) => 질문 → 문서 조각 순서 (jev_server 접두 캐시와 맞춤)
    # -in : question, hit = ChunkRef
    # -out: state:str
    #------------------------------------------------------------------
    def _make_state(self, question:str, hit:ChunkRef)->str:
        chunk_text = hit.text[:self.cfg.state_max_chars]
        return f'질문: {question}\n\n문서 조각:\n{chunk_text}'

    #------------------------------------------------------------------
    # 실행
    # -in : inp = AnalyzeInput
    # -out: AnalyzeOutput
    #------------------------------------------------------------------
    async def run(self, inp:AnalyzeInput)->AnalyzeOutput:
        assert inp.question, f'question is empty'
        max_evidence = inp.max_evidence if inp.max_evidence is not None else self.cfg.max_evidence
        degraded:list = []
        timings:dict = {}
        jev_calls:int = 0

        if len(inp.hits) == 0:
            return AnalyzeOutput(status="ok")

        with self.recorder.span("analyze", stage="analyze", kind="stage") as span:
            # 1) J2 — 모든 청크를 한 묶음으로
            judged:list = []
            for hit in inp.hits:
                judged.append({"chunk_id": hit.chunk_id, "p_j2": None, "p_j3": None, "rel": None,
                               "keep": True, "rank": hit.rank})

            start_time = time.perf_counter()
            try:
                if self.decider is None:
                    raise PortError("jev", "Decider 없음")
                j2_items = [(self._make_state(inp.question, hit), self.cfg.j2_question) for hit in inp.hits]   # 청크마다 (state, 질문)
                j2_decisions = await self.decider.yesno_many(j2_items)
                jev_calls += len(j2_items)
                for row, decision in zip(judged, j2_decisions):
                    row["p_j2"] = decision.p_true
                    row["rel"] = decision.p_true
            except PortError as e:
                # 판단을 못 하면 검색 순서 그대로 (모두 남김)
                print(f'[error]Analyze.run=>J2 실패, 검색 순서로:{e}')
                degraded.append("jev")
            timings["j2"] = round((time.perf_counter() - start_time) * 1000, 1)

            # 2) 버리기 · J3
            has_decisions = "jev" not in degraded
            if has_decisions:
                drop_threshold = inp.drop_threshold if inp.drop_threshold is not None else self.cfg.drop_threshold
                self._apply_drop(judged=judged, drop_threshold=drop_threshold)
                start_time = time.perf_counter()
                if self.cfg.use_target_check:
                    jev_calls += await self._apply_target_check(question=inp.question, hits=inp.hits, judged=judged)
                timings["j3"] = round((time.perf_counter() - start_time) * 1000, 1)

            # 3) 정렬 — rel 내림차순, 같으면 검색 순위 (판단이 없으면 검색 순위만)
            #    [bong][2026-12-11] 예약 청크는 따로 뺐다가 4) 뒤에 얹음
            pinned_ids = set(inp.pinned_chunk_ids)
            kept_pairs:list = []
            pinned_pairs:list = []
            for hit, row in zip(inp.hits, judged):
                if not row["keep"]:
                    continue
                #-------------------------------------------------------------------
                if hit.chunk_id in pinned_ids:
                    pinned_pairs.append((hit, row))
                #-------------------------------------------------------------------
                else:
                    kept_pairs.append((hit, row))
            #-------------------------------------------------------------------
            if inp.order == "rank":
                # [bong][2026-12-01] 리랭커 순위대로 (J2 순서로 실패한 뒤 다른 각도로 — 거절 재시도)
                kept_pairs = sorted(kept_pairs, key=lambda pair: pair[1]["rank"] if pair[1]["rank"] is not None else 9999)
            #-------------------------------------------------------------------
            else:
                kept_pairs = sorted(kept_pairs, key=lambda pair: self._sort_key(pair[1]))

            # 4) 부모 절로 넓히기
            start_time = time.perf_counter()
            total_max_tokens = inp.total_max_tokens if inp.total_max_tokens is not None else self.cfg.total_max_tokens
            evidence, tokens_by_eid = await self._expand(kept_pairs=kept_pairs, max_evidence=max_evidence,
                                                         total_max_tokens=total_max_tokens, eid_start=inp.eid_start,
                                                         used_chunk_ids=set(inp.used_chunk_ids), round_no=inp.round)
            # [bong][2026-12-11] 예약 근거 얹기 — 근거 수 · 토큰 합 상한 밖, 하나는 parent_max_tokens 로 자름
            used_after = set(inp.used_chunk_ids)
            for item in evidence:
                used_after.update(item.chunk_ids)
            for hit, row in pinned_pairs:
                if hit.chunk_id in used_after:
                    continue                # 앞 라운드에 이미 들어감
                item, item_tokens = self._make_pinned_evidence(eid=f'E{inp.eid_start + len(evidence)}', hit=hit,
                                                               rel=row["rel"], round_no=inp.round)
                evidence.append(item)
                tokens_by_eid[item.eid] = item_tokens
                used_after.add(hit.chunk_id)
            timings["expand"] = round((time.perf_counter() - start_time) * 1000, 1)

            evidence_tokens = 0
            for item in evidence:
                evidence_tokens += tokens_by_eid.get(item.eid, 0)

            status = "degraded" if len(degraded) > 0 else "ok"
            span.set(output={"judged": judged, "evidence": [{"eid": item.eid, "chunk_ids": item.chunk_ids}
                                                            for item in evidence],
                             "evidence_tokens": evidence_tokens, "degraded": degraded},
                     jev_calls=jev_calls)

        return AnalyzeOutput(status=status, degraded=degraded, judged=judged, evidence=evidence,
                             evidence_tokens=evidence_tokens, jev_calls=jev_calls, timings_ms=timings)

    #------------------------------------------------------------------
    # [bong][2026-12-11] 예약 청크 하나 → 근거 (넓히지 않고, parent_max_tokens 를 넘으면 글을 비율대로 자름)
    # -in : eid = 'E5', hit = 예약 청크, rel = J2 점수, round_no
    # -out: evidence:Evidence, tokens:int
    #------------------------------------------------------------------
    def _make_pinned_evidence(self, eid:str, hit:ChunkRef, rel:float|None, round_no:int=0):
        limit = self.cfg.parent_max_tokens
        trimmed = hit
        if hit.tokens > limit and hit.tokens > 0:
            keep_chars = int(len(hit.text) * limit / hit.tokens)       # 토큰 비율만큼 글자 수 남김
            trimmed = hit.model_copy(update={"text": hit.text[:keep_chars], "tokens": limit})
        item, item_tokens = self._make_evidence(eid=eid, hit=trimmed, window=[trimmed], rel=rel)
        item.tokens = item_tokens
        item.round = round_no
        return item, item_tokens

    #------------------------------------------------------------------
    # 정렬 키 => (rel 큰 순, 검색 순위 작은 순)
    # -in : row = judged 행
    # -out: tuple
    #------------------------------------------------------------------
    @staticmethod
    def _sort_key(row:dict):
        rel = row["rel"] if row["rel"] is not None else 0.0
        rank = row["rank"] if row["rank"] is not None else 9999
        return (-rel, rank)

    #------------------------------------------------------------------
    # J2 낮은 청크 버리기 => 다 버려지면 min_keep 개는 살린다
    # -in : judged = 판단 행 목록 (keep 을 바꿈)
    #------------------------------------------------------------------
    def _apply_drop(self, judged:list, drop_threshold:float|None=None):
        if drop_threshold is None:
            drop_threshold = self.cfg.drop_threshold
        for row in judged:
            p_j2 = row["p_j2"]
            if p_j2 is None or p_j2 < drop_threshold:
                row["keep"] = False

        kept_count = 0
        for row in judged:
            if row["keep"]:
                kept_count += 1

        # 모두 버려졌으면 J2 상위 min_keep 개 살리기
        if kept_count == 0 and self.cfg.min_keep > 0:
            by_p = sorted(judged, key=lambda row: -(row["p_j2"] or 0.0))
            for row in by_p[:self.cfg.min_keep]:
                row["keep"] = True

    #------------------------------------------------------------------
    # J3 대상 일치 => J2 높은 상위 N 개만, 낮으면 rel 감점
    # -in : question, hits, judged
    # -out: calls:int = 보낸 판단 수
    #------------------------------------------------------------------
    async def _apply_target_check(self, question:str, hits:list, judged:list)->int:
        # 대상: keep 이고 J2 ≥ target_check_min, J2 높은 순 상위 N
        candidates:list = []
        for hit, row in zip(hits, judged):
            is_candidate = row["keep"] and (row["p_j2"] or 0.0) >= self.cfg.target_check_min
            if is_candidate:
                candidates.append((hit, row))
        candidates = sorted(candidates, key=lambda pair: -pair[1]["p_j2"])[:self.cfg.target_check_top]
        if len(candidates) == 0:
            return 0

        items = [(self._make_state(question, hit), J3_QUESTION) for hit, row in candidates]   # (state, J3 질문)
        try:
            decisions = await self.decider.yesno_many(items)
        except PortError as e:
            print(f'[error]Analyze._apply_target_check=>J3 실패, 감점 없이:{e}')
            return 0

        for (hit, row), decision in zip(candidates, decisions):
            row["p_j3"] = decision.p_true
            is_other_target = decision.p_true is not None and decision.p_true < self.cfg.target_threshold
            if is_other_target:
                row["rel"] = row["rel"] * self.cfg.target_penalty
        return len(items)

    #==================================================================
    # 부모 절 넓히기 (4.2.4)
    #==================================================================

    #------------------------------------------------------------------
    # 남은 청크를 위에서부터 근거로 => 같은 절은 하나로, 근거 수 · 토큰 합 상한
    # -in : kept_pairs = [(ChunkRef, judged 행), …] (정렬됨)
    # -in : max_evidence = 3
    # -out: evidence:list[Evidence], tokens_by_eid:dict = {eid: 토큰 합}
    #------------------------------------------------------------------
    async def _expand(self, kept_pairs:list, max_evidence:int, total_max_tokens:int, eid_start:int=1,
                      used_chunk_ids:set|None=None, round_no:int=0):
        evidence:list = []
        tokens_by_eid:dict = {}             # eid → 토큰 합 (지역 변수 — 동시 요청에도 안 섞이게)
        # [bong][2026-12-01] 앞 라운드 근거 청크도 이미 쓴 것으로 (바깥 집합은 바꾸지 않게 복사)
        if used_chunk_ids is None:
            used_chunk_ids = set()
        used_chunk_ids = set(used_chunk_ids)
        total_tokens = 0

        for hit, row in kept_pairs:
            if len(evidence) >= max_evidence:
                break
            if hit.chunk_id in used_chunk_ids:
                continue                    # 앞 근거(같은 절)에 이미 들어감

            # [bong][2026-12-01] 남은 토큰 자리 — 넘으면 포기하던 것을 남은 자리에 맞게 부모 절을 줄여 넣도록 (C003)
            #   => 앞 근거 두 개(각 974토큰)가 자리를 먼저 차지해 정답 근거(부모 절이 커서)가 상한에 걸리면 break 로 끝났다
            remaining_tokens = total_max_tokens - total_tokens
            if len(evidence) > 0 and remaining_tokens <= 0:
                break                       # 자리가 하나도 없음
            if len(evidence) > 0 and hit.tokens > remaining_tokens:
                continue                    # 검색된 청크 하나도 안 들어감 → 다음 청크 (더 작은 것이 있을 수 있음)
            window_limit = self.cfg.parent_max_tokens
            if len(evidence) > 0:
                window_limit = min(window_limit, remaining_tokens)

            # 이 청크를 가운데 둔 부모 글 (남은 자리 안에서)
            window = await self._parent_window(hit=hit, max_tokens=window_limit)

            # 이미 쓴 청크는 빼고 (같은 절 두 번 방지)
            fresh_window:list = []
            for chunk in window:
                if chunk.chunk_id not in used_chunk_ids:
                    fresh_window.append(chunk)
            if len(fresh_window) == 0:
                continue

            item, item_tokens = self._make_evidence(eid=f'E{eid_start + len(evidence)}', hit=hit, window=fresh_window,
                                                    rel=row["rel"])
            item.tokens = item_tokens           # [bong][2026-12-01] 계약 필드로
            item.round = round_no

            # 토큰 합 상한 — 첫 근거는 넘어도 넣는다 (근거 0개는 피함). 창을 남은 자리로 줄였으므로 보통은 넘지 않음
            if len(evidence) > 0 and total_tokens + item_tokens > total_max_tokens:
                continue

            evidence.append(item)
            total_tokens += item_tokens
            tokens_by_eid[item.eid] = item_tokens
            for chunk in fresh_window:
                used_chunk_ids.add(chunk.chunk_id)

        return evidence, tokens_by_eid

    #------------------------------------------------------------------
    # 청크 하나를 가운데 둔 부모 창 => 절 형제(또는 앞뒤 청크)를 앞뒤 번갈아 parent_max_tokens 직전까지
    # -in : hit = ChunkRef
    # -out: window:list[ChunkRef] (no 순서)
    #------------------------------------------------------------------
    async def _parent_window(self, hit:ChunkRef, max_tokens:int|None=None)->list:
        # [bong][2026-12-01] max_tokens = 이번 창의 토큰 상한 (None 이면 parent_max_tokens) — 남은 자리에 맞추려고
        window_limit = max_tokens if max_tokens is not None else self.cfg.parent_max_tokens
        if self.chunks is None:
            return [hit]

        try:
            #-------------------------------------------------------------------
            if hit.section_id is not None:
                siblings = await self.chunks.section_chunks(hit.doc_id, hit.section_id)
            #-------------------------------------------------------------------
            else:
                window_size = self.cfg.neighbor_window
                siblings = await self.chunks.neighbor_chunks(hit.doc_id, hit.no, window_size, window_size)
        except Exception as e:
            print(f'[error]Analyze._parent_window=>{hit.chunk_id}:{e}')
            return [hit]

        # 가운데 청크 위치
        center = -1
        for position, chunk in enumerate(siblings):
            if chunk.chunk_id == hit.chunk_id:
                center = position
        if center < 0:
            return [hit]

        # 앞뒤 번갈아 붙이기
        chosen = {center}
        total_tokens = siblings[center].tokens
        step = 1
        while True:
            added = False
            for position in [center - step, center + step]:     # 앞 하나, 뒤 하나
                if position < 0 or position >= len(siblings):
                    continue
                next_tokens = total_tokens + siblings[position].tokens
                if next_tokens > window_limit:
                    continue
                chosen.add(position)
                total_tokens = next_tokens
                added = True
            no_more_room = center - step < 0 and center + step >= len(siblings)
            if not added or no_more_room:
                break
            step += 1

        window:list = []
        for position in sorted(chosen):
            window.append(siblings[position])
        return window

    #------------------------------------------------------------------
    # 창 → Evidence (접두 줄은 맨 앞 한 번만)
    # -in : eid = 'E1', hit = 가운데 청크, window = 청크 목록 (no 순서), rel
    # -out: evidence:Evidence, token_sum:int = 창 청크 토큰 합
    #------------------------------------------------------------------
    @staticmethod
    def _make_evidence(eid:str, hit:ChunkRef, window:list, rel:float|None):
        text_parts:list = [window[0].text]
        for chunk in window[1:]:
            text_parts.append(strip_prefix_line(chunk.text))
        text = "\n\n".join(text_parts)

        # 쪽 범위
        pages:list = []
        token_sum = 0
        for chunk in window:
            token_sum += chunk.tokens
            if chunk.page_from is not None:
                pages.append(chunk.page_from)
            if chunk.page_to is not None:
                pages.append(chunk.page_to)
        page_from = min(pages) if len(pages) > 0 else None
        page_to = max(pages) if len(pages) > 0 else None

        chunk_ids = [chunk.chunk_id for chunk in window]        # 근거를 이루는 청크 id
        evidence = Evidence(eid=eid, doc_id=hit.doc_id, doc_title=hit.doc_title, section_id=hit.section_id,
                            path=hit.path, page_from=page_from, page_to=page_to, chunk_ids=chunk_ids,
                            text=text, rel=rel)
        return evidence, token_sum

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:AnalyzeInput)->AnalyzeOutput:
        return asyncio.run(self.run(inp))
