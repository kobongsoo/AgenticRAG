#----------------------------------------------------------------------
# Retrieve 블록 (설계서 6.2 · 16.3)
#   1) 질의들을 한 번에 임베딩
#   2) 질의마다 검색(혼합 · 벡터 · 전문) → 후보 합치기 (이미 본 청크 제외)
#   3) 리랭커로 다시 줄 세워 상위 top_k
#   4) body_hash 가 같은 청크(사본 · 개정 전후)는 하나만 남김
#   [bong][2026-12-16] AR-003 입력에 version_date 가 있으면 검색 저장소에 넘겨 그 날 유효한 판 청크만 찾는다
#     (기준일 · 판 필터 방식은 조립기가 정한다 — 블록은 그대로 전달만)
#   [bong][2026-12-16] AR-009 리랭커 생략 (adaptive_rerank, 기본 끔) — 주 질의의 갈래 정보(벡터 · BM25 순위 · 점수)로
#     규칙을 판정해 맞으면 리랭커를 건너뛰고 검색(RRF) 순서 그대로 쓴다. 생략 여부 · 사유는 retrieve span 에 남김
#     keep_branches = True 면 갈래 정보 · 후보 전체(리랭커 점수 포함)를 출력에 담는다 (eval search --dump-candidates)
# - 필요한 포트 : Embedder · SearchStore (필수), Reranker (없으면 검색 순서 그대로)
# - 포트가 실패하면 예외 대신 status='degraded' + degraded[] 로 알린다 (16.4)
#     임베딩 실패 → 전문 검색만, 리랭커 실패 → 검색 순서
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = Retrieve(embedder=embedder, search=search_store, reranker=reranker, cfg=RetrieveConfig())
# output = await block.run(RetrieveInput(queries=["숙박비 한도"], groups=["all"]))
# output.hits   # [ChunkRef, …] (리랭커 순)
#--------------------------------------------------------------------------------
import asyncio
import time
from dataclasses import dataclass
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import ChunkRef, Contract
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER

from .rerank_skip import SKIP_RULES, rerank_skip_decision   # [bong][2026-12-16] AR-009 리랭커 생략 규칙

__all__ = ["RetrieveConfig", "RetrieveInput", "RetrieveOutput", "Retrieve"]

BLOCK_VERSION = "0.1.0"


#######################################################################################################
# 블록 설정 (기본값 내장 — 파일을 읽는 것은 조립기)
#######################################################################################################
@dataclass
class RetrieveConfig:
    candidates:int = 30             # 질의마다 검색 후보 수 (리랭커 입력)
    top_k:int = 10                  # 리랭커 뒤 남길 수
    use_rerank:bool = True          # 리랭커 쓸지
    dedupe_body_hash:bool = True    # 같은 본문 청크 하나만
    mode:str|None = None            # None 이면 검색 저장소 기본 방식, 'hybrid' | 'vector' | 'text'
    # [bong][2026-12-11] 예약 — 이 접두어로 시작하는 청크 중 검색(합친) 순서 앞 pin_count 개는 리랭커 순위와 상관없이 남김
    #   => 위키 nav 갈래 1위 파일을 근거에 늘 넣으려고 (pin_prefix = 'k_nav:', pin_count = 1). 0 이면 안 씀
    pin_prefix:str = ""
    pin_count:int = 0
    # [bong][2026-12-16] AR-009 리랭커 생략 — 기본 끔 (US1 측정 · US2 모의 실험 뒤에만 켬)
    adaptive_rerank:bool = False    # True 면 아래 규칙이 맞을 때 리랭커를 건너뜀
    skip_rule:str = "vec_gap_and_agree"   # rrf_gap | vec_gap | branch_agree | vec_gap_and_agree
    skip_threshold:float = 0.02     # rrf_gap(상대 차이) · vec_gap(벡터 점수 차이) 문턱
    agree_k:int = 3                 # 두 갈래 상위 몇 개를 비교할지
    agree_m:int = 2                 # 그중 몇 개 이상 같으면 '일치'
    keep_branches:bool = False      # True 면 갈래 정보 · 후보 전체를 출력에 담음 (후보 내보내기용, 운영은 False)


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class RetrieveInput(Contract):
    schema_: Literal["arag.retrieve_in/0"] = Field("arag.retrieve_in/0", alias="schema")
    queries: list[str]                      # 검색 질의 (첫째가 주 질의 — 리랭커 기준)
    groups: list[str] = ["all"]             # ACL 그룹
    doc_ids: list[str] | None = None        # 문서 좁히기 (재검색)
    exclude_chunk_ids: list[str] = []       # 이미 본 청크 (재검색 라운드)
    top_k: int | None = None                # 이번만 남길 수 바꾸기
    version_date: str | None = None         # [bong][2026-12-16] AR-003 판 필터 기준일 'YYYY-MM-DD' (None = 모든 판)


class RetrieveOutput(Contract):
    schema_: Literal["arag.retrieve_out/0"] = Field("arag.retrieve_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    error: str | None = None
    degraded: list[str] = []                # 빠진 기능 ['rerank', 'embed']
    hits: list[ChunkRef] = []               # 최종 순위 순 (score = 리랭커 점수, 없으면 검색 점수)
    candidates: int = 0                     # 리랭커에 넣은 후보 수
    duplicates: list[dict] = []             # [{"chunk_id": 버린 것, "same_as": 남긴 것}]
    timings_ms: dict[str, float] = {}       # {"embed", "search", "rerank"}
    pinned: list[str] = []                  # [bong][2026-12-11] 예약된 청크 id (Analyze 가 근거 상한 밖에 하나 더 얹음)
    # [bong][2026-12-16] AR-009 리랭커 생략 · 후보 내보내기
    rerank_skipped: bool = False            # 생략 규칙이 맞아 리랭커를 건너뛰었는지
    skip_reason: dict | None = None         # 판정 사유 {"rule","value","overlap","threshold",…} (adaptive_rerank 켰을 때만)
    branches: dict | None = None            # 주 질의 갈래 정보 {"vec","txt","rrf"} (keep_branches 일 때만)
    candidate_rows: list[dict] = []         # 후보 전체 [{"chunk_id","doc_id","body_hash","text","rerank_score"}] (검색 순서, keep_branches 일 때만)


#######################################################################################################
# Retrieve 블록
#######################################################################################################
class Retrieve:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : embedder = Embedder 포트, search = SearchStore 포트
    # -option : reranker = Reranker 포트 (default=None → 검색 순서)
    # -option : cfg = RetrieveConfig, recorder = Recorder 포트
    #------------------------------------------------------------------
    def __init__(self, embedder, search, reranker=None, cfg:RetrieveConfig|None=None, recorder=NOOP_RECORDER):
        assert embedder is not None, f'embedder is empty'
        assert search is not None, f'search is empty'
        if cfg is None:
            cfg = RetrieveConfig()
        assert cfg.skip_rule in SKIP_RULES, f'skip_rule is wrong:{cfg.skip_rule}'   # [bong][2026-12-16] AR-009
        self.embedder = embedder
        self.search = search
        self.reranker = reranker
        self.cfg = cfg
        self.recorder = recorder

    #------------------------------------------------------------------
    # 블록 정보 (16.4 — 판 · 계약 · 포트)
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "retrieve", "version": BLOCK_VERSION,
                "input": "arag.retrieve_in/0", "output": "arag.retrieve_out/0",
                "ports": {"required": ["Embedder", "SearchStore"], "optional": ["Reranker", "Recorder"]}}

    #------------------------------------------------------------------
    # 실행
    # -in : inp = RetrieveInput
    # -out: RetrieveOutput
    #------------------------------------------------------------------
    async def run(self, inp:RetrieveInput)->RetrieveOutput:
        assert len(inp.queries) > 0, f'queries is empty'
        top_k = inp.top_k if inp.top_k is not None else self.cfg.top_k
        degraded:list = []
        timings:dict = {}

        with self.recorder.span("retrieve", stage="retrieve", kind="stage") as span:
            # 1) 질의 임베딩 — 실패하면 전문 검색만
            mode = self.cfg.mode
            vectors:list = []
            start_time = time.perf_counter()
            try:
                vectors = await self.embedder.embed(list(inp.queries))
            except PortError as e:
                print(f'[error]Retrieve.run=>임베딩 실패, 전문 검색만:{e}')
                degraded.append("embed")
                mode = "text"
                vectors = [[] for _ in inp.queries]             # 빈 벡터 자리 (전문 검색은 안 씀)
            timings["embed"] = round((time.perf_counter() - start_time) * 1000, 1)

            # 2) 질의마다 검색 (동시에) → 후보 합치기
            start_time = time.perf_counter()
            try:
                candidates, branches = await self._search_all(inp=inp, vectors=vectors, mode=mode)   # [bong][2026-12-16] + 갈래 정보
            except PortError as e:
                span.set(status="error", error=str(e))
                return RetrieveOutput(status="error", error=str(e), degraded=degraded, timings_ms=timings)
            timings["search"] = round((time.perf_counter() - start_time) * 1000, 1)

            #==============================================================
            # [bong][2026-12-16] AR-009 리랭커 생략 판정 — 켜져 있고 리랭커를 쓸 상황일 때만
            #   => 리랭커 서버 장애(degraded 'rerank')와는 별개. 생략이면 검색(RRF) 순서 그대로 상위 top_k
            #==============================================================
            will_rerank = self.reranker is not None and self.cfg.use_rerank and len(candidates) > 0
            rerank_skipped:bool = False
            skip_reason:dict|None = None
            if will_rerank and self.cfg.adaptive_rerank:
                rerank_skipped, skip_reason = rerank_skip_decision(branches=branches, rule=self.cfg.skip_rule,
                                                                   threshold=self.cfg.skip_threshold,
                                                                   agree_k=self.cfg.agree_k, agree_m=self.cfg.agree_m)
                if rerank_skipped:
                    will_rerank = False
            # 후보 내보내기용 — 검색 순서 그대로 적어 둠 (리랭커가 score 를 바꾸기 전에)
            candidate_rows:list = []
            if self.cfg.keep_branches:
                for candidate in candidates:
                    candidate_rows.append({"chunk_id": candidate.chunk_id, "doc_id": candidate.doc_id,
                                           "body_hash": candidate.body_hash, "text": candidate.text,
                                           "search_score": candidate.score, "rerank_score": None})
            #==============================================================

            # 3) 리랭커
            start_time = time.perf_counter()
            ranked = candidates
            if will_rerank:
                try:
                    ranked = await self._rerank(query=inp.queries[0], candidates=candidates)
                except PortError as e:
                    print(f'[error]Retrieve.run=>리랭커 실패, 검색 순서로:{e}')
                    degraded.append("rerank")
            timings["rerank"] = round((time.perf_counter() - start_time) * 1000, 1)
            if self.cfg.keep_branches and will_rerank and "rerank" not in degraded:
                for row, candidate in zip(candidate_rows, candidates):
                    row["rerank_score"] = candidate.score         # [bong][2026-12-16] _rerank 가 넣은 리랭커 점수 (후보 순서 그대로)

            # 4) 같은 본문 하나만 → 상위 top_k
            duplicates:list = []
            if self.cfg.dedupe_body_hash:
                ranked, duplicates = self._dedupe(hits=ranked)
            hits = ranked[:top_k]

            # 5) [bong][2026-12-11] 예약 청크 — 리랭커 상위에 없으면 끝에 붙임
            pinned = self._pick_pinned(candidates=candidates)
            hit_ids = set(hit.chunk_id for hit in hits)        # 이미 남은 청크 id
            for pinned_hit in pinned:
                if pinned_hit.chunk_id not in hit_ids:
                    hits.append(pinned_hit)

            for position, hit in enumerate(hits):
                hit.rank = position + 1

            status = "degraded" if len(degraded) > 0 else "ok"
            span_output = {"candidates": len(candidates), "hits": [hit.chunk_id for hit in hits],
                           "duplicates": len(duplicates), "degraded": degraded,
                           "timings_ms": dict(timings)}                 # [bong][2026-12-16] AR-009 단계 ms (embed · search · rerank)
            if self.cfg.adaptive_rerank:
                span_output["rerank_skipped"] = rerank_skipped        # [bong][2026-12-16] AR-009 생략 여부 · 사유
                span_output["skip_reason"] = skip_reason
            span.set(input={"queries": list(inp.queries), "mode": mode,
                            "version_date": inp.version_date},       # [bong][2026-12-16] AR-003 판 필터 기준일
                     output=span_output)

        # [bong][2026-12-16] AR-009 갈래 정보 · 후보는 keep_branches 일 때만 내보냄
        kept_branches = branches if self.cfg.keep_branches else None
        return RetrieveOutput(status=status, degraded=degraded, hits=hits, candidates=len(candidates),
                              duplicates=duplicates, timings_ms=timings,
                              pinned=[pinned_hit.chunk_id for pinned_hit in pinned],
                              rerank_skipped=rerank_skipped, skip_reason=skip_reason,
                              branches=kept_branches, candidate_rows=candidate_rows)

    #------------------------------------------------------------------
    # [bong][2026-12-11] 예약 청크 고르기 => 검색(합친) 순서에서 pin_prefix 로 시작하는 앞 pin_count 개
    #   => nav 갈래는 한 갈래 안 순서가 nav 가 연 순서이므로 첫째 = nav 1위 파일
    # -in : candidates = 리랭커 전 후보 (검색 순서)
    # -out: pinned:list[ChunkRef]
    #------------------------------------------------------------------
    def _pick_pinned(self, candidates:list)->list:
        pinned:list = []
        if self.cfg.pin_count <= 0 or self.cfg.pin_prefix == "":
            return pinned
        for hit in candidates:
            if len(pinned) >= self.cfg.pin_count:
                break
            if hit.chunk_id.startswith(self.cfg.pin_prefix):
                pinned.append(hit)
        return pinned

    #------------------------------------------------------------------
    # 질의마다 검색해서 합치기 => 같은 청크는 먼저(높은 순위로) 나온 것 하나만, 이미 본 청크는 뺌
    # -in : inp, vectors = 질의별 벡터, mode
    # -out: candidates:list[ChunkRef], branches:dict|None = [bong][2026-12-16] AR-009 주 질의 갈래 정보
    #       (생략 규칙 · 후보 내보내기를 켰고 검색 저장소가 search_detailed 를 가질 때만, 아니면 None)
    #------------------------------------------------------------------
    async def _search_all(self, inp:RetrieveInput, vectors:list, mode:str|None):
        #==============================================================
        # [bong][2026-12-16] AR-009 갈래 정보가 필요하면 주 질의(첫째)만 search_detailed 로
        #   => 혼합 순서는 search() 와 같고, 갈래별 순위 · 점수가 함께 온다. 둘째 질의부터는 예전 그대로
        #==============================================================
        wants_branches = self.cfg.adaptive_rerank or self.cfg.keep_branches
        has_detailed = hasattr(self.search, "search_detailed")
        use_detailed = wants_branches and has_detailed and mode != "vector" and mode != "text"
        #==============================================================

        # 질의마다 검색 작업을 만들어 동시에
        tasks:list = []
        for query_position, (query, vector) in enumerate(zip(inp.queries, vectors)):
            if use_detailed and query_position == 0:
                if inp.version_date:
                    task = self.search.search_detailed(query, vector, list(inp.groups), doc_ids=inp.doc_ids,
                                                       limit=self.cfg.candidates, mode=mode,
                                                       version_date=inp.version_date)
                else:
                    task = self.search.search_detailed(query, vector, list(inp.groups), doc_ids=inp.doc_ids,
                                                       limit=self.cfg.candidates, mode=mode)
                tasks.append(task)
                continue
            #==============================================================
            # [bong][2026-12-16] AR-003 판 필터 — 기준일이 있을 때만 version_date 를 넘긴다
            #   => 판 필터를 모르는 검색 저장소(시험용 가짜 · 예전 구현)도 그대로 쓸 수 있게
            #==============================================================
            if inp.version_date:
                task = self.search.search(query, vector, list(inp.groups), doc_ids=inp.doc_ids,
                                          limit=self.cfg.candidates, mode=mode, version_date=inp.version_date)
            else:
                task = self.search.search(query, vector, list(inp.groups), doc_ids=inp.doc_ids,
                                          limit=self.cfg.candidates, mode=mode)
            tasks.append(task)
        results_per_query = await asyncio.gather(*tasks)

        # [bong][2026-12-16] AR-009 주 질의 결과가 (hits, branches) 짝이면 풀어 둠
        branches:dict|None = None
        if use_detailed:
            primary_hits, branches = results_per_query[0]
            results_per_query[0] = primary_hits

        # 순위 번갈아 합치기 (질의1 1위, 질의2 1위, 질의1 2위 …) — 한 질의가 후보를 독차지하지 않게
        excluded = set(inp.exclude_chunk_ids)
        seen:set = set()
        merged:list = []
        longest = 0
        for hits in results_per_query:
            longest = max(longest, len(hits))
        for position in range(longest):
            for hits in results_per_query:
                if position >= len(hits):
                    continue
                hit = hits[position]
                if hit.chunk_id in excluded or hit.chunk_id in seen:
                    continue
                seen.add(hit.chunk_id)
                merged.append(hit)

        return merged, branches

    #------------------------------------------------------------------
    # 리랭커로 다시 줄 세우기
    # -in : query = 주 질의, candidates = 후보 목록
    # -out: ranked:list[ChunkRef] (점수 높은 순, score = 리랭커 점수)
    #------------------------------------------------------------------
    async def _rerank(self, query:str, candidates:list)->list:
        texts = [candidate.text for candidate in candidates]       # 후보 글만 뽑아 목록으로
        scores = await self.reranker.rerank(query, texts)
        for candidate, score in zip(candidates, scores):
            candidate.score = score
        ranked = sorted(candidates, key=lambda candidate: candidate.score, reverse=True)
        return ranked

    #------------------------------------------------------------------
    # body_hash 가 같은 청크는 순위 높은 것 하나만 (설계서 6.2)
    # -in : hits = 순위 순 목록
    # -out: kept:list, duplicates:list = [{"chunk_id", "same_as"}]
    #------------------------------------------------------------------
    @staticmethod
    def _dedupe(hits:list):
        kept:list = []
        duplicates:list = []
        kept_by_body:dict = {}          # body_hash → 남긴 chunk_id
        for hit in hits:
            body_hash = hit.body_hash
            if body_hash and body_hash in kept_by_body:
                duplicates.append({"chunk_id": hit.chunk_id, "same_as": kept_by_body[body_hash]})
                continue
            if body_hash:
                kept_by_body[body_hash] = hit.chunk_id
            kept.append(hit)
        return kept, duplicates

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해 (16.3)
    #------------------------------------------------------------------
    def run_sync(self, inp:RetrieveInput)->RetrieveOutput:
        return asyncio.run(self.run(inp))
