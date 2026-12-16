#----------------------------------------------------------------------
# 세 갈래 검색 — 원본 벡터 + 원본 BM25(한국어 전문) + OKF 개념을 RRF 로 합치고 중복을 없앤다
#   (SearchStore · ChunkStore 포트 구현 — 두 DB 를 하나처럼 보이게 하는 어댑터)
# - 왜 : 원본 청크와 OKF 개념을 한 색인에 섞으면(okf_mix) 근거 포함률은 오르지만,
#        같은 본문이 개념 · 원본 청크로 두 번 들어와 근거 수와 답 시간이 크게 늘었다 (+39~48%).
#        => 두 DB 를 따로 검색해 RRF 로 합치고, 출처가 다른 후보끼리 본문이 겹치면 하나만 남긴다.
#        (평가 보고서 OKF/report/OKF_혼합색인평가_보고서_20261210.md 7장)
# - 갈래
#     vec : 원본 DB $vectorSearch
#     txt : 원본 DB $search (lucene.korean, BM25)
#     okf : OKF 개념 DB — 그 안에서 벡터 + 전문을 $rankFusion 으로 섞은 목록 하나
# - RRF 점수 = Σ 가중치 / (rrf_k + 순위)   (MongoDB $rankFusion 과 같은 식, rrf_k=60)
# - 중복 제거 : 합친 순위대로 내려가며, OKF 후보와 원본 후보의 본문(첫 접두 줄 · 제목 줄 뺌)
#               3글자 조각이 containment 이상 겹치면 순위가 낮은 쪽을 버린다
# - 부모 넓히기 · 문서 카드 : doc_id 가 okf_prefix('k_')로 시작하면 OKF DB, 아니면 원본 DB 로 보낸다
# - 설정 : config.toml [retrieve.okf] (enabled=false 면 이 어댑터를 쓰지 않음 — 지금과 같음)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# primary = MongoSearchStore(uri=…, db="agentic_rag_sdp07")
# okf = MongoSearchStore(uri=…, db="agentic_rag_okf_only", mode="hybrid")
# search = MultiSearchStore(primary=primary, okf=okf, weights={"vec":1.0, "txt":1.0, "okf":1.0})
# hits = await search.search("숙박비 한도", query_vector, ["all"], limit=30)
# chunks = MultiChunkStore(primary=MongoChunkStore(uri=…, db="agentic_rag_sdp07"),
#                          okf=MongoChunkStore(uri=…, db="agentic_rag_okf_only"))
#--------------------------------------------------------------------------------
import asyncio
import re

from arag_core.contracts import ChunkRef

__all__ = ["MultiSearchStore", "MultiChunkStore", "rrf_fuse", "cross_dedupe", "body_text", "containment"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
OKF_PREFIX = "k_"            # OKF 개념 청크 · 문서 id 앞머리 (k_<번들>:<개념 경로>)
RRF_K = 60                   # RRF 상수 — MongoDB $rankFusion 과 같은 값 (클수록 순위 차이를 덜 믿음)
SHINGLE_SIZE = 3             # 본문 비교에 쓰는 글자 조각 길이 (3 = 한국어 낱말 일부 수준)
MARKDOWN_NOISE = re.compile(r"[\s|*#`>\-_:]+")   # 비교 때 지우는 것 — 공백 · 표 칸막이 · 강조 · 제목 기호


#----------------------------------------------------------------------
# 청크 글에서 비교용 본문만 꺼내기
# => 첫 줄 '[문서 > 절]' 접두와 '# 제목' 줄은 OKF · 원본이 서로 달라서 뺀다.
#    나머지는 공백 · 표 칸막이 · 마크다운 기호를 지워 글자만 남긴다.
# -in : text = '[03.경조사지원규정 > 2. 경조사 지원기준]\n# 2. 경조사 지원기준\n\n| 경 사 | 본인 결혼 | …'
# -out: body:str = '경사본인결혼5500000화환지급…'
#----------------------------------------------------------------------
def body_text(text:str)->str:
    kept_lines:list = []
    for line_no, line in enumerate(text.splitlines()):
        stripped = line.strip()
        is_prefix_line = line_no == 0 and stripped.startswith("[")     # 첫 줄 접두 '[문서 > 절]'
        is_heading_line = stripped.startswith("#")                      # 마크다운 제목 줄
        if is_prefix_line or is_heading_line:
            continue
        kept_lines.append(stripped)

    joined = "".join(kept_lines)
    body = MARKDOWN_NOISE.sub("", joined)     # 공백 · 기호를 지워 글자만
    return body


#----------------------------------------------------------------------
# 글자 조각(shingle) 집합
# -in : body = '경사본인결혼'
# -out: shingles:set = {'경사본', '사본인', '본인결', '인결혼'}
#----------------------------------------------------------------------
def make_shingles(body:str)->set:
    shingles:set = set()
    for start in range(0, len(body) - SHINGLE_SIZE + 1):
        shingles.add(body[start:start + SHINGLE_SIZE])
    return shingles


#----------------------------------------------------------------------
# 겹침 비율 => 짧은 쪽 조각 중 긴 쪽에도 있는 비율 (0~1)
# => 개념 하나(조항 전체)가 원본 청크 여러 개를 품는 경우도 잡으려고 Jaccard 대신 containment 를 쓴다
# -in : shingles_a, shingles_b = make_shingles 결과
# -out: ratio:float (어느 쪽이든 비어 있으면 0.0)
#----------------------------------------------------------------------
def containment(shingles_a:set, shingles_b:set)->float:
    smaller_size = min(len(shingles_a), len(shingles_b))
    if smaller_size == 0:
        return 0.0
    common = shingles_a & shingles_b             # 두 글에 모두 있는 조각
    return len(common) / smaller_size


#----------------------------------------------------------------------
# 여러 순위 목록을 가중치 RRF 로 합치기
# -in : ranked_lists = {"vec": [ChunkRef, …], "txt": […], "okf": […]} (각 목록은 순위 순)
# -in : weights = {"vec": 1.0, "txt": 1.0, "okf": 1.0} (없는 갈래는 1.0)
# -option : rrf_k = RRF 상수 (default=60)
# -out: fused:list[ChunkRef] (RRF 점수 높은 순, score = RRF 점수 — 사본이라 원래 목록은 그대로)
#----------------------------------------------------------------------
def rrf_fuse(ranked_lists:dict, weights:dict, rrf_k:int=RRF_K)->list:
    assert rrf_k > 0, f'rrf_k is wrong:{rrf_k}'

    # 1) 청크마다 갈래별 점수 더하기
    score_by_id:dict = {}
    chunk_by_id:dict = {}
    first_seen:dict = {}          # 점수가 같을 때 먼저 나온 것을 앞에 (순서 고정)
    for branch_name, hits in ranked_lists.items():
        weight = weights.get(branch_name, 1.0)
        for position, hit in enumerate(hits):
            rank = position + 1
            score = weight / (rrf_k + rank)
            if hit.chunk_id not in score_by_id:
                score_by_id[hit.chunk_id] = 0.0
                chunk_by_id[hit.chunk_id] = hit
                first_seen[hit.chunk_id] = len(first_seen)
            score_by_id[hit.chunk_id] += score

    # 2) 점수 높은 순으로 줄 세우기
    def sort_key(chunk_id:str):
        return (-score_by_id[chunk_id], first_seen[chunk_id])
    ordered_ids = sorted(score_by_id.keys(), key=sort_key)

    # 3) 점수를 RRF 점수로 바꾼 사본 목록
    fused:list = []
    for chunk_id in ordered_ids:
        hit = chunk_by_id[chunk_id].model_copy()
        hit.score = score_by_id[chunk_id]
        fused.append(hit)
    return fused


#----------------------------------------------------------------------
# 출처가 다른 후보끼리 본문이 겹치면 하나만 남기기
# => 같은 출처끼리는 비교하지 않는다 (같은 DB 안의 같은 본문은 Retrieve 의 body_hash 중복 합치기가 맡는다).
# [bong][2026-12-11] prefer 추가 — 'okf' 면 겹칠 때 OKF 개념을 남긴다
#   => 같은 본문이면 원본이 벡터 · 전문 두 갈래 점수를 받아 늘 앞서므로, 순위대로 남기면 OKF 개념이 거의 다 버려졌다
#      (okf3 평가 OKF 근거 비율 0.10). OKF 개념은 조항 · 절이 잘리지 않은 글이라 근거로 더 온전하다.
# -in : hits = rrf_fuse 결과 (순위 순)
# -option : threshold = 이 이상 겹치면 중복 (default=0.6)
# -option : min_chars = 본문이 이보다 짧으면 비교하지 않음 — 짧은 글은 우연히 겹치기 쉬워서 (default=40)
# -option : okf_prefix = OKF 청크 id 앞머리 (default='k_')
# -option : prefer = 'rank' = 순위가 높은(앞) 것을 남김 (default)
#                    'okf'  = OKF 개념을 남김 — OKF 개념이 원본 청크 자리(더 높은 순위 · 점수)를 이어받는다.
#                             OKF 개념 하나가 원본 청크 여러 개를 품으면 그 원본들을 모두 버린다.
# -out: kept:list[ChunkRef], dropped:list[dict] = [{"chunk_id": 버린 것, "same_as": 남긴 것, "overlap": 0.93}]
#----------------------------------------------------------------------
def cross_dedupe(hits:list, threshold:float=0.6, min_chars:int=40, okf_prefix:str=OKF_PREFIX,
                 prefer:str="rank")->tuple:
    assert 0.0 < threshold <= 1.0, f'threshold is wrong:{threshold}'
    assert prefer in ("rank", "okf"), f'prefer is wrong:{prefer}'
    kept:list = []
    dropped:list = []
    kept_shingles:list = []       # kept 와 같은 순서 — (출처가 OKF 인지, 조각 집합) | 짧아서 비교 안 하면 None

    for hit in hits:
        is_okf = hit.chunk_id.startswith(okf_prefix)
        body = body_text(hit.text)

        # 1) 본문이 짧으면 비교하지 않고 남긴다
        if len(body) < min_chars:
            kept.append(hit)
            kept_shingles.append(None)
            continue

        # 2) 이미 남긴 것 중 출처가 다른 것과 겹치는 것들 (자리 번호, 겹침 비율)
        shingles = make_shingles(body)
        matches:list = []
        for kept_index, kept_entry in enumerate(kept_shingles):
            if kept_entry is None:
                continue
            kept_is_okf, kept_set = kept_entry
            if kept_is_okf == is_okf:                       # 같은 출처끼리는 건너뜀
                continue
            overlap = containment(shingles_a=shingles, shingles_b=kept_set)
            if overlap >= threshold:
                matches.append((kept_index, overlap))

        # 3) 겹치는 것이 없으면 남긴다
        if len(matches) == 0:
            kept.append(hit)
            kept_shingles.append((is_okf, shingles))
            continue

        # 4) 겹치는데 OKF 를 남기는 방식이 아니거나, 지금 것이 원본이면 => 지금 것을 버림 (앞의 것이 남음)
        replace_with_okf = prefer == "okf" and is_okf
        if not replace_with_okf:
            first_index, first_overlap = matches[0]
            dropped.append({"chunk_id": hit.chunk_id, "same_as": kept[first_index].chunk_id,
                            "overlap": round(first_overlap, 3)})
            continue

        # 5) OKF 우선 => 겹친 원본 중 가장 앞 자리에 OKF 개념을 넣고, 겹친 원본은 모두 버림
        #    점수도 그 자리 것(더 높음)을 이어받아 뒤에서 점수로 다시 줄 세워도 자리가 유지되게 한다
        first_index = matches[0][0]
        promoted_hit = hit.model_copy(update={"score": kept[first_index].score})
        drop_indexes:set = set()
        for kept_index, overlap in matches:
            dropped.append({"chunk_id": kept[kept_index].chunk_id, "same_as": hit.chunk_id,
                            "overlap": round(overlap, 3)})
            drop_indexes.add(kept_index)

        new_kept:list = []
        new_kept_shingles:list = []
        for kept_index, kept_hit in enumerate(kept):
            if kept_index == first_index:                   # 첫 겹침 자리 => OKF 개념으로 바꿈
                new_kept.append(promoted_hit)
                new_kept_shingles.append((True, shingles))
            elif kept_index in drop_indexes:                # 나머지 겹친 원본 => 버림
                continue
            else:
                new_kept.append(kept_hit)
                new_kept_shingles.append(kept_shingles[kept_index])
        kept = new_kept
        kept_shingles = new_kept_shingles
    return kept, dropped


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-003 판 필터 인자 => 기준일이 있을 때만 version_date 를 넘긴다
#   => 판 필터를 모르는 저장소(시험용 가짜 · 예전 구현)도 그대로 부를 수 있게
# -in : version_date = '2026-12-01' 또는 None
# -out: kwargs:dict = {"version_date": …} 또는 {}
#----------------------------------------------------------------------
def version_kwargs(version_date:str|None)->dict:
    if version_date:
        return {"version_date": version_date}
    return {}


#######################################################################################################
# 세 갈래 검색 저장소
#######################################################################################################
class MultiSearchStore:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : primary = 원본 DB 의 MongoSearchStore, okf = OKF 개념 DB 의 MongoSearchStore
    # -option : weights = 갈래 가중치 {"vec":1.0, "txt":1.0, "okf":1.0} (default=1:1:1)
    # -option : branch_limit = 갈래마다 가져올 후보 수 (default=30)
    # -option : okf_mode = OKF 갈래 안의 방식 'hybrid' | 'vector' | 'text' (default='hybrid')
    # -option : dedupe = 출처 다른 중복 없애기 (default=True)
    # -option : dedupe_threshold = 겹침 비율 문턱 0~1 (default=0.6), dedupe_min_chars = 비교할 최소 본문 글자 (default=40)
    # -option : rrf_k = RRF 상수 (default=60), okf_prefix = OKF id 앞머리 (default='k_')
    # -option : dedupe_prefer = 겹칠 때 남길 것 'rank'(앞 순위) | 'okf'(OKF 개념) (default='rank') — [bong][2026-12-11]
    #------------------------------------------------------------------
    def __init__(self, primary, okf, weights:dict|None=None, branch_limit:int=30, okf_mode:str="hybrid",
                 dedupe:bool=True, dedupe_threshold:float=0.6, dedupe_min_chars:int=40, rrf_k:int=RRF_K,
                 okf_prefix:str=OKF_PREFIX, dedupe_prefer:str="rank"):
        assert primary is not None, f'primary is empty'
        assert okf is not None, f'okf is empty'
        assert branch_limit > 0, f'branch_limit is wrong:{branch_limit}'
        if weights is None:
            weights = {"vec": 1.0, "txt": 1.0, "okf": 1.0}

        self.primary = primary                      # 원본 DB 검색 (벡터 · 전문 갈래)
        self.okf = okf                              # OKF 개념 DB 검색 (okf 갈래)
        self.weights = weights                      # 갈래 가중치 — 클수록 그 갈래 순위를 더 믿음
        self.branch_limit = branch_limit            # 갈래마다 후보 수
        self.okf_mode = okf_mode                    # OKF 갈래 안에서 쓸 방식
        self.dedupe = dedupe                        # 출처 다른 중복 없애기
        self.dedupe_threshold = dedupe_threshold    # 겹침 문턱
        self.dedupe_min_chars = dedupe_min_chars    # 짧은 본문은 비교 안 함
        self.dedupe_prefer = dedupe_prefer          # [bong][2026-12-11] 겹칠 때 남길 것 — 'rank' | 'okf'
        self.rrf_k = rrf_k
        self.okf_prefix = okf_prefix
        self.last_dropped:list = []                 # 마지막 검색에서 버린 중복 (시험 · 디버그용, 동시 호출이면 마지막 것)
        self.warned_empty_okf = False               # OKF 갈래가 비었다는 경고를 이미 찍었는지 (한 번만)

    #------------------------------------------------------------------
    # 문서 좁히기 목록을 원본 · OKF 로 나누기
    # -in : doc_ids = ['d_…', 'k_company:…'] | None
    # -out: primary_ids:list|None, okf_ids:list|None (None = 좁히지 않음, [] = 그쪽은 검색하지 않음)
    #------------------------------------------------------------------
    def _split_doc_ids(self, doc_ids:list|None)->tuple:
        if not doc_ids:
            return None, None
        primary_ids:list = []
        okf_ids:list = []
        for doc_id in doc_ids:
            if doc_id.startswith(self.okf_prefix):
                okf_ids.append(doc_id)
            else:
                primary_ids.append(doc_id)
        return primary_ids, okf_ids

    #------------------------------------------------------------------
    # 검색 (SearchStore 포트)
    # -in : query_text = '숙박비 한도', query_vector = [float × 1024] (임베딩 실패면 [])
    # -in : groups = ['all']
    # -option : doc_ids = 문서 좁히기 (원본 · OKF id 섞여도 됨), limit = 결과 수 (default=30)
    # -option : mode = None|'hybrid' = 세 갈래, 'vector' = 원본 벡터 + OKF 벡터, 'text' = 원본 전문 + OKF 전문
    # -option : version_date = [bong][2026-12-16] AR-003 판 필터 기준일 — 원본 DB 갈래에만 건다 (OKF 개념에는 판 필드가 없음)
    # -out: hits:list[ChunkRef] (RRF · 중복 제거 뒤 순위 순, score = RRF 점수)
    #------------------------------------------------------------------
    async def search(self, query_text:str, query_vector:list, groups:list, *, doc_ids:list|None=None,
                     limit:int=30, mode:str|None=None, version_date:str|None=None)->list:
        assert len(groups) > 0, f'groups is empty'
        if mode is None:
            # 따로 주지 않으면 원본 저장소에 설정된 방식 (config [retrieve].mode — 보통 hybrid)
            mode = getattr(self.primary, "mode", "hybrid")
        has_vector = len(query_vector) > 0           # 임베딩이 실패하면 빈 벡터 → 벡터 갈래는 뺀다

        # 1) 문서 좁히기를 DB 별로 나눔 — 한쪽 목록이 비면 그쪽은 검색하지 않는다
        primary_ids, okf_ids = self._split_doc_ids(doc_ids)
        search_primary = primary_ids is None or len(primary_ids) > 0
        search_okf = okf_ids is None or len(okf_ids) > 0

        # 2) 이번 방식에 맞는 갈래 정하기
        okf_mode = self.okf_mode
        use_vec = search_primary and has_vector and mode in ["hybrid", "vector"]
        use_txt = search_primary and mode in ["hybrid", "text"]
        if mode == "vector":
            okf_mode = "vector"
        if mode == "text" or not has_vector:
            okf_mode = "text"                        # 벡터가 없으면 OKF 도 전문만

        # 3) 갈래마다 검색 작업 만들기 (동시에)
        branch_names:list = []
        tasks:list = []
        if use_vec:
            branch_names.append("vec")
            tasks.append(self.primary.search(query_text, query_vector, groups, doc_ids=primary_ids,
                                             limit=self.branch_limit, mode="vector", **version_kwargs(version_date)))
        if use_txt:
            branch_names.append("txt")
            tasks.append(self.primary.search(query_text, query_vector, groups, doc_ids=primary_ids,
                                             limit=self.branch_limit, mode="text", **version_kwargs(version_date)))
        if search_okf:
            branch_names.append("okf")
            tasks.append(self.okf.search(query_text, query_vector, groups, doc_ids=okf_ids,
                                         limit=self.branch_limit, mode=okf_mode))
        if len(tasks) == 0:
            return []
        results = await asyncio.gather(*tasks)       # 갈래 하나가 실패하면 PortError 가 그대로 올라감

        # 4) RRF 로 합치기
        ranked_lists:dict = {}
        for branch_name, hits in zip(branch_names, results):
            ranked_lists[branch_name] = hits

        # OKF 갈래만 비었으면 한 번 경고 => DB 이름이 틀리거나 색인이 비어도 Mongo 는 오류 없이 0건을 돌려주므로
        #   세 갈래가 켜진 줄 알고 실제로는 원본만 검색하는 일을 막으려고 (doc_ids 로 좁힌 재검색은 0건이 정상일 수 있어 뺌)
        okf_is_empty = "okf" in ranked_lists and len(ranked_lists["okf"]) == 0
        primary_has_hits = len(ranked_lists.get("vec", [])) + len(ranked_lists.get("txt", [])) > 0
        if okf_is_empty and primary_has_hits and doc_ids is None and not self.warned_empty_okf:
            print(f'[warn][MultiSearchStore]OKF 갈래 결과 0건 — OKF DB 이름 · 색인(nav 면 번들 · LLM)을 확인하세요 (원본만으로 검색됨)')
            self.warned_empty_okf = True
        fused = rrf_fuse(ranked_lists=ranked_lists, weights=self.weights, rrf_k=self.rrf_k)

        # 5) 출처 다른 중복 없애기
        dropped:list = []
        if self.dedupe:
            fused, dropped = cross_dedupe(hits=fused, threshold=self.dedupe_threshold,
                                          min_chars=self.dedupe_min_chars, okf_prefix=self.okf_prefix,
                                          prefer=self.dedupe_prefer)   # [bong][2026-12-11] OKF 우선 선택
        self.last_dropped = dropped

        # 6) 상위 limit 개, 순위 다시 매기기
        hits = fused[:limit]
        for position, hit in enumerate(hits):
            hit.rank = position + 1
        return hits

    #------------------------------------------------------------------
    # 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.primary.aclose()
        await self.okf.aclose()


#######################################################################################################
# 두 DB 청크 저장소 — doc_id 앞머리로 나눠 보낸다 (부모 넓히기 · 문서 카드)
#######################################################################################################
class MultiChunkStore:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : primary = 원본 DB 의 MongoChunkStore, okf = OKF 개념 DB 의 MongoChunkStore
    # -option : okf_prefix = OKF doc_id 앞머리 (default='k_')
    #------------------------------------------------------------------
    def __init__(self, primary, okf, okf_prefix:str=OKF_PREFIX):
        assert primary is not None, f'primary is empty'
        assert okf is not None, f'okf is empty'
        self.primary = primary
        self.okf = okf
        self.okf_prefix = okf_prefix

    #------------------------------------------------------------------
    # doc_id 로 저장소 고르기
    # -in : doc_id = 'k_company:…' | 'd_…'
    # -out: store = okf 또는 primary
    #------------------------------------------------------------------
    def _store_for(self, doc_id:str):
        if doc_id.startswith(self.okf_prefix):
            return self.okf
        return self.primary

    #------------------------------------------------------------------
    # 같은 절의 청크 모두 (ChunkStore 포트)
    # -in : doc_id, section_id
    # -out: chunks:list[ChunkRef]
    #------------------------------------------------------------------
    async def section_chunks(self, doc_id:str, section_id:int)->list:
        store = self._store_for(doc_id)
        return await store.section_chunks(doc_id, section_id)

    #------------------------------------------------------------------
    # 앞뒤 청크 (ChunkStore 포트)
    # -in : doc_id, no, before, after
    # -out: chunks:list[ChunkRef]
    #------------------------------------------------------------------
    async def neighbor_chunks(self, doc_id:str, no:int, before:int, after:int)->list:
        store = self._store_for(doc_id)
        return await store.neighbor_chunks(doc_id, no, before, after)

    #------------------------------------------------------------------
    # 문서 요약 카드 (ChunkStore 포트) => 두 DB 에 나눠 묻고 doc_ids 순서로 다시 모은다
    # -in : doc_ids = ['d_…', 'k_company:…']
    # -out: cards:list[dict] = [{"doc_id","title","card"}] (doc_ids 순서, 없는 것은 빠짐)
    #------------------------------------------------------------------
    async def doc_cards(self, doc_ids:list)->list:
        primary_ids:list = []
        okf_ids:list = []
        for doc_id in doc_ids:
            if doc_id.startswith(self.okf_prefix):
                okf_ids.append(doc_id)
            else:
                primary_ids.append(doc_id)

        # 1) 저장소마다 묻기
        cards_found:list = []
        if len(primary_ids) > 0:
            cards_found.extend(await self.primary.doc_cards(primary_ids))
        if len(okf_ids) > 0:
            cards_found.extend(await self.okf.doc_cards(okf_ids))

        # 2) 처음 doc_ids 순서로
        card_by_id:dict = {}
        for card in cards_found:
            card_by_id[card["doc_id"]] = card
        cards:list = []
        for doc_id in doc_ids:
            if doc_id in card_by_id:
                cards.append(card_by_id[doc_id])
        return cards

    #------------------------------------------------------------------
    # 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.primary.aclose()
        await self.okf.aclose()
