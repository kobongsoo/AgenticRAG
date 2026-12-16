#----------------------------------------------------------------------
# AR-009 리랭커 생략 규칙 — 검색 갈래 정보만 보고 리랭커를 건너뛸지 정함 (설계서 6.2)
# - 규칙 (설정 [retrieve.adaptive_rerank].rule)
#     rrf_gap           : RRF 1 · 2위 상대 차이 (s1 - s2) / s1 ≥ threshold  (외부 자료 방식 — 비교 기준으로만)
#                         => RRF 점수 = Σ 1/(60+순위) 라 "1위가 두 갈래에서 겹쳤는가"만 뜻함 (확신도 아님)
#     vec_gap           : 벡터 갈래 1 · 2위 점수 차이 ≥ threshold
#                         => MongoDB cosine 점수는 (1 + cos) / 2 라 코사인 차이의 절반
#     branch_agree      : 벡터 · BM25 두 갈래 상위 agree_k 개 중 agree_m 개 이상이 같음
#     vec_gap_and_agree : vec_gap 과 branch_agree 를 함께
# - 갈래 정보(branches)는 MongoSearchStore.search_detailed() 가 준 모양
#     {"vec": [{"chunk_id","rank","score"}], "txt": [...], "rrf": [{"chunk_id","score"}]} (순위 순)
# - 바깥 라이브러리 없음 (블록 독립성 — arag_core 만)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# skip, reason = rerank_skip_decision(branches, rule="vec_gap", threshold=0.02)
# # skip = True, reason = {"rule": "vec_gap", "value": 0.031, "threshold": 0.02}
#--------------------------------------------------------------------------------

__all__ = ["SKIP_RULES", "rerank_skip_decision", "top_overlap", "score_gap", "relative_gap"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
SKIP_RULES = ["rrf_gap", "vec_gap", "branch_agree", "vec_gap_and_agree"]


#----------------------------------------------------------------------
# 1 · 2위 점수 차이 (절댓값)
# -in : entries = [{"score": 0.71}, {"score": 0.68}, …] (순위 순)
# -out: gap:float|None = 0.03 (2개가 안 되면 None)
#----------------------------------------------------------------------
def score_gap(entries:list):
    if len(entries) < 2:
        return None
    first_score = entries[0].get("score")
    second_score = entries[1].get("score")
    if first_score is None or second_score is None:
        return None
    return float(first_score) - float(second_score)


#----------------------------------------------------------------------
# 1 · 2위 상대 차이 (s1 - s2) / s1
# -in : entries = [{"score": 0.0325}, {"score": 0.0281}, …]
# -out: gap:float|None = 0.135
#----------------------------------------------------------------------
def relative_gap(entries:list):
    gap = score_gap(entries)
    if gap is None:
        return None
    first_score = float(entries[0]["score"])
    if first_score <= 0:
        return None
    return gap / first_score


#----------------------------------------------------------------------
# 두 갈래 상위 k 개 중 겹치는 청크 수
# -in : branches = {"vec": [...], "txt": [...]}, k = 3
# -out: overlap:int|None = 2 (한 갈래라도 비면 None)
#----------------------------------------------------------------------
def top_overlap(branches:dict, k:int):
    vector_entries = branches.get("vec") or []
    text_entries = branches.get("txt") or []
    if len(vector_entries) == 0 or len(text_entries) == 0:
        return None
    vector_top = set(entry["chunk_id"] for entry in vector_entries[:k])     # 벡터 상위 k 청크 id
    text_top = set(entry["chunk_id"] for entry in text_entries[:k])         # BM25 상위 k 청크 id
    return len(vector_top & text_top)


#----------------------------------------------------------------------
# 리랭커를 건너뛸지 판정
# -in : branches = search_detailed() 의 갈래 정보 (None 이면 판정 못 함 → 건너뛰지 않음)
# -in : rule = 'vec_gap_and_agree', threshold = 0.02 (rrf_gap · vec_gap 문턱)
# -option : agree_k = 비교할 상위 수 (default=3), agree_m = 그중 겹쳐야 할 수 (default=2)
# -out: skip:bool, reason:dict = {"rule", "value"(차이), "overlap"(겹친 수), "threshold", "agree_k", "agree_m", "note"}
#----------------------------------------------------------------------
def rerank_skip_decision(branches:dict|None, rule:str, threshold:float, agree_k:int=3, agree_m:int=2):
    assert rule in SKIP_RULES, f'rule is wrong:{rule}'
    assert agree_k > 0, f'agree_k is wrong'
    reason:dict = {"rule": rule, "threshold": threshold}
    if branches is None:
        reason["note"] = "갈래 정보 없음 (혼합 검색이 아님)"
        return False, reason

    #-------------------------------------------------------------------
    if rule == "rrf_gap":
        gap = relative_gap(branches.get("rrf") or [])
        reason["value"] = gap
        if gap is None:
            reason["note"] = "후보 2개 미만"
            return False, reason
        return gap >= threshold, reason
    #-------------------------------------------------------------------
    elif rule == "vec_gap":
        gap = score_gap(branches.get("vec") or [])
        reason["value"] = gap
        if gap is None:
            reason["note"] = "벡터 후보 2개 미만"
            return False, reason
        return gap >= threshold, reason
    #-------------------------------------------------------------------
    elif rule == "branch_agree":
        overlap = top_overlap(branches=branches, k=agree_k)
        reason["overlap"] = overlap
        reason["agree_k"] = agree_k
        reason["agree_m"] = agree_m
        if overlap is None:
            reason["note"] = "한 갈래가 비었음"
            return False, reason
        return overlap >= agree_m, reason
    #-------------------------------------------------------------------
    else:   # vec_gap_and_agree
        gap = score_gap(branches.get("vec") or [])
        overlap = top_overlap(branches=branches, k=agree_k)
        reason["value"] = gap
        reason["overlap"] = overlap
        reason["agree_k"] = agree_k
        reason["agree_m"] = agree_m
        if gap is None or overlap is None:
            reason["note"] = "갈래 정보 부족"
            return False, reason
        is_gap_large = gap >= threshold              # 벡터 1위가 2위보다 확실히 앞섬
        is_branches_agree = overlap >= agree_m       # 두 갈래 상위가 대체로 같음
        return is_gap_large and is_branches_agree, reason
