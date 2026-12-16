#----------------------------------------------------------------------
# AR-009 리랭커 생략 모의 실험 (eval rerank-sim) — 다시 검색하지 않고 저장한 후보로 규칙 × 문턱을 돌려 봄
# - 입력 : eval search --dump-candidates 가 만든 eval/runs/<이름>.candidates.jsonl (평가셋 하나당 파일 하나)
# - 문항마다 두 가지 상위 10 을 만들어 점수를 비교
#     리랭커 : 후보를 리랭커 점수 순으로 → 같은 본문 하나만 → 상위 top_k   (지금 운영)
#     생략   : 후보를 검색(RRF) 순서 그대로 → 같은 본문 하나만 → 상위 top_k (규칙이 '생략'이라고 한 문항만)
# - 규칙 · 문턱마다 : 생략률, 전체 근거포함@10 · MRR · 정답문서@10 손실(생략 반영 − 리랭커 늘), 생략한 문항만의 손실,
#   아끼는 리랭커 ms (생략한 문항의 리랭커 ms 합 / 전체 문항 수)
# - 규칙 판정은 Retrieve 블록과 같은 함수(arag_retrieve.rerank_skip_decision)를 쓴다
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시 (cli.py 가 부름)
# .venv/bin/python -m arag_app eval search --set v2 --name c_v2 --dump-candidates
# .venv/bin/python -m arag_app eval rerank-sim --name c_v2,c_mismatch,c_gov --out ar009_sim
#--------------------------------------------------------------------------------
import json
import os

from arag_retrieve import rerank_skip_decision

from .evaluate import load_items, mean, read_jsonl, score_hits

__all__ = ["DEFAULT_GRID", "run_rerank_sim", "simulate_rows", "ranked_lists"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# 규칙 × 문턱 그리드 (rule, threshold, agree_k, agree_m)
#   => vec_gap 점수는 MongoDB cosine 점수 (1 + cos) / 2 라 차이가 작다 (0.01 = 코사인 0.02)
DEFAULT_GRID:list = []
for _threshold in [0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]:
    DEFAULT_GRID.append(("rrf_gap", _threshold, 3, 2))
for _threshold in [0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05]:
    DEFAULT_GRID.append(("vec_gap", _threshold, 3, 2))
for _agree_k, _agree_m in [(1, 1), (3, 1), (3, 2), (3, 3), (5, 3), (5, 4)]:
    DEFAULT_GRID.append(("branch_agree", 0.0, _agree_k, _agree_m))
for _threshold in [0.0, 0.005, 0.01, 0.02]:
    for _agree_k, _agree_m in [(1, 1), (3, 2), (3, 3)]:
        DEFAULT_GRID.append(("vec_gap_and_agree", _threshold, _agree_k, _agree_m))


#----------------------------------------------------------------------
# 같은 본문(body_hash) 하나만 남기고 상위 top_k (Retrieve._dedupe 와 같은 규칙)
# -in : candidates = [{"chunk_id","body_hash",…}] (순위 순), top_k = 10
# -out: kept:list
#----------------------------------------------------------------------
def dedupe_top(candidates:list, top_k:int)->list:
    kept:list = []
    seen_bodies:set = set()
    for candidate in candidates:
        body_hash = candidate.get("body_hash")
        if body_hash and body_hash in seen_bodies:
            continue
        if body_hash:
            seen_bodies.add(body_hash)
        kept.append(candidate)
    return kept[:top_k]


#----------------------------------------------------------------------
# 후보 한 줄 → (리랭커 상위, 검색 순서 상위) 두 목록
# -in : row = candidates.jsonl 한 줄
# -out: reranked:list, search_order:list (둘 다 같은 본문 하나만 → 상위 top_k)
#----------------------------------------------------------------------
def ranked_lists(row:dict):
    top_k = row.get("top_k") or 10
    candidates = row.get("candidates") or []
    has_rerank = len(candidates) > 0 and candidates[0].get("rerank_score") is not None
    reranked_order = candidates
    if has_rerank:
        # 점수 같은 후보는 검색 순서 그대로 (sorted 는 안정 정렬 — 블록의 _rerank 와 같음)
        reranked_order = sorted(candidates, key=lambda candidate: candidate["rerank_score"], reverse=True)
    reranked = dedupe_top(candidates=reranked_order, top_k=top_k)
    search_order = dedupe_top(candidates=candidates, top_k=top_k)
    return reranked, search_order


#----------------------------------------------------------------------
# 목록 → 검색 점수 (정답문서@10 · 역순위 · 근거포함@10)
# -in : item = 평가 문항, entries = [{"doc_id","path","text"}], config
# -out: scores:dict
#----------------------------------------------------------------------
def score_entries(item:dict, entries:list, config:dict)->dict:
    path_by_doc_id:dict = {}
    hits:list = []
    for entry in entries:
        path_by_doc_id[entry["doc_id"]] = entry.get("path", "")
        hits.append({"doc_id": entry["doc_id"], "text": entry.get("text", "")})
    return score_hits(item=item, hits=hits, path_by_doc_id=path_by_doc_id, config=config)


#----------------------------------------------------------------------
# 한 평가셋의 후보 줄들로 그리드 전체 모의 실험
# -in : rows = candidates.jsonl 줄들, items_by_id = {id: 문항}, config
# -option : grid = [(rule, threshold, agree_k, agree_m)] (default=DEFAULT_GRID)
# -out: results:list[dict] = 규칙 · 문턱마다 {"rule","threshold","agree_k","agree_m","count","skip_rate",
#        "evidence_loss","mrr_loss","doc_hit_loss","evidence_loss_skipped","saved_ms", "skipped_ids"}
#----------------------------------------------------------------------
def simulate_rows(rows:list, items_by_id:dict, config:dict, grid:list|None=None)->list:
    if grid is None:
        grid = DEFAULT_GRID

    # 1) 문항마다 두 목록의 점수를 한 번만 계산
    prepared:list = []
    for row in rows:
        item = items_by_id.get(row["id"])
        if item is None:
            continue                                        # 평가셋에서 빠진 문항
        reranked, search_order = ranked_lists(row=row)
        prepared.append({
            "row": row,
            "rerank_scores": score_entries(item=item, entries=reranked, config=config),
            "skip_scores": score_entries(item=item, entries=search_order, config=config),
            "rerank_ms": (row.get("timings_ms") or {}).get("rerank") or 0.0,
        })

    # 2) 규칙 · 문턱마다 생략 여부 → 점수 손실
    results:list = []
    for rule, threshold, agree_k, agree_m in grid:
        evidence_deltas:list = []; mrr_deltas:list = []; doc_hit_deltas:list = []
        skipped_evidence_deltas:list = []; skipped_ids:list = []
        saved_ms_total:float = 0.0
        for entry in prepared:
            row = entry["row"]
            branches = {"vec": row.get("vec") or [], "txt": row.get("txt") or [], "rrf": row.get("rrf") or []}
            skip, _reason = rerank_skip_decision(branches=branches, rule=rule, threshold=threshold,
                                                 agree_k=agree_k, agree_m=agree_m)
            if skip:
                chosen = entry["skip_scores"]
                skipped_ids.append(row["id"])
                saved_ms_total += entry["rerank_ms"]
            else:
                chosen = entry["rerank_scores"]
            baseline = entry["rerank_scores"]
            evidence_delta = (chosen.get("evidence_hits") or 0.0) - (baseline.get("evidence_hits") or 0.0)
            evidence_deltas.append(evidence_delta)
            mrr_deltas.append((chosen.get("rr") or 0.0) - (baseline.get("rr") or 0.0))
            doc_hit_deltas.append((chosen.get("doc_hit") or 0) - (baseline.get("doc_hit") or 0))
            if skip:
                skipped_evidence_deltas.append(evidence_delta)

        count = len(prepared)
        results.append({
            "rule": rule, "threshold": threshold, "agree_k": agree_k, "agree_m": agree_m, "count": count,
            "skip_rate": len(skipped_ids) / count if count else None,
            "evidence_loss": mean(evidence_deltas),             # 음수 = 손실 (전체 문항 평균)
            "mrr_loss": mean(mrr_deltas),
            "doc_hit_loss": mean(doc_hit_deltas),
            "evidence_loss_skipped": mean(skipped_evidence_deltas),   # 생략한 문항만의 평균 변화
            "saved_ms": saved_ms_total / count if count else None,    # 문항당 아낀 리랭커 ms
            "skipped_ids": skipped_ids,
        })
    return results


#----------------------------------------------------------------------
# eval rerank-sim 명령 => 후보 파일 여러 개(평가셋별)를 그리드로 돌려 표 출력 · 저장
# -in : config, names = ['c_v2', 'c_mismatch'] (eval/runs/<이름>.candidates.jsonl)
# -option : out_name = 결과 파일 이름 eval/runs/<out_name>.rerank_sim.json (default=첫 이름)
# -out: result:dict = {이름: {"set", "results": [...]}}
#----------------------------------------------------------------------
def run_rerank_sim(config:dict, names:list, out_name:str="")->dict:
    assert len(names) > 0, f'names is empty'
    runs_dir = config["eval"]["runs_dir"]
    result:dict = {}
    for name in names:
        # 1) 후보 줄 읽기 · 평가셋 문항 맞추기
        dump_path = os.path.join(runs_dir, f'{name}.candidates.jsonl')
        rows = read_jsonl(dump_path)
        assert len(rows) > 0, f'후보 파일이 없거나 비었음:{dump_path}'
        set_name = rows[0]["set"]
        items_by_id = {item["id"]: item for item in load_items(config=config, set_name=set_name)}   # id → 문항

        # 2) 그리드 모의 실험
        sim_results = simulate_rows(rows=rows, items_by_id=items_by_id, config=config)
        result[name] = {"set": set_name, "results": sim_results}

        # 3) 표로 보여 주기
        print('=' * 100)
        print(f'*{name} (set={set_name}, {len(rows)}문항)')
        print(f'\t{"rule":<18} {"th":>7} {"k/m":>4} {"skip%":>6} {"근거손실":>8} {"MRR손실":>8} {"doc손실":>8} '
              f'{"생략문항근거":>10} {"절약ms":>7}')
        for line in sim_results:
            skipped_loss = line["evidence_loss_skipped"]
            skipped_text = f'{skipped_loss:+.3f}' if skipped_loss is not None else '-'
            print(f'\t{line["rule"]:<18} {line["threshold"]:>7.4f} {line["agree_k"]}/{line["agree_m"]} '
                  f'{line["skip_rate"] * 100:>5.0f}% {line["evidence_loss"]:>+8.3f} {line["mrr_loss"]:>+8.3f} '
                  f'{line["doc_hit_loss"]:>+8.3f} {skipped_text:>10} {line["saved_ms"]:>7.0f}')

    # 4) 저장
    if out_name == "":
        out_name = names[0]
    out_path = os.path.join(runs_dir, f'{out_name}.rerank_sim.json')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f'*저장:{out_path}')
    return result
