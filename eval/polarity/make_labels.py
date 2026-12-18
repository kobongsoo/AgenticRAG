#----------------------------------------------------------------------
# AR-011 모순 라벨 만들기 (변조 문장) + 수작업 라벨 후보(실제 J9 에 걸린 문장) 뽑기
# - 실행 : cd AgenticRAG
#          .venv/bin/python eval/polarity/make_labels.py --runs ar010_base_v2,ar010_stream_v2,ar009_kiwi_gov,ar009_skip_gov,ar009_norr_gov
#          → eval/polarity/labels_perturb.jsonl (변조 라벨) · eval/polarity/manual_candidates.jsonl (J9 에 걸린 문장 — 사람이 label 을 채움)
#          수작업 라벨을 채운 뒤 두 파일을 합쳐 labels.jsonl 을 만든다 (--merge)
#          .venv/bin/python eval/polarity/make_labels.py --merge
#          [bong][2026-12-18] AR-016 사람 검수 파일(labels_review_<검수자>.jsonl, eval polarity-review 가 씀)이 있으면
#          --merge 때 검수 판정이 같은 id 의 기존 라벨을 바꾸고(reviewer · verdict · reviewed_at 보존),
#          두 검수자가 다르게 고른 줄은 labels.jsonl 에서 빼고 review_pending.jsonl(재검수 대기)로
# - 재료 : 평가 run 결과 줄(eval/runs/<이름>.jsonl, evidence_texts · verify 가 있는 run) + AC 판정(eval/ac/verdicts_<이름>_*.jsonl)
# - 같은 입력이면 늘 같은 라벨 (섞는 순서는 고정 해시)
#----------------------------------------------------------------------
import argparse
import glob             # [bong][2026-12-18] AR-016 검수자 파일 찾기
import json
import os
import sys

from arag_app.config import load_config               # 설정 읽기 (평가셋 · 결과 경로)
from arag_app.polarity import build_labels, sentence_candidates
from arag_app.polarity import REVIEW_FILE_PREFIX, load_label_rows, merge_reviews   # [bong][2026-12-18] AR-016 검수 합의

HERE = os.path.dirname(os.path.abspath(__file__))     # eval/polarity
PERTURB_PATH = os.path.join(HERE, "labels_perturb.jsonl")
CANDIDATES_PATH = os.path.join(HERE, "manual_candidates.jsonl")
MANUAL_PATH = os.path.join(HERE, "labels_manual.jsonl")
LABELS_PATH = os.path.join(HERE, "labels.jsonl")
PENDING_PATH = os.path.join(HERE, "review_pending.jsonl")   # [bong][2026-12-18] AR-016 두 검수자 불일치 → 재검수 대기


#----------------------------------------------------------------------
# jsonl 쓰기
# -in : path, rows = [dict, …]
#----------------------------------------------------------------------
def write_jsonl(path:str, rows:list):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f'*저장:{path} ({len(rows)}건)')


#----------------------------------------------------------------------
# jsonl 읽기 (없으면 빈 목록)
#----------------------------------------------------------------------
def read_jsonl(path:str)->list:
    rows:list = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


#----------------------------------------------------------------------
# 실제 J9 에 걸린 문장 → 수작업 라벨 후보 (label 칸은 비워 둠 — 근거를 읽고 contradict / unsupported / supported 를 채움)
# -in : config, names
# -out: candidates:list
#----------------------------------------------------------------------
def manual_candidates(config:dict, names:list)->list:
    candidates:list = []
    seen:set = set()
    for name in names:
        for candidate in sentence_candidates(config=config, name=name):
            if candidate["ok"]:                     # J9 를 통과한 문장은 뺌
                continue
            key = (candidate["set"], candidate["item_id"], candidate["sentence"])
            if key in seen:                         # 같은 문항 · 같은 문장은 한 번만
                continue
            seen.add(key)
            candidates.append({"id": f'M{len(candidates) + 1:04d}', "item_id": candidate["item_id"],
                               "set": candidate["set"], "run": name, "sentence": candidate["sentence"],
                               "evidence": candidate["evidence"], "p_j9_run": candidate["p_j9_run"],
                               "tp_label": candidate["tp_label"], "label": "", "source": "manual",
                               "kind": "j9_failed", "note": ""})
    return candidates


#----------------------------------------------------------------------
# [bong][2026-12-18] AR-016 검수자 파일 모두 읽기 => {검수자: [줄, …]}
#   => 파일 이름 labels_review_<검수자>.jsonl 의 <검수자> 부분을 이름으로
# -out: reviews:dict (파일이 없으면 빈 dict)
#----------------------------------------------------------------------
def read_reviews()->dict:
    reviews:dict = {}
    pattern = os.path.join(HERE, f'{REVIEW_FILE_PREFIX}*.jsonl')
    for path in sorted(glob.glob(pattern)):
        file_name = os.path.basename(path)
        reviewer = file_name[len(REVIEW_FILE_PREFIX):-len(".jsonl")]      # 'labels_review_bong.jsonl' → 'bong'
        reviews[reviewer] = load_label_rows(path)
    return reviews


#----------------------------------------------------------------------
# 변조 라벨 + 수작업 라벨(label 이 채워진 줄만) → labels.jsonl
# [bong][2026-12-18] AR-016 + 사람 검수 합의 결과 : 검수한 id 는 검수 판정으로 바꿈(검수 필드 보존), 불일치 id 는 뺌
#   => 검수 파일이 없으면 예전과 똑같은 결과 (변조 + label 채운 수작업)
#----------------------------------------------------------------------
def merge_labels():
    perturb_labels = read_jsonl(PERTURB_PATH)
    manual_labels:list = []
    for row in read_jsonl(MANUAL_PATH):
        if row.get("label") in ["supported", "contradict", "unsupported"]:
            manual_labels.append(row)

    #==============================================================
    # [bong][2026-12-18] AR-016 사람 검수 합의 반영
    #==============================================================
    reviews = read_reviews()
    if len(reviews) == 0:                         # 검수 파일 없음 → 예전 동작 그대로
        write_jsonl(LABELS_PATH, perturb_labels + manual_labels)
        print(f'*변조:{len(perturb_labels)} 수작업:{len(manual_labels)}')
        return

    merged_reviews, pending_reviews = merge_reviews(reviews)
    reviewed_by_id:dict = {}
    for row in merged_reviews:
        reviewed_by_id[row["id"]] = row
    pending_ids:set = set()
    for row in pending_reviews:
        pending_ids.add(row["id"])

    # 1) 기존 라벨(변조 + 수작업) 순서대로 : 검수 확정이면 바꾸고, 불일치면 빼고, 검수 없으면 그대로
    output_rows:list = []
    used_ids:set = set()
    replaced_count = 0
    for row in perturb_labels + manual_labels:
        row_id = row.get("id")
        if row_id in pending_ids:
            continue
        if row_id in reviewed_by_id:
            output_rows.append(reviewed_by_id[row_id])
            used_ids.add(row_id)
            replaced_count += 1
            continue
        output_rows.append(row)

    # 2) 기존 라벨에 없던 검수 확정 줄(예: manual_candidates 에서 바로 검수한 줄)은 뒤에 붙임
    added_count = 0
    for row_id, row in reviewed_by_id.items():
        if row_id in used_ids:
            continue
        output_rows.append(row)
        added_count += 1

    write_jsonl(LABELS_PATH, output_rows)
    write_jsonl(PENDING_PATH, pending_reviews)
    print(f'*변조:{len(perturb_labels)} 수작업:{len(manual_labels)} 검수자:{",".join(sorted(reviews.keys()))} '
          f'검수로 바뀜:{replaced_count} 검수로 더함:{added_count} 불일치(재검수 대기):{len(pending_reviews)}')
    #==============================================================


#----------------------------------------------------------------------
# 시작
#----------------------------------------------------------------------
def main()->int:
    parser = argparse.ArgumentParser(description="AR-011 모순 라벨 만들기")
    parser.add_argument("--config", default="", help="설정 파일 (default=config/config.toml)")
    parser.add_argument("--runs", default="", help="재료 평가 run 이름 쉼표 목록")
    parser.add_argument("--per-kind", type=int, default=30, help="평가셋 · 변조 종류마다 최대 개수")
    parser.add_argument("--merge", action="store_true", help="labels_perturb + labels_manual → labels.jsonl")
    args = parser.parse_args()

    if args.merge:
        merge_labels()
        return 0
    names = [name.strip() for name in args.runs.split(",") if name.strip()]
    if len(names) == 0:
        print('[error]make_labels=>--runs 가 비어 있음')
        return 2
    config = load_config(args.config or os.path.join("config", "config.toml"))     # 기본 = config/config.toml
    write_jsonl(PERTURB_PATH, build_labels(config=config, names=names, per_kind=args.per_kind))
    write_jsonl(CANDIDATES_PATH, manual_candidates(config=config, names=names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
