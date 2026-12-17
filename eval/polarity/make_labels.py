#----------------------------------------------------------------------
# AR-011 모순 라벨 만들기 (변조 문장) + 수작업 라벨 후보(실제 J9 에 걸린 문장) 뽑기
# - 실행 : cd AgenticRAG
#          .venv/bin/python eval/polarity/make_labels.py --runs ar010_base_v2,ar010_stream_v2,ar009_kiwi_gov,ar009_skip_gov,ar009_norr_gov
#          → eval/polarity/labels_perturb.jsonl (변조 라벨) · eval/polarity/manual_candidates.jsonl (J9 에 걸린 문장 — 사람이 label 을 채움)
#          수작업 라벨을 채운 뒤 두 파일을 합쳐 labels.jsonl 을 만든다 (--merge)
#          .venv/bin/python eval/polarity/make_labels.py --merge
# - 재료 : 평가 run 결과 줄(eval/runs/<이름>.jsonl, evidence_texts · verify 가 있는 run) + AC 판정(eval/ac/verdicts_<이름>_*.jsonl)
# - 같은 입력이면 늘 같은 라벨 (섞는 순서는 고정 해시)
#----------------------------------------------------------------------
import argparse
import json
import os
import sys

from arag_app.config import load_config               # 설정 읽기 (평가셋 · 결과 경로)
from arag_app.polarity import build_labels, sentence_candidates

HERE = os.path.dirname(os.path.abspath(__file__))     # eval/polarity
PERTURB_PATH = os.path.join(HERE, "labels_perturb.jsonl")
CANDIDATES_PATH = os.path.join(HERE, "manual_candidates.jsonl")
MANUAL_PATH = os.path.join(HERE, "labels_manual.jsonl")
LABELS_PATH = os.path.join(HERE, "labels.jsonl")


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
# 변조 라벨 + 수작업 라벨(label 이 채워진 줄만) → labels.jsonl
#----------------------------------------------------------------------
def merge_labels():
    perturb_labels = read_jsonl(PERTURB_PATH)
    manual_labels:list = []
    for row in read_jsonl(MANUAL_PATH):
        if row.get("label") in ["supported", "contradict", "unsupported"]:
            manual_labels.append(row)
    write_jsonl(LABELS_PATH, perturb_labels + manual_labels)
    print(f'*변조:{len(perturb_labels)} 수작업:{len(manual_labels)}')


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
