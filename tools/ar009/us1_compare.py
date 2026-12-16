#----------------------------------------------------------------------
# AR-009 US1 리랭커 끔 비교표 — 기준 실행(여러 회) 대 리랭커 끔 실행의 AC · 거절률 · 지연 · 문항별 손실
# - 실행 : .venv/bin/python tools/ar009/us1_compare.py --base scout08bq4_r2_v2a,scout08bq4_r2_v2b,scout08bq4_r2_v2c --test ar009_norr_v2
# - 문항별 '손실 없음' = 리랭커 끔 AC ≥ 기준 평균 AC − tol (판정 흔들림 감안, 기본 0.05)
#   => 같은 기준 설정끼리의 흔들림(기준 a 대 b · c 평균)도 같은 규칙으로 세어 비교한다
#----------------------------------------------------------------------
import argparse
import json
import os

RUNS_DIR = "eval/runs"


#----------------------------------------------------------------------
# 결과 줄 · AC 읽기
# -in : name = 'ar009_norr_v2'
# -out: rows:dict = {id: 결과 줄}, ac:dict = {id: ac}, summary:dict
#----------------------------------------------------------------------
def load_run(name:str):
    rows:dict = {}
    with open(os.path.join(RUNS_DIR, f'{name}.jsonl'), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    ac_by_id:dict = {}
    summary:dict = {}
    ac_path = os.path.join(RUNS_DIR, f'{name}.ac.json')
    if os.path.isfile(ac_path):
        with open(ac_path, encoding="utf-8") as f:
            data = json.load(f)
        summary = data["summary"]
        for item_id, item in data["items"].items():
            ac_by_id[item_id] = item["ac"]
    return rows, ac_by_id, summary


#----------------------------------------------------------------------
# 분위수 (선형 보간)
#----------------------------------------------------------------------
def quantile(values:list, p:float):
    clean = sorted(value for value in values if value is not None)
    if len(clean) == 0:
        return None
    position = (len(clean) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(clean) - 1)
    return clean[lower] + (clean[upper] - clean[lower]) * (position - lower)


#----------------------------------------------------------------------
# 실행 하나의 요약 (AC · 거절률 · 지연 p50/p90 · retrieve ms 평균)
#----------------------------------------------------------------------
def run_line(name:str)->dict:
    rows, ac_by_id, summary = load_run(name)
    totals = [row["timings_ms"].get("total") for row in rows.values() if "timings_ms" in row]
    retrieves = [row["timings_ms"].get("retrieve") for row in rows.values() if "timings_ms" in row]
    answerable = [row for row in rows.values() if row.get("answerable", True)]
    unanswerable = [row for row in rows.values() if not row.get("answerable", True)]
    refused_ok = [row for row in answerable if row.get("refused")]          # 답 있는데 거절
    refused_na = [row for row in unanswerable if row.get("refused")]        # 답 없음 → 거절(맞음)
    line = {"name": name, "count": len(rows), "ac": summary.get("ac"),
            "refuse_answerable": len(refused_ok) / len(answerable) if answerable else None,
            "refuse_unanswerable": (len(refused_na) / len(unanswerable)) if unanswerable else None,
            "p50_s": quantile(totals, 0.5) / 1000, "p90_s": quantile(totals, 0.9) / 1000,
            "retrieve_ms": sum(retrieves) / len(retrieves)}
    for key, value in summary.items():
        if key.startswith("ac."):
            line[key] = value
    return line


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--base", required=True)
    arg_parser.add_argument("--test", required=True)
    arg_parser.add_argument("--tol", type=float, default=0.05)
    args = arg_parser.parse_args()
    base_names = args.base.split(",")

    # 1) 실행별 요약
    for name in base_names + [args.test]:
        print(json.dumps(run_line(name), ensure_ascii=False))

    # 2) 문항별 손실 — 기준 평균 대 리랭커 끔
    base_acs = [load_run(name)[1] for name in base_names]
    test_ac = load_run(args.test)[1]
    ids = sorted(set(test_ac) & set.intersection(*[set(acs) for acs in base_acs]))
    no_loss = 0
    losses:list = []
    for item_id in ids:
        base_mean = sum(acs[item_id] for acs in base_acs) / len(base_acs)
        delta = test_ac[item_id] - base_mean
        if delta >= -args.tol:
            no_loss += 1
        else:
            losses.append((item_id, round(base_mean, 3), round(test_ac[item_id], 3)))
    print(f'*문항 {len(ids)}개 중 손실 없음 {no_loss} ({no_loss / len(ids):.1%}), 손실 {len(losses)}: {losses}')

    # 3) 같은 기준끼리의 흔들림 (첫 기준 대 나머지 평균) — 비교용
    if len(base_acs) >= 2:
        same = 0
        for item_id in ids:
            others = sum(acs[item_id] for acs in base_acs[1:]) / (len(base_acs) - 1)
            if base_acs[0][item_id] - others >= -args.tol:
                same += 1
        print(f'*기준끼리 흔들림: {base_names[0]} 대 나머지 평균 — 손실 없음 {same}/{len(ids)} ({same / len(ids):.1%})')


if __name__ == "__main__":
    main()
