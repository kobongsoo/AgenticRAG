#----------------------------------------------------------------------
# AC 판정 묶음 만들기 — 앞 실행과 답이 같은 문항은 그 판정을 다시 쓰고, 달라진 답만 판정 묶음으로 (개발 5단계)
# - 같은 (문항 id, 답 글) 이면 판정도 같다 — 판정자 비용과 판정 흔들림을 줄인다
# - 실행 : cd AgenticRAG && .venv/bin/python tools/calibrate/make_packets_reuse.py <이름> [묶음 수=3]
# - 결과 : eval/ac/verdicts_<이름>_00.jsonl (다시 쓴 판정) · eval/ac/packets_<이름>_NN.jsonl (새로 판정할 것)
#----------------------------------------------------------------------
import glob
import json
import os
import random
import sys

from arag_app.config import load_config
# [bong][2026-12-01] 평가셋을 결과 줄의 set 으로 고르고(온톨로지 평가셋), 판정 대상 · 묶음 모양은 evaluate 와 같게
from arag_app.evaluate import items_for_rows, make_packet, should_judge

AGENTIC_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS_DIR = os.path.join(AGENTIC_ROOT, "eval", "runs")
AC_DIR = os.path.join(AGENTIC_ROOT, "eval", "ac")


#----------------------------------------------------------------------
# 이미 판정한 (id, 답) → 판정 모으기 (모든 실행의 verdicts 파일)
# -out: known:dict = {(id, answer): verdict}
#----------------------------------------------------------------------
def collect_known()->dict:
    known:dict = {}
    for verdict_path in sorted(glob.glob(os.path.join(AC_DIR, "verdicts_*_*.jsonl"))):
        file_name = os.path.basename(verdict_path)
        run_name = file_name[len("verdicts_"):file_name.rindex("_")]
        run_path = os.path.join(RUNS_DIR, f'{run_name}.jsonl')
        if not os.path.isfile(run_path):
            continue
        answers = {}
        for line in open(run_path, encoding="utf-8"):
            row = json.loads(line)
            answers[row["id"]] = row.get("answer", "")
        for line in open(verdict_path, encoding="utf-8"):
            verdict = json.loads(line)
            item_id = verdict["pid"].split("-", 1)[1]
            if item_id in answers:
                known[(item_id, answers[item_id].strip())] = verdict
    return known


#----------------------------------------------------------------------
# 실행
#----------------------------------------------------------------------
def main():
    name = sys.argv[1]
    batches = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    config = load_config(os.path.join(AGENTIC_ROOT, "config", "config.toml"))   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
    rows:list = []
    for line in open(os.path.join(RUNS_DIR, f'{name}.jsonl'), encoding="utf-8"):
        rows.append(json.loads(line))
    items = items_for_rows(config=config, rows=rows)       # [bong][2026-12-01] id → 평가 문항 (결과 줄의 set 기준)
    known = collect_known()

    reuse:list = []
    new:list = []
    for row in rows:
        item = items[row["id"]]
        if not should_judge(row=row, item=item):           # [bong][2026-12-01] 답 있는 문항 + judge_ac 문항
            continue
        key = (row["id"], row["answer"].strip())
        if key in known:
            verdict = dict(known[key])
            verdict["pid"] = f'{name}-{row["id"]}'
            reuse.append(verdict)
        else:
            new.append(make_packet(name=name, row=row, item=item))

    random.Random(7).shuffle(new)
    with open(os.path.join(AC_DIR, f'verdicts_{name}_00.jsonl'), "w", encoding="utf-8") as f:
        for verdict in reuse:
            f.write(json.dumps(verdict, ensure_ascii=False) + "\n")
    per_batch = -(-len(new) // batches) if new else 0
    for batch_no in range(batches):
        part = new[batch_no * per_batch:(batch_no + 1) * per_batch]
        if len(part) == 0:
            continue
        with open(os.path.join(AC_DIR, f'packets_{name}_{batch_no + 1:02d}.jsonl'), "w", encoding="utf-8") as f:
            for packet in part:
                f.write(json.dumps(packet, ensure_ascii=False) + "\n")
        print(f'packets_{name}_{batch_no + 1:02d}.jsonl {len(part)}')
    print(f'*다시 씀 {len(reuse)} · 새로 판정 {len(new)}')


if __name__ == "__main__":
    main()
