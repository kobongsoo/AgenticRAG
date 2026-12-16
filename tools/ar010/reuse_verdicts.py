#----------------------------------------------------------------------
# AR-010 AC 판정 재사용 — 같은 문항 · 글자까지 같은 답이면 이미 있는 판정을 그대로 쓰고, 나머지만 새로 판정하게 모은다
# - 판정 출처 : eval/ac/known_verdicts.json ("문항id\t답" → 판정) + --from 으로 준 run 들의 verdicts_*.jsonl
# - 결과 : eval/ac/verdicts_<name>_reuse.jsonl (재사용분), eval/ac/todo_<name>.jsonl (새로 판정할 묶음)
#          → todo 를 판정해 verdicts_<name>_new.jsonl 로 쓰면 eval score --name <name> 이 둘을 합쳐 셈
# - 실행 : .venv/bin/python tools/ar010/reuse_verdicts.py --name ar010_stream_v2 --from ar010_base_v2
#----------------------------------------------------------------------
import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # AgenticRAG 폴더
AC_DIR = os.path.join(ROOT, "eval", "ac")


#----------------------------------------------------------------------
# jsonl 읽기
#----------------------------------------------------------------------
def read_jsonl(path:str)->list:
    rows:list = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


#----------------------------------------------------------------------
# 판정 사전 만들기 => {"문항id\t답": 판정}
# -in : from_names = ['ar010_base_v2'] (이 run 들의 packets · verdicts 를 짝지음)
#----------------------------------------------------------------------
def known_table(from_names:list)->dict:
    table:dict = {}
    known_path = os.path.join(AC_DIR, "known_verdicts.json")
    if os.path.exists(known_path):
        with open(known_path, encoding="utf-8") as f:
            table.update(json.load(f))
    for from_name in from_names:
        # 그 run 의 묶음(질문 · 답)과 판정을 pid 로 짝지음
        answer_by_pid:dict = {}
        for path in glob.glob(os.path.join(AC_DIR, f'packets_{from_name}_*.jsonl')):
            for packet in read_jsonl(path):
                answer_by_pid[packet["pid"]] = packet["answer"]
        for path in glob.glob(os.path.join(AC_DIR, f'verdicts_{from_name}_*.jsonl')):
            for verdict in read_jsonl(path):
                answer = answer_by_pid.get(verdict["pid"])
                if answer is None:
                    continue
                item_id = verdict["pid"][len(from_name) + 1:]          # '<name>-A001' → 'A001'
                table[f'{item_id}\t{answer}'] = verdict
    return table


#----------------------------------------------------------------------
# 실행
#----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--from", dest="from_names", default="", help="판정을 빌려 올 run 이름들 (쉼표)")
    args = parser.parse_args()
    from_names = [name.strip() for name in args.from_names.split(",") if name.strip()]   # 'a,b' → ['a','b']
    table = known_table(from_names)

    reused:list = []
    todo:list = []
    for path in sorted(glob.glob(os.path.join(AC_DIR, f'packets_{args.name}_*.jsonl'))):
        for packet in read_jsonl(path):
            item_id = packet["pid"][len(args.name) + 1:]
            known = table.get(f'{item_id}\t{packet["answer"]}')
            if known is None:
                todo.append(packet)
                continue
            verdict = dict(known)
            verdict["pid"] = packet["pid"]                        # 이 run 의 pid 로 바꿔 씀
            reused.append(verdict)

    with open(os.path.join(AC_DIR, f'verdicts_{args.name}_reuse.jsonl'), "w", encoding="utf-8") as f:
        for verdict in reused:
            f.write(json.dumps(verdict, ensure_ascii=False) + "\n")
    with open(os.path.join(AC_DIR, f'todo_{args.name}.jsonl'), "w", encoding="utf-8") as f:
        for packet in todo:
            f.write(json.dumps(packet, ensure_ascii=False) + "\n")
    print(f'*재사용:{len(reused)}개 · 새로 판정:{len(todo)}개')


if __name__ == "__main__":
    main()
