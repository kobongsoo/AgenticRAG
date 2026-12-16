#----------------------------------------------------------------------
# AR-010 SC-001 측정 — v2 평가셋 앞 20문항(이전 대화 없는 것)을 ask 로 스트리밍 · 비스트리밍 번갈아 돌려
#   첫 답 글자 표시 시각 · 끝 시각을 --timing-log 로 모으고 p50 을 비교한다
# - 실행 : .venv/bin/python tools/ar010/sc001_ttft.py --db agentic_rag_ar009_ar010 --log eval/runs/ar010_sc001.jsonl
#          (8085 qwen4 를 혼자 쓸 때 돌린다 — 다른 평가와 겹치면 시간이 흔들림)
# - 요약만 다시 : .venv/bin/python tools/ar010/sc001_ttft.py --log eval/runs/ar010_sc001.jsonl --summary-only
#----------------------------------------------------------------------
import argparse
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # AgenticRAG 폴더


#----------------------------------------------------------------------
# v2 질문 고르기 => 이전 대화(history)가 없는 문항 앞에서부터 count 개
# -in : count = 20
# -out: questions:list = ['경조휴가 며칠?', …]
#----------------------------------------------------------------------
def pick_questions(count:int)->list:
    sys.path.insert(0, os.path.join(ROOT, "packages", "arag_app"))
    from arag_app.config import load_config
    from arag_app.evaluate import load_items
    config = load_config(os.path.join(ROOT, "config", "config.toml"))
    questions:list = []
    for item in load_items(config=config, set_name="v2"):
        if item.get("history"):
            continue                       # ask 명령은 이전 대화를 못 넘김
        questions.append(item["question"])
        if len(questions) >= count:
            break
    return questions


#----------------------------------------------------------------------
# 값 목록의 중앙값 (None 은 뺌)
#----------------------------------------------------------------------
def median(values:list):
    kept = [value for value in values if value is not None]   # 잰 값만
    if len(kept) == 0:
        return None
    return round(statistics.median(kept), 1)


#----------------------------------------------------------------------
# 로그 요약 => 스트리밍 · 비스트리밍 별 첫 글자 · 끝 시각 p50, 줄인 비율
# -in : log_path = 'eval/runs/ar010_sc001.jsonl'
# -out: summary:dict
#----------------------------------------------------------------------
def summarize(log_path:str)->dict:
    rows:list = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    stream_rows = [row for row in rows if row["stream"]]          # 스트리밍 실행
    plain_rows = [row for row in rows if not row["stream"]]       # 비스트리밍 실행
    summary = {
        "stream_n": len(stream_rows), "plain_n": len(plain_rows),
        "stream_first_char_p50_ms": median([row.get("first_char_ms") for row in stream_rows]),
        "plain_first_char_p50_ms": median([row.get("first_char_ms") for row in plain_rows]),
        "stream_done_p50_ms": median([row.get("done_ms") for row in stream_rows]),
        "plain_done_p50_ms": median([row.get("done_ms") for row in plain_rows]),
        # 생성 전 단계 시간 = 전체 − 생성 (스트리밍 실행 기준)
        "stream_pre_generate_p50_ms": median([(row.get("total_ms") or 0) - (row.get("generate_ms") or 0)
                                              for row in stream_rows]),
        "stream_mismatch": sum(row.get("mismatch") or 0 for row in stream_rows),
        "stream_resets": sum(len(row.get("resets") or []) for row in stream_rows),
    }
    if summary["stream_first_char_p50_ms"] and summary["plain_first_char_p50_ms"]:
        reduced = 1 - summary["stream_first_char_p50_ms"] / summary["plain_first_char_p50_ms"]
        summary["first_char_reduction"] = round(reduced, 3)
    return summary


#----------------------------------------------------------------------
# 실행
#----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="agentic_rag_ar009_ar010")
    parser.add_argument("--log", default="eval/runs/ar010_sc001.jsonl")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--mode", default="simple")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    log_path = os.path.join(ROOT, args.log)

    if not args.summary_only:
        questions = pick_questions(args.count)
        print(f'*문항:{len(questions)}개 → {log_path}', flush=True)
        for number, question in enumerate(questions, start=1):
            # 1) 먼저 한 번 데움 (기록 안 함) — 처음 도는 쪽만 서버 접두 캐시를 못 써서 불리해지는 것을 막음
            #    => 1차 측정에서 스트리밍을 늘 먼저 돌렸더니 생성 시간이 1.1초 더 걸림 (입력 처리 시간만큼)
            # 2) 순서를 문항마다 번갈아 (짝수 문항은 비스트리밍 먼저)
            stream_flags = ["--stream", "--no-stream"]
            if number % 2 == 0:
                stream_flags = ["--no-stream", "--stream"]
            for stream_flag in ["warmup"] + stream_flags:
                command = [sys.executable, "-m", "arag_app", "--db", args.db, "ask", question, "--mode", args.mode,
                           "--no-stream", "--no-obs"]
                if stream_flag != "warmup":
                    command = [sys.executable, "-m", "arag_app", "--db", args.db, "ask", question, "--mode", args.mode,
                               stream_flag, "--no-obs", "--timing-log", log_path]
                completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
                status = "ok" if completed.returncode == 0 else f'실패 {completed.stderr[-300:]}'
                print(f'\t[{number}/{len(questions)}] {stream_flag} {status}', flush=True)

    print(json.dumps(summarize(log_path), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
