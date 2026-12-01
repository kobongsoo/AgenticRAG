#----------------------------------------------------------------------
# A30 jev_server (Jev-Style 2B v4 Q4_K_M) 측정 — Mac 에서 실행
# - 설치 : uv pip install --python .venv/bin/python pymongo httpx pyyaml  (이미 설치됨)
# - 실행 : cd /Volumes/데이터/project/AgenticRAG && .venv/bin/python tools/a30_bench/jev_bench.py
#          (부분만: --only accuracy | batch)
# - 재는 것
#   1) 정확도 : Decide 벤치 데이터(yesno 400 · multi 350)를 /v1/decide 로 한 건씩 → RESULTS.md 값과 비교
#               (Jev v4 Q4_K_M: yes/no 0.887, 다중선택 0.757, 서버 안 중앙값 28.0 / 35.0ms)
#   2) 지연 : 건당 왕복(Mac→A30→Mac) vs 서버 계산(ms 필드)
#             실제 J2 모양 입력(평가셋 질문 + 근거 청크 1,200자)으로 건당 · 묶음(/v1/decide/batch) 지연
# - 결과 : 화면에 요약, 건별 원본은 logs/a30_bench/ (git 제외)
#----------------------------------------------------------------------

import argparse
import json
import os
import time

import httpx       # pip install httpx

from common import load_settings, load_jsonl, save_jsonl, load_question_chunk_pairs, latency_summary

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
BENCH_REFERENCE:dict = {"yesno": 0.887, "multi": 0.757}   # Decide/bench/RESULTS.md Jev v4 Q4_K_M 정확도
J2_QUESTION:str = "이 문서 조각에 질문에 대한 답(또는 답의 일부)이 들어 있는가?"   # 설계서 4.4.3 J2
WARMUP_COUNT:int = 5    # Decide 벤치와 같은 웜업 건수


#------------------------------------------------------------------
# /v1/decide 1건 호출 => 왕복 시간까지 잰다
# -in : client = httpx.Client
# -in : base_url = 'http://10.10.4.10:18012'
# -in : state, question, options = jev_server 요청 값
# -out: response_json:dict = {"probabilities":…, "input_tokens":…, "ms":…}
# -out: round_trip_ms:float = Mac 에서 잰 왕복 시간
#------------------------------------------------------------------
def call_decide(client:httpx.Client, base_url:str, state:str, question:str, options=None):
    request_body:dict = {"state": state, "question": question, "options": options}

    start_time = time.perf_counter()
    response = client.post(f"{base_url}/v1/decide", json=request_body)
    round_trip_ms = (time.perf_counter() - start_time) * 1000.0

    response.raise_for_status()
    return response.json(), round_trip_ms


#------------------------------------------------------------------
# Jev 응답 확률 → 벤치 라벨 확률로 바꾸기 (yes/no 는 true→yes, false→no)
# -in : bench_item = Decide 벤치 한 줄
# -in : probabilities = {"true":0.9,"false":0.1} 또는 {"entailment":…}
# -out: label_probabilities:dict = {"yes":0.9,"no":0.1} 또는 보기 키별 확률
#------------------------------------------------------------------
def to_label_probabilities(bench_item:dict, probabilities:dict)->dict:
    is_yesno = "options" not in bench_item
    if is_yesno:
        return {"yes": probabilities["true"], "no": probabilities["false"]}
    return dict(probabilities)


#------------------------------------------------------------------
# 정확도 측정 (한 과제) => Decide 벤치 run_bench.py 와 같은 순서: 웜업 5건 → 전체 한 건씩
# -in : settings = load_settings() 결과
# -in : task = 'yesno' 또는 'multi'
# -out: summary:dict = {"task","n","accuracy","reference","diff","per_source","server_ms","round_trip_ms","errors"}
#------------------------------------------------------------------
def measure_accuracy(settings:dict, task:str)->dict:
    assert task in ["yesno", "multi"], f'task is wrong'

    # 1) 데이터 읽기
    data_path = os.path.join(settings["DECIDE_DATA_DIR"], f"{task}.jsonl")
    bench_items = load_jsonl(path=data_path)
    base_url = settings["JEV_URL"]

    rows:list = []
    server_ms_list:list = []
    round_trip_ms_list:list = []
    error_count:int = 0

    with httpx.Client(timeout=settings["TIMEOUT_SECONDS"]) as client:
        # 2) 웜업
        for bench_item in bench_items[:WARMUP_COUNT]:
            call_decide(client=client, base_url=base_url, state=bench_item["state"],
                        question=bench_item["question"], options=bench_item.get("options"))

        # 3) 한 건씩 판단
        for bench_item in bench_items:
            try:
                response_json, round_trip_ms = call_decide(client=client, base_url=base_url, state=bench_item["state"],
                                                           question=bench_item["question"], options=bench_item.get("options"))
            except Exception as e:
                print(f'[error][measure_accuracy] {bench_item["id"]}=>{e}')
                error_count += 1
                rows.append({"id": bench_item["id"], "source": bench_item["source"], "correct": 0, "error": str(e)[:300]})
                continue

            label_probabilities = to_label_probabilities(bench_item=bench_item, probabilities=response_json["probabilities"])
            predicted_label = max(label_probabilities, key=label_probabilities.get)   # 확률이 가장 큰 라벨
            is_correct = predicted_label == bench_item["answer"]

            row:dict = {}
            row["id"] = bench_item["id"]
            row["source"] = bench_item["source"]
            row["gold"] = bench_item["answer"]
            row["pred"] = predicted_label
            row["correct"] = int(is_correct)
            row["probs"] = label_probabilities
            row["input_tokens"] = response_json.get("input_tokens")
            row["server_ms"] = response_json["ms"]
            row["round_trip_ms"] = round(round_trip_ms, 2)
            rows.append(row)

            server_ms_list.append(response_json["ms"])
            round_trip_ms_list.append(round_trip_ms)

    # 4) 정확도 · 출처별 정확도
    correct_count = 0
    source_counts:dict = {}     # {출처: [맞은 수, 전체 수]}
    for row in rows:
        correct_count += row["correct"]
        if row["source"] not in source_counts:
            source_counts[row["source"]] = [0, 0]
        source_counts[row["source"]][0] += row["correct"]
        source_counts[row["source"]][1] += 1

    per_source:dict = {}
    for source_name in sorted(source_counts):
        right, total = source_counts[source_name]
        per_source[source_name] = round(right / total, 4)

    accuracy = correct_count / len(rows)

    # 5) 원본 저장
    save_jsonl(path=os.path.join(settings["OUT_DIR"], f"jev_{task}.jsonl"), rows=rows)

    summary:dict = {}
    summary["task"] = task
    summary["n"] = len(rows)
    summary["accuracy"] = round(accuracy, 4)
    summary["reference"] = BENCH_REFERENCE[task]
    summary["diff"] = round(accuracy - BENCH_REFERENCE[task], 4)
    summary["per_source"] = per_source
    summary["server_ms"] = latency_summary(ms_list=server_ms_list)
    summary["round_trip_ms"] = latency_summary(ms_list=round_trip_ms_list)
    summary["errors"] = error_count
    return summary


#------------------------------------------------------------------
# J2 모양 state 만들기 => 설계서 4.4.3: 질문 → 문서 조각 순서 (접두 캐시가 맞도록)
# -in : question = '결혼 휴가 며칠?'
# -in : chunk_text = '…'
# -in : chunk_chars = 1200
# -out: state:str
#------------------------------------------------------------------
def make_j2_state(question:str, chunk_text:str, chunk_chars:int)->str:
    short_text = chunk_text[:chunk_chars]
    return f"질문: {question}\n\n문서 조각:\n{short_text}"


#------------------------------------------------------------------
# 실제 J2 모양 입력으로 지연 측정 (건당 + 묶음)
# -in : settings = load_settings() 결과
# -out: summary:dict = {"single":{…}, "batch":{묶음크기:{…}}, "input_tokens":{…}}
#------------------------------------------------------------------
def measure_batch_latency(settings:dict)->dict:
    base_url = settings["JEV_URL"]
    chunk_chars = settings["CHUNK_CHARS"]

    # 1) 평가셋 질문 + 근거 청크 짝 → J2 요청 목록
    pairs = load_question_chunk_pairs(settings=settings)
    assert len(pairs) > 0, f'pairs is empty'
    j2_items:list = []
    for pair in pairs:
        state = make_j2_state(question=pair["question"], chunk_text=pair["text"], chunk_chars=chunk_chars)
        j2_items.append({"state": state, "question": J2_QUESTION, "options": None})
    print(f'*J2 입력 건수:{len(j2_items)}')

    single_server_ms:list = []; single_round_trip_ms:list = []; input_tokens_list:list = []
    batch_summary:dict = {}

    with httpx.Client(timeout=settings["TIMEOUT_SECONDS"]) as client:
        # 2) 웜업
        for j2_item in j2_items[:WARMUP_COUNT]:
            call_decide(client=client, base_url=base_url, state=j2_item["state"], question=j2_item["question"])

        # 3) 건당 (/v1/decide 를 한 건씩)
        for j2_item in j2_items:
            response_json, round_trip_ms = call_decide(client=client, base_url=base_url,
                                                       state=j2_item["state"], question=j2_item["question"])
            single_server_ms.append(response_json["ms"])
            single_round_trip_ms.append(round_trip_ms)
            input_tokens_list.append(response_json["input_tokens"])

        # 4) 묶음 (/v1/decide/batch) — 크기마다 BATCH_REPEAT 번, 매번 다른 구간을 쓴다
        for batch_size in settings["BATCH_SIZES"]:
            batch_server_ms:list = []; batch_round_trip_ms:list = []
            for repeat_index in range(settings["BATCH_REPEAT"]):
                start_index = (repeat_index * batch_size) % len(j2_items)
                batch_items:list = []
                for offset in range(batch_size):
                    batch_items.append(j2_items[(start_index + offset) % len(j2_items)])

                start_time = time.perf_counter()
                response = client.post(f"{base_url}/v1/decide/batch", json={"items": batch_items})
                round_trip_ms = (time.perf_counter() - start_time) * 1000.0
                response.raise_for_status()

                batch_server_ms.append(response.json()["ms"])
                batch_round_trip_ms.append(round_trip_ms)

            batch_summary[batch_size] = {
                "server_ms": latency_summary(ms_list=batch_server_ms),
                "round_trip_ms": latency_summary(ms_list=batch_round_trip_ms),
                "round_trip_per_item_ms": round(latency_summary(ms_list=batch_round_trip_ms)["median"] / batch_size, 2),
            }

    summary:dict = {}
    summary["single"] = {"server_ms": latency_summary(ms_list=single_server_ms),
                         "round_trip_ms": latency_summary(ms_list=single_round_trip_ms)}
    summary["input_tokens"] = latency_summary(ms_list=input_tokens_list)   # 같은 통계 함수로 토큰 수 분포
    summary["batch"] = batch_summary
    return summary


#------------------------------------------------------------------
# 메인 => health → 정확도(yesno·multi) → J2 지연
#------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", choices=["", "accuracy", "batch"])
    args = parser.parse_args()

    settings = load_settings()
    results:dict = {}

    # 1) 상태 확인
    health = httpx.get(f"{settings['JEV_URL']}/health", timeout=10).json()
    print('=' * 80)
    print(f'*health:{health}')
    results["health"] = health

    # 2) 정확도
    if args.only in ["", "accuracy"]:
        for task in ["yesno", "multi"]:
            print(f'*정확도 측정:{task}')
            results[f"accuracy_{task}"] = measure_accuracy(settings=settings, task=task)
            print(json.dumps(results[f"accuracy_{task}"], ensure_ascii=False, indent=2))

    # 3) J2 지연
    if args.only in ["", "batch"]:
        print('*J2 지연 측정')
        results["j2_latency"] = measure_batch_latency(settings=settings)
        print(json.dumps(results["j2_latency"], ensure_ascii=False, indent=2))

    # 4) 요약 저장
    os.makedirs(settings["OUT_DIR"], exist_ok=True)
    summary_path = os.path.join(settings["OUT_DIR"], f"jev_summary_{args.only or 'all'}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f'*요약 저장:{summary_path}')
    print('=' * 80)


if __name__ == "__main__":
    main()
