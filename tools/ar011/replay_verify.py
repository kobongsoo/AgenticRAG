#----------------------------------------------------------------------
# AR-011 Verify 다시 돌리기 — 평가 run 에 저장된 답 · 근거로 Verify 만 polarity 꺼짐 / 켬 두 번 돌려 비교
# - 목적 : SC-001 (꺼짐 = 저장된 검증과 같은 판정 · 같은 Jev 호출 수), SC-002 (켬의 추가 Jev 호출 · 지연),
#          실제 걸린 문장의 J9C 분포 (모순 / 미지지 몇 개로 나뉘는지)
# - 답 생성 · 검색 없이 Jev 만 부름 (A30 jev_server) — 문항마다 차례로 (운영과 같은 모양)
# - 실행 : cd AgenticRAG && .venv/bin/python tools/ar011/replay_verify.py --name ar010_base_v2 [--threshold 0.5]
#          → eval/calib/ar011_replay/<이름>.json (요약) · <이름>.sentences.jsonl (문장별 J9 · J9C · 극성)
#----------------------------------------------------------------------
import argparse
import asyncio
import json
import os
import statistics
import sys
import time

from arag_adapters import JevHttpDecider
from arag_app.config import load_config
from arag_app.jev_judges import judge_questions
from arag_core import Evidence
from arag_verify import Verify, VerifyConfig, VerifyInput

OUT_DIR = os.path.join("eval", "calib", "ar011_replay")     # 결과 폴더 (git 제외 /eval/calib/)


#----------------------------------------------------------------------
# 결과 줄 → Verify 입력 (근거 E1.. = evidence_texts 순서)
# -in : row = 평가 결과 줄
# -out: inp:VerifyInput|None (거절 · 근거 없음 · 검증 안 한 줄은 None)
#----------------------------------------------------------------------
def verify_input_of(row:dict):
    stored = row.get("verify") or {}
    evidence_texts = row.get("evidence_texts") or []
    if stored.get("verdict") in [None, "skipped"] or len(evidence_texts) == 0:
        return None
    evidence:list = []
    for index, text in enumerate(evidence_texts):
        eid = f'E{index + 1}'
        evidence.append(Evidence(eid=eid, doc_id=f'd_{index}', doc_title="", chunk_ids=[f'c_{index}'], text=text))
    return VerifyInput(answer=row["answer"], evidence=evidence)


#----------------------------------------------------------------------
# 한 run 다시 돌리기
# -in : config, name, threshold = 모순 문턱
# -out: summary:dict
#----------------------------------------------------------------------
async def replay(config:dict, name:str, threshold:float)->dict:
    jev = JevHttpDecider(url=config["jev"]["url"], model=config["jev"]["model"],
                         timeout_sec=config["jev"]["timeout_sec"], judge_questions=judge_questions(config=config))
    fail_threshold = config["jev"]["thresholds"]["verify"]
    verify_off = Verify(decider=jev, cfg=VerifyConfig(fail_threshold=fail_threshold))
    verify_on = Verify(decider=jev, cfg=VerifyConfig(fail_threshold=fail_threshold, polarity=True,
                                                     contradict_threshold=threshold))
    rows:list = []
    with open(os.path.join(config["eval"]["runs_dir"], f'{name}.jsonl'), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    summary:dict = {"name": name, "threshold": threshold, "fail_threshold": fail_threshold, "items": 0,
                    "same_verdict": 0, "same_failed": 0, "same_calls": 0, "calls_stored": 0, "calls_off": 0,
                    "calls_on": 0, "ms_off": [], "ms_on": [], "failed_sentences": 0, "contradict": 0,
                    "unsupported": 0, "items_with_contradict": 0, "degraded_on": 0}
    sentence_rows:list = []
    try:
        for row in rows:
            inp = verify_input_of(row)
            if inp is None:
                continue
            stored = row["verify"]
            # 1) 꺼짐 — 저장된 검증과 같은지 (SC-001)
            start_time = time.perf_counter()
            output_off = await verify_off.run(inp)
            summary["ms_off"].append((time.perf_counter() - start_time) * 1000)
            # 2) 켬 — 추가 호출 · 지연 (SC-002)
            start_time = time.perf_counter()
            output_on = await verify_on.run(inp)
            summary["ms_on"].append((time.perf_counter() - start_time) * 1000)

            stored_calls = len(stored.get("sentences") or [])          # 저장된 J9 호출 수 = 검증한 문장 수
            summary["items"] += 1
            summary["calls_stored"] += stored_calls
            summary["calls_off"] += output_off.jev_calls
            summary["calls_on"] += output_on.jev_calls
            summary["same_verdict"] += int(output_off.verdict == stored.get("verdict"))
            summary["same_failed"] += int(output_off.failed == (stored.get("failed") or []))
            summary["same_calls"] += int(output_off.jev_calls == stored_calls)
            summary["degraded_on"] += int(len(output_on.degraded) > 0)
            if len(output_on.contradicted) > 0:
                summary["items_with_contradict"] += 1
            for sentence_row in output_on.sentences:
                if sentence_row.get("polarity") == "contradict":
                    summary["contradict"] += 1
                elif sentence_row.get("polarity") == "unsupported":
                    summary["unsupported"] += 1
                if not sentence_row["ok"]:
                    summary["failed_sentences"] += 1
                sentence_rows.append({"item_id": row["id"], "set": row.get("set"), "text": sentence_row["text"],
                                      "cited": sentence_row["cited"], "p": sentence_row["p"], "ok": sentence_row["ok"],
                                      "polarity": sentence_row.get("polarity"),
                                      "p_contradict": sentence_row.get("p_contradict")})
            print(f'\t{row["id"]} off={output_off.verdict}/{output_off.jev_calls} on={output_on.jev_calls} 모순={len(output_on.contradicted)}')
    finally:
        await jev.aclose()

    # 3) 요약 — 지연 p50 · 평균, 질문당 추가 호출
    ms_off = summary.pop("ms_off")
    ms_on = summary.pop("ms_on")
    if summary["items"] > 0:
        summary["p50_ms_off"] = round(statistics.median(ms_off), 1)
        summary["p50_ms_on"] = round(statistics.median(ms_on), 1)
        summary["mean_ms_off"] = round(statistics.mean(ms_off), 1)
        summary["mean_ms_on"] = round(statistics.mean(ms_on), 1)
        summary["extra_calls_per_item"] = round((summary["calls_on"] - summary["calls_off"]) / summary["items"], 3)
        summary["p50_ms_delta"] = round(statistics.median([on_ms - off_ms for off_ms, on_ms in zip(ms_off, ms_on)]), 1)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f'{name}.json'), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, f'{name}.sentences.jsonl'), "w", encoding="utf-8") as f:
        for sentence_row in sentence_rows:
            f.write(json.dumps(sentence_row, ensure_ascii=False) + "\n")
    return summary


#----------------------------------------------------------------------
# 시작
#----------------------------------------------------------------------
def main()->int:
    parser = argparse.ArgumentParser(description="AR-011 Verify 다시 돌리기 (꺼짐 / 켬)")
    parser.add_argument("--name", required=True, help="평가 run 이름 (evidence_texts 가 있는 run)")
    parser.add_argument("--threshold", type=float, default=0.5, help="J9C 모순 문턱")
    parser.add_argument("--config", default=os.path.join("config", "config.toml"))
    args = parser.parse_args()
    config = load_config(args.config)
    summary = asyncio.run(replay(config=config, name=args.name, threshold=args.threshold))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
