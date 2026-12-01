#----------------------------------------------------------------------
# J2 남길 청크 규칙 고르기 — 개발 5단계 (j2_probe.py 결과로 모의 계산, 서버 호출 없음)
# - 규칙마다 "위에서 max_keep 개를 남겼을 때" 아래를 잰다
#     cover   : 정답 인용문 중 남긴 청크에 들어 있는 비율 (답 있는 문항 평균) — 높을수록 좋다
#     leak    : 문서에 없는 질문에서 청크를 하나라도 남긴 비율 — 낮을수록 좋다 (잘못 답할 위험)
#     kept    : 남긴 청크 수 평균 (근거가 많을수록 27B 입력이 길어짐)
# - 보정용 30% 로 고르고, 측정용 70% 는 확인용으로만 같이 보여 준다 (설계서 11.1)
# - 실행 : cd AgenticRAG && .venv/bin/python tools/calibrate/j2_select.py
#----------------------------------------------------------------------
import json
import os

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
AGENTIC_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROBE_PATH = os.path.join(AGENTIC_ROOT, "eval", "runs", "j2_probe.jsonl")
SPLIT_PATH = os.path.join(AGENTIC_ROOT, "eval", "runs", "split.json")
MAX_KEEP = 4                # simple 근거 수 상한과 같게


#----------------------------------------------------------------------
# 규칙 하나 → 문항 하나에서 남길 청크 (순서대로)
# -in : chunks = [{rank, score, gold, p:{…}}], rule = {"key","drop","alpha","keep_top","top_score"}
# -out: kept:list (최대 MAX_KEEP)
#----------------------------------------------------------------------
def select_chunks(chunks:list, rule:dict)->list:
    scored:list = []
    for chunk in chunks:
        p_value = chunk["p"].get(rule["key"], 0.0) or 0.0
        rerank = chunk["score"] if chunk["score"] is not None else 0.0
        # 섞은 점수 = alpha × J2 + (1 − alpha) × 리랭커 점수 (둘 다 0~1)
        blended = rule["alpha"] * p_value + (1 - rule["alpha"]) * rerank
        # 남기는 조건: 섞은 점수 ≥ drop, 또는 리랭커 상위 keep_top 이면서 리랭커 점수 ≥ top_score
        is_top_rescue = chunk["rank"] <= rule["keep_top"] and rerank >= rule["top_score"]
        if blended >= rule["drop"] or is_top_rescue:
            scored.append((blended, chunk["rank"], chunk))
    scored = sorted(scored, key=lambda entry: (-entry[0], entry[1]))
    return [entry[2] for entry in scored[:MAX_KEEP]]


#----------------------------------------------------------------------
# 규칙 하나를 문항 묶음에서 평가
# -out: metrics:dict = {"cover","leak","kept","n"}
#----------------------------------------------------------------------
def evaluate_rule(rows:list, rule:dict)->dict:
    covers:list = []
    leaks:list = []
    kept_counts:list = []
    for row in rows:
        kept = select_chunks(row["chunks"], rule)
        kept_counts.append(len(kept))
        #-------------------------------------------------------------------
        if not row["answerable"]:
            leaks.append(1.0 if len(kept) > 0 else 0.0)
        #-------------------------------------------------------------------
        elif row["quotes"] > 0:
            # 청크 단위 어림: 남긴 청크 중 gold 가 있으면 그 문항의 인용문을 찾은 것으로 (인용문 수로 나눈 비율 대신)
            has_gold = any(chunk["gold"] for chunk in kept)
            all_gold_chunks = [chunk for chunk in row["chunks"] if chunk["gold"]]
            if len(all_gold_chunks) == 0:
                continue        # 검색 상위 10 에 정답이 없으면 J2 규칙과 무관 — 빼고 잰다
            covers.append(1.0 if has_gold else 0.0)

    def average(values:list):
        return sum(values) / len(values) if values else None
    return {"cover": average(covers), "leak": average(leaks), "kept": average(kept_counts), "n": len(covers)}


#----------------------------------------------------------------------
# 규칙 후보 목록
#----------------------------------------------------------------------
def make_rules()->list:
    rules:list = [{"name": "지금(J2≥0.2)", "key": "now", "drop": 0.2, "alpha": 1.0, "keep_top": 0, "top_score": 1.0}]
    for key in ["now", "related", "useful"]:
        for drop in [0.05, 0.1, 0.2, 0.3]:
            rules.append({"name": f'{key} J2≥{drop}', "key": key, "drop": drop, "alpha": 1.0, "keep_top": 0, "top_score": 1.0})
        for alpha in [0.5, 0.7]:
            for drop in [0.15, 0.2, 0.3]:
                rules.append({"name": f'{key} 섞기 a={alpha} ≥{drop}', "key": key, "drop": drop, "alpha": alpha,
                              "keep_top": 0, "top_score": 1.0})
        for top_score in [0.3, 0.5]:
            rules.append({"name": f'{key} J2≥0.2 + 리랭커1위≥{top_score}', "key": key, "drop": 0.2, "alpha": 1.0,
                          "keep_top": 1, "top_score": top_score})
    return rules


#----------------------------------------------------------------------
# 실행
#----------------------------------------------------------------------
def main():
    rows = [json.loads(line) for line in open(PROBE_PATH, encoding="utf-8")]     # 문항별 자료
    split = json.load(open(SPLIT_PATH, encoding="utf-8"))
    calib_ids = set(split["calib"])

    groups = {
        "보정 v2": [row for row in rows if row["set"] == "v2" and row["id"] in calib_ids],
        "보정 불일치": [row for row in rows if row["set"] == "mismatch" and row["id"] in calib_ids],
        "측정 v2": [row for row in rows if row["set"] == "v2" and row["id"] not in calib_ids],
        "측정 불일치": [row for row in rows if row["set"] == "mismatch" and row["id"] not in calib_ids],
    }

    print(f'{"규칙":<28}' + "".join(f'{name:>22}' for name in groups))
    for rule in make_rules():
        cells:list = []
        for group_rows in groups.values():
            metrics = evaluate_rule(group_rows, rule)
            leak_text = "-" if metrics["leak"] is None else f'{metrics["leak"]:.2f}'
            cells.append(f'{metrics["cover"]:.3f}/{leak_text}/{metrics["kept"]:.1f}'.rjust(22))
        print(f'{rule["name"]:<28}' + "".join(cells))
    print("칸 = 정답포함/없는질문누출/남긴수")


if __name__ == "__main__":
    main()
