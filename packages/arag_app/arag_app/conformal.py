#----------------------------------------------------------------------
# AR-012 Conformal 선택적 답변 1단계 — α별 J9 문턱과 위험-포괄 거래표 (평가 쪽만, 답 동작은 안 바꿈)
# - 입력 : AR-008 eval jev-calib 표본 eval/calib/<이름>/samples.jsonl (J9 문장별 원래 확률 prob_raw · 라벨 · 문항 단위 분할)
#          보정표(선택) : eval/calib/<이름>/calibration.json → 없으면 [jev.calibration].file
# - 출력 : eval/calib/<이름>/conformal.json · conformal.md, suggest.toml 끝에 [verify.conformal] 제안 블록
# - 방법 : 문항 단위 conformal risk control(CRC)
#          손실 L_i(τ) = 문항 i 에서 p ≥ τ 로 통과한 "라벨 있는" 문장 중 미지지(라벨 0) 비율 (통과 0개면 0)
#          문턱 τ̂ = 가장 작은 τ  s.t.  τ 이상 모든 후보에서 (n/(n+1))·평균 L_i(τ) + 1/(n+1) ≤ α   (n = 보정용 문항 수)
#          => 새 문항 하나의 기대 손실 ≤ α (라벨 기준 · 문항끼리 교환가능 가정). 문장끼리는 독립이 아니라서 문항 단위
#          => 보정용(calib) 문항만으로 문턱을 정하고, check · gov 는 결과 확인에만 씀 (누출 방지, spec FR-001)
# - 실행 : .venv/bin/python -m arag_app eval jev-calib --name ar008_v4 --conformal --samples eval/calib/ar008_v4/samples.jsonl
# - 출처 : Angelopoulos et al. 2022 "Conformal Risk Control" (arXiv 2208.02814)
#          spec : specs/AR-012-conformal-selective-answer/spec.md (US1)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.conformal import run_conformal
# result = run_conformal(config, samples_path="eval/calib/ar008_v4/samples.jsonl", out_dir="eval/calib/ar008_v4")
# for row in result["tables"]["raw"]["rows"]: print(row["alpha"], row["threshold"], row["check"]["risk"])
#--------------------------------------------------------------------------------
import datetime
import json
import math
import os
import random

from arag_adapters.jev import apply_calibration_map

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
DEFAULT_ALPHAS:list = [0.05, 0.10, 0.15, 0.20]     # 목표 미지지 비율 목록 (spec FR-002 기본값)
MIN_CALIB_ITEMS = 30        # 보정용 라벨 문항이 max(이 값, ⌈1/α⌉) 미만이면 그 α 는 문턱을 내지 않음 (spec FR-005, [eval.calib].conformal_min_items)
DEFAULT_UNIT = "question"   # 교환가능 단위 — question = (set, item_id), run = (run, item_id, round) ([eval.calib].conformal_unit)
BOOT_ROUNDS = 1000          # check · gov 위험 95% 구간 — 문항 단위 부트스트랩 횟수 (plan 결정 4)
BOOT_SEED = 0               # 부트스트랩 시드 (AR-008 BOOT_SEED 와 같은 값 — 같은 입력이면 늘 같은 숫자, SC-005)
SUGGEST_ALPHA = 0.10        # suggest.toml 에 적을 행 (고객 기본 α 는 사용자 결정 — spec Clarifications)
SUGGEST_BEGIN = "# >>> AR-012 conformal 제안 (eval jev-calib --conformal 이 다시 쓰는 블록)"
SUGGEST_END = "# <<< AR-012 conformal 제안 끝"
BASIS_NAMES:dict = {"raw": "원래 확률", "cal": "보정 확률"}   # 확률 기준 표시 이름 (spec FR-004)


#==============================================================
# 1) 표본 읽기 · 문항 단위로 묶기
#==============================================================
#----------------------------------------------------------------------
# samples.jsonl 읽기 (J9 만)
# -in : path = 'eval/calib/ar008_v4/samples.jsonl'
# -out: samples:list = [{"run","item_id","set","split","judge":"J9","round","prob_raw","label"}, …]
#----------------------------------------------------------------------
def read_j9_samples(path:str)->list:
    assert os.path.isfile(path), f'samples not found:{path}'
    samples:list = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:            # 빈 줄은 건너뜀
                continue
            sample = json.loads(line)
            if sample.get("judge") != "J9":   # J9(답 문장 검증)만 대상
                continue
            samples.append(sample)
    return samples


#----------------------------------------------------------------------
# 표본 하나의 확률 (basis 에 따라 원래 확률 또는 보정 확률)
# -in : sample, basis = 'raw' | 'cal', table = 보정표 dict (cal 일 때 필수)
# -out: prob:float
#----------------------------------------------------------------------
def prob_of(sample:dict, basis:str, table:dict|None)->float:
    if basis == "raw":
        return float(sample["prob_raw"])
    # 보정 확률 — 보정표의 J9 항목으로 변환 (온도 · Platt)
    assert table is not None, f'table is empty'
    entry = table["judges"]["J9"]
    return apply_calibration_map(method=entry["method"], params=entry.get("params", {}), prob=float(sample["prob_raw"]))


#----------------------------------------------------------------------
# J9 표본을 교환가능 단위(문항)로 묶기 (plan T004)
#   unit = 'question' : 같은 (set, item_id) 가 한 문항 — 같은 질문을 여러 run(v2a · v2b · v2c)으로 돌린 답은 한 문항 안의 "답"들
#                       => 같은 질문의 반복 답은 서로 독립이 아니라서 문턱 계산 · 부트스트랩 단위는 질문 (기본)
#   unit = 'run'      : (run, item_id, round) 가 한 문항 — 반복 답을 따로 셈 (plan 원안, 표본 수가 부풀어 구간이 좁아 보임)
#   어느 쪽이든 한 문항 안의 "답"(answers) = (run, round) 별 문장 묶음 — 빈 응답률 · 손실은 답 단위로 셈
# -in : samples = read_j9_samples 결과, basis = 'raw' | 'cal', table = 보정표
# -option : unit = 'question' | 'run' (default='question')
# -out: items:list = [{"key":…, "split":"calib", "answers":[{"probs":[…], "labels":[1,0,None,…]}, …]}]
#----------------------------------------------------------------------
def group_j9_by_item(samples:list, basis:str="raw", table:dict|None=None, unit:str="question")->list:
    assert basis in ["raw", "cal"], f'basis is wrong:{basis}'
    assert unit in ["question", "run"], f'unit is wrong:{unit}'
    items_by_key:dict = {}
    order:list = []                 # 처음 나온 순서 유지 (재현성)
    for sample in samples:
        if sample.get("judge", "J9") != "J9":
            continue
        # 1) 문항 키 · 답 키
        answer_key = (sample.get("run", ""), sample["item_id"], sample.get("round", 0))
        if unit == "question":
            item_key = (sample.get("set", ""), sample["item_id"])
        else:
            item_key = answer_key
        # 2) 문항 · 답 자리 만들기
        if item_key not in items_by_key:
            items_by_key[item_key] = {"key": item_key, "split": sample["split"], "answers_by_key": {}, "answer_order": []}
            order.append(item_key)
        item = items_by_key[item_key]
        if answer_key not in item["answers_by_key"]:
            item["answers_by_key"][answer_key] = {"probs": [], "labels": []}
            item["answer_order"].append(answer_key)
        # 3) 문장 하나 넣기
        answer = item["answers_by_key"][answer_key]
        answer["probs"].append(prob_of(sample=sample, basis=basis, table=table))
        answer["labels"].append(sample["label"])

    # 4) 정리 — answers 목록으로
    items:list = []
    for item_key in order:
        raw_item = items_by_key[item_key]
        answers:list = []
        for answer_key in raw_item["answer_order"]:
            answers.append(raw_item["answers_by_key"][answer_key])
        items.append({"key": item_key, "split": raw_item["split"], "answers": answers})
    return items


#----------------------------------------------------------------------
# 답 하나가 라벨 있는 문장을 가졌는지
#----------------------------------------------------------------------
def answer_has_labeled(answer:dict)->bool:
    for label in answer["labels"]:
        if label is not None:
            return True
    return False


#----------------------------------------------------------------------
# 문항이 라벨 있는 문장을 하나라도 가졌는지 (손실 계산 대상)
#----------------------------------------------------------------------
def has_labeled(item:dict)->bool:
    for answer in item["answers"]:
        if answer_has_labeled(answer):
            return True
    return False


#----------------------------------------------------------------------
# 문항의 라벨 문장 (확률, 라벨) 쌍 목록
#----------------------------------------------------------------------
def labeled_pairs(item:dict)->list:
    pairs:list = []
    for answer in item["answers"]:
        for prob, label in zip(answer["probs"], answer["labels"]):
            if label is not None:
                pairs.append((prob, label))
    return pairs


#==============================================================
# 2) 손실 · 문턱 (CRC)
#==============================================================
#----------------------------------------------------------------------
# 답 하나의 손실 => p ≥ τ 로 통과한 라벨 문장 중 라벨 0 비율, 통과한 라벨 문장이 없으면 0
#   => 라벨 None 문장(AC 사실과 매칭 안 됨)은 손실에 안 들어감 (spec Edge Case)
# -in : answer = {"probs","labels"}, threshold = 0.62
# -out: loss:float (0~1)
#----------------------------------------------------------------------
def answer_loss(answer:dict, threshold:float)->float:
    passed_count = 0                # 통과한 라벨 문장 수
    unsupported_count = 0           # 그중 라벨 0(미지지) 수
    for prob, label in zip(answer["probs"], answer["labels"]):
        if label is None:
            continue
        if prob >= threshold:
            passed_count += 1
            if label == 0:
                unsupported_count += 1
    if passed_count == 0:
        return 0.0
    return unsupported_count / passed_count


#----------------------------------------------------------------------
# 문항 하나의 손실 L_i(τ) => 라벨 있는 답들의 손실 평균
#   => 질문 단위면 같은 질문의 반복 답 평균 — 기대값이 "새 질문에 답 하나"의 기대 손실과 같음 (보장 뜻 그대로)
# -in : item, threshold
# -out: loss:float (0~1), 라벨 답이 없으면 0
#----------------------------------------------------------------------
def item_loss(item:dict, threshold:float)->float:
    losses:list = []
    for answer in item["answers"]:
        if answer_has_labeled(answer):
            losses.append(answer_loss(answer=answer, threshold=threshold))
    if len(losses) == 0:
        return 0.0
    return sum(losses) / len(losses)


#----------------------------------------------------------------------
# CRC 보정 위험 => (n/(n+1))·평균손실 + B/(n+1), 손실 상한 B = 1
# -in : losses = [L_1, …, L_n]
# -out: adjusted:float
#----------------------------------------------------------------------
def crc_adjusted_risk(losses:list)->float:
    n = len(losses)
    assert n > 0, f'losses is empty'
    mean_loss = sum(losses) / n
    return (n / (n + 1)) * mean_loss + 1.0 / (n + 1)


#----------------------------------------------------------------------
# α 하나의 conformal 문턱 (보정용 문항만 넣을 것)
#   후보 = 보정용 라벨 문장의 고유 확률값 + "모두 거름"(무한대). 큰 쪽부터 내려오며 조건이 처음 깨지기 직전까지가 문턱
#   => 손실이 τ 에 대해 꼭 단조는 아니라서(비율이라) "τ 이상 모든 후보에서 만족"으로 단조화 — 보수적인 쪽 (plan 결정 1)
# -in : items = 보정용 문항들 (group_j9_by_item 결과 중 split=calib), alpha = 0.10
# -option : min_items = 최소 문항 수 (default=MIN_CALIB_ITEMS) — 실제 기준은 max(min_items, ⌈1/α⌉)
# -out: result:dict = {"alpha","threshold"(float|inf|None),"calib_risk","adjusted_risk","n_items","n_sentences","skipped"}
#        skipped = 문턱을 못 낼 때 사유 (그때 threshold=None)
#----------------------------------------------------------------------
def conformal_threshold(items:list, alpha:float, min_items:int=MIN_CALIB_ITEMS)->dict:
    assert 0 < alpha < 1, f'alpha is wrong:{alpha}'
    result:dict = {"alpha": alpha, "threshold": None, "calib_risk": None, "adjusted_risk": None,
                   "n_items": 0, "n_sentences": 0, "skipped": ""}

    # 1) 라벨 있는 문항만 손실 계산 대상
    labeled_items:list = []
    unique_probs:set = set()        # 후보 문턱 (라벨 문장의 고유 확률)
    n_sentences = 0
    for item in items:
        if not has_labeled(item):
            continue
        labeled_items.append(item)
        for prob, label in labeled_pairs(item):
            unique_probs.add(prob)
            n_sentences += 1
    n_items = len(labeled_items)
    result["n_items"] = n_items
    result["n_sentences"] = n_sentences

    # 2) 최소 표본 검사 (spec FR-005) — ⌈1/α⌉ 보다 적으면 "모두 거름"조차 1/(n+1) ≤ α 를 못 맞춤
    need_items = max(min_items, math.ceil(1.0 / alpha))
    if n_items < need_items:
        result["skipped"] = f'보정용 라벨 문항 {n_items} < 최소 {need_items} (max({min_items}, ⌈1/α⌉))'
        return result

    # 3) 후보 문턱 = 고유 확률값 (큰 것부터) — 맨 위는 "모두 거름"(inf)
    candidates:list = [math.inf]
    for prob in sorted(unique_probs, reverse=True):
        candidates.append(prob)

    # 4) 큰 쪽부터 내려오며 조건이 유지되는 가장 작은 후보
    chosen = None
    chosen_mean = None
    chosen_adjusted = None
    for candidate in candidates:
        losses:list = []
        for item in labeled_items:
            losses.append(item_loss(item=item, threshold=candidate))
        adjusted = crc_adjusted_risk(losses=losses)
        if adjusted > alpha:        # 처음 깨지면 멈춤 — 바로 앞 후보가 문턱
            break
        chosen = candidate
        chosen_mean = sum(losses) / len(losses)
        chosen_adjusted = adjusted

    if chosen is None:              # inf 에서도 못 맞춤 (2)에서 걸러져서 실제로는 안 옴)
        result["skipped"] = "모두 걸러도 보정 위험이 α 를 넘음"
        return result
    result["threshold"] = chosen
    result["calib_risk"] = chosen_mean
    result["adjusted_risk"] = chosen_adjusted
    return result


#----------------------------------------------------------------------
# 문장 단위 참고 문턱 => 보정용 라벨 문장을 문항 구분 없이 합쳐, 통과 문장 미지지 비율(그대로)이 α 이하인 가장 작은 τ
#   => 유한 표본 보정 · 단조화 · 교환가능성 보장 없음 — CRC 문턱이 얼마나 보수적인지 보는 참고값 (plan 결정 1 대안 a)
# -in : items = 보정용 문항들, alpha
# -out: threshold:float|None (None = 어떤 τ 에서도 α 이하가 안 됨)
#----------------------------------------------------------------------
def sentence_reference_threshold(items:list, alpha:float):
    # 1) 라벨 문장 모으기
    pairs:list = []
    for item in items:
        pairs.extend(labeled_pairs(item))
    if len(pairs) == 0:
        return None

    # 2) 후보를 작은 것부터 — 처음으로 비율 ≤ α 인 후보
    unique_probs = sorted(set(prob for prob, label in pairs))   # 고유 확률 (작은 것부터)
    for candidate in unique_probs:
        passed_count = 0
        unsupported_count = 0
        for prob, label in pairs:
            if prob >= candidate:
                passed_count += 1
                if label == 0:
                    unsupported_count += 1
        rate = unsupported_count / passed_count
        if rate <= alpha:
            return candidate
    return None


#==============================================================
# 3) 문턱 적용 결과 (check · gov)
#==============================================================
#----------------------------------------------------------------------
# 문항들에 문턱을 적용한 결과 숫자
#   risk = 문항 평균 손실(CRC 가 보장하는 값), sentence_risk = 통과 라벨 문장 합쳐 본 미지지 비율(spec 수락 2)
#   keep_rate = 라벨 무관 모든 J9 문장 중 통과 비율
#   empty_rate = 통과 문장이 0개인 답 비율(라벨 None 포함 — 운영에서 답이 통째로 지워질 몫)
# -in : items, threshold (inf = 모두 거름, -inf = 거르지 않음)
# -out: stats:dict = {"n_items","n_answers","n_sentences","n_labeled","risk","sentence_risk","keep_rate","empty_rate"}
#----------------------------------------------------------------------
def apply_stats(items:list, threshold:float)->dict:
    stats:dict = {"n_items": len(items), "n_answers": 0, "n_sentences": 0, "n_labeled": 0, "risk": None,
                  "sentence_risk": None, "keep_rate": None, "empty_rate": None}
    if len(items) == 0:
        return stats

    losses:list = []                # 라벨 문장 있는 문항의 손실
    kept_sentences = 0              # 통과 문장 수 (라벨 무관)
    passed_labeled = 0              # 통과한 라벨 문장 수
    passed_unsupported = 0          # 그중 라벨 0
    empty_answers = 0               # 통과 문장이 하나도 없는 답 수
    for item in items:
        for answer in item["answers"]:
            stats["n_answers"] += 1
            kept_in_answer = 0
            for prob, label in zip(answer["probs"], answer["labels"]):
                stats["n_sentences"] += 1
                if label is not None:
                    stats["n_labeled"] += 1
                if prob < threshold:    # 걸러짐
                    continue
                kept_in_answer += 1
                if label is not None:
                    passed_labeled += 1
                    if label == 0:
                        passed_unsupported += 1
            kept_sentences += kept_in_answer
            if kept_in_answer == 0:
                empty_answers += 1
        if has_labeled(item):
            losses.append(item_loss(item=item, threshold=threshold))

    if len(losses) > 0:
        stats["risk"] = sum(losses) / len(losses)
    if passed_labeled > 0:
        stats["sentence_risk"] = passed_unsupported / passed_labeled
    else:
        stats["sentence_risk"] = 0.0    # 통과 라벨 문장 없음 = 미지지 문장도 없음
    stats["keep_rate"] = kept_sentences / stats["n_sentences"]
    stats["empty_rate"] = empty_answers / stats["n_answers"]
    return stats


#----------------------------------------------------------------------
# 문항 단위 부트스트랩 95% 구간 (risk · sentence_risk)
#   => 질문 단위면 같은 질문의 반복 답이 함께 뽑힘 (반복 답을 따로 뽑으면 구간이 실제보다 좁아짐)
# -in : items, threshold, rounds = 1000, seed = 0
# -out: intervals:dict = {"risk":[low,high], "sentence_risk":[low,high]}
#----------------------------------------------------------------------
def bootstrap_risk(items:list, threshold:float, rounds:int=BOOT_ROUNDS, seed:int=BOOT_SEED)->dict:
    intervals:dict = {"risk": [None, None], "sentence_risk": [None, None]}
    if len(items) == 0 or rounds <= 0:
        return intervals

    # 1) 문항마다 (손실, 통과 라벨 수, 통과 미지지 수) 를 미리 계산 — 다시 뽑을 때 합만 하면 됨
    per_item:list = []
    for item in items:
        passed_labeled = 0
        passed_unsupported = 0
        for prob, label in labeled_pairs(item):
            if prob < threshold:
                continue
            passed_labeled += 1
            if label == 0:
                passed_unsupported += 1
        loss = None
        if has_labeled(item):
            loss = item_loss(item=item, threshold=threshold)
        per_item.append((loss, passed_labeled, passed_unsupported))

    # 2) 다시 뽑기
    rng = random.Random(seed)       # 고정 시드 (SC-005 재현)
    risk_values:list = []
    sentence_values:list = []
    n = len(per_item)
    for _ in range(rounds):
        loss_sum = 0.0
        loss_count = 0
        labeled_sum = 0
        unsupported_sum = 0
        for _ in range(n):
            loss, passed_labeled, passed_unsupported = per_item[rng.randrange(n)]
            if loss is not None:
                loss_sum += loss
                loss_count += 1
            labeled_sum += passed_labeled
            unsupported_sum += passed_unsupported
        if loss_count > 0:
            risk_values.append(loss_sum / loss_count)
        if labeled_sum > 0:
            sentence_values.append(unsupported_sum / labeled_sum)
        else:
            sentence_values.append(0.0)

    # 3) 2.5% · 97.5% 분위수
    intervals["risk"] = percentile_pair(values=risk_values)
    intervals["sentence_risk"] = percentile_pair(values=sentence_values)
    return intervals


#----------------------------------------------------------------------
# 값 목록의 2.5% · 97.5% 분위수 (가까운 순위 — numpy 없이)
#----------------------------------------------------------------------
def percentile_pair(values:list)->list:
    if len(values) == 0:
        return [None, None]
    ordered = sorted(values)
    last = len(ordered) - 1
    low = ordered[int(round(0.025 * last))]
    high = ordered[int(round(0.975 * last))]
    return [low, high]


#==============================================================
# 4) α별 표
#==============================================================
#----------------------------------------------------------------------
# α별 conformal 표 (한 확률 기준)
# -in : samples = J9 표본, alphas = [0.05, …], basis = 'raw' | 'cal', table = 보정표 (cal 일 때)
# -option : unit = 'question' | 'run', min_items = 최소 문항 수, rounds · seed = 부트스트랩 (default=1000 · 0)
# -out: result:dict = {"basis","unit","n_calib_items","n_calib_answers","n_calib_sentences","n_calib_unlabeled","rows":[…],"skipped":[…]}
#----------------------------------------------------------------------
def conformal_table(samples:list, alphas:list, basis:str="raw", table:dict|None=None, unit:str="question",
                    min_items:int=MIN_CALIB_ITEMS, rounds:int=BOOT_ROUNDS, seed:int=BOOT_SEED)->dict:
    assert len(alphas) > 0, f'alphas is empty'

    # 1) 문항 단위로 묶고 분할별로 나눔
    items = group_j9_by_item(samples=samples, basis=basis, table=table, unit=unit)
    items_by_split:dict = {"calib": [], "check": [], "gov": []}
    for item in items:
        if item["split"] in items_by_split:
            items_by_split[item["split"]].append(item)
    calib_items = items_by_split["calib"]

    # 2) 보정용 개수 (라벨 None 제외 수도 보고 — spec Edge Case)
    n_calib_answers = 0
    n_calib_sentences = 0
    n_calib_unlabeled = 0
    for item in calib_items:
        for answer in item["answers"]:
            n_calib_answers += 1
            for label in answer["labels"]:
                if label is None:
                    n_calib_unlabeled += 1
                else:
                    n_calib_sentences += 1
    result:dict = {"basis": basis, "unit": unit, "min_items": min_items, "n_calib_items": len(calib_items),
                   "n_calib_answers": n_calib_answers, "n_calib_sentences": n_calib_sentences,
                   "n_calib_unlabeled": n_calib_unlabeled, "rows": [], "skipped": []}

    # 3) α 마다 문턱 → check · gov 적용
    for alpha in alphas:
        found = conformal_threshold(items=calib_items, alpha=alpha, min_items=min_items)   # 보정용만 (누출 방지)
        if found["threshold"] is None:
            result["skipped"].append({"alpha": alpha, "reason": found["skipped"]})
            continue
        threshold = found["threshold"]
        row:dict = {"alpha": alpha,
                    "threshold": None if math.isinf(threshold) else threshold,
                    "all_filtered": math.isinf(threshold),            # 모든 문장을 거르는 문턱인지
                    "calib_risk": found["calib_risk"], "adjusted_risk": found["adjusted_risk"],
                    "sentence_reference": sentence_reference_threshold(items=calib_items, alpha=alpha)}
        for split_name in ["calib", "check", "gov"]:
            split_items = items_by_split[split_name]
            stats = apply_stats(items=split_items, threshold=threshold)
            if split_name != "calib":                                  # 구간은 확인용 · gov 만
                intervals = bootstrap_risk(items=split_items, threshold=threshold, rounds=rounds, seed=seed)
                stats["risk_ci"] = intervals["risk"]
                stats["sentence_risk_ci"] = intervals["sentence_risk"]
            row[split_name] = stats
        result["rows"].append(row)
    return result


#----------------------------------------------------------------------
# 문턱이 없는 상태(지금 운영 = mark, 아무것도 안 지움)의 기준 숫자 — 표 맨 위 비교 행
# -in : samples, unit
# -out: baseline:dict = {split: apply_stats(threshold=-inf)}
#----------------------------------------------------------------------
def baseline_stats(samples:list, unit:str="question")->dict:
    items = group_j9_by_item(samples=samples, basis="raw", table=None, unit=unit)
    baseline:dict = {}
    for split_name in ["calib", "check", "gov"]:
        split_items:list = []
        for item in items:
            if item["split"] == split_name:
                split_items.append(item)
        baseline[split_name] = apply_stats(items=split_items, threshold=-math.inf)
    return baseline


#==============================================================
# 5) 보정표 찾기
#==============================================================
#----------------------------------------------------------------------
# 보정 확률 기준에 쓸 보정표 찾기 => 결과 폴더 calibration.json → [jev.calibration].file 순
#   => J9 가 none 이거나 보정표 모델 이름이 [jev].model 과 다르면 쓰지 않음(사유 반환)
# -in : config, out_dir, table_path = 직접 지정 (비우면 위 순서)
# -out: (table:dict|None, path:str, reason:str)
#----------------------------------------------------------------------
def find_calibration_table(config:dict, out_dir:str, table_path:str="")->tuple:
    root = config.get("_root", os.getcwd())
    candidates:list = []
    if table_path:
        candidates.append(table_path)
    else:
        candidates.append(os.path.join(out_dir, "calibration.json"))
        config_file = config.get("jev", {}).get("calibration", {}).get("file", "")
        if config_file:
            candidates.append(config_file)

    for candidate in candidates:
        path = candidate
        if not os.path.isabs(path):
            path = os.path.join(root, path)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            table = json.load(f)
        entry = table.get("judges", {}).get("J9")
        if entry is None or entry.get("method", "none") == "none":
            return None, path, "보정표에 J9 보정이 없음(none)"
        config_model = config.get("jev", {}).get("model", "")
        table_model = table.get("model", "")
        if config_model and table_model and config_model != table_model:
            return None, path, f'보정표 모델 {table_model} ≠ [jev].model {config_model}'
        return table, path, ""
    return None, "", "보정표 없음"


#==============================================================
# 6) 보고서 · 제안
#==============================================================
#----------------------------------------------------------------------
# 숫자 칸 글
#----------------------------------------------------------------------
def fmt_num(value, digits:int=3)->str:
    if value is None:
        return "-"
    return f'{value:.{digits}f}'


#----------------------------------------------------------------------
# 구간 칸 글 [low, high]
#----------------------------------------------------------------------
def fmt_ci(pair)->str:
    if pair is None or pair[0] is None:
        return "-"
    return f'[{pair[0]:.3f}, {pair[1]:.3f}]'


#----------------------------------------------------------------------
# 문턱 칸 글 (모두 거름 표시)
#----------------------------------------------------------------------
def fmt_threshold(row:dict)->str:
    if row["all_filtered"]:
        return "∞(모두 거름)"
    return f'{row["threshold"]:.4f}'


#----------------------------------------------------------------------
# conformal.md 쓰기 (raw · cal 표, 생략 사유)
# -in : path, result = run_conformal 결과 dict
#----------------------------------------------------------------------
def write_conformal_report(path:str, result:dict):
    lines:list = [f'# J9 conformal 문턱 · 거래표 (AR-012 US1) — {datetime.date.today().isoformat()}', "",
                  f'- 표본 : {result["source"]}',
                  f'- 보정표 : {result["calibration"] or "-"} {("(" + result["calibration_note"] + ")") if result["calibration_note"] else ""}',
                  "- 방법 : 문항 단위 conformal risk control — 보정용(calib) 문항만으로 문턱, check · gov 는 확인만",
                  "- 위험(risk) = 문항 평균 [통과한 라벨 문장 중 미지지 비율] (CRC 가 ≤ α 를 보장하는 값), "
                  "문장 위험 = 통과 라벨 문장을 합쳐 본 미지지 비율",
                  "- 유지율 = 라벨 무관 모든 J9 문장 중 통과 비율, 빈 응답률 = 통과 문장이 0개인 답 비율",
                  "- 라벨 = AR-008 대리 라벨(답 문장 ↔ AC 판정 사실 2-gram 매칭) — 보장은 '라벨 기준'",
                  f'- 문항 단위 = {result["unit"]} ' + ("(같은 질문의 반복 run 답을 한 문항으로 — 손실은 답 평균)" if result["unit"] == "question"
                                                        else "(run × 문항을 따로 — 반복 답이 독립이라 가정, 구간이 좁게 나옴)"),
                  f'- 최소 보정용 문항 = max({result["min_items"]}, ⌈1/α⌉)',
                  f'- 구간 = 문항 단위 부트스트랩 {result["rounds"]}회 95%, 시드 {result["seed"]}',
                  "- 문장 참고 문턱 = 보정용 라벨 문장을 합쳐 미지지 비율 ≤ α 인 가장 작은 τ (보장 없음, 비교용)", ""]

    # 1) 지금 운영(문턱 없음) 기준
    lines.append("## 지금(거르지 않음) 기준")
    lines.append("| 분할 | 문항 | 답 | J9 문장 | 라벨 문장 | 위험 | 문장 위험 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for split_name, stats in result["baseline"].items():
        lines.append(f'| {split_name} | {stats["n_items"]} | {stats["n_answers"]} | {stats["n_sentences"]} | {stats["n_labeled"]} | '
                     f'{fmt_num(stats["risk"])} | {fmt_num(stats["sentence_risk"])} |')
    lines.append("")

    # 2) 확률 기준별 표
    for basis, table in result["tables"].items():
        lines.append(f'## {BASIS_NAMES[basis]} 기준 ({basis})')
        lines.append(f'- 보정용 문항 {table["n_calib_items"]} · 답 {table["n_calib_answers"]} · 라벨 문장 {table["n_calib_sentences"]} '
                     f'(라벨 없음 {table["n_calib_unlabeled"]} 제외)')
        lines.append("")
        lines.append("| α | 문턱 | 문장 참고 문턱 | calib 위험 | check 위험 [95%] | check 문장 위험 [95%] | check 유지율 | check 빈 응답 | "
                     "gov 위험 [95%] | gov 문장 위험 [95%] | gov 유지율 | gov 빈 응답 |")
        lines.append("|---:|---:|---:|---:|---|---|---:|---:|---|---|---:|---:|")
        for row in table["rows"]:
            check = row["check"]
            gov = row["gov"]
            lines.append(f'| {row["alpha"]:.2f} | {fmt_threshold(row)} | {fmt_num(row["sentence_reference"], 4)} | '
                         f'{fmt_num(row["calib_risk"])} | '
                         f'{fmt_num(check["risk"])} {fmt_ci(check.get("risk_ci"))} | '
                         f'{fmt_num(check["sentence_risk"])} {fmt_ci(check.get("sentence_risk_ci"))} | '
                         f'{fmt_num(check["keep_rate"])} | {fmt_num(check["empty_rate"])} | '
                         f'{fmt_num(gov["risk"])} {fmt_ci(gov.get("risk_ci"))} | '
                         f'{fmt_num(gov["sentence_risk"])} {fmt_ci(gov.get("sentence_risk_ci"))} | '
                         f'{fmt_num(gov["keep_rate"])} | {fmt_num(gov["empty_rate"])} |')
        for skipped in table["skipped"]:
            lines.append(f'- α={skipped["alpha"]:.2f} 생략 : {skipped["reason"]}')
        lines.append("")
    for basis, reason in result["missing_basis"].items():
        lines.append(f'## {BASIS_NAMES[basis]} 기준 ({basis}) — 생략')
        lines.append(f'- 사유 : {reason}')
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


#----------------------------------------------------------------------
# suggest.toml 끝에 [verify.conformal] 제안 블록 쓰기 (spec FR-006)
#   => AR-008 이 쓴 내용은 그대로 두고, 이전 AR-012 블록(표시 줄 사이)만 바꿈 — 여러 번 돌려도 블록 하나
#   => 설정을 바꾸지 않음. 적용(P2)은 보정 확률 기준만 허용(보정 끔이면 쓰면 안 됨)
# -in : path = eval/calib/<이름>/suggest.toml, result
#----------------------------------------------------------------------
def write_conformal_suggest(path:str, result:dict):
    # 1) 제안할 행 고르기 — 보정 기준이 있으면 cal, 없으면 raw (raw 는 P2 에 쓸 수 없다고 적음)
    basis = "cal"
    if "cal" not in result["tables"]:
        basis = "raw"
    chosen = None
    for row in result["tables"][basis]["rows"]:
        if abs(row["alpha"] - SUGGEST_ALPHA) < 1e-9:
            chosen = row
    block:list = [SUGGEST_BEGIN,
                  "# AR-012 conformal 문턱 제안 — 보정용(calib) 문항만으로 정함. config 는 바꾸지 않았음",
                  "# 적용(US2)은 [jev.calibration].enabled = true 와 문턱 재확정(AR-008 SC-003) 릴리스 뒤에만 — 지금은 참고값",
                  "[verify.conformal]"]
    if chosen is None:
        block.append(f'# α={SUGGEST_ALPHA} 행 없음 (생략됨 — conformal.md 사유 참고)')
    else:
        threshold_text = "nan" if chosen["all_filtered"] else f'{chosen["threshold"]:.4f}'
        block.append(f'alpha = {SUGGEST_ALPHA}')
        block.append(f'threshold = {threshold_text}        # {BASIS_NAMES[basis]} 기준 J9 문턱')
        block.append(f'basis = "{basis}"')
        block.append(f'# check 위험 {fmt_num(chosen["check"]["risk"])} {fmt_ci(chosen["check"].get("risk_ci"))} · '
                     f'유지율 {fmt_num(chosen["check"]["keep_rate"])} · 빈 응답 {fmt_num(chosen["check"]["empty_rate"])}')
        block.append(f'# gov 위험 {fmt_num(chosen["gov"]["risk"])} {fmt_ci(chosen["gov"].get("risk_ci"))} · '
                     f'유지율 {fmt_num(chosen["gov"]["keep_rate"])} · 빈 응답 {fmt_num(chosen["gov"]["empty_rate"])}')
        if basis == "raw":
            block.append("# 주의 : 원래 확률 기준 — US2 적용에는 쓸 수 없음(보정 확률 기준만 허용)")
    block.append(SUGGEST_END)

    # 2) 기존 파일에서 이전 AR-012 블록만 빼고 다시 붙임
    kept_lines:list = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            old_lines = f.read().split("\n")
        inside_block = False
        for line in old_lines:
            if line == SUGGEST_BEGIN:
                inside_block = True
                continue
            if line == SUGGEST_END:
                inside_block = False
                continue
            if not inside_block:
                kept_lines.append(line)
    while len(kept_lines) > 0 and kept_lines[-1] == "":     # 끝 빈 줄 정리
        kept_lines.pop()
    if len(kept_lines) > 0:
        kept_lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(kept_lines + block) + "\n")


#==============================================================
# 7) 명령 — eval jev-calib --conformal
#==============================================================
#----------------------------------------------------------------------
# 표본 파일로 α별 conformal 표 만들기 (평가 run 다시 돌리지 않음 — SC-001)
# -in : config, samples_path = 'eval/calib/ar008_v4/samples.jsonl', out_dir = 'eval/calib/ar008_v4'
# -option : alphas = [0.05, 0.1, 0.15, 0.2] (default=[eval.calib].alphas → DEFAULT_ALPHAS)
# -option : table_path = 보정표 경로 (default= out_dir/calibration.json → [jev.calibration].file)
# -option : rounds · seed = 부트스트랩 (default=1000 · 0)
# -option : unit = 'question' | 'run' (default=[eval.calib].conformal_unit → 'question')
# -option : min_items = 최소 보정용 문항 수 (default=[eval.calib].conformal_min_items → 30, 0 이면 설정값)
# -out: result:dict = {"source","calibration","tables":{"raw":…,"cal":…},"missing_basis","baseline","exit_code"}
#----------------------------------------------------------------------
def run_conformal(config:dict, samples_path:str, out_dir:str, alphas:list|None=None, table_path:str="",
                  rounds:int=BOOT_ROUNDS, seed:int=BOOT_SEED, unit:str="", min_items:int=0)->dict:
    assert samples_path, f'samples_path is empty'
    assert out_dir, f'out_dir is empty'
    root = config.get("_root", os.getcwd())
    if not os.path.isabs(samples_path):
        samples_path = os.path.join(root, samples_path)
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(root, out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # 1) α 목록 — 인자 → [eval.calib].alphas → 기본값
    if not alphas:
        alphas = config.get("eval", {}).get("calib", {}).get("alphas", DEFAULT_ALPHAS)
    alphas = sorted(float(alpha) for alpha in alphas)     # 작은 α 부터 (표 순서)
    calib_config = config.get("eval", {}).get("calib", {})
    if not unit:
        unit = calib_config.get("conformal_unit", DEFAULT_UNIT)
    if min_items <= 0:
        min_items = int(calib_config.get("conformal_min_items", MIN_CALIB_ITEMS))

    result:dict = {"source": samples_path, "calibration": "", "calibration_note": "", "alphas": alphas,
                   "rounds": rounds, "seed": seed, "unit": unit, "min_items": min_items, "tables": {}, "missing_basis": {}, "baseline": {}, "exit_code": 0}

    # 2) 표본 — 파일이 없으면 오류 코드 2 (traceback 대신 사유 한 줄)
    if not os.path.isfile(samples_path):
        print(f'[error]conformal=>표본 파일 없음:{samples_path} — 먼저 eval jev-calib --name RUN… 으로 표본을 모을 것')
        result["exit_code"] = 2
        return result
    samples = read_j9_samples(path=samples_path)
    if len(samples) == 0:
        print(f'[error]conformal=>J9 표본 없음:{samples_path}')
        result["exit_code"] = 2
        return result
    result["baseline"] = baseline_stats(samples=samples, unit=unit)

    # 3) 원래 확률 기준 (늘)
    result["tables"]["raw"] = conformal_table(samples=samples, alphas=alphas, basis="raw", unit=unit,
                                              min_items=min_items, rounds=rounds, seed=seed)

    # 4) 보정 확률 기준 (보정표 있을 때만 — spec 수락 3)
    table, found_path, reason = find_calibration_table(config=config, out_dir=out_dir, table_path=table_path)
    result["calibration"] = found_path
    if table is None:
        result["missing_basis"]["cal"] = reason
        result["calibration_note"] = reason
        print(f'[warn]conformal=>보정 확률 기준 생략 — {reason}')
    else:
        result["tables"]["cal"] = conformal_table(samples=samples, alphas=alphas, basis="cal", table=table,
                                                  unit=unit, min_items=min_items, rounds=rounds, seed=seed)

    # 5) 저장 — conformal.json · conformal.md · suggest.toml 블록
    with open(os.path.join(out_dir, "conformal.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    write_conformal_report(path=os.path.join(out_dir, "conformal.md"), result=result)
    write_conformal_suggest(path=os.path.join(out_dir, "suggest.toml"), result=result)
    print(f'*conformal 표:{os.path.join(out_dir, "conformal.md")}')

    # 6) 화면 요약 (α 마다 한 줄)
    print("=" * 80)
    for basis, basis_table in result["tables"].items():
        for row in basis_table["rows"]:
            check = row["check"]
            gov = row["gov"]
            print(f'{basis:3s} α={row["alpha"]:.2f} 문턱={fmt_threshold(row)} '
                  f'check 위험={fmt_num(check["risk"])}{fmt_ci(check.get("risk_ci"))} 유지={fmt_num(check["keep_rate"])} '
                  f'빈={fmt_num(check["empty_rate"])} | gov 위험={fmt_num(gov["risk"])} 유지={fmt_num(gov["keep_rate"])} '
                  f'빈={fmt_num(gov["empty_rate"])}')
        for skipped in basis_table["skipped"]:
            print(f'{basis:3s} α={skipped["alpha"]:.2f} 생략 — {skipped["reason"]}')
    return result
