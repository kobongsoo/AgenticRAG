#----------------------------------------------------------------------
# AR-008 Jev 확률 보정 — 판정별 성적표 · 보정표 · 정책 문턱 제안 · 분포 감시
# - 입력 : 평가 결과(eval/runs/<이름>.jsonl) + obs spans(run_id 로 연결) + AC 판정(eval/runs/<이름>.ac.json · eval/ac/verdicts_*)
# - 출력 : eval/calib/<이름>/ — report.md · metrics.json · samples.jsonl · reliability_<판정>.png
#          (--fit) calibration.json · suggest.toml
# - 원칙 : 문턱을 모델마다 다시 고르지 않고 "확률 자체"를 판정별로 보정한다 (온도 스케일링 · Platt, 숫자 1~2개)
#          보정표 맞춤 · 문턱 그리드는 보정용 30% 문항에서만, 효과 확인은 확인용 70% 와 gov 에서만 (spec FR-004)
# - 설치 : uv pip install -e "packages/arag_app[calib]"   (numpy · scipy · scikit-learn · matplotlib)
# - 실행 : .venv/bin/python -m arag_app eval jev-calib --name RUN1,RUN2[,GOVRUN] [--fit]
#          .venv/bin/python -m arag_app eval jev-drift --name drift_1216 --days 7
#          [bong][2026-12-18] AR-016 문서군(평가셋)별 보정표 : ... eval jev-calib --name RUN1,GOVRUN --group-by set --fit
#                             (이미 모은 표본만으로 : --samples eval/calib/ar008_v4/samples.jsonl --group-by set --fit --out ar016_group)
# - 출처 : Guo et al. 2017 "On Calibration of Modern Neural Networks" (온도 스케일링 · ECE)
#          Platt 1999 "Probabilistic Outputs for Support Vector Machines" (Platt 스케일링)
#          PSI(Population Stability Index) — 분포 변화 지표 (0.1 주의 · 0.2 경보 관례)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.calibrate import run_jev_calib, run_jev_drift
# result = run_jev_calib(config, names=["scout08bq4_r2_v2a", "scout08bq4_r2_gov"], fit=True)
# drift = run_jev_drift(config, name="drift_1216", days=7)
#--------------------------------------------------------------------------------
import datetime
import hashlib
import json
import math
import os
import random
import re

import numpy as np          # pip install numpy
from pymongo import MongoClient

from arag_adapters.jev import apply_calibration_map, question_fingerprint
from arag_core.textutil import normalize_for_match

from .evaluate import items_for_rows, read_jsonl
from .jev_judges import judge_questions

__all__ = ["expected_calibration_error", "brier_score", "auroc", "reliability_bins",
           "fit_temperature", "fit_platt", "bootstrap_intervals", "fit_judge_calibration", "split_of", "label_j9_sentence",
           "extract_span_records", "collect_samples", "metrics_rows", "suggest_thresholds",
           "population_stability_index", "drift_level", "run_jev_calib", "run_jev_drift",
           "group_split_of", "run_group_calibration", "run_group_calibration_from_file"]   # [bong][2026-12-18] AR-016

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
N_BINS = 10                 # ECE · 신뢰도 도표 · 분포 감시 구간 수 (등간격 10구간 — plan 결정 1)
LABELED_JUDGES = ["J2", "J6", "J7", "J9"]       # 평가셋 정답으로 라벨을 만들 수 있는 판정 (spec FR-002)
# [bong][2026-12-17] AR-011 J9C(모순인가) — 라벨은 모순 라벨 파일(eval/polarity/labels.jsonl)에서만 (평가 run 의 J9C 는 분포만)
LABELED_JUDGES.append("J9C")
J9C_PRECISION_MIN = 0.90    # [bong][2026-12-17] AR-011 J9C 문턱 목표 : "모순" 판정 정밀도 ≥ 0.90 에서 재현율 최대 (spec US3-1)
MIN_FIT_SAMPLES = 30        # 판정 하나를 보정 · 문턱 제안하려면 보정용 표본이 이만큼은 있어야 함 (spec US3-2)
MIN_CLASS_SAMPLES = 5       # 보정용에 맞음(1) · 틀림(0) 이 각각 이만큼은 있어야 맞춤이 의미 있음
PLATT_MIN_SAMPLES = 300     # 이 이상이면 Platt(계수 2개)도 맞춰 보고 더 나은 쪽 (plan 결정 4), 아니면 온도(계수 1개)만
BOOT_ROUNDS = 200           # 부트스트랩 횟수 (문항 단위로 다시 뽑아 보정을 다시 맞춤)
BOOT_SEED = 0               # 부트스트랩 시드 (늘 같은 결과 — SC-005 재현)
STABILITY_QUANTILES = [10, 30, 50, 70, 90]      # 보정 결과가 흔들리는지 볼 지점 = 보정용 원래 확률의 분위수 (표본이 있는 곳에서만 봄)
MAX_STABILITY_WIDTH = 0.50  # 위 지점들의 보정 확률 95% 구간 폭이 이보다 넓으면 "흔들림" → 보정 안 함 (spec Edge Case)
# => 그리고 "원래 확률이 95% 구간 밖"인 지점이 하나도 없으면(보정이 우연 수준) 보정 안 함 — fit_judge_calibration
J6_AC_MIN = 0.7             # J6 라벨 : 문항 AC 가 이 이상이고 정답 문서가 근거에 있으면 "충분"(1) (spec FR-002, 대리 라벨)
J9_MATCH_MIN = 0.35         # J9 라벨 : 답 문장과 AC 판정 사실(statement)의 글자 2-gram 겹침(Dice)이 이 이상이면 같은 사실로 봄
J9_LENGTH_EDGES = [40, 100] # J9 조각 : 답 문장 길이 구간 (<40 · 40~100 · ≥100 자)
GRID_STEP = 0.05            # 문턱 그리드 간격 (spec FR-007)
J9_PRECISION_MIN = 0.95     # J9 문턱 목표 : "뒷받침 안 됨" 판정의 정밀도 ≥ 0.95 에서 재현율 최대 (오탐 삭제 위험 — plan 결정 3)
DRIFT_MIN_SAMPLES = 200     # 분포 감시 : 판정 표본이 이보다 적으면 판단하지 않음 (spec US4-2)
PSI_WARN = 0.1              # PSI 이 이상 = 주의
PSI_ALERT = 0.2             # PSI 이 이상 = 경보 (재보정 검토)
PSI_EPS = 1e-4              # 빈 구간 0 나눗셈 · log(0) 방지용 아주 작은 비율

# [eval.calib] 기본값 — 설정 절이 없어도 그대로 돈다
CALIB_DEFAULTS:dict = {
    "out_dir": "eval/calib",                # 결과 폴더 (git 제외)
    "split_file": "eval/runs/split.json",   # 보정용 30% · 측정용 70% 문항 분할 (12-01 max_evidence · j2_question 보정 때 쓴 것 그대로)
    "split_seed": 7,                        # 분할 파일에 없는 문항(다른 평가셋)을 나눌 고정 시드
    "calib_ratio": 0.3,                     # 시드로 나눌 때 보정용 비율
    "doc_dbs": ["agentic_rag_gov07"],       # 청크 글을 찾을 추가 색인 DB (gov 평가는 회사 + 정부 문서 DB 에서 돌았음)
    "j7_testset": "",                       # J7 라벨 시험지 (Claude 판정 gold, 예: ../Scout/work/jev/j7_testset.jsonl) — 비우면 J7 은 라벨 없음
    "min_group_n": 30,                      # [bong][2026-12-18] AR-016 --group-by : 그룹의 라벨 문항이 이보다 적으면 맞추지 않고 경고 (AR-012 보정용 최소 30 과 같은 기준)
}

# 판정 → (설정 절, 키, 의미) — 문턱 제안 때 현재 값 표시 · suggest.toml 에 씀
THRESHOLD_KEYS:dict = {
    "J2": ("analyze", "drop", "J2 미만 청크는 버림"),
    "J6": ("jev.thresholds", "sufficient", "J6 이상이면 근거 충분"),
    "J7": ("jev.thresholds", "missing", "J7 미만이면 진짜 빠짐"),
    "J9": ("jev.thresholds", "verify", "J9 미만이면 뒷받침 안 됨"),
    "J9C": ("verify", "contradict_threshold", "J9C 이상이면 근거와 모순 (AR-011, 걸린 문장에만)"),   # [bong][2026-12-17] AR-011
}

# 라벨 정의 (보고서에 그대로 적음 — 대리 라벨 · 표본 편향 한계 명시)
LABEL_NOTES:dict = {
    "J2": "검색된 청크 글에 평가셋 정답 인용문(evidence.quote)이 들어 있으면 1, 아니면 0 (정답 문서의 다른 절은 0) — "
          "검색에 걸린 청크만 표본이라 검색에서 빠진 정답 청크는 없음(표본 선택 편향: 재현율이 실제보다 좋아 보임)",
    "J6": f"마지막 Reason 라운드의 J6 확률 · 문항 AC ≥ {J6_AC_MIN} 이고 정답 문서가 최종 근거에 있으면 1, 답 없음 문항은 0 "
          "(대리 라벨 — AC 판정이 없는 문항은 뺌)",
    "J7": "J7 시험지(Claude 가 근거를 읽고 항목 확인 여부 gold 를 붙임)만 라벨 있음 — 평가 run 의 J7(missing_checks)은 라벨 없음(분포만)",
    "J9": f"답 문장과 AC 판정 사실의 글자 2-gram 겹침 ≥ {J9_MATCH_MIN} : 틀린 사실(fp)과 겹치면 0, 맞은 사실(tp)과만 겹치면 1, "
          "어느 사실과도 안 겹치면 뺌 (대리 라벨 — '정답 사실과 일치'로 봄)",
    # [bong][2026-12-17] AR-011
    "J9C": "모순 라벨 파일(eval/polarity/labels.jsonl)의 label 이 contradict 면 1, unsupported · supported 면 0 — "
           "변조 문장(perturb: 숫자 · 부정어 바꿈, 다른 문항 문장 붙이기)과 Claude 수작업 라벨(manual)을 섞음, 평가 run 의 J9C 는 라벨 없음",
}

MARKDOWN_NOISE_PATTERN = re.compile(r'\[E\d+\]|[*#>|`_\-\s]')    # J9 문장 비교 때 지울 인용 표시 · 마크다운 · 공백


#==============================================================
# 1) 지표 — ECE · Brier · AUROC · 신뢰도 구간
#==============================================================
#----------------------------------------------------------------------
# 확률 하나가 들어갈 구간 번호 => [0,0.1) → 0, …, [0.9,1.0] → 9
# -in : prob = 0.73, n_bins = 10
# -out: bin_index:int
#----------------------------------------------------------------------
def bin_index_of(prob:float, n_bins:int=N_BINS)->int:
    index = int(prob * n_bins)
    if index >= n_bins:             # 1.0 은 마지막 구간에
        index = n_bins - 1
    if index < 0:
        index = 0
    return index


#----------------------------------------------------------------------
# 신뢰도 구간 => 구간마다 표본 수 · 평균 확률(conf) · 실제 맞은 비율(acc)
# -in : probs = [0.9, 0.2, …], labels = [1, 0, …]
# -out: bins:list = [{"lo":0.0,"hi":0.1,"n":12,"conf":0.05,"acc":0.08}, …] (표본 없는 구간은 n=0, conf · acc None)
#----------------------------------------------------------------------
def reliability_bins(probs:list, labels:list, n_bins:int=N_BINS)->list:
    assert len(probs) == len(labels), f'probs and labels length differ'
    sums_prob = [0.0] * n_bins
    sums_label = [0.0] * n_bins
    counts = [0] * n_bins
    for prob, label in zip(probs, labels):
        index = bin_index_of(prob=prob, n_bins=n_bins)
        sums_prob[index] += prob
        sums_label[index] += label
        counts[index] += 1

    bins:list = []
    for index in range(n_bins):
        one_bin = {"lo": index / n_bins, "hi": (index + 1) / n_bins, "n": counts[index], "conf": None, "acc": None}
        if counts[index] > 0:
            one_bin["conf"] = sums_prob[index] / counts[index]
            one_bin["acc"] = sums_label[index] / counts[index]
        bins.append(one_bin)
    return bins


#----------------------------------------------------------------------
# ECE (Expected Calibration Error) => Σ (구간 표본 비율 × |구간 평균 확률 − 실제 맞은 비율|)
#   => 0 이면 "0.7 이라고 한 것이 실제로 70% 맞음". 작을수록 잘 보정됨
# -in : probs, labels
# -out: ece:float|None (표본 없으면 None)
#----------------------------------------------------------------------
def expected_calibration_error(probs:list, labels:list, n_bins:int=N_BINS):
    total = len(probs)
    if total == 0:
        return None
    ece = 0.0
    for one_bin in reliability_bins(probs=probs, labels=labels, n_bins=n_bins):
        if one_bin["n"] == 0:
            continue
        weight = one_bin["n"] / total
        ece += weight * abs(one_bin["conf"] - one_bin["acc"])
    return ece


#----------------------------------------------------------------------
# Brier 점수 => 평균 (확률 − 라벨)² — 보정 · 변별력을 함께 봄, 작을수록 좋음
# -in : probs, labels
# -out: brier:float|None
#----------------------------------------------------------------------
def brier_score(probs:list, labels:list):
    if len(probs) == 0:
        return None
    total = 0.0
    for prob, label in zip(probs, labels):
        total += (prob - label) ** 2
    return total / len(probs)


#----------------------------------------------------------------------
# AUROC => 맞음(1) 하나와 틀림(0) 하나를 뽑았을 때 맞음 쪽 확률이 더 클 확률 (순위 합 방식, 같은 값은 평균 순위)
#   => 확률의 "순서"만 보므로 단조 변환(보정) 전후가 같다 (spec US2-4)
# -in : probs, labels
# -out: auc:float|None (한쪽 라벨만 있으면 None)
#----------------------------------------------------------------------
def auroc(probs:list, labels:list):
    positive_count = sum(1 for label in labels if label == 1)
    negative_count = len(labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        return None

    # 1) 확률 오름차순 순위 (같은 확률은 평균 순위)
    order = sorted(range(len(probs)), key=lambda index: probs[index])
    ranks = [0.0] * len(probs)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and probs[order[end + 1]] == probs[order[position]]:
            end += 1
        average_rank = (position + end) / 2.0 + 1.0       # 1부터 세는 순위
        for tie_position in range(position, end + 1):
            ranks[order[tie_position]] = average_rank
        position = end + 1

    # 2) Mann-Whitney U → AUC
    positive_rank_sum = 0.0
    for index, label in enumerate(labels):
        if label == 1:
            positive_rank_sum += ranks[index]
    u_value = positive_rank_sum - positive_count * (positive_count + 1) / 2.0
    return u_value / (positive_count * negative_count)


#==============================================================
# 2) 보정 맞춤 — 온도 스케일링 · Platt · 부트스트랩 안정성
#==============================================================
#----------------------------------------------------------------------
# 확률 → logit 배열 (0 · 1 은 안쪽으로 자름)
# -in : probs = [0.9, 0.2]
# -out: logits:np.ndarray
#----------------------------------------------------------------------
def to_logits(probs:list)->np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


#----------------------------------------------------------------------
# 온도 스케일링 맞춤 => sigmoid(logit(p)/T) 의 음의 로그우도(NLL)를 최소로 하는 T
#   => T > 1 이면 확률을 0.5 쪽으로 누그러뜨림(과신 교정), T < 1 이면 양 끝으로 벌림(과소신 교정)
# -in : probs, labels
# -out: params:dict = {"T": 1.6}
#----------------------------------------------------------------------
def fit_temperature(probs:list, labels:list)->dict:
    from scipy.optimize import minimize_scalar      # pip install scipy (평가 때만 필요)
    assert len(probs) > 0, f'probs is empty'
    logits = to_logits(probs)
    targets = np.asarray(labels, dtype=float)

    # NLL(T) — log T 로 찾아야 0 근처 · 큰 값 모두 고르게 탐색됨
    def negative_log_likelihood(log_temperature:float)->float:
        scaled = logits / math.exp(log_temperature)
        # log(1+exp(x)) 를 넘침 없이 : np.logaddexp(0, x)
        loss = np.logaddexp(0.0, scaled) - targets * scaled
        return float(np.mean(loss))

    result = minimize_scalar(negative_log_likelihood, bounds=(math.log(0.05), math.log(20.0)), method="bounded")
    return {"T": round(math.exp(result.x), 6)}


#----------------------------------------------------------------------
# Platt 스케일링 맞춤 => sigmoid(a·logit(p) + b) — 한쪽으로 치우친 확률(예: 늘 낮게)을 b 로 밀어 줌
# -in : probs, labels
# -out: params:dict = {"a": 0.8, "b": -0.3}
#----------------------------------------------------------------------
def fit_platt(probs:list, labels:list)->dict:
    from scipy.optimize import minimize             # pip install scipy
    assert len(probs) > 0, f'probs is empty'
    logits = to_logits(probs)
    targets = np.asarray(labels, dtype=float)

    # NLL(a, b) — 규제 없는 로지스틱 회귀와 같음 (계수 2개라 과적합 걱정 적음)
    #   => sklearn LogisticRegression 대신 직접 푸는 이유 : 판(1.10)마다 규제 인자(C → alpha) 이름이 바뀌어 경고 · 동작 차이가 생김
    def negative_log_likelihood_ab(params:np.ndarray)->float:
        scaled = params[0] * logits + params[1]
        loss = np.logaddexp(0.0, scaled) - targets * scaled
        return float(np.mean(loss))

    result = minimize(negative_log_likelihood_ab, x0=np.asarray([1.0, 0.0]), method="BFGS")
    return {"a": round(float(result.x[0]), 6), "b": round(float(result.x[1]), 6)}


#----------------------------------------------------------------------
# 방식 이름으로 맞춤
# -in : method = 'temperature' | 'platt', probs, labels
# -out: params:dict
#----------------------------------------------------------------------
def fit_method(method:str, probs:list, labels:list)->dict:
    if method == "temperature":
        return fit_temperature(probs=probs, labels=labels)
    if method == "platt":
        return fit_platt(probs=probs, labels=labels)
    raise ValueError(f'모르는 보정 방식:{method}')


#----------------------------------------------------------------------
# 확률 목록에 보정 적용
# -in : method, params, probs
# -out: probs_cal:list
#----------------------------------------------------------------------
def apply_map_list(method:str, params:dict, probs:list)->list:
    probs_cal:list = []
    for prob in probs:
        probs_cal.append(apply_calibration_map(method=method, params=params, prob=prob))
    return probs_cal


#----------------------------------------------------------------------
# 음의 로그우도 (방식 고를 때 비교용)
# -in : probs, labels
# -out: nll:float
#----------------------------------------------------------------------
def negative_log_likelihood(probs:list, labels:list)->float:
    clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    targets = np.asarray(labels, dtype=float)
    losses = -(targets * np.log(clipped) + (1.0 - targets) * np.log(1.0 - clipped))
    return float(np.mean(losses))


#----------------------------------------------------------------------
# 부트스트랩 안정성 => 문항 단위로 다시 뽑아(같은 문항의 청크 · 라운드 · 반복 run 은 함께) 보정을 다시 맞추고,
#   보정용 원래 확률의 분위수(10 · 30 · 50 · 70 · 90%) 지점마다 보정 확률의 95% 구간을 잼
#   => 표본이 거의 없는 양 끝(예: 0.95)까지 보면 늘 넓게 나와 쓸 만한 보정도 버리게 되어, 표본이 있는 곳만 본다
# -in : samples = [{"item_id","prob_raw","label"}, …], method
# -out: points:list = [{"p": 원래 확률, "low": 2.5%, "high": 97.5%}, …] (다시 뽑기가 거의 다 한쪽 라벨이면 빈 목록)
#----------------------------------------------------------------------
def bootstrap_intervals(samples:list, method:str, rounds:int=BOOT_ROUNDS, seed:int=BOOT_SEED)->list:
    # 1) 문항별로 묶기
    samples_by_item:dict = {}
    for sample in samples:
        samples_by_item.setdefault(sample["item_id"], []).append(sample)
    item_ids = sorted(samples_by_item.keys())

    # 2) 볼 지점 = 보정용 원래 확률의 분위수
    all_probs = [sample["prob_raw"] for sample in samples]
    check_points:list = []
    for quantile_value in STABILITY_QUANTILES:
        check_points.append(float(np.percentile(all_probs, quantile_value)))

    # 3) 다시 뽑아 맞추기
    generator = random.Random(seed)
    grid_values:list = []                 # 회차마다 [지점별 보정 확률]
    for _ in range(rounds):
        probs:list = []
        labels:list = []
        for _pick in item_ids:
            picked_item = generator.choice(item_ids)
            for sample in samples_by_item[picked_item]:
                probs.append(sample["prob_raw"])
                labels.append(sample["label"])
        has_both_labels = 0 < sum(labels) < len(labels)
        if not has_both_labels:
            continue
        params = fit_method(method=method, probs=probs, labels=labels)
        grid_values.append(apply_map_list(method=method, params=params, probs=check_points))

    # 4) 지점별 2.5% ~ 97.5%
    points:list = []
    if len(grid_values) < 10:
        return points
    matrix = np.asarray(grid_values)
    for column, check_point in enumerate(check_points):
        points.append({"p": round(check_point, 4),
                       "low": round(float(np.percentile(matrix[:, column], 2.5)), 4),
                       "high": round(float(np.percentile(matrix[:, column], 97.5)), 4)})
    return points


#----------------------------------------------------------------------
# 판정 하나 보정 맞춤 (보정용 30% 에서만)
#   1) 표본 부족 → none
#   2) 온도(계수 1개), 표본 ≥ PLATT_MIN_SAMPLES 면 Platt 도 맞춰 NLL 이 낮은 쪽
#   3) Platt 기울기 a ≤ 0 이면(순서가 뒤집힘) 온도로
#   4) 부트스트랩 폭 > MAX_STABILITY_WIDTH 면 none (흔들림), 원래 확률이 모든 지점에서 95% 구간 안이면 none (우연 수준)
#   5) 보정용 ECE 가 줄지 않으면 none
# -in : calib_samples = 보정용 라벨 표본 [{"item_id","prob_raw","label"}, …]
# -out: entry:dict = {"method","params","n","ece_before","ece_after","stability_width","significant_points","bootstrap","reason"}
#----------------------------------------------------------------------
def fit_judge_calibration(calib_samples:list)->dict:
    probs = [sample["prob_raw"] for sample in calib_samples]       # 보정용 원래 확률
    labels = [sample["label"] for sample in calib_samples]          # 보정용 라벨
    positive_count = sum(labels)
    negative_count = len(labels) - positive_count
    entry:dict = {"method": "none", "params": {}, "n": len(calib_samples),
                  "ece_before": expected_calibration_error(probs, labels), "ece_after": None,
                  "stability_width": None, "significant_points": None, "bootstrap": [], "reason": ""}

    # 1) 표본 부족
    is_enough = (len(calib_samples) >= MIN_FIT_SAMPLES and positive_count >= MIN_CLASS_SAMPLES
                 and negative_count >= MIN_CLASS_SAMPLES)
    if not is_enough:
        entry["reason"] = f'표본 부족 (n={len(calib_samples)}, 1={positive_count}, 0={negative_count})'
        return entry

    # 2) 방식 고르기
    method = "temperature"
    params = fit_temperature(probs=probs, labels=labels)
    if len(calib_samples) >= PLATT_MIN_SAMPLES:
        platt_params = fit_platt(probs=probs, labels=labels)
        # 3) 기울기가 양수일 때만 (음수면 확률 순서가 뒤집혀 AUROC 가 바뀜)
        if platt_params["a"] > 0:
            nll_temperature = negative_log_likelihood(apply_map_list("temperature", params, probs), labels)
            nll_platt = negative_log_likelihood(apply_map_list("platt", platt_params, probs), labels)
            if nll_platt < nll_temperature:
                method = "platt"
                params = platt_params

    # 4) 부트스트랩 — 흔들림(구간이 너무 넓음) · 의미 없음(원래 확률이 모든 지점에서 구간 안)이면 보정 안 함
    points = bootstrap_intervals(samples=calib_samples, method=method)
    entry["bootstrap"] = points
    if len(points) == 0:
        entry["reason"] = "보정이 흔들림 (부트스트랩 표본이 거의 한쪽 라벨)"
        return entry
    width = 0.0
    significant_count = 0             # 원래 확률이 95% 구간 밖인 지점 수 (= 보정이 우연이 아님)
    for point in points:
        width = max(width, point["high"] - point["low"])
        if point["p"] < point["low"] or point["p"] > point["high"]:
            significant_count += 1
    entry["stability_width"] = round(width, 4)
    entry["significant_points"] = significant_count
    if width > MAX_STABILITY_WIDTH:
        entry["reason"] = f'보정이 흔들림 (부트스트랩 95% 구간 폭 {width:.2f} > {MAX_STABILITY_WIDTH})'
        return entry
    if significant_count == 0:
        entry["reason"] = f'보정이 우연 수준 (분위수 {len(points)}지점 모두 원래 확률이 95% 구간 안)'
        return entry

    # 5) 보정용 ECE 비교
    ece_after = expected_calibration_error(apply_map_list(method, params, probs), labels)
    entry["ece_after"] = ece_after
    if ece_after >= entry["ece_before"]:
        entry["reason"] = f'보정용 ECE 개선 없음 ({entry["ece_before"]:.4f} → {ece_after:.4f})'
        return entry

    entry["method"] = method
    entry["params"] = params
    entry["reason"] = "ok"
    return entry


#==============================================================
# 3) 문항 분할 — 보정용 30% / 확인용 70% / gov
#==============================================================
#----------------------------------------------------------------------
# 분할 파일 읽기 (12-01 보정 때 쓴 eval/runs/split.json — v2 문항 id 30 · 70)
# -in : path = 'eval/runs/split.json'
# -out: split:dict = {"calib": set, "test": set} (파일 없으면 빈 set — 시드로 나눔)
#----------------------------------------------------------------------
def load_split(path:str)->dict:
    split = {"calib": set(), "test": set()}
    if not os.path.isfile(path):
        return split
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    split["calib"] = set(data.get("calib", []))
    split["test"] = set(data.get("test", []))
    return split


#----------------------------------------------------------------------
# 문항이 어느 쪽인지 => gov 평가셋은 늘 "gov"(확인 전용), 분할 파일에 있으면 그대로, 없으면 고정 시드 해시로 30/70
#   => 문항 단위라 같은 문항의 청크 · 라운드 · 반복 run 은 늘 같은 쪽 (누출 방지 — plan 결정 6)
# -in : set_name = 'v2', item_id = 'A001', split = load_split 결과
# -option : seed = 7, calib_ratio = 0.3
# -out: group:str = 'calib' | 'check' | 'gov'
#----------------------------------------------------------------------
def split_of(set_name:str, item_id:str, split:dict, seed:int=7, calib_ratio:float=0.3)->str:
    if set_name == "gov":
        return "gov"
    if item_id in split["calib"]:
        return "calib"
    if item_id in split["test"]:
        return "check"

    # 분할 파일에 없는 문항 → 시드 + 평가셋 + id 해시로 (늘 같은 결과)
    digest = hashlib.sha256(f'{seed}:{set_name}:{item_id}'.encode("utf-8")).hexdigest()
    position = int(digest[:8], 16) / 0xFFFFFFFF          # 0~1
    if position < calib_ratio:
        return "calib"
    return "check"


#==============================================================
# 4) 라벨 — J9 문장 ↔ AC 판정 사실 맞추기
#==============================================================
#----------------------------------------------------------------------
# 비교용 글 정리 => 인용 표시([E1]) · 마크다운 · 공백을 지우고 매칭용 정규화
# -in : text = '**경조휴가**: 5일 [E1]'
# -out: cleaned:str = '경조휴가5일'
#----------------------------------------------------------------------
def clean_for_compare(text:str)->str:
    without_noise = MARKDOWN_NOISE_PATTERN.sub("", text)
    return normalize_for_match(without_noise)


#----------------------------------------------------------------------
# 글자 2-gram 겹침 (Dice) => 2·|A∩B| / (|A|+|B|)
# -in : text_a, text_b = 정리된 글
# -out: dice:float (0~1)
#----------------------------------------------------------------------
def bigram_dice(text_a:str, text_b:str)->float:
    bigrams_a = set()
    for index in range(len(text_a) - 1):
        bigrams_a.add(text_a[index:index + 2])
    bigrams_b = set()
    for index in range(len(text_b) - 1):
        bigrams_b.add(text_b[index:index + 2])
    if len(bigrams_a) == 0 or len(bigrams_b) == 0:
        return 0.0
    common = len(bigrams_a & bigrams_b)
    return 2.0 * common / (len(bigrams_a) + len(bigrams_b))


#----------------------------------------------------------------------
# J9 문장 라벨 => 틀린 사실(fp)과 겹치면 0, 맞은 사실(tp)과만 겹치면 1, 둘 다 아니면 None(뺌)
#   => 사실(statement)은 짧고 문장은 길 수 있어 "사실 쪽 2-gram 이 문장에 얼마나 들었나"(포함률)도 같이 봄
# -in : sentence = '경조휴가는 5일입니다 [E1]', verdict = {"tp":[{"statement":…}], "fp":[…], …}
# -out: label:int|None
#----------------------------------------------------------------------
def label_j9_sentence(sentence:str, verdict:dict):
    cleaned_sentence = clean_for_compare(sentence)
    if len(cleaned_sentence) < 4:
        return None

    #-------------------------------------------------------------------
    # 사실 하나와 같은 사실인지
    def matches(statement_text:str)->bool:
        cleaned_statement = clean_for_compare(statement_text)
        if bigram_dice(cleaned_sentence, cleaned_statement) >= J9_MATCH_MIN:
            return True
        # 포함률 : 사실의 2-gram 중 문장에 든 비율 (짧은 사실이 긴 문장 안에 있을 때)
        statement_bigrams = set()
        for index in range(len(cleaned_statement) - 1):
            statement_bigrams.add(cleaned_statement[index:index + 2])
        if len(statement_bigrams) == 0:
            return False
        sentence_bigrams = set()
        for index in range(len(cleaned_sentence) - 1):
            sentence_bigrams.add(cleaned_sentence[index:index + 2])
        contained = len(statement_bigrams & sentence_bigrams) / len(statement_bigrams)
        return contained >= 0.6
    #-------------------------------------------------------------------

    # 1) 틀린 사실(fp)과 겹치면 0
    for statement in verdict.get("fp", []):
        if matches(statement.get("statement", "")):
            return 0
    # 2) 맞은 사실(tp)과 겹치면 1
    for statement in verdict.get("tp", []):
        if matches(statement.get("statement", "")):
            return 1
    return None


#----------------------------------------------------------------------
# J9 문장 길이 구간 이름
# -in : sentence = '…'
# -out: name:str = 'len<40' | 'len40-100' | 'len>=100'
#----------------------------------------------------------------------
def j9_length_slice(sentence:str)->str:
    length = len(sentence)
    if length < J9_LENGTH_EDGES[0]:
        return f'len<{J9_LENGTH_EDGES[0]}'
    if length < J9_LENGTH_EDGES[1]:
        return f'len{J9_LENGTH_EDGES[0]}-{J9_LENGTH_EDGES[1]}'
    return f'len>={J9_LENGTH_EDGES[1]}'


#==============================================================
# 5) obs spans → 판정 기록
#==============================================================
#----------------------------------------------------------------------
# 보정된 확률 → 원래 확률 찾기 표 => 보정표를 켠 run 이면 단계 span 의 확률은 보정된 값이라
#   Jev span 의 {"judges": {J: {"p_raw","p_cal"}}} 로 원래 확률을 되찾는다 (보정 안 한 run 은 빈 표 → 그대로)
# -in : spans = 한 run 의 span 목록
# -out: lookup:dict = {"J2": {p_cal: p_raw, …}, …}
#----------------------------------------------------------------------
def raw_lookup_of(spans:list)->dict:
    lookup:dict = {}
    for span in spans:
        if not str(span.get("name", "")).startswith("jev."):
            continue
        output = span.get("output") or {}
        for judge_id, record in (output.get("judges") or {}).items():
            raw_values = record.get("p_raw", [])
            cal_values = record.get("p_cal", [])
            if len(cal_values) != len(raw_values):
                continue                      # 보정 안 한 판정 — 단계 span 값이 곧 원래 확률
            judge_lookup = lookup.setdefault(judge_id, {})
            for prob_raw, prob_cal in zip(raw_values, cal_values):
                judge_lookup[prob_cal] = prob_raw
    return lookup


#----------------------------------------------------------------------
# 원래 확률 (보정된 값이면 되돌림)
# -in : lookup = raw_lookup_of 결과, judge_id = 'J2', prob = 단계 span 의 확률
# -out: prob_raw:float
#----------------------------------------------------------------------
def raw_prob(lookup:dict, judge_id:str, prob:float)->float:
    judge_lookup = lookup.get(judge_id, {})
    if prob in judge_lookup:
        return judge_lookup[prob]
    return prob


#----------------------------------------------------------------------
# 한 run 의 span 들 → 판정 기록 목록 (라벨 없이 확률 · 대상만)
#   analyze_query → J0 · J_SELF · J_META, analyze → J2(청크별) · J3, reason → J6(라운드별) · J7(missing_checks) ·
#   클레임(J7 질문 항목 · J6C 사실), verify → J9(문장별)
# -in : spans = 한 run 의 span 목록 (started_at 순)
# -out: records:list = [{"judge","round","prob_raw", + 대상 정보("chunk_id"|"sentence"|"item"|"final"|"item_kind")}, …]
#----------------------------------------------------------------------
def extract_span_records(spans:list)->list:
    lookup = raw_lookup_of(spans=spans)
    records:list = []
    analyze_round = 0
    reason_round = 0

    # 마지막 reason span (J6 라벨은 답을 만든 근거로 판정한 마지막 라운드에만)
    reason_spans = [span for span in spans if span.get("stage") == "reason" and span.get("name") == "reason"]
    last_reason_id = None
    if len(reason_spans) > 0:
        last_reason_id = reason_spans[-1].get("_id")

    for span in spans:
        stage = span.get("stage")
        name = span.get("name")
        output = span.get("output") or {}
        #-------------------------------------------------------------------
        if stage == "analyze_query" and name == "analyze_query":
            for judge_id, key in [("J0", "chitchat_p"), ("J_SELF", "self_p"), ("J_META", "meta_p")]:
                if output.get(key) is not None:
                    records.append({"judge": judge_id, "round": 0,
                                    "prob_raw": raw_prob(lookup, judge_id, output[key])})
        #-------------------------------------------------------------------
        elif stage == "analyze" and name == "analyze":
            for judged in output.get("judged", []):
                if judged.get("p_j2") is not None:
                    records.append({"judge": "J2", "round": analyze_round, "chunk_id": judged.get("chunk_id", ""),
                                    "prob_raw": raw_prob(lookup, "J2", judged["p_j2"])})
                if judged.get("p_j3") is not None:
                    records.append({"judge": "J3", "round": analyze_round,
                                    "prob_raw": raw_prob(lookup, "J3", judged["p_j3"])})
            analyze_round += 1
        #-------------------------------------------------------------------
        elif stage == "reason" and name == "reason":
            if output.get("p_sufficient") is not None:
                records.append({"judge": "J6", "round": reason_round, "final": span.get("_id") == last_reason_id,
                                "prob_raw": raw_prob(lookup, "J6", output["p_sufficient"])})
            for check in output.get("missing_checks", []) or []:
                if check.get("p") is not None:
                    records.append({"judge": "J7", "round": reason_round, "item": check.get("item", ""),
                                    "item_kind": "llm_missing", "prob_raw": raw_prob(lookup, "J7", check["p"])})
            for claim in output.get("claims", []) or []:
                if claim.get("p") is None:
                    continue
                if claim.get("source") == "question":
                    records.append({"judge": "J7", "round": reason_round, "item": claim.get("text", ""),
                                    "item_kind": "question_item", "prob_raw": raw_prob(lookup, "J7", claim["p"])})
                else:
                    records.append({"judge": "J6C", "round": reason_round,
                                    "prob_raw": raw_prob(lookup, "J6C", claim["p"])})
            reason_round += 1
        #-------------------------------------------------------------------
        elif stage == "verify" and name == "verify":
            for sentence in output.get("sentences", []):
                if sentence.get("p") is not None:
                    records.append({"judge": "J9", "round": 0, "sentence": sentence.get("text", ""),
                                    "prob_raw": raw_prob(lookup, "J9", sentence["p"])})
                # [bong][2026-12-17] AR-011 polarity 를 켠 run 의 J9C (걸린 문장만, 라벨 없음 — 분포 · 감시용)
                if sentence.get("p_contradict") is not None:
                    records.append({"judge": "J9C", "round": 0, "sentence": sentence.get("text", ""),
                                    "prob_raw": raw_prob(lookup, "J9C", sentence["p_contradict"])})
    return records


#----------------------------------------------------------------------
# obs spans 읽기 (읽기 전용) => run_id 별 span 목록 (시작 시각 순)
# -in : config, run_ids = ['r_2026…', …]
# -out: spans_by_run:dict = {run_id: [span, …]}
#----------------------------------------------------------------------
SPAN_STAGES = ["analyze_query", "analyze", "reason", "verify"]


def fetch_spans(config:dict, run_ids:list)->dict:
    obs_config = config.get("obs", {})
    uri = obs_config.get("uri") or config["mongo"]["uri"]
    client = MongoClient(uri)
    spans_by_run:dict = {}
    try:
        collection = client[obs_config.get("db", "agentic_rag_obs")].spans
        projection = {"run_id": 1, "stage": 1, "name": 1, "output": 1, "started_at": 1}
        query = {"run_id": {"$in": run_ids},
                 "$or": [{"stage": {"$in": SPAN_STAGES}}, {"name": {"$regex": "^jev\\."}}]}
        for span in collection.find(query, projection).sort([("run_id", 1), ("started_at", 1), ("_id", 1)]):
            spans_by_run.setdefault(span["run_id"], []).append(span)
    finally:
        client.close()
    return spans_by_run


#----------------------------------------------------------------------
# 청크 글 · 문서 경로 읽기 (색인 DB 읽기 전용) => 설정 DB 먼저, 없으면 [eval.calib].doc_dbs 차례로
# -in : config, chunk_ids = ['d_…:3', …], db_names = ['agentic_rag_sdp07', 'agentic_rag_gov07']
# -out: chunk_texts:dict = {chunk_id: 글}, chunk_paths:dict = {chunk_id: 문서 경로}
#----------------------------------------------------------------------
def fetch_chunks(config:dict, chunk_ids:list, db_names:list):
    client = MongoClient(config["mongo"]["uri"])
    chunk_texts:dict = {}
    chunk_paths:dict = {}
    try:
        remaining = list(dict.fromkeys(chunk_ids))       # 중복 뺀 id (순서 유지)
        for db_name in db_names:
            if len(remaining) == 0:
                break
            database = client[db_name]
            # 1) 청크 글
            found_doc_ids:dict = {}
            for start in range(0, len(remaining), 2000):
                part = remaining[start:start + 2000]
                for row in database.chunks.find({"_id": {"$in": part}}, {"text": 1, "doc_id": 1}):
                    chunk_texts[row["_id"]] = row.get("text", "")
                    found_doc_ids[row["_id"]] = row.get("doc_id", "")
            # 2) 문서 경로
            doc_ids = list(set(found_doc_ids.values()))
            path_by_doc:dict = {}
            for row in database.documents.find({"_id": {"$in": doc_ids}}, {"path": 1}):
                path_by_doc[row["_id"]] = row.get("path", "")
            for chunk_id, doc_id in found_doc_ids.items():
                chunk_paths[chunk_id] = path_by_doc.get(doc_id, "")
            remaining = [chunk_id for chunk_id in remaining if chunk_id not in chunk_texts]   # 아직 못 찾은 것
    finally:
        client.close()
    return chunk_texts, chunk_paths


#==============================================================
# 6) 표본 모으기 — 라벨 · 조각 · 분할
#==============================================================
#----------------------------------------------------------------------
# [eval.calib] 설정 + 기본값
# -in : config
# -out: calib_config:dict
#----------------------------------------------------------------------
def calib_settings(config:dict)->dict:
    calib_config = dict(CALIB_DEFAULTS)
    calib_config.update(config.get("eval", {}).get("calib", {}))
    return calib_config


#----------------------------------------------------------------------
# 프로젝트 폴더 기준 경로
# -in : config, path = 'eval/calib'
# -out: absolute_path:str
#----------------------------------------------------------------------
def project_path(config:dict, path:str)->str:
    if not path or os.path.isabs(path):
        return path
    return os.path.join(config.get("_root", os.getcwd()), path)


#----------------------------------------------------------------------
# AC 판정 읽기 => 문항 AC(eval/runs/<이름>.ac.json) · 사실 판정(eval/ac/verdicts_<이름>_*.jsonl)
# -in : config, name = 'scout08bq4_r2_v2a'
# -out: ac_by_id:dict = {id: ac}, verdict_by_id:dict = {id: {"tp","fp","fn"}}
#----------------------------------------------------------------------
def load_ac(config:dict, name:str):
    runs_dir = config["eval"]["runs_dir"]
    ac_by_id:dict = {}
    ac_path = os.path.join(runs_dir, f'{name}.ac.json')
    if os.path.isfile(ac_path):
        with open(ac_path, encoding="utf-8") as f:
            for item_id, value in json.load(f).get("items", {}).items():
                ac_by_id[item_id] = value.get("ac")

    verdict_by_id:dict = {}
    ac_dir = os.path.join(os.path.dirname(runs_dir), "ac")
    if os.path.isdir(ac_dir):
        for file_name in sorted(os.listdir(ac_dir)):
            if file_name.startswith(f'verdicts_{name}_') and file_name.endswith(".jsonl"):
                for verdict in read_jsonl(os.path.join(ac_dir, file_name)):
                    item_id = verdict["pid"][len(name) + 1:]        # '<name>-A001' → 'A001'
                    verdict_by_id[item_id] = verdict
    return ac_by_id, verdict_by_id


#----------------------------------------------------------------------
# J2 라벨 => 청크 글에 정답 인용문이 들어 있는가 (답 없음 문항 · 인용 없음은 0)
# -in : item = 평가 문항, chunk_text = 청크 글
# -out: label:int (1|0)
#----------------------------------------------------------------------
def label_j2(item:dict, chunk_text:str)->int:
    if not item.get("answerable", True):
        return 0
    normalized_chunk = normalize_for_match(chunk_text)
    for quote in item.get("evidence") or []:
        normalized_quote = normalize_for_match(quote.get("quote", ""))
        if normalized_quote and normalized_quote in normalized_chunk:
            return 1
    return 0


#----------------------------------------------------------------------
# J6 라벨 (대리) => 답 없음 문항 0, AC ≥ J6_AC_MIN 이고 정답 문서가 최종 근거에 있으면 1, AC 없으면 None
# -in : row = 결과 줄, ac = 문항 AC (없으면 None)
# -out: label:int|None
#----------------------------------------------------------------------
def label_j6(row:dict, ac)->int|None:
    if not row.get("answerable", True):
        return 0
    if ac is None:
        return None
    has_gold_doc = (row.get("doc_recall_final") or 0) > 0       # 정답 문서가 최종 근거에 있는지
    if ac >= J6_AC_MIN and has_gold_doc:
        return 1
    return 0


#----------------------------------------------------------------------
# 평가 run 들 → 판정 표본
# -in : config, names = ['scout08bq4_r2_v2a', 'scout08bq4_r2_gov']
# -out: samples:list = [JudgeSample dict], problems:list = 모자란 기록 설명
#   JudgeSample = {"run","run_id","item_id","set","split","judge","slice","round","prob_raw","label"}
#----------------------------------------------------------------------
def collect_samples(config:dict, names:list, spans_fetcher=None, chunk_fetcher=None)->tuple:
    calib_config = calib_settings(config=config)
    split = load_split(path=project_path(config, calib_config["split_file"]))
    if spans_fetcher is None:
        spans_fetcher = fetch_spans               # 시험 때는 가짜 함수를 넣음
    if chunk_fetcher is None:
        chunk_fetcher = fetch_chunks

    samples:list = []
    problems:list = []
    for name in names:
        # 1) 결과 줄 · 문항 · AC
        rows = []
        for row in read_jsonl(os.path.join(config["eval"]["runs_dir"], f'{name}.jsonl')):
            if "error" not in row and row.get("run_id"):
                rows.append(row)
        if len(rows) == 0:
            problems.append(f'{name}: 결과 줄 없음 (eval/runs/{name}.jsonl)')
            continue
        items_by_id = items_for_rows(config=config, rows=rows)
        ac_by_id, verdict_by_id = load_ac(config=config, name=name)

        # 2) span — 없는 run 은 알림 (spec US1-4)
        spans_by_run = spans_fetcher(config, [row["run_id"] for row in rows])
        missing_runs = [row["id"] for row in rows if row["run_id"] not in spans_by_run]
        if len(missing_runs) == len(rows):
            problems.append(f'{name}: obs span 이 하나도 없음 — [obs].level = "summary" 이상으로 다시 평가해야 함')
            continue
        if len(missing_runs) > 0:
            problems.append(f'{name}: span 없는 문항 {len(missing_runs)}개 (빼고 셈): {missing_runs[:5]}')

        # 3) run 별 판정 기록
        records_by_row:list = []
        chunk_ids:list = []
        for row in rows:
            spans = spans_by_run.get(row["run_id"])
            if not spans:
                continue
            records = extract_span_records(spans=spans)
            records_by_row.append((row, records))
            for record in records:
                if record["judge"] == "J2":
                    chunk_ids.append(record["chunk_id"])

        # 4) J2 라벨용 청크 글 (설정 DB → [eval.calib].doc_dbs)
        db_names = [config["mongo"]["db"]] + [db for db in calib_config["doc_dbs"] if db != config["mongo"]["db"]]
        chunk_texts, _chunk_paths = chunk_fetcher(config, chunk_ids, db_names)

        # 5) 라벨 · 조각 · 분할
        for row, records in records_by_row:
            item = items_by_id.get(row["id"], {})
            set_name = row.get("set", "v2")
            group = split_of(set_name=set_name, item_id=row["id"], split=split,
                             seed=calib_config["split_seed"], calib_ratio=calib_config["calib_ratio"])
            route = row.get("route") or "unknown"
            for record in records:
                judge_id = record["judge"]
                label = None
                slices:dict = {"route": route}
                #-------------------------------------------------------------------
                if judge_id == "J2":
                    chunk_text = chunk_texts.get(record["chunk_id"])
                    if chunk_text is not None:
                        label = label_j2(item=item, chunk_text=chunk_text)
                    slices["round"] = "r1" if record["round"] == 0 else "r2+"
                #-------------------------------------------------------------------
                elif judge_id == "J6":
                    if record.get("final"):
                        label = label_j6(row=row, ac=ac_by_id.get(row["id"]))
                    slices["round"] = "final" if record.get("final") else "earlier"
                #-------------------------------------------------------------------
                elif judge_id == "J7":
                    slices["item_kind"] = record.get("item_kind", "llm_missing")
                #-------------------------------------------------------------------
                elif judge_id == "J9":
                    verdict = verdict_by_id.get(row["id"])
                    if verdict is not None:
                        label = label_j9_sentence(sentence=record["sentence"], verdict=verdict)
                    slices["length"] = j9_length_slice(sentence=record["sentence"])
                #-------------------------------------------------------------------
                samples.append({"run": name, "run_id": row["run_id"], "item_id": row["id"], "set": set_name,
                                "split": group, "judge": judge_id, "slice": slices, "round": record["round"],
                                "prob_raw": float(record["prob_raw"]), "label": label})
    return samples, problems


#----------------------------------------------------------------------
# J7 시험지 → 라벨 있는 J7 표본 (Claude 가 근거를 읽고 gold 를 붙인 것)
#   source = multi 는 AR-001 질문 항목(question_item), v2 · gov 는 Reason 이 쓴 "부족한 정보" 문장(llm_missing)
# -in : config, path = J7 시험지 jsonl (gold · jev_p · source · id)
# -out: samples:list
#----------------------------------------------------------------------
def collect_j7_testset(config:dict, path:str)->list:
    calib_config = calib_settings(config=config)
    split = load_split(path=project_path(config, calib_config["split_file"]))
    samples:list = []
    for index, entry in enumerate(read_jsonl(project_path(config, path))):
        if entry.get("jtype", "J7") != "J7" or entry.get("gold") is None or entry.get("jev_p") is None:
            continue
        set_name = entry.get("source", "v2")
        item_kind = "question_item" if set_name == "multi" else "llm_missing"
        group = split_of(set_name=set_name, item_id=entry.get("id", f'j7_{index}'), split=split,
                         seed=calib_config["split_seed"], calib_ratio=calib_config["calib_ratio"])
        samples.append({"run": "j7_testset", "run_id": "", "item_id": f'{set_name}:{entry.get("id", index)}',
                        "set": set_name, "split": group, "judge": "J7", "slice": {"item_kind": item_kind},
                        "round": 0, "prob_raw": float(entry["jev_p"]), "label": 1 if entry["gold"] else 0})
    return samples


#==============================================================
# 7) 성적표 — 판정별 · 조각별 · 분할별
#==============================================================
#----------------------------------------------------------------------
# 표본 묶음 하나의 지표
# -in : probs, labels
# -out: metrics:dict = {"n","pos_rate","ece","brier","auroc"}
#----------------------------------------------------------------------
def metrics_of(probs:list, labels:list)->dict:
    metrics = {"n": len(probs), "pos_rate": None, "ece": None, "brier": None, "auroc": None}
    if len(probs) == 0:
        return metrics
    metrics["pos_rate"] = sum(labels) / len(labels)
    metrics["ece"] = expected_calibration_error(probs, labels)
    metrics["brier"] = brier_score(probs, labels)
    metrics["auroc"] = auroc(probs, labels)
    return metrics


#----------------------------------------------------------------------
# 표본의 보정 확률 (보정표가 없거나 그 판정이 none 이면 원래 확률)
# -in : sample, table = calibration.json dict | None
# -out: prob:float
#----------------------------------------------------------------------
def calibrated_prob(sample:dict, table:dict|None)->float:
    if table is None:
        return sample["prob_raw"]
    entry = table.get("judges", {}).get(sample["judge"])
    if entry is None or entry.get("method", "none") == "none":
        return sample["prob_raw"]
    return apply_calibration_map(method=entry["method"], params=entry.get("params", {}), prob=sample["prob_raw"])


#----------------------------------------------------------------------
# 성적표 줄들 => (판정, 분할, 조각) 마다 보정 전 · 후 지표
#   분할 = calib · check · gov · all, 조각 = 'all' 과 조각 키=값
# -in : samples, table = 보정표 (None 이면 보정 후 칸 없음)
# -out: rows:list = [{"judge","split","slice","n","pos_rate","ece","brier","auroc","ece_cal","brier_cal","auroc_cal"}]
#----------------------------------------------------------------------
def metrics_rows(samples:list, table:dict|None=None)->list:
    # 1) 묶기
    groups:dict = {}
    for sample in samples:
        if sample["label"] is None:
            continue
        slice_names = ["all"]
        for key, value in sample["slice"].items():
            slice_names.append(f'{key}={value}')
        for split_name in [sample["split"], "all"]:
            for slice_name in slice_names:
                groups.setdefault((sample["judge"], split_name, slice_name), []).append(sample)

    # 2) 지표
    rows:list = []
    split_order = {"calib": 0, "check": 1, "gov": 2, "all": 3}
    for key in sorted(groups.keys(), key=lambda group_key: (group_key[0], split_order.get(group_key[1], 9),
                                                           group_key[2] != "all", group_key[2])):
        judge_id, split_name, slice_name = key
        group_samples = groups[key]
        labels = [sample["label"] for sample in group_samples]
        probs_raw = [sample["prob_raw"] for sample in group_samples]
        row = {"judge": judge_id, "split": split_name, "slice": slice_name}
        row.update(metrics_of(probs_raw, labels))
        if table is not None:
            probs_cal = [calibrated_prob(sample, table) for sample in group_samples]
            calibrated = metrics_of(probs_cal, labels)
            row["ece_cal"] = calibrated["ece"]
            row["brier_cal"] = calibrated["brier"]
            row["auroc_cal"] = calibrated["auroc"]
        rows.append(row)
    return rows


#----------------------------------------------------------------------
# 라벨 없는 판정의 분포 통계 (spec US1-3) => 평균 · 사분위 · 0.5 이상 비율
# -in : samples
# -out: stats:dict = {judge: {"n","mean","q1","median","q3","ge_0_5"}}
#----------------------------------------------------------------------
def distribution_stats(samples:list)->dict:
    probs_by_judge:dict = {}
    for sample in samples:
        probs_by_judge.setdefault(sample["judge"], []).append(sample["prob_raw"])
    stats:dict = {}
    for judge_id, probs in sorted(probs_by_judge.items()):
        values = np.asarray(probs, dtype=float)
        stats[judge_id] = {"n": len(probs), "mean": float(values.mean()),
                           "q1": float(np.percentile(values, 25)), "median": float(np.percentile(values, 50)),
                           "q3": float(np.percentile(values, 75)), "ge_0_5": float((values >= 0.5).mean())}
    return stats


#----------------------------------------------------------------------
# 10구간 분포 (비율) — 보정표의 기준 분포 · 분포 감시에 씀
# -in : probs
# -out: histogram:list[float] (10개, 합 1)
#----------------------------------------------------------------------
def histogram_of(probs:list, n_bins:int=N_BINS)->list:
    counts = [0] * n_bins
    for prob in probs:
        counts[bin_index_of(prob=prob, n_bins=n_bins)] += 1
    total = max(len(probs), 1)
    return [round(count / total, 6) for count in counts]


#==============================================================
# 8) 보정표 만들기 (--fit)
#==============================================================
#----------------------------------------------------------------------
# 판정별 보정표 => 보정용 30% 로 맞추고, 확인용 70% ECE 가 나빠지면 그 판정은 none (spec US2-1)
# -in : config, samples, names = 원본 run 이름들
# -out: table:dict = calibration.json 내용
#----------------------------------------------------------------------
def fit_calibration(config:dict, samples:list, names:list)->dict:
    calib_config = calib_settings(config=config)
    questions = judge_questions(config=config)
    table:dict = {"model": config["jev"]["model"],
                  "fitted_at": datetime.date.today().isoformat(),
                  "split_file": calib_config["split_file"], "split_seed": calib_config["split_seed"],
                  "source_runs": names, "n_bins": N_BINS, "judges": {}}

    # 판정 목록 (라벨 있는 판정 + 나머지는 기준 분포만)
    judge_ids:list = []
    for sample in samples:
        if sample["judge"] not in judge_ids:
            judge_ids.append(sample["judge"])

    for judge_id in sorted(judge_ids):
        judge_samples = [sample for sample in samples if sample["judge"] == judge_id]
        # 기준 분포 — 평가 run 에서 나온 원래 확률 전부(라벨 무관, 시험지 표본은 뺌 — 운영 분포와 비교하려고)
        run_probs = [sample["prob_raw"] for sample in judge_samples if sample["run"] != "j7_testset"]
        entry:dict = {"question_fp": question_fingerprint(questions[judge_id]) if judge_id in questions else "",
                      "method": "none", "params": {}, "baseline_n": len(run_probs),
                      "baseline_hist": histogram_of(run_probs)}

        if judge_id not in LABELED_JUDGES:
            entry["reason"] = "라벨 없음 (기준 분포만)"
            table["judges"][judge_id] = entry
            continue

        # 1) 보정용 30% 로 맞춤
        calib_samples = [sample for sample in judge_samples if sample["split"] == "calib" and sample["label"] is not None]
        fitted = fit_judge_calibration(calib_samples=calib_samples)
        entry.update(fitted)

        # 2) 확인용 70% · gov 에서 보정 전 · 후 ECE (SC-002)
        for split_name in ["check", "gov"]:
            split_samples = [sample for sample in judge_samples if sample["split"] == split_name and sample["label"] is not None]
            labels = [sample["label"] for sample in split_samples]
            probs_raw = [sample["prob_raw"] for sample in split_samples]
            entry[f'{split_name}_n'] = len(split_samples)
            entry[f'{split_name}_ece_before'] = expected_calibration_error(probs_raw, labels)
            if entry["method"] != "none":
                probs_cal = apply_map_list(entry["method"], entry["params"], probs_raw)
                entry[f'{split_name}_ece_after'] = expected_calibration_error(probs_cal, labels)
            else:
                entry[f'{split_name}_ece_after'] = entry[f'{split_name}_ece_before']

        # 3) 확인용 ECE 가 늘면 그 판정은 보정표에서 뺌 (spec US2-1)
        check_before = entry.get("check_ece_before")
        check_after = entry.get("check_ece_after")
        if entry["method"] != "none" and check_before is not None and check_after > check_before:
            entry["reason"] = f'확인용 ECE 나빠짐 ({check_before:.4f} → {check_after:.4f}) → 원래 확률 사용'
            entry["rejected_method"] = entry["method"]
            entry["rejected_params"] = entry["params"]
            entry["method"] = "none"
            entry["params"] = {}
            entry["check_ece_after"] = check_before
            entry["gov_ece_after"] = entry.get("gov_ece_before")
        table["judges"][judge_id] = entry
    return table


#==============================================================
# 9) 정책 문턱 제안 (보정된 확률 · 보정용 30% 에서만)
#==============================================================
#----------------------------------------------------------------------
# 설정의 현재 문턱
# -in : config, judge_id = 'J9'
# -out: value:float|None
#----------------------------------------------------------------------
def current_threshold(config:dict, judge_id:str):
    section_name, key, _meaning = THRESHOLD_KEYS[judge_id]
    section = config
    for part in section_name.split("."):
        section = section.get(part, {})
    return section.get(key)


#----------------------------------------------------------------------
# 문턱 하나의 성적 => "p ≥ 문턱 = yes" 기준 정밀도 · 재현율 · F1, 그리고 "p < 문턱 = 걸러냄" 쪽 정밀도 · 재현율
# -in : probs, labels, threshold
# -out: scores:dict
#----------------------------------------------------------------------
def threshold_scores(probs:list, labels:list, threshold:float)->dict:
    true_positive = false_positive = false_negative = true_negative = 0
    for prob, label in zip(probs, labels):
        predicted_yes = prob >= threshold
        if predicted_yes and label == 1:
            true_positive += 1
        elif predicted_yes and label == 0:
            false_positive += 1
        elif not predicted_yes and label == 1:
            false_negative += 1
        else:
            true_negative += 1
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    # 걸러내는 쪽(p < 문턱) — J9 는 "뒷받침 안 됨" 을 잡는 것이 목적
    reject_precision = true_negative / (true_negative + false_negative) if (true_negative + false_negative) > 0 else 0.0
    reject_recall = true_negative / (true_negative + false_positive) if (true_negative + false_positive) > 0 else 0.0
    return {"threshold": round(threshold, 2), "precision": precision, "recall": recall, "f1": f1,
            "reject_precision": reject_precision, "reject_recall": reject_recall,
            "rejected": true_negative + false_negative}


#----------------------------------------------------------------------
# 판정별 문턱 제안 => 0.05 간격 그리드, J2 · J6 · J7 = F1 최대, J9 = 걸러냄 정밀도 ≥ 0.95 에서 걸러냄 재현율 최대
# -in : config, samples, table = 보정표 (None 이면 원래 확률)
# -out: suggestions:dict = {judge: {"key","current","suggested","objective","n","scores","note"}}
#----------------------------------------------------------------------
def suggest_thresholds(config:dict, samples:list, table:dict|None)->dict:
    grid:list = []
    step_count = int(round(1.0 / GRID_STEP))
    for step in range(1, step_count):
        grid.append(round(step * GRID_STEP, 2))      # 0.05 ~ 0.95

    suggestions:dict = {}
    for judge_id in LABELED_JUDGES:
        section_name, key, meaning = THRESHOLD_KEYS[judge_id]
        calib_samples = [sample for sample in samples
                         if sample["judge"] == judge_id and sample["split"] == "calib" and sample["label"] is not None]
        suggestion = {"key": f'{section_name}.{key}', "meaning": meaning,
                      "current": current_threshold(config=config, judge_id=judge_id),
                      "suggested": None, "objective": "", "n": len(calib_samples), "scores": None, "note": ""}

        # 표본 부족 (spec US3-2)
        if len(calib_samples) < MIN_FIT_SAMPLES:
            suggestion["note"] = f'표본 부족 (보정용 {len(calib_samples)} < {MIN_FIT_SAMPLES})'
            suggestions[judge_id] = suggestion
            continue

        probs = [calibrated_prob(sample, table) for sample in calib_samples]
        labels = [sample["label"] for sample in calib_samples]
        best = None
        #-------------------------------------------------------------------
        if judge_id == "J9":
            suggestion["objective"] = f'걸러냄 정밀도 ≥ {J9_PRECISION_MIN} 에서 걸러냄 재현율 최대'
            for threshold in grid:
                scores = threshold_scores(probs, labels, threshold)
                if scores["rejected"] == 0 or scores["reject_precision"] < J9_PRECISION_MIN:
                    continue
                if best is None or scores["reject_recall"] > best["reject_recall"]:
                    best = scores
            if best is None:
                suggestion["note"] = "조건(정밀도 ≥ 0.95)을 만족하는 문턱 없음 — 현재 값 유지"
        #-------------------------------------------------------------------
        # [bong][2026-12-17] AR-011 J9C — "p ≥ 문턱 = 모순" 정밀도 ≥ 0.90 에서 재현율 최대 (잘못 모순이라 하면 사용자를 겁줌)
        elif judge_id == "J9C":
            suggestion["objective"] = f'모순 정밀도 ≥ {J9C_PRECISION_MIN} 에서 모순 재현율 최대'
            for threshold in grid:
                scores = threshold_scores(probs, labels, threshold)
                predicted_count = scores["recall"] * sum(labels)          # 모순이라 한 것 중 맞은 수 (0 이면 정밀도 의미 없음)
                if predicted_count == 0 or scores["precision"] < J9C_PRECISION_MIN:
                    continue
                if best is None or scores["recall"] > best["recall"]:
                    best = scores
            if best is None:
                suggestion["note"] = f'조건(정밀도 ≥ {J9C_PRECISION_MIN})을 만족하는 문턱 없음 — 현재 값 유지'
        #-------------------------------------------------------------------
        else:
            suggestion["objective"] = "F1 최대 (p ≥ 문턱 = yes)"
            for threshold in grid:
                scores = threshold_scores(probs, labels, threshold)
                if best is None or scores["f1"] > best["f1"]:
                    best = scores
        #-------------------------------------------------------------------
        if best is not None:
            suggestion["suggested"] = best["threshold"]
            suggestion["scores"] = best
        suggestions[judge_id] = suggestion
    return suggestions


#----------------------------------------------------------------------
# suggest.toml 쓰기 (설정은 고치지 않음 — spec FR-007)
# -in : path, suggestions, calibrated = 보정된 확률 기준인지
#----------------------------------------------------------------------
def write_suggest_toml(path:str, suggestions:dict, calibrated:bool):
    lines:list = ["# AR-008 정책 문턱 제안 — 보정용 30% 문항에서만 고름. config 는 바꾸지 않았음",
                  f'# 기준 확률 = {"보정된 확률 (calibration.json 적용)" if calibrated else "원래 확률 (보정표 없음)"}',
                  "# 확정은 한 번에 하나씩 (J9 → J2 → J6 → J7), 각각 확인용 70% · gov 재평가 후 (spec US3-1)", ""]
    for judge_id, suggestion in suggestions.items():
        lines.append(f'[{judge_id}]')
        lines.append(f'key = "{suggestion["key"]}"          # {suggestion["meaning"]}')
        current = suggestion["current"]
        lines.append(f'current = {current if current is not None else "nan"}')
        if suggestion["suggested"] is None:
            lines.append("suggested = nan")
        else:
            lines.append(f'suggested = {suggestion["suggested"]}')
        lines.append(f'objective = "{suggestion["objective"]}"')
        lines.append(f'n = {suggestion["n"]}')
        if suggestion["scores"]:
            scores = suggestion["scores"]
            lines.append(f'precision = {scores["precision"]:.4f}')
            lines.append(f'recall = {scores["recall"]:.4f}')
            lines.append(f'f1 = {scores["f1"]:.4f}')
            lines.append(f'reject_precision = {scores["reject_precision"]:.4f}')
            lines.append(f'reject_recall = {scores["reject_recall"]:.4f}')
        if suggestion["note"]:
            lines.append(f'note = "{suggestion["note"]}"')
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


#==============================================================
# 10) 신뢰도 도표 · 보고서
#==============================================================
#----------------------------------------------------------------------
# 판정 하나의 신뢰도 도표 PNG (보정 전 · 후, 분할별 선)
# -in : path, judge_id, samples, table
#----------------------------------------------------------------------
def plot_reliability(path:str, judge_id:str, samples:list, table:dict|None):
    import matplotlib                       # pip install matplotlib
    matplotlib.use("Agg")                   # 화면 없이 파일로만
    import matplotlib.pyplot as plt

    labeled = [sample for sample in samples if sample["judge"] == judge_id and sample["label"] is not None]
    panel_count = 2 if table is not None else 1
    figure, axes = plt.subplots(1, panel_count, figsize=(5.5 * panel_count, 5), squeeze=False)
    colors = {"calib": "#4C78A8", "check": "#F58518", "gov": "#54A24B"}

    for panel in range(panel_count):
        axis = axes[0][panel]
        use_calibrated = panel == 1
        axis.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1)     # 완벽한 보정선
        for split_name, color in colors.items():
            split_samples = [sample for sample in labeled if sample["split"] == split_name]
            if len(split_samples) == 0:
                continue
            if use_calibrated:
                probs = [calibrated_prob(sample, table) for sample in split_samples]
            else:
                probs = [sample["prob_raw"] for sample in split_samples]
            labels = [sample["label"] for sample in split_samples]
            ece = expected_calibration_error(probs, labels)
            xs:list = []
            ys:list = []
            for one_bin in reliability_bins(probs, labels):
                if one_bin["n"] > 0:
                    xs.append(one_bin["conf"])
                    ys.append(one_bin["acc"])
            axis.plot(xs, ys, marker="o", color=color, label=f'{split_name} n={len(probs)} ECE={ece:.3f}')
        title_suffix = "calibrated" if use_calibrated else "raw"
        axis.set_title(f'{judge_id} reliability ({title_suffix})')
        axis.set_xlabel("predicted probability")
        axis.set_ylabel("observed frequency")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.legend(loc="upper left", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


#----------------------------------------------------------------------
# 숫자 칸 글 (None → '-')
#----------------------------------------------------------------------
def fmt(value, digits:int=3)->str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


#----------------------------------------------------------------------
# report.md 쓰기
# -in : path, names, samples, rows = metrics_rows 결과, stats = distribution_stats, problems, table, suggestions
#----------------------------------------------------------------------
def write_report(path:str, names:list, samples:list, rows:list, stats:dict, problems:list,
                 table:dict|None, suggestions:dict|None):
    lines:list = [f'# Jev 판정 성적표 (AR-008) — {datetime.date.today().isoformat()}', "",
                  f'- 평가 run : {", ".join(names)}',
                  f'- 표본 : {len(samples)} (라벨 있음 {sum(1 for sample in samples if sample["label"] is not None)})',
                  "- 분할 : calib = 보정용 30% (맞춤 · 문턱 그리드), check = 확인용 70%, gov = 정부문서(확인 전용)",
                  "- 지표 : ECE(10구간, 작을수록 잘 보정) · Brier(작을수록 좋음) · AUROC(변별력, 보정 전후 같음)", ""]
    if len(problems) > 0:
        lines.append("## 기록 점검")
        for problem in problems:
            lines.append(f'- {problem}')
        lines.append("")

    # 1) 라벨 정의
    lines.append("## 라벨 정의 · 한계")
    for judge_id in LABELED_JUDGES:
        lines.append(f'- **{judge_id}** : {LABEL_NOTES[judge_id]}')
    lines.append("")

    # 2) 판정별 표 (조각 포함)
    has_cal = table is not None
    header = "| 판정 | 분할 | 조각 | n | 1 비율 | ECE | Brier | AUROC |"
    divider = "|---|---|---|---:|---:|---:|---:|---:|"
    if has_cal:
        header += " ECE(보정) | Brier(보정) | AUROC(보정) |"
        divider += "---:|---:|---:|"
    lines.append("## 판정별 성적표")
    lines.append(header)
    lines.append(divider)
    for row in rows:
        line = (f'| {row["judge"]} | {row["split"]} | {row["slice"]} | {row["n"]} | {fmt(row["pos_rate"])} | '
                f'{fmt(row["ece"])} | {fmt(row["brier"])} | {fmt(row["auroc"])} |')
        if has_cal:
            line += f' {fmt(row.get("ece_cal"))} | {fmt(row.get("brier_cal"))} | {fmt(row.get("auroc_cal"))} |'
        lines.append(line)
    lines.append("")

    # 3) 라벨 없는 판정 · 전체 분포
    lines.append("## 확률 분포 (라벨 무관 — 라벨 없는 판정은 이것만)")
    lines.append("| 판정 | n | 평균 | 1사분위 | 중앙값 | 3사분위 | ≥0.5 비율 | 라벨 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for judge_id, stat in stats.items():
        label_state = "있음" if judge_id in LABELED_JUDGES else "라벨 없음"
        lines.append(f'| {judge_id} | {stat["n"]} | {fmt(stat["mean"])} | {fmt(stat["q1"])} | {fmt(stat["median"])} | '
                     f'{fmt(stat["q3"])} | {fmt(stat["ge_0_5"])} | {label_state} |')
    lines.append("")

    # 4) 보정표
    if has_cal:
        lines.append("## 보정표 (calibration.json)")
        lines.append("| 판정 | 방식 | 계수 | 보정용 n | ECE 보정용 전→후 | ECE 확인용 전→후 | ECE gov 전→후 | 안정성 폭 | 비고 |")
        lines.append("|---|---|---|---:|---|---|---|---:|---|")
        for judge_id in LABELED_JUDGES:
            entry = table["judges"].get(judge_id)
            if entry is None:
                continue
            lines.append(f'| {judge_id} | {entry["method"]} | {json.dumps(entry.get("params", {}))} | {entry.get("n", 0)} | '
                         f'{fmt(entry.get("ece_before"))}→{fmt(entry.get("ece_after"))} | '
                         f'{fmt(entry.get("check_ece_before"))}→{fmt(entry.get("check_ece_after"))} | '
                         f'{fmt(entry.get("gov_ece_before"))}→{fmt(entry.get("gov_ece_after"))} | '
                         f'{fmt(entry.get("stability_width"))} | {entry.get("reason", "")} |')
        lines.append("")

    # 5) 문턱 제안
    if suggestions:
        lines.append("## 정책 문턱 제안 (suggest.toml — config 는 바꾸지 않음)")
        lines.append("| 판정 | 설정 키 | 현재 | 제안 | 목표 | 보정용 n | 비고 |")
        lines.append("|---|---|---:|---:|---|---:|---|")
        for judge_id, suggestion in suggestions.items():
            lines.append(f'| {judge_id} | {suggestion["key"]} | {fmt(suggestion["current"], 2)} | '
                         f'{fmt(suggestion["suggested"], 2)} | {suggestion["objective"]} | {suggestion["n"]} | '
                         f'{suggestion["note"]} |')
        lines.append("")

    lines.append("## 도표")
    for judge_id in LABELED_JUDGES:
        lines.append(f'- reliability_{judge_id}.png')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


#==============================================================
# 11) 명령 — eval jev-calib
#==============================================================
#----------------------------------------------------------------------
# 성적표 (+ --fit 이면 보정표 · 문턱 제안) 만들기
# -in : config, names = ['scout08bq4_r2_v2a', …] (gov run 도 같이 — 결과 줄의 set 으로 gov 로 나뉨)
# -option : fit = True 면 보정표 · suggest.toml (default=False)
# -option : out_name = 결과 폴더 이름 (default=names[0])
# -option : calib_out = 보정표를 이 경로에도 복사 (예: config/jev_calibration/jev-v4-q4_k_m.json)
# -option : j7_testset = J7 시험지 경로 (default=[eval.calib].j7_testset)
# -option : polarity_labels = [bong][2026-12-17] AR-011 모순 라벨 파일 — 주면 Jev 로 J9 · J9C 를 물어 라벨 표본을 더함
#           (names 가 비어 있어도 됨 = 라벨 파일만으로 성적표, 이때 J7 시험지는 안 붙임), polarity_decider = 시험용 가짜 Jev
# -option : group_by = [bong][2026-12-18] AR-016 표본을 이 키(예: 'set')로 나눠 그룹별 보정표 · 지표표도 (default="" = 예전과 같음)
# -out: result:dict = {"out_dir","samples","problems","table","exit_code"} (+ group_by 면 "groups")
#----------------------------------------------------------------------
def run_jev_calib(config:dict, names:list, fit:bool=False, out_name:str="", calib_out:str="",
                  j7_testset:str="", spans_fetcher=None, chunk_fetcher=None,
                  polarity_labels:str="", polarity_decider=None, group_by:str="")->dict:
    assert len(names) > 0 or polarity_labels, f'names is empty'      # [bong][2026-12-17] AR-011 라벨 파일만으로도 됨
    calib_config = calib_settings(config=config)
    default_out_name = names[0] if len(names) > 0 else "polarity"
    out_dir = os.path.join(project_path(config, calib_config["out_dir"]), out_name or default_out_name)
    os.makedirs(out_dir, exist_ok=True)
    result:dict = {"out_dir": out_dir, "samples": 0, "problems": [], "table": None, "exit_code": 0}

    # 1) 표본 모으기
    samples:list = []
    problems:list = []
    if len(names) > 0:
        samples, problems = collect_samples(config=config, names=names, spans_fetcher=spans_fetcher,
                                            chunk_fetcher=chunk_fetcher)
    #==============================================================
    # [bong][2026-12-17] AR-011 모순 라벨 → J9 · J9C 라벨 표본 (+ polarity.md 극성 성적표)
    #==============================================================
    if polarity_labels:
        from .polarity import run_polarity_labels       # 순환 import 방지 — 이 옵션일 때만 가져옴
        polarity_result = run_polarity_labels(config=config, labels_path=project_path(config, polarity_labels),
                                              out_dir=out_dir, decider=polarity_decider)
        samples.extend(polarity_result["samples"])
        problems.extend(polarity_result["problems"])
    #==============================================================
    testset_path = j7_testset or calib_config["j7_testset"]
    if len(names) == 0:
        testset_path = ""             # [bong][2026-12-17] AR-011 라벨 파일만일 때는 J7 시험지를 섞지 않음
    if testset_path:
        if os.path.isfile(project_path(config, testset_path)):
            samples.extend(collect_j7_testset(config=config, path=testset_path))
        else:
            problems.append(f'J7 시험지 없음:{testset_path}')
    result["problems"] = problems
    result["samples"] = len(samples)
    for problem in problems:
        print(f'[warn]jev-calib=>{problem}')
    if len(samples) == 0:
        print('[error]jev-calib=>표본 없음 — obs span 이 있는 평가 run 이 필요함 ([obs].level = "summary" 이상)')
        result["exit_code"] = 2
        return result

    # 2) 표본 저장
    with open(os.path.join(out_dir, "samples.jsonl"), "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    # 3) --fit : 보정표 · 문턱 제안
    table = None
    suggestions = None
    if fit:
        table = fit_calibration(config=config, samples=samples, names=names)
        table_path = os.path.join(out_dir, "calibration.json")
        with open(table_path, "w", encoding="utf-8") as f:
            json.dump(table, f, ensure_ascii=False, indent=2)
        print(f'*보정표 저장:{table_path}')
        if calib_out:
            calib_out_path = project_path(config, calib_out)
            os.makedirs(os.path.dirname(calib_out_path), exist_ok=True)
            with open(calib_out_path, "w", encoding="utf-8") as f:
                json.dump(table, f, ensure_ascii=False, indent=2)
            print(f'*보정표 복사:{calib_out_path}')
        suggestions = suggest_thresholds(config=config, samples=samples, table=table)
        write_suggest_toml(path=os.path.join(out_dir, "suggest.toml"), suggestions=suggestions, calibrated=True)
        result["table"] = table

    # 4) 성적표 · 도표 · 보고서
    rows = metrics_rows(samples=samples, table=table)
    stats = distribution_stats(samples=samples)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "distribution": stats, "problems": problems}, f, ensure_ascii=False, indent=2)
    for judge_id in LABELED_JUDGES:
        has_labels = any(sample["judge"] == judge_id and sample["label"] is not None for sample in samples)
        if has_labels:
            plot_reliability(path=os.path.join(out_dir, f'reliability_{judge_id}.png'), judge_id=judge_id,
                             samples=samples, table=table)
    write_report(path=os.path.join(out_dir, "report.md"), names=names, samples=samples, rows=rows, stats=stats,
                 problems=problems, table=table, suggestions=suggestions)
    print(f'*성적표:{os.path.join(out_dir, "report.md")}')

    # 5) 화면 요약 (판정별 전체 분할)
    print("=" * 80)
    for row in rows:
        if row["slice"] == "all":
            line = (f'{row["judge"]:4s} {row["split"]:5s} n={row["n"]:5d} ECE={fmt(row["ece"])} '
                    f'Brier={fmt(row["brier"])} AUROC={fmt(row["auroc"])}')
            if table is not None:
                line += f' | 보정 ECE={fmt(row.get("ece_cal"))} AUROC={fmt(row.get("auroc_cal"))}'
            print(line)

    #==============================================================
    # [bong][2026-12-18] AR-016 --group-by : 위 결과(전체)는 그대로 두고 그룹별 보정표 · 지표표를 더 만듦
    #==============================================================
    if group_by:
        group_result = run_group_calibration(config=config, samples=samples, out_dir=out_dir, fit=fit, names=names,
                                             group_by=group_by, pooled_table=table)
        result["groups"] = group_result["groups"]
    #==============================================================
    return result


#==============================================================
# [bong][2026-12-18] AR-016 11-1) 문서군(평가셋)별 보정표 — eval jev-calib --group-by set
#   => 문제 : v2 로 맞춘 보정 · 문턱이 gov 에서 α 를 못 지킴(AR-012) → 문서군마다 확률이 다르게 틀리는지 따로 잼
#   => 방법 : 표본을 group_by 키(기본 set)로 나누고, 그룹마다 기존 fit_calibration(보정용 30% 맞춤 · 확인용 70% 확인)을 그대로 돌림
#      gov 는 원래 늘 확인 전용("gov")이라 그룹 안에서는 문항 해시로 30/70 을 다시 나눔(늘 같은 결과)
#   => 출력 : calibration.<그룹>.json (--fit), groups.md · groups.json (그룹 × 판정 지표 + 다른 그룹 보정표를 썼을 때 ECE)
#   => 운영 설정에는 쓰지 않음 (보고서에 "그룹별 보정 필요 여부" 만 — plan 위험과 대책)
#==============================================================
GROUP_MISSING = "(없음)"        # 그룹 키가 없는 표본의 그룹 이름


#----------------------------------------------------------------------
# 그룹 안 분할 => 이미 calib · check 면 그대로(v2 분할 파일 유지), 아니면(gov 등) 시드 + 평가셋 + 문항 해시로 30/70
#   => 문항 단위라 같은 문항의 반복 run · 청크는 늘 같은 쪽 (누출 방지 — AR-008 plan 결정 6 과 같음)
# -in : sample = {"split": "gov", "set": "gov", "item_id": "G101"}
# -option : seed = 7, calib_ratio = 0.3
# -out: split:str = 'calib' | 'check'
#----------------------------------------------------------------------
def group_split_of(sample:dict, seed:int=7, calib_ratio:float=0.3)->str:
    current_split = sample.get("split", "")
    if current_split in ("calib", "check"):
        return current_split
    key_text = f'{seed}:group:{sample.get("set", "")}:{sample.get("item_id", "")}'
    digest = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
    position = int(digest[:8], 16) / 0xFFFFFFFF          # 0~1
    if position < calib_ratio:
        return "calib"
    return "check"


#----------------------------------------------------------------------
# 그룹 이름 → 파일 이름에 쓸 수 있는 글자 ('계약 · 조달' → '계약___조달')
#----------------------------------------------------------------------
def safe_group_name(group_name:str)->str:
    return re.sub(r'[^\w.-]', '_', group_name)


#----------------------------------------------------------------------
# 표본을 그룹으로 나누기 (그룹 안 분할을 다시 붙인 복사본 — 원래 표본은 바꾸지 않음)
# -in : samples, group_by = 'set'
# -option : seed · calib_ratio = 분할 시드 · 비율
# -out: groups:dict = {그룹: [표본 복사본, …]} (그룹 이름 순)
#----------------------------------------------------------------------
def split_samples_by_group(samples:list, group_by:str, seed:int=7, calib_ratio:float=0.3)->dict:
    groups:dict = {}
    for sample in samples:
        group_value = sample.get(group_by)
        if group_value is None or group_value == "":
            group_name = GROUP_MISSING
        else:
            group_name = str(group_value)
        group_sample = dict(sample)                      # 복사본 (split 만 바꿈)
        group_sample["split"] = group_split_of(sample=sample, seed=seed, calib_ratio=calib_ratio)
        groups.setdefault(group_name, []).append(group_sample)
    sorted_groups:dict = {}
    for group_name in sorted(groups.keys()):
        sorted_groups[group_name] = groups[group_name]
    return sorted_groups


#----------------------------------------------------------------------
# 라벨 있는 문항 수 (그룹 표본 부족 판단 — 표본 줄 수가 아니라 문항 수, AR-012 "보정용 질문 27개" 와 같은 단위)
# -in : samples
# -out: count:int
#----------------------------------------------------------------------
def labeled_item_count(samples:list)->int:
    item_keys:set = set()
    for sample in samples:
        if sample.get("label") is None:
            continue
        item_keys.add((sample.get("set", ""), sample.get("item_id", "")))
    return len(item_keys)


#----------------------------------------------------------------------
# 표 묶음의 ECE (보정표 하나로)
# -in : samples = 라벨 있는 표본, table = 보정표 | None (None 이면 원래 확률)
# -out: ece:float|None
#----------------------------------------------------------------------
def ece_with_table(samples:list, table:dict|None):
    labels = [sample["label"] for sample in samples]                    # 라벨만
    probs = [calibrated_prob(sample, table) for sample in samples]       # 보정표를 쓴 확률
    return expected_calibration_error(probs, labels)


#----------------------------------------------------------------------
# 그룹별 보정표 · 지표표 만들기 (spec US2 · FR-004 · FR-005)
#   1) 표본을 group_by 로 나눔 (그룹 안 30/70 다시 나눔)
#   2) 그룹마다 라벨 문항 수 < min_group_n 이면 "표본 부족" 경고, 맞추지 않음 (지표는 냄)
#   3) --fit 이면 그룹마다 fit_calibration → calibration.<그룹>.json
#   4) 그룹 × 판정 지표 : 전체 ECE · Brier · AUROC, 확인용 ECE (원래 · 자기 그룹 보정 · 다른 그룹 보정 · 전체 보정)
# -in : config, samples, out_dir, fit, names = 원본 run 이름들
# -option : group_by = 'set' (default), pooled_table = 그룹 없이 맞춘 전체 보정표 (있으면 비교 칸)
#           min_group_n = 그룹 최소 문항 수 (default=[eval.calib].min_group_n, 30)
# -out: result:dict = {"groups": {그룹: {"status","n_items","n_samples","table_file","judges": {판정: 지표}}}, "warnings": [...]}
#----------------------------------------------------------------------
def run_group_calibration(config:dict, samples:list, out_dir:str, fit:bool, names:list, group_by:str="set",
                          pooled_table:dict|None=None, min_group_n:int|None=None)->dict:
    assert group_by, f'group_by is empty'
    calib_config = calib_settings(config=config)
    if min_group_n is None:
        min_group_n = int(calib_config.get("min_group_n", 30))
    seed = int(calib_config.get("split_seed", 7))
    calib_ratio = float(calib_config.get("calib_ratio", 0.3))
    result:dict = {"group_by": group_by, "min_group_n": min_group_n, "groups": {}, "warnings": []}

    # 1) 나누기
    groups = split_samples_by_group(samples=samples, group_by=group_by, seed=seed, calib_ratio=calib_ratio)

    # 2) · 3) 그룹마다 표본 수 확인 → 맞춤
    tables:dict = {}                 # {그룹: 보정표} — 맞춘 그룹만
    for group_name, group_samples in groups.items():
        item_count = labeled_item_count(group_samples)
        group_info:dict = {"status": "ok", "n_items": item_count, "n_samples": len(group_samples),
                           "table_file": "", "judges": {}}
        if item_count < min_group_n:
            group_info["status"] = "표본 부족"
            warning = f'{group_by}={group_name} : 라벨 문항 {item_count} < {min_group_n} → 표본 부족, 보정표 안 맞춤'
            result["warnings"].append(warning)
            print(f'[warn]jev-calib --group-by=>{warning}')
        elif fit:
            table = fit_calibration(config=config, samples=group_samples, names=names)
            table["group_by"] = group_by                 # 어떤 기준 · 어떤 그룹의 표인지 남김
            table["group"] = group_name
            table["group_split"] = "그룹 안 30/70 (calib · check 는 그대로, 나머지는 문항 해시)"
            table_file = f'calibration.{safe_group_name(group_name)}.json'
            with open(os.path.join(out_dir, table_file), "w", encoding="utf-8") as f:
                json.dump(table, f, ensure_ascii=False, indent=2)
            print(f'*그룹 보정표 저장:{os.path.join(out_dir, table_file)}')
            tables[group_name] = table
            group_info["table_file"] = table_file
        result["groups"][group_name] = group_info

    # 4) 그룹 × 판정 지표
    for group_name, group_samples in groups.items():
        group_info = result["groups"][group_name]
        own_table = tables.get(group_name)
        for judge_id in LABELED_JUDGES + ["J9C"]:
            labeled = [sample for sample in group_samples if sample["judge"] == judge_id and sample["label"] is not None]
            if len(labeled) == 0:
                continue
            check_samples = [sample for sample in labeled if sample["split"] == "check"]
            labels = [sample["label"] for sample in labeled]
            probs_raw = [sample["prob_raw"] for sample in labeled]
            judge_info:dict = metrics_of(probs_raw, labels)              # 그룹 전체 원래 확률 지표
            judge_info["check_n"] = len(check_samples)
            judge_info["check_ece_raw"] = None
            judge_info["check_ece_own"] = None
            judge_info["check_ece_pooled"] = None
            judge_info["check_ece_by"] = {}
            judge_info["method"] = ""
            if own_table is not None:
                judge_info["method"] = own_table.get("judges", {}).get(judge_id, {}).get("method", "none")
            if len(check_samples) > 0:
                judge_info["check_ece_raw"] = ece_with_table(check_samples, None)
                if own_table is not None:
                    judge_info["check_ece_own"] = ece_with_table(check_samples, own_table)
                if pooled_table is not None:
                    judge_info["check_ece_pooled"] = ece_with_table(check_samples, pooled_table)
                # 다른 그룹 보정표를 이 그룹에 썼을 때 (예: v2 표 → gov) — 그룹별 보정이 필요한지 보는 칸
                for other_name, other_table in tables.items():
                    if other_name == group_name:
                        continue
                    judge_info["check_ece_by"][other_name] = ece_with_table(check_samples, other_table)
            group_info["judges"][judge_id] = judge_info

    # 5) 파일
    with open(os.path.join(out_dir, "groups.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    write_group_report(path=os.path.join(out_dir, "groups.md"), result=result, names=names, fit=fit,
                       has_pooled=pooled_table is not None)
    print(f'*그룹 지표표:{os.path.join(out_dir, "groups.md")}')
    for group_name, group_info in result["groups"].items():
        for judge_id, judge_info in group_info["judges"].items():
            print(f'{group_by}={group_name:8s} {judge_id:4s} n={judge_info["n"]:5d} ECE={fmt(judge_info["ece"])} '
                  f'확인용 ECE 원래={fmt(judge_info["check_ece_raw"])} 자기보정={fmt(judge_info["check_ece_own"])} '
                  f'[{group_info["status"]}]')
    return result


#----------------------------------------------------------------------
# groups.md 쓰기 — 그룹 요약 · 그룹 × 판정 지표 · 다른 그룹 보정표를 쓴 ECE
# -in : path, result = run_group_calibration 결과, names, fit, has_pooled = 전체 보정표 칸 여부
#----------------------------------------------------------------------
def write_group_report(path:str, result:dict, names:list, fit:bool, has_pooled:bool):
    group_by = result["group_by"]
    group_names = list(result["groups"].keys())
    lines:list = [f'# Jev 그룹별 보정 (AR-016, --group-by {group_by}) — {datetime.date.today().isoformat()}', "",
                  f'- 평가 run : {", ".join(names) if names else "(표본 파일)"}',
                  f'- 그룹 최소 라벨 문항 : {result["min_group_n"]} (미만이면 보정표를 맞추지 않음)',
                  "- 그룹 안 분할 : calib · check 표본은 그대로, gov 처럼 확인 전용이던 표본은 문항 해시로 30/70",
                  "- 확인용 ECE 칸 : 원래 확률 / 자기 그룹 보정표 / 전체(그룹 없이 맞춘) 보정표 / 다른 그룹 보정표 — 작을수록 좋음",
                  "- 운영 보정표(config/jev_calibration)는 바꾸지 않음", ""]
    if len(result["warnings"]) > 0:
        lines.append("## 경고")
        for warning in result["warnings"]:
            lines.append(f'- {warning}')
        lines.append("")

    # 1) 그룹 요약
    lines.append("## 그룹")
    lines.append("| 그룹 | 상태 | 라벨 문항 | 표본 | 보정표 |")
    lines.append("|---|---|---:|---:|---|")
    for group_name, group_info in result["groups"].items():
        table_file = group_info["table_file"]
        if not table_file:
            if fit:
                table_file = "-"
            else:
                table_file = "(--fit 없음)"
        lines.append(f'| {group_name} | {group_info["status"]} | {group_info["n_items"]} | {group_info["n_samples"]} | {table_file} |')
    lines.append("")

    # 2) 그룹 × 판정
    header = "| 그룹 | 판정 | n | 1 비율 | ECE | Brier | AUROC | 방식 | 확인용 n | 확인용 ECE 원래 | 자기 보정 |"
    divider = "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|"
    if has_pooled:
        header += " 전체 보정 |"
        divider += "---:|"
    for other_name in group_names:
        header += f' {other_name} 표 |'
        divider += "---:|"
    lines.append("## 그룹 × 판정 지표")
    lines.append(header)
    lines.append(divider)
    for group_name, group_info in result["groups"].items():
        for judge_id, judge_info in group_info["judges"].items():
            line = (f'| {group_name} | {judge_id} | {judge_info["n"]} | {fmt(judge_info["pos_rate"])} | '
                    f'{fmt(judge_info["ece"])} | {fmt(judge_info["brier"])} | {fmt(judge_info["auroc"])} | '
                    f'{judge_info["method"] or "-"} | {judge_info["check_n"]} | {fmt(judge_info["check_ece_raw"])} | '
                    f'{fmt(judge_info["check_ece_own"])} |')
            if has_pooled:
                line += f' {fmt(judge_info["check_ece_pooled"])} |'
            for other_name in group_names:
                if other_name == group_name:
                    line += " (자기) |"
                else:
                    line += f' {fmt(judge_info["check_ece_by"].get(other_name))} |'
            lines.append(line)
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


#----------------------------------------------------------------------
# 이미 모은 표본 파일만으로 그룹별 보정 (평가 run · obs · Jev 를 다시 부르지 않음 — GPU · 서버 없이)
#   => 그룹 없이 맞춘 전체 보정표도 같은 표본으로 다시 맞춰 비교 칸에 씀 (--fit 일 때)
# -in : config, samples_path = 'eval/calib/ar008_v4/samples.jsonl', out_name = 'ar016_group'
# -option : fit, group_by = 'set', names = 표 머리에 적을 run 이름 (없으면 표본의 run 이름들)
# -out: result:dict = {"out_dir","exit_code","groups","pooled_table"}
#----------------------------------------------------------------------
def run_group_calibration_from_file(config:dict, samples_path:str, out_name:str, fit:bool=False,
                                    group_by:str="set", names:list|None=None)->dict:
    assert samples_path, f'samples_path is empty'
    assert out_name, f'out_name is empty'
    calib_config = calib_settings(config=config)
    full_samples_path = project_path(config, samples_path)
    result:dict = {"out_dir": "", "exit_code": 0, "groups": {}, "pooled_table": None}
    if not os.path.isfile(full_samples_path):
        print(f'[error]jev-calib --group-by=>표본 파일 없음:{full_samples_path}')
        result["exit_code"] = 2
        return result
    out_dir = os.path.join(project_path(config, calib_config["out_dir"]), out_name)
    os.makedirs(out_dir, exist_ok=True)
    result["out_dir"] = out_dir

    # 1) 표본 읽기 · run 이름
    samples = read_jsonl(full_samples_path)
    if names is None or len(names) == 0:
        names = []
        for sample in samples:
            run_name = sample.get("run", "")
            if run_name and run_name not in names:
                names.append(run_name)

    # 2) 전체 보정표 (비교용, --fit 일 때) — 운영 보정표 경로에는 쓰지 않음
    pooled_table = None
    if fit:
        pooled_table = fit_calibration(config=config, samples=samples, names=names)
        with open(os.path.join(out_dir, "calibration.json"), "w", encoding="utf-8") as f:
            json.dump(pooled_table, f, ensure_ascii=False, indent=2)
    result["pooled_table"] = pooled_table

    # 3) 그룹별
    group_result = run_group_calibration(config=config, samples=samples, out_dir=out_dir, fit=fit, names=names,
                                         group_by=group_by, pooled_table=pooled_table)
    result["groups"] = group_result["groups"]
    return result


#==============================================================
# 12) 분포 감시 — eval jev-drift (정답 없이)
#==============================================================
#----------------------------------------------------------------------
# PSI (Population Stability Index) => Σ (실제 − 기준) · ln(실제 / 기준), 빈 구간은 PSI_EPS 로
# -in : expected = 기준 분포 비율 [10], actual = 지금 분포 비율 [10]
# -out: psi:float
#----------------------------------------------------------------------
def population_stability_index(expected:list, actual:list)->float:
    assert len(expected) == len(actual), f'histogram length differ'
    psi = 0.0
    for expected_ratio, actual_ratio in zip(expected, actual):
        safe_expected = max(expected_ratio, PSI_EPS)
        safe_actual = max(actual_ratio, PSI_EPS)
        psi += (safe_actual - safe_expected) * math.log(safe_actual / safe_expected)
    return psi


#----------------------------------------------------------------------
# 경보 수준
# -in : psi, n = 표본 수
# -out: level:str = 'insufficient' | 'ok' | 'warn' | 'alert'
#----------------------------------------------------------------------
def drift_level(psi:float, n:int)->str:
    if n < DRIFT_MIN_SAMPLES:
        return "insufficient"
    if psi >= PSI_ALERT:
        return "alert"
    if psi >= PSI_WARN:
        return "warn"
    return "ok"


#----------------------------------------------------------------------
# 최근 N일 obs span 읽기 (읽기 전용)
# -in : config, days = 7
# -out: spans_by_run:dict
#----------------------------------------------------------------------
def fetch_recent_spans(config:dict, days:int)->dict:
    obs_config = config.get("obs", {})
    uri = obs_config.get("uri") or config["mongo"]["uri"]
    since = datetime.datetime.now() - datetime.timedelta(days=days)
    client = MongoClient(uri)
    spans_by_run:dict = {}
    try:
        collection = client[obs_config.get("db", "agentic_rag_obs")].spans
        projection = {"run_id": 1, "stage": 1, "name": 1, "output": 1, "started_at": 1}
        query = {"started_at": {"$gte": since},
                 "$or": [{"stage": {"$in": SPAN_STAGES}}, {"name": {"$regex": "^jev\\."}}]}
        for span in collection.find(query, projection).sort([("run_id", 1), ("started_at", 1), ("_id", 1)]):
            spans_by_run.setdefault(span["run_id"], []).append(span)
    finally:
        client.close()
    return spans_by_run


#----------------------------------------------------------------------
# 분포 감시 => 최근 obs 의 판정별 원래 확률 분포를 보정표의 기준 분포와 비교
#   경보는 재보정 "검토" 신호일 뿐 보정표를 바꾸지 않는다 (plan 결정 8)
# -in : config, name = 결과 이름 (eval/calib/<name>/drift.json)
# -option : days = 7, calibration_path = 보정표 (default=[jev.calibration].file)
# -option : spans_by_run = 시험용 (주면 obs 를 읽지 않음)
# -out: result:dict = {"judges": {judge: {"n","psi","level","mean","ge_0_5"}}, "exit_code"}
#----------------------------------------------------------------------
def run_jev_drift(config:dict, name:str, days:int=7, calibration_path:str="", spans_by_run:dict|None=None)->dict:
    from .jev_judges import calibration_settings
    result:dict = {"judges": {}, "exit_code": 0, "days": days}

    # 1) 기준 분포 (보정표)
    if not calibration_path:
        _enabled, calibration_path = calibration_settings(config=config)
    calibration_path = project_path(config, calibration_path)
    if not calibration_path or not os.path.isfile(calibration_path):
        print(f'[error]jev-drift=>보정표(기준 분포) 없음:{calibration_path} — eval jev-calib --fit 먼저')
        result["exit_code"] = 2
        return result
    with open(calibration_path, encoding="utf-8") as f:
        table = json.load(f)
    result["calibration"] = calibration_path

    # 2) 최근 span → 판정별 원래 확률
    if spans_by_run is None:
        spans_by_run = fetch_recent_spans(config=config, days=days)
    probs_by_judge:dict = {}
    for spans in spans_by_run.values():
        for record in extract_span_records(spans=spans):
            probs_by_judge.setdefault(record["judge"], []).append(record["prob_raw"])
    result["runs"] = len(spans_by_run)

    # 3) PSI · 경보
    for judge_id, entry in sorted(table.get("judges", {}).items()):
        baseline = entry.get("baseline_hist")
        if not baseline:
            continue
        probs = probs_by_judge.get(judge_id, [])
        actual = histogram_of(probs)
        psi = population_stability_index(expected=baseline, actual=actual) if len(probs) > 0 else 0.0
        summary = {"n": len(probs), "psi": round(psi, 4), "level": drift_level(psi=psi, n=len(probs)),
                   "mean": float(np.mean(probs)) if len(probs) > 0 else None,
                   "ge_0_5": float(np.mean(np.asarray(probs) >= 0.5)) if len(probs) > 0 else None,
                   "baseline_n": entry.get("baseline_n")}
        result["judges"][judge_id] = summary

    # 4) 저장 · 출력
    calib_config = calib_settings(config=config)
    out_dir = os.path.join(project_path(config, calib_config["out_dir"]), name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "drift.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("=" * 80)
    print(f'*분포 감시:최근 {days}일 run {result["runs"]}개, 기준={calibration_path}')
    level_names = {"ok": "정상", "warn": "주의", "alert": "경보(재보정 검토)", "insufficient": "표본 부족"}
    for judge_id, summary in result["judges"].items():
        print(f'{judge_id:8s} n={summary["n"]:6d} PSI={summary["psi"]:.4f} → {level_names[summary["level"]]}')
    print(f'*저장:{os.path.join(out_dir, "drift.json")}')
    return result
