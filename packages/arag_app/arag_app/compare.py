#----------------------------------------------------------------------
# AR-014 평가 비교 신뢰구간 · 판정 프로토콜 — 두 실행 결과의 AC 차이가 진짜인지 판단
# - 입력 : eval/runs/<이름>.ac.json 의 items(문항별 ac · f1 · cos · type) + <이름>.jsonl 첫 줄의 set
#          (판정자 꼬리표가 붙은 채점은 <이름>.ac.<판정자>.json — 이름을 'RUN@판정자' 로 줌)
# - 계산 : 문항 단위 쌍대 부트스트랩(기본 1,000회 · 시드 0) 95% 구간 + 정확 부호 검정(이항, 비긴 문항 제외)
#          + 최소 검출 차이(MDE ≈ 2.8 × 차이 표준오차) → 판정 문구 (채택 가능 / 차이 없음 / 악화)
# - 출력 : eval/compare/<BASE>__vs__<NEW>/compare.json · compare.md (git 제외, 시각 없음 → 같은 입력이면 바이트 같음)
# - 판정자 일치도(P3) : 같은 판정 묶음을 두 판정자로 매긴 verdicts 두 벌의 사실 단위 일치율 · Cohen κ
#          → eval/compare/agree/<RUN>.json (compare 가 이 파일을 보고 κ 가 낮으면 "판정 불안정" 경고)
# - 설치 : numpy (packages/arag_app[calib] 에 들어 있음). scipy 는 쓰지 않음 (부호 검정은 math.comb 로 직접 계산)
# - 실행 : .venv/bin/python -m arag_app eval compare --name BASE[,BASE2,…] --vs NEW[,NEW2,…] [--metric ac]
#          .venv/bin/python -m arag_app eval agree --name RUN --judges claude,qwen4
# - 출처 : Efron & Tibshirani 1993 "An Introduction to the Bootstrap" (백분위 구간)
#          Cohen 1960 "A Coefficient of Agreement for Nominal Scales" (κ)
#          MARO(arXiv 2611.35619) — 판정 프로토콜에 따라 정확성이 뒤집힘 → 판정 방식(judge_input) 고정 · 기록
# - 근거 : specs/AR-014-eval-compare-bootstrap/spec.md · plan.md · tasks.md
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.compare import compare_runs, load_side, write_report
# base = load_side(runs_dir="eval/runs", names=["scout08bq4_r2_v2a", "scout08bq4_r2_v2b"])
# new = load_side(runs_dir="eval/runs", names=["v2claim1"])
# result = compare_runs(base=base, new=new, metric="ac", settings=compare_settings(config))
# paths = write_report(result=result, out_dir="eval/compare/x")
#--------------------------------------------------------------------------------
import json
import math
import os
import re

# [numpy] 는 paired_bootstrap · min_detectable_diff 안에서 가져옴 (pip install numpy)
# => evaluate.py 가 verdict_file_names 를 이 모듈에서 가져가므로, numpy 없는 환경에서도 import 는 되게

__all__ = ["CompareInputError", "compare_settings", "load_run_scores", "load_side", "pair_items",
           "paired_bootstrap", "sign_test", "min_detectable_diff", "verdict_of", "summarize_pairs",
           "compare_runs", "format_table", "write_report", "run_compare",
           "verdict_file_names", "load_verdicts", "align_facts", "cohen_kappa", "agreement", "run_agree"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
METRICS = ["ac", "f1", "cos"]           # 비교할 수 있는 문항 점수 (score_ac 가 문항마다 남기는 값)
JUDGE_INPUTS = ["answer", "answer_evidence"]   # 판정 입력 방식 : answer = 답만 보고 판정, answer_evidence = 답+근거 글
DEFAULT_JUDGE_INPUT = "answer"          # 기록이 없는 옛 결과는 모두 "답만" 판정이었음 (plan 위험과 대책)
TIE_EPS = 1e-9                          # |차이| 가 이보다 작으면 비김 (부호 검정에서 뺌)
MDE_FACTOR = 2.8                        # 최소 검출 차이 = 2.8 × 표준오차 (α=0.05 양측 1.96 + 검정력 0.8 의 0.84)

VERDICT_ADOPT = "채택 가능"             # 95% 구간 하한 > 0 (나중 쪽이 확실히 좋음)
VERDICT_WORSE = "악화"                  # 95% 구간 상한 < 0 (나중 쪽이 확실히 나쁨)
VERDICT_SAME = "차이 없음"              # 구간이 0 을 포함 (우연 범위 안)
VERDICT_FEW = "표본 부족"               # 유형별 문항이 min_type_items 보다 적음 (2~5문항 구간은 거의 한 점이라 판정이 무의미)

# [eval.compare] 가 없거나 키가 빠졌을 때 쓰는 코드 기본값 (config/ 는 아직 git 밖이라 코드 기본값만으로도 돌게)
COMPARE_DEFAULTS = {
    "rounds": 1000,                     # 부트스트랩 다시 뽑기 횟수 (1,000회 — 문항 200개도 1초 안)
    "seed": 0,                          # 다시 뽑기 시드 (같은 입력이면 늘 같은 숫자 — SC-003)
    "alpha": 0.05,                      # 0.05 → 95% 구간 (2.5% ~ 97.5% 백분위)
    "min_items": 20,                    # 공통 문항이 이보다 적으면 "표본 부족" 경고 (계산은 함)
    "min_type_items": 10,               # 유형별 문항이 이보다 적으면 그 유형 판정은 "표본 부족" (숫자는 보임)
    "max_missing_ratio": 0.3,           # 한쪽에만 있는 문항 비율이 이보다 크면 비교 거부 (--force 면 경고만)
    "require_sign_p": False,            # true 면 "채택 가능 / 악화" 에 부호 검정 p < alpha 도 함께 요구 (spec NEEDS CLARIFICATION 1)
    "min_kappa": 0.6,                   # 판정자 일치도 κ 가 이보다 낮으면 "판정 불안정" 경고 (P3)
    "default_judge": "claude",          # 꼬리표 없는 verdicts 파일을 매긴 판정자 이름 (eval agree --judges claude,qwen4)
    "fact_match_min": 0.35,             # 두 판정자의 사실 문장을 같은 사실로 볼 글자 2-gram 겹침(Dice) 문턱 (AR-008 J9 와 같은 값)
    "out_dir": "eval/compare",          # 결과 폴더 (git 제외)
}


#######################################################################################################
# 입력 오류 — 파일 없음 · 평가셋 / 판정 방식 불일치 → CLI 가 종료 코드 2 로 멈춤
#######################################################################################################
class CompareInputError(Exception):
    pass


#----------------------------------------------------------------------
# 비교 설정 읽기 => 코드 기본값 위에 [eval.compare] 를 덮음
# -in : config = load_config 결과
# -out: settings:dict = COMPARE_DEFAULTS 와 같은 키
#----------------------------------------------------------------------
def compare_settings(config:dict)->dict:
    settings = dict(COMPARE_DEFAULTS)
    eval_config = config.get("eval", {})
    settings.update(eval_config.get("compare", {}))
    return settings


#----------------------------------------------------------------------
# 프로젝트 폴더 기준 경로 (calibrate.project_path 와 같음 — pymongo 를 끌어오지 않으려고 따로 둠)
# -in : config, path = 'eval/compare'
# -out: absolute_path:str
#----------------------------------------------------------------------
def project_path(config:dict, path:str)->str:
    if not path or os.path.isabs(path):
        return path
    return os.path.join(config.get("_root", os.getcwd()), path)


#==============================================================
# 1) 입력 — 실행 결과 읽기 · 여러 회 평균 · 문항 짝짓기
#==============================================================
#----------------------------------------------------------------------
# 실행 결과 하나 읽기 => .ac.json(문항 점수 · 판정 방식) + .jsonl 첫 줄(평가셋 이름)
#   'RUN@qwen4' 처럼 판정자를 붙이면 <RUN>.ac.qwen4.json 을 읽음 (eval score --judge qwen4 결과)
# -in : runs_dir = 'eval/runs', name = 'a5_calc' 또는 'a5_calc@qwen4'
# -out: run:dict = {"name","set","judge_input","judge_input_recorded","judge","summary","items":{id:{ac,f1,cos,type}}}
#       파일이 없으면 CompareInputError (어떤 명령으로 채점하는지 안내)
#----------------------------------------------------------------------
def load_run_scores(runs_dir:str, name:str)->dict:
    assert name, f'name is empty'

    # 'RUN@판정자' 나누기
    run_name = name
    judge = ""
    if "@" in name:
        run_name, judge = name.split("@", 1)

    # 1) 채점 결과(.ac.json) — 없으면 채점 명령 안내
    if judge:
        ac_path = os.path.join(runs_dir, f'{run_name}.ac.{judge}.json')
    else:
        ac_path = os.path.join(runs_dir, f'{run_name}.ac.json')
    if not os.path.isfile(ac_path):
        how_to = f'eval packets --name {run_name} → 판정 → eval score --name {run_name}'
        if judge:
            how_to = how_to + f' --judge {judge}'
        raise CompareInputError(f'채점 결과 없음: {ac_path} — 먼저 채점하세요 ({how_to})')
    with open(ac_path, encoding="utf-8") as f:
        ac_data = json.load(f)
    summary = ac_data.get("summary", {})

    # 2) 평가셋 이름 — 실행 결과(.jsonl) 첫 줄의 set (없으면 빈 값, 불일치 검사에서 빠짐)
    set_name = ""
    jsonl_path = os.path.join(runs_dir, f'{run_name}.jsonl')
    if os.path.isfile(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                set_name = json.loads(line).get("set", "v2")
                break

    # 3) 판정 방식 — 기록 없는 옛 결과는 "답만" 으로 간주 (plan 위험과 대책)
    judge_input_recorded = "judge_input" in summary
    judge_input = summary.get("judge_input", DEFAULT_JUDGE_INPUT)

    run = {"name": name, "set": set_name, "judge_input": judge_input,
           "judge_input_recorded": judge_input_recorded, "judge": judge,
           "summary": summary, "items": ac_data.get("items", {})}
    return run


#----------------------------------------------------------------------
# 한쪽(기준 또는 비교) 읽기 => 여러 회 실행이면 공통 문항만 남기고 문항별 점수를 평균
#   (보고서 관례: 기준은 같은 설정 3회 a/b/c — 문항마다 3회 평균을 그 문항의 기준 점수로 씀)
# -in : runs_dir = 'eval/runs', names = ['scout08bq4_r2_v2a', 'scout08bq4_r2_v2b']
# -out: side:dict = {"names","set","sets","judge_input","judge_inputs","legacy_judge_input","run_means",
#                    "items":{id:{ac,f1,cos,type}},"dropped":int}
#----------------------------------------------------------------------
def load_side(runs_dir:str, names:list)->dict:
    assert len(names) > 0, f'names is empty'

    # 1) 실행마다 읽기
    runs:list = []
    for name in names:
        runs.append(load_run_scores(runs_dir=runs_dir, name=name))

    # 2) 모든 실행에 다 있는 문항만 (한 회라도 빠지면 평균이 기울어짐)
    common_ids = set(runs[0]["items"].keys())
    all_ids = set(runs[0]["items"].keys())
    for run in runs[1:]:
        common_ids = common_ids & set(run["items"].keys())
        all_ids = all_ids | set(run["items"].keys())

    # 3) 문항별 평균 (지표마다, None 은 빼고 평균 — 전부 None 이면 None)
    items:dict = {}
    for item_id in sorted(common_ids):
        averaged:dict = {"type": runs[0]["items"][item_id].get("type", "")}
        for metric in METRICS:
            values:list = []
            for run in runs:
                value = run["items"][item_id].get(metric)
                if value is not None:
                    values.append(float(value))
            if len(values) == 0:
                averaged[metric] = None
            else:
                averaged[metric] = sum(values) / len(values)
        items[item_id] = averaged

    # 4) 실행별 평균 (보고서의 "기준 a · b · c" 표시용, 공통 문항 기준)
    run_means:dict = {}
    for run in runs:
        run_means[run["name"]] = run_mean(items=run["items"], item_ids=sorted(common_ids))

    # 5) 평가셋 · 판정 방식 모음 (한쪽 안에서 섞이면 compare_runs 가 거부)
    sets = sorted(set(run["set"] for run in runs if run["set"]))                 # 빈 값 빼고 평가셋 이름들
    judge_inputs = sorted(set(run["judge_input"] for run in runs))               # 판정 방식들
    legacy_names = [run["name"] for run in runs if not run["judge_input_recorded"]]   # 판정 방식 기록 없는 실행

    side = {"names": list(names), "sets": sets, "set": sets[0] if len(sets) == 1 else "",
            "judge_inputs": judge_inputs, "judge_input": judge_inputs[0] if len(judge_inputs) == 1 else "",
            "legacy_judge_input": legacy_names, "run_means": run_means,
            "items": items, "dropped": len(all_ids) - len(common_ids)}
    return side


#----------------------------------------------------------------------
# 실행 하나의 지표별 평균 (주어진 문항만)
# -in : items = {id: {ac,f1,cos}}, item_ids = ['A001', …]
# -out: means:dict = {"ac": 0.84, "f1": …, "cos": …} (값이 없으면 None)
#----------------------------------------------------------------------
def run_mean(items:dict, item_ids:list)->dict:
    means:dict = {}
    for metric in METRICS:
        values:list = []
        for item_id in item_ids:
            value = items[item_id].get(metric)
            if value is not None:
                values.append(float(value))
        if len(values) == 0:
            means[metric] = None
        else:
            means[metric] = sum(values) / len(values)
    return means


#----------------------------------------------------------------------
# 같은 문항끼리 짝짓기 => 두 쪽 모두에 있고 점수가 None 이 아닌 문항만
# -in : base_items, new_items = {id: {ac,f1,cos,type}}, metric = 'ac'
# -out: pairs:dict = {"ids":[…], "base":[…], "new":[…], "types":[…],
#                     "base_only":int, "new_only":int, "none_skipped":int}
#----------------------------------------------------------------------
def pair_items(base_items:dict, new_items:dict, metric:str="ac")->dict:
    assert metric in METRICS, f'metric is wrong'
    pairs = {"ids": [], "base": [], "new": [], "types": [], "base_only": 0, "new_only": 0, "none_skipped": 0}

    base_ids = set(base_items.keys())
    new_ids = set(new_items.keys())
    pairs["base_only"] = len(base_ids - new_ids)       # 기준에만 있는 문항 수
    pairs["new_only"] = len(new_ids - base_ids)        # 비교에만 있는 문항 수

    for item_id in sorted(base_ids & new_ids):         # 정렬 → 늘 같은 순서 (재현성)
        base_value = base_items[item_id].get(metric)
        new_value = new_items[item_id].get(metric)
        if base_value is None or new_value is None:    # 점수 빈 문항은 빼고 수만 셈 (spec Edge Case)
            pairs["none_skipped"] += 1
            continue
        pairs["ids"].append(item_id)
        pairs["base"].append(float(base_value))
        pairs["new"].append(float(new_value))
        pairs["types"].append(base_items[item_id].get("type", "") or "(없음)")
    return pairs


#==============================================================
# 2) 통계 — 쌍대 부트스트랩 · 부호 검정 · 최소 검출 차이 · 판정 문구
#==============================================================
#----------------------------------------------------------------------
# 문항 단위 쌍대 부트스트랩 => 문항별 차이(나중 − 기준)를 문항 단위로 다시 뽑아 평균 차이의 구간
#   같은 문항의 기준 · 비교 점수가 한 쌍으로 같이 뽑힘 (차이를 뽑으니 자동으로 쌍대)
#   => 각 run 을 따로 뽑으면 문항 난이도 분산이 섞여 구간이 쓸데없이 넓어짐 (plan 결정 1)
# -in : diffs = [0.02, -0.01, …] (문항별 나중 − 기준)
# -option : rounds = 다시 뽑기 횟수 (default=1000), seed = 시드 (default=0), alpha = 0.05 → 95% 구간
# -out: (ci_low:float, ci_high:float) 백분위 구간. 문항이 없으면 (None, None)
#----------------------------------------------------------------------
def paired_bootstrap(diffs:list, rounds:int=1000, seed:int=0, alpha:float=0.05)->tuple:
    assert rounds > 0, f'rounds is wrong'
    assert 0 < alpha < 1, f'alpha is wrong'
    if len(diffs) == 0:
        return None, None

    import numpy as np                      # pip install numpy (선택 설치 [calib] 에 있음)
    diff_array = np.asarray(diffs, dtype=float)
    item_count = len(diff_array)

    # 1) 회차마다 문항 위치를 item_count 개 다시 뽑기 (복원 추출) → (rounds × item_count) 위치 표
    generator = np.random.default_rng(seed)                     # 시드 고정 → 늘 같은 위치 표
    picked_positions = generator.integers(0, item_count, size=(rounds, item_count))

    # 2) 회차별 평균 차이
    round_means = diff_array[picked_positions].mean(axis=1)

    # 3) 백분위 구간 (2.5% ~ 97.5%)
    low_percent = 100.0 * (alpha / 2)
    high_percent = 100.0 * (1 - alpha / 2)
    ci_low = float(np.percentile(round_means, low_percent))
    ci_high = float(np.percentile(round_means, high_percent))
    return ci_low, ci_high


#----------------------------------------------------------------------
# 정확 부호 검정 (양측, 이항 p=0.5) => 이긴 · 진 문항 수가 동전 던지기와 다른지
#   |차이| < TIE_EPS 은 비김으로 빼고 계산 (분포 가정 없음 — plan 결정 4)
# -in : diffs = [0.02, -0.01, 0.0, …]
# -out: (wins:int, losses:int, ties:int, p_value:float) — 이기고 진 문항이 없으면 p=1.0
#----------------------------------------------------------------------
def sign_test(diffs:list)->tuple:
    wins = 0
    losses = 0
    ties = 0
    for diff in diffs:
        if abs(diff) < TIE_EPS:
            ties += 1
        elif diff > 0:
            wins += 1
        else:
            losses += 1

    decided = wins + losses                 # 비김 뺀 문항 수
    if decided == 0:
        return wins, losses, ties, 1.0

    # 양측 p = 2 × P(X ≤ min(승, 패)), X ~ Binomial(decided, 0.5) — 1 을 넘으면 1
    smaller = min(wins, losses)
    tail_count = 0
    for k in range(smaller + 1):
        tail_count += math.comb(decided, k)
    p_value = 2.0 * tail_count / (2 ** decided)     # 정수로 세고 마지막에 나눔 → 큰 n 에서도 정확
    if p_value > 1.0:
        p_value = 1.0
    return wins, losses, ties, p_value


#----------------------------------------------------------------------
# 최소 검출 차이(MDE) 근사 => 2.8 × (차이 표준편차 / √n)
#   이 값보다 작은 개선은 이 표본으로 "있다" 고 말하기 어렵다 (α=0.05 양측, 검정력 0.8 — plan 결정 6)
# -in : diffs = 문항별 차이
# -out: mde:float (문항 2개 미만이면 None)
#----------------------------------------------------------------------
def min_detectable_diff(diffs:list):
    if len(diffs) < 2:
        return None
    import numpy as np                      # pip install numpy
    diff_array = np.asarray(diffs, dtype=float)
    standard_deviation = float(diff_array.std(ddof=1))          # 표본 표준편차
    standard_error = standard_deviation / math.sqrt(len(diffs))
    return MDE_FACTOR * standard_error


#----------------------------------------------------------------------
# 판정 문구 (spec FR-004) => 하한 > 0 "채택 가능", 상한 < 0 "악화", 그 밖 "차이 없음"
# -in : ci_low = -0.012, ci_high = 0.021
# -option : sign_p = 부호 검정 p, require_sign_p = True 면 p < alpha 도 만족해야 채택 / 악화 (default=False)
# -out: verdict:str
#----------------------------------------------------------------------
def verdict_of(ci_low, ci_high, sign_p:float=1.0, require_sign_p:bool=False, alpha:float=0.05)->str:
    if ci_low is None or ci_high is None:
        return VERDICT_SAME

    sign_ok = True                          # 부호 검정을 요구하지 않으면 늘 통과
    if require_sign_p:
        sign_ok = sign_p < alpha

    if ci_low > 0 and sign_ok:
        return VERDICT_ADOPT
    if ci_high < 0 and sign_ok:
        return VERDICT_WORSE
    return VERDICT_SAME


#----------------------------------------------------------------------
# 짝 점수 묶음 하나 요약 => 평균 · 차이 · 구간 · 승패무 · p · MDE · 판정
# -in : base_scores = [0.8, …], new_scores = [0.82, …] (같은 문항 순서)
# -option : rounds, seed, alpha, require_sign_p (compare_settings 값)
# -out: stats:dict = {"n","mean_base","mean_new","diff","ci_low","ci_high","wins","losses","ties","sign_p","mde","verdict"}
#----------------------------------------------------------------------
def summarize_pairs(base_scores:list, new_scores:list, rounds:int=1000, seed:int=0, alpha:float=0.05,
                    require_sign_p:bool=False)->dict:
    assert len(base_scores) == len(new_scores), f'pair length is wrong'

    # 문항별 차이 (나중 − 기준)
    diffs:list = []
    for base_score, new_score in zip(base_scores, new_scores):
        diffs.append(new_score - base_score)

    item_count = len(diffs)
    stats = {"n": item_count, "mean_base": None, "mean_new": None, "diff": None}
    if item_count > 0:
        stats["mean_base"] = sum(base_scores) / item_count
        stats["mean_new"] = sum(new_scores) / item_count
        stats["diff"] = sum(diffs) / item_count

    ci_low, ci_high = paired_bootstrap(diffs=diffs, rounds=rounds, seed=seed, alpha=alpha)
    wins, losses, ties, sign_p = sign_test(diffs=diffs)
    stats.update({"ci_low": ci_low, "ci_high": ci_high, "wins": wins, "losses": losses, "ties": ties,
                  "sign_p": sign_p, "mde": min_detectable_diff(diffs=diffs)})
    stats["verdict"] = verdict_of(ci_low=ci_low, ci_high=ci_high, sign_p=sign_p,
                                  require_sign_p=require_sign_p, alpha=alpha)
    return stats


#==============================================================
# 3) 비교 — 검사 · 전체 · 유형별
#==============================================================
#----------------------------------------------------------------------
# 두 쪽 비교 => 평가셋 · 판정 방식 · 빠진 문항 검사 → 전체 + 유형별 요약 → 경고
# -in : base = load_side 결과 (기준), new = load_side 결과 (나중/비교), metric = 'ac'
# -option : settings = compare_settings(config) (default=코드 기본값)
# -option : force = True 면 평가셋 · 판정 방식 · 빠진 문항 비율 문제를 경고로만 (default=False)
# -option : agreements = {run 이름: {"kappa":…}} — eval agree 결과, κ 낮으면 "판정 불안정" 경고
# -out: result:dict = plan Data model 의 ComparisonResult. 거부할 때는 CompareInputError
#----------------------------------------------------------------------
def compare_runs(base:dict, new:dict, metric:str="ac", settings:dict|None=None, force:bool=False,
                 agreements:dict|None=None)->dict:
    assert metric in METRICS, f'metric is wrong'
    if settings is None:
        settings = dict(COMPARE_DEFAULTS)
    warnings:list = []
    problems:list = []                      # 거부 사유 (force 면 경고로 옮김)

    # 1) 평가셋 검사 — 한쪽 안에서 섞였거나 두 쪽이 다르면 거부 (spec Edge Case)
    all_sets = sorted(set(base["sets"]) | set(new["sets"]))
    if len(all_sets) > 1:
        problems.append(f'평가셋이 다름: 기준 {base["sets"]} · 비교 {new["sets"]}')

    # 2) 판정 방식 검사 — 답만 / 답+근거가 섞이면 거부 (FR-010, MARO)
    all_judge_inputs = sorted(set(base["judge_inputs"]) | set(new["judge_inputs"]))
    if len(all_judge_inputs) > 1:
        problems.append(f'판정 방식이 다름: 기준 {base["judge_inputs"]} · 비교 {new["judge_inputs"]}')
    legacy_names:list = []                  # 판정 방식 기록 없는 실행 (자기 비교면 같은 이름이 두 번 — 한 번만)
    for legacy_name in base["legacy_judge_input"] + new["legacy_judge_input"]:
        if legacy_name not in legacy_names:
            legacy_names.append(legacy_name)
    if len(legacy_names) > 0:
        warnings.append(f'판정 방식 기록 없음 → "답만(answer)" 으로 간주: {", ".join(legacy_names)}')

    # 3) 짝짓기 · 빠진 문항 검사
    pairs = pair_items(base_items=base["items"], new_items=new["items"], metric=metric)
    n_common = len(pairs["ids"])
    largest_side = max(len(base["items"]), len(new["items"]), 1)
    missing_ratio = 1.0 - (n_common + pairs["none_skipped"]) / largest_side    # 한쪽에만 있는 문항 비율
    if pairs["base_only"] > 0 or pairs["new_only"] > 0:
        warnings.append(f'한쪽에만 있는 문항: 기준만 {pairs["base_only"]}개 · 비교만 {pairs["new_only"]}개 → 공통 문항만 비교')
    if missing_ratio > settings["max_missing_ratio"]:
        problems.append(f'빠진 문항 비율 {missing_ratio:.0%} > {settings["max_missing_ratio"]:.0%} (--limit 등으로 문항이 다름)')
    if base["dropped"] > 0 or new["dropped"] > 0:
        warnings.append(f'여러 회 실행 중 일부에만 있는 문항 제외: 기준 {base["dropped"]}개 · 비교 {new["dropped"]}개')
    if pairs["none_skipped"] > 0:
        warnings.append(f'{metric} 점수가 빈 문항 {pairs["none_skipped"]}개 제외')
    # 4) 거부 또는 경고 — 공통 문항이 없으면 --force 여도 계산할 것이 없으므로 늘 거부
    if n_common == 0:
        raise CompareInputError(" / ".join(problems + ['공통 문항이 없음']) + " — 비교할 수 없음")
    if len(problems) > 0:
        if not force:
            raise CompareInputError(" / ".join(problems) + " — 그래도 비교하려면 --force")
        for problem in problems:
            warnings.append(f'[--force] {problem}')
    if 0 < n_common < settings["min_items"]:
        warnings.append(f'표본 부족: 공통 문항 {n_common}개 < {settings["min_items"]}개 — 구간이 넓고 판정이 흔들릴 수 있음')

    # 5) 판정자 일치도 경고 (P3) — eval agree 결과가 있는 실행만
    for run_name, agreement_result in sorted((agreements or {}).items()):
        kappa = agreement_result.get("kappa")
        if kappa is not None and kappa < settings["min_kappa"]:
            warnings.append(f'판정 불안정: {run_name} 판정자 일치도 κ={kappa:.2f} < {settings["min_kappa"]}')

    # 6) 전체 요약
    stat_options = {"rounds": int(settings["rounds"]), "seed": int(settings["seed"]),
                    "alpha": float(settings["alpha"]), "require_sign_p": bool(settings["require_sign_p"])}
    overall = summarize_pairs(base_scores=pairs["base"], new_scores=pairs["new"], **stat_options)

    # 7) 유형별 요약 (참고 — 판정 문구는 전체 기준으로만 씀, plan 위험: 다중 비교)
    by_type:dict = {}
    type_names = sorted(set(pairs["types"]))
    for type_name in type_names:
        typed_base:list = []
        typed_new:list = []
        for position, item_type in enumerate(pairs["types"]):
            if item_type == type_name:
                typed_base.append(pairs["base"][position])
                typed_new.append(pairs["new"][position])
        type_stats = summarize_pairs(base_scores=typed_base, new_scores=typed_new, **stat_options)
        if type_stats["n"] < int(settings["min_type_items"]):     # 문항이 적은 유형은 판정 문구 대신 "표본 부족"
            type_stats["verdict"] = VERDICT_FEW
        by_type[type_name] = type_stats

    # 8) 결과 (시각 · 경로는 넣지 않음 → 같은 입력이면 같은 파일)
    result = {"base": base["names"], "new": new["names"], "set": "+".join(all_sets), "metric": metric,
              "judge_input": "+".join(all_judge_inputs),
              "n_common": n_common, "n_base_only": pairs["base_only"], "n_new_only": pairs["new_only"],
              "n_none_skipped": pairs["none_skipped"],
              "base_run_means": base["run_means"], "new_run_means": new["run_means"],
              "rounds": stat_options["rounds"], "seed": stat_options["seed"], "alpha": stat_options["alpha"],
              "require_sign_p": stat_options["require_sign_p"],
              "by_type": by_type, "warnings": warnings}
    result.update(overall)          # 전체 값은 맨 위 키로 (mean_base · diff · ci_low · verdict …)
    return result


#==============================================================
# 4) 출력 — 표 · 파일
#==============================================================
#----------------------------------------------------------------------
# 숫자 표시 => 소수 3자리, 부호 붙임 선택, -0.000 은 0.000 으로
# -in : value = -0.0004, signed = True
# -out: text:str = '+0.000'
#----------------------------------------------------------------------
def fmt(value, signed:bool=False, digits:int=3)->str:
    if value is None:
        return "—"
    rounded = round(float(value), digits)
    if rounded == 0:
        rounded = 0.0                       # -0.0 → 0.0
    if signed:
        return f'{rounded:+.{digits}f}'
    return f'{rounded:.{digits}f}'


#----------------------------------------------------------------------
# p 값 표시 => 0.001 미만은 '<0.001'
#----------------------------------------------------------------------
def fmt_p(value)->str:
    if value is None:
        return "—"
    if value < 0.001:
        return "<0.001"
    return f'{value:.3f}'


#----------------------------------------------------------------------
# 요약 한 줄 → 표 줄
# -in : label = '전체', stats = summarize_pairs 결과, reference_only = 유형별이면 True (판정에 '(참고)')
# -out: row:str = '| 전체 | 90 | 0.843 | 0.842 | −0.001 | [−0.012, +0.010] | 21/27/42 | 0.47 | 차이 없음 |'
#----------------------------------------------------------------------
def table_row(label:str, stats:dict, reference_only:bool=False)->str:
    interval = f'[{fmt(stats["ci_low"], signed=True)}, {fmt(stats["ci_high"], signed=True)}]'
    win_loss_tie = f'{stats["wins"]}/{stats["losses"]}/{stats["ties"]}'
    verdict = stats["verdict"]
    if reference_only:
        verdict = f'({verdict})'
    cells = [label, str(stats["n"]), fmt(stats["mean_base"]), fmt(stats["mean_new"]), fmt(stats["diff"], signed=True),
             interval, win_loss_tie, fmt_p(stats["sign_p"]), fmt(stats["mde"]), verdict]
    return "| " + " | ".join(cells) + " |"


#----------------------------------------------------------------------
# 사람이 읽는 표 (콘솔 · compare.md 공통)
# -in : result = compare_runs 결과
# -out: text:str (마크다운)
#----------------------------------------------------------------------
def format_table(result:dict)->str:
    lines:list = []
    metric_name = result["metric"].upper()
    lines.append(f'- 기준: {", ".join(result["base"])}')
    lines.append(f'- 비교: {", ".join(result["new"])}')
    lines.append(f'- 평가셋: {result["set"] or "(알 수 없음)"} · 지표: {metric_name} · 판정 방식: {result["judge_input"]}'
                 f' · 다시 뽑기 {result["rounds"]}회 · 시드 {result["seed"]}')

    # 실행별 평균 (여러 회일 때 회차 사이 흔들림을 같이 보이게)
    for side_key, side_label in [("base_run_means", "기준"), ("new_run_means", "비교")]:
        run_means = result[side_key]
        if len(run_means) > 1:
            parts:list = []
            for run_name, means in run_means.items():
                parts.append(f'{run_name} {fmt(means.get(result["metric"]))}')
            lines.append(f'- {side_label} 회차별 {metric_name}: ' + " · ".join(parts) + ' (문항별로 평균해 씀)')
    lines.append("")

    # 표
    lines.append("| 구분 | n | 기준 | 비교 | 차이 | 95% 구간 | 승/패/무 | 부호 p | MDE | 판정 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    lines.append(table_row(label="**전체**", stats=result))
    for type_name, stats in result["by_type"].items():
        lines.append(table_row(label=type_name, stats=stats, reference_only=True))
    lines.append("")

    # 판정 설명 · MDE 문장
    lines.append(f'**판정: {result["verdict"]}** — {verdict_reason(result)}')
    if result["mde"] is not None:
        lines.append(f'- 최소 검출 차이(MDE) ≈ {fmt(result["mde"])} — 이보다 작은 개선은 이 표본으로 가려낼 수 없음'
                     f' (지금 차이 {fmt(result["diff"], signed=True)})')
    lines.append('- 유형별 판정은 괄호 = 참고용 (여러 구간을 보면 우연히 하나쯤 0 을 벗어날 수 있음 — 채택 판단은 전체 줄로)')
    lines.append('- 승/패/무 = 비교 쪽이 문항 점수가 높은/낮은/같은 문항 수, 부호 p = 비긴 문항을 뺀 정확 이항 검정(양측)')

    # 경고
    if len(result["warnings"]) > 0:
        lines.append("")
        lines.append("**경고**")
        for warning in result["warnings"]:
            lines.append(f'- ⚠ {warning}')
    return "\n".join(lines) + "\n"


#----------------------------------------------------------------------
# 판정 이유 한 문장
# -in : result = compare_runs 결과 (전체 값)
# -out: reason:str
#----------------------------------------------------------------------
def verdict_reason(result:dict)->str:
    interval = f'[{fmt(result["ci_low"], signed=True)}, {fmt(result["ci_high"], signed=True)}]'
    if result["verdict"] == VERDICT_ADOPT:
        return f'95% 구간 {interval} 의 하한이 0 보다 큼 → 비교 쪽이 좋아졌다고 볼 수 있음'
    if result["verdict"] == VERDICT_WORSE:
        return f'95% 구간 {interval} 의 상한이 0 보다 작음 → 비교 쪽이 나빠짐'
    reason = f'95% 구간 {interval} 이 0 을 포함 → 우연 범위 안'
    if result.get("require_sign_p") and result["ci_low"] is not None:
        is_outside_zero = result["ci_low"] > 0 or result["ci_high"] < 0
        if is_outside_zero:
            reason = f'95% 구간 {interval} 은 0 밖이지만 부호 p {fmt_p(result["sign_p"])} ≥ {result["alpha"]} (require_sign_p)'
    return reason


#----------------------------------------------------------------------
# 결과 파일 쓰기 => compare.json (키 정렬 · 시각 없음) + compare.md
# -in : result = compare_runs 결과, out_dir = 'eval/compare/a__vs__b'
# -out: paths:list = [json 경로, md 경로]
#----------------------------------------------------------------------
def write_report(result:dict, out_dir:str)->list:
    assert out_dir, f'out_dir is empty'
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, "compare.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True)     # 키 정렬 → 바이트 단위 재현 (SC-003)
        f.write("\n")

    md_path = os.path.join(out_dir, "compare.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f'# 평가 비교 — {"+".join(result["base"])} vs {"+".join(result["new"])}\n\n')
        f.write(format_table(result))
    return [json_path, md_path]


#----------------------------------------------------------------------
# 결과 폴더 이름 => 'a+b__vs__c' (판정자 '@' 는 '-' 로)
# -in : base_names = ['a','b'], new_names = ['c']
# -out: folder_name:str
#----------------------------------------------------------------------
def default_out_name(base_names:list, new_names:list)->str:
    folder_name = "+".join(base_names) + "__vs__" + "+".join(new_names)
    return folder_name.replace("@", "-").replace("/", "_")


#----------------------------------------------------------------------
# eval compare 명령 본체 => 읽기 → 비교 → 표 출력 → 파일
# -in : config, base_names = ['scout08bq4_r2_v2a', …], new_names = ['v2claim1', …]
# -option : metric = 'ac' | 'f1' | 'cos' (default='ac'), rounds · seed = None 이면 설정값
# -option : force = 평가셋 · 판정 방식 · 빠진 문항 문제를 경고로만, out_name = 결과 폴더 이름 (default=자동)
# -out: result:dict = {"exit_code":0|2, "comparison":…, "paths":[…], "error":str}
#----------------------------------------------------------------------
def run_compare(config:dict, base_names:list, new_names:list, metric:str="ac", rounds=None, seed=None,
                force:bool=False, out_name:str="")->dict:
    assert len(base_names) > 0, f'base_names is empty'
    assert len(new_names) > 0, f'new_names is empty'
    settings = compare_settings(config=config)
    if rounds:                              # 명령줄 값이 있으면 설정보다 먼저
        settings["rounds"] = int(rounds)
    if seed is not None:
        settings["seed"] = int(seed)
    runs_dir = config["eval"]["runs_dir"]
    outcome:dict = {"exit_code": 0, "comparison": None, "paths": [], "error": ""}

    try:
        # 1) 읽기
        base = load_side(runs_dir=runs_dir, names=base_names)
        new = load_side(runs_dir=runs_dir, names=new_names)

        # 2) 판정자 일치도 기록 (eval agree 결과가 있으면)
        agreements = load_agreements(config=config, settings=settings, names=base_names + new_names)

        # 3) 비교
        comparison = compare_runs(base=base, new=new, metric=metric, settings=settings, force=force,
                                  agreements=agreements)
    except CompareInputError as e:
        print(f'[error][eval compare] {e}')
        outcome["exit_code"] = 2
        outcome["error"] = str(e)
        return outcome

    # 4) 출력 · 저장
    out_dir = os.path.join(project_path(config, settings["out_dir"]), out_name or default_out_name(base_names, new_names))
    paths = write_report(result=comparison, out_dir=out_dir)
    print(format_table(comparison))
    print(f'*비교 저장:{paths[0]}')
    print(f'*표 저장:{paths[1]}')
    outcome["comparison"] = comparison
    outcome["paths"] = paths
    return outcome


#==============================================================
# 5) 판정자 일치도 (P3) — 같은 묶음을 두 판정자로 매긴 verdicts 두 벌
#==============================================================
#----------------------------------------------------------------------
# verdicts 파일 이름 고르기
#   기본 판정자(꼬리표 없음) : verdicts_<RUN>_*.jsonl 중 'verdicts_<RUN>__' 로 시작하지 않는 것
#                             (기존 관례 그대로 — _01 · _new1 · _reuse 같은 꼬리도 다 기본 판정)
#   다른 판정자 <J>          : verdicts_<RUN>__<J>_*.jsonl  (밑줄 두 개 — 기존 '_new1' 등과 헷갈리지 않게)
# -in : file_names = os.listdir('eval/ac'), name = 'v2_base', judge = '' 또는 'qwen4'
# -out: selected:list = 정렬된 파일 이름
#----------------------------------------------------------------------
def verdict_file_names(file_names:list, name:str, judge:str="")->list:
    assert name, f'name is empty'
    selected:list = []
    tagged_prefix = f'verdicts_{name}__'            # 판정자 꼬리표 파일 머리
    for file_name in sorted(file_names):
        if not file_name.endswith(".jsonl"):
            continue
        if judge:
            if file_name.startswith(f'{tagged_prefix}{judge}_'):
                selected.append(file_name)
        else:
            is_default_file = file_name.startswith(f'verdicts_{name}_')
            is_tagged_file = file_name.startswith(tagged_prefix)
            if is_default_file and not is_tagged_file:
                selected.append(file_name)
    return selected


#----------------------------------------------------------------------
# 한 판정자의 verdicts 읽기 => 문항 id → {"tp","fp","fn"}
#   pid 가 '<RUN>-' 로 시작하는 줄만 (이름이 겹치는 다른 실행 'a5_calc_r2' 판정이 섞이지 않게)
# -in : ac_dir = 'eval/ac', name = 'v2_base', judge = '' | 'qwen4'
# -out: verdicts:dict = {'A001': {"tp":[…],"fp":[…],"fn":[…]}}
#----------------------------------------------------------------------
def load_verdicts(ac_dir:str, name:str, judge:str="")->dict:
    verdicts:dict = {}
    if not os.path.isdir(ac_dir):
        return verdicts
    pid_prefix = f'{name}-'
    for file_name in verdict_file_names(file_names=os.listdir(ac_dir), name=name, judge=judge):
        with open(os.path.join(ac_dir, file_name), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                verdict = json.loads(line)
                pid = verdict.get("pid", "")
                if not pid.startswith(pid_prefix):
                    continue
                verdicts[pid[len(pid_prefix):]] = verdict
    return verdicts


#----------------------------------------------------------------------
# 비교용 글 정리 => 공백 · 문장부호를 지우고 소문자
# -in : text = '경조휴가는 5일이다.'
# -out: cleaned:str = '경조휴가는5일이다'
#----------------------------------------------------------------------
CLEAN_PATTERN = re.compile(r"[\s\.,·:;\"'`()\[\]{}!?~\-]+")     # 지울 공백 · 문장부호


def clean_statement(text:str)->str:
    return CLEAN_PATTERN.sub("", text or "").lower()


#----------------------------------------------------------------------
# 글자 2-gram 겹침 (Dice) => 2·|A∩B| / (|A|+|B|)
# -in : text_a, text_b (정리된 글)
# -out: score:float 0~1
#----------------------------------------------------------------------
def dice_bigram(text_a:str, text_b:str)->float:
    bigrams_a:list = []
    for position in range(len(text_a) - 1):
        bigrams_a.append(text_a[position:position + 2])
    bigrams_b:list = []
    for position in range(len(text_b) - 1):
        bigrams_b.append(text_b[position:position + 2])
    if len(bigrams_a) == 0 or len(bigrams_b) == 0:
        if text_a and text_a == text_b:     # 한 글자짜리 같은 문장
            return 1.0
        return 0.0

    # 겹치는 2-gram 수 (중복 고려)
    remaining:dict = {}
    for bigram in bigrams_b:
        remaining[bigram] = remaining.get(bigram, 0) + 1
    overlap = 0
    for bigram in bigrams_a:
        if remaining.get(bigram, 0) > 0:
            overlap += 1
            remaining[bigram] -= 1
    return 2.0 * overlap / (len(bigrams_a) + len(bigrams_b))


#----------------------------------------------------------------------
# 한 문항의 사실 맞추기 => 판정자 A · B 의 사실 문장을 겹침이 큰 짝부터 하나씩 묶음 (탐욕)
#   라벨 : tp = 맞음(정답 사실이 답에 있음), fn = 없음(정답 사실이 답에 빠짐), fp = 틀림(정답에 없는 주장)
#   짝이 없는 사실은 상대 라벨 'none' (한 판정자만 그 사실을 셈)
# -in : verdict_a, verdict_b = {"tp":[{"statement":…}],"fp":[…],"fn":[…]}
# -option : match_min = 같은 사실로 볼 Dice 문턱 (default=0.35)
# -out: pairs:list = [{"a":"tp","b":"fn","a_text":…,"b_text":…}, …]
#----------------------------------------------------------------------
def align_facts(verdict_a:dict, verdict_b:dict, match_min:float=0.35)->list:
    facts_a = facts_of(verdict_a)
    facts_b = facts_of(verdict_b)

    # 1) 가능한 모든 짝의 겹침 점수
    candidates:list = []
    for index_a, fact_a in enumerate(facts_a):
        for index_b, fact_b in enumerate(facts_b):
            score = dice_bigram(fact_a["clean"], fact_b["clean"])
            if score >= match_min:
                candidates.append((score, index_a, index_b))
    # 겹침 큰 순, 같으면 위치 순 (늘 같은 결과)
    candidates.sort(key=lambda candidate: (-candidate[0], candidate[1], candidate[2]))

    # 2) 탐욕으로 하나씩 묶기
    used_a:set = set()
    used_b:set = set()
    pairs:list = []
    for score, index_a, index_b in candidates:
        if index_a in used_a or index_b in used_b:
            continue
        used_a.add(index_a)
        used_b.add(index_b)
        pairs.append({"a": facts_a[index_a]["label"], "b": facts_b[index_b]["label"],
                      "a_text": facts_a[index_a]["text"], "b_text": facts_b[index_b]["text"]})

    # 3) 짝 없는 사실
    for index_a, fact_a in enumerate(facts_a):
        if index_a not in used_a:
            pairs.append({"a": fact_a["label"], "b": "none", "a_text": fact_a["text"], "b_text": ""})
    for index_b, fact_b in enumerate(facts_b):
        if index_b not in used_b:
            pairs.append({"a": "none", "b": fact_b["label"], "a_text": "", "b_text": fact_b["text"]})
    return pairs


#----------------------------------------------------------------------
# verdict 한 줄의 사실 목록
# -in : verdict = {"tp":[{"statement":…}],"fp":[…],"fn":[…]}
# -out: facts:list = [{"label":"tp","text":…,"clean":…}, …]
#----------------------------------------------------------------------
def facts_of(verdict:dict)->list:
    facts:list = []
    for label in ["tp", "fn", "fp"]:
        for fact in verdict.get(label, []) or []:
            if isinstance(fact, dict):
                text = fact.get("statement", "")
            else:
                text = str(fact)
            facts.append({"label": label, "text": text, "clean": clean_statement(text)})
    return facts


#----------------------------------------------------------------------
# Cohen κ => (관측 일치 − 우연 일치) / (1 − 우연 일치)
# -in : labels_a, labels_b = ['tp','fn',…] (같은 길이)
# -out: (agree_rate:float, kappa:float) — 표본 없으면 (None, None), 우연 일치 1 이면 κ=1(완전 일치) 또는 0
#----------------------------------------------------------------------
def cohen_kappa(labels_a:list, labels_b:list)->tuple:
    assert len(labels_a) == len(labels_b), f'labels length is wrong'
    total = len(labels_a)
    if total == 0:
        return None, None

    # 1) 관측 일치
    same_count = 0
    for label_a, label_b in zip(labels_a, labels_b):
        if label_a == label_b:
            same_count += 1
    observed = same_count / total

    # 2) 우연 일치 = Σ (A 의 라벨 비율 × B 의 라벨 비율)
    categories = sorted(set(labels_a) | set(labels_b))
    expected = 0.0
    for category in categories:
        share_a = labels_a.count(category) / total
        share_b = labels_b.count(category) / total
        expected += share_a * share_b

    if expected >= 1.0:                     # 두 판정자가 모두 한 라벨만 씀
        if observed >= 1.0:
            return observed, 1.0
        return observed, 0.0
    kappa = (observed - expected) / (1.0 - expected)
    return observed, kappa


#----------------------------------------------------------------------
# 판정자 일치도 계산 (spec FR-012)
# -in : verdicts_a, verdicts_b = load_verdicts 결과 두 벌, judges = ['claude','qwen4'], name = 'v2_base'
# -option : match_min = 사실 짝 Dice 문턱
# -out: result:dict = {"name","judges","n_items","n_items_a_only","n_items_b_only","n_facts","agree_rate","kappa",
#                      "f1_mean_abs_diff","confusion":{"tp|fn":3,…},"disagreements":[{"item_id","a","b","a_text","b_text"}]}
#----------------------------------------------------------------------
def agreement(verdicts_a:dict, verdicts_b:dict, judges:list, name:str, match_min:float=0.35)->dict:
    common_ids = sorted(set(verdicts_a.keys()) & set(verdicts_b.keys()))

    labels_a:list = []
    labels_b:list = []
    confusion:dict = {}
    disagreements:list = []
    f1_diffs:list = []
    for item_id in common_ids:
        # 사실 단위 짝
        for pair in align_facts(verdict_a=verdicts_a[item_id], verdict_b=verdicts_b[item_id], match_min=match_min):
            labels_a.append(pair["a"])
            labels_b.append(pair["b"])
            confusion_key = f'{pair["a"]}→{pair["b"]}'      # 표에서 '|' 가 칸을 나누지 않게 '→'
            confusion[confusion_key] = confusion.get(confusion_key, 0) + 1
            if pair["a"] != pair["b"]:
                disagreements.append({"item_id": item_id, "a": pair["a"], "b": pair["b"],
                                      "a_text": pair["a_text"], "b_text": pair["b_text"]})
        # 문항 F1 차이 (보조 지표)
        f1_diffs.append(abs(verdict_f1(verdicts_a[item_id]) - verdict_f1(verdicts_b[item_id])))

    agree_rate, kappa = cohen_kappa(labels_a=labels_a, labels_b=labels_b)
    f1_mean_abs_diff = None
    if len(f1_diffs) > 0:
        f1_mean_abs_diff = sum(f1_diffs) / len(f1_diffs)

    result = {"name": name, "judges": list(judges), "n_items": len(common_ids),
              "n_items_a_only": len(set(verdicts_a.keys()) - set(verdicts_b.keys())),
              "n_items_b_only": len(set(verdicts_b.keys()) - set(verdicts_a.keys())),
              "n_facts": len(labels_a), "agree_rate": agree_rate, "kappa": kappa,
              "f1_mean_abs_diff": f1_mean_abs_diff, "match_min": match_min,
              "confusion": dict(sorted(confusion.items())), "disagreements": disagreements}
    return result


#----------------------------------------------------------------------
# 사실 F1 (evaluate.fact_f1 과 같은 식 — evaluate 를 가져오면 임베딩 어댑터까지 끌려와서 따로 둠)
#----------------------------------------------------------------------
def verdict_f1(verdict:dict)->float:
    tp = len(verdict.get("tp", []) or [])
    fp = len(verdict.get("fp", []) or [])
    fn = len(verdict.get("fn", []) or [])
    denominator = tp + 0.5 * (fp + fn)
    if denominator == 0:
        return 0.0
    return tp / denominator


#----------------------------------------------------------------------
# 저장된 일치도 읽기 (compare 가 "판정 불안정" 경고에 씀)
# -in : config, settings, names = ['v2_base', 'v2_new@qwen4']
# -out: agreements:dict = {run 이름: agreement 결과}
#----------------------------------------------------------------------
def load_agreements(config:dict, settings:dict, names:list)->dict:
    agreements:dict = {}
    agree_dir = os.path.join(project_path(config, settings["out_dir"]), "agree")
    for name in names:
        run_name = name.split("@", 1)[0]
        path = os.path.join(agree_dir, f'{run_name}.json')
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                agreements[run_name] = json.load(f)
    return agreements


#----------------------------------------------------------------------
# eval agree 명령 본체 => 두 판정자 verdicts 읽기 → 일치도 → 표 출력 → eval/compare/agree/<RUN>.json · .md
# -in : config, name = 'v2_base', judges = ['claude', 'qwen4'] (default_judge 이름이면 꼬리표 없는 파일)
# -out: outcome:dict = {"exit_code":0|2, "agreement":…, "paths":[…], "error":str}
#----------------------------------------------------------------------
def run_agree(config:dict, name:str, judges:list)->dict:
    assert name, f'name is empty'
    outcome:dict = {"exit_code": 0, "agreement": None, "paths": [], "error": ""}
    if len(judges) != 2:
        outcome["exit_code"] = 2
        outcome["error"] = f'--judges 는 판정자 두 명 (예: claude,qwen4), 지금:{judges}'
        print(f'[error][eval agree] {outcome["error"]}')
        return outcome

    settings = compare_settings(config=config)
    ac_dir = os.path.join(os.path.dirname(config["eval"]["runs_dir"]), "ac")

    # 1) 판정자별 verdicts — 기본 판정자 이름이면 꼬리표 없는 파일
    verdict_sets:list = []
    for judge in judges:
        file_judge = judge
        if judge == settings["default_judge"]:
            file_judge = ""
        verdicts = load_verdicts(ac_dir=ac_dir, name=name, judge=file_judge)
        if len(verdicts) == 0:
            pattern = f'verdicts_{name}__{file_judge}_NN.jsonl' if file_judge else f'verdicts_{name}_NN.jsonl'
            outcome["exit_code"] = 2
            outcome["error"] = f'판정 없음: {judge} ({os.path.join(ac_dir, pattern)})'
            print(f'[error][eval agree] {outcome["error"]}')
            return outcome
        verdict_sets.append(verdicts)

    # 2) 일치도
    result = agreement(verdicts_a=verdict_sets[0], verdicts_b=verdict_sets[1], judges=judges, name=name,
                       match_min=float(settings["fact_match_min"]))
    result["min_kappa"] = settings["min_kappa"]
    result["stable"] = result["kappa"] is not None and result["kappa"] >= settings["min_kappa"]

    # 3) 저장
    agree_dir = os.path.join(project_path(config, settings["out_dir"]), "agree")
    os.makedirs(agree_dir, exist_ok=True)
    json_path = os.path.join(agree_dir, f'{name}.json')
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    md_path = os.path.join(agree_dir, f'{name}.md')
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(format_agreement(result))
    print(format_agreement(result))
    print(f'*일치도 저장:{json_path}')
    outcome["agreement"] = result
    outcome["paths"] = [json_path, md_path]
    return outcome


#----------------------------------------------------------------------
# 일치도 표 (사람이 읽는 것)
# -in : result = agreement 결과
# -out: text:str
#----------------------------------------------------------------------
def format_agreement(result:dict)->str:
    judge_a, judge_b = result["judges"]
    lines = [f'# 판정자 일치도 — {result["name"]} ({judge_a} vs {judge_b})', "",
             f'- 공통 문항 {result["n_items"]}개 (한쪽만: {judge_a} {result["n_items_a_only"]} · {judge_b} {result["n_items_b_only"]})',
             f'- 사실 {result["n_facts"]}개 · 일치율 {fmt(result["agree_rate"])} · Cohen κ {fmt(result["kappa"])}'
             f' (기준 {result["min_kappa"]} — {"안정" if result["stable"] else "**판정 불안정**"})',
             f'- 문항 사실 F1 평균 차이 {fmt(result["f1_mean_abs_diff"])}',
             f'- 라벨: tp=맞음 · fn=없음(빠짐) · fp=틀림 · none=상대 판정자에 같은 사실 없음 (글자 2-gram Dice ≥ {result["match_min"]} 로 짝)',
             "", "| A \\ B | 건수 |", "|---|---|"]
    for key, count in result["confusion"].items():
        lines.append(f'| {key} | {count} |')
    lines.append("")
    lines.append(f'불일치 {len(result["disagreements"])}건 (앞 30건)')
    lines.append("")
    for disagreement in result["disagreements"][:30]:
        lines.append(f'- {disagreement["item_id"]}: {judge_a}={disagreement["a"]} 「{disagreement["a_text"]}」'
                     f' / {judge_b}={disagreement["b"]} 「{disagreement["b_text"]}」')
    return "\n".join(lines) + "\n"
