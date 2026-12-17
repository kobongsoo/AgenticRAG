#----------------------------------------------------------------------
# AR-012 Conformal 선택적 답변 1단계 단위 시험 — 서버 · DB 없이 돈다 (합성 J9 표본)
# - 대상 : arag_app.conformal (문항 묶기 · CRC 문턱 · 누출 방지 · 최소 표본 · 유지율 · 빈 응답률 · 재현성 · 보고서 · 제안)
# - 근거 : specs/AR-012-conformal-selective-answer/spec.md US1 · FR-001~006, tasks T003 · T005 · T006
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_conformal.py -q
#----------------------------------------------------------------------
import json
import math
import os
import random

from arag_adapters.jev import apply_calibration_map
from arag_app import conformal as conf
from arag_app.cli import parse_alphas


#######################################################################################################
# 합성 표본 만들기
#######################################################################################################
#----------------------------------------------------------------------
# J9 표본 한 줄
#----------------------------------------------------------------------
def j9(item_id:str, split:str, prob:float, label, run:str="r1", set_name:str="v2", round_no:int=0)->dict:
    return {"run": run, "run_id": f'rid_{run}', "item_id": item_id, "set": set_name, "split": split, "judge": "J9",
            "slice": {}, "round": round_no, "prob_raw": prob, "label": label}


#----------------------------------------------------------------------
# 손으로 계산하기 쉬운 보정용 문항 4개 (문항마다 답 1개)
#   A: 0.9(지지) · 0.5(미지지), B: 0.8(지지), C: 0.7(미지지), D: 0.95(지지)
#----------------------------------------------------------------------
def hand_items()->list:
    samples = [j9("A", "calib", 0.9, 1), j9("A", "calib", 0.5, 0), j9("B", "calib", 0.8, 1),
               j9("C", "calib", 0.7, 0), j9("D", "calib", 0.95, 1)]
    return conf.group_j9_by_item(samples=samples)


#----------------------------------------------------------------------
# 큰 합성 표본 — 문항 n 개 × run 3 회 × 문장 3개, 참 확률로 라벨을 뽑음 (확률 높을수록 지지)
#----------------------------------------------------------------------
def synthetic_samples(n_items:int=120, seed:int=3)->list:
    generator = random.Random(seed)
    samples:list = []
    for index in range(n_items):
        item_id = f'Q{index:03d}'
        split = "calib" if index % 3 == 0 else "check"     # 1/3 보정용, 나머지 확인용
        for run in ["a", "b", "c"]:
            for _ in range(3):
                prob = generator.uniform(0.3, 1.0)
                label = 1 if generator.random() < prob else 0
                if generator.random() < 0.15:                   # 15% 는 라벨 없음 (AC 사실과 매칭 안 됨)
                    label = None
                samples.append(j9(item_id, split, prob, label, run=run))
    return samples


#######################################################################################################
# T003 · T004 — 문항 묶기 · 손실
#######################################################################################################
def test_group_question_unit_merges_runs():
    samples = [j9("A", "calib", 0.9, 1, run="a"), j9("A", "calib", 0.4, 0, run="b"), j9("B", "check", 0.7, 1, run="a")]
    items = conf.group_j9_by_item(samples=samples, unit="question")
    assert len(items) == 2                                     # 같은 질문 A 의 두 run 답 → 한 문항
    assert len(items[0]["answers"]) == 2
    items_run = conf.group_j9_by_item(samples=samples, unit="run")
    assert len(items_run) == 3                                 # run 단위면 따로


def test_group_ignores_other_judges():
    samples = [j9("A", "calib", 0.9, 1), dict(j9("A", "calib", 0.1, 0), judge="J2")]
    items = conf.group_j9_by_item(samples=samples)
    assert len(items) == 1 and items[0]["answers"][0]["probs"] == [0.9]


def test_item_loss_averages_answers_and_skips_none():
    samples = [j9("A", "calib", 0.9, 1, run="a"), j9("A", "calib", 0.8, 0, run="a"),     # 답 a 손실 1/2
               j9("A", "calib", 0.9, 0, run="b"),                                        # 답 b 손실 1
               j9("A", "calib", 0.9, None, run="c")]                                     # 답 c 라벨 없음 → 빠짐
    item = conf.group_j9_by_item(samples=samples)[0]
    assert math.isclose(conf.item_loss(item=item, threshold=0.5), 0.75)
    assert conf.item_loss(item=item, threshold=0.95) == 0.0                              # 아무것도 안 통과 → 0


#######################################################################################################
# T005 — CRC 문턱
#######################################################################################################
def test_threshold_matches_hand_calculation():
    items = hand_items()
    # α=0.3 : inf~0.8 은 손실 0 → 보정 위험 1/5=0.2, 0.7 에서 C(미지지) 통과 → 4/5·0.25 + 0.2 = 0.4 > 0.3 → 문턱 0.8
    found = conf.conformal_threshold(items=items, alpha=0.3, min_items=1)
    assert found["threshold"] == 0.8
    assert found["calib_risk"] == 0.0
    assert math.isclose(found["adjusted_risk"], 0.2)
    # α=0.45 : 0.7 은 0.4 로 통과, 0.5 에서 A 손실 1/2 → 평균 0.375 → 0.3 + 0.2 = 0.5 > 0.45 → 문턱 0.7
    found = conf.conformal_threshold(items=items, alpha=0.45, min_items=1)
    assert found["threshold"] == 0.7
    assert math.isclose(found["calib_risk"], 0.25)


def test_threshold_all_filtered_when_top_is_wrong():
    samples = [j9("A", "calib", 0.99, 0)]
    for index in range(30):
        samples.append(j9(f'B{index}', "calib", 0.5, 1))
    items = conf.group_j9_by_item(samples=samples)
    # 맨 위 문장이 미지지 → 0.99 에서 손실 평균 1/31 → 31/32·(1/31) + 1/32 = 0.0625 > 0.05 → 모두 거름
    found = conf.conformal_threshold(items=items, alpha=0.05, min_items=1)
    assert math.isinf(found["threshold"])


def test_min_items_skip_with_reason():
    found = conf.conformal_threshold(items=hand_items(), alpha=0.1)        # 4 문항 < 30
    assert found["threshold"] is None
    assert "최소 30" in found["skipped"]
    found = conf.conformal_threshold(items=hand_items(), alpha=0.1, min_items=2)   # ⌈1/0.1⌉=10 > 4
    assert found["threshold"] is None and "최소 10" in found["skipped"]


def test_check_labels_do_not_change_threshold():
    samples = synthetic_samples()
    table_a = conf.conformal_table(samples=samples, alphas=[0.1, 0.2], rounds=50)
    flipped:list = []
    for sample in samples:
        copy = dict(sample)
        if copy["split"] == "check" and copy["label"] is not None:
            copy["label"] = 1 - copy["label"]                   # 확인용 라벨을 모두 뒤집어도
        flipped.append(copy)
    table_b = conf.conformal_table(samples=flipped, alphas=[0.1, 0.2], rounds=50)
    for row_a, row_b in zip(table_a["rows"], table_b["rows"]):
        assert row_a["threshold"] == row_b["threshold"]       # 문턱은 그대로 (보정용만 씀 — 누출 없음)
    assert table_a["rows"][0]["check"]["risk"] != table_b["rows"][0]["check"]["risk"]


def test_same_seed_same_table():
    samples = synthetic_samples()
    table_a = conf.conformal_table(samples=samples, alphas=[0.1, 0.15], rounds=200, seed=0)
    table_b = conf.conformal_table(samples=samples, alphas=[0.1, 0.15], rounds=200, seed=0)
    assert json.dumps(table_a, sort_keys=True) == json.dumps(table_b, sort_keys=True)


def test_crc_holds_on_exchangeable_synthetic():
    # 교환가능한 합성 표본에서는 확인용 위험이 α 근처 이하 (보장은 기대값이라 여유 0.05)
    samples = synthetic_samples(n_items=300, seed=11)
    table = conf.conformal_table(samples=samples, alphas=[0.1, 0.2], rounds=0)
    for row in table["rows"]:
        assert row["check"]["risk"] <= row["alpha"] + 0.05


def test_sentence_reference_threshold():
    # 합친 문장: 0.95(1) 0.9(1) 0.8(1) 0.7(0) 0.5(0) → 0.8 이상이면 미지지 0, 0.7 이상 1/4, 0.5 이상 2/5
    assert conf.sentence_reference_threshold(items=hand_items(), alpha=0.25) == 0.7
    assert conf.sentence_reference_threshold(items=hand_items(), alpha=0.1) == 0.8


#######################################################################################################
# T006 — 유지율 · 빈 응답률 (라벨 None 포함)
#######################################################################################################
def test_keep_and_empty_rate_include_unlabeled():
    samples = [j9("A", "check", 0.9, None, run="a"), j9("A", "check", 0.2, 1, run="a"),   # 답 a : 1/2 통과
               j9("A", "check", 0.3, None, run="b"),                                       # 답 b : 0 통과 → 빈 답
               j9("B", "check", 0.6, 0, run="a")]                                          # 답 c : 1 통과 (미지지)
    items = conf.group_j9_by_item(samples=samples)
    stats = conf.apply_stats(items=items, threshold=0.5)
    assert stats["n_items"] == 2 and stats["n_answers"] == 3 and stats["n_sentences"] == 4
    assert math.isclose(stats["keep_rate"], 2 / 4)
    assert math.isclose(stats["empty_rate"], 1 / 3)
    assert stats["sentence_risk"] == 1.0                    # 통과 라벨 문장 1개가 미지지
    # 문항 위험 : A 는 통과 라벨 문장 없음 → 0, B → 1 → 평균 0.5
    assert math.isclose(stats["risk"], 0.5)


def test_baseline_no_filter():
    baseline = conf.baseline_stats(samples=synthetic_samples())
    assert baseline["check"]["keep_rate"] == 1.0
    assert baseline["check"]["empty_rate"] == 0.0


#######################################################################################################
# US1 수락 3 · FR-006 — 원래 · 보정 확률 두 기준, 보고서 · 제안
#######################################################################################################
def write_samples(path:str, samples:list):
    with open(path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")


def test_run_conformal_without_table(tmp_path):
    samples_path = os.path.join(tmp_path, "samples.jsonl")
    write_samples(samples_path, synthetic_samples())
    config = {"_root": str(tmp_path), "jev": {"model": "jev-x"}}
    result = conf.run_conformal(config=config, samples_path=samples_path, out_dir=str(tmp_path / "out"), rounds=20)
    assert result["exit_code"] == 0
    assert "raw" in result["tables"] and "cal" not in result["tables"]
    assert result["missing_basis"]["cal"] == "보정표 없음"
    report = open(tmp_path / "out" / "conformal.md", encoding="utf-8").read()
    assert "원래 확률 기준 (raw)" in report and "보정 확률 기준 (cal) — 생략" in report


def test_run_conformal_with_table_and_suggest_idempotent(tmp_path):
    samples_path = os.path.join(tmp_path, "samples.jsonl")
    write_samples(samples_path, synthetic_samples())
    out_dir = tmp_path / "out"
    os.makedirs(out_dir)
    table = {"model": "jev-x", "judges": {"J9": {"method": "temperature", "params": {"T": 2.0}}}}
    with open(out_dir / "calibration.json", "w", encoding="utf-8") as f:
        json.dump(table, f)
    with open(out_dir / "suggest.toml", "w", encoding="utf-8") as f:
        f.write("# AR-008 제안\n[J9]\nsuggested = 0.5\n")
    config = {"_root": str(tmp_path), "jev": {"model": "jev-x"}}
    for _ in range(2):                                          # 두 번 돌려도 제안 블록은 하나
        result = conf.run_conformal(config=config, samples_path=samples_path, out_dir=str(out_dir), rounds=20)
    assert set(result["tables"].keys()) == {"raw", "cal"}
    # 온도 보정은 단조 → 보정 기준 문턱 = 원래 기준 문턱을 보정한 값, 위험도 같음
    for row_raw, row_cal in zip(result["tables"]["raw"]["rows"], result["tables"]["cal"]["rows"]):
        if row_raw["threshold"] is None:
            continue
        mapped = apply_calibration_map(method="temperature", params={"T": 2.0}, prob=row_raw["threshold"])
        assert math.isclose(mapped, row_cal["threshold"])
        assert math.isclose(row_raw["check"]["risk"], row_cal["check"]["risk"])
    suggest = open(out_dir / "suggest.toml", encoding="utf-8").read()
    assert suggest.count("[verify.conformal]") == 1
    assert "[J9]\nsuggested = 0.5" in suggest                    # AR-008 내용은 그대로
    assert 'basis = "cal"' in suggest


def test_table_model_mismatch_skips_cal(tmp_path):
    out_dir = tmp_path / "out"
    os.makedirs(out_dir)
    with open(out_dir / "calibration.json", "w", encoding="utf-8") as f:
        json.dump({"model": "old", "judges": {"J9": {"method": "temperature", "params": {"T": 2.0}}}}, f)
    table, path, reason = conf.find_calibration_table(config={"jev": {"model": "new"}}, out_dir=str(out_dir))
    assert table is None and "≠" in reason


def test_parse_alphas():
    assert parse_alphas("") is None
    assert parse_alphas("0.05, 0.1") == [0.05, 0.1]
