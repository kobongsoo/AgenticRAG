#----------------------------------------------------------------------
# AR-016 문서군(평가셋)별 Jev 보정표 시험 — 서버 · DB · GPU 없이 돈다 (합성 확률 표본)
# - 대상 : arag_app.calibrate (run_group_calibration · group_split_of · run_jev_calib 의 group_by 옵션)
# - 근거 : specs/AR-016-evalset-expansion-review-labels/spec.md US2 · FR-004 · FR-005 · SC-004, tasks T011
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_calib_group.py -q
# - numpy · scipy 가 없는 환경에서는 건너뜀 (선택 설치 — packages/arag_app[calib])
#----------------------------------------------------------------------
import json
import math
import os
import random

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from arag_app import calibrate as calib                             # noqa: E402

from test_calibrate import fake_spans, make_eval_config              # noqa: E402  (AR-008 시험의 가짜 run · span 재사용)


#######################################################################################################
# 합성 표본 — 평가셋(set)마다 과신 정도를 다르게 (v2 는 logit×2, gov 는 logit×0.5 = 덜 확신)
#######################################################################################################
def synthetic_samples(set_name:str, item_count:int, scale:float, per_item:int=20, seed:int=1, split:str="")->list:
    generator = random.Random(f'{seed}:{set_name}')
    samples:list = []
    for item_index in range(item_count):
        item_id = f'{set_name.upper()}{item_index:03d}'
        # v2 는 분할 파일 기준 calib/check, gov 는 늘 gov (collect_samples 와 같은 규칙을 흉내)
        if split:
            item_split = split
        elif item_index % 10 < 3:
            item_split = "calib"
        else:
            item_split = "check"
        for _ in range(per_item):
            true_prob = generator.uniform(0.05, 0.95)
            label = 1 if generator.random() < true_prob else 0
            logit = math.log(true_prob / (1 - true_prob))
            reported = 1 / (1 + math.exp(-scale * logit))
            samples.append({"run": f'run_{set_name}', "run_id": "r", "item_id": item_id, "set": set_name,
                            "split": item_split, "judge": "J9", "slice": {}, "round": 0,
                            "prob_raw": reported, "label": label})
    return samples


def group_config(tmp_path, min_group_n:int=30)->dict:
    return {"_root": str(tmp_path), "jev": {"model": "jev-test", "thresholds": {"verify": 0.4}},
            "eval": {"calib": {"out_dir": str(tmp_path / "calib"), "min_group_n": min_group_n}}}


#######################################################################################################
# 1) 그룹 옵션 없는 실행은 예전과 같음 (SC-004)
#######################################################################################################
def test_run_jev_calib_without_group_is_unchanged(tmp_path):
    pytest.importorskip("matplotlib")
    config = make_eval_config(tmp_path)
    spans_fetcher = lambda _c, _r: {"r1": fake_spans()}                                         # noqa: E731
    chunk_fetcher = lambda _c, ids, _d: ({chunk_id: "본인 결혼 5일" for chunk_id in ids}, {})   # noqa: E731

    # 1) 옵션을 아예 안 준 실행 (예전 호출 그대로)
    result_old = calib.run_jev_calib(config, ["fake"], fit=True, out_name="old",
                                     spans_fetcher=spans_fetcher, chunk_fetcher=chunk_fetcher)
    # 2) group_by="" 를 명시한 실행
    result_new = calib.run_jev_calib(config, ["fake"], fit=True, out_name="new", group_by="",
                                     spans_fetcher=spans_fetcher, chunk_fetcher=chunk_fetcher)
    assert result_old["exit_code"] == 0 and result_new["exit_code"] == 0

    # 같은 파일 목록 · 그룹 파일 없음
    assert sorted(os.listdir(result_old["out_dir"])) == sorted(os.listdir(result_new["out_dir"]))
    for file_name in os.listdir(result_new["out_dir"]):
        assert not file_name.startswith("calibration.") or file_name == "calibration.json", file_name
        assert not file_name.startswith("groups"), file_name

    # 보정표 · 표본 · 지표 숫자까지 같음
    for file_name in ["calibration.json", "metrics.json"]:
        old = json.load(open(os.path.join(result_old["out_dir"], file_name), encoding="utf-8"))
        new = json.load(open(os.path.join(result_new["out_dir"], file_name), encoding="utf-8"))
        assert old == new, file_name
    old_samples = open(os.path.join(result_old["out_dir"], "samples.jsonl"), encoding="utf-8").read()
    new_samples = open(os.path.join(result_new["out_dir"], "samples.jsonl"), encoding="utf-8").read()
    assert old_samples == new_samples


#######################################################################################################
# 2) 그룹별 보정표 · 지표표 · 표본 부족 경고 (spec US2-1 · US2-2)
#######################################################################################################
def test_group_calibration_files_and_small_group_warning(tmp_path):
    samples = (synthetic_samples("v2", item_count=60, scale=2.0)
               + synthetic_samples("gov", item_count=40, scale=0.5, split="gov")
               + synthetic_samples("multi", item_count=8, scale=1.0))
    config = group_config(tmp_path)
    out_dir = str(tmp_path / "out")
    os.makedirs(out_dir)
    result = calib.run_group_calibration(config=config, samples=samples, out_dir=out_dir, fit=True,
                                         names=["run_v2", "run_gov"], group_by="set")

    # 그룹별 보정표 파일 (작은 그룹은 없음)
    assert os.path.isfile(os.path.join(out_dir, "calibration.v2.json"))
    assert os.path.isfile(os.path.join(out_dir, "calibration.gov.json"))
    assert not os.path.isfile(os.path.join(out_dir, "calibration.multi.json"))
    assert os.path.isfile(os.path.join(out_dir, "groups.md"))
    assert os.path.isfile(os.path.join(out_dir, "groups.json"))

    # 표본 부족 경고
    assert result["groups"]["multi"]["status"] == "표본 부족"
    assert any("multi" in warning and "표본 부족" in warning for warning in result["warnings"])

    # 그룹 보정표 내용 — 그룹 이름 · 기준 키가 들어 있고, 과신 방향이 서로 반대라 온도가 다름
    table_v2 = json.load(open(os.path.join(out_dir, "calibration.v2.json"), encoding="utf-8"))
    table_gov = json.load(open(os.path.join(out_dir, "calibration.gov.json"), encoding="utf-8"))
    assert table_v2["group_by"] == "set" and table_v2["group"] == "v2"
    assert table_v2["judges"]["J9"]["method"] != "none"
    assert table_gov["judges"]["J9"]["method"] != "none"
    entry_v2 = table_v2["judges"]["J9"]
    entry_gov = table_gov["judges"]["J9"]
    mapped_v2 = calib.apply_map_list(entry_v2["method"], entry_v2["params"], [0.9])[0]
    mapped_gov = calib.apply_map_list(entry_gov["method"], entry_gov["params"], [0.9])[0]
    assert mapped_v2 < 0.9 < mapped_gov                                # v2 는 과신(내림), gov 는 덜 확신(올림)

    # gov 는 원래 늘 확인 전용 → 그룹 안에서 30/70 으로 다시 나뉘어 맞춰짐
    assert table_gov["judges"]["J9"]["n"] > 0
    assert table_gov["judges"]["J9"]["check_n"] > 0

    # 지표표 : 자기 그룹 보정이 다른 그룹 보정보다 자기 확인용 ECE 가 낮음 (문서군 차이를 보여 줌)
    gov_row = result["groups"]["gov"]["judges"]["J9"]
    assert gov_row["check_ece_own"] < gov_row["check_ece_by"]["v2"]

    # 원래 표본은 바뀌지 않음 (gov split 그대로)
    assert all(sample["split"] == "gov" for sample in samples if sample["set"] == "gov")


def test_group_calibration_without_fit_only_metrics(tmp_path):
    samples = synthetic_samples("v2", item_count=40, scale=2.0) + synthetic_samples("gov", item_count=35, scale=0.5, split="gov")
    out_dir = str(tmp_path / "out")
    os.makedirs(out_dir)
    result = calib.run_group_calibration(config=group_config(tmp_path), samples=samples, out_dir=out_dir, fit=False,
                                         names=["r"], group_by="set")
    assert not any(name.startswith("calibration.") for name in os.listdir(out_dir))
    assert result["groups"]["gov"]["judges"]["J9"]["n"] == 35 * 20
    assert result["groups"]["gov"]["judges"]["J9"]["ece"] is not None


def test_min_group_n_from_config(tmp_path):
    # 문턱을 50 으로 올리면 40 문항 gov 도 표본 부족
    samples = synthetic_samples("v2", item_count=60, scale=2.0) + synthetic_samples("gov", item_count=40, scale=0.5, split="gov")
    out_dir = str(tmp_path / "out")
    os.makedirs(out_dir)
    result = calib.run_group_calibration(config=group_config(tmp_path, min_group_n=50), samples=samples, out_dir=out_dir,
                                         fit=True, names=["r"], group_by="set")
    assert result["groups"]["gov"]["status"] == "표본 부족"
    assert result["groups"]["v2"]["status"] == "ok"


def test_group_split_of_keeps_existing_and_hashes_gov():
    assert calib.group_split_of({"split": "calib", "set": "v2", "item_id": "A1"}) == "calib"
    assert calib.group_split_of({"split": "check", "set": "v2", "item_id": "A1"}) == "check"
    first = calib.group_split_of({"split": "gov", "set": "gov", "item_id": "G101"})
    assert first in ("calib", "check")
    assert calib.group_split_of({"split": "gov", "set": "gov", "item_id": "G101"}) == first      # 늘 같은 결과
    # 많이 뽑으면 대략 30%
    calib_count = 0
    for index in range(1000):
        if calib.group_split_of({"split": "gov", "set": "gov", "item_id": f'G{index}'}) == "calib":
            calib_count += 1
    assert 230 < calib_count < 370
