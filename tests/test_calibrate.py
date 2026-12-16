#----------------------------------------------------------------------
# AR-008 Jev 확률 보정 단위 시험 — 서버 · DB 없이 돈다 (합성 확률 · 가짜 span · httpx 가짜 전송)
# - 대상 : arag_app.calibrate (지표 · 보정 맞춤 · 분할 · 라벨 · span 수집 · 문턱 제안 · 분포 감시),
#          arag_adapters.jev (보정표 적용 · 모델 / 질문 지문 대조 · 원래 · 보정 확률 기록)
# - 근거 : specs/AR-008-jev-calibration/spec.md US1~US4 · FR-001~008, tasks T003 · T006 · T010 · T017
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_calibrate.py -q
# - numpy · scipy 가 없는 환경에서는 건너뜀 (선택 설치 — packages/arag_app[calib])
#----------------------------------------------------------------------
import asyncio
import contextlib
import json
import math
import os
import random

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import httpx                                                        # noqa: E402

from arag_adapters.jev import (JevHttpDecider, apply_calibration_map,   # noqa: E402
                               load_calibration_table, question_fingerprint)
from arag_app import calibrate as calib                             # noqa: E402
from arag_app.jev_judges import J4_QUESTION_TEXT, calibration_settings, judge_questions   # noqa: E402

J9_QUESTION = "이 문장은 근거로 뒷받침되는가?"


#######################################################################################################
# 합성 데이터 — 참 확률 q 로 라벨을 뽑고, 모델은 과신(logit × 2) 한 확률을 낸다고 가정
#######################################################################################################
def synthetic_overconfident(count:int=2000, seed:int=1, scale:float=2.0)->tuple:
    generator = random.Random(seed)
    probs:list = []
    labels:list = []
    for _ in range(count):
        true_prob = generator.uniform(0.05, 0.95)                       # 실제로 맞을 확률
        label = 1 if generator.random() < true_prob else 0
        logit = math.log(true_prob / (1 - true_prob))
        reported = 1 / (1 + math.exp(-scale * logit))                   # 모델이 말한(과신한) 확률
        probs.append(reported)
        labels.append(label)
    return probs, labels


#######################################################################################################
# 1) 지표 (T003)
#######################################################################################################
def test_ece_perfect_and_constant():
    # 모든 구간에서 확률 = 실제 비율이면 ECE 0
    probs = [0.25] * 4 + [0.75] * 4
    labels = [1, 0, 0, 0] + [1, 1, 1, 0]
    assert calib.expected_calibration_error(probs, labels) == pytest.approx(0.0)
    # 늘 0.9 라고 하지만 절반만 맞으면 ECE 0.4
    assert calib.expected_calibration_error([0.9] * 10, [1, 0] * 5) == pytest.approx(0.4)
    assert calib.expected_calibration_error([], []) is None


def test_brier_and_auroc_match_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    probs, labels = synthetic_overconfident(count=500, seed=3)
    probs[0] = probs[1]                                     # 같은 값(동점)도 섞음
    assert calib.brier_score(probs, labels) == pytest.approx(sklearn_metrics.brier_score_loss(labels, probs))
    assert calib.auroc(probs, labels) == pytest.approx(sklearn_metrics.roc_auc_score(labels, probs), abs=1e-9)
    assert calib.auroc([0.1, 0.2], [1, 1]) is None         # 한쪽 라벨만 → None


def test_reliability_bins_edges():
    bins = calib.reliability_bins([0.0, 0.05, 1.0], [0, 1, 1])
    assert len(bins) == calib.N_BINS
    assert bins[0]["n"] == 2 and bins[0]["acc"] == pytest.approx(0.5)
    assert bins[9]["n"] == 1                                # 1.0 은 마지막 구간
    assert bins[5]["conf"] is None


#######################################################################################################
# 2) 보정 맞춤 (T003)
#######################################################################################################
def test_temperature_recovers_scale_and_reduces_ece():
    probs, labels = synthetic_overconfident(count=4000, seed=5, scale=2.0)
    params = calib.fit_temperature(probs, labels)
    assert params["T"] == pytest.approx(2.0, abs=0.25)      # 과신 2배 → T ≈ 2
    calibrated = calib.apply_map_list("temperature", params, probs)
    assert calib.expected_calibration_error(calibrated, labels) < calib.expected_calibration_error(probs, labels)
    # 단조 변환 → AUROC 같음 (spec US2-4)
    assert calib.auroc(calibrated, labels) == pytest.approx(calib.auroc(probs, labels), abs=1e-12)


def test_platt_fixes_one_sided_bias():
    # 늘 낮게 말하는 모델 (참 확률보다 logit 이 1.5 작음) → Platt b 가 양수
    generator = random.Random(9)
    probs:list = []
    labels:list = []
    for _ in range(3000):
        true_prob = generator.uniform(0.1, 0.9)
        labels.append(1 if generator.random() < true_prob else 0)
        logit = math.log(true_prob / (1 - true_prob)) - 1.5
        probs.append(1 / (1 + math.exp(-logit)))
    params = calib.fit_platt(probs, labels)
    assert params["a"] == pytest.approx(1.0, abs=0.2)
    assert params["b"] == pytest.approx(1.5, abs=0.3)
    calibrated = calib.apply_map_list("platt", params, probs)
    assert calib.expected_calibration_error(calibrated, labels) < 0.03


def test_fit_judge_calibration_rules():
    # 표본 부족 → none
    entry = calib.fit_judge_calibration([{"item_id": "A", "prob_raw": 0.5, "label": 1}] * 10)
    assert entry["method"] == "none" and "표본 부족" in entry["reason"]

    # 과신이 뚜렷하고 문항이 많으면 → 보정 (방식 temperature | platt)
    probs, labels = synthetic_overconfident(count=600, seed=11, scale=2.5)
    samples = []
    for index, (prob, label) in enumerate(zip(probs, labels)):
        samples.append({"item_id": f'Q{index // 3}', "prob_raw": prob, "label": label})   # 문항당 3건
    entry = calib.fit_judge_calibration(samples)
    assert entry["method"] in ("temperature", "platt")
    assert entry["ece_after"] < entry["ece_before"]
    assert entry["significant_points"] >= 1

    # 이미 잘 보정된 확률 → 보정이 우연 수준이거나 개선 없음 → none
    generator = random.Random(2)
    calibrated_samples = []
    for index in range(400):
        prob = generator.uniform(0.05, 0.95)
        calibrated_samples.append({"item_id": f'Q{index}', "prob_raw": prob,
                                   "label": 1 if generator.random() < prob else 0})
    entry = calib.fit_judge_calibration(calibrated_samples)
    assert entry["method"] == "none"


def test_apply_calibration_map_monotonic_and_none():
    values = [0.01, 0.2, 0.5, 0.8, 0.99]
    for method, params in [("temperature", {"T": 1.7}), ("platt", {"a": 0.8, "b": -0.4})]:
        mapped = [apply_calibration_map(method, params, value) for value in values]
        assert mapped == sorted(mapped)
    assert apply_calibration_map("none", {}, 0.37) == 0.37
    assert apply_calibration_map("temperature", {"T": 1.0}, 0.37) == pytest.approx(0.37)


#######################################################################################################
# 3) 분할 · 라벨 (T006)
#######################################################################################################
def test_split_of_fixed_and_seeded():
    split = {"calib": {"A001"}, "test": {"A002"}}
    assert calib.split_of("v2", "A001", split) == "calib"
    assert calib.split_of("v2", "A002", split) == "check"
    assert calib.split_of("gov", "A001", split) == "gov"          # gov 는 늘 확인 전용
    # 파일에 없는 문항 → 시드 해시 (늘 같은 결과, 대략 30%)
    groups = [calib.split_of("multi", f'M{index:03d}', split, seed=7) for index in range(400)]
    assert groups == [calib.split_of("multi", f'M{index:03d}', split, seed=7) for index in range(400)]
    assert 0.2 < groups.count("calib") / len(groups) < 0.4


def test_label_rules():
    item = {"answerable": True, "evidence": [{"quote": "| 본인 결혼 | 5 | 500,000 |"}]}
    assert calib.label_j2(item, "경조사 표\n| 본인  결혼 | 5 | 500,000 | 화환 |") == 1
    assert calib.label_j2(item, "출장 여비 규정") == 0
    assert calib.label_j2({"answerable": False, "evidence": []}, "아무 글") == 0

    assert calib.label_j6({"answerable": False}, None) == 0
    assert calib.label_j6({"answerable": True, "doc_recall_final": 1.0}, 0.8) == 1
    assert calib.label_j6({"answerable": True, "doc_recall_final": 0.0}, 0.9) == 0
    assert calib.label_j6({"answerable": True, "doc_recall_final": 1.0}, None) is None

    verdict = {"tp": [{"statement": "경조휴가는 5일이다"}], "fp": [{"statement": "화환은 지급되지 않는다"}], "fn": []}
    assert calib.label_j9_sentence("**경조휴가**: 5일 [E1]", verdict) == 1
    assert calib.label_j9_sentence("화환은 지급되지 않습니다 [E2]", verdict) == 0
    assert calib.label_j9_sentence("신청서는 인사팀에 냅니다", verdict) is None


#######################################################################################################
# 4) span 수집 (T006) — 가짜 span 묶음
#######################################################################################################
def fake_spans(calibrated:bool=False)->list:
    p_j2 = [0.9, 0.1]
    spans = [
        {"_id": 1, "stage": "analyze_query", "name": "analyze_query", "output": {"chitchat_p": 0.3, "self_p": 0.1, "meta_p": 0.2}},
        {"_id": 2, "stage": "analyze", "name": "analyze",
         "output": {"judged": [{"chunk_id": "d1:0", "p_j2": p_j2[0], "p_j3": 0.6}, {"chunk_id": "d2:0", "p_j2": p_j2[1], "p_j3": None}]}},
        {"_id": 3, "stage": "reason", "name": "reason",
         "output": {"p_sufficient": 0.3, "missing_checks": [{"item": "지급일", "p": 0.2, "missing": True}], "claims": []}},
        {"_id": 4, "stage": "analyze", "name": "analyze", "output": {"judged": [{"chunk_id": "d1:1", "p_j2": 0.7, "p_j3": None}]}},
        {"_id": 5, "stage": "reason", "name": "reason",
         "output": {"p_sufficient": 0.8, "missing_checks": [],
                    "claims": [{"text": "부조금 합계", "source": "question", "p": 0.4}, {"text": "F1", "source": "fact", "p": 0.9}]}},
        {"_id": 6, "stage": "verify", "name": "verify", "output": {"sentences": [{"text": "경조휴가는 5일입니다 [E1]", "p": 0.95}]}},
    ]
    if calibrated:
        # 보정을 켠 run : 단계 span 에는 보정된 확률, Jev span 에 원래 · 보정 함께
        spans[1]["output"]["judged"][0]["p_j2"] = 0.55
        spans.insert(1, {"_id": 0, "stage": "", "name": "jev.batch",
                         "output": {"judges": {"J2": {"p_raw": [0.9, 0.1], "p_cal": [0.55, 0.1]}}}})
    return spans


def test_extract_span_records_rounds_and_kinds():
    records = calib.extract_span_records(fake_spans())
    by_judge:dict = {}
    for record in records:
        by_judge.setdefault(record["judge"], []).append(record)
    assert [record["round"] for record in by_judge["J2"]] == [0, 0, 1]          # 라운드 번호
    assert [record["final"] for record in by_judge["J6"]] == [False, True]      # 마지막 Reason 만 final
    kinds = sorted(record["item_kind"] for record in by_judge["J7"])
    assert kinds == ["llm_missing", "question_item"]
    assert len(by_judge["J6C"]) == 1 and len(by_judge["J9"]) == 1
    assert {"J0", "J_SELF", "J_META", "J3"} <= set(by_judge)


def test_extract_span_records_restores_raw_prob():
    records = calib.extract_span_records(fake_spans(calibrated=True))
    first_j2 = [record for record in records if record["judge"] == "J2"][0]
    assert first_j2["prob_raw"] == pytest.approx(0.9)            # 보정된 0.55 → 원래 0.9 로 되돌림


def make_eval_config(tmp_path)->dict:
    # 평가 결과 · 평가셋 · AC 파일을 tmp 에 만들고 그 경로를 쓰는 설정
    runs_dir = tmp_path / "eval" / "runs"
    ac_dir = tmp_path / "eval" / "ac"
    runs_dir.mkdir(parents=True)
    ac_dir.mkdir(parents=True)
    evalset = tmp_path / "evalset_v2.jsonl"
    item = {"id": "A001", "type": "single", "question": "결혼하면?", "reference": "5일",
            "evidence": [{"quote": "본인 결혼 5일"}], "answerable": True, "doc_paths": ["회사문서/경조사.doc"]}
    evalset.write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
    row = {"id": "A001", "set": "v2", "type": "single", "answerable": True, "run_id": "r1", "route": "complex",
           "doc_recall_final": 1.0, "answer": "경조휴가는 5일입니다 [E1]"}
    (runs_dir / "fake.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    (runs_dir / "fake.ac.json").write_text(json.dumps({"items": {"A001": {"ac": 0.9}}}), encoding="utf-8")
    verdict = {"pid": "fake-A001", "tp": [{"statement": "경조휴가는 5일이다"}], "fp": [], "fn": []}
    (ac_dir / "verdicts_fake_01.jsonl").write_text(json.dumps(verdict, ensure_ascii=False) + "\n", encoding="utf-8")
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps({"calib": ["A001"], "test": []}), encoding="utf-8")
    return {"_root": str(tmp_path), "mongo": {"uri": "", "db": "fake_db"},
            "eval": {"runs_dir": str(runs_dir), "evalset_v2": str(evalset), "evalset_mismatch": str(evalset),
                     "calib": {"split_file": str(split_path), "out_dir": str(tmp_path / "eval" / "calib"), "doc_dbs": []}},
            "jev": {"model": "jev-test", "thresholds": {"verify": 0.4, "sufficient": 0.5, "missing": 0.5}},
            "analyze": {"drop": 0.2}}


def test_collect_samples_labels_and_split(tmp_path):
    config = make_eval_config(tmp_path)

    def spans_fetcher(_config, run_ids):
        assert run_ids == ["r1"]
        return {"r1": fake_spans()}

    def chunk_fetcher(_config, chunk_ids, _db_names):
        texts = {"d1:0": "표 | 본인 결혼 5일 |", "d2:0": "출장", "d1:1": "기타"}
        return {chunk_id: texts[chunk_id] for chunk_id in chunk_ids}, {}

    samples, problems = calib.collect_samples(config, ["fake"], spans_fetcher=spans_fetcher, chunk_fetcher=chunk_fetcher)
    assert problems == []
    j2 = [sample for sample in samples if sample["judge"] == "J2"]
    assert [sample["label"] for sample in j2] == [1, 0, 0]
    assert [sample["slice"]["round"] for sample in j2] == ["r1", "r1", "r2+"]
    j6 = [sample for sample in samples if sample["judge"] == "J6"]
    assert [sample["label"] for sample in j6] == [None, 1]                   # 마지막 라운드만 라벨
    j9 = [sample for sample in samples if sample["judge"] == "J9"]
    assert j9[0]["label"] == 1 and j9[0]["slice"]["length"] == "len<40"
    assert all(sample["split"] == "calib" for sample in samples)
    assert all(sample["label"] is None for sample in samples if sample["judge"] in ("J0", "J3", "J7", "J6C"))


def test_collect_samples_reports_missing_spans(tmp_path):
    config = make_eval_config(tmp_path)
    samples, problems = calib.collect_samples(config, ["fake"], spans_fetcher=lambda _c, _r: {},
                                              chunk_fetcher=lambda _c, _i, _d: ({}, {}))
    assert samples == []
    assert "obs span 이 하나도 없음" in problems[0]                         # spec US1-4


def test_run_jev_calib_end_to_end(tmp_path):
    pytest.importorskip("matplotlib")
    config = make_eval_config(tmp_path)
    result = calib.run_jev_calib(config, ["fake"], fit=True,
                                 spans_fetcher=lambda _c, _r: {"r1": fake_spans()},
                                 chunk_fetcher=lambda _c, ids, _d: ({chunk_id: "본인 결혼 5일" for chunk_id in ids}, {}))
    assert result["exit_code"] == 0
    out_dir = result["out_dir"]
    for file_name in ["report.md", "metrics.json", "samples.jsonl", "calibration.json", "suggest.toml"]:
        assert os.path.isfile(os.path.join(out_dir, file_name)), file_name
    table = json.load(open(os.path.join(out_dir, "calibration.json"), encoding="utf-8"))
    assert table["model"] == "jev-test"
    assert table["judges"]["J2"]["method"] == "none"                         # 표본 1문항 → 표본 부족
    assert table["judges"]["J9"]["question_fp"] == question_fingerprint(J9_QUESTION)
    assert sum(table["judges"]["J2"]["baseline_hist"]) == pytest.approx(1.0, abs=1e-4)
    suggest_text = open(os.path.join(out_dir, "suggest.toml"), encoding="utf-8").read()
    assert "표본 부족" in suggest_text


#######################################################################################################
# 5) 문턱 제안 (T015)
#######################################################################################################
def test_suggest_thresholds_grid_and_objectives():
    config = {"analyze": {"drop": 0.2}, "jev": {"thresholds": {"sufficient": 0.5, "missing": 0.5, "verify": 0.4}}}
    samples = []
    for index in range(100):
        prob = index / 100
        samples.append({"judge": "J2", "split": "calib", "label": 1 if prob >= 0.62 else 0, "prob_raw": prob,
                        "item_id": f'Q{index}'})
        samples.append({"judge": "J9", "split": "calib", "label": 0 if prob < 0.3 else 1, "prob_raw": prob,
                        "item_id": f'Q{index}'})
    suggestions = calib.suggest_thresholds(config, samples, table=None)
    assert suggestions["J2"]["suggested"] == pytest.approx(0.6)             # 0.05 격자에서 F1 최대 (오탐 2 < 놓침 3)
    assert suggestions["J2"]["current"] == 0.2
    assert suggestions["J9"]["suggested"] == pytest.approx(0.3)             # 걸러냄 정밀도 1.0 에서 재현율 최대
    assert "표본 부족" in suggestions["J6"]["note"]


#######################################################################################################
# 6) 분포 감시 (T017)
#######################################################################################################
def test_psi_and_levels():
    baseline = [0.1] * 10
    assert calib.population_stability_index(baseline, baseline) == pytest.approx(0.0)
    shifted = [0.0] * 5 + [0.2] * 5
    assert calib.population_stability_index(baseline, shifted) > calib.PSI_ALERT
    assert calib.drift_level(psi=0.5, n=50) == "insufficient"              # 표본 부족 (spec US4-2)
    assert calib.drift_level(psi=0.25, n=500) == "alert"
    assert calib.drift_level(psi=0.15, n=500) == "warn"
    assert calib.drift_level(psi=0.01, n=500) == "ok"


def test_run_jev_drift_with_fake_spans(tmp_path):
    table = {"model": "jev-test", "judges": {"J9": {"method": "none", "baseline_hist": [0.0] * 9 + [1.0], "baseline_n": 10}}}
    table_path = tmp_path / "calibration.json"
    table_path.write_text(json.dumps(table), encoding="utf-8")
    config = {"_root": str(tmp_path), "eval": {"calib": {"out_dir": str(tmp_path / "out")}}, "jev": {}}
    spans_by_run = {}
    for index in range(250):                         # J9 가 모두 0.1 근처 → 기준(0.9~1.0)에서 크게 벗어남
        spans_by_run[f'r{index}'] = [{"_id": index, "stage": "verify", "name": "verify",
                                      "output": {"sentences": [{"text": "문장", "p": 0.12}]}}]
    result = calib.run_jev_drift(config, name="drift", days=7, calibration_path=str(table_path), spans_by_run=spans_by_run)
    assert result["judges"]["J9"]["level"] == "alert"
    assert os.path.isfile(tmp_path / "out" / "drift" / "drift.json")


#######################################################################################################
# 7) Jev 클라이언트 보정 적용 (T010) — httpx 가짜 전송, 기록기는 메모리
#######################################################################################################
class MemorySpan:
    def __init__(self, store:list, name:str):
        self.doc = {"name": name}
        store.append(self.doc)

    def set(self, **fields):
        self.doc.update(fields)


class MemoryRecorder:
    def __init__(self):
        self.spans:list = []

    @contextlib.contextmanager
    def span(self, name:str, kind:str=""):
        yield MemorySpan(self.spans, name)


def make_decider(table:dict|None, prob:float=0.8, questions:dict|None=None):
    def handler(request:httpx.Request)->httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/batch"):
            results = [{"probabilities": {"true": prob, "false": 1 - prob}, "ms": 1} for _ in body["items"]]
            return httpx.Response(200, json={"results": results, "ms": 2})
        return httpx.Response(200, json={"probabilities": {"true": prob, "false": 1 - prob}, "ms": 1})

    recorder = MemoryRecorder()
    if questions is None:
        questions = {"J9": J9_QUESTION}
    decider = JevHttpDecider(url="http://jev.test", recorder=recorder, calibration=table, judge_questions=questions)
    decider.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return decider, recorder


def j9_table(question:str=J9_QUESTION)->dict:
    return {"model": "jev-v4-q4_k_m",
            "judges": {"J9": {"method": "temperature", "params": {"T": 2.0}, "question_fp": question_fingerprint(question)}}}


def test_decider_applies_calibration_and_records_raw():
    decider, recorder = make_decider(j9_table(), prob=0.8)
    decisions = asyncio.run(decider.yesno_many([("문장: a", J9_QUESTION), ("문장: b", J9_QUESTION)]))
    expected = apply_calibration_map("temperature", {"T": 2.0}, 0.8)
    assert decisions[0].p_true == pytest.approx(expected)
    assert decisions[0].p_raw == pytest.approx(0.8)
    batch_span = [span for span in recorder.spans if span["name"] == "jev.batch"][0]
    assert batch_span["output"]["judges"]["J9"]["p_raw"] == [0.8, 0.8]          # 원래 · 보정 함께 (spec US2-5)
    assert batch_span["output"]["judges"]["J9"]["p_cal"][0] == pytest.approx(expected)

    single = asyncio.run(decider.yesno("문장: c", J9_QUESTION))
    assert single.p_true == pytest.approx(expected)


def test_decider_skips_on_fingerprint_mismatch(capsys):
    decider, recorder = make_decider(j9_table(question="예전 J9 문구?"), prob=0.8)
    decisions = asyncio.run(decider.yesno_many([("문장: a", J9_QUESTION)]))
    assert decisions[0].p_true == pytest.approx(0.8)                 # 그 판정만 보정 안 함 (spec US2-3)
    assert decisions[0].p_raw is None
    assert "질문 문구가 보정 때와 다름" in capsys.readouterr().out
    batch_span = recorder.spans[0]
    assert "p_cal" not in batch_span["output"]["judges"]["J9"]       # 원래 확률은 그대로 기록


def test_decider_without_judge_or_table_is_unchanged():
    # 모르는 질문 → 보정 · 기록 없음 (예전 span 모양 그대로)
    decider, recorder = make_decider(j9_table(), prob=0.7)
    decisions = asyncio.run(decider.yesno_many([("x", "모르는 질문?")]))
    assert decisions[0].p_true == pytest.approx(0.7) and decisions[0].p_raw is None
    assert "output" not in recorder.spans[0]
    # 보정표 없음 → 확률 그대로, 판정은 알면 원래 확률만 기록 (분포 감시용)
    decider, recorder = make_decider(None, prob=0.7)
    decisions = asyncio.run(decider.yesno_many([("x", J9_QUESTION)]))
    assert decisions[0].p_true == pytest.approx(0.7)
    assert recorder.spans[0]["output"]["judges"]["J9"] == {"p_raw": [0.7]}
    # 직접 준 judge 키 → 질문 글과 무관하게 그 판정으로
    decider, _recorder = make_decider(j9_table(question="다른 문구?"), prob=0.8, questions={})
    decisions = asyncio.run(decider.yesno_many([("x", "다른 문구?")], judge="J9"))
    assert decisions[0].p_true == pytest.approx(apply_calibration_map("temperature", {"T": 2.0}, 0.8))


def test_load_calibration_table_model_guard(tmp_path):
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(j9_table()), encoding="utf-8")
    table, warning = load_calibration_table(str(path), model="jev-v4-q4_k_m")
    assert table is not None and warning == ""
    table, warning = load_calibration_table(str(path), model="jev-v5")          # 모델 다름 (spec US2-2)
    assert table is None and "다름" in warning
    table, warning = load_calibration_table(str(tmp_path / "none.json"), model="jev-v4-q4_k_m")
    assert table is None and "없음" in warning


#######################################################################################################
# 8) 판정 질문 표 · 설정
#######################################################################################################
def test_judge_questions_and_settings():
    from arag_app.pipeline import J4_QUESTION
    assert J4_QUESTION_TEXT == J4_QUESTION                              # pipeline 상수와 같아야 함
    questions = judge_questions({"analyze": {"j2_question": "바꾼 J2 문구?"}})
    assert questions["J2"] == "바꾼 J2 문구?"
    assert questions["J9"] == J9_QUESTION
    assert calibration_settings({}) == (False, "")                      # 절이 없으면 끔 (기본)
    enabled, path = calibration_settings({"_root": "/p", "jev": {"calibration": {"enabled": True, "file": "c/x.json"}}})
    assert enabled is True and path == "/p/c/x.json"
