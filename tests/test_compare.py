#----------------------------------------------------------------------
# AR-014 평가 비교 신뢰구간 · 판정 프로토콜 단위 시험 — 서버 · DB 없이 돈다 (합성 문항 점수 · 가짜 .ac.json)
# - 대상 : arag_app.compare (부트스트랩 · 부호 검정 · MDE · 판정 문구 · 짝짓기 · 거부 · 파일 · 일치도),
#          arag_app.evaluate (판정 방식 기록 · 판정자 꼬리표 verdicts), arag_app.cli (eval compare · agree 인자)
# - 근거 : specs/AR-014-eval-compare-bootstrap/spec.md US1~US3 · FR-001~012, tasks T003 · T005 · T010 · T014
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_compare.py -q
# - numpy 가 없는 환경에서는 건너뜀 (선택 설치 — packages/arag_app[calib])
#----------------------------------------------------------------------
import asyncio
import json
import math
import os
import random

import pytest

pytest.importorskip("numpy")

from arag_app import compare as cmp                                  # noqa: E402
from arag_app import evaluate as ev                                  # noqa: E402


#######################################################################################################
# 도우미 — 가짜 실행 결과 파일 만들기
#######################################################################################################
#----------------------------------------------------------------------
# 가짜 실행 결과 => <runs_dir>/<name>.ac.json (+ <name>.jsonl 첫 줄 set)
# -in : runs_dir, name, scores = {id: (ac, type)}, set_name = 'v2', judge_input = None 이면 기록 안 함(옛 결과)
#----------------------------------------------------------------------
def write_run(runs_dir:str, name:str, scores:dict, set_name:str="v2", judge_input=None, judge:str=""):
    items:dict = {}
    for item_id, (ac_value, type_name) in scores.items():
        items[item_id] = {"type": type_name, "ac": ac_value, "f1": ac_value, "cos": 0.8}
    summary:dict = {"count": len(items)}
    if judge_input is not None:
        summary["judge_input"] = judge_input
    ac_name = f'{name}.ac.{judge}.json' if judge else f'{name}.ac.json'
    with open(os.path.join(runs_dir, ac_name), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "items": items}, f)
    with open(os.path.join(runs_dir, f'{name}.jsonl'), "w", encoding="utf-8") as f:
        for item_id in scores:
            f.write(json.dumps({"id": item_id, "set": set_name}) + "\n")


#----------------------------------------------------------------------
# 합성 점수 => n 문항, 기준 ~ U(0.5, 0.9), 비교 = 기준 + shift + 잡음
#----------------------------------------------------------------------
def synthetic_scores(count:int, shift:float, noise:float=0.05, seed:int=3)->tuple:
    generator = random.Random(seed)
    base:dict = {}
    new:dict = {}
    for index in range(count):
        item_id = f'A{index:03d}'
        type_name = ["single", "multi", "reasoning"][index % 3]
        base_value = generator.uniform(0.5, 0.9)
        new_value = base_value + shift + generator.gauss(0, noise)
        base[item_id] = (base_value, type_name)
        new[item_id] = (new_value, type_name)
    return base, new


def make_config(tmp_path)->dict:
    runs_dir = tmp_path / "eval" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "eval" / "ac").mkdir(parents=True, exist_ok=True)
    return {"_root": str(tmp_path), "eval": {"runs_dir": str(runs_dir)}}


#######################################################################################################
# T003 — 통계 함수
#######################################################################################################
def test_paired_bootstrap_contains_true_shift_and_is_reproducible():
    generator = random.Random(1)
    diffs = [0.03 + generator.gauss(0, 0.05) for _ in range(200)]
    low, high = cmp.paired_bootstrap(diffs, rounds=1000, seed=0)
    assert low < 0.03 < high                               # 참 차이 포함
    assert low > 0                                         # 200문항 · 효과 0.03 이면 0 을 벗어남
    assert (low, high) == cmp.paired_bootstrap(diffs, rounds=1000, seed=0)   # 같은 시드 → 같은 값
    assert (low, high) != cmp.paired_bootstrap(diffs, rounds=1000, seed=1)   # 시드가 다르면 조금 다름


def test_paired_bootstrap_edge_cases():
    assert cmp.paired_bootstrap([0.0] * 30) == (0.0, 0.0)  # 모든 차이 0 → [0, 0]
    assert cmp.paired_bootstrap([]) == (None, None)


def test_paired_bootstrap_speed_200_items():
    import time
    diffs = [random.Random(2).gauss(0, 0.1) for _ in range(200)]
    start_time = time.time()
    cmp.paired_bootstrap(diffs, rounds=1000, seed=0)
    assert time.time() - start_time < 1.0                  # plan Performance Goals


def test_sign_test_exact_binomial():
    diffs = [0.1] * 8 + [-0.1] * 2 + [0.0] * 5             # 8승 2패 5무
    wins, losses, ties, p_value = cmp.sign_test(diffs)
    assert (wins, losses, ties) == (8, 2, 5)
    expected = 2 * (math.comb(10, 0) + math.comb(10, 1) + math.comb(10, 2)) / 2 ** 10   # 0.109375
    assert p_value == pytest.approx(expected)
    assert cmp.sign_test([0.0, 0.0])[3] == 1.0              # 다 비기면 p=1
    assert cmp.sign_test([0.1] * 5 + [-0.1] * 5)[3] == 1.0  # 같은 수면 1 로 자름
    assert cmp.sign_test([1e-12, -1e-12])[2] == 2           # TIE_EPS 안은 비김


def test_min_detectable_diff():
    diffs = [0.1, -0.1, 0.1, -0.1]
    standard_deviation = math.sqrt(sum((d - 0) ** 2 for d in diffs) / 3)
    assert cmp.min_detectable_diff(diffs) == pytest.approx(2.8 * standard_deviation / 2)
    assert cmp.min_detectable_diff([0.1]) is None


def test_verdict_of_three_cases_and_sign_requirement():
    assert cmp.verdict_of(0.01, 0.05) == cmp.VERDICT_ADOPT
    assert cmp.verdict_of(-0.05, -0.01) == cmp.VERDICT_WORSE
    assert cmp.verdict_of(-0.01, 0.02) == cmp.VERDICT_SAME
    assert cmp.verdict_of(0.0, 0.0) == cmp.VERDICT_SAME    # 자기 비교
    # require_sign_p 면 p 도 봐야 함
    assert cmp.verdict_of(0.01, 0.05, sign_p=0.2, require_sign_p=True) == cmp.VERDICT_SAME
    assert cmp.verdict_of(0.01, 0.05, sign_p=0.01, require_sign_p=True) == cmp.VERDICT_ADOPT


#######################################################################################################
# T005 — 두 실행 결과 비교 (US1)
#######################################################################################################
def test_self_compare_is_zero(tmp_path):
    config = make_config(tmp_path)
    base, _new = synthetic_scores(60, shift=0.0)
    write_run(config["eval"]["runs_dir"], "a", base)
    side = cmp.load_side(config["eval"]["runs_dir"], ["a"])
    result = cmp.compare_runs(side, side)
    assert result["diff"] == 0.0
    assert (result["ci_low"], result["ci_high"]) == (0.0, 0.0)
    assert result["verdict"] == cmp.VERDICT_SAME
    assert result["sign_p"] == 1.0
    assert result["n_common"] == 60
    assert set(result["by_type"].keys()) == {"single", "multi", "reasoning"}    # 유형별 결과
    assert any("판정 방식 기록 없음" in warning for warning in result["warnings"])   # 옛 결과 → answer 간주 경고


def test_compare_detects_improvement_and_worse(tmp_path):
    config = make_config(tmp_path)
    runs_dir = config["eval"]["runs_dir"]
    base, better = synthetic_scores(120, shift=0.05)
    _base, worse = synthetic_scores(120, shift=-0.05)
    write_run(runs_dir, "base", base, judge_input="answer")
    write_run(runs_dir, "better", better, judge_input="answer")
    write_run(runs_dir, "worse", worse, judge_input="answer")
    base_side = cmp.load_side(runs_dir, ["base"])
    up = cmp.compare_runs(base_side, cmp.load_side(runs_dir, ["better"]))
    down = cmp.compare_runs(base_side, cmp.load_side(runs_dir, ["worse"]))
    assert up["verdict"] == cmp.VERDICT_ADOPT and up["diff"] > 0
    assert down["verdict"] == cmp.VERDICT_WORSE and down["diff"] < 0
    assert up["warnings"] == []                            # 판정 방식 기록 있음 · 문항 같음 → 경고 없음
    assert up["mde"] > 0
    assert up["by_type"]["single"]["n"] == 40              # 유형별 40문항 → 판정 문구 있음
    assert up["by_type"]["single"]["verdict"] != cmp.VERDICT_FEW


def test_small_type_marked_few(tmp_path):
    config = make_config(tmp_path)
    runs_dir = config["eval"]["runs_dir"]
    base, new = synthetic_scores(30, shift=0.1, noise=0.0)
    base["Z1"] = (0.5, "rare")
    new["Z1"] = (0.9, "rare")                              # 1문항짜리 유형 — 차이가 커도 판정 안 함
    write_run(runs_dir, "b", base)
    write_run(runs_dir, "n", new)
    result = cmp.compare_runs(cmp.load_side(runs_dir, ["b"]), cmp.load_side(runs_dir, ["n"]))
    assert result["by_type"]["rare"]["verdict"] == cmp.VERDICT_FEW
    assert result["verdict"] == cmp.VERDICT_ADOPT


def test_partial_overlap_warns_and_uses_common_items(tmp_path):
    config = make_config(tmp_path)
    runs_dir = config["eval"]["runs_dir"]
    base, new = synthetic_scores(50, shift=0.0)
    new.pop("A000")
    new.pop("A001")                                        # 비교에서 2문항 빠짐 (4%)
    write_run(runs_dir, "b", base)
    write_run(runs_dir, "n", new)
    result = cmp.compare_runs(cmp.load_side(runs_dir, ["b"]), cmp.load_side(runs_dir, ["n"]))
    assert result["n_common"] == 48
    assert result["n_base_only"] == 2
    assert any("한쪽에만 있는 문항" in warning for warning in result["warnings"])


def test_too_many_missing_items_rejected_unless_force(tmp_path):
    config = make_config(tmp_path)
    runs_dir = config["eval"]["runs_dir"]
    base, new = synthetic_scores(50, shift=0.0)
    limited = dict(list(new.items())[:20])                 # --limit 20 같은 실행 → 60% 빠짐
    write_run(runs_dir, "b", base)
    write_run(runs_dir, "n", limited)
    with pytest.raises(cmp.CompareInputError):
        cmp.compare_runs(cmp.load_side(runs_dir, ["b"]), cmp.load_side(runs_dir, ["n"]))
    forced = cmp.compare_runs(cmp.load_side(runs_dir, ["b"]), cmp.load_side(runs_dir, ["n"]), force=True)
    assert any("[--force]" in warning for warning in forced["warnings"])
    assert forced["n_common"] == 20


def test_no_common_items_rejected_even_with_force(tmp_path):
    config = make_config(tmp_path)
    runs_dir = config["eval"]["runs_dir"]
    write_run(runs_dir, "b", {"A1": (0.5, "single")})
    write_run(runs_dir, "n", {"B1": (0.5, "single")})
    with pytest.raises(cmp.CompareInputError, match="공통 문항이 없음"):
        cmp.compare_runs(cmp.load_side(runs_dir, ["b"]), cmp.load_side(runs_dir, ["n"]), force=True)


def test_set_mismatch_rejected(tmp_path):
    config = make_config(tmp_path)
    runs_dir = config["eval"]["runs_dir"]
    base, new = synthetic_scores(30, shift=0.0)
    write_run(runs_dir, "b", base, set_name="v2")
    write_run(runs_dir, "g", new, set_name="gov")
    with pytest.raises(cmp.CompareInputError, match="평가셋"):
        cmp.compare_runs(cmp.load_side(runs_dir, ["b"]), cmp.load_side(runs_dir, ["g"]))


def test_small_sample_and_none_scores_warn(tmp_path):
    config = make_config(tmp_path)
    runs_dir = config["eval"]["runs_dir"]
    base, new = synthetic_scores(10, shift=0.0)
    write_run(runs_dir, "b", base)
    write_run(runs_dir, "n", new)
    # 한 문항 AC 를 None 으로
    path = os.path.join(runs_dir, "n.ac.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    data["items"]["A003"]["ac"] = None
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    result = cmp.compare_runs(cmp.load_side(runs_dir, ["b"]), cmp.load_side(runs_dir, ["n"]))
    assert result["n_common"] == 9
    assert result["n_none_skipped"] == 1
    assert any("표본 부족" in warning for warning in result["warnings"])
    assert any("빈 문항 1개" in warning for warning in result["warnings"])


def test_multiple_runs_are_averaged_per_item(tmp_path):
    config = make_config(tmp_path)
    runs_dir = config["eval"]["runs_dir"]
    write_run(runs_dir, "a", {"A1": (0.6, "single"), "A2": (0.8, "multi"), "A3": (0.5, "single")})
    write_run(runs_dir, "b", {"A1": (0.8, "single"), "A2": (0.6, "multi")})   # A3 없음 → 빠짐
    side = cmp.load_side(runs_dir, ["a", "b"])
    assert side["items"]["A1"]["ac"] == pytest.approx(0.7)
    assert side["items"]["A2"]["ac"] == pytest.approx(0.7)
    assert "A3" not in side["items"]
    assert side["dropped"] == 1
    assert side["run_means"]["a"]["ac"] == pytest.approx(0.7)


def test_report_files_are_byte_identical(tmp_path):
    config = make_config(tmp_path)
    runs_dir = config["eval"]["runs_dir"]
    base, new = synthetic_scores(40, shift=0.01)
    write_run(runs_dir, "b", base)
    write_run(runs_dir, "n", new)
    first = cmp.run_compare(config, ["b"], ["n"])
    with open(first["paths"][0], "rb") as f:
        first_bytes = f.read()
    second = cmp.run_compare(config, ["b"], ["n"])
    with open(second["paths"][0], "rb") as f:
        assert f.read() == first_bytes                     # SC-003
    assert first["exit_code"] == 0
    assert os.path.basename(os.path.dirname(first["paths"][0])) == "b__vs__n"
    with open(first["paths"][1], encoding="utf-8") as f:
        markdown = f.read()
    assert "95% 구간" in markdown and "판정:" in markdown and "최소 검출 차이" in markdown


def test_missing_ac_file_exit_code_2_with_hint(tmp_path, capsys):
    config = make_config(tmp_path)
    outcome = cmp.run_compare(config, ["nothing"], ["nothing2"])
    assert outcome["exit_code"] == 2
    assert "eval score --name nothing" in outcome["error"]


#######################################################################################################
# T010 — 판정 방식 기록 · 고정 (US2)
#######################################################################################################
def test_judge_input_mismatch_rejected(tmp_path):
    config = make_config(tmp_path)
    runs_dir = config["eval"]["runs_dir"]
    base, new = synthetic_scores(30, shift=0.0)
    write_run(runs_dir, "b", base, judge_input="answer")
    write_run(runs_dir, "n", new, judge_input="answer_evidence")
    with pytest.raises(cmp.CompareInputError, match="판정 방식"):
        cmp.compare_runs(cmp.load_side(runs_dir, ["b"]), cmp.load_side(runs_dir, ["n"]))
    outcome = cmp.run_compare(config, ["b"], ["n"])
    assert outcome["exit_code"] == 2
    forced = cmp.run_compare(config, ["b"], ["n"], force=True)
    assert forced["exit_code"] == 0


def test_legacy_run_is_treated_as_answer(tmp_path):
    config = make_config(tmp_path)
    runs_dir = config["eval"]["runs_dir"]
    base, new = synthetic_scores(30, shift=0.0)
    write_run(runs_dir, "old", base)                       # 기록 없음
    write_run(runs_dir, "new", new, judge_input="answer")
    result = cmp.compare_runs(cmp.load_side(runs_dir, ["old"]), cmp.load_side(runs_dir, ["new"]))
    assert result["judge_input"] == "answer"
    assert any("old" in warning and "판정 방식 기록 없음" in warning for warning in result["warnings"])


def test_make_packet_records_judge_input():
    row = {"id": "A001", "set": "v2", "answer": "5일", "evidence_texts": ["경조휴가 5일"]}
    item = {"question": "경조휴가?", "reference": "5일"}
    packet = ev.make_packet(name="r", row=row, item=item)
    assert sorted(packet.keys()) == ["answer", "pid", "question", "reference"]   # 답만 → 지금까지와 같은 4칸
    with_evidence = ev.make_packet(name="r", row=row, item=item, judge_input="answer_evidence")
    assert with_evidence["judge_input"] == "answer_evidence"
    assert with_evidence["evidence"] == ["경조휴가 5일"]


def test_make_packets_default_and_score_records_judge_input(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    config["embed"] = {"url": "x", "model": "bge-m3-ko", "dim": 2}
    runs_dir = config["eval"]["runs_dir"]
    ac_dir = os.path.join(os.path.dirname(runs_dir), "ac")
    rows = [{"id": "A001", "set": "v2", "type": "single", "answer": "5일", "answerable": True},
            {"id": "A002", "set": "v2", "type": "multi", "answer": "3일", "answerable": True}]
    with open(os.path.join(runs_dir, "r.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    items = {"A001": {"id": "A001", "question": "q1", "reference": "5일", "answerable": True},
             "A002": {"id": "A002", "question": "q2", "reference": "2일", "answerable": True}}
    monkeypatch.setattr(ev, "items_for_rows", lambda config, rows: items)

    # 1) 묶음 — 지정 안 하면 answer 가 줄마다 기록 (US2-1)
    paths = ev.make_packets(config=config, name="r", batches=1)
    with open(os.path.join(ac_dir, "packets_r.meta.json"), encoding="utf-8") as f:
        assert json.load(f)["judge_input"] == "answer"
    assert ev.packet_judge_input(ac_dir=ac_dir, name="r") == "answer"
    assert len(paths) == 1

    # 2) 판정 — 기본(claude) · 꼬리표(qwen4) 두 벌
    with open(os.path.join(ac_dir, "verdicts_r_01.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"pid": "r-A001", "tp": [{"statement": "5일"}], "fp": [], "fn": []}) + "\n")
        f.write(json.dumps({"pid": "r-A002", "tp": [], "fp": [{"statement": "3일"}], "fn": [{"statement": "2일"}]}) + "\n")
    with open(os.path.join(ac_dir, "verdicts_r__qwen4_01.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"pid": "r-A001", "tp": [], "fp": [], "fn": [{"statement": "5일"}]}) + "\n")
        f.write(json.dumps({"pid": "r-A002", "tp": [], "fp": [{"statement": "3일"}], "fn": [{"statement": "2일"}]}) + "\n")

    class FakeEmbedder:
        def __init__(self, **kwargs):
            pass

        async def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

        async def aclose(self):
            pass

    monkeypatch.setattr(ev, "BgeEmbedder", FakeEmbedder)

    # 3) 기본 채점 — 꼬리표 파일은 섞이지 않음 (A001 tp → f1 1.0)
    result = asyncio.run(ev.score_ac(config=config, name="r"))
    assert result["items"]["A001"]["f1"] == 1.0
    assert result["summary"]["judge_input"] == "answer"
    assert result["summary"]["judge"] == "claude"
    assert os.path.isfile(os.path.join(runs_dir, "r.ac.json"))

    # 4) 꼬리표 채점 — 따로 저장, 기본 결과를 덮지 않음
    tagged = asyncio.run(ev.score_ac(config=config, name="r", judge="qwen4"))
    assert tagged["items"]["A001"]["f1"] == 0.0
    assert tagged["summary"]["judge"] == "qwen4"
    assert os.path.isfile(os.path.join(runs_dir, "r.ac.qwen4.json"))

    # 5) compare 'r@qwen4' 로 판정자별 결과 비교 가능
    outcome = cmp.run_compare(config, ["r"], ["r@qwen4"], force=True)   # 2문항 — 표본 부족 경고만
    assert outcome["exit_code"] == 0
    assert outcome["comparison"]["diff"] < 0


def test_packet_judge_input_mixed_stops(tmp_path):
    ac_dir = tmp_path
    with open(ac_dir / "packets_r_01.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"pid": "r-A1", "judge_input": "answer"}) + "\n")
    with open(ac_dir / "packets_r_02.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"pid": "r-A2", "judge_input": "answer_evidence"}) + "\n")
    with open(ac_dir / "packets_r_r2_01.jsonl", "w", encoding="utf-8") as f:   # 이름이 겹치는 다른 실행 → 무시
        f.write(json.dumps({"pid": "r_r2-A1"}) + "\n")
    with pytest.raises(AssertionError):
        ev.packet_judge_input(ac_dir=str(ac_dir), name="r")
    assert ev.packet_judge_input(ac_dir=str(ac_dir), name="r_r2") == "answer"   # 기록 없는 옛 묶음
    assert ev.packet_judge_input(ac_dir=str(ac_dir), name="none") == "answer"


#######################################################################################################
# T014 — 판정자 2종 일치도 (US3)
#######################################################################################################
def test_verdict_file_names_default_and_tagged():
    files = ["verdicts_r_01.jsonl", "verdicts_r_new1.jsonl", "verdicts_r__qwen4_01.jsonl",
             "verdicts_r_r2_01.jsonl", "packets_r_01.jsonl"]
    assert cmp.verdict_file_names(files, "r") == ["verdicts_r_01.jsonl", "verdicts_r_new1.jsonl", "verdicts_r_r2_01.jsonl"]
    assert cmp.verdict_file_names(files, "r", judge="qwen4") == ["verdicts_r__qwen4_01.jsonl"]


def test_load_verdicts_filters_other_runs_by_pid(tmp_path):
    with open(tmp_path / "verdicts_r_01.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"pid": "r-A1", "tp": [], "fp": [], "fn": []}) + "\n")
    with open(tmp_path / "verdicts_r_r2_01.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"pid": "r_r2-A1", "tp": [], "fp": [], "fn": []}) + "\n")
    assert list(cmp.load_verdicts(str(tmp_path), "r").keys()) == ["A1"]


def test_cohen_kappa_known_value():
    agree_rate, kappa = cmp.cohen_kappa(["y", "y", "n", "n"], ["y", "n", "n", "n"])
    assert agree_rate == pytest.approx(0.75)
    assert kappa == pytest.approx(0.5)
    assert cmp.cohen_kappa(["tp", "tp"], ["tp", "tp"]) == (1.0, 1.0)
    assert cmp.cohen_kappa([], []) == (None, None)


def test_agreement_identical_and_different():
    verdict = {"tp": [{"statement": "경조휴가는 5일이다"}], "fp": [{"statement": "급여 100%"}],
               "fn": [{"statement": "신청서를 낸다"}]}
    same = cmp.agreement({"A1": verdict}, {"A1": verdict}, judges=["claude", "qwen4"], name="r")
    assert same["kappa"] == 1.0
    assert same["disagreements"] == []
    assert same["n_facts"] == 3

    other = {"tp": [{"statement": "경조 휴가는 5일."}], "fp": [], "fn": [{"statement": "급여 100%"}]}
    diff = cmp.agreement({"A1": verdict}, {"A1": other}, judges=["claude", "qwen4"], name="r")
    assert diff["agree_rate"] < 1.0
    assert diff["confusion"]["tp→tp"] == 1                 # 띄어쓰기 · 문장부호가 달라도 같은 사실로 짝
    assert diff["confusion"]["fp→fn"] == 1
    assert diff["confusion"]["fn→none"] == 1
    assert len(diff["disagreements"]) == 2


def test_run_agree_writes_file_and_compare_warns_unstable(tmp_path):
    config = make_config(tmp_path)
    ac_dir = os.path.join(os.path.dirname(config["eval"]["runs_dir"]), "ac")
    with open(os.path.join(ac_dir, "verdicts_r_01.jsonl"), "w", encoding="utf-8") as f:
        for index in range(10):
            f.write(json.dumps({"pid": f"r-A{index}", "tp": [{"statement": f"사실 번호 {index} 맞음"}], "fp": [], "fn": []}) + "\n")
    with open(os.path.join(ac_dir, "verdicts_r__qwen4_01.jsonl"), "w", encoding="utf-8") as f:
        for index in range(10):
            label = "tp" if index < 3 else "fn"            # 7개를 반대로 판정 → κ 낮음
            f.write(json.dumps({"pid": f"r-A{index}", label: [{"statement": f"사실 번호 {index} 맞음"}]}) + "\n")
    outcome = cmp.run_agree(config, "r", ["claude", "qwen4"])
    assert outcome["exit_code"] == 0
    assert outcome["agreement"]["n_items"] == 10
    assert outcome["agreement"]["stable"] is False
    assert os.path.isfile(os.path.join(str(tmp_path), "eval", "compare", "agree", "r.json"))

    # compare 가 저장된 일치도를 보고 경고
    scores = {f"A{index}": (0.5, "single") for index in range(30)}
    write_run(config["eval"]["runs_dir"], "r", scores)
    result = cmp.run_compare(config, ["r"], ["r"])
    assert any("판정 불안정" in warning for warning in result["comparison"]["warnings"])


def test_run_agree_missing_judge_exit_2(tmp_path):
    config = make_config(tmp_path)
    assert cmp.run_agree(config, "r", ["claude", "qwen4"])["exit_code"] == 2
    assert cmp.run_agree(config, "r", ["claude"])["exit_code"] == 2


#######################################################################################################
# CLI 인자
#######################################################################################################
def test_cli_parses_compare_and_agree():
    from arag_app.cli import build_arg_parser
    parser = build_arg_parser()
    args = parser.parse_args(["eval", "compare", "--name", "a,b", "--vs", "c", "--metric", "f1",
                              "--rounds", "500", "--seed", "3", "--force"])
    assert (args.action, args.name, args.vs, args.metric, args.rounds, args.seed, args.force) == \
        ("compare", "a,b", "c", "f1", 500, 3, True)
    args = parser.parse_args(["eval", "agree", "--name", "r", "--judges", "claude,scout"])
    assert args.judges == "claude,scout"
    args = parser.parse_args(["eval", "packets", "--name", "r", "--judge-input", "answer_evidence"])
    assert args.judge_input == "answer_evidence"
    args = parser.parse_args(["eval", "score", "--name", "r", "--judge", "qwen4"])
    assert args.judge == "qwen4"
