#----------------------------------------------------------------------
# AR-011 답 문장 모순 판정(J9C) 단위 시험 — 서버 · DB 없이 돈다 (가짜 Decider · 임시 폴더)
# - 대상 : arag_verify.Verify 의 polarity (US1), cli.print_result 모순 줄 (US2), jev_judges 의 J9C 등록,
#          arag_app.polarity (변조 · 라벨 읽기 · 성적표 · 표본), calibrate J9C 문턱 제안 · jev-calib --polarity-labels (US3)
# - 근거 : specs/AR-011-verify-polarity/spec.md US1~US3 · FR-001~009, tasks T003 · T006 · T011 · T015
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_verify_polarity.py -q
#----------------------------------------------------------------------
import asyncio
import json
import os

import pytest

from arag_core import Decision, Evidence, PortError
from arag_verify import J9_QUESTION, J9C_QUESTION, Verify, VerifyConfig, VerifyInput


#######################################################################################################
# 가짜 포트 — 질문 글마다 다른 확률을 돌려줌 (J9 · J9C 를 따로 셈)
#######################################################################################################
class FakePolarityDecider:
    model_name = "fake"

    #------------------------------------------------------------------
    # -option : j9 = J9 확률 목록 (차례로), j9c = J9C 확률 목록 (차례로), fail_j9c = J9C 에서 PortError
    #------------------------------------------------------------------
    def __init__(self, j9:list|None=None, j9c:list|None=None, fail_j9c:bool=False):
        self.j9 = list(j9 or [])
        self.j9c = list(j9c or [])
        self.fail_j9c = fail_j9c
        self.calls:list = []              # [(질문, state), …]

    async def yesno_many(self, items):
        decisions:list = []
        for state, question in items:
            self.calls.append((question, state))
            if question == J9_QUESTION:
                decisions.append(Decision(p_true=self.j9.pop(0)))
            else:
                if self.fail_j9c:
                    raise PortError("jev", "down")
                decisions.append(Decision(p_true=self.j9c.pop(0)))
        return decisions

    def questions_asked(self, question:str)->list:
        asked:list = []
        for asked_question, state in self.calls:
            if asked_question == question:
                asked.append(state)
        return asked


def make_evidence(eid:str, text:str)->Evidence:
    return Evidence(eid=eid, doc_id="d_a", doc_title="규정", chunk_ids=[f'd_a:{eid}'], text=text)


ANSWER = "휴가는 3일이다 [E1]. 경조금은 50만원이다 [E2]. 화환은 본부장이 직접 전달한다 [E2]."
EVIDENCE = [make_evidence("E1", "본인 결혼 휴가 5일"), make_evidence("E2", "경조금 50만원 지급")]


#######################################################################################################
# US1 — Verify polarity
#######################################################################################################
# 꺼짐이면 J9C 를 묻지 않고 출력 모양 · 호출 수가 예전과 같다 (US1-1, SC-001)
def test_polarity_off_is_unchanged():
    decider = FakePolarityDecider(j9=[0.1, 0.9, 0.2])
    output = asyncio.run(Verify(decider=decider).run(VerifyInput(answer=ANSWER, evidence=EVIDENCE)))
    assert decider.questions_asked(J9C_QUESTION) == []
    assert output.jev_calls == 3
    assert output.contradicted == []
    for sentence_row in output.sentences:
        assert set(sentence_row.keys()) == {"text", "cited", "p", "ok"}     # 새 키 없음
    assert len(output.failed) == 2 and output.verdict == "fail"


# 켬이면 걸린 문장에만 J9C, 문턱으로 contradict / unsupported (US1-2)
def test_polarity_on_judges_failed_only():
    decider = FakePolarityDecider(j9=[0.1, 0.9, 0.2], j9c=[0.8, 0.3])
    verify = Verify(decider=decider, cfg=VerifyConfig(polarity=True, contradict_threshold=0.5))
    output = asyncio.run(verify.run(VerifyInput(answer=ANSWER, evidence=EVIDENCE)))
    j9c_states = decider.questions_asked(J9C_QUESTION)
    assert len(j9c_states) == 2                                    # 걸린 2문장에만
    assert "휴가는 3일이다" in j9c_states[0] and "본인 결혼 휴가 5일" in j9c_states[0]   # J9 와 같은 입력 (인용 근거)
    assert "[E1]" not in j9c_states[0]
    assert output.jev_calls == 5
    polarities = [row["polarity"] for row in output.sentences]
    assert polarities == ["contradict", "supported", "unsupported"]
    assert output.sentences[0]["p_contradict"] == pytest.approx(0.8)
    assert output.sentences[1]["p_contradict"] is None
    assert output.contradicted == ["휴가는 3일이다 [E1]."]
    assert output.failed == ["휴가는 3일이다 [E1].", "화환은 본부장이 직접 전달한다 [E2]."]   # failed 는 그대로 (FR-008)


# 걸린 문장이 없으면 J9C 호출 0 (SC-002 추가 호출)
def test_polarity_on_all_pass_no_extra_call():
    decider = FakePolarityDecider(j9=[0.9, 0.9, 0.9])
    verify = Verify(decider=decider, cfg=VerifyConfig(polarity=True))
    output = asyncio.run(verify.run(VerifyInput(answer=ANSWER, evidence=EVIDENCE)))
    assert decider.questions_asked(J9C_QUESTION) == [] and output.jev_calls == 3
    assert [row["polarity"] for row in output.sentences] == ["supported"] * 3


# J9C 실패 → J9 결과 유지, degraded 'jev_polarity', 걸린 문장은 unsupported (US1-3, FR-006)
def test_polarity_failure_degrades():
    decider = FakePolarityDecider(j9=[0.1, 0.9, 0.2], fail_j9c=True)
    verify = Verify(decider=decider, cfg=VerifyConfig(polarity=True))
    output = asyncio.run(verify.run(VerifyInput(answer=ANSWER, evidence=EVIDENCE)))
    assert output.status == "degraded" and output.degraded == ["jev_polarity"]
    assert output.verdict == "fail" and len(output.failed) == 2
    assert output.contradicted == []
    assert output.sentences[0]["polarity"] == "unsupported" and output.sentences[0]["p_contradict"] is None


# 거절 답은 J9 · J9C 모두 안 묻는다 (Edge Case)
def test_polarity_skips_refusal():
    decider = FakePolarityDecider()
    verify = Verify(decider=decider, cfg=VerifyConfig(polarity=True))
    output = asyncio.run(verify.run(VerifyInput(answer="제공된 문서에서 해당 내용을 찾을 수 없습니다.", evidence=EVIDENCE)))
    assert output.verdict == "skipped" and decider.calls == []


# J9C 는 판정 목록에 등록 — 질문 글로 판정 id 를 찾을 수 있다 (FR-005, T003)
def test_j9c_registered_in_judge_questions():
    from arag_app.jev_judges import judge_questions
    questions = judge_questions(config={})
    assert questions["J9C"] == J9C_QUESTION == "이 문장은 근거와 모순되는가?"
    question_to_judge = {question: judge_id for judge_id, question in questions.items()}
    assert question_to_judge[J9C_QUESTION] == "J9C"


#######################################################################################################
# US2 — CLI 표시
#######################################################################################################
def make_result(verify:dict)->dict:
    return {"answer": "답", "evidence": [], "timings_ms": {"total": 1.0}, "counts": {}, "degraded": [],
            "route": "simple", "verify": verify}


# 모순 문장이 있으면 *검증: 줄 뒤에 '모순 문장:' (US2-1)
def test_cli_prints_contradicted(capsys):
    from arag_app import cli
    cli.print_result("질문", make_result({"verdict": "fail", "failed": ["휴가는 3일이다."],
                                          "contradicted": ["휴가는 3일이다."]}), show_evidence=False)
    printed = capsys.readouterr().out
    assert "*검증:fail 걸린 문장:['휴가는 3일이다.'] 모순 문장:['휴가는 3일이다.']" in printed


# 꺼짐(키 없음) · 모순 없음이면 줄 모양이 예전과 같다 (US2-2)
def test_cli_line_unchanged_without_contradicted(capsys):
    from arag_app import cli
    cli.print_result("질문", make_result({"verdict": "fail", "failed": ["a"]}), show_evidence=False)
    cli.print_result("질문", make_result({"verdict": "fail", "failed": ["a"], "contradicted": []}), show_evidence=False)
    printed = capsys.readouterr().out
    assert printed.count("*검증:fail 걸린 문장:['a']\n") == 2 and "모순 문장" not in printed


#######################################################################################################
# US3 — 변조 · 라벨 · 성적표
#######################################################################################################
# 숫자 바꾸기 — 근거에 있는 숫자만, 바뀐 값은 근거에 없음, 인용 번호 · 목록 번호는 그대로
def test_perturb_number():
    from arag_app.polarity import perturb_number
    evidence = "| 본인 결혼 | 5 | 500,000 | 화환 지급 |"
    assert perturb_number("경조휴가는 5일입니다 [E1].", evidence) == "경조휴가는 7일입니다 [E1]."
    assert perturb_number("경조금은 500,000원입니다 [E1].", evidence) == "경조금은 1,000,000원입니다 [E1]."
    assert perturb_number("1. 경조금은 500,000원 [E1]", evidence) == "1. 경조금은 1,000,000원 [E1]"
    assert perturb_number("근거에 없는 30일 [E1]", evidence) == ""                 # 근거에 없는 숫자는 안 바꿈
    assert perturb_number("휴가 2일 [E1]", "휴가 2일 또는 4일") == "휴가 5일 [E1]"   # 4일은 근거에 있어 건너뜀


# 부정어 바꾸기 — 긴 표현 먼저, 마지막 자리 하나만
def test_perturb_negation():
    from arag_app.polarity import perturb_negation
    assert perturb_negation("경조금은 지급됩니다 [E1].") == "경조금은 지급되지 않습니다 [E1]."
    assert perturb_negation("분할 사용이 불가능합니다.") == "분할 사용이 가능합니다."
    assert perturb_negation("위임할 수 없습니다.") == "위임할 수 있습니다."
    assert perturb_negation("휴가는 5일이다.") == ""


# 조건 덧붙이기 — 근거에 그 낱말이 있으면 다음 템플릿, 같은 입력이면 같은 결과
def test_add_condition():
    from arag_app.polarity import ADDITION_TEMPLATES, add_condition
    first = add_condition("휴가는 5일 [E1].", "근거", seed_text="A001:0")
    assert first.startswith("휴가는 5일. ")                                    # 인용을 떼고 " ." 정리
    assert first == add_condition("휴가는 5일 [E1].", "근거", seed_text="A001:0")
    every_guard = " ".join(guard for _template, guard in ADDITION_TEMPLATES)
    assert add_condition("휴가는 5일.", every_guard, seed_text="x") == ""


# 실제 흐름 예측 — J9 통과면 supported, 아니면 J9C 문턱
def test_predict_polarity():
    from arag_app.polarity import predict_polarity
    assert predict_polarity(0.9, 0.9, 0.4, 0.5) == "supported"
    assert predict_polarity(0.1, 0.6, 0.4, 0.5) == "contradict"
    assert predict_polarity(0.1, 0.4, 0.4, 0.5) == "unsupported"


# 라벨 파일 — 형식이 틀린 줄은 문제로 알리고 뺌
def test_read_labels_validates(tmp_path):
    from arag_app.polarity import read_labels
    path = tmp_path / "labels.jsonl"
    lines = [json.dumps({"sentence": "a", "evidence": ["b"], "label": "contradict"}, ensure_ascii=False),
             json.dumps({"sentence": "a", "evidence": ["b"], "label": "모순"}, ensure_ascii=False),
             "", "# 주석"]
    path.write_text("\n".join(lines), encoding="utf-8")
    labels, problems = read_labels(str(path))
    assert len(labels) == 1 and labels[0]["source"] == "manual" and len(problems) == 1


# 합성 라벨 : 모순 n_c · 미지지 n_u · 지지 n_s (J9 · J9C 확률을 라벨에 맞춰 둠)
def synthetic_labels(n_c:int=20, n_u:int=20, n_s:int=20)->list:
    labels:list = []
    for index in range(n_c):
        labels.append({"id": f'C{index}', "item_id": f'A{index:03d}', "set": "v2", "sentence": f'모순 {index}',
                       "evidence": ["근거"], "label": "contradict", "source": "perturb", "kind": "number"})
    for index in range(n_u):
        labels.append({"id": f'U{index}', "item_id": f'A{index:03d}', "set": "v2", "sentence": f'미지지 {index}',
                       "evidence": ["근거"], "label": "unsupported", "source": "perturb", "kind": "swap"})
    for index in range(n_s):
        labels.append({"id": f'S{index}', "item_id": f'G1{index:02d}', "set": "gov", "sentence": f'지지 {index}',
                       "evidence": ["근거"], "label": "supported", "source": "manual", "kind": "orig"})
    return labels


class LabelDecider:
    #------------------------------------------------------------------
    # 문장 글로 확률을 정함 — 모순 : J9 0.1 · J9C 0.9, 미지지 : J9 0.1 · J9C 0.2 (10건 중 1건은 0.7), 지지 : J9 0.9 · J9C 0.1
    #------------------------------------------------------------------
    def __init__(self):
        self.count = 0

    async def yesno_many(self, items):
        decisions:list = []
        for state, question in items:
            self.count += 1
            is_j9 = question == J9_QUESTION
            if "문장: 모순" in state:
                p_true = 0.1 if is_j9 else 0.9
            elif "문장: 미지지" in state:
                number = int(state.split("미지지 ")[1].split("\n")[0])
                p_true = 0.1 if is_j9 else (0.7 if number % 10 == 0 else 0.2)
            else:
                p_true = 0.9 if is_j9 else 0.1
            decisions.append(Decision(p_true=p_true))
        return decisions


# 성적표 — 혼동표 · 정밀도 · 재현율 · 미지지→모순, 표본 부족 (US3-1 · US3-2)
def test_polarity_report_scores():
    from arag_app.polarity import polarity_report, score_labels
    scored = asyncio.run(score_labels(labels=synthetic_labels(), decider=LabelDecider()))
    report = polarity_report(scored=scored, j9_threshold=0.4, contradict_threshold=0.5)
    overall = report["overall"]
    assert overall["confusion"]["contradict"]["contradict"] == 20
    assert overall["confusion"]["unsupported"]["contradict"] == 2              # 0 · 10 번
    assert overall["contradict_precision"] == pytest.approx(20 / 22)
    assert overall["contradict_recall"] == pytest.approx(1.0)
    assert overall["unsupported_as_contradict"] == pytest.approx(0.1)
    assert set(report["by_source"].keys()) == {"perturb", "manual"}
    assert set(report["by_question"].keys()) == {"J9C", "J9C_alt"}
    assert report["best"]["threshold"] == pytest.approx(0.25)                  # 정밀도 0.909 ≥ 0.9 · 재현율 1.0 인 첫 문턱
    assert report["best"]["precision"] >= 0.9

    small = polarity_report(scored=scored[:10], j9_threshold=0.4, contradict_threshold=0.5)
    assert small["enough"] is False and small["overall"] is None


# jev-calib --polarity-labels (평가 run 없이) → polarity.md · J9 · J9C 표본 · 캐시, AR-012 conformal 이 읽는 형식
def test_run_jev_calib_with_polarity_labels(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from arag_app import calibrate as calib
    from arag_app.conformal import read_j9_samples

    labels_path = tmp_path / "labels.jsonl"
    with open(labels_path, "w", encoding="utf-8") as f:
        for label in synthetic_labels(n_c=40, n_u=40, n_s=40):
            f.write(json.dumps(label, ensure_ascii=False) + "\n")
    config = {"_root": str(tmp_path), "eval": {"calib": {"out_dir": "calib", "split_file": "none.json"}},
              "jev": {"model": "jev-test", "thresholds": {"verify": 0.4}}, "verify": {"contradict_threshold": 0.5}}
    decider = LabelDecider()
    result = calib.run_jev_calib(config=config, names=[], fit=True, out_name="pol",
                                 polarity_labels=str(labels_path), polarity_decider=decider)
    assert result["exit_code"] == 0
    out_dir = result["out_dir"]
    for file_name in ["polarity.md", "polarity.json", "polarity_scored.jsonl", "samples.jsonl", "report.md", "suggest.toml"]:
        assert os.path.isfile(os.path.join(out_dir, file_name)), file_name
    report_text = open(os.path.join(out_dir, "report.md"), encoding="utf-8").read()
    assert "| J9C |" in report_text                                            # 성적표에 J9C 줄 (SC-005)
    assert "verify.contradict_threshold" in open(os.path.join(out_dir, "suggest.toml"), encoding="utf-8").read()
    j9_samples = read_j9_samples(os.path.join(out_dir, "samples.jsonl"))
    assert len(j9_samples) == 120 and sum(sample["label"] for sample in j9_samples) == 40

    # 같은 라벨이면 캐시 — Jev 를 다시 부르지 않음
    calls_before = decider.count
    calib.run_jev_calib(config=config, names=[], out_name="pol", polarity_labels=str(labels_path), polarity_decider=decider)
    assert decider.count == calls_before


# J9C 문턱 제안 — 모순 정밀도 ≥ 0.9 에서 재현율 최대, 표본 부족이면 알림
def test_suggest_thresholds_j9c():
    pytest.importorskip("numpy")
    from arag_app import calibrate as calib
    samples:list = []
    for index in range(40):
        prob = (index + 0.5) / 40
        samples.append({"judge": "J9C", "split": "calib", "label": 1 if prob >= 0.6 else 0, "prob_raw": prob,
                        "item_id": f'A{index}', "slice": {}})
    config = {"verify": {"contradict_threshold": 0.5}, "jev": {"thresholds": {}}, "analyze": {}}
    suggestions = calib.suggest_thresholds(config=config, samples=samples, table=None)
    assert suggestions["J9C"]["suggested"] == pytest.approx(0.6)
    assert suggestions["J9C"]["current"] == 0.5
    few = calib.suggest_thresholds(config=config, samples=samples[:10], table=None)
    assert "표본 부족" in few["J9C"]["note"]
