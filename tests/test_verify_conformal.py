#----------------------------------------------------------------------
# AR-012 US2 · US3 단위 시험 — verify 에서 conformal 문턱으로 문장 거르기 · 전부 걸러질 때 거절
# - 서버 · DB · GPU 없이 돈다 (가짜 Jev Decider · 가짜 LLM · 가짜 블록)
# - 대상
#   · conformal_settings : 끔=적용 안 함(경고 없음), 보정 끔=경고 후 미적용, threshold 0=미적용, basis raw=미적용
#   · Verify : conformal_threshold 없으면 문장 dict · span 이 예전과 똑같음, 있으면 conformal_ok · conformal_failed
#   · Pipeline._apply_verify : action="conformal" → 재생성 없이 문장 삭제 + UNVERIFIED_NOTE + reset("verify")
#                              전부 걸러짐 + refuse_when_empty → REFUSAL_TEXT · refused=True · 근거(citations) 유지
#   · evaluate.report : conformal 을 적용한 run 에만 문장 유지율 · 빈 응답률
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_verify_conformal.py -q
#----------------------------------------------------------------------
import asyncio
import json
import os
from types import SimpleNamespace

from arag_app.conformal_apply import conformal_settings, filter_answer
from arag_app.evaluate import report
from arag_app.pipeline import UNVERIFIED_NOTE, Pipeline
from arag_app.stream_view import StreamCheck
from arag_core.contracts import EVENT_SINK, EventSink, Evidence
from arag_core.recorder import NOOP_RECORDER
from arag_generate import REFUSAL_TEXT, Generate, GenerateConfig
from arag_verify import Verify, VerifyConfig, VerifyInput

EVIDENCE = [Evidence(eid="E1", doc_id="d1", doc_title="경조사지원규정", text="본인 결혼 경조휴가 5일", rel=0.9),
            Evidence(eid="E2", doc_id="d2", doc_title="복무규정", text="휴가 신청은 3일 전", rel=0.8)]

# 문장 3개 — 가짜 Jev 가 문장 글에 든 낱말로 확률을 정함 (아래 FakeDecider)
ANSWER = "경조휴가는 5일입니다 [E1]. 휴가 신청은 3일 전에 합니다 [E2]. 회사가 축하금 100만원을 줍니다 [E1]."
PROB_BY_WORD = {"경조휴가": 0.95, "신청": 0.62, "축하금": 0.20}


#======================================================================
# 가짜 Jev — 문장 글에 든 낱말로 p_true 를 돌려줌 (호출 수 셈)
#======================================================================
class FakeDecider:
    def __init__(self, prob_by_word:dict, default_prob:float=0.9):
        self.prob_by_word = prob_by_word
        self.default_prob = default_prob
        self.calls:int = 0

    async def yesno_many(self, items:list):
        decisions:list = []
        for state_text, question in items:
            self.calls += 1
            sentence_line = state_text.split("\n")[0]          # '문장: …' 줄만 봄 (근거 글은 안 봄)
            prob = self.default_prob
            for word, word_prob in self.prob_by_word.items():
                if word in sentence_line:
                    prob = word_prob
            decisions.append(SimpleNamespace(p_true=prob))
        return decisions


#======================================================================
# 가짜 LLM — 재생성이 일어나면 안 되므로 부르면 셈만
#======================================================================
class CountingLLM:
    def __init__(self):
        self.calls:int = 0

    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        self.calls += 1
        raise AssertionError("conformal 분기는 다시 생성하면 안 됨")


#======================================================================
# 가짜 Recorder — span 에 남긴 output 을 모음
#======================================================================
class SpanRecorder:
    def __init__(self):
        self.outputs:list = []

    def span(self, name, **kwargs):
        recorder = self

        class _Span:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def set(self, **values):
                recorder.outputs.append(values.get("output"))
        return _Span()


#----------------------------------------------------------------------
# 시험용 Pipeline — verify 블록만 진짜(가짜 Jev), 나머지는 쓰지 않음
# -option : action = [verify].action, threshold = conformal 문턱(None 이면 끔), refuse_when_empty
#----------------------------------------------------------------------
def make_pipeline(action:str="conformal", threshold:float|None=0.5, refuse_when_empty:bool=False,
                  prob_by_word:dict|None=None, max_sentences:int=8):
    if prob_by_word is None:
        prob_by_word = PROB_BY_WORD
    llm = CountingLLM()
    decider = FakeDecider(prob_by_word)
    verify_block = Verify(decider=decider, cfg=VerifyConfig(fail_threshold=0.4, conformal_threshold=threshold,
                                                            max_sentences=max_sentences))
    blocks = {"retrieve": None, "analyze": None, "generate": Generate(llm=llm, cfg=GenerateConfig()),
              "summarize": None, "aggregate": None, "reason": None, "replan": None, "query": None,
              "verify": verify_block}
    config = {"retrieve": {"version_filter": "all"}, "analyze": {}, "agent": {}, "routing": {},
              "verify": {"enabled": True, "action": action}}
    pipeline = Pipeline(blocks=blocks, chunks=None, closers=[], config=config, recorder=NOOP_RECORDER)
    # from_config 가 하는 일 대신 — 설정 해석 결과를 직접 넣음
    verify_section = {"action": action, "conformal": {"alpha": 0.1, "threshold": threshold or 0.0, "basis": "cal",
                                                      "refuse_when_empty": refuse_when_empty}}
    pipeline.conformal_settings = conformal_settings(verify_section=verify_section, calibration_active=True)
    return pipeline, llm, decider


#----------------------------------------------------------------------
# 사건 받는 곳을 걸고 _apply_verify 돌리기 => (결과, 사건 목록, 화면 확인기)
#   => 처음 답은 이미 화면에 흘렀다고 보고 token 사건을 먼저 넣음 (AR-010 흐름과 같게)
#----------------------------------------------------------------------
def run_apply_verify(pipeline, answer:str=ANSWER, citations:list|None=None):
    if citations is None:
        citations = [{"eid": "E1", "doc_id": "d1", "page": 3}]
    events:list = []

    async def on_event(event):
        events.append(event)

    async def scenario():
        sink = EventSink(on_event)
        token = EVENT_SINK.set(sink)
        try:
            await sink.token(answer)                          # 처음 답이 흘렀음
            result = {"answer": answer, "refused": False, "citations": list(citations),
                      "timings_ms": {"total": 1.0}}
            counts = {"jev": 0, "qwen_large": 0, "tokens_in_large": 0, "tokens_out_large": 0}
            return await pipeline._apply_verify(result=result, question="q", history=[], evidence=EVIDENCE,
                                                extra_input=None, counts=counts)
        finally:
            EVENT_SINK.reset(token)

    result = asyncio.run(scenario())
    check = StreamCheck()
    # 파이프라인이 내는 근거 사건 대신 — 없으면 화면 거르개가 [E1] 을 모르는 인용으로 보고 지움
    asyncio.run(check.on_event({"type": "evidence", "items": [{"eid": "E1"}, {"eid": "E2"}]}))
    for event in events:
        asyncio.run(check.on_event(event))
    asyncio.run(check.on_event({"type": "done", "result": {"answer": result["answer"]}}))
    return result, events, check


#======================================================================
# T013 — 설정 해석 (끔 · 보정 끔 · threshold 0 · basis raw · 켬)
#======================================================================

def test_settings_off_by_default_no_warning():
    settings = conformal_settings(verify_section={"action": "mark"}, calibration_active=False)
    assert settings["active"] is False and settings["threshold"] is None and settings["warning"] == ""


def test_settings_calibration_off_warns_and_disables():
    section = {"action": "conformal", "conformal": {"alpha": 0.1, "threshold": 0.55, "basis": "cal"}}
    settings = conformal_settings(verify_section=section, calibration_active=False)
    assert settings["active"] is False and settings["threshold"] is None
    assert "보정" in settings["warning"]


def test_settings_zero_threshold_disables():
    section = {"action": "conformal", "conformal": {"alpha": 0.1, "threshold": 0.0, "basis": "cal"}}
    settings = conformal_settings(verify_section=section, calibration_active=True)
    assert settings["active"] is False and "threshold" in settings["warning"]


def test_settings_raw_basis_disables():
    section = {"action": "conformal", "conformal": {"alpha": 0.1, "threshold": 0.5, "basis": "raw"}}
    settings = conformal_settings(verify_section=section, calibration_active=True)
    assert settings["active"] is False and "basis" in settings["warning"]


def test_settings_on():
    section = {"action": "conformal", "conformal": {"alpha": 0.1, "threshold": 0.55, "basis": "cal",
                                                    "refuse_when_empty": True}}
    settings = conformal_settings(verify_section=section, calibration_active=True)
    assert settings["active"] is True and settings["threshold"] == 0.55 and settings["alpha"] == 0.1
    assert settings["refuse_when_empty"] is True and settings["warning"] == ""


def test_settings_accepts_override_keys():
    # --override verify.conformal.threshold=0.6 → {"conformal.threshold": 0.6} (설정 파일 값보다 우선)
    section = {"action": "conformal", "conformal": {"threshold": 0.0}, "conformal.threshold": 0.6,
               "conformal.refuse_when_empty": True}
    settings = conformal_settings(verify_section=section, calibration_active=True)
    assert settings["active"] is True and settings["threshold"] == 0.6 and settings["refuse_when_empty"] is True


#======================================================================
# T013 · T014 — Verify 블록 (끔이면 모양 그대로, 켜면 conformal_ok)
#======================================================================

def test_verify_block_off_keeps_shape():
    recorder = SpanRecorder()
    block = Verify(decider=FakeDecider(PROB_BY_WORD), cfg=VerifyConfig(fail_threshold=0.4), recorder=recorder)
    output = asyncio.run(block.run(VerifyInput(answer=ANSWER, evidence=EVIDENCE)))
    for sentence_row in output.sentences:
        assert set(sentence_row.keys()) == {"text", "cited", "p", "ok"}     # 예전과 같은 키
    assert output.conformal_failed == []
    assert recorder.outputs == [{"sentences": output.sentences, "verdict": "fail"}]   # span output 모양도 그대로


def test_verify_block_with_threshold_marks_conformal_ok():
    recorder = SpanRecorder()
    block = Verify(decider=FakeDecider(PROB_BY_WORD), cfg=VerifyConfig(fail_threshold=0.4, conformal_threshold=0.7),
                   recorder=recorder)
    output = asyncio.run(block.run(VerifyInput(answer=ANSWER, evidence=EVIDENCE)))
    flags = [sentence_row["conformal_ok"] for sentence_row in output.sentences]
    assert flags == [True, False, False]                       # 0.95 통과 · 0.62 · 0.20 탈락
    assert [sentence_row["ok"] for sentence_row in output.sentences] == [True, True, False]   # J9 문턱 판정은 그대로
    assert len(output.conformal_failed) == 2 and output.failed == [output.sentences[2]["text"]]
    assert recorder.outputs[0]["conformal"] == {"threshold": 0.7, "failed": 2}


#======================================================================
# T013 · T016 · T017 — Pipeline._apply_verify
#======================================================================

def test_apply_verify_mark_is_unchanged():
    # action mark (기본) — conformal 키 없음, 답 그대로, reset 없음
    pipeline, _llm, _decider = make_pipeline(action="mark", threshold=None)
    result, events, _check = run_apply_verify(pipeline)
    assert result["answer"] == ANSWER and "conformal" not in result["verify"]
    assert set(result["verify"].keys()) == {"verdict", "failed", "sentences", "action", "regenerated"}
    assert [event for event in events if event["type"] == "reset"] == []


def test_apply_verify_conformal_inactive_keeps_answer():
    # action conformal 인데 문턱 없음(보정 끔 · threshold 0) → 답 그대로, 미적용 사유 기록
    pipeline, _llm, _decider = make_pipeline(action="conformal", threshold=None)
    pipeline.conformal_settings = conformal_settings(
        verify_section={"action": "conformal", "conformal": {"threshold": 0.5}}, calibration_active=False)
    result, events, _check = run_apply_verify(pipeline)
    assert result["answer"] == ANSWER
    assert result["verify"]["conformal"]["applied"] is False and "보정" in result["verify"]["conformal"]["reason"]
    assert [event for event in events if event["type"] == "reset"] == []


def test_apply_verify_conformal_removes_low_sentences():
    pipeline, llm, decider = make_pipeline(action="conformal", threshold=0.5)
    result, events, check = run_apply_verify(pipeline)
    # 0.20 문장만 지워지고 안내 문구가 붙음 — 재생성 없음
    assert llm.calls == 0 and decider.calls == 3
    assert "축하금" not in result["answer"] and "경조휴가는 5일입니다 [E1]." in result["answer"]
    assert result["answer"].endswith(UNVERIFIED_NOTE)
    assert result["refused"] is False and result["verify"]["regenerated"] is False
    record = result["verify"]["conformal"]
    assert record["applied"] is True and record["alpha"] == 0.1 and record["threshold"] == 0.5
    assert record["basis"] == "cal" and len(record["removed"]) == 1 and "축하금" in record["removed"][0]
    assert record["checked"] == 3 and record["kept"] == 2 and record["empty"] is False
    # AR-010 — reset("verify") 뒤 고친 답, 화면 마지막 답 = 저장된 답
    assert [event["reason"] for event in events if event["type"] == "reset"] == ["verify"]
    assert check.screen_answer == result["answer"] and check.filter.mismatch == 0


def test_apply_verify_conformal_all_pass_no_reset():
    pipeline, _llm, _decider = make_pipeline(action="conformal", threshold=0.1)
    result, events, _check = run_apply_verify(pipeline)
    assert result["answer"] == ANSWER and result["verify"]["conformal"]["removed"] == []
    assert result["verify"]["conformal"]["kept"] == 3
    assert [event for event in events if event["type"] == "reset"] == []


#======================================================================
# T019 · T020 — 전부 걸러질 때
#======================================================================

def test_all_removed_refuses_and_keeps_evidence():
    pipeline, llm, _decider = make_pipeline(action="conformal", threshold=0.99, refuse_when_empty=True)
    citations = [{"eid": "E1", "doc_id": "d1", "page": 3}, {"eid": "E2", "doc_id": "d2", "page": 7}]
    result, _events, check = run_apply_verify(pipeline, citations=citations)
    assert result["answer"] == REFUSAL_TEXT and result["refused"] is True
    assert result["citations"] == citations                        # 근거(문서 · 쪽) 유지
    record = result["verify"]["conformal"]
    assert record["empty"] is True and record["refused_empty"] is True and record["kept"] == 0
    assert llm.calls == 0
    assert check.screen_answer == result["answer"] and check.filter.mismatch == 0


def test_all_removed_without_refuse_leaves_note_only():
    pipeline, _llm, _decider = make_pipeline(action="conformal", threshold=0.99, refuse_when_empty=False)
    result, _events, _check = run_apply_verify(pipeline)
    assert result["answer"] == UNVERIFIED_NOTE and result["refused"] is False
    assert result["verify"]["conformal"]["empty"] is True and result["verify"]["conformal"]["refused_empty"] is False


def test_unchecked_sentences_beyond_max_are_kept():
    # max_sentences=2 → 3번째 문장은 검사 안 함 → 앞 두 문장이 걸러져도 빈 답 아님
    pipeline, _llm, _decider = make_pipeline(action="conformal", threshold=0.99, refuse_when_empty=True,
                                           max_sentences=2)
    result, _events, _check = run_apply_verify(pipeline)
    assert result["refused"] is False and "축하금" in result["answer"]
    assert result["verify"]["conformal"]["checked"] == 2 and result["verify"]["conformal"]["empty"] is False


def test_filter_answer_pure():
    sentences = [{"text": "가나다라마 [E1].", "conformal_ok": False}, {"text": "바사아자차 [E2].", "conformal_ok": True}]
    new_answer, is_empty = filter_answer(answer="가나다라마 [E1]. 바사아자차 [E2].", sentences=sentences)
    assert new_answer == "바사아자차 [E2].\n" + UNVERIFIED_NOTE and is_empty is False


#======================================================================
# T021 — evaluate report 에 문장 유지율 · 빈 응답률
#======================================================================

def test_report_conformal_rates(tmp_path):
    runs_dir = str(tmp_path)
    base_row = {"answerable": True, "doc_hit": 1, "rr": 1.0, "evidence_hits": 1, "evidence_final": 1,
                "distractors": 0, "route": "simple", "type": "single", "set": "v2", "evidence_docs": [], "answer": "a",
                "timings_ms": {"total": 1000},
                "counts": {"jev": 1, "qwen_large": 1, "evidence_tokens": 10, "tokens_in_large": 1, "tokens_out_large": 1}}
    rows:list = []
    conformal_records = [{"applied": True, "checked": 4, "kept": 3, "empty": False, "refused_empty": False},
                         {"applied": True, "checked": 2, "kept": 0, "empty": True, "refused_empty": True},
                         {"applied": False, "reason": "보정 끔"}]
    for index, record in enumerate(conformal_records):
        row = dict(base_row)
        row["id"] = f'A{index:03d}'
        row["refused"] = record.get("refused_empty", False)
        row["verify"] = {"verdict": "fail", "failed": [], "sentences": [], "action": "conformal", "conformal": record}
        rows.append(row)
    with open(os.path.join(runs_dir, "c1.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    config = {"eval": {"runs_dir": runs_dir, "sets": {}}}
    summary = report_with_items(config=config, name="c1")
    assert summary["conformal_applied"] == 2
    assert summary["conformal_keep_rate"] == 3 / 6                  # 남은 문장 / 검사한 문장
    assert summary["conformal_empty_rate"] == 1 / 2                 # 전부 걸러진 문항 / 적용 문항
    assert summary["conformal_refused"] == 1


def test_report_without_conformal_has_no_keys(tmp_path):
    runs_dir = str(tmp_path)
    row = {"id": "A000", "answerable": True, "refused": False, "doc_hit": 1, "rr": 1.0, "evidence_hits": 1,
           "evidence_final": 1, "distractors": 0, "route": "simple", "type": "single", "set": "v2", "evidence_docs": [], "answer": "a",
           "verify": {"verdict": "pass", "failed": [], "sentences": [], "action": "mark", "regenerated": False},
           "timings_ms": {"total": 1000},
           "counts": {"jev": 1, "qwen_large": 1, "evidence_tokens": 10, "tokens_in_large": 1, "tokens_out_large": 1}}
    with open(os.path.join(runs_dir, "m1.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = report_with_items(config={"eval": {"runs_dir": runs_dir, "sets": {}}}, name="m1")
    for key in summary:
        assert not key.startswith("conformal")


#----------------------------------------------------------------------
# report 는 평가 문항 파일도 읽으므로(정답 문서 재현율) 시험에서는 빈 문항으로 바꿔 부름
#----------------------------------------------------------------------
def report_with_items(config:dict, name:str)->dict:
    from arag_app import evaluate
    original_items_for_rows = evaluate.items_for_rows
    evaluate.items_for_rows = lambda config, rows: {}
    try:
        return report(config=config, name=name)
    finally:
        evaluate.items_for_rows = original_items_for_rows
