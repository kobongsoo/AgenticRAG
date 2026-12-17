#----------------------------------------------------------------------
# AR-004 US1 판끼리 상충할 때 시점으로 설명하기 — 단위 시험 (모델 서버 · DB 없이)
# - 무엇 : version_policy.conflict_version_note, Generate [상충] 글, Pipeline._attach_version_notes,
#          Conflict.version_note 계약(옛 기록 읽기)
# - 실행 : .venv/bin/python -m pytest tests/test_version_conflict_note.py -q
# - 고정 데이터 : tests/fixtures/version_conflict_case.json (동호회규정 2판 · 교통비 2판 · 판 묶음 밖 1 · 미상 판 1)
#----------------------------------------------------------------------
import json
import os
from types import SimpleNamespace

from arag_app.pipeline import Pipeline
from arag_app.version_policy import conflict_version_note
from arag_core import Evidence, Fact
from arag_core.contracts import Conflict
from arag_generate import Generate, GenerateConfig, GenerateInput

FIXTURE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "version_conflict_case.json")
LABEL_DATE = "2026-12-01"            # 평가 기준일 (onto) — 동호회 · 교통비 2025 판이 현행


#----------------------------------------------------------------------
# 고정 데이터 읽기
# -out: case:dict = {"version_docs", "evidence", "facts"}
#----------------------------------------------------------------------
def load_case()->dict:
    with open(FIXTURE_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    evidence:list = []
    for item in raw["evidence"]:
        evidence.append(Evidence(eid=item["eid"], doc_id=item["doc_id"], doc_title=item["doc_title"], text=item["text"]))
    facts:list = []
    for item in raw["facts"]:
        facts.append(Fact(fid=item["fid"], claim=item["claim"], eids=item["eids"]))
    return {"version_docs": raw["version_docs"], "evidence": evidence, "facts": facts}


#----------------------------------------------------------------------
# 두 사실 사이 상충 만들기 (note 는 Aggregate 와 같은 'a ↔ b' 모양)
#----------------------------------------------------------------------
def make_conflict(case:dict, fid_a:str, fid_b:str)->Conflict:
    claims:dict = {}
    for fact in case["facts"]:
        claims[fact.fid] = fact.claim
    return Conflict(topic="지원금", a=fid_a, b=fid_b, p=0.9, note=f'{claims[fid_a]} ↔ {claims[fid_b]}')


#======================================================================
# T008 같은 묶음 다른 판 → 두 판 '시행일 · 상태'
#======================================================================
def test_same_group_other_version_note():
    case = load_case()
    conflict = make_conflict(case, "F1", "F2")       # 동호회 2011 판 ↔ 2025 판
    note = conflict_version_note(conflict=conflict, facts=case["facts"], evidence=case["evidence"],
                                 version_docs=case["version_docs"], label_date=LABEL_DATE)
    assert note == "2011-06-01 시행 · 대체된 이전 판(~2025-03-31) ↔ 2025-04-01 시행 · 현행"


# 사실이 근거 여러 개면 가장 최근 시행 판이 대표 (섞임은 안내하지 않음)
def test_mixed_eids_use_latest_version():
    case = load_case()
    conflict = make_conflict(case, "F1", "F6")       # F6 = E1(2011) + E2(2025) 두 근거 → 2025 판이 대표
    note = conflict_version_note(conflict=conflict, facts=case["facts"], evidence=case["evidence"],
                                 version_docs=case["version_docs"], label_date=LABEL_DATE)
    assert note == "2011-06-01 시행 · 대체된 이전 판(~2025-03-31) ↔ 2025-04-01 시행 · 현행"


#======================================================================
# T009 다른 묶음 · 판 묶음 밖 · 판 메타 없음(그래프 · OKF) · 같은 판 → ''
#======================================================================
def test_no_note_for_other_cases():
    case = load_case()
    pairs = [("F2", "F3"),       # 동호회 ↔ 교통비 (다른 판 묶음)
             ("F2", "F4"),       # 동호회 ↔ 판 묶음 밖 문서
             ("F2", "F5"),       # 동호회 ↔ 그래프 근거(판 메타 없음)
             ("F2", "F6")]       # 같은 판(대표 판이 둘 다 2025)
    for fid_a, fid_b in pairs:
        conflict = make_conflict(case, fid_a, fid_b)
        note = conflict_version_note(conflict=conflict, facts=case["facts"], evidence=case["evidence"],
                                     version_docs=case["version_docs"], label_date=LABEL_DATE)
        assert note == "", (fid_a, fid_b, note)


# 판 메타가 아예 없는 DB → ''
def test_no_note_without_version_docs():
    case = load_case()
    conflict = make_conflict(case, "F1", "F2")
    note = conflict_version_note(conflict=conflict, facts=case["facts"], evidence=case["evidence"],
                                 version_docs={}, label_date=LABEL_DATE)
    assert note == ""


#======================================================================
# T010 질문 기준일 · 시행일 미상 · 시행 예정
#======================================================================
def test_question_date_status():
    case = load_case()
    conflict = make_conflict(case, "F1", "F2")
    # 2020년 기준 → 2011 판이 그 당시 현행, 2025 판은 시행 예정
    note = conflict_version_note(conflict=conflict, facts=case["facts"], evidence=case["evidence"],
                                 version_docs=case["version_docs"], label_date="2020-12-31", from_question=True)
    assert note == "2011-06-01 시행 · 그 당시 현행(기준일 2020-12-31) ↔ 2025-04-01 시행 예정"


def test_unknown_version_side():
    case = load_case()
    conflict = make_conflict(case, "F7", "F3")       # 교통비 시행일 미상 판 ↔ 교통비 2025 판
    note = conflict_version_note(conflict=conflict, facts=case["facts"], evidence=case["evidence"],
                                 version_docs=case["version_docs"], label_date=LABEL_DATE)
    assert note == "시행일 미상 ↔ 2025-07-01 시행 · 현행"


#======================================================================
# T011 Generate [상충] 글 — '(판)' 줄 · current_first 일 때만 지시
#======================================================================
def make_generate_input(version_note:str, policy:str)->GenerateInput:
    conflict = Conflict(topic="지원금", a="F1", b="F2", p=0.9, note="지원금 월 3만원 ↔ 지원금 월 5만원",
                        version_note=version_note)
    evidence = [Evidence(eid="E1", doc_id="d_1", doc_title="동호회규정", text="본문")]
    facts = [Fact(fid="F1", claim="지원금 월 3만원", eids=["E1"])]
    return GenerateInput(question="동호회 지원금은?", evidence=evidence, facts=facts, conflicts=[conflict],
                         version_conflict_policy=policy)


def test_generate_conflict_text_with_version_note():
    block = Generate(llm=object(), cfg=GenerateConfig())
    content = block._make_user_content(make_generate_input(version_note="2011-06-01 시행 · 대체된 이전 판(~2025-03-31) "
                                                                         "↔ 2025-04-01 시행 · 현행",
                                                            policy="current_first"))
    assert "- 지원금 월 3만원 ↔ 지원금 월 5만원\n  (판) 2011-06-01 시행 · 대체된 이전 판(~2025-03-31)" in content
    assert "현행(질문 기준일에 유효한) 판 값으로 답하고" in content


def test_generate_conflict_text_ask_policy_has_no_instruction():
    block = Generate(llm=object(), cfg=GenerateConfig())
    content = block._make_user_content(make_generate_input(version_note="2011-06-01 시행 · 현행 ↔ 2025-04-01 시행 예정",
                                                            policy="ask"))
    assert "(판) 2011-06-01" in content
    assert "현행(질문 기준일에 유효한)" not in content


# 판 안내가 없으면 [상충] 글이 예전과 글자까지 같다 (FR-011)
def test_generate_conflict_text_unchanged_without_note():
    block = Generate(llm=object(), cfg=GenerateConfig())
    content = block._make_user_content(make_generate_input(version_note="", policy="current_first"))
    assert "[상충]\n- 지원금 월 3만원 ↔ 지원금 월 5만원\n\n" in content
    assert "(판)" not in content and "현행(질문 기준일에 유효한)" not in content


#======================================================================
# T013 조립기 — [versions].conflict_note 켬/끔 · 판 결정 없음
#======================================================================
def make_fake_pipeline(case:dict, versions_config:dict):
    return SimpleNamespace(versions_config=versions_config, version_docs=case["version_docs"])


def make_pipeline_input(case:dict)->GenerateInput:
    conflicts = [make_conflict(case, "F1", "F2"), make_conflict(case, "F2", "F3")]
    return GenerateInput(question="q", evidence=case["evidence"], facts=case["facts"], conflicts=conflicts)


def test_attach_version_notes_on():
    case = load_case()
    fake = make_fake_pipeline(case, {"conflict_note": True, "conflict_policy": "current_first"})
    inp = make_pipeline_input(case)
    decision = {"label_date": LABEL_DATE, "source": "retrieve"}
    notes = Pipeline._attach_version_notes(fake, inp=inp, decision=decision)
    assert notes == 1
    assert inp.conflicts[0].version_note.endswith("2025-04-01 시행 · 현행")
    assert inp.conflicts[1].version_note == ""              # 다른 규정 사이 → 안내 없음
    assert inp.version_conflict_policy == "current_first"


def test_attach_version_notes_off_clears():
    case = load_case()
    fake = make_fake_pipeline(case, {"conflict_note": False})
    inp = make_pipeline_input(case)
    inp.conflicts[0].version_note = "옛 값"                  # 앞서 켜진 채 붙은 값도 지운다
    notes = Pipeline._attach_version_notes(fake, inp=inp, decision={"label_date": LABEL_DATE, "source": "today"})
    assert notes == 0
    assert inp.conflicts[0].version_note == "" and inp.version_conflict_policy == ""


# [versions] 절이 없으면 끔과 같다 · 판 결정이 없으면(판 기능 없음) 안내 없음
def test_attach_version_notes_defaults():
    case = load_case()
    inp = make_pipeline_input(case)
    assert Pipeline._attach_version_notes(make_fake_pipeline(case, {}), inp=inp,
                                          decision={"label_date": LABEL_DATE, "source": "today"}) == 0
    inp = make_pipeline_input(case)
    assert Pipeline._attach_version_notes(make_fake_pipeline(case, {"conflict_note": True}), inp=inp,
                                          decision=None) == 0


#======================================================================
# T005 계약 — 필드 없는 옛 기록도 읽히고, 직렬화에 version_note 가 남는다
#======================================================================
def test_conflict_contract_backward_compatible():
    old_record = {"schema": "arag.conflict/0", "topic": "t", "a": "F1", "b": "F2", "p": 0.7, "note": "x ↔ y"}
    conflict = Conflict.model_validate(old_record)
    assert conflict.version_note == ""
    dumped = Conflict(topic="t", a="F1", b="F2", p=0.7, version_note="v").model_dump(by_alias=True)
    assert dumped["schema"] == "arag.conflict/0" and dumped["version_note"] == "v"
