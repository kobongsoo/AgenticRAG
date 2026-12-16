#----------------------------------------------------------------------
# AR-001 클레임 단위 충분성 판정 시험 (specs/AR-001-claim-sufficiency-replan)
# - 계약 : Claim 직렬화 · ReasonOutput.claims 선택 필드 (기존 계약 호환)
# - 클레임 만들기 : 질문 열거 항목 · 중복 합치기 · max_claims 자르기
# - Reason 판정 : 부족 1개만 missing · 모두 충분 · off 회귀 · 사실 없음 폴백 · Jev 상한 · Jev 장애
# - 기록 : reason span output 에 claims
# - 실행 : .venv/bin/python -m pytest tests/test_claims.py -q
#----------------------------------------------------------------------
import asyncio
from contextlib import contextmanager

from arag_core import Claim, Decision, Evidence, Fact, PortError
from arag_reason import J6C_QUESTION, Reason, ReasonConfig, ReasonInput, ReasonOutput
from arag_reason.claims import build_claims, extract_question_items, item_covered, word_overlap
from arag_replan import Replan, ReplanInput


#######################################################################################################
# 가짜 포트
#######################################################################################################
class FakeDecider:
    model_name = "fake"

    #------------------------------------------------------------------
    # -option : p_values = 차례로 돌려줄 yes 확률, fail = True 면 PortError
    #------------------------------------------------------------------
    def __init__(self, p_values=None, fail:bool=False, choice_probs=None):
        self.p_values = list(p_values or [])
        self.fail = fail
        self.choice_probs = choice_probs or {}
        self.items_seen:list = []          # 받은 (state, question) 전부
        self.batches:list = []             # batch 마다 받은 개수

    async def yesno_many(self, items):
        if self.fail:
            raise PortError("jev", "down")
        self.items_seen.extend(items)
        self.batches.append(len(items))
        return [Decision(p_true=self.p_values.pop(0)) for _ in items]

    async def choice(self, state, question, options):
        return Decision(probs=self.choice_probs)


class FakeSpan:
    def __init__(self):
        self.data:dict = {}

    def set(self, **kwargs):
        self.data.update(kwargs)


class FakeRecorder:
    #------------------------------------------------------------------
    # NoopRecorder 대신 span 에 남긴 값을 모아 두는 가짜 기록기 (US2 시험용)
    #------------------------------------------------------------------
    def __init__(self):
        self.spans:dict = {}

    @contextmanager
    def span(self, name, **kwargs):
        span = FakeSpan()
        self.spans[name] = span
        yield span


#======================================================================
# 시험 자료 — "출장비 한도와 승인권자, 정산 기한을 알려줘"
#======================================================================
QUESTION = "출장비 한도와 승인권자, 정산 기한을 알려줘"

EVIDENCE = [
    Evidence(eid="E1", doc_id="d_t", doc_title="출장규정", chunk_ids=["d_t:1"], text="국내 출장비 한도는 1일 10만원으로 한다."),
    Evidence(eid="E2", doc_id="d_t", doc_title="출장규정", chunk_ids=["d_t:2"], text="출장은 소속 부서장이 승인한다. 승인권자는 부서장이다."),
    Evidence(eid="E3", doc_id="d_t", doc_title="출장규정", chunk_ids=["d_t:3"], text="출장 정산은 귀임 후 7일 이내에 한다."),
]

FACT_LIMIT = Fact(fid="F1", claim="출장비 한도는 1일 10만원", quote="출장비 한도는 1일 10만원", eids=["E1"])
FACT_APPROVER = Fact(fid="F2", claim="출장 승인권자는 부서장", quote="승인권자는 부서장이다", eids=["E2"])
FACT_DEADLINE = Fact(fid="F3", claim="출장 정산 기한은 귀임 후 7일 이내", quote="귀임 후 7일 이내", eids=["E3"])


#----------------------------------------------------------------------
# Reason 하나 실행 (LLM 없이 — J6 · 클레임 판정만)
#----------------------------------------------------------------------
def run_reason(decider, facts, claim_mode:str="facts", jev_budget=None, recorder=None, evidence=None):
    cfg = ReasonConfig(claim_mode=claim_mode, use_llm=False)
    if recorder is None:
        block = Reason(decider=decider, llm=None, cfg=cfg)
    else:
        block = Reason(decider=decider, llm=None, cfg=cfg, recorder=recorder)
    if evidence is None:
        evidence = EVIDENCE
    inp = ReasonInput(question=QUESTION, evidence=evidence, facts=facts, jev_budget=jev_budget)
    return asyncio.run(block.run(inp))


#======================================================================
# 계약 (T003 · T004)
#======================================================================

def test_claim_contract_roundtrip():
    claim = Claim(text="정산 기한", source="question")
    dumped = claim.model_dump(by_alias=True)
    assert dumped["schema"] == "arag.claim/0"
    assert dumped["judged"] is False and dumped["p"] is None
    assert Claim.model_validate(dumped) == claim


def test_reason_output_without_claims_still_valid():
    # 예전 모양(클레임 키 없음)의 출력 JSON 도 그대로 읽혀야 한다 — 선택 필드 추가라 같은 판(/0)
    old_json = {"schema": "arag.reason_out/0", "sufficient": True, "p_sufficient": 0.9}
    output = ReasonOutput.model_validate(old_json)
    assert output.claims == [] and output.claim_note == ""


#======================================================================
# 클레임 만들기 (T006 · T014 · T015)
#======================================================================

def test_extract_question_items_rules():
    assert extract_question_items(QUESTION) == ["출장비 한도", "승인권자", "정산 기한"]
    assert extract_question_items("본인 결혼 휴가·경조금은 얼마인가요?") == ["본인 결혼 휴가", "경조금"]
    assert extract_question_items("국내 출장 일비 및 숙박비 한도를 알려주세요") == ["국내 출장 일비", "숙박비 한도"]
    # '결과' · '효과' 의 '과' 에서 나누지 않음
    assert extract_question_items("결과 보고와 효과 분석 기한은?") == ["결과 보고", "효과 분석 기한"]
    # 열거가 아니면 빈 목록 (하나뿐 · 서술 조각)
    assert extract_question_items("연차 휴가 일수는?") == []
    assert extract_question_items("부서장과 상의해야 하나요?") == []
    # [bong][2026-12-16] v2 실측: 구어체 절은 항목이 아님
    assert extract_question_items("올해 아버지 칠순이랑 장인어른 회갑이 다 있는데, 부조금 합치면 회사에서 얼마 받아?") == []
    assert extract_question_items("만약 대표가 괴롭힘 가해자로 신고되면 조사는 누가 하고, 징계 같은 조치는 어디서 정해?") == []
    assert extract_question_items("호텔비 하루 한도 얼마고, 어쩔 수 없이 넘으면 최대 얼마까지 받을 수 있어?") == []
    assert extract_question_items("우리 매장에서 공무원·교사 할인 이벤트 하려는데 이거 김영란법에 걸려?") == []
    assert extract_question_items("육아휴직 신청 절차와 기간은 어떻게 됩니까?") == ["육아휴직 신청 절차", "기간"]


def test_item_covered_by_fact():
    assert item_covered("출장비 한도", [FACT_LIMIT]) is True
    assert item_covered("정산 기한", [FACT_LIMIT, FACT_APPROVER]) is False
    # [bong][2026-12-16] 실측: 낱말 일부만 겹치면 대응으로 치지 않음
    assert item_covered("출장 정산 기한", [Fact(claim="국내 출장비 숙박비는 실비 정산한다.")]) is False


def test_build_claims_adds_uncovered_question_item():
    # US3: "정산 기한" 에 대응하는 사실이 없으면 질문 클레임으로 맨 앞에
    claims = build_claims(facts=[FACT_LIMIT, FACT_APPROVER], question=QUESTION)
    assert claims[0].text == "정산 기한" and claims[0].source == "question"
    fact_texts = [claim.text for claim in claims if claim.source == "fact"]   # 사실 클레임 글만
    assert fact_texts == [FACT_LIMIT.claim, FACT_APPROVER.claim]


# [bong][2026-12-16] 실측: Summarize 의 '없음' 사실이 긴 재검색 질의가 되고 질문 항목을 가렸다
def test_absence_fact_becomes_short_question_claim():
    absence = Fact(claim="출장 정산 기한에 대한 명시적 규정은 근거 문서에 포함되지 않는다.", eids=["E1"])
    claims = build_claims(facts=[FACT_LIMIT, FACT_APPROVER, absence], question=QUESTION)
    texts = [claim.text for claim in claims]
    assert absence.claim not in texts
    assert claims[0].text == "정산 기한" and claims[0].source == "question"


# [bong][2026-12-16] v2 2회차 실측: '존재하지 않는다' · 추측 사실도 판정 대상이 아님
def test_absence_and_hedged_facts_skipped():
    from arag_reason.claims import is_absence_fact
    assert is_absence_fact(Fact(claim="신고 후의 연락 주체에 대한 명시적 규정은 근거 문서에 존재하지 않는다."))
    assert is_absence_fact(Fact(claim="MS Teams는 화면 공유 시 캡쳐를 차단하지 않는 것으로 보인다."))
    assert not is_absence_fact(FACT_LIMIT)
    assert not is_absence_fact(Fact(claim="흡연은 지정된 장소 외에서는 허용되지 않는다."))


def test_build_claims_merges_duplicates():
    duplicate = Fact(claim="출장비 한도는 1일 10만원이다", eids=["E4"])
    assert word_overlap(FACT_LIMIT.claim, duplicate.claim) >= 0.3
    claims = build_claims(facts=[FACT_LIMIT, duplicate], question="출장비 한도는?", merge_overlap=0.3)
    assert len(claims) == 1
    assert claims[0].eids == ["E1", "E4"]


def test_build_claims_cuts_by_question_overlap():
    unrelated = [Fact(claim=f'기타 규정 사항 {index}번 내용', eids=["E9"]) for index in range(5)]
    facts = unrelated + [FACT_LIMIT]
    claims = build_claims(facts=facts, question="출장비 한도는?", max_claims=2, merge_overlap=0.9)
    texts = [claim.text for claim in claims]
    assert len(claims) == 2
    assert FACT_LIMIT.claim in texts        # 질문과 겹치는 사실이 남음


#======================================================================
# Reason 판정 — US1 (T005 · T007 ~ T009)
#======================================================================

def test_one_weak_claim_goes_to_missing_only():
    # J6 0.4 → 클레임 3개 (한도 0.9 · 승인권자 0.2 · 정산 0.8)
    decider = FakeDecider(p_values=[0.4, 0.9, 0.2, 0.8])
    output = run_reason(decider=decider, facts=[FACT_LIMIT, FACT_APPROVER, FACT_DEADLINE])
    assert output.reasoning.missing == [FACT_APPROVER.claim]
    assert output.sufficient is False
    assert len(output.claims) == 3 and all(claim.judged for claim in output.claims)
    # 클레임은 batch 한 번으로 (J6 1 + 클레임 3)
    assert decider.batches == [1, 3]
    assert output.jev_calls == 4
    # 사실 클레임은 자기 근거만 보고 J6C 로 판정
    approver_state, approver_question = decider.items_seen[2]
    assert approver_question == J6C_QUESTION
    assert "승인권자는 부서장이다" in approver_state and "10만원" not in approver_state


def test_missing_claim_drives_replan_query():
    decider = FakeDecider(p_values=[0.4, 0.9, 0.2, 0.8])
    output = run_reason(decider=decider, facts=[FACT_LIMIT, FACT_APPROVER, FACT_DEADLINE])
    replan_output = asyncio.run(Replan(decider=FakeDecider()).run(ReplanInput(query=QUESTION, missing=output.reasoning.missing)))
    assert replan_output.queries == [f'{QUESTION} {FACT_APPROVER.claim}']    # 부족 항목 하나에 대해서만 하위 질의


def test_all_claims_sufficient_no_research():
    decider = FakeDecider(p_values=[0.8, 0.9, 0.9, 0.9])
    output = run_reason(decider=decider, facts=[FACT_LIMIT, FACT_APPROVER, FACT_DEADLINE])
    assert output.sufficient is True
    assert output.reasoning.missing == []


def test_low_j6_keeps_insufficient_even_if_claims_ok():
    # FR-004: 모든 클레임 충분 그리고 J6 ≥ 문턱
    decider = FakeDecider(p_values=[0.2, 0.9, 0.9, 0.9])
    output = run_reason(decider=decider, facts=[FACT_LIMIT, FACT_APPROVER, FACT_DEADLINE])
    assert output.sufficient is False


def test_question_item_without_fact_checked_by_j7():
    # US3: 정산 기한 사실이 없음 → 질문 클레임 "정산 기한" 을 J7 로 확인, 낮으면 missing
    decider = FakeDecider(p_values=[0.7, 0.1, 0.9, 0.9])          # J6, 정산 기한(J7), 한도, 승인권자
    output = run_reason(decider=decider, facts=[FACT_LIMIT, FACT_APPROVER])
    assert output.claims[0].text == "정산 기한" and output.claims[0].source == "question"
    assert decider.items_seen[1][1] == "이 항목은 근거에서 확인되는가?"
    assert output.reasoning.missing == ["정산 기한"]
    assert output.sufficient is False


# [bong][2026-12-16] multi 실측: 근거 전체 앞 2,400자만 보면 뒤쪽 근거(별표)의 답을 J7 이 못 봄 → 낱말이 든 근거만
def test_question_item_j7_sees_matched_evidence():
    from arag_reason.claims import select_evidence_for_item
    long_first = Evidence(eid="E1", doc_id="d_t", doc_title="출장규정", chunk_ids=["d_t:9"], text="여비 구분 설명 " * 600)
    table_last = Evidence(eid="E2", doc_id="d_t", doc_title="출장규정", path=["별표1 국내출장여비"], chunk_ids=["d_t:10"],
                          text="| 부장이하 | 일비 20,000 | 숙박비 실비 (상한액 서울특별시 70,000원) |")
    selected = select_evidence_for_item("서울 숙박비 상한액", [long_first, table_last])
    assert [item.eid for item in selected] == ["E2"]              # 낱말이 없는 긴 앞 근거는 빠짐

    # Reason 안에서: 사실은 일비만 있음 → "서울 숙박비 상한액" 질문 클레임의 J7 입력에 E2 표가 들어감
    fact_daily = Fact(claim="국내출장 부장이하 일비는 20,000원", quote="일비 20,000", eids=["E2"])
    decider = FakeDecider(p_values=[0.7, 0.9, 0.9])               # J6, 질문 클레임(J7), 사실 클레임(J6C)
    block = Reason(decider=decider, llm=None, cfg=ReasonConfig(claim_mode="facts", use_llm=False, item_matched_context=True))
    question = "국내출장 부장이하 일비와 서울 숙박비 상한액을 알려줘"
    output = asyncio.run(block.run(ReasonInput(question=question, evidence=[long_first, table_last], facts=[fact_daily])))
    question_claim = output.claims[0]
    assert question_claim.source == "question" and question_claim.text == "서울 숙박비 상한액"
    assert question_claim.eids == ["E2"]
    j7_state = decider.items_seen[1][0]
    assert "70,000원" in j7_state and "여비 구분 설명" not in j7_state

    # 끄면(item_matched_context=False) 예전처럼 근거 전체 앞부분 → 긴 앞 근거에 막혀 표가 안 보임
    decider_old = FakeDecider(p_values=[0.7, 0.9, 0.9])
    block_old = Reason(decider=decider_old, llm=None,
                       cfg=ReasonConfig(claim_mode="facts", use_llm=False, item_matched_context=False))
    asyncio.run(block_old.run(ReasonInput(question=question, evidence=[long_first, table_last], facts=[fact_daily])))
    assert "70,000원" not in decider_old.items_seen[1][0]


# [bong][2026-12-16] 질문 항목 전용 문턱 — 같은 확률 0.3 이 기본(0.5)이면 부족, 0.2 면 충분
def test_question_item_threshold():
    fact_daily = Fact(claim="국내출장 부장이하 일비는 20,000원", quote="일비 20,000", eids=["E1"])
    evidence = [Evidence(eid="E1", doc_id="d_t", doc_title="출장규정", chunk_ids=["d_t:1"],
                         text="부장이하 일비 20,000원, 숙박비 상한 서울 70,000원")]
    question = "국내출장 부장이하 일비와 서울 숙박비 상한액을 알려줘"
    results:dict = {}
    for item_threshold in (None, 0.2):
        decider = FakeDecider(p_values=[0.7, 0.3, 0.3])          # J6, 질문 클레임(J7), 사실 클레임(J6C)
        cfg = ReasonConfig(claim_mode="facts", use_llm=False, question_item_threshold=item_threshold)
        output = asyncio.run(Reason(decider=decider, llm=None, cfg=cfg).run(
            ReasonInput(question=question, evidence=evidence, facts=[fact_daily])))
        results[item_threshold] = {claim.source: claim.sufficient for claim in output.claims}
    assert results[None] == {"question": False, "fact": False}
    assert results[0.2] == {"question": True, "fact": False}      # 사실 클레임은 claim_threshold(0.5) 그대로


def test_claim_mode_off_is_unchanged():
    # 회귀: off 면 J6 하나만, 클레임 없음
    decider = FakeDecider(p_values=[0.8])
    output = run_reason(decider=decider, facts=[FACT_LIMIT, FACT_APPROVER, FACT_DEADLINE], claim_mode="off")
    assert output.claims == [] and output.claim_note == ""
    assert decider.batches == [1]
    assert output.sufficient is True


def test_no_facts_falls_back():
    # use_summarize = false 등 사실이 없으면 J6 만 (Jev 추가 호출 없음)
    decider = FakeDecider(p_values=[0.8])
    output = run_reason(decider=decider, facts=[])
    assert output.claim_note == "no_facts"
    assert decider.batches == [1] and output.sufficient is True


def test_jev_budget_leaves_rest_unjudged():
    # 남은 Jev 3회: J6 1 + 클레임 2개만 판정, 셋째는 미판정 → 재검색 안 함
    decider = FakeDecider(p_values=[0.8, 0.9, 0.9])
    output = run_reason(decider=decider, facts=[FACT_LIMIT, FACT_APPROVER, FACT_DEADLINE], jev_budget=3)
    assert output.claim_note == "budget"
    assert output.jev_calls == 3
    assert output.claims[2].judged is False and output.claims[2].sufficient is None
    assert output.reasoning.missing == []
    assert output.sufficient is True


def test_jev_failure_keeps_old_judgement():
    class FailOnSecondBatch(FakeDecider):
        async def yesno_many(self, items):
            if len(self.batches) >= 1:
                raise PortError("jev", "down")
            return await super().yesno_many(items)

    decider = FailOnSecondBatch(p_values=[0.8])
    output = run_reason(decider=decider, facts=[FACT_LIMIT, FACT_APPROVER, FACT_DEADLINE])
    assert output.claim_note == "jev" and "jev" in output.degraded
    assert output.reasoning.missing == []
    assert output.sufficient is True


def test_bad_claim_mode_rejected():
    try:
        Reason(decider=None, cfg=ReasonConfig(claim_mode="fact"))
    except AssertionError:
        return
    assert False, "claim_mode 오타를 거절해야 함"


#======================================================================
# 기록 — US2 (T012 · T013)
#======================================================================

def test_reason_span_records_claims():
    recorder = FakeRecorder()
    decider = FakeDecider(p_values=[0.4, 0.9, 0.2, 0.8])
    run_reason(decider=decider, facts=[FACT_LIMIT, FACT_APPROVER, FACT_DEADLINE], recorder=recorder)
    span_output = recorder.spans["reason"].data["output"]
    assert len(span_output["claims"]) == 3
    first_claim = span_output["claims"][0]
    assert set(["text", "eids", "p", "sufficient"]) <= set(first_claim.keys())
    assert first_claim["eids"] == ["E1"]
