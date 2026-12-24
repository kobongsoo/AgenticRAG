#----------------------------------------------------------------------
# AR-018 다음 질문 시험 — 블록(지시문 답 읽기 · 버리기)과 complex 경로 연결(off · always · needed)
# - 실행 : .venv/bin/python -m pytest -q tests/test_next_question.py
# - 가짜 검색 · 근거 고르기 · 모델로 complex 경로를 끝까지 돌린다 (LLM · Jev · Mongo 호출 없음)
# - 사례 : "차장 베트남 출장 숙박비?" → 첫 근거에는 금액표만 → 다음 질문 "베트남은 어느 등급?" → 국가 등급 근거
#----------------------------------------------------------------------
import asyncio
import json
from types import SimpleNamespace

import pytest

from arag_app.pipeline import Pipeline
from arag_core.contracts import RESET_REASONS, Evidence, LLMResult, Note, Reasoning
from arag_core.errors import PortError
from arag_core.stream_filter import RESET_DIVIDERS
from arag_generate import REFUSAL_TEXT, GenerateConfig
from arag_generate.block import GenerateOutput
from arag_replan import NextQuestion, NextQuestionInput

QUESTION = "차장인데 베트남 출장 숙박비 상한은?"
NEXT = "해외출장여비 국가 등급에서 베트남은 어느 등급에 속하는가?"


#----------------------------------------------------------------------
# 근거 하나 · 모델 답 하나 만들기
#----------------------------------------------------------------------
def make_evidence(eid:str, chunk_id:str, tokens:int=500, source:str="search", round_no:int=0)->Evidence:
    return Evidence(eid=eid, doc_id="d_" + chunk_id, doc_title="출장여비규정", text="글 " + chunk_id, tokens=tokens,
                    chunk_ids=[chunk_id], source=source, round=round_no, rel=0.9)


def reply(question:str)->str:
    return json.dumps({"steps": [{"need": "국가 등급", "found": "없음"}], "next_question": question}, ensure_ascii=False)


#######################################################################################################
# 가짜 부품
#######################################################################################################
class FakeLLM:
    # replies = 차례로 낼 답 (Exception 이면 던짐)
    def __init__(self, replies:list):
        self.replies = list(replies)
        self.calls:list = []

    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        self.calls.append(messages)
        answer = self.replies.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return LLMResult(text=answer, tokens_in=100, tokens_out=30)


class FakeRetrieve:
    def __init__(self):
        self.inputs:list = []

    async def run(self, inp):
        self.inputs.append(inp)
        return SimpleNamespace(hits=[], timings_ms={"search": 1.0}, degraded=[], pinned=[], error=None)


class FakeAnalyze:
    # by_question = {질문: [chunk_id, …]} — 이미 쓴 청크는 빼고 근거로 냄
    def __init__(self, by_question:dict, tokens:int=500):
        self.by_question = by_question
        self.tokens = tokens
        self.inputs:list = []

    async def run(self, inp):
        self.inputs.append(inp)
        evidence:list = []
        for chunk_id in self.by_question.get(inp.question, []):
            if chunk_id in inp.used_chunk_ids:
                continue
            evidence.append(make_evidence(f'E{inp.eid_start + len(evidence)}', chunk_id, tokens=self.tokens, round_no=inp.round))
        return SimpleNamespace(evidence=evidence[:inp.max_evidence], judged=[{"chunk_id": "x"}], degraded=[], timings_ms={},
                               jev_calls=1, evidence_tokens=0)


class FakeSummarize:
    llm = None

    async def run(self, inp):
        notes = [Note(eid=item.eid, passthrough=True) for item in inp.evidence]       # 근거마다 노트 하나
        return SimpleNamespace(notes=notes, llm_calls=1, tokens_in=0, tokens_out=0, degraded=[])


class FakeAggregate:
    def __init__(self):
        self.note_ids:list = []

    async def run(self, inp):
        self.note_ids.append([note.eid for note in inp.notes])
        return SimpleNamespace(facts=[], topics=[], conflicts=[], jev_calls=0, llm_calls=0, degraded=[])


class FakeReason:
    # enough = 라운드마다 충분한지
    def __init__(self, enough:list):
        self.enough = list(enough)

    async def run(self, inp):
        sufficient = self.enough.pop(0)
        return SimpleNamespace(sufficient=sufficient, p_sufficient=0.9 if sufficient else 0.1, reasoning=Reasoning(),
                               jev_calls=1, llm_calls=0, tokens_in=0, tokens_out=0, degraded=[], claims=[], claim_note="",
                               calc_warnings=[])


class FakeReplan:
    def __init__(self):
        self.calls = 0

    async def run(self, inp):
        self.calls += 1
        return SimpleNamespace(queries=[inp.query], doc_filter=None, jev_calls=0, degraded=[])


class FakeGenerate:
    def __init__(self, answers:list):
        self.answers = list(answers)
        self.inputs:list = []
        self.cfg = GenerateConfig()

    async def run(self, inp):
        self.inputs.append(inp)
        answer = self.answers.pop(0)
        return GenerateOutput(answer=answer, refused=answer == REFUSAL_TEXT, llm_calls=1, tokens_in=10, tokens_out=5)


class FakeChunks:
    async def doc_cards(self, doc_ids):
        return []


#----------------------------------------------------------------------
# complex 경로 조립
# -in : mode = 'off'|'always'|'needed', None = 설정에 키 없음 / replies = 다음 질문 모델 답
#----------------------------------------------------------------------
def make_pipeline(mode:str|None, replies:list, enough:list, answers:list|None=None, by_question:dict|None=None,
                  tokens:int=500, **agent_values)->Pipeline:
    if by_question is None:
        by_question = {QUESTION: ["a", "b"], NEXT: ["c"]}
    if answers is None:
        answers = ["160달러 [E1]."]
    llm = FakeLLM(replies)
    blocks = {"retrieve": FakeRetrieve(), "analyze": FakeAnalyze(by_question, tokens), "generate": FakeGenerate(answers),
              "summarize": FakeSummarize(), "aggregate": FakeAggregate(), "reason": FakeReason(enough),
              "replan": FakeReplan(), "query": None, "verify": None, "next_question": NextQuestion(llm=llm)}
    agent = {"max_rounds": 3, "complex_max_evidence": 6, "complex_total_max_tokens": 3000, "time_budget_complex": 25,
             "max_jev_calls": 60, "max_qwen_calls": 12, "research_new_max": 5}
    if mode is not None:
        agent["next_question"] = mode
    agent.update(agent_values)
    config = {"retrieve": {"version_filter": "all", "rerank_top": 10}, "analyze": {}, "agent": agent, "routing": {},
              "verify": {"enabled": False}, "generate": {}}
    pipeline = Pipeline(blocks=blocks, chunks=FakeChunks(), closers=[], config=config)
    pipeline.test_llm = llm
    return pipeline


def ask(pipeline:Pipeline)->dict:
    return asyncio.run(pipeline._ask_complex(question=QUESTION, history=[], groups=["g1"], query_text=QUESTION))


def queries_of(pipeline:Pipeline)->list:
    return [inp.queries for inp in pipeline.retrieve.inputs]


#######################################################################################################
# 블록 — 답 읽기 · 버리기
#######################################################################################################
def run_block(answer, asked:list|None=None):
    llm = FakeLLM([answer])
    inp = NextQuestionInput(question=QUESTION, evidence=[make_evidence("E1", "a")], asked=asked or [])
    return NextQuestion(llm=llm).run_sync(inp), llm


def test_block_reads_question_with_text_around_json():
    output, llm = run_block("다음과 같습니다.\n```json\n" + reply(NEXT) + "\n```")
    assert output.next_question == NEXT and output.steps == [{"need": "국가 등급", "found": "없음"}]
    assert output.llm_calls == 1 and output.tokens_in == 100
    user = llm.calls[0][1]["content"]                       # 모델이 본 글 — 질문 · 근거 번호 · 이미 찾아본 질문
    assert QUESTION in user and "[E1] (출장여비규정)" in user and "[이미 찾아본 질문]\n(없음)" in user


@pytest.mark.parametrize("answer, asked, reason", [
    (reply("차장인데  베트남 출장 숙박비 상한은"), [], "same_question"),        # 원래 질문과 같음 (공백 · 기호 차이)
    (reply(NEXT), [NEXT], "same_question"),                                     # 앞서 물은 질문
    (reply("질문자의 직급은 무엇인가?"), [], "ask_back"),                       # 되물음
])
def test_block_drops_useless_question(answer, asked, reason):
    output, _ = run_block(answer, asked)
    assert output.next_question == "" and output.dropped == reason and output.status == "ok"


def test_block_nothing_missing_and_errors():
    assert run_block(reply(""))[0].status == "ok" and run_block(reply(""))[0].dropped == ""
    assert run_block("잘 모르겠습니다")[0].status == "error"
    assert run_block("[1, 2]")[0].status == "error"
    assert run_block(PortError("llm", "끊김"))[0].status == "error"


#######################################################################################################
# off — 지금과 똑같음 (FR-011 · SC-006)
#######################################################################################################
@pytest.mark.parametrize("mode", [None, "off"])
def test_off_same_as_before(mode):
    pipeline = make_pipeline(mode, replies=[], enough=[False, False, True])
    result = ask(pipeline)
    assert queries_of(pipeline) == [[QUESTION]] * 2 and pipeline.replan.calls == 1      # 원래 질문 되풀이 → 새 근거 없음 → 멈춤
    assert pipeline.test_llm.calls == [] and result["counts"]["qwen_large"] == 1
    assert "next_question" not in result and "next_question" not in result["timings_ms"]


#######################################################################################################
# always — 늘 확인
#######################################################################################################
def test_always_asks_missing_step_even_when_sufficient():
    pipeline = make_pipeline("always", replies=[reply(NEXT), reply("")], enough=[True])
    result = ask(pipeline)
    assert queries_of(pipeline) == [[QUESTION], [NEXT]]                  # 다음 질문만으로 검색 (원래 질문을 안 붙임)
    second = pipeline.retrieve.inputs[1]
    assert second.groups == ["g1"] and second.doc_ids is None            # 같은 권한 그룹 · 문서 좁히기 없음
    assert second.exclude_chunk_ids == []                                # 앞서 버린 청크도 다시 봄
    assert pipeline.analyze.inputs[1].question == NEXT and pipeline.analyze.inputs[1].used_chunk_ids == ["a", "b"]
    assert [row["eid"] for row in result["evidence"]] == ["E1", "E2", "E3"]
    assert result["evidence"][2]["chunk_ids"] == ["c"]
    assert result["next_question"]["asked"] == [NEXT] and pipeline.replan.calls == 0
    assert result["counts"]["qwen_large"] == 3                           # 다음 질문 2번 + 답 1번
    assert len(result["judged"]) == 1                                    # 원래 질문 판정만
    assert "이미 찾아본 질문]\n- " + NEXT in pipeline.test_llm.calls[1][1]["content"]


def test_always_nothing_missing_and_insufficient_stops_without_replan():
    pipeline = make_pipeline("always", replies=[reply("")], enough=[False])
    result = ask(pipeline)
    assert queries_of(pipeline) == [[QUESTION]] and pipeline.replan.calls == 0
    assert result["rounds_trace"][-1]["stopped"] == "next_question_done"


def test_always_works_when_first_evidence_is_empty():
    pipeline = make_pipeline("always", replies=[reply(NEXT), reply("")], enough=[True], by_question={NEXT: ["c"]})
    result = ask(pipeline)
    assert [row["chunk_ids"] for row in result["evidence"]] == [["c"]] and result["evidence"][0]["eid"] == "E1"


def test_model_error_falls_back_to_replan():
    pipeline = make_pipeline("always", replies=[PortError("llm", "끊김")], enough=[False, True])
    result = ask(pipeline)
    assert pipeline.replan.calls == 1 and queries_of(pipeline) == [[QUESTION], [QUESTION]]
    assert "next_question" in result["degraded"] and result["refused"] is False


def test_question_count_limit():
    third = "베트남 숙박비 정액표는?"
    pipeline = make_pipeline("always", replies=[reply(NEXT), reply(third), reply("셋째?")], enough=[True],
                             by_question={QUESTION: ["a"], NEXT: ["c"], third: ["d"]})
    result = ask(pipeline)
    assert result["next_question"]["asked"] == [NEXT, third] and len(pipeline.test_llm.calls) == 2


def test_budget_stops_before_asking():
    pipeline = make_pipeline("always", replies=[], enough=[True], max_jev_calls=1)
    result = ask(pipeline)
    assert pipeline.test_llm.calls == [] and result["next_question"]["trace"] == [{"stopped": "budget"}]


#######################################################################################################
# needed — 모자랄 때만
#######################################################################################################
def test_needed_does_not_ask_when_sufficient_and_answered():
    pipeline = make_pipeline("needed", replies=[], enough=[True])
    result = ask(pipeline)
    assert pipeline.test_llm.calls == [] and queries_of(pipeline) == [[QUESTION]]
    assert result["counts"]["qwen_large"] == 1 and result["next_question"]["asked"] == []


def test_needed_asks_when_insufficient():
    pipeline = make_pipeline("needed", replies=[reply(NEXT), reply("")], enough=[False, True])
    result = ask(pipeline)
    assert queries_of(pipeline) == [[QUESTION], [NEXT]] and pipeline.replan.calls == 0
    assert pipeline.aggregate.note_ids == [["E1", "E2"], ["E1", "E2", "E3"]]           # 새 근거도 정리함 · 번호 맞음
    assert [row["stopped"] for row in result["rounds_trace"]] == ["next_question", "sufficient"]


def test_needed_asks_when_refused():
    pipeline = make_pipeline("needed", replies=[reply(NEXT), reply("")], enough=[True],
                             answers=[REFUSAL_TEXT, "160달러 [E3]."])
    result = ask(pipeline)
    assert result["refused"] is False and result["answer"] == "160달러 [E3]."
    assert len(pipeline.generate.inputs[1].evidence) == 3
    assert result["counts"]["qwen_large"] == 4                           # 거절 답 + 다음 질문 2번 + 새 답


def test_needed_keeps_refusal_when_nothing_found():
    pipeline = make_pipeline("needed", replies=[reply("")], enough=[True], answers=[REFUSAL_TEXT])
    result = ask(pipeline)
    assert result["refused"] is True and len(pipeline.generate.inputs) == 1


#######################################################################################################
# 근거 다시 담기 (FR-009)
#######################################################################################################
def test_pack_keeps_new_evidence_within_token_limit():
    before = [make_evidence("E1", "a", 1000), make_evidence("E2", "b", 1500), make_evidence("E3", "c", 400),
              make_evidence("E4", "g", 900, source="graph")]
    added = [make_evidence("E5", "n", 1200)]
    notes = [Note(eid=item.eid) for item in before]
    packed, kept_notes, kept_added = Pipeline._pack_evidence(evidence=before, added=added, notes=notes, max_tokens=3000)
    # 새 근거 1200 → a 1000 → b 는 넘쳐 빠짐 → c 400 (합 2600), 그래프 근거는 늘 남음
    assert [item.chunk_ids[0] for item in packed] == ["a", "c", "g", "n"]
    assert [item.eid for item in packed] == ["E1", "E2", "E3", "E4"]
    assert [note.eid for note in kept_notes] == ["E1", "E2", "E3"] and kept_added[0].eid == "E4"
    # 새 근거가 없으면 그대로
    assert Pipeline._pack_evidence(evidence=before, added=[], notes=notes, max_tokens=3000) == (before, notes, [])


def test_reset_reason_registered():
    assert "next_question" in RESET_REASONS and "next_question" in RESET_DIVIDERS
