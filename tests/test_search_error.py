#----------------------------------------------------------------------
# 검색 실패 시험 — 검색 서버 오류가 '문서에 없음' 거절로 보이지 않는지
# - 실행 : .venv/bin/python -m pytest -q tests/test_search_error.py
# - 진짜 Retrieve 블록에 PortError 를 내는 가짜 검색 저장소를 넣어 simple · complex · auto 경로를 끝까지 돌린다
#   (Mongo · LLM · Jev 호출 없음)
# - 사례 : 2026-12-24 agentic-mongo 가 다시 켜질 때 v2 B006~B008 이 61초(30초 대기 두 번) 뒤 거절로 저장됨
#----------------------------------------------------------------------
import asyncio
import json
from types import SimpleNamespace

import pytest

from arag_app import evaluate
from arag_app.pipeline import SEARCH_ERROR_TEXT, Pipeline
from arag_app.stream_view import StreamCheck
from arag_core.contracts import ChunkRef, Evidence, Note, Reasoning
from arag_core.errors import PortError
from arag_generate import REFUSAL_TEXT, GenerateConfig
from arag_generate.block import GenerateOutput, is_refusal_answer
from arag_replan import NextQuestion
from arag_retrieve import Retrieve, RetrieveConfig

QUESTION = "출장 숙박비 상한은?"
HISTORY = [{"q": "유치원은 지원하나?", "a": "지원합니다."}]


#######################################################################################################
# 가짜 부품
#######################################################################################################
class FakeEmbedder:
    async def embed(self, texts):
        return [[0.1] for _ in texts]              # 질의마다 짧은 벡터 하나


class FakeSearch:
    # outcomes = 차례로 낼 결과 ('ok' = 청크 하나, 'fail' = PortError). 다 쓰면 마지막 것을 되풀이
    def __init__(self, outcomes:list):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def search(self, query, vector, groups, doc_ids=None, limit=30, mode=None):
        position = min(self.calls, len(self.outcomes) - 1)
        self.calls += 1
        if self.outcomes[position] == "fail":
            raise PortError("mongo", "검색 실패(hybrid): 연결 거부")
        chunk_id = f'd:{self.calls}'               # 부를 때마다 다른 청크
        return [ChunkRef(chunk_id=chunk_id, doc_id="d", doc_title="출장여비규정", text="글", score=0.9)]


class FakeAnalyze:
    # 검색된 청크를 그대로 근거로 냄 (검색 결과가 없으면 근거도 없음)
    def __init__(self):
        self.calls = 0
        self.decider = self

    async def yesno_many(self, pairs):
        return [SimpleNamespace(p_true=0.9)]       # J4 높음 → simple

    async def run(self, inp):
        self.calls += 1
        evidence:list = []
        for hit in inp.hits:
            evidence.append(Evidence(eid=f'E{inp.eid_start + len(evidence)}', doc_id=hit.doc_id, doc_title=hit.doc_title,
                                     text=hit.text, tokens=100, chunk_ids=[hit.chunk_id], rel=0.9))
        return SimpleNamespace(evidence=evidence, judged=[], degraded=[], timings_ms={}, jev_calls=1, evidence_tokens=100)


class FakeQuery:
    async def run(self, inp):
        return SimpleNamespace(jev_calls=1, degraded=[], query=inp.question, qtype="single", qtype_probs={},
                               chitchat_p=0.0, follow_up_p=0.9, history_used=len(inp.history) > 0,
                               self_p=None, meta_p=None, chitchat_by=None, is_chitchat=False)


class FakeReason:
    def __init__(self, sufficient:bool):
        self.sufficient = sufficient

    async def run(self, inp):
        return SimpleNamespace(sufficient=self.sufficient, p_sufficient=0.5, reasoning=Reasoning(), jev_calls=1, llm_calls=0,
                               tokens_in=0, tokens_out=0, degraded=[], claims=[], claim_note="", calc_warnings=[])


class FakeSummarize:
    llm = None

    async def run(self, inp):
        notes = [Note(eid=item.eid, passthrough=True) for item in inp.evidence]       # 근거마다 노트 하나
        return SimpleNamespace(notes=notes, llm_calls=0, tokens_in=0, tokens_out=0, degraded=[])


class FakeAggregate:
    async def run(self, inp):
        return SimpleNamespace(facts=[], topics=[], conflicts=[], jev_calls=0, llm_calls=0, degraded=[])


class FakeReplan:
    async def run(self, inp):
        return SimpleNamespace(queries=[inp.query], doc_filter=None, jev_calls=0, degraded=[])


class FakeGenerate:
    # 근거가 없으면 진짜 블록처럼 거절, 있으면 정해 둔 답
    def __init__(self, answer:str):
        self.answer = answer
        self.calls = 0
        self.cfg = GenerateConfig()

    async def run(self, inp):
        self.calls += 1
        if len(inp.evidence) == 0:
            return GenerateOutput(answer=REFUSAL_TEXT, refused=True)
        return GenerateOutput(answer=self.answer, refused=self.answer == REFUSAL_TEXT, llm_calls=1)


class FakeNextLLM:
    # 다음 질문 모델 — 늘 빠진 단계 하나를 물음
    def __init__(self):
        self.calls = 0

    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        self.calls += 1
        text = json.dumps({"steps": [{"need": "등급", "found": "없음"}], "next_question": "베트남은 어느 국가 등급인가?"},
                          ensure_ascii=False)
        return SimpleNamespace(text=text, tokens_in=1, tokens_out=1)


class FakeChunks:
    async def doc_cards(self, doc_ids):
        return []


#----------------------------------------------------------------------
# 조립
# -in : outcomes = 검색 결과 차례 ['ok','fail'], answer = 근거가 있을 때의 답
# -option : sufficient = J6 충분, next_question = 'off'|'always'|'needed', history_free = 앞 대화 없이 재시도
#----------------------------------------------------------------------
def make_pipeline(outcomes:list, answer:str="160달러 [E1].", sufficient:bool=True, next_question:str="off",
                  history_free:bool=False)->Pipeline:
    search = FakeSearch(outcomes)
    retrieve = Retrieve(embedder=FakeEmbedder(), search=search, cfg=RetrieveConfig(use_rerank=False))
    next_llm = FakeNextLLM()
    blocks = {"retrieve": retrieve, "analyze": FakeAnalyze(), "generate": FakeGenerate(answer),
              "summarize": FakeSummarize(), "aggregate": FakeAggregate(), "reason": FakeReason(sufficient),
              "replan": FakeReplan(), "query": FakeQuery(), "verify": None, "next_question": NextQuestion(llm=next_llm)}
    agent = {"max_rounds": 3, "complex_max_evidence": 6, "complex_total_max_tokens": 3000, "time_budget_complex": 25,
             "max_jev_calls": 60, "max_qwen_calls": 12, "research_new_max": 5, "next_question": next_question}
    routing = {"simple_types": ["single"], "reason_types": ["calc"], "simple_threshold": 0.3, "simple_max_evidence": 4,
               "simple_max_tokens": 3000, "refusal_retry_j6": 0.8, "refusal_retry": True, "retry_j6": 0.4,
               "history_free_retry": history_free}
    config = {"retrieve": {"version_filter": "all", "rerank_top": 10}, "analyze": {}, "agent": agent, "routing": routing,
              "verify": {"enabled": False}, "generate": {}}
    pipeline = Pipeline(blocks=blocks, chunks=FakeChunks(), closers=[], config=config)
    pipeline.versions = dict                       # 실행 기록용 판 정보는 시험에서 비움
    pipeline.test_search = search
    pipeline.test_next_llm = next_llm
    return pipeline


def ask(pipeline:Pipeline, mode:str, **kwargs)->dict:
    return asyncio.run(pipeline.ask(QUESTION, mode=mode, **kwargs))


def assert_error_answer(result:dict):
    assert result["answer"] == SEARCH_ERROR_TEXT and result["refused"] is False
    assert "검색 실패" in result["error"]
    assert result["degraded"] == ["retrieve"]
    assert result["citations"] == []


#######################################################################################################
# 첫 검색 실패
#######################################################################################################
def test_error_text_is_not_refusal():
    # 거절 판정에 걸리면 다음 턴 · 평가가 다시 '문서에 없음' 으로 본다
    assert not is_refusal_answer(SEARCH_ERROR_TEXT) and SEARCH_ERROR_TEXT != REFUSAL_TEXT


@pytest.mark.parametrize("mode", ["simple", "complex", "auto"])
@pytest.mark.parametrize("next_question", ["off", "always", "needed"])
def test_first_search_error(mode, next_question):
    pipeline = make_pipeline(["fail"], next_question=next_question, history_free=True)
    result = ask(pipeline, mode, history=HISTORY if mode == "auto" else None)
    assert_error_answer(result)
    assert pipeline.test_search.calls == 1                       # 거절 재시도 · 다음 질문으로 또 검색하지 않음
    assert pipeline.analyze.calls == 0 and pipeline.generate.calls == 0 and pipeline.test_next_llm.calls == 0
    assert "refusal_retry" not in result and result["hits"] == [] and result["timings_ms"]["total"] >= 0


def test_search_only_keeps_empty_answer():
    # 답을 안 만드는 검색 비교(generate=False) — 답 글은 비고 오류만 남음
    result = ask(make_pipeline(["fail"]), "simple", generate=False)
    assert result["answer"] == "" and result["refused"] is None and "검색 실패" in result["error"]


#######################################################################################################
# 뒤 검색 실패
#######################################################################################################
def test_refusal_retry_search_error():
    # 첫 검색은 됐지만 답이 거절 → 재시도 검색 실패 → 문서에 없다고 단정할 수 없으므로 오류 답, 세 번째 검색은 없음
    pipeline = make_pipeline(["ok", "fail"], answer=REFUSAL_TEXT, history_free=True)
    result = ask(pipeline, "auto", history=HISTORY)
    assert_error_answer(result)
    assert pipeline.test_search.calls == 2
    assert result["refusal_retry"]["answered"] is False and "검색 실패" in result["refusal_retry"]["error"]


@pytest.mark.parametrize("next_question", ["off", "always", "needed"])
def test_research_error_keeps_answer_from_first_evidence(next_question):
    # 재검색(Replan · 다음 질문)만 실패하고 앞 근거로 답함 → 답은 두고 degraded 에만
    pipeline = make_pipeline(["ok", "fail"], sufficient=False, next_question=next_question)
    result = ask(pipeline, "complex")
    assert result["answer"] == "160달러 [E1]." and result["refused"] is False
    assert result["error"] is None and result["degraded"] == ["retrieve"]
    assert pipeline.test_search.calls == 2


@pytest.mark.parametrize("next_question", ["off", "always", "needed"])
def test_research_error_then_refusal(next_question):
    # 재검색이 실패했고 답도 거절 → 오류 답, 거절 재시도로 또 기다리지 않음
    pipeline = make_pipeline(["ok", "fail"], answer=REFUSAL_TEXT, sufficient=False, next_question=next_question)
    result = ask(pipeline, "auto")
    assert_error_answer(result)
    assert pipeline.test_search.calls == 2 and "refusal_retry" not in result


#######################################################################################################
# 정상 검색 — 예전 그대로
#######################################################################################################
@pytest.mark.parametrize("mode", ["simple", "complex", "auto"])
def test_ok_and_real_refusal_unchanged(mode):
    result = ask(make_pipeline(["ok"]), mode)
    assert result["answer"] == "160달러 [E1]." and result["error"] is None and result["degraded"] == []

    # 검색은 됐는데 답이 거절 → 거절 그대로
    refused = ask(make_pipeline(["ok"], answer=REFUSAL_TEXT), mode)
    assert refused["answer"] == REFUSAL_TEXT and refused["refused"] is True
    assert refused["error"] is None and refused["degraded"] == []
    assert set(refused) - {"refusal_retry"} == set(result) - {"refusal_retry"}


#######################################################################################################
# 스트리밍 화면 · 평가
#######################################################################################################
@pytest.mark.parametrize("outcomes, streamed_text", [(["fail"], ""), (["ok", "fail"], "문서에서 숙박비는 찾을 수 없습니다.")])
def test_stream_shows_error_answer(outcomes, streamed_text):
    # 바꿔 쓴 거절은 화면에 이미 흘러 나갔을 수 있음 → reset 뒤 오류 답, 화면 마지막 답 = 저장된 답
    pipeline = make_pipeline(outcomes, answer=REFUSAL_TEXT)
    check = StreamCheck()
    if streamed_text:
        from arag_core.contracts import current_sink
        original_run = pipeline.generate.run

        async def streaming_run(inp):
            await current_sink().token(streamed_text)
            return await original_run(inp)

        pipeline.generate.run = streaming_run
    result = ask(pipeline, "auto", on_event=check.on_event)
    assert_error_answer(result)
    assert check.screen_answer == SEARCH_ERROR_TEXT and check.filter.mismatch == 0
    assert check.filter.resets == (["search_error"] if streamed_text else [])


@pytest.mark.parametrize("mode", ["simple", "complex", "auto"])
def test_eval_run_keeps_error_row_and_measures_again(tmp_path, monkeypatch, mode):
    # 검색이 실패한 문항은 오류 줄로 남고(지표에서 빠짐), 같은 이름으로 다시 돌리면 그 문항만 다시 잰다
    items = [{"id": "Q1", "question": QUESTION}, {"id": "Q2", "question": QUESTION}]
    config = {"eval": {"runs_dir": str(tmp_path)}}
    monkeypatch.setattr(evaluate, "items_for_rows", lambda config, rows: {})
    monkeypatch.setattr(evaluate, "load_items", lambda config, set_name: items)
    monkeypatch.setattr(evaluate, "load_doc_paths", lambda config, overrides=None: {})
    monkeypatch.setattr(evaluate, "score_hits", lambda item, hits, path_by_doc_id, config: {})
    monkeypatch.setattr(evaluate, "evidence_ratio", lambda item, texts: None)
    monkeypatch.setattr(evaluate, "doc_recall", lambda item, paths, config: None)

    def run_with(outcomes:list):
        pipeline = make_pipeline(outcomes)
        monkeypatch.setattr(evaluate.Pipeline, "from_config", lambda config, overrides=None, **kwargs: pipeline)
        out_path = asyncio.run(evaluate.run_eval(config=config, set_name="v2", name="t", mode=mode))
        rows = {row["id"]: row for row in evaluate.read_jsonl(out_path)}       # 문항 id → 결과 줄
        return rows, pipeline

    # 1) Q1 정상, Q2 검색 실패
    rows, _ = run_with(["ok", "fail"])
    assert "error" not in rows["Q1"]
    assert "검색 실패" in rows["Q2"]["error"] and rows["Q2"]["refused"] is False
    summary = evaluate.report(config=config, name="t")
    assert summary["count"] == 1 and summary["errors"] == 1          # 요약에 빠진 문항 수가 보임

    # 2) 검색이 살아난 뒤 다시 — Q2 만 다시 재고 오류 줄은 없어짐
    rows, pipeline = run_with(["ok"])
    assert pipeline.test_search.calls == 1
    assert len(rows) == 2 and "error" not in rows["Q2"] and rows["Q2"]["answer"] == "160달러 [E1]."
    summary = evaluate.report(config=config, name="t")
    assert summary["count"] == 2 and summary["errors"] == 0
