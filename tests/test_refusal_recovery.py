#----------------------------------------------------------------------
# AR-015 멀티턴 거절 회복 시험 — 앞 대화 없이 다시 답하기(US1) · 일상어 사전 추가 질의(US2)
# - 실행 : .venv/bin/python -m pytest -q tests/test_refusal_recovery.py
# - 가짜 검색 · 가짜 근거 고르기 · 가짜 답 생성으로 auto 경로를 끝까지 돌린다 (LLM · Jev · Mongo 호출 없음)
# - 사례 : "혹시 대학생 입학시 지원금이 있나?" → "유치원은 지원하나?" → "할아버지 돌아가시면 유급휴가는 며칠" (3턴째 거절)
#----------------------------------------------------------------------
import asyncio
import os
from types import SimpleNamespace

from arag_app.pipeline import Pipeline
from arag_app.stream_view import stage_message
from arag_app.term_map import (
    find_matches,
    find_terms,
    hint_lines,
    load_term_map,
    make_term_map,
    queries_with_terms,
    term_query,
)
from arag_core.contracts import EVENT_SINK, RESET_REASONS, EventSink, Evidence
from arag_core.stream_filter import RESET_DIVIDERS
from arag_generate import REFUSAL_TEXT, Generate, GenerateConfig, GenerateInput
from arag_generate.block import GenerateOutput

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # AgenticRAG 폴더
QUESTION = "할아버지 돌아가시면 유급휴가는 며칠"
HISTORY = [{"q": "혹시 대학생 입학시 지원금이 있나?", "a": REFUSAL_TEXT},
           {"q": "유치원은 지원하나?", "a": REFUSAL_TEXT}]
EVIDENCE = [Evidence(eid="E1", doc_id="D01", doc_title="경조사지원규정", text="조부모/외조부모 사망 | 3", rel=0.9),
            Evidence(eid="E2", doc_id="D28", doc_title="학자금 지원 제도", text="대학교 입학금 지원", rel=0.6)]
TERM_MAP = make_term_map({"min_len": 2,
                          "terms": {"할아버지": ["조부모"], "외할아버지": ["외조부모"], "와이프": ["배우자"],
                                    "장인어른": ["배우자 부모"]},
                          "exact": {"애": ["자녀"], "장인": ["배우자 부모"]}})


#######################################################################################################
# US2 — 사전 (T014)
#######################################################################################################

def test_find_terms_with_josa():
    # 조사가 붙은 말도 찾음
    assert find_terms(question="할아버지가 돌아가시면?", term_map=TERM_MAP) == ["조부모"]
    assert find_terms(question="할아버지는 몇 일?", term_map=TERM_MAP) == ["조부모"]


def test_find_terms_longest_first():
    # '외할아버지' 는 외조부모만 — '할아버지' 로 한 번 더 걸리지 않음
    assert find_terms(question="외할아버지 돌아가시면?", term_map=TERM_MAP) == ["외조부모"]


def test_exact_word_only_when_spaced():
    # exact '애' — 띄어 쓴 낱말일 때만
    assert find_terms(question="애 학자금 나와?", term_map=TERM_MAP) == ["자녀"]
    assert find_terms(question="애완견 죽으면 휴가?", term_map=TERM_MAP) == []
    # exact '장인' — '과장인데' · '차장인데' 에는 안 걸림 (실제 v2 문항에서 본 오탐)
    assert find_terms(question="과장인데 부산 출장 숙박비는?", term_map=TERM_MAP) == []
    assert find_terms(question="장인 회갑이면 얼마?", term_map=TERM_MAP) == ["배우자 부모"]


def test_find_terms_skips_term_already_in_question():
    # 질문에 이미 규정 용어가 있으면 덧붙이지 않음
    assert find_terms(question="할아버지(조부모) 사망 휴가?", term_map=TERM_MAP) == []


def test_queries_without_terms_unchanged():
    # 사전 단어가 없으면 [query_text] 하나 (지금과 같음)
    queries, terms = queries_with_terms(query_text="출장 숙박비 한도", question="출장 숙박비 한도", term_map=TERM_MAP)
    assert queries == ["출장 숙박비 한도"] and terms == []
    # 사전 끔(None) 이면 걸려도 그대로
    queries, terms = queries_with_terms(query_text=QUESTION, question=QUESTION, term_map=None)
    assert queries == [QUESTION] and terms == []


def test_queries_with_terms_original_first():
    # 걸리면 [원래 질의, 용어 붙인 질의] — 리랭커 기준은 queries[0] = 원래 질의
    query_text = "유치원은 지원하나? " + QUESTION          # 앞 질문이 붙은 검색 질의
    queries, terms = queries_with_terms(query_text=query_text, question=QUESTION, term_map=TERM_MAP)
    assert queries[0] == query_text
    assert queries[1] == term_query(query_text=query_text, terms=["조부모"]) == query_text + " 조부모"
    assert terms == ["조부모"]


def test_terms_found_only_in_this_question():
    # 앞 질문에 사전 단어가 있어도 이번 질문에 없으면 추가 질의 없음
    queries, terms = queries_with_terms(query_text="와이프 출산 휴가 / 출장비 한도", question="출장비 한도", term_map=TERM_MAP)
    assert queries == ["와이프 출산 휴가 / 출장비 한도"] and terms == []


def test_hint_lines():
    assert hint_lines(question="와이프가 애 낳으면?", term_map=TERM_MAP) == ["와이프 = 배우자", "애 = 자녀"]
    assert hint_lines(question="출장비?", term_map=TERM_MAP) == []
    assert find_matches(question="", term_map=TERM_MAP) == []


def test_load_term_map_file(tmp_path):
    # 실제 사전 파일 — 읽히고 사례 단어가 걸림, '과장인데' 오탐 없음
    real_map = load_term_map("config/term_map.yaml", root=ROOT)
    assert find_terms(question=QUESTION, term_map=real_map) == ["조부모"]
    assert find_terms(question="과장인데 평일에 부산으로 2박3일 출장 가", term_map=real_map) == []
    # 파일 없음 → 빈 사전 (질의가 지금과 같음)
    missing_map = load_term_map(str(tmp_path / "없는파일.yaml"))
    assert find_terms(question=QUESTION, term_map=missing_map) == []
    # 값이 글자 하나여도 목록으로
    path = tmp_path / "map.yaml"
    path.write_text("terms:\n  와이프: 배우자\n", encoding="utf-8")
    assert find_terms(question="와이프 출산", term_map=load_term_map(str(path))) == ["배우자"]


#######################################################################################################
# 가짜 조립 — auto 경로를 끝까지 돌림
#######################################################################################################
class FakeQuery:
    # QueryAnalyze.run 대신 — 후속 판정 0.236 → 앞 질문을 붙인 검색 질의 (사례 3턴째와 같음)
    async def run(self, inp):
        query = inp.question
        if len(inp.history) > 0:
            query = inp.history[-1]["q"] + " " + inp.question
        return SimpleNamespace(jev_calls=1, degraded=[], query=query, qtype="single", qtype_probs={},
                               chitchat_p=0.0, follow_up_p=0.236, history_used=len(inp.history) > 0,
                               self_p=None, meta_p=None, chitchat_by=None, is_chitchat=False)


class FakeRetrieve:
    def __init__(self):
        self.queries:list = []              # 받은 검색 질의 목록들

    async def run(self, inp):
        self.queries.append(list(inp.queries))
        return SimpleNamespace(hits=[], timings_ms={"search": 1.0}, degraded=[], pinned=[], error=None)


class FakeDecider:
    async def yesno_many(self, pairs):
        return [SimpleNamespace(p_true=0.9)]                 # J4 높음 → simple


class FakeAnalyze:
    def __init__(self):
        self.decider = FakeDecider()

    async def run(self, inp):
        return SimpleNamespace(evidence=list(EVIDENCE), judged=[], degraded=[], timings_ms={}, jev_calls=1,
                               evidence_tokens=10)


class FakeReason:
    async def run(self, inp):
        # J6 0.5 — 충분하지만 refusal_retry_j6(0.8) 미만이라 complex 로 올리지 않음
        return SimpleNamespace(p_sufficient=0.5, jev_calls=1, sufficient=True)


class FakeGenerate:
    # 정해 둔 답을 차례로 냄 — 받은 입력(앞 대화 · 용어 줄)을 남겨 둠
    def __init__(self, answers:list):
        self.answers = list(answers)
        self.inputs:list = []
        self.cfg = GenerateConfig()

    async def run(self, inp):
        self.inputs.append(inp)
        answer = self.answers.pop(0)
        is_refusal = answer == REFUSAL_TEXT
        return GenerateOutput(answer=answer, refused=is_refusal, llm_calls=1, tokens_in=100, tokens_out=10,
                              citations=[] if is_refusal else [{"eid": "E1"}])


def make_pipeline(answers:list, history_free_retry:bool|None=None, term_map:bool=False,
                  term_hint:bool=False)->Pipeline:
    generate_block = FakeGenerate(answers)
    blocks = {"retrieve": FakeRetrieve(), "analyze": FakeAnalyze(), "generate": generate_block,
              "summarize": SimpleNamespace(llm=None), "aggregate": None, "reason": FakeReason(), "replan": None,
              "query": FakeQuery(), "verify": None}
    routing = {"simple_types": ["single", "procedure"], "reason_types": ["calc"], "simple_threshold": 0.3,
               "simple_max_evidence": 4, "simple_max_tokens": 3000, "refusal_retry_j6": 0.8,
               "refusal_retry": False}                       # 거절 재시도(다시 쓰기 LLM)는 꺼서 US1 만 봄
    if history_free_retry is not None:
        routing["history_free_retry"] = history_free_retry   # None = 설정에 키 없음 (기본값 끔)
    retrieve = {"version_filter": "all", "term_map": term_map, "term_map_file": "config/term_map.yaml"}
    config = {"retrieve": retrieve, "analyze": {},
              "agent": {"complex_max_evidence": 8, "complex_total_max_tokens": 4000},
              "routing": routing, "verify": {"enabled": False}, "generate": {"term_hint": term_hint},
              "_root": ROOT}
    pipeline = Pipeline(blocks=blocks, chunks=None, closers=[], config=config)
    pipeline.versions = dict
    return pipeline


def ask(pipeline:Pipeline, question:str, history:list)->dict:
    return asyncio.run(pipeline.ask(question, history=list(history), mode="auto"))


#######################################################################################################
# US1 — 앞 대화 없이 다시 답하기 (T008)
#######################################################################################################

def test_off_keeps_result_and_calls():
    # ① 끄면(키 없음 · false) 거절 그대로, 검색 1 · 생성 1
    for setting in [None, False]:
        pipeline = make_pipeline(answers=[REFUSAL_TEXT], history_free_retry=setting)
        result = ask(pipeline, QUESTION, HISTORY)
        assert result["refused"] is True and result["answer"] == REFUSAL_TEXT
        assert len(pipeline.retrieve.queries) == 1 and len(pipeline.generate.inputs) == 1
        assert "history_free_retry" not in result and "term_queries" not in result
        assert result["counts"]["qwen_large"] == 1


def test_no_history_does_nothing():
    # ② 첫 턴(앞 대화 없음) — 켜도 작동 안 함 (v2 단일 질문과 같음)
    pipeline = make_pipeline(answers=[REFUSAL_TEXT], history_free_retry=True)
    result = ask(pipeline, QUESTION, [])
    assert result["refused"] is True
    assert len(pipeline.retrieve.queries) == 1 and len(pipeline.generate.inputs) == 1
    assert "history_free_retry" not in result


def test_not_refused_does_nothing():
    # ③ 첫 답이 거절이 아니면 작동 안 함
    pipeline = make_pipeline(answers=["조부모 사망 시 3일입니다 [E1]."], history_free_retry=True)
    result = ask(pipeline, QUESTION, HISTORY)
    assert result["refused"] is False
    assert len(pipeline.retrieve.queries) == 1 and len(pipeline.generate.inputs) == 1
    assert "history_free_retry" not in result


def test_refused_with_history_retries_without_history():
    # ④ · ⑥ 거절 + 앞 대화 → 검색 = [이번 질문만], 생성 history=[] → 새 답으로 바뀜
    pipeline = make_pipeline(answers=[REFUSAL_TEXT, "조부모 사망 시 경조휴가는 3일입니다 [E1]."], history_free_retry=True)
    result = ask(pipeline, QUESTION, HISTORY)
    # 첫 검색은 앞 질문이 붙은 질의, 다시 찾을 때는 이번 질문만
    assert pipeline.retrieve.queries[0] == ["유치원은 지원하나? " + QUESTION]
    assert pipeline.retrieve.queries[1] == [QUESTION]
    # 첫 생성은 앞 대화를 넣고, 다시 쓸 때는 앞 대화 없이
    assert len(pipeline.generate.inputs[0].history) == 2
    assert pipeline.generate.inputs[1].history == []
    # 결과 갱신
    assert result["refused"] is False and result["answer"] == "조부모 사망 시 경조휴가는 3일입니다 [E1]."
    assert result["history_free_retry"]["tried"] is True and result["history_free_retry"]["answered"] is True
    assert result["history_free_retry"]["evidence"] == 2
    assert result["citations"] == [{"eid": "E1"}]
    assert result["generation"]["tokens_out"] == 10
    assert "history_free_retry" in result["timings_ms"]
    assert result["counts"]["qwen_large"] == 2                    # 버린 거절 답 + 새 답


def test_second_refusal_keeps_original():
    # ⑤ 새 답도 거절이면 원래 결과 (문서에 없는 질문은 계속 거절)
    pipeline = make_pipeline(answers=[REFUSAL_TEXT, REFUSAL_TEXT], history_free_retry=True)
    result = ask(pipeline, "사내 와이파이 비번 뭐야?", HISTORY)
    assert result["refused"] is True and result["answer"] == REFUSAL_TEXT
    assert result["history_free_retry"] == {"tried": True, "answered": False, "evidence": 2,
                                            "ms": result["history_free_retry"]["ms"]}
    assert len(pipeline.generate.inputs) == 2


def test_stream_reset_reason_history_free():
    # ⑥ 스트리밍 — reset 사유 'history_free' · 진행 줄 '앞 대화 없이 다시 찾는 중…'
    pipeline = make_pipeline(answers=[REFUSAL_TEXT, "3일입니다 [E1]."], history_free_retry=True)
    events:list = []

    async def on_event(event):
        events.append(event)

    async def scenario():
        sink = EventSink(on_event)
        token = EVENT_SINK.set(sink)
        try:
            return await pipeline.ask(QUESTION, history=list(HISTORY), mode="auto")
        finally:
            EVENT_SINK.reset(token)

    result = asyncio.run(scenario())
    assert result["answer"] == "3일입니다 [E1]."
    reset_reasons = [event["reason"] for event in events if event["type"] == "reset"]
    assert reset_reasons == ["history_free"]
    stage_names = [event.get("name") for event in events if event["type"] == "stage"]
    assert "history_free_retry" in stage_names
    assert "history_free" in RESET_REASONS
    assert RESET_DIVIDERS["history_free"] == "── 앞 대화 없이 다시 쓴 답 ──"
    assert stage_message({"type": "stage", "name": "history_free_retry", "status": "start"}) == "앞 대화 없이 다시 찾는 중…"


#######################################################################################################
# US2 — pipeline 에서 사전 질의 (T016) · 선택 실험 용어 줄 (T017)
#######################################################################################################

def test_pipeline_term_queries_on_first_search():
    pipeline = make_pipeline(answers=["3일입니다 [E1]."], term_map=True)
    result = ask(pipeline, QUESTION, [])
    assert pipeline.retrieve.queries[0] == [QUESTION, QUESTION + " 조부모"]   # 원래 질의가 첫째
    assert result["term_queries"] == [QUESTION + " 조부모"]
    assert pipeline.generate.inputs[0].term_hints == []                       # term_hint 끔 → 용어 줄 없음


def test_pipeline_term_map_no_hit_unchanged():
    pipeline = make_pipeline(answers=["답 [E1]."], term_map=True)
    result = ask(pipeline, "출장 숙박비 한도는?", [])
    assert pipeline.retrieve.queries[0] == ["출장 숙박비 한도는?"]
    assert result["term_queries"] == []


def test_history_free_retry_uses_term_queries():
    pipeline = make_pipeline(answers=[REFUSAL_TEXT, "3일입니다 [E1]."], history_free_retry=True, term_map=True)
    ask(pipeline, QUESTION, HISTORY)
    assert pipeline.retrieve.queries[1] == [QUESTION, QUESTION + " 조부모"]


def test_term_hint_only_when_on():
    pipeline = make_pipeline(answers=["3일입니다 [E1]."], term_map=True, term_hint=True)
    ask(pipeline, QUESTION, [])
    assert pipeline.generate.inputs[0].term_hints == ["할아버지 = 조부모"]


def test_generate_prompt_term_hint_line():
    block = Generate(llm=SimpleNamespace(), cfg=GenerateConfig())      # 프롬프트 글만 보므로 LLM 은 빈 자리
    plain = block._make_user_content(GenerateInput(question=QUESTION, evidence=EVIDENCE))
    assert "[용어]" not in plain                                              # 비면 지금과 같음
    hinted = block._make_user_content(GenerateInput(question=QUESTION, evidence=EVIDENCE,
                                                    term_hints=["할아버지 = 조부모"]))
    assert "[용어]\n할아버지 = 조부모" in hinted
    assert hinted.index("[용어]") < hinted.index("[근거]")                     # 근거 앞
    assert hinted.replace("[용어]\n할아버지 = 조부모\n\n", "") == plain


#######################################################################################################
# US3 — 평가셋 후보 스크립트 (T004) · shift2 읽기 (T005)
#######################################################################################################

def test_make_shift_v2_candidates():
    import importlib.util
    script_path = os.path.join(ROOT, "tools", "ar015", "make_shift_v2.py")
    spec = importlib.util.spec_from_file_location("make_shift_v2", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    items = module.make_candidates(count=60, seed=20261218)
    again = module.make_candidates(count=60, seed=20261218)
    assert items == again                                         # 시드 고정 → 같은 후보
    assert len(items) == 60
    colloquial_count = sum(1 for item in items if len(item["colloquial_terms"]) > 0)
    assert colloquial_count >= 20                                 # 일상어 1/3 이상
    for item in items:
        assert 1 <= len(item["history"]) <= 2
        for turn in item["history"]:
            assert turn["a"] == REFUSAL_TEXT                       # 앞 대화는 거절 답
        assert item["history_near_doc"] not in item["doc_paths"]  # 앞 대화는 다른 문서 주변


def test_load_items_shift2(tmp_path):
    from arag_app.evaluate import SET_NAMES, load_items
    assert "shift2" in SET_NAMES
    path = tmp_path / "shift2.jsonl"
    path.write_text('{"id": "T001", "question": "q", "history": [], "answerable": true}\n', encoding="utf-8")
    config = {"eval": {"evalset_shift2": str(path)}, "_root": ROOT}
    assert load_items(config=config, set_name="shift2")[0]["id"] == "T001"
