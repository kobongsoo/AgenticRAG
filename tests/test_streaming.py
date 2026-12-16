#----------------------------------------------------------------------
# AR-010 답변 스트리밍 단위 시험 — 서버 · DB 없이 돈다 (가짜 SSE 서버 · 가짜 LLM · 가짜 블록)
# - 대상
#   · OpenAICompatLLM.chat_stream : 조각 나눔 · [DONE] · usage · 첫 조각 전 실패 → 대체 · 중간 끊김 → on_fallback · 취소 시 연결 닫힘
#   · StreamFilter : [E5] 지움 · 닫히지 않은 '[' 붙듦 · '근거:' 줄 버림 · 거절 앞머리 붙듦/풀림 · reset · finish
#   · Generate : 사건 받는 곳이 있을 때만 chat_stream, 한자 고쳐 쓰기 → reset("cjk")
#   · Pipeline : ask(on_event) 사건 순서, 콜백 없으면 chat_stream 안 부름 (SC-003), 거절 재시도 · Verify 다시 쓰기 reset (SC-005)
#   · cli : 스트리밍 켜기 판단, chat 에서 작업 취소 시 '(답변 중단)' · 대화 기록에 안 넣음
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_streaming.py -q
#----------------------------------------------------------------------
import argparse
import asyncio
import io
import json
from types import SimpleNamespace

import httpx    # pip install httpx

from arag_adapters.llm import OpenAICompatLLM
from arag_app import cli
from arag_app.pipeline import Pipeline
from arag_app.stream_view import StreamCheck, StreamView
from arag_core.contracts import EVENT_SINK, EventSink, Evidence, LLMResult
from arag_core.stream_filter import RESET_DIVIDERS, StreamFilter
from arag_generate import REFUSAL_TEXT, Generate, GenerateConfig, GenerateInput

URL = "http://fake/v1/chat/completions"


#======================================================================
# 도우미 — 가짜 SSE 응답
#======================================================================

#----------------------------------------------------------------------
# 조각 글 목록 → SSE 바이트 (mlx_vlm.server 모양: 조각마다 delta.content, 마지막에 usage · timings, [DONE])
# -in : pieces = ['안', '녕']
# -option : usage = 마지막 조각에 넣을지 (default=True)
#----------------------------------------------------------------------
def sse_lines(pieces:list, usage:bool=True, finish_reason:str="stop")->list:
    lines:list = []
    for piece in pieces:
        chunk = {"choices": [{"index": 0, "finish_reason": None, "delta": {"content": piece}}], "usage": None}
        lines.append(f'data: {json.dumps(chunk, ensure_ascii=False)}\n\n')
    last = {"choices": [{"index": 0, "finish_reason": finish_reason, "delta": {"content": None}}]}
    lines.append(f'data: {json.dumps(last)}\n\n')
    if usage:
        tail = {"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": len(pieces)},
                "timings": {"prompt_ms": 12.5, "predicted_ms": 100.0, "predicted_per_second": 44.0, "cache_n": 29}}
        lines.append(f'data: {json.dumps(tail)}\n\n')
    lines.append("data: [DONE]\n\n")
    return lines


#----------------------------------------------------------------------
# 한 번에 받기(chat) 응답 JSON
#----------------------------------------------------------------------
def chat_json(text:str)->dict:
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 5}, "timings": {"predicted_ms": 50.0}}


#----------------------------------------------------------------------
# MockTransport 로 LLM 만들기
# -in : handler = def handler(request, body:dict) -> httpx.Response
#----------------------------------------------------------------------
def make_llm(handler)->OpenAICompatLLM:
    llm = OpenAICompatLLM(url=URL, model="m", retries=0)

    def transport_handler(request:httpx.Request):
        body = json.loads(request.content)
        return handler(request, body)

    llm.client = httpx.AsyncClient(transport=httpx.MockTransport(transport_handler))
    return llm


#======================================================================
# T005 — chat_stream (가짜 SSE)
#======================================================================

def test_chat_stream_pieces_and_usage():
    pieces = ["경조", "휴가는 ", "5일", "입니다."]
    seen_bodies:list = []

    def handler(request, body):
        seen_bodies.append(body)
        return httpx.Response(200, content="".join(sse_lines(pieces)).encode("utf-8"))

    async def scenario():
        received:list = []

        async def on_token(text):
            received.append(text)

        llm = make_llm(handler)
        result = await llm.chat_stream([{"role": "user", "content": "q"}], max_tokens=50, on_token=on_token)
        await llm.aclose()
        return result, received

    result, received = asyncio.run(scenario())
    assert received == pieces                                   # 조각 그대로 순서대로
    assert result.text == "경조휴가는 5일입니다."
    assert result.streamed is True and result.ttft_mode == "stream" and result.stream_fallback is False
    assert result.tokens_out == 4 and result.tokens_in == 30 and result.cached_tokens == 29
    assert result.ttft_ms is not None and result.tps == 44.0 and result.finish_reason == "stop"
    assert seen_bodies[0]["stream"] is True and seen_bodies[0]["stream_options"] == {"include_usage": True}


def test_chat_stream_without_usage_estimates_tokens():
    def handler(request, body):
        return httpx.Response(200, content="".join(sse_lines(["a", "b", "c"], usage=False)).encode())

    async def scenario():
        async def on_token(text):
            return None
        llm = make_llm(handler)
        result = await llm.chat_stream([{"role": "user", "content": "q"}], max_tokens=50, on_token=on_token)
        await llm.aclose()
        return result

    result = asyncio.run(scenario())
    assert result.tokens_out == 3 and result.tokens_out_estimated is True


def test_chat_stream_rejected_falls_back_to_chat():
    # stream 요청은 500, 한 번에 받기는 성공 → 대체, 조각이 안 나갔으므로 on_fallback 은 안 불림
    def handler(request, body):
        if body.get("stream"):
            return httpx.Response(500, text="stream not supported")
        return httpx.Response(200, json=chat_json("한 번에 받은 답"))

    async def scenario():
        fallback_calls:list = []

        async def on_token(text):
            return None

        async def on_fallback():
            fallback_calls.append(1)

        llm = make_llm(handler)
        result = await llm.chat_stream([{"role": "user", "content": "q"}], max_tokens=50, on_token=on_token,
                                       on_fallback=on_fallback)
        await llm.aclose()
        return result, fallback_calls

    result, fallback_calls = asyncio.run(scenario())
    assert result.text == "한 번에 받은 답" and result.stream_fallback is True and result.streamed is False
    assert result.ttft_mode == "derived" and fallback_calls == []


def test_chat_stream_broken_midway_calls_on_fallback():
    # 조각 두 개를 보낸 뒤 연결이 끊김 → on_fallback 뒤 chat() 으로 다시
    async def broken_body():
        for line in sse_lines(["앞", "부분"], usage=False)[:2]:
            yield line.encode("utf-8")
        raise httpx.ReadError("끊김")

    def handler(request, body):
        if body.get("stream"):
            return httpx.Response(200, content=broken_body())
        return httpx.Response(200, json=chat_json("다시 받은 답"))

    async def scenario():
        received:list = []
        fallback_calls:list = []

        async def on_token(text):
            received.append(text)

        async def on_fallback():
            fallback_calls.append(1)

        llm = make_llm(handler)
        result = await llm.chat_stream([{"role": "user", "content": "q"}], max_tokens=50, on_token=on_token,
                                       on_fallback=on_fallback)
        await llm.aclose()
        return result, received, fallback_calls

    result, received, fallback_calls = asyncio.run(scenario())
    assert received == ["앞", "부분"] and fallback_calls == [1]
    assert result.text == "다시 받은 답" and result.stream_fallback is True


#======================================================================
# T019 — 취소하면 스트림 연결이 닫힘
#======================================================================

def test_chat_stream_cancel_closes_connection():
    state = {"closed": False}

    async def slow_body():
        try:
            yield sse_lines(["첫"], usage=False)[0].encode("utf-8")
            await asyncio.sleep(30)                 # 서버가 계속 생성하는 흉내
            yield b"data: [DONE]\n\n"
        finally:
            state["closed"] = True                  # 응답 몸통이 닫히면 여기로 옴

    def handler(request, body):
        return httpx.Response(200, content=slow_body())

    async def scenario():
        first_token = asyncio.Event()

        async def on_token(text):
            first_token.set()

        llm = make_llm(handler)
        task = asyncio.create_task(llm.chat_stream([{"role": "user", "content": "q"}], max_tokens=50,
                                                   on_token=on_token))
        await asyncio.wait_for(first_token.wait(), timeout=5)
        task.cancel()
        cancelled = False
        try:
            await task
        except asyncio.CancelledError:
            cancelled = True
        await llm.aclose()
        return cancelled

    cancelled = asyncio.run(scenario())
    assert cancelled is True and state["closed"] is True


#======================================================================
# T008 · T014 — StreamFilter
#======================================================================

def run_filter(pieces:list, evidence_count:int=3, evidence_line:bool=False):
    parts:list = []
    stream_filter = StreamFilter(write=parts.append, evidence_count=evidence_count, evidence_line=evidence_line)
    for piece in pieces:
        stream_filter.write_token(piece, attempt=1)
    return stream_filter, parts


def test_filter_removes_out_of_range_citation():
    stream_filter, parts = run_filter(["경조휴가는 5일 [E", "5]", "입니다 [E1", "]."])
    assert "".join(parts) == "경조휴가는 5일 입니다 [E1]."
    assert stream_filter.finish("경조휴가는 5일 입니다 [E1].") == "경조휴가는 5일 입니다 [E1]."
    assert stream_filter.mismatch == 0


def test_filter_holds_unclosed_bracket_and_group():
    stream_filter, parts = run_filter(["답 [E1, E", "7"])
    assert "".join(parts) == "답"                       # '[E1, E7' 은 아직 붙듦 (끝 공백도)
    stream_filter.write_token("]", attempt=1)
    assert "".join(parts) == "답 [E1]"                   # 그룹 안의 없는 번호만 지움
    stream_filter.write_token(" [참고] 끝", attempt=1)
    assert "".join(parts) == "답 [E1] [참고] 끝"          # 인용 모양이 아니면 바로 내보냄


def test_filter_drops_evidence_line():
    stream_filter, parts = run_filter(["근거: E", "2\n자녀 결혼은 ", "5일 [E2]."], evidence_line=True)
    assert "".join(parts) == "자녀 결혼은 5일 [E2]."
    # 근거 줄이 아닌 첫 줄은 줄바꿈이 오면 그대로
    stream_filter2, parts2 = run_filter(["근거 규정에 따르면", "\n5일입니다."], evidence_line=True)
    assert "".join(parts2) == "근거 규정에 따르면\n5일입니다."


def test_filter_holds_refusal_prefix_then_releases():
    # 거절 문장 앞부분과 같은 동안 안 보임 → 어긋나면 한꺼번에
    stream_filter, parts = run_filter(["제공된 ", "문서의 제3조에 따르면 5일."])
    assert "".join(parts) == "제공된 문서의 제3조에 따르면 5일."
    # 거절 문장을 다 채우면 끝까지 붙듦 → finish 에서 최종 답(거절)을 찍음
    stream_filter2, parts2 = run_filter(["제공된 문서에서 ", "해당 내용을 찾을 수 없습니다."])
    assert "".join(parts2) == ""
    assert stream_filter2.finish(REFUSAL_TEXT) == REFUSAL_TEXT and stream_filter2.mismatch == 0


def test_filter_reset_divider_and_stale_tokens():
    stream_filter, parts = run_filter(["中文 섞인 답"])
    divider = stream_filter.reset(reason="cjk", attempt=2)
    assert divider == RESET_DIVIDERS["cjk"]
    stream_filter.write_token("늦게 온 옛 조각", attempt=1)              # attempt 가 달라 버림
    stream_filter.write_token("고친 답", attempt=2)
    assert stream_filter.dropped_tokens == 1
    assert stream_filter.finish("고친 답") == "고친 답" and stream_filter.mismatch == 0
    # 화면에 나간 게 없으면(거절 붙듦) 구분선 없이
    stream_filter2, parts2 = run_filter(["제공된 문서에서"])
    assert stream_filter2.reset(reason="refusal_retry", attempt=2) == ""


def test_filter_finish_mismatch_replaces_answer():
    stream_filter, parts = run_filter(["옛 답"])
    assert stream_filter.finish("전혀 다른 답") == "전혀 다른 답" and stream_filter.mismatch == 1


#======================================================================
# 가짜 LLM — chat · chat_stream 모두 (정해 둔 답을 차례로)
#======================================================================
class FakeStreamLLM:
    def __init__(self, answers:list, has_stream:bool=True):
        self.answers = list(answers)
        self.calls:list = []                    # ['chat' | 'stream']
        if not has_stream:
            self.chat_stream = None             # hasattr 는 True 지만 쓰지 않게 — 아래 make_generate 에서 지움

    def _next(self)->str:
        return self.answers.pop(0)

    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        self.calls.append("chat")
        return LLMResult(text=self._next(), finish_reason="stop", tokens_out=3)

    async def chat_stream(self, messages, *, max_tokens, on_token, thinking=False, on_fallback=None):
        self.calls.append("stream")
        text = self._next()
        for start in range(0, len(text), 3):
            await on_token(text[start:start + 3])          # 세 글자씩 조각
        return LLMResult(text=text, finish_reason="stop", tokens_out=3, streamed=True, ttft_mode="stream", ttft_ms=10.0)


class ChatOnlyLLM:
    def __init__(self, answers:list):
        self.answers = list(answers)
        self.calls:list = []

    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        self.calls.append("chat")
        return LLMResult(text=self.answers.pop(0), finish_reason="stop")


EVIDENCE = [Evidence(eid="E1", doc_id="d1", doc_title="경조사지원규정", text="본인 결혼 경조휴가 5일", rel=0.9),
            Evidence(eid="E2", doc_id="d2", doc_title="복무규정", text="휴가 신청은 3일 전", rel=0.8)]


#----------------------------------------------------------------------
# 사건 받는 곳을 걸고 코루틴 돌리기 => (결과, 사건 목록)
#----------------------------------------------------------------------
async def with_sink(coroutine_factory):
    events:list = []

    async def on_event(event):
        events.append(event)

    sink = EventSink(on_event)
    token = EVENT_SINK.set(sink)
    try:
        result = await coroutine_factory()
    finally:
        EVENT_SINK.reset(token)
    return result, events, sink


#======================================================================
# T006 · T011 · T012 — Generate
#======================================================================

def test_generate_streams_only_with_sink():
    llm = FakeStreamLLM(["경조휴가는 5일입니다 [E1].", "경조휴가는 5일입니다 [E1]."])
    block = Generate(llm=llm, cfg=GenerateConfig())
    # 1) 사건 받는 곳 없음 → chat (SC-003: 지금과 같은 경로)
    output = asyncio.run(block.run(GenerateInput(question="경조휴가 며칠?", evidence=EVIDENCE)))
    assert llm.calls == ["chat"] and output.streamed is False and output.ttft_mode == "derived"
    # 2) 있음 → chat_stream, 조각이 token 사건으로
    output2, events, sink = asyncio.run(with_sink(lambda: block.run(GenerateInput(question="q", evidence=EVIDENCE))))
    assert llm.calls == ["chat", "stream"] and output2.streamed is True and output2.ttft_mode == "stream"
    token_text = "".join(event["text"] for event in events if event["type"] == "token")
    assert token_text == "경조휴가는 5일입니다 [E1]." and output2.answer == token_text


def test_generate_without_chat_stream_uses_chat():
    llm = ChatOnlyLLM(["답 [E1]."])
    block = Generate(llm=llm, cfg=GenerateConfig())
    output, events, sink = asyncio.run(with_sink(lambda: block.run(GenerateInput(question="q", evidence=EVIDENCE))))
    assert llm.calls == ["chat"] and output.answer == "답 [E1]." and events == []


def test_generate_cjk_rewrite_emits_reset():
    # 처음 답에 근거에 없는 한자 → 고쳐 쓰기 답을 쓰기로 함 → reset("cjk") + 고친 답 통째로
    llm = FakeStreamLLM(["휴가는 5日입니다 [E1].", "휴가는 5일입니다 [E1]."])
    block = Generate(llm=llm, cfg=GenerateConfig(retry_on_cjk=True))
    output, events, sink = asyncio.run(with_sink(lambda: block.run(GenerateInput(question="q", evidence=EVIDENCE))))
    assert llm.calls == ["stream", "chat"]                  # 고쳐 쓰기는 흘리지 않음
    assert output.retried is True and output.resets == ["cjk"] and sink.resets == ["cjk"]
    # 화면 확인기로 돌리면 마지막 화면 답 = 최종 답 (SC-005)
    check = StreamCheck()
    asyncio.run(check.on_event({"type": "evidence", "items": [{"eid": "E1"}, {"eid": "E2"}]}))   # 파이프라인이 내는 근거 사건 대신
    for event in events:
        asyncio.run(check.on_event(event))
    asyncio.run(check.on_event({"type": "done", "result": {"answer": output.answer}}))
    assert check.screen_answer == output.answer and check.filter.mismatch == 0


#======================================================================
# T009 · T013 · T015 — Pipeline 사건
#======================================================================
class FakeRetrieve:
    async def run(self, inp):
        return SimpleNamespace(hits=[], timings_ms={"search": 1.0}, degraded=[], pinned=[], error=None)


class FakeAnalyze:
    def __init__(self, evidence:list):
        self.evidence = evidence

    async def run(self, inp):
        return SimpleNamespace(evidence=list(self.evidence), judged=[], degraded=[], timings_ms={}, jev_calls=1,
                               evidence_tokens=10)


class FakeReason:
    async def run(self, inp):
        return SimpleNamespace(p_sufficient=0.9, jev_calls=1, sufficient=True)


class FakeVerify:
    def __init__(self, verdicts:list):
        self.verdicts = list(verdicts)

    async def run(self, inp):
        verdict = self.verdicts.pop(0)
        failed = ["근거 없는 문장."] if verdict == "fail" else []
        return SimpleNamespace(verdict=verdict, failed=failed, sentences=2, jev_calls=2)


def make_pipeline(llm, verify_verdicts:list|None=None, verify_action:str="mark")->Pipeline:
    blocks = {"retrieve": FakeRetrieve(), "analyze": FakeAnalyze(EVIDENCE),
              "generate": Generate(llm=llm, cfg=GenerateConfig()), "summarize": SimpleNamespace(llm=None),
              "aggregate": None, "reason": FakeReason(), "replan": None, "query": None,
              "verify": FakeVerify(verify_verdicts or ["pass"])}
    config = {"retrieve": {"version_filter": "all"}, "analyze": {}, "agent": {"complex_max_evidence": 8,
                                                                               "complex_total_max_tokens": 4000},
              "routing": {"refusal_retry": True, "retry_j6": 0.5}, "verify": {"enabled": True, "action": verify_action}}
    pipeline = Pipeline(blocks=blocks, chunks=None, closers=[], config=config)
    pipeline.versions = lambda: {}
    return pipeline


def test_pipeline_ask_event_order_simple():
    llm = FakeStreamLLM(["경조휴가는 5일입니다 [E1][E5]."])
    pipeline = make_pipeline(llm)

    async def scenario():
        events:list = []

        async def on_event(event):
            events.append(event)

        result = await pipeline.ask("경조휴가 며칠?", mode="simple", on_event=on_event)
        return result, events

    result, events = asyncio.run(scenario())
    types = [event["type"] for event in events]
    assert types[0] == "stage" and types[-1] == "done"
    assert types.index("evidence") < types.index("token")        # 근거 먼저, 답은 뒤
    assert events[-1]["result"] is result and result["answer"] == "경조휴가는 5일입니다 [E1]."
    # 화면 확인 — [E5] 는 흘리는 중에 지워지고, 화면 마지막 답 = 저장된 답
    check = StreamCheck()
    for event in events:
        asyncio.run(check.on_event(event))
    assert check.screen_answer == result["answer"] and check.filter.mismatch == 0
    assert "[E5]" not in "".join(check.parts)


def test_pipeline_ask_without_callback_never_streams():
    llm = FakeStreamLLM(["답 [E1]."])
    pipeline = make_pipeline(llm)
    result = asyncio.run(pipeline.ask("q", mode="simple"))
    assert llm.calls == ["chat"] and result["answer"] == "답 [E1]."


def run_pipeline_piece(pipeline, coroutine_factory):
    result, events, sink = asyncio.run(with_sink(coroutine_factory))
    check = StreamCheck()
    for event in events:
        asyncio.run(check.on_event(event))
    asyncio.run(check.on_event({"type": "done", "result": {"answer": result[0]["answer"] if isinstance(result, tuple)
                                                                     else result["answer"]}}))
    return result, events, check


def test_pipeline_refusal_retry_emits_reset():
    # 첫 답은 거절(붙들어 화면에 안 나감) → 다시 찾아 새 답 → reset("refusal_retry") 뒤 새 답이 화면에 남음
    llm = FakeStreamLLM([REFUSAL_TEXT, "다시 찾은 답 [E2]."])
    pipeline = make_pipeline(llm)

    async def scenario():
        first = await pipeline._generate(GenerateInput(question="q", evidence=EVIDENCE))
        result = {"answer": first.answer, "refused": first.refused, "citations": [], "timings_ms": {"total": 1.0},
                  "counts": {"evidence_tokens": 0}, "degraded": []}
        counts = {"jev": 0, "qwen_small": 0, "qwen_large": 0, "tokens_in_large": 0, "tokens_out_large": 0}
        return await pipeline._retry_refusal(result=result, question="q", history=[], groups=["all"],
                                             query_text="q", evidence=EVIDENCE, counts=counts)

    (result, evidence), events, check = run_pipeline_piece(pipeline, scenario)
    reset_events = [event for event in events if event["type"] == "reset"]
    assert [event["reason"] for event in reset_events] == ["refusal_retry"]
    assert result["answer"] == "다시 찾은 답 [E2]." and result["refusal_retry"]["answered"] is True
    assert check.screen_answer == result["answer"] and check.filter.mismatch == 0
    assert REFUSAL_TEXT not in "".join(check.parts)               # 거절 문장은 화면에 한 번도 안 나감


def test_pipeline_verify_regenerate_emits_reset():
    llm = FakeStreamLLM(["근거 없는 문장. 휴가는 5일 [E1].", "휴가는 5일 [E1]."])
    pipeline = make_pipeline(llm, verify_verdicts=["fail", "pass"], verify_action="regenerate")

    async def scenario():
        first = await pipeline._generate(GenerateInput(question="q", evidence=EVIDENCE))
        result = {"answer": first.answer, "refused": first.refused, "citations": [], "timings_ms": {"total": 1.0}}
        counts = {"jev": 0, "qwen_large": 0, "tokens_in_large": 0, "tokens_out_large": 0}
        return await pipeline._apply_verify(result=result, question="q", history=[], evidence=EVIDENCE,
                                            extra_input=None, counts=counts)

    result, events, check = run_pipeline_piece(pipeline, scenario)
    assert [event["reason"] for event in events if event["type"] == "reset"] == ["verify"]
    assert result["verify"]["regenerated"] is True and result["answer"] == "휴가는 5일 [E1]."
    assert check.screen_answer == result["answer"] and check.filter.mismatch == 0
    assert RESET_DIVIDERS["verify"] in "".join(check.parts)       # 옛 답 뒤 구분선 → 새 답


def test_pipeline_verify_mark_keeps_answer():
    llm = FakeStreamLLM(["근거 없는 문장. 휴가는 5일 [E1]."])
    pipeline = make_pipeline(llm, verify_verdicts=["fail"], verify_action="mark")

    async def scenario():
        first = await pipeline._generate(GenerateInput(question="q", evidence=EVIDENCE))
        result = {"answer": first.answer, "refused": first.refused, "citations": [], "timings_ms": {"total": 1.0}}
        counts = {"jev": 0, "qwen_large": 0, "tokens_in_large": 0, "tokens_out_large": 0}
        return await pipeline._apply_verify(result=result, question="q", history=[], evidence=EVIDENCE,
                                            extra_input=None, counts=counts)

    result, events, check = run_pipeline_piece(pipeline, scenario)
    assert [event for event in events if event["type"] == "reset"] == []
    assert check.screen_answer == result["answer"] and check.filter.mismatch == 0


#======================================================================
# T010 · T017 · T018 — CLI
#======================================================================

def test_cli_stream_enabled_flag_and_config():
    config_empty = {}
    config_off = {"cli": {"stream": False}}
    config_on = {"cli": {"stream": True}}
    # [bong][2026-12-17] 기본 켬으로 바뀜 — 설정에 없으면 켬, [cli] stream = false 면 끔
    assert cli.cli_stream_enabled(config=config_empty, args=argparse.Namespace(stream=None)) is True   # 기본 켬
    assert cli.cli_stream_enabled(config=config_off, args=argparse.Namespace(stream=None)) is False
    assert cli.cli_stream_enabled(config=config_on, args=argparse.Namespace(stream=None)) is True
    assert cli.cli_stream_enabled(config=config_on, args=argparse.Namespace(stream=False)) is False   # --no-stream 우선
    assert cli.cli_stream_enabled(config=config_off, args=argparse.Namespace(stream=True)) is True
    parsed = cli.build_arg_parser().parse_args(["ask", "q", "--no-stream"])
    assert parsed.stream is False


def test_stream_view_pipe_has_no_carriage_return():
    out = io.StringIO()
    view = StreamView(question="q", detail=False, out=out, is_tty=False)

    async def feed():
        await view.on_event({"type": "stage", "name": "retrieve", "status": "end", "info": {"hits": 30}})
        await view.on_event({"type": "evidence", "items": [{"eid": "E1", "doc_name": "규정", "rel": 0.9,
                                                            "chunk_ids": ["d1:0"]}]})
        await view.on_event({"type": "token", "text": "답은 5일", "attempt": 1})
        await view.on_event({"type": "token", "text": "입니다 [E1].", "attempt": 1})
        await view.on_event({"type": "done", "result": {"answer": "답은 5일입니다 [E1]."}, "stream": {}})

    asyncio.run(feed())
    text = out.getvalue()
    assert "\r" not in text and "*답:답은 5일입니다 [E1]." in text and "[E1] 규정" in text
    assert view.timing()["first_char_ms"] is not None and view.timing()["mismatch"] == 0


def test_stream_view_tty_progress_is_cleared():
    out = io.StringIO()
    view = StreamView(question="q", detail=False, out=out, is_tty=True)

    async def feed():
        await view.on_event({"type": "stage", "name": "generate", "status": "start", "info": {}})
        await view.on_event({"type": "token", "text": "답", "attempt": 1})
        await view.on_event({"type": "done", "result": {"answer": "답"}, "stream": {"truncated": True}})

    asyncio.run(feed())
    text = out.getvalue()
    assert "· 답 쓰는 중" in text and "\r\033[K*답:답" in text and "(길이 제한으로 잘림)" in text


class SlowPipeline:
    # 첫 질문은 오래 걸림(취소 대상), 둘째 질문은 바로 답
    def __init__(self):
        self.closed = False

    async def ask(self, question, history=None, mode="auto", on_event=None):
        if question == "느린 질문":
            await asyncio.sleep(30)
        return {"answer": f'답:{question}', "evidence": [], "timings_ms": {"total": 1.0}, "counts": {},
                "degraded": [], "route": "simple"}

    async def aclose(self):
        self.closed = True


def test_chat_cancel_does_not_add_history(monkeypatch, capsys):
    import builtins

    lines = ["느린 질문", "/history", "/quit"]
    pipeline = SlowPipeline()

    def fake_input(prompt=""):
        return lines.pop(0)

    # 질문 작업을 만들면 곧바로 취소 (Ctrl+C 흉내) — 신호 처리기를 거는 함수를 바꿔 끼움
    def fake_install(ask_task):
        asyncio.get_running_loop().call_later(0.05, ask_task.cancel)
        return False

    monkeypatch.setattr(builtins, "input", fake_input)
    monkeypatch.setattr(cli.Pipeline, "from_config", lambda config, recorder: pipeline)
    monkeypatch.setattr(cli, "make_recorder", lambda config, enabled: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(cli, "install_cancel_handler", fake_install)
    args = argparse.Namespace(mode="auto", no_obs=True, detail=False, stream=False)
    exit_code = asyncio.run(cli.run_chat(config={"mongo": {"db": "t"}}, args=args))
    output = capsys.readouterr().out
    assert exit_code == 0 and "(답변 중단)" in output and "*대화 없음" in output and pipeline.closed
