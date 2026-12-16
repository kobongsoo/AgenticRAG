#----------------------------------------------------------------------
# AR-005 OTel 내보내기 단위 시험 — 서버 · DB · 수신기 없이 돈다 (InMemorySpanExporter)
# - 대상 : arag_adapters.otel 의 OtelRecorder · TeeRecorder, arag_app.pipeline.attach_otel
# - 근거 : specs/AR-005-otel-ragas-export/spec.md US1 · FR-001~004, tasks T004 · T007
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_otel_recorder.py -q
# - opentelemetry 가 없는 환경에서는 건너뜀 (선택 설치)
#----------------------------------------------------------------------
import os
import subprocess
import sys
import time

import pytest

pytest.importorskip("opentelemetry.sdk")     # 선택 설치 — 없으면 이 파일 전체를 건너뜀

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter   # noqa: E402

from arag_adapters.obs import MongoRecorder                       # noqa: E402
from arag_adapters.otel import (MAX_ATTR_CHARS, OtelRecorder, TeeRecorder,   # noqa: E402
                                flatten_attributes)
from arag_app.pipeline import attach_otel                         # noqa: E402

AGENTIC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 저장소 루트


#######################################################################################################
# MongoDB 대신 메모리에 모으는 가짜 쓰기 작업자 (MongoRecorder 는 writer.put · close 만 씀)
#######################################################################################################
class FakeWriter:
    def __init__(self):
        self.items:list = []            # (컬렉션, 문서) 목록

    def put(self, collection:str, doc:dict):
        self.items.append((collection, doc))

    def close(self):
        return None

    def docs(self, collection:str)->list:
        return [doc for name, doc in self.items if name == collection]   # 이 컬렉션 문서만


#----------------------------------------------------------------------
# 시험용 Tee 기록기 만들기 => (tee, mongo 쪽 writer, OTel 메모리 내보내기)
#----------------------------------------------------------------------
def make_tee(level:str="summary"):
    writer = FakeWriter()
    primary = MongoRecorder(writer=writer, level=level)
    memory_exporter = InMemorySpanExporter()
    otel = OtelRecorder(exporter=memory_exporter, level=level, batch=False)   # batch=False : 끝나면 바로 메모리에
    tee = TeeRecorder(primary=primary, otel=otel)
    return tee, writer, memory_exporter


#----------------------------------------------------------------------
# 질문 하나를 흉내 냄 — retrieve(안에 embed) · generate 단계
#----------------------------------------------------------------------
def fake_ask(recorder, question:str="부장 출장 숙박비 한도는?", answer:str="1박 10만 원입니다."):
    run_id = recorder.start_run("ask", {"question": question, "mode": "simple", "route": "simple"})
    with recorder.span("retrieve", stage="retrieve", kind="stage") as span:
        with recorder.span("embed.query", stage="retrieve", kind="model") as inner:
            inner.set(service_ms=12.5, target={"service": "embed", "model": "bge-m3-ko"})
        span.set(output={"hits": 10, "queries": ["출장 숙박비"]})
    with recorder.span("generate", stage="generate", kind="stage") as span:
        span.set(tokens_in=1200, tokens_out=80, output={"answer_chars": len(answer), "refused": False})
    recorder.end_run(run_id, "ok", {"answer": answer, "refused": False,
                                    "counts": {"jev": 3, "qwen_large": 1}, "timings_ms": {"retrieve": 120.0}})
    return run_id


#----------------------------------------------------------------------
# run 1개 = trace 1개, 단계 span 은 같은 이름 · 같은 수, 부모 관계도 같음 (US1-1 · T004)
#----------------------------------------------------------------------
def test_run_is_one_trace_with_child_spans():
    tee, writer, memory_exporter = make_tee()
    run_id = fake_ask(tee)
    tee.otel.provider.force_flush()

    finished = memory_exporter.get_finished_spans()
    trace_ids = {span.context.trace_id for span in finished}
    assert len(trace_ids) == 1                                    # trace 1개

    by_name = {span.name: span for span in finished}
    assert set(by_name) == {"arag.ask", "retrieve", "embed.query", "generate"}
    root = by_name["arag.ask"]
    assert root.parent is None                                    # 뿌리
    assert by_name["retrieve"].parent.span_id == root.context.span_id
    assert by_name["generate"].parent.span_id == root.context.span_id
    assert by_name["embed.query"].parent.span_id == by_name["retrieve"].context.span_id   # 안쪽 span

    # MongoDB spans 수 = OTel 자식 span 수, 이름도 같음
    mongo_spans = writer.docs("spans")
    assert len(mongo_spans) == len(finished) - 1
    assert {doc["name"] for doc in mongo_spans} == {"retrieve", "embed.query", "generate"}

    # arag.run_id 로 MongoDB runs 의 같은 실행을 찾을 수 있음 (US1-4)
    assert root.attributes["arag.run_id"] == run_id
    assert writer.docs("runs")[0]["_id"] == run_id
    for span in finished:
        assert span.attributes["arag.run_id"] == run_id

    # 호출 수 · 시간 · 모델 이름 (FR-003)
    assert root.attributes["arag.counts.jev"] == 3
    assert root.attributes["arag.counts.qwen_large"] == 1
    assert root.attributes["arag.status"] == "ok"
    assert by_name["embed.query"].attributes["arag.target.model"] == "bge-m3-ko"
    assert by_name["generate"].attributes["arag.tokens_in"] == 1200
    assert by_name["retrieve"].attributes["arag.stage"] == "retrieve"


#----------------------------------------------------------------------
# summary 에서는 질문 · 답 원문이 속성에 들어가지 않음, full 이면 들어감 (US1-3)
#----------------------------------------------------------------------
def test_summary_level_hides_raw_text():
    tee, _, memory_exporter = make_tee(level="summary")
    fake_ask(tee, question="비밀 질문", answer="비밀 답")
    all_values:list = []
    for span in memory_exporter.get_finished_spans():
        all_values.extend(str(value) for value in span.attributes.values())
    assert not any("비밀" in value for value in all_values)
    root = [span for span in memory_exporter.get_finished_spans() if span.name == "arag.ask"][0]
    assert "arag.question" not in root.attributes
    retrieve = [span for span in memory_exporter.get_finished_spans() if span.name == "retrieve"][0]
    assert retrieve.attributes["arag.output.queries.count"] == 1      # 원문 목록은 개수만

    tee_full, _, exporter_full = make_tee(level="full")
    fake_ask(tee_full, question="비밀 질문", answer="비밀 답")
    root_full = [span for span in exporter_full.get_finished_spans() if span.name == "arag.ask"][0]
    assert root_full.attributes["arag.question"] == "비밀 질문"
    assert root_full.attributes["arag.answer"] == "비밀 답"


#----------------------------------------------------------------------
# level=off 면 run 뿌리 span 만 (spec Edge Case)
#----------------------------------------------------------------------
def test_level_off_exports_root_only():
    tee, _, memory_exporter = make_tee(level="off")
    fake_ask(tee)
    names = [span.name for span in memory_exporter.get_finished_spans()]
    assert names == ["arag.ask"]


#----------------------------------------------------------------------
# 값 4KB 넘으면 잘라서 보냄, None · 깊은 dict 는 뺌
#----------------------------------------------------------------------
def test_attribute_truncation_and_flatten():
    long_text = "가" * (MAX_ATTR_CHARS + 500)
    attributes = flatten_attributes({"prompt": long_text, "status": None, "output": {"a": {"deep": 1}, "n": 2}},
                                    level="full")
    assert len(attributes["arag.prompt"]) == MAX_ATTR_CHARS
    assert "arag.status" not in attributes
    assert attributes["arag.output.n"] == 2
    assert not any(key.startswith("arag.output.a") for key in attributes)

    summary_attributes = flatten_attributes({"prompt": long_text, "note": "x" * 300, "service_ms": 3.0}, level="summary")
    assert "arag.prompt" not in summary_attributes        # 원문 키
    assert "arag.note" not in summary_attributes          # 200자 넘는 글
    assert summary_attributes["arag.service_ms"] == 3.0


#----------------------------------------------------------------------
# span 안에서 예외가 나면 Mongo · OTel 양쪽 모두 오류로 남고, 예외는 그대로 올라감
#----------------------------------------------------------------------
def test_span_error_marks_both():
    from opentelemetry.trace import StatusCode
    tee, writer, memory_exporter = make_tee()
    run_id = tee.start_run("ask", {"question": "q"})
    with pytest.raises(RuntimeError):
        with tee.span("generate", stage="generate"):
            raise RuntimeError("서버 끊김")
    tee.end_run(run_id, "error", {})

    generate = [span for span in memory_exporter.get_finished_spans() if span.name == "generate"][0]
    assert generate.status.status_code == StatusCode.ERROR
    assert writer.docs("spans")[0]["status"] == "error"


#----------------------------------------------------------------------
# 수신기가 죽어 있어도 질문 처리는 지연 없이 끝나고, 실패는 카운터로만 (US1-2 · SC-002 · T007)
#----------------------------------------------------------------------
def test_dead_receiver_does_not_block():
    writer = FakeWriter()
    primary = MongoRecorder(writer=writer, level="summary")
    # 9번 포트(discard) — 받는 프로그램이 없어 연결이 바로 거부됨
    otel = OtelRecorder(endpoint="http://127.0.0.1:9/v1/traces", level="summary")
    tee = TeeRecorder(primary=primary, otel=otel)

    start_time = time.perf_counter()
    for _ in range(20):
        fake_ask(tee)
    ask_seconds = time.perf_counter() - start_time
    assert ask_seconds < 0.5                                       # 내보내기는 별도 스레드 — 질문 경로는 큐에 넣기만

    close_start = time.perf_counter()
    tee.close()
    close_seconds = time.perf_counter() - close_start
    assert close_seconds < 15                                      # 닫기도 제한 시간 안에 포기
    assert otel.exporter.failed > 0                                # 실패는 카운터로
    assert len(writer.docs("runs")) == 20                          # MongoDB 기록은 그대로


#----------------------------------------------------------------------
# attach_otel — 꺼져 있으면 기록기 그대로 + opentelemetry 를 import 하지 않음, 켜면 TeeRecorder
#----------------------------------------------------------------------
def test_attach_otel_disabled_does_not_import():
    code = (
        "import sys\n"
        "from arag_app.pipeline import attach_otel\n"
        "from arag_core.recorder import NOOP_RECORDER\n"
        "recorder = attach_otel({'obs': {'otel': {'enabled': False}}}, NOOP_RECORDER)\n"
        "assert recorder is NOOP_RECORDER\n"
        "recorder = attach_otel({'obs': {}}, NOOP_RECORDER)\n"          # [obs.otel] 절이 없어도 (설정 파일 미반영 환경)
        "assert recorder is NOOP_RECORDER\n"
        "print('loaded' if any(name.startswith('opentelemetry') for name in sys.modules) else 'clean')\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=AGENTIC_ROOT)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().endswith("clean")


def test_attach_otel_enabled_wraps():
    from arag_core.recorder import NOOP_RECORDER
    config = {"obs": {"level": "summary", "otel": {"enabled": True, "endpoint": "http://127.0.0.1:9/v1/traces"}}}
    recorder = attach_otel(config, NOOP_RECORDER)
    assert isinstance(recorder, TeeRecorder)
    run_id = recorder.start_run("ask", {"question": "q"})
    assert run_id.startswith("r_")                                 # 원본이 Noop('') 이면 OTel 이 id 를 만듦
    recorder.end_run(run_id, "ok", {})
    recorder.otel.exporter.inner = InMemorySpanExporter()          # 닫을 때 죽은 주소로 보내지 않게
    recorder.close()
