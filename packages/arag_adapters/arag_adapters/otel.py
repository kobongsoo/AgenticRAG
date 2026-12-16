#----------------------------------------------------------------------
# 표준 관측 내보내기 (OpenTelemetry) — AR-005 · 설계서 15장 관측성
# - OtelRecorder : Recorder 포트(start_run · end_run · span · event · close)를 OTel trace · span 으로 내보냄
#     run 1건 = trace 1개(뿌리 span 'arag.<kind>'), 단계 span = 그 아래 자식 span (이름 · stage · 시간 같음)
# - TeeRecorder  : MongoRecorder(원본 기록) + OtelRecorder(추가 사본)를 한꺼번에 부름 => MongoDB 기록은 그대로
# - 내보내기는 BatchSpanProcessor(별도 스레드, 모아서 보냄) + OTLP HTTP → 답변 경로를 막지 않음 (FR-002)
# - 수신기(Jaeger · Collector · Langfuse)가 죽어 있어도 답변은 그대로, 실패는 경고 한 줄 + 실패 카운터 (SC-002)
# - level (설정 [obs].level 과 같은 값)
#     off     = run 뿌리 span 만 (단계 span 없음)
#     summary = + 단계 span, 속성은 숫자 · 짧은 값만 (질문 · 답 · 프롬프트 같은 원문은 넣지 않음 — 개인정보)
#     full    = + 원문 글 (값마다 4KB 로 자름)
# - 설치 : uv pip install opentelemetry-sdk==1.46.1 opentelemetry-exporter-otlp-proto-http==1.46.1
#          (선택 설치 — [obs.otel].enabled = false 면 이 파일을 import 조차 하지 않는다)
# - 출처 : https://opentelemetry.io/docs/languages/python/exporters/
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_adapters.otel import OtelRecorder, TeeRecorder
# otel = OtelRecorder(endpoint="http://localhost:4318/v1/traces", service_name="agentic-rag", level="summary")
# recorder = TeeRecorder(primary=mongo_recorder, otel=otel)
# run_id = recorder.start_run("ask", {"question": "…"})
# with recorder.span("retrieve", stage="retrieve", kind="stage") as span:
#     span.set(output={"hits": 10})
# recorder.end_run(run_id, "ok", {"counts": {"jev": 3}})
# recorder.close()
#--------------------------------------------------------------------------------
import contextvars
import logging
import time
from contextlib import ExitStack, contextmanager

from opentelemetry import trace                                           # pip install opentelemetry-sdk
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode

from .obs import make_time_id


__all__ = ["OtelRecorder", "TeeRecorder", "OtelSpan", "TeeSpan", "make_otel_recorder"]   # 내보낼 이름
#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
ATTR_PREFIX = "arag."           # 우리 속성 이름 앞에 붙이는 접두 (arag.run_id, arag.counts.jev …)
MAX_ATTR_CHARS = 4096           # 속성 값 하나의 최대 글자 수 — 넘으면 잘라서 보냄 (spec Edge Case '값 4KB')
SUMMARY_MAX_STR_CHARS = 200     # summary 에서 넣는 문자열 최대 길이 — 이보다 긴 글은 원문으로 보고 뺌
OTEL_QUEUE_MAX = 16384         # 내보내기 대기 span 상한 (넘치면 버림 — 답변을 막지 않으려고, obs.py queue_max 와 같은 생각)
EXPORT_TIMEOUT_SEC = 3          # OTLP 요청 하나의 제한 시간(초) — 수신기가 죽어 있을 때 닫기가 오래 걸리지 않게

# 원문(사람이 쓴 글 · 모델이 쓴 글)이 들어가는 키 — level='full' 일 때만 내보냄 (FR-003, 개인정보)
RAW_TEXT_KEYS = {"question", "query", "answer", "prompt", "response", "thinking", "messages", "text", "texts",
                 "queries", "sentences", "notes", "history", "reasoning", "evidence", "citations", "error_text"}

# 지금 run 의 OTel 뿌리 span · 지금 단계 span (async 작업마다 따로 보이는 변수 — obs.py 와 같은 방식)
g_OTEL_RUN = contextvars.ContextVar("arag_otel_run", default=None)     # {"span": 뿌리 span, "run_id": …}
g_OTEL_SPAN = contextvars.ContextVar("arag_otel_span", default=None)   # 지금 열려 있는 단계 span (부모 찾기용)


#######################################################################################################
# 실패를 세는 내보내기 감싸개 — 실패해도 예외를 밖으로 내지 않고 경고 한 줄만
#######################################################################################################
class CountingExporter(SpanExporter):

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : inner = 실제 내보내기 (OTLPSpanExporter 또는 시험용 InMemorySpanExporter)
    #------------------------------------------------------------------
    def __init__(self, inner:SpanExporter):
        self.inner = inner
        self.exported = 0           # 보낸 span 수
        self.failed = 0             # 못 보낸 span 수 (실패 카운터 — spec Key Entity OtelExporter)
        self.warned = False         # 경고를 이미 한 번 찍었는지 (수신기가 죽으면 계속 실패하므로 한 번만)
        self.last_failed = False    # 마지막 보내기가 실패였는지
        self.give_up = False        # 닫는 중 + 수신기가 죽어 있으면 남은 것은 바로 버림 (프로그램 종료가 늦어지지 않게)

    #------------------------------------------------------------------
    # span 묶음 보내기 => 실패해도 SpanExportResult.FAILURE 만 돌려줌 (예외 삼킴)
    # -in : spans = ReadableSpan 목록
    # -out: SpanExportResult
    #------------------------------------------------------------------
    def export(self, spans):
        if self.give_up:
            self.failed += len(spans)
            return SpanExportResult.FAILURE
        try:
            result = self.inner.export(spans)
        except Exception as e:
            print(f'[error]CountingExporter.export=>{type(e).__name__}: {e}'[:300])
            result = SpanExportResult.FAILURE

        if result == SpanExportResult.SUCCESS:
            self.exported += len(spans)
            self.last_failed = False
        else:
            self.failed += len(spans)
            self.last_failed = True
            if not self.warned:
                # 경고는 한 줄만 — 답변은 계속 나간다 (spec US1-2)
                print(f'[warn]OTel 내보내기 실패 — 수신기 주소를 확인하세요 (답변에는 영향 없음, 실패 {self.failed}건)')
                self.warned = True
        return result

    #------------------------------------------------------------------
    # 닫기 · 밀어내기 => 안쪽에 그대로 넘김
    #------------------------------------------------------------------
    def shutdown(self):
        try:
            self.inner.shutdown()
        except Exception as e:
            print(f'[error]CountingExporter.shutdown=>{e}')

    def force_flush(self, timeout_millis:int=30000)->bool:
        try:
            return self.inner.force_flush(timeout_millis)
        except Exception:
            return False


#----------------------------------------------------------------------
# 속성 값 하나를 OTel 이 받는 모양으로 => str · int · float · bool 만, 긴 글은 4KB 로 자름
# -in : value = 'abc' | 3 | 0.5 | True | None | [1, 2]
# -out: (ok:bool, value) — ok=False 면 넣지 않음
#----------------------------------------------------------------------
def _to_attr_value(value):
    # 1) bool 은 int 보다 먼저 (파이썬에서 bool 은 int 의 하위 형)
    if isinstance(value, bool):
        return True, value
    if isinstance(value, (int, float)):
        return True, value
    # 2) 문자열은 4KB 로 자름
    if isinstance(value, str):
        if len(value) > MAX_ATTR_CHARS:
            return True, value[:MAX_ATTR_CHARS]
        return True, value
    # 3) None 은 넣지 않음 (OTel 은 None 속성을 못 받음)
    return False, None


#----------------------------------------------------------------------
# set(**fields) · run 값을 OTel 속성 dict 로 펼치기
# => dict 는 한 단계만 펼침 ('counts': {'jev': 3} → 'arag.counts.jev': 3)
# => 목록은 개수만 ('hits': [...] → 'arag.hits.count': 10), full 이면 짧은 글 목록은 그대로도 넣음
# => summary 에서는 RAW_TEXT_KEYS 와 200자 넘는 글을 뺌 (원문 보호)
# -in : fields = {"output": {"chunks": 11}, "service_ms": 12.3}
# -in : level = 'summary' | 'full' | 'off'
# -out: attributes:dict = {"arag.output.chunks": 11, "arag.service_ms": 12.3}
#----------------------------------------------------------------------
def flatten_attributes(fields:dict, level:str)->dict:
    attributes:dict = {}
    include_raw = level == "full"       # 원문은 full 일 때만

    for key, value in fields.items():
        if key.startswith("_"):         # 내부 값(_t0 등)은 내보내지 않음
            continue
        _put_attribute(attributes=attributes, name=key, value=value, include_raw=include_raw, depth=0)
    return attributes


#----------------------------------------------------------------------
# 속성 하나 넣기 (flatten_attributes 의 안쪽 — dict 는 한 단계만 따라 들어감)
# -in : attributes = 채울 dict, name = 'counts.jev', value, include_raw = 원문 넣을지, depth = 몇 단계 안인지
#----------------------------------------------------------------------
def _put_attribute(attributes:dict, name:str, value, include_raw:bool, depth:int):
    last_key = name.split(".")[-1]
    is_raw_key = last_key in RAW_TEXT_KEYS

    # 1) 원문 키 — summary 면 빼고, 목록이면 개수만 남김
    if is_raw_key and not include_raw:
        if isinstance(value, (list, tuple)):
            attributes[f'{ATTR_PREFIX}{name}.count'] = len(value)
        return

    # 2) dict — 한 단계만 펼침 (그 아래는 버림: 속성이 너무 많아지지 않게)
    if isinstance(value, dict):
        if depth >= 1:
            return
        for inner_key, inner_value in value.items():
            _put_attribute(attributes=attributes, name=f'{name}.{inner_key}', value=inner_value,
                           include_raw=include_raw, depth=depth + 1)
        return

    # 3) 목록 — 개수, (full 이고 모두 짧은 스칼라면 내용도)
    if isinstance(value, (list, tuple)):
        attributes[f'{ATTR_PREFIX}{name}.count'] = len(value)
        all_scalar = True
        for element in value:
            if not isinstance(element, (str, int, float, bool)):
                all_scalar = False
                break
        if include_raw and all_scalar and len(value) > 0:
            text = ", ".join(str(element) for element in value)      # 목록을 글 한 줄로 (형이 섞여도 되게)
            attributes[f'{ATTR_PREFIX}{name}'] = text[:MAX_ATTR_CHARS]
        return

    # 4) 스칼라 — summary 에서 긴 글은 원문으로 보고 뺌
    ok, attr_value = _to_attr_value(value)
    if not ok:
        return
    is_long_text = isinstance(attr_value, str) and len(attr_value) > SUMMARY_MAX_STR_CHARS
    if is_long_text and not include_raw:
        return
    attributes[f'{ATTR_PREFIX}{name}'] = attr_value


#######################################################################################################
# OTel span 손잡이 — with 문 안에서 값을 적는다 (MongoSpan.set 과 같은 모양)
#######################################################################################################
class OtelSpan:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : span = OTel span (없으면 None — 기록 안 할 때)
    # -in : level = 'summary' | 'full'
    #------------------------------------------------------------------
    def __init__(self, span, level:str):
        self.span = span
        self.level = level

    #------------------------------------------------------------------
    # 값 적기 => 속성으로 펼쳐 span 에 넣고, status='error' 면 span 상태도 오류로
    # -in : fields = {"output": {"chunks": 11}, "status": "error", "error": "…"}
    #------------------------------------------------------------------
    def set(self, **fields):
        if self.span is None:
            return
        try:
            attributes = flatten_attributes(fields=fields, level=self.level)
            self.span.set_attributes(attributes)
            if fields.get("status") == "error":
                error_text = str(fields.get("error") or "error")[:500]
                self.span.set_status(Status(StatusCode.ERROR, error_text))
        except Exception as e:
            print(f'[error]OtelSpan.set=>{e}')     # 기록 실패가 본 작업 실패가 되지 않게


#######################################################################################################
# OTel 기록기 — Recorder 포트 구현 (MongoRecorder 와 같은 메서드)
#######################################################################################################
class OtelRecorder:

    #------------------------------------------------------------------
    # 클래스 초기화 => TracerProvider + BatchSpanProcessor(OTLP HTTP) 를 만든다
    # -in : endpoint = 'http://localhost:4318/v1/traces' (exporter 를 주면 안 씀)
    # -option : service_name = 수신기 화면에 보일 서비스 이름 (default='agentic-rag')
    # -option : headers = OTLP 요청 머리글 (Langfuse 면 {"Authorization": "Basic …"}) (default={})
    # -option : level = 'off' | 'summary' | 'full' (default='summary')
    # -option : exporter = 시험용 내보내기 (InMemorySpanExporter 등). 주면 endpoint 대신 씀
    # -option : batch = False 면 SimpleSpanProcessor (시험에서 바로 보이게) (default=True)
    #------------------------------------------------------------------
    def __init__(self, endpoint:str="", service_name:str="agentic-rag", headers:dict|None=None,
                 level:str="summary", exporter=None, batch:bool=True):
        assert level in ["off", "summary", "full"], f'level is wrong:{level}'
        assert endpoint or exporter is not None, f'endpoint is empty'

        self.endpoint = endpoint
        self.service_name = service_name
        self.level = level

        # 1) 실제 내보내기 — 주어지지 않으면 OTLP HTTP (폐쇄망: 주소는 설정에서만, 기본 외부 주소 없음)
        if exporter is None:
            # 수신기가 죽으면 라이브러리가 재시도마다 'Transient error …' 경고를 여러 줄 찍음
            # => ERROR 이상만 보이게 하고, 실패 알림은 CountingExporter 의 경고 한 줄로 (spec US1-2)
            logging.getLogger("opentelemetry.exporter.otlp.proto.http").setLevel(logging.ERROR)
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter   # pip install opentelemetry-exporter-otlp-proto-http
            exporter = OTLPSpanExporter(endpoint=endpoint, headers=dict(headers or {}), timeout=EXPORT_TIMEOUT_SEC)
        self.exporter = CountingExporter(inner=exporter)

        # 2) 공급자 — 전역(trace.set_tracer_provider)에 걸지 않고 이 기록기만 씀 (다른 라이브러리 계측과 섞이지 않게)
        resource = Resource.create({"service.name": service_name})
        self.provider = TracerProvider(resource=resource)
        if batch:
            # 배치 : 별도 스레드가 모아서 보냄 → 답변 경로는 큐에 넣기만 (FR-002)
            # max_queue_size : 보내기 전 쌓아 둘 span 상한 (기본 2048 — 평가처럼 몰아서 돌면 넘쳐 버려짐, 질문당 span 20여 개)
            processor = BatchSpanProcessor(self.exporter, max_queue_size=OTEL_QUEUE_MAX, schedule_delay_millis=1000,
                                           max_export_batch_size=512, export_timeout_millis=EXPORT_TIMEOUT_SEC * 1000)
        else:
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor
            processor = SimpleSpanProcessor(self.exporter)
        self.provider.add_span_processor(processor)
        self.tracer = self.provider.get_tracer("arag")

    #------------------------------------------------------------------
    # run 시작 => 뿌리 span 'arag.<kind>' 을 열고 지금 run 으로 표시
    # -in : kind = 'ask' | 'eval' | 'index', fields = {"question": …}
    # -option : run_id = MongoRecorder 가 만든 run id (없으면 여기서 만듦) — arag.run_id 로 넣어 MongoDB 와 교차 조회
    # -out: run_id:str
    #------------------------------------------------------------------
    def start_run(self, kind:str, fields:dict, run_id:str="")->str:
        if run_id == "":
            prefix = "j" if kind == "index" else "r"
            run_id = make_time_id(prefix)
        try:
            # context=None 대신 빈 Context — 바깥(다른 run) span 에 붙지 않고 새 trace 로 시작
            from opentelemetry.context import Context
            root_span = self.tracer.start_span(f'arag.{kind}', context=Context(), kind=trace.SpanKind.SERVER)
            root_span.set_attribute(f'{ATTR_PREFIX}run_id', run_id)
            root_span.set_attribute(f'{ATTR_PREFIX}kind', kind)
            root_span.set_attributes(flatten_attributes(fields=fields, level=self.level))
            g_OTEL_RUN.set({"span": root_span, "run_id": run_id})
            g_OTEL_SPAN.set(None)
        except Exception as e:
            print(f'[error]OtelRecorder.start_run=>{e}')
        return run_id

    #------------------------------------------------------------------
    # run 끝 => 결과 값(시간 · 호출 수 · 상태)을 속성으로 넣고 뿌리 span 닫기
    # -in : run_id, status = 'ok' | 'error' | 'timeout', fields = 더 넣을 값
    #------------------------------------------------------------------
    def end_run(self, run_id:str, status:str, fields:dict):
        run = g_OTEL_RUN.get()
        if run is None or run["run_id"] != run_id:
            return
        try:
            root_span = run["span"]
            root_span.set_attributes(flatten_attributes(fields=fields, level=self.level))
            root_span.set_attribute(f'{ATTR_PREFIX}status', status)
            if status != "ok":
                root_span.set_status(Status(StatusCode.ERROR, status))
            root_span.end()
        except Exception as e:
            print(f'[error]OtelRecorder.end_run=>{e}')
        g_OTEL_RUN.set(None)
        g_OTEL_SPAN.set(None)

    #------------------------------------------------------------------
    # span 하나 — with 문 (바깥 span 이 부모, 없으면 run 뿌리 span 이 부모)
    # -in : name = 'retrieve', stage = 'retrieve', kind = 'stage' | 'model'
    # -out: OtelSpan
    # => run 밖이거나 level='off' 면 빈 손잡이만 준다 (obs.py 와 같은 규칙)
    #------------------------------------------------------------------
    @contextmanager
    def span(self, name:str, *, stage:str="", kind:str="stage"):
        run = g_OTEL_RUN.get()
        should_record = run is not None and self.level != "off"
        if not should_record:
            yield OtelSpan(span=None, level=self.level)
            return

        # 1) 부모 정하기 — 열려 있는 단계 span, 없으면 뿌리 span
        parent_span = g_OTEL_SPAN.get()
        if parent_span is None:
            parent_span = run["span"]
        parent_context = trace.set_span_in_context(parent_span)

        # 2) span 열기 — 모델 호출은 CLIENT, 단계는 INTERNAL
        span_kind = trace.SpanKind.CLIENT if kind == "model" else trace.SpanKind.INTERNAL
        otel_span = self.tracer.start_span(name, context=parent_context, kind=span_kind)
        otel_span.set_attribute(f'{ATTR_PREFIX}stage', stage)
        otel_span.set_attribute(f'{ATTR_PREFIX}span_kind', kind)
        otel_span.set_attribute(f'{ATTR_PREFIX}run_id', run["run_id"])

        token = g_OTEL_SPAN.set(otel_span)
        handle = OtelSpan(span=otel_span, level=self.level)
        try:
            yield handle
        except Exception as e:
            otel_span.set_status(Status(StatusCode.ERROR, f'{type(e).__name__}: {e}'[:500]))
            raise
        finally:
            g_OTEL_SPAN.reset(token)
            otel_span.end()

    #------------------------------------------------------------------
    # 자유 형식 기록 (index_events 등) => OTel 에는 지금 span 의 이벤트로 한 줄 (원문 없이)
    # -in : collection = 'index_events', doc = {…}
    #------------------------------------------------------------------
    def event(self, collection:str, doc:dict):
        current_span = g_OTEL_SPAN.get()
        if current_span is None:
            run = g_OTEL_RUN.get()
            if run is None:
                return
            current_span = run["span"]
        try:
            current_span.add_event(collection, attributes=flatten_attributes(fields=doc, level=self.level))
        except Exception as e:
            print(f'[error]OtelRecorder.event=>{e}')

    #------------------------------------------------------------------
    # 닫기 => 남은 span 을 밀어내고 끝냄
    # => 마지막 보내기가 실패였으면(수신기 죽음) 남은 것은 다시 시도하지 않고 버림 — 종료가 몇 초씩 늦어지지 않게
    #------------------------------------------------------------------
    def close(self):
        try:
            if self.exporter.last_failed:
                self.exporter.give_up = True
                print(f'[warn]OTel 수신기에 못 보낸 span {self.exporter.failed}건 이상을 버리고 닫음')
            self.provider.shutdown()
        except Exception as e:
            print(f'[error]OtelRecorder.close=>{e}')


#######################################################################################################
# 두 기록기 손잡이를 함께 쓰는 span 손잡이
#######################################################################################################
class TeeSpan:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : handles = [MongoSpan, OtelSpan]
    #------------------------------------------------------------------
    def __init__(self, handles:list):
        self.handles = handles

    #------------------------------------------------------------------
    # 값 적기 => 손잡이마다 같은 값을 넣음
    #------------------------------------------------------------------
    def set(self, **fields):
        for handle in self.handles:
            handle.set(**fields)


#######################################################################################################
# Mongo + OTel 기록기 — 원본(primary)은 그대로, OTel 은 추가 사본
#######################################################################################################
class TeeRecorder:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : primary = MongoRecorder (또는 NoopRecorder) — run_id 를 정하는 쪽
    # -in : otel = OtelRecorder
    #------------------------------------------------------------------
    def __init__(self, primary, otel:OtelRecorder):
        assert otel is not None, f'otel is empty'
        self.primary = primary
        self.otel = otel

    #------------------------------------------------------------------
    # run 시작 => 원본 run_id 를 OTel 에도 같은 값으로 (arag.run_id 교차 조회)
    # -out: run_id:str
    #------------------------------------------------------------------
    def start_run(self, kind:str, fields:dict)->str:
        run_id = self.primary.start_run(kind, fields)
        run_id = self.otel.start_run(kind, fields, run_id=run_id)    # 원본이 '' (Noop) 면 OTel 이 만든 id
        return run_id

    #------------------------------------------------------------------
    # run 끝 => 둘 다
    #------------------------------------------------------------------
    def end_run(self, run_id:str, status:str, fields:dict):
        self.primary.end_run(run_id, status, fields)
        self.otel.end_run(run_id, status, fields)

    #------------------------------------------------------------------
    # span => 두 with 문을 함께 열고 손잡이 둘을 묶어 줌
    # -out: TeeSpan
    #------------------------------------------------------------------
    @contextmanager
    def span(self, name:str, *, stage:str="", kind:str="stage"):
        # ExitStack : with 문 두 개를 한 번에 열고, 안에서 예외가 나면 둘 다 예외를 보게 함
        with ExitStack() as stack:
            primary_handle = stack.enter_context(self.primary.span(name, stage=stage, kind=kind))
            otel_handle = stack.enter_context(self.otel.span(name, stage=stage, kind=kind))
            yield TeeSpan(handles=[primary_handle, otel_handle])

    #------------------------------------------------------------------
    # 자유 형식 기록 => 둘 다
    #------------------------------------------------------------------
    def event(self, collection:str, doc:dict):
        self.primary.event(collection, doc)
        self.otel.event(collection, doc)

    #------------------------------------------------------------------
    # 닫기 => OTel 먼저 밀어내고 원본 닫기
    #------------------------------------------------------------------
    def close(self):
        self.otel.close()
        self.primary.close()


#----------------------------------------------------------------------
# 설정 [obs.otel] 로 OtelRecorder 만들기
# -in : otel_config = {"enabled": true, "endpoint": "http://localhost:4318/v1/traces", "service_name": …, "headers": {}}
# -in : level = [obs].level
# -out: OtelRecorder
#----------------------------------------------------------------------
def make_otel_recorder(otel_config:dict, level:str)->OtelRecorder:
    endpoint = otel_config.get("endpoint", "")
    assert endpoint, f'[obs.otel].endpoint is empty'     # 폐쇄망 — 기본 외부 주소를 두지 않으므로 꼭 적어야 함
    start_time = time.time()
    recorder = OtelRecorder(endpoint=endpoint, service_name=otel_config.get("service_name", "agentic-rag"),
                            headers=otel_config.get("headers", {}), level=level)
    elapsed_time = "{:.2f}".format(time.time() - start_time)
    print(f'*OTel 내보내기 켬:{endpoint} (서비스 {recorder.service_name}, level {level}, 준비 {elapsed_time}초)')
    return recorder
