#----------------------------------------------------------------------
# 실행 기록 (관측성) — Recorder 포트 구현 MongoRecorder + 비동기 쓰기 ObsWriter (설계서 15장)
# - 저장 : MongoDB 별도 DB agentic_rag_obs (서비스 DB 와 나눔, 15.3)
#     runs        질문 1건      | index_jobs   색인 1회
#     spans       단계 · 호출 1건 (run_id 로 묶임)
#     stage_metrics 시계열 (통계용, span 에서 같이 씀)
#     index_events 문서 1건 색인 결과
# - 쓰기 방식 (15.5) — 답변을 느리게 하지 않는다
#     1) 요청 처리 중에는 메모리 큐에 넣기만 한다
#     2) 별도 스레드가 1초마다 또는 200건마다 insert_many(ordered=False)
#     3) MongoDB 가 안 되면 logs/obs-YYYYMMDD.jsonl 에 줄 단위로 쓰고, 나중에 replay_spool() 로 넣는다
#     4) 기록 실패가 본 작업 실패가 되지 않는다 (예외를 삼키고 dropped 카운터만 올림)
# - run · span 은 contextvars 로 따라간다 → async 작업이 섞여도 자기 run 에 붙는다
# - 설치 : pip install pymongo
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# writer = ObsWriter(uri="mongodb://127.0.0.1:27017/?directConnection=true", db="agentic_rag_obs", spool_dir="logs")
# ensure_obs_schema(writer.db)
# recorder = MongoRecorder(writer=writer, level="summary")
# run_id = recorder.start_run("index", {"roots": ["dataset/doc"]})
# with recorder.span("parse", stage="index", kind="stage") as span:
#     span.set(output={"chunks": 11})
# recorder.end_run(run_id, "ok", {"ok": 27})
# recorder.close()
#--------------------------------------------------------------------------------
import contextvars
import json
import os
import queue
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from pymongo import MongoClient, ASCENDING, DESCENDING   # pip install pymongo


__all__ = ["ObsWriter", "MongoRecorder", "MongoSpan", "ensure_obs_schema", "replay_spool", "make_time_id"]   # 내보낼 이름
#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# run 종류 → 저장할 컬렉션 (질문은 runs, 색인은 index_jobs — 15.3)
# [bong][2026-12-16] AR-007 MCP 서버 호출(mcp)도 질문처럼 runs 에 남김 (tool 이름은 run 필드로)
RUN_COLLECTION_BY_KIND = {"ask": "runs", "eval": "runs", "index": "index_jobs", "mcp": "runs"}

# 지금 실행 중인 run · span (async 작업마다 따로 보이는 변수)
g_CURRENT_RUN = contextvars.ContextVar("arag_current_run", default=None)    # 지금 run 의 dict
g_CURRENT_SPAN = contextvars.ContextVar("arag_current_span", default=None)  # 지금 span 의 id (부모 찾기용)

SPOOL_MARK_DATETIME = "$date"   # JSONL 예비 파일에서 datetime 을 표시하는 키 (다시 넣을 때 되살림)


#----------------------------------------------------------------------
# 시간순으로 정렬되는 id 만들기 => 'r_20261201_0001a2b3c4d5…'
# -in : prefix = 'r' | 's' | 'j'
# -out: id:str
#----------------------------------------------------------------------
def make_time_id(prefix:str)->str:
    now = datetime.now(timezone.utc)
    time_part = now.strftime("%Y%m%d_%H%M%S")       # 앞부분이 시각이라 문자열 정렬 = 시간순
    random_part = uuid.uuid4().hex[:12]             # 같은 초에 여러 개여도 겹치지 않게
    return f'{prefix}_{time_part}_{random_part}'


#----------------------------------------------------------------------
# 기록 DB 의 컬렉션 · 인덱스 · TTL 만들기 (설계서 15.3 · 15.6) — 있으면 그대로
# -in : db = pymongo Database (agentic_rag_obs)
# -option : retention_days = runs · spans 보존 일수 (default=180)
# -option : metrics_retention_days = stage_metrics 보존 일수 (default=400)
# -out: 없음
#----------------------------------------------------------------------
def ensure_obs_schema(db, retention_days:int=180, metrics_retention_days:int=400):
    existing_names = db.list_collection_names()

    # 1) stage_metrics 는 시계열 컬렉션 (만들 때만 정할 수 있음)
    if "stage_metrics" not in existing_names:
        db.create_collection(
            "stage_metrics",
            timeseries={"timeField": "ts", "metaField": "m", "granularity": "minutes"},
            expireAfterSeconds=metrics_retention_days * 86400,
        )

    retention_sec = retention_days * 86400

    # 2) runs — 목록 · 사용자 · 경로 · 느린 질문 조회, TTL (keep=true 는 빼고)
    # => 부분 인덱스 조건에는 $ne 를 쓸 수 없어 {keep: {$eq: false}} 로 쓴다 (설계서 15.6 의 $ne:true 와 같은 뜻 —
    #    start_run 이 keep 을 항상 False 로 넣으므로)
    db.runs.create_index([("created_at", DESCENDING)])
    db.runs.create_index([("created_at", ASCENDING)], name="ttl_created_at", expireAfterSeconds=retention_sec,
                         partialFilterExpression={"keep": {"$eq": False}})
    db.runs.create_index([("user.id", ASCENDING), ("created_at", DESCENDING)])
    db.runs.create_index([("conv_id", ASCENDING), ("turn", ASCENDING)])
    db.runs.create_index([("route", ASCENDING), ("status", ASCENDING), ("created_at", DESCENDING)])
    db.runs.create_index([("timings_ms.total", DESCENDING), ("created_at", DESCENDING)])

    # 3) spans — run 별 · 단계별 조회, TTL
    db.spans.create_index([("run_id", ASCENDING), ("started_at", ASCENDING)])
    db.spans.create_index([("stage", ASCENDING), ("name", ASCENDING), ("started_at", DESCENDING)])
    db.spans.create_index([("started_at", ASCENDING)], name="ttl_started_at", expireAfterSeconds=retention_sec)

    # 4) 색인 기록
    db.index_jobs.create_index([("created_at", DESCENDING)])
    db.index_events.create_index([("job_id", ASCENDING), ("status", ASCENDING)])
    db.index_events.create_index([("doc_id", ASCENDING), ("at", DESCENDING)])


#######################################################################################################
# 기록을 모아서 MongoDB 에 쓰는 작업자 (별도 스레드)
#######################################################################################################
class ObsWriter:

    #------------------------------------------------------------------
    # 클래스 초기화 => 쓰기 스레드를 바로 띄운다
    # -in : uri = 'mongodb://127.0.0.1:27017/?directConnection=true'
    # -in : db = 'agentic_rag_obs'
    # -option : spool_dir = MongoDB 장애 시 JSONL 예비 파일 폴더 (default='logs')
    # -option : flush_sec = 몇 초마다 쓸지 (default=1)
    # -option : flush_batch = 몇 건 모이면 바로 쓸지 (default=200)
    # -option : queue_max = 큐 상한 — 넘으면 버리고 dropped 를 올림 (default=10000)
    #------------------------------------------------------------------
    def __init__(self, uri:str, db:str, spool_dir:str="logs", flush_sec:float=1.0, flush_batch:int=200,
                 queue_max:int=10000):
        assert uri, f'uri is empty'
        assert db, f'db is empty'

        # serverSelectionTimeoutMS : MongoDB 가 죽어 있으면 3초 안에 포기하고 예비 파일로 (본 작업을 붙잡지 않게)
        self.client = MongoClient(uri, serverSelectionTimeoutMS=3000, tz_aware=True)
        self.db = self.client[db]
        self.spool_dir = spool_dir
        self.flush_sec = flush_sec
        self.flush_batch = flush_batch
        self.queue = queue.Queue(maxsize=queue_max)     # (컬렉션 이름, 문서) 쌍을 담는 큐
        self.dropped = 0                                # 큐가 넘쳐 버린 건수
        self.spooled = 0                                # 예비 파일로 간 건수
        self.written = 0                                # MongoDB 에 쓴 건수
        self._stop = threading.Event()                  # 닫기 신호
        self._thread = threading.Thread(target=self._run, name="obs-writer", daemon=True)
        self._thread.start()

    #------------------------------------------------------------------
    # 기록 한 건 넣기 (바로 돌아옴)
    # -in : collection = 'spans', doc = {…}
    #------------------------------------------------------------------
    def put(self, collection:str, doc:dict):
        try:
            self.queue.put_nowait((collection, doc))
        except queue.Full:
            self.dropped += 1       # 큐가 넘치면 버린다 — 본 작업이 메모리 때문에 죽지 않게

    #------------------------------------------------------------------
    # 쓰기 스레드 본체 => flush_sec 마다 또는 flush_batch 건이 모이면 쓴다
    #------------------------------------------------------------------
    def _run(self):
        pending:list = []                   # 아직 안 쓴 (컬렉션, 문서) 목록
        last_flush = time.time()

        while True:
            stopping = self._stop.is_set()

            # 1) 큐에서 꺼내 모으기 (최대 0.2초 기다림)
            try:
                item = self.queue.get(timeout=0.2)
                pending.append(item)
            except queue.Empty:
                pass

            # 2) 쓸 때가 됐는지
            is_full = len(pending) >= self.flush_batch
            is_time = time.time() - last_flush >= self.flush_sec
            if len(pending) > 0 and (is_full or is_time or stopping):
                self._flush(items=pending)
                pending = []
                last_flush = time.time()

            # 3) 닫는 중이고 큐도 비었으면 끝
            if stopping and self.queue.empty() and len(pending) == 0:
                return

    #------------------------------------------------------------------
    # 모은 기록을 컬렉션별로 insert_many => 실패하면 JSONL 예비 파일로
    # -in : items = [(컬렉션 이름, 문서), …]
    #------------------------------------------------------------------
    def _flush(self, items:list):
        # 컬렉션별로 나누기
        docs_by_collection:dict = {}
        for collection_name, doc in items:
            if collection_name not in docs_by_collection:
                docs_by_collection[collection_name] = []
            docs_by_collection[collection_name].append(doc)

        for collection_name, docs in docs_by_collection.items():
            try:
                # ordered=False : 한 건이 실패해도 나머지는 쓴다
                self.db[collection_name].insert_many(docs, ordered=False)
                self.written += len(docs)
            except Exception as e:
                print(f'[error]ObsWriter._flush=>{collection_name} {len(docs)}건 → 예비 파일:{type(e).__name__}')
                self._spool(collection_name=collection_name, docs=docs)

    #------------------------------------------------------------------
    # JSONL 예비 파일에 쓰기 => logs/obs-YYYYMMDD.jsonl, 한 줄 = {"collection":…, "doc":…}
    # -in : collection_name = 'spans', docs = [{…}, …]
    #------------------------------------------------------------------
    def _spool(self, collection_name:str, docs:list):
        try:
            os.makedirs(self.spool_dir, exist_ok=True)
            day = datetime.now(timezone.utc).strftime("%Y%m%d")
            spool_path = os.path.join(self.spool_dir, f'obs-{day}.jsonl')
            with open(spool_path, "a", encoding="utf-8") as f:
                for doc in docs:
                    line = {"collection": collection_name, "doc": doc}
                    f.write(json.dumps(line, ensure_ascii=False, default=_json_default) + "\n")
            self.spooled += len(docs)
        except Exception as e:
            # 예비 파일도 안 되면 버린다 — 기록 실패가 본 작업 실패가 되면 안 된다(15.5-5)
            print(f'[error]ObsWriter._spool=>{e}')
            self.dropped += len(docs)

    #------------------------------------------------------------------
    # 닫기 => 남은 기록을 모두 쓰고 스레드 끝내기
    # -option : timeout_sec = 최대 기다릴 시간 (default=10)
    #------------------------------------------------------------------
    def close(self, timeout_sec:float=10):
        self._stop.set()
        self._thread.join(timeout=timeout_sec)
        self.client.close()


#----------------------------------------------------------------------
# JSON 으로 못 바꾸는 값 바꾸기 => datetime 은 {"$date": "…"} 로 (다시 넣을 때 되살림)
# -in : value = datetime(…)
# -out: JSON 으로 쓸 수 있는 값
#----------------------------------------------------------------------
def _json_default(value):
    if isinstance(value, datetime):
        return {SPOOL_MARK_DATETIME: value.isoformat()}
    return str(value)


#----------------------------------------------------------------------
# JSON 에서 읽은 값의 {"$date": "…"} 를 datetime 으로 되살림 (json.loads 의 object_hook)
# -in : obj = {"$date": "2026-12-01T…"}
# -out: datetime 또는 그대로
#----------------------------------------------------------------------
def _json_restore(obj:dict):
    if len(obj) == 1 and SPOOL_MARK_DATETIME in obj:
        return datetime.fromisoformat(obj[SPOOL_MARK_DATETIME])
    return obj


#----------------------------------------------------------------------
# 예비 파일(JSONL)을 MongoDB 에 다시 넣기 (설계서 15.5-3 'obs replay-spool')
# => 다 넣은 파일은 이름 끝에 .done 을 붙인다
# -in : db = pymongo Database (agentic_rag_obs)
# -in : spool_dir = 'logs'
# -out: count:int = 다시 넣은 건수
#----------------------------------------------------------------------
def replay_spool(db, spool_dir:str)->int:
    count:int = 0
    if not os.path.isdir(spool_dir):
        return count

    for file_name in sorted(os.listdir(spool_dir)):
        is_spool_file = file_name.startswith("obs-") and file_name.endswith(".jsonl")
        if not is_spool_file:
            continue

        spool_path = os.path.join(spool_dir, file_name)
        with open(spool_path, encoding="utf-8") as f:
            for line in f:
                if line.strip() == "":
                    continue
                item = json.loads(line, object_hook=_json_restore)
                db[item["collection"]].insert_one(item["doc"])
                count += 1

        os.rename(spool_path, spool_path + ".done")     # 다시 넣지 않게 표시

    return count


#######################################################################################################
# span 손잡이 — with 문 안에서 값을 적는다
#######################################################################################################
class MongoSpan:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : doc = spans 행 dict (끝날 때 duration_ms 등이 채워짐)
    #------------------------------------------------------------------
    def __init__(self, doc:dict):
        self.doc = doc

    #------------------------------------------------------------------
    # 값 적기 => input · output · wait_ms · service_ms · target · status · error · retries
    # -in : fields = {"output": {"chunks": 11}}
    #------------------------------------------------------------------
    def set(self, **fields):
        for key, value in fields.items():
            self.doc[key] = value


#######################################################################################################
# MongoDB 기록기 — Recorder 포트 구현
#######################################################################################################
class MongoRecorder:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : writer = ObsWriter
    # -option : level = 'off' | 'summary' | 'full' (default='summary', 15.4)
    #           off = runs(· index_jobs) 만, summary = + spans + stage_metrics
    #------------------------------------------------------------------
    def __init__(self, writer:ObsWriter, level:str="summary"):
        assert level in ["off", "summary", "full"], f'level is wrong:{level}'
        self.writer = writer
        self.level = level

    #------------------------------------------------------------------
    # run 시작 => 메모리에 run dict 를 만들고 지금 run 으로 표시
    # -in : kind = 'ask' | 'eval' | 'index'
    # -in : fields = {"question": …}
    # -out: run_id:str
    #------------------------------------------------------------------
    def start_run(self, kind:str, fields:dict)->str:
        assert kind in RUN_COLLECTION_BY_KIND, f'kind is wrong:{kind}'

        prefix = "j" if kind == "index" else "r"        # 색인은 j_, 질문은 r_
        run_id = make_time_id(prefix)
        run = {
            "_id": run_id,
            "kind": kind,
            "created_at": datetime.now(timezone.utc),
            "keep": False,                              # True 면 TTL 로 지우지 않음 (평가 · 피드백 run)
            "level": self.level,
            "_t0": time.perf_counter_ns(),              # 전체 시간 재기 시작 (저장 전에 뺌)
        }
        run.update(fields)
        g_CURRENT_RUN.set(run)
        g_CURRENT_SPAN.set(None)
        return run_id

    #------------------------------------------------------------------
    # run 끝 => 걸린 시간을 적고 큐에 넣기
    # -in : run_id, status = 'ok' | 'error' | 'timeout', fields = 더 넣을 값
    #------------------------------------------------------------------
    def end_run(self, run_id:str, status:str, fields:dict):
        run = g_CURRENT_RUN.get()
        if run is None or run["_id"] != run_id:
            print(f'[error]MongoRecorder.end_run=>지금 run 이 아님:{run_id}')
            return

        # 걸린 시간 · 상태
        start_ns = run.pop("_t0")
        total_ms = (time.perf_counter_ns() - start_ns) / 1e6
        run["finished_at"] = datetime.now(timezone.utc)
        run["status"] = status
        if "timings_ms" not in run:
            run["timings_ms"] = {}
        run.update(fields)
        run["timings_ms"]["total"] = round(total_ms, 1)

        collection_name = RUN_COLLECTION_BY_KIND[run["kind"]]
        self.writer.put(collection_name, run)

        # 서비스 표준 출력에 한 줄 요약 (15.5-4)
        summary = {"run_id": run_id, "kind": run["kind"], "status": status, "total_ms": round(total_ms)}
        print(json.dumps(summary, ensure_ascii=False))

        g_CURRENT_RUN.set(None)

    #------------------------------------------------------------------
    # span 하나 — with 문 (끝날 때 시간을 재서 큐에 넣는다)
    # -in : name = 'embed.batch', stage = 'index', kind = 'model'
    # -out: MongoSpan
    # => run 밖에서 부르거나 level='off' 면 기록하지 않고 빈 손잡이만 준다
    #------------------------------------------------------------------
    @contextmanager
    def span(self, name:str, *, stage:str="", kind:str="stage"):
        run = g_CURRENT_RUN.get()
        should_record = run is not None and self.level != "off"

        span_id = make_time_id("s")
        doc = {
            "_id": span_id,
            "run_id": "",
            "parent_id": g_CURRENT_SPAN.get(),           # 바깥 span 이 부모
            "stage": stage,
            "name": name,
            "kind": kind,
            "started_at": datetime.now(timezone.utc),
            "status": "ok",
            "error": None,
        }
        if run is not None:
            doc["run_id"] = run["_id"]

        # 이 span 안에서 열리는 span 은 이 span 을 부모로
        token = g_CURRENT_SPAN.set(span_id)
        start_ns = time.perf_counter_ns()
        handle = MongoSpan(doc)
        try:
            yield handle
        except Exception as e:
            doc["status"] = "error"
            doc["error"] = f'{type(e).__name__}: {e}'[:500]
            raise
        finally:
            g_CURRENT_SPAN.reset(token)
            doc["duration_ms"] = round((time.perf_counter_ns() - start_ns) / 1e6, 2)
            if should_record:
                self.writer.put("spans", doc)
                self._put_metric(doc=doc, run=run)

    #------------------------------------------------------------------
    # span 하나를 시계열 통계(stage_metrics)에도 넣기
    # -in : doc = spans 행, run = 지금 run dict
    #------------------------------------------------------------------
    def _put_metric(self, doc:dict, run:dict):
        metric = {
            "ts": doc["started_at"],
            "m": {"stage": doc["stage"], "name": doc["name"], "kind": run.get("kind", ""),
                  "route": run.get("route", ""), "status": doc["status"]},
            "duration_ms": doc["duration_ms"],
        }
        # 있으면 같이 (모델 호출 span)
        # [bong][2026-12-07] ttft_ms · tps · prefill_ms · decode_ms 추가 (생성 속도 통계) — None 이면 넣지 않음
        for key in ["wait_ms", "service_ms", "tokens_in", "tokens_out", "ttft_ms", "tps", "prefill_ms", "decode_ms"]:
            if key in doc and doc[key] is not None:
                metric[key] = doc[key]
        self.writer.put("stage_metrics", metric)

    #------------------------------------------------------------------
    # 자유 형식 기록 한 건 (index_events 등)
    # -in : collection = 'index_events', doc = {…}
    #------------------------------------------------------------------
    def event(self, collection:str, doc:dict):
        self.writer.put(collection, doc)

    #------------------------------------------------------------------
    # 닫기 => 쓰기 스레드가 남은 기록을 모두 쓰게 하고 끝냄
    #------------------------------------------------------------------
    def close(self):
        self.writer.close()
