#----------------------------------------------------------------------
# AR-006 운영 콘솔 시험용 obs 기록 만들기 · 지우기 + 쓰기 명령 감시기
# - 시험 DB : agentic_rag_obs_test_ar006 (운영 obs DB agentic_rag_obs 는 건드리지 않음)
# - 넣는 것 : run 4건 · span 10건 · payload 2건 · stage_metrics 100건
#     RUN_SUMMARY  level=summary · simple · ok   → span 5건 (version · retrieve · rerank · analyze · generate)
#     RUN_FULL     level=full    · complex · ok  → span 5건 (retrieve · analyze · reason · generate · verify) + payload 2건
#                                                  + evidence(근거 원문 3건, 그중 하나는 HTML 이 든 글)
#     RUN_OFF      level=off     · simple · ok   → span 0건 ("단계 기록 없음")
#     RUN_EXPIRED  level=full    · simple · error → payload 0건 (14일 지나 만료된 경우), 사용자 u1, kind eval
# - 필요 : MongoDB(127.0.0.1:27017) — 없으면 mongo_ready() 가 이유를 돌려주고 시험은 건너뜀
# - 쓰기는 이 파일(시험 준비)만 한다. 콘솔(obs_query · server)은 읽기만 하는지 WriteWatcher 로 확인
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from fixtures_obs import mongo_ready, seed_obs, drop_obs, TEST_OBS_DB
# client = MongoClient(MONGO_URI, tz_aware=True)
# seed_obs(client[TEST_OBS_DB])
# ... 시험 ...
# drop_obs(client)
#--------------------------------------------------------------------------------
import random
from datetime import datetime, timedelta, timezone

from pymongo import MongoClient, monitoring   # pip install pymongo

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
MONGO_URI = "mongodb://127.0.0.1:27017/?directConnection=true"   # 로컬 개발 MongoDB (colima)
TEST_OBS_DB = "agentic_rag_obs_test_ar006"     # 이 시험 전용 obs DB — 다른 시험(agentic_rag_obs_test)과 겹치지 않게

RUN_SUMMARY = "r_20261218_090000_summary0001"  # level=summary run
RUN_FULL = "r_20261218_090100_full00000001"    # level=full run (근거 원문 · payload 있음)
RUN_OFF = "r_20261218_090200_off000000001"     # level=off run (span 없음)
RUN_EXPIRED = "r_20261218_090300_expired00001" # level=full 인데 payload 가 만료된 run

HTML_TEXT = '<script>alert("xss")</script><b>굵게</b> 경조휴가는 5일입니다.'   # 화면에 글자로만 나와야 하는 근거 원문

# 쓰기로 보는 MongoDB 명령 이름 (이게 하나라도 나오면 읽기 전용이 깨진 것)
WRITE_COMMANDS = {"insert", "update", "delete", "findAndModify", "create", "createIndexes", "drop",
                  "dropDatabase", "dropIndexes", "renameCollection", "collMod", "bulkWrite"}


#----------------------------------------------------------------------
# MongoDB 가 있는지 => 없으면 건너뛸 이유 문자열
# -out: reason:str = '' (있음) | 'MongoDB 없음'
#----------------------------------------------------------------------
def mongo_ready()->str:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        client.close()
    except Exception:
        return "MongoDB 없음"
    return ""


#----------------------------------------------------------------------
# 시험 obs DB 지우기
# -in : client = MongoClient
#----------------------------------------------------------------------
def drop_obs(client):
    client.drop_database(TEST_OBS_DB)


#----------------------------------------------------------------------
# span 한 건 만들기 (obs.py MongoRecorder.span 이 쓰는 모양 그대로)
# -in : run_id, base = run 시작 시각, offset_ms = run 시작부터 몇 ms 뒤에 시작했는지
# -in : stage = 'retrieve', name = 'retrieve', duration_ms = 432.8
# -option : extra = 더 넣을 필드 {"output": {...}}, parent_id = 부모 span id
# -out: span:dict
#----------------------------------------------------------------------
def make_span(run_id:str, base:datetime, offset_ms:float, stage:str, name:str, duration_ms:float,
              extra:dict|None=None, parent_id:str|None=None, status:str="ok")->dict:
    span = {
        "_id": f's_{run_id[2:]}_{name}_{int(offset_ms)}',   # 시험에서 알아보기 쉬운 id
        "run_id": run_id,
        "parent_id": parent_id,
        "stage": stage,
        "name": name,
        "kind": "stage",
        "started_at": base + timedelta(milliseconds=offset_ms),
        "duration_ms": duration_ms,
        "status": status,
        "error": None,
    }
    if extra is not None:
        span.update(extra)
    return span


#----------------------------------------------------------------------
# 시험 obs 기록 넣기 => run 4 · span 10 · payload 2 · stage_metrics 100
# -in : db = pymongo Database (시험 obs DB)
# -option : now = 기준 시각 (default=지금 UTC)
# -out: info:dict = {"now": 기준 시각, "metric_durations": {(stage, name): [duration, …]}, "metric_errors": {...}}
#----------------------------------------------------------------------
def seed_obs(db, now:datetime|None=None)->dict:
    assert db.name == TEST_OBS_DB, f'시험 DB 가 아님:{db.name}'     # 운영 DB 에 넣는 사고 방지
    if now is None:
        now = datetime.now(timezone.utc).replace(microsecond=0)

    # 1) run 4건 — 시각은 summary < full < off < expired 순 (최신순 목록이면 expired 가 맨 위)
    summary_at = now - timedelta(minutes=4)
    full_at = now - timedelta(minutes=3)
    off_at = now - timedelta(minutes=2)
    expired_at = now - timedelta(minutes=1)

    runs:list = []
    runs.append({
        "_id": RUN_SUMMARY, "kind": "ask", "created_at": summary_at, "keep": False, "level": "summary",
        "question": "경조휴가 신청할 때 내야 하는 서류는?", "route": "simple", "mode": "simple", "turn": 1,
        "user": {"id": "", "groups": ["all"]}, "status": "ok",
        "finished_at": summary_at + timedelta(milliseconds=2172),
        "timings_ms": {"retrieve": 432.8, "analyze": 814.4, "generate": 899.0, "total": 2171.9},
        "answer": "경조휴가 신청 시 제출해야 하는 서류는 **휴가원 1부**입니다. [E1]", "refused": False,
        "citations": [{"eid": "E1", "doc_id": "d_fc28", "doc_title": "03.경조사지원규정", "chunk_ids": ["d_fc28:3"],
                       "page_from": 2, "page_to": 2, "version": ""}],
        "counts": {"jev": 11, "evidence": 2},
    })
    runs.append({
        "_id": RUN_FULL, "kind": "ask", "created_at": full_at, "keep": False, "level": "full",
        "question": "경조휴가는 며칠이야?", "route": "complex", "mode": "auto", "turn": 1,
        "user": {"id": "", "groups": ["all"]}, "status": "ok",
        "finished_at": full_at + timedelta(milliseconds=6100),
        "timings_ms": {"retrieve": 350.0, "analyze": 700.0, "reason": 1200.0, "generate": 2500.0, "total": 6100.0},
        "answer": "본인 결혼은 5일입니다. [E1]", "refused": False,
        "citations": [{"eid": "E1", "doc_id": "d_fc28", "doc_title": "03.경조사지원규정", "chunk_ids": ["d_fc28:3"],
                       "page_from": 2, "page_to": 2, "version": ""}],
        # level=full 일 때 남기는 근거 원문 (콘솔 근거 표가 이것을 그대로 보여 줌)
        "evidence": [
            {"eid": "E1", "rank": 1, "chunk_id": "d_fc28:3", "doc_id": "d_fc28", "doc_title": "03.경조사지원규정",
             "page": 2, "score": 0.91, "text": HTML_TEXT},
            {"eid": "E2", "rank": 2, "chunk_id": "d_fc28:2", "doc_id": "d_fc28", "doc_title": "03.경조사지원규정",
             "page": 1, "score": 0.55, "text": "제2조(정의) " + "가" * 400},
            {"eid": "E3", "rank": 3, "chunk_id": "d_aa11:7", "doc_id": "d_aa11", "doc_title": "취업규칙",
             "page": 9, "score": 0.31, "text": "휴가 일반 규정"},
        ],
        "counts": {"jev": 20, "evidence": 3},
    })
    runs.append({
        "_id": RUN_OFF, "kind": "ask", "created_at": off_at, "keep": False, "level": "off",
        "question": "출장비 정산 기한은?", "route": "simple", "mode": "simple", "turn": 1,
        "user": {"id": "", "groups": ["all"]}, "status": "ok",
        "finished_at": off_at + timedelta(milliseconds=1500),
        "timings_ms": {"total": 1500.0}, "answer": "30일 안입니다.", "refused": False, "citations": [],
    })
    runs.append({
        "_id": RUN_EXPIRED, "kind": "eval", "created_at": expired_at, "keep": True, "level": "full",
        "question": "사내 와이파이 비번 뭐야?", "route": "simple", "mode": "simple", "turn": 1,
        "user": {"id": "u1", "groups": ["all"]}, "status": "error",
        "finished_at": expired_at + timedelta(milliseconds=9000),
        "timings_ms": {"total": 9000.0}, "answer": "", "refused": True, "citations": [], "error": "timeout",
    })
    db.runs.insert_many(runs)

    # 2) span 10건 — summary run 5건, full run 5건
    spans:list = []
    spans.append(make_span(RUN_SUMMARY, summary_at, 1, "retrieve", "version", 0.2,
                           extra={"output": {"filter": "off"}}))
    spans.append(make_span(RUN_SUMMARY, summary_at, 5, "retrieve", "retrieve", 432.9,
                           extra={"output": {"candidates": 30, "hits": ["d_fc28:3", "d_fc28:2"]}}))
    spans.append(make_span(RUN_SUMMARY, summary_at, 150, "retrieve", "rerank", 288.9,
                           parent_id=f's_{RUN_SUMMARY[2:]}_retrieve_5'))
    spans.append(make_span(RUN_SUMMARY, summary_at, 440, "analyze", "analyze", 814.2, extra={"output": {"judged": [
        {"chunk_id": "d_fc28:3", "rel": 0.63, "keep": True, "rank": 1},
        {"chunk_id": "d_fc28:2", "rel": 0.26, "keep": True, "rank": 2},
        {"chunk_id": "d_bb22:5", "rel": 0.05, "keep": False, "rank": 3},
    ]}}))
    spans.append(make_span(RUN_SUMMARY, summary_at, 1260, "generate", "generate", 898.7,
                           extra={"output": {"answer_chars": 41, "citations": ["E1"]}}))

    spans.append(make_span(RUN_FULL, full_at, 3, "retrieve", "retrieve", 350.0,
                           extra={"output": {"candidates": 30, "hits": ["d_fc28:3"]}}))
    spans.append(make_span(RUN_FULL, full_at, 360, "analyze", "analyze", 700.0, extra={"output": {"judged": [
        {"chunk_id": "d_fc28:3", "rel": 0.91, "keep": True, "rank": 1},
    ]}}))
    spans.append(make_span(RUN_FULL, full_at, 1070, "reason", "reason", 1200.0))
    spans.append(make_span(RUN_FULL, full_at, 2280, "generate", "generate", 2500.0))
    spans.append(make_span(RUN_FULL, full_at, 4790, "verify", "verify", 1300.0, extra={"output": {"verdict": "pass",
        "sentences": [{"text": "본인 결혼은 5일입니다.", "cited": ["E1"], "p": 0.96, "ok": True},
                      {"text": "<i>배우자</i> 출산은 10일입니다.", "cited": [], "p": 0.12, "ok": False}]}}))
    db.spans.insert_many(spans)

    # 3) payload 2건 — full run 의 generate · verify (프롬프트 · 응답 · thinking)
    payloads:list = []
    payloads.append({"_id": f'p_{RUN_FULL[2:]}_1', "run_id": RUN_FULL, "span_id": spans[8]["_id"], "name": "generate",
                     "created_at": full_at, "prompt": "다음 근거로 답하세요 <E1>…", "response": "본인 결혼은 5일입니다. [E1]",
                     "thinking": ""})
    payloads.append({"_id": f'p_{RUN_FULL[2:]}_2', "run_id": RUN_FULL, "span_id": spans[9]["_id"], "name": "verify",
                     "created_at": full_at, "prompt": "문장별로 근거가 맞는지…", "response": "pass", "thinking": "근거 E1 확인"})
    db.span_payloads.insert_many(payloads)

    # 4) stage_metrics 100건 — retrieve 60건(오류 0) · generate 40건(오류 5), 지난 하루 안에 고르게
    random_gen = random.Random(20261218)        # 씨앗 고정 → 매번 같은 값 (p50 · p95 비교가 흔들리지 않게)
    metric_durations:dict = {("retrieve", "retrieve"): [], ("generate", "generate"): []}
    metric_errors:dict = {("retrieve", "retrieve"): 0, ("generate", "generate"): 0}
    metrics:list = []
    for index in range(100):
        if index < 60:
            stage_name = ("retrieve", "retrieve")
            duration = round(random_gen.uniform(200, 900), 2)
            status = "ok"
        else:
            stage_name = ("generate", "generate")
            duration = round(random_gen.uniform(500, 5000), 2)
            status = "error" if index >= 95 else "ok"       # 마지막 5건은 오류
        metric_durations[stage_name].append(duration)
        if status == "error":
            metric_errors[stage_name] += 1
        metrics.append({"ts": now - timedelta(minutes=10 + index * 10),
                        "m": {"stage": stage_name[0], "name": stage_name[1], "kind": "ask", "route": "simple",
                              "status": status},
                        "duration_ms": duration})
    db.stage_metrics.insert_many(metrics)

    return {"now": now, "metric_durations": metric_durations, "metric_errors": metric_errors}


#######################################################################################################
# 쓰기 명령 감시기 — pymongo 명령 감시(CommandListener)로 이 클라이언트가 보낸 명령 이름을 모은다
#   => SC-003 "콘솔이 obs · 색인 DB 에 쓰는 작업 0건" 을 시험으로 확인할 때 쓴다
#######################################################################################################
class WriteWatcher(monitoring.CommandListener):

    #------------------------------------------------------------------
    # 클래스 초기화
    #------------------------------------------------------------------
    def __init__(self):
        self.commands:list = []         # 보낸 모든 명령 이름 (순서대로)

    #------------------------------------------------------------------
    # 명령이 나갈 때 불림 => 이름만 모음
    #------------------------------------------------------------------
    def started(self, event):
        self.commands.append(event.command_name)

    def succeeded(self, event):
        pass

    def failed(self, event):
        pass

    #------------------------------------------------------------------
    # 지금까지 나간 쓰기 명령 목록
    # -out: writes:list = ['insert', …] (비어 있어야 읽기 전용)
    #------------------------------------------------------------------
    def writes(self)->list:
        writes:list = []
        for command_name in self.commands:
            if command_name in WRITE_COMMANDS:
                writes.append(command_name)
        return writes
