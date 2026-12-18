#----------------------------------------------------------------------
# 실행 기록(obs) 읽기 전용 조회 — 운영 콘솔(AR-006)이 쓰는 쿼리 모음
# - 읽는 곳 : obs DB(기본 agentic_rag_obs)의 runs · spans · span_payloads · stage_metrics (스키마는 obs.py 그대로)
# - 읽기 전용 : MongoDB 에는 find · find_one · count_documents · estimated_document_count 만 보낸다
#     => 쓰기 클래스 ObsWriter(obs.py)와 일부러 파일을 나눔 (섞이면 읽기 전용 보장이 어려워서, plan.md Complexity Tracking)
#     => 시험(tests/test_obs_query.py)이 pymongo 명령 감시로 쓰기 명령 0건을 확인 (SC-003)
# - 원문 범위 : obs level 이 기록한 만큼만 돌려준다. 색인 DB(chunks)에서 원문을 끌어오지 않는다 (FR-003)
# - 빠르게 : 목록은 obs.py 가 만든 인덱스(created_at · route+status+created_at · timings_ms.total+created_at ·
#            user.id+created_at)에 맞는 조건 · 정렬만 쓴다 (SC-002, 10만 건에서 1초 안)
# - 설치 : pip install pymongo
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from pymongo import MongoClient
# from arag_adapters.obs_query import list_runs, get_run, get_payloads, build_evidence, build_verify, stage_summary
# db = MongoClient("mongodb://127.0.0.1:27017/?directConnection=true", tz_aware=True)["agentic_rag_obs"]
# result = list_runs(db=db, route="simple", status="ok", sort="slow", page=1, size=50)
# detail = get_run(db=db, run_id=result["items"][0]["run_id"])
# evidence = build_evidence(run=detail["run"], spans=detail["spans"])
# rows = stage_summary(db=db, since=datetime(2026, 12, 11, tzinfo=timezone.utc), until=datetime.now(timezone.utc))
#--------------------------------------------------------------------------------
import math
from datetime import datetime

from pymongo import ASCENDING, DESCENDING   # pip install pymongo

__all__ = ["list_runs", "get_run", "get_payloads", "build_evidence", "build_verify", "stage_summary", "percentile",
           "to_jsonable", "ping_obs", "MAX_PAGE_SIZE", "EVIDENCE_TEXT_CHARS"]   # 내보낼 이름

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
MAX_PAGE_SIZE = 200             # 목록 한 쪽 최대 줄 수 (너무 크게 달라고 해도 이만큼만 — DB · 화면 보호)
DEFAULT_PAGE_SIZE = 50          # 목록 한 쪽 기본 줄 수 ([console].page_size 가 없을 때)
EVIDENCE_TEXT_CHARS = 300       # 근거 표에 보여 줄 원문 앞부분 글자 수 (spec US2 "글 앞 300자")
LIST_QUESTION_CHARS = 200       # 목록에 보여 줄 질문 앞부분 글자 수 (긴 질문이 표를 망치지 않게)
SORT_CHOICES = ["recent", "slow"]   # 목록 정렬 : recent = 최신순, slow = 총 시간 큰 순

# 목록에 실을 runs 필드 (답 · 근거 같은 큰 필드는 빼서 가볍게)
RUN_LIST_PROJECTION = {"_id": 1, "created_at": 1, "kind": 1, "route": 1, "status": 1, "timings_ms.total": 1,
                       "user.id": 1, "question": 1, "level": 1, "refused": 1, "error": 1, "eval": 1}


#----------------------------------------------------------------------
# MongoDB 값을 JSON 으로 보낼 수 있게 바꾸기 (안쪽까지)
# => datetime 은 ISO 글자('2026-12-18T09:00:00+00:00'), ObjectId 같은 모르는 값은 str
# -in : value = {"created_at": datetime(…), "_id": ObjectId(…)}
# -out: JSON 으로 쓸 수 있는 값
#----------------------------------------------------------------------
def to_jsonable(value):
    #-------------------------------------------------------------------
    if isinstance(value, datetime):
        return value.isoformat()
    #-------------------------------------------------------------------
    if isinstance(value, dict):
        converted:dict = {}
        for key, item in value.items():
            converted[str(key)] = to_jsonable(item)
        return converted
    #-------------------------------------------------------------------
    if isinstance(value, (list, tuple)):
        converted_list:list = []
        for item in value:
            converted_list.append(to_jsonable(item))
        return converted_list
    #-------------------------------------------------------------------
    is_plain = value is None or isinstance(value, (str, int, float, bool))
    if is_plain:
        # NaN · 무한대는 JSON 표준이 아니라 브라우저가 못 읽음 → None
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return value
    #-------------------------------------------------------------------
    return str(value)       # ObjectId · Decimal128 등


#----------------------------------------------------------------------
# obs DB 가 살아 있는지 (화면의 '연결 상태' 줄)
# -in : db = pymongo Database
# -out: (ok:bool, message:str) = (True, '') | (False, '연결 실패 이유')
#----------------------------------------------------------------------
def ping_obs(db)->tuple:
    try:
        db.command("ping")      # 읽기 · 쓰기와 상관없는 생존 확인 명령
        return True, ""
    except Exception as e:
        return False, f'{type(e).__name__}: {e}'[:300]


#----------------------------------------------------------------------
# 목록 거르기 조건 만들기 (인덱스에 맞는 필드만)
# -option : route = 'simple', status = 'ok', user = 'u1', kind = 'ask'
# -option : since · until = datetime (created_at 범위, until 은 포함 안 함)
# -option : min_ms = 5000 (timings_ms.total 이 이 값 이상)
# -out: query:dict = MongoDB find 조건
#----------------------------------------------------------------------
def make_run_filter(route:str="", status:str="", user:str="", kind:str="", since:datetime|None=None,
                    until:datetime|None=None, min_ms:float|None=None)->dict:
    query:dict = {}

    # 글자 조건은 str 일 때만 넣는다 => dict 가 들어와 {"$ne": …} 같은 연산자로 바뀌는 것을 막음
    if isinstance(route, str) and route != "":
        query["route"] = route
    if isinstance(status, str) and status != "":
        query["status"] = status
    if isinstance(user, str) and user != "":
        query["user.id"] = user
    if isinstance(kind, str) and kind != "":
        query["kind"] = kind

    # 기간 (created_at)
    created_range:dict = {}
    if since is not None:
        created_range["$gte"] = since
    if until is not None:
        created_range["$lt"] = until
    if len(created_range) > 0:
        query["created_at"] = created_range

    # 최소 총 시간
    if min_ms is not None:
        query["timings_ms.total"] = {"$gte": float(min_ms)}

    return query


#----------------------------------------------------------------------
# run 문서 → 목록 한 줄
# -in : run = runs 문서 (RUN_LIST_PROJECTION 필드만)
# -out: item:dict = {"run_id","created_at","kind","route","status","total_ms","user_id","level","refused","question"?}
#----------------------------------------------------------------------
def make_list_item(run:dict)->dict:
    timings = run.get("timings_ms") or {}
    user = run.get("user") or {}
    item = {
        "run_id": run["_id"],
        "created_at": to_jsonable(run.get("created_at")),
        "kind": run.get("kind", ""),
        "route": run.get("route", ""),
        "status": run.get("status", ""),
        "total_ms": timings.get("total"),
        "user_id": user.get("id", ""),
        "level": run.get("level", ""),
        "refused": run.get("refused"),
        "error": run.get("error"),
    }
    # 질문은 기록돼 있을 때만 (level · 기록 방식에 따라 없을 수 있음 — 없는 것을 지어내지 않음)
    question = run.get("question")
    if isinstance(question, str):
        item["question"] = question[:LIST_QUESTION_CHARS]
    # 평가 run 이면 평가 이름 · 문항 id (어느 평가에서 나온 질문인지)
    eval_info = run.get("eval")
    if isinstance(eval_info, dict):
        item["eval"] = to_jsonable(eval_info)
    return item


#----------------------------------------------------------------------
# run 목록 (최신순 또는 느린 순, 쪽 나눔) (FR-001)
# -in : db = pymongo Database (obs DB)
# -option : route · status · user · kind · since · until · min_ms = 거르기 (make_run_filter 와 같음)
# -option : sort = 'recent'(최신순, default) | 'slow'(총 시간 큰 순)
# -option : page = 1부터 (default=1), size = 한 쪽 줄 수 (default=50, 1~200 으로 맞춤)
# -out: result:dict = {"total": 전체 건수, "page", "size", "items": [목록 줄, …]}
#----------------------------------------------------------------------
def list_runs(db, route:str="", status:str="", user:str="", kind:str="", since:datetime|None=None,
              until:datetime|None=None, min_ms:float|None=None, sort:str="recent", page:int=1,
              size:int=DEFAULT_PAGE_SIZE)->dict:
    assert db is not None, f'db is empty'
    assert sort in SORT_CHOICES, f'sort is wrong:{sort}'

    # 1) 쪽 번호 · 크기 바로잡기
    if page < 1:
        page = 1
    if size < 1:
        size = 1
    if size > MAX_PAGE_SIZE:
        size = MAX_PAGE_SIZE

    # 2) 조건 · 정렬 (둘 다 obs.py 인덱스에 맞춤)
    query = make_run_filter(route=route, status=status, user=user, kind=kind, since=since, until=until, min_ms=min_ms)
    if sort == "slow":
        sort_keys = [("timings_ms.total", DESCENDING), ("created_at", DESCENDING)]
    else:
        sort_keys = [("created_at", DESCENDING), ("_id", DESCENDING)]

    # 3) 전체 건수 — 조건이 없으면 컬렉션 메타데이터로 바로 (10만 건 전부 세지 않게)
    if len(query) == 0:
        total = db.runs.estimated_document_count()
    else:
        total = db.runs.count_documents(query)

    # 4) 한 쪽만 읽기
    skip_count = (page - 1) * size
    cursor = db.runs.find(query, RUN_LIST_PROJECTION).sort(sort_keys).skip(skip_count).limit(size)
    items:list = []
    for run in cursor:
        items.append(make_list_item(run=run))

    return {"total": total, "page": page, "size": size, "items": items}


#----------------------------------------------------------------------
# span 들의 깊이(부모 몇 단계 아래인지) 구하기 => 시간 막대 들여쓰기용
# -in : spans = [{"_id","parent_id",…}, …]
# -out: depth_by_id:dict = {span_id: 0, …} (부모가 이 run 안에 없으면 0)
#----------------------------------------------------------------------
def compute_span_depths(spans:list)->dict:
    parent_by_id:dict = {}
    for span in spans:
        parent_by_id[span["_id"]] = span.get("parent_id")

    depth_by_id:dict = {}
    for span in spans:
        depth = 0
        parent_id = span.get("parent_id")
        visited:set = set()                 # 혹시 부모가 돌고 도는 기록이 있어도 끝나게
        while parent_id is not None and parent_id in parent_by_id and parent_id not in visited:
            visited.add(parent_id)
            depth += 1
            parent_id = parent_by_id[parent_id]
        depth_by_id[span["_id"]] = depth
    return depth_by_id


#----------------------------------------------------------------------
# run 하나 + 그 span 들 (시작 시각 순) (FR-002)
# -in : db = pymongo Database, run_id = 'r_20261218_090000_…'
# -out: detail:dict = {"run": run 전체(JSON 용, _id → run_id), "spans": [span(JSON 용, _id → span_id, offset_ms, depth), …],
#                      "level": 'off'|'summary'|'full'} | 없으면 None
#       => level=off 로 기록된 run 은 spans 가 [] (화면은 '단계 기록 없음(level=off)')
#----------------------------------------------------------------------
def get_run(db, run_id:str)->dict|None:
    assert db is not None, f'db is empty'
    if not isinstance(run_id, str) or run_id == "":
        return None

    # 1) run
    run = db.runs.find_one({"_id": run_id})
    if run is None:
        return None

    # 2) span — run_id + started_at 인덱스 순서 그대로
    spans = list(db.spans.find({"run_id": run_id}).sort([("started_at", ASCENDING), ("_id", ASCENDING)]))
    depth_by_id = compute_span_depths(spans=spans)

    # 3) span 마다 run 시작부터의 시작 위치(ms) — 시간 막대 x 위치
    run_start = run.get("created_at")
    span_items:list = []
    for span in spans:
        offset_ms = None
        started_at = span.get("started_at")
        if isinstance(run_start, datetime) and isinstance(started_at, datetime):
            offset_ms = round((started_at - run_start).total_seconds() * 1000, 2)
        span_item = to_jsonable(span)
        span_item["span_id"] = span_item.pop("_id")
        span_item["offset_ms"] = offset_ms
        span_item["depth"] = depth_by_id.get(span["_id"], 0)
        span_items.append(span_item)

    # 4) run 본문
    run_item = to_jsonable(run)
    run_item["run_id"] = run_item.pop("_id")
    level = run.get("level", "")

    return {"run": run_item, "spans": span_items, "level": level}


#----------------------------------------------------------------------
# run 의 원문 payload(프롬프트 · 응답 · thinking) — level=full 일 때만 기록되고 14일 지나면 지워짐
# -in : db = pymongo Database, run_id = 'r_…'
# -out: result:dict = {"level", "recorded": level 이 full 인지, "expired": full 인데 하나도 없음(만료), "items": [...]}
#       run 이 없으면 None
#----------------------------------------------------------------------
def get_payloads(db, run_id:str)->dict|None:
    assert db is not None, f'db is empty'
    if not isinstance(run_id, str) or run_id == "":
        return None

    # 1) run 의 level 만 읽기
    run = db.runs.find_one({"_id": run_id}, {"level": 1})
    if run is None:
        return None
    level = run.get("level", "")

    # 2) full 이 아니면 원래 기록하지 않음 → 찾지도 않음
    if level != "full":
        return {"level": level, "recorded": False, "expired": False, "items": []}

    # 3) full — 있으면 보여 주고, 없으면 만료(보존 14일 지남)로 표시
    items:list = []
    for payload in db.span_payloads.find({"run_id": run_id}).sort([("_id", ASCENDING)]):
        payload_item = to_jsonable(payload)
        payload_item["payload_id"] = payload_item.pop("_id")
        items.append(payload_item)
    expired = len(items) == 0
    return {"level": level, "recorded": True, "expired": expired, "items": items}


#----------------------------------------------------------------------
# 이름이 같은 마지막 span 의 output 찾기
# -in : spans = get_run 의 spans, stage = 'analyze', key = 'judged'
# -out: value = output[key] | None
#----------------------------------------------------------------------
def find_span_output(spans:list, stage:str, key:str):
    found = None
    for span in spans:
        if span.get("stage") != stage:
            continue
        output = span.get("output")
        if isinstance(output, dict) and key in output:
            found = output[key]          # 재검색 등으로 여러 번이면 마지막 것 (최종 판단)
    return found


#----------------------------------------------------------------------
# 인용(citations)을 청크 id 로 찾기 쉽게 => {chunk_id: citation}
# -in : citations = [{"eid","doc_id","doc_title","chunk_ids":[…],"page_from",…}, …]
# -out: citation_by_chunk:dict
#----------------------------------------------------------------------
def index_citations(citations)->dict:
    citation_by_chunk:dict = {}
    if not isinstance(citations, list):
        return citation_by_chunk
    for citation in citations:
        if not isinstance(citation, dict):
            continue
        for chunk_id in citation.get("chunk_ids") or []:
            citation_by_chunk[chunk_id] = citation
    return citation_by_chunk


#----------------------------------------------------------------------
# 청크 id 에서 문서 id 떼기 => 'd_fc28:3' → 'd_fc28'
#----------------------------------------------------------------------
def doc_id_of(chunk_id)->str:
    if not isinstance(chunk_id, str):
        return ""
    return chunk_id.split(":")[0]


#----------------------------------------------------------------------
# 원문 앞부분 자르기 => 글이 아니면 None (기록 안 됨)
#----------------------------------------------------------------------
def head_text(text)->str|None:
    if not isinstance(text, str):
        return None
    return text[:EVIDENCE_TEXT_CHARS]


#----------------------------------------------------------------------
# 근거 표 만들기 (US2) => 원문은 obs 에 기록된 만큼만
#   1) run.evidence(level=full 에서 근거 원문을 남긴 경우)가 있으면 그대로 : 순위 · doc · page · score · 앞 300자
#   2) 없으면 analyze span 의 판정(judged) + 인용(citations) : 순위 · doc · score · 인용 여부, 원문은 None(기록 안 됨)
#   3) 판정도 없으면 인용만
# -in : run = get_run 의 run, spans = get_run 의 spans
# -out: evidence:dict = {"raw_recorded": 원문이 기록됐는지, "source": 'evidence'|'judged'|'citations'|'none',
#                        "rows": [{"rank","eid","chunk_id","doc_id","doc_title","page","score","keep","cited","text"}, …]}
#----------------------------------------------------------------------
def build_evidence(run:dict, spans:list)->dict:
    citation_by_chunk = index_citations(run.get("citations"))
    rows:list = []

    #==============================================================
    # 1) 근거 원문이 run 에 기록된 경우 (level=full)
    #==============================================================
    recorded_evidence = run.get("evidence")
    if isinstance(recorded_evidence, list) and len(recorded_evidence) > 0:
        for index, evidence in enumerate(recorded_evidence):
            if not isinstance(evidence, dict):
                continue
            chunk_id = evidence.get("chunk_id", "")
            row = {
                "rank": evidence.get("rank", index + 1),
                "eid": evidence.get("eid"),
                "chunk_id": chunk_id,
                "doc_id": evidence.get("doc_id") or doc_id_of(chunk_id),
                "doc_title": evidence.get("doc_title"),
                "page": evidence.get("page"),
                "score": evidence.get("score"),
                "keep": True,
                "cited": chunk_id in citation_by_chunk,
                "text": head_text(evidence.get("text")),
            }
            rows.append(row)
        return {"raw_recorded": True, "source": "evidence", "rows": rows}

    #==============================================================
    # 2) analyze 판정 + 인용 (원문 없음)
    #==============================================================
    judged = find_span_output(spans=spans, stage="analyze", key="judged")
    if isinstance(judged, list) and len(judged) > 0:
        for index, judgement in enumerate(judged):
            if not isinstance(judgement, dict):
                continue
            chunk_id = judgement.get("chunk_id", "")
            citation = citation_by_chunk.get(chunk_id) or {}
            row = {
                "rank": judgement.get("rank", index + 1),
                "eid": citation.get("eid"),
                "chunk_id": chunk_id,
                "doc_id": doc_id_of(chunk_id),
                "doc_title": citation.get("doc_title"),
                "page": citation.get("page_from"),
                "score": judgement.get("rel"),
                "keep": judgement.get("keep"),
                "cited": chunk_id in citation_by_chunk,
                "text": None,               # summary 는 원문을 기록하지 않음 → 화면 '기록 안 됨'
            }
            rows.append(row)
        return {"raw_recorded": False, "source": "judged", "rows": rows}

    #==============================================================
    # 3) 인용만 (span 이 없는 level=off 등)
    #==============================================================
    citations = run.get("citations")
    if isinstance(citations, list) and len(citations) > 0:
        for index, citation in enumerate(citations):
            if not isinstance(citation, dict):
                continue
            chunk_ids = citation.get("chunk_ids") or [""]
            row = {
                "rank": index + 1,
                "eid": citation.get("eid"),
                "chunk_id": chunk_ids[0],
                "doc_id": citation.get("doc_id") or doc_id_of(chunk_ids[0]),
                "doc_title": citation.get("doc_title"),
                "page": citation.get("page_from"),
                "score": None,
                "keep": True,
                "cited": True,
                "text": None,
            }
            rows.append(row)
        return {"raw_recorded": False, "source": "citations", "rows": rows}

    return {"raw_recorded": False, "source": "none", "rows": rows}


#----------------------------------------------------------------------
# Verify 결과(문장별 판정) 꺼내기 (US2)
# -in : spans = get_run 의 spans
# -out: verify:dict = {"recorded": verify span 이 있는지, "verdict": 'pass'|…, "sentences": [{"text","cited","p","ok"}, …]}
#----------------------------------------------------------------------
def build_verify(spans:list)->dict:
    verify_span = None
    for span in spans:
        if span.get("stage") == "verify" and isinstance(span.get("output"), dict):
            verify_span = span          # 여러 번이면 마지막 것
    if verify_span is None:
        return {"recorded": False, "verdict": None, "sentences": []}

    output = verify_span["output"]
    sentences:list = []
    for sentence in output.get("sentences") or []:
        if not isinstance(sentence, dict):
            continue
        sentences.append({"text": sentence.get("text"), "cited": sentence.get("cited") or [],
                          "p": sentence.get("p"), "ok": sentence.get("ok")})
    return {"recorded": True, "verdict": output.get("verdict"), "sentences": sentences}


#----------------------------------------------------------------------
# 백분위수 (numpy.percentile 기본 방식 'linear' 과 같은 값) => numpy 없이 계산
# -in : values = [5.0, 1.0, 9.0], q = 0~100 (50 = 중앙값, 95 = p95)
# -out: value:float | None (값이 없을 때)
#----------------------------------------------------------------------
def percentile(values:list, q:float)->float|None:
    assert 0 <= q <= 100, f'q is wrong:{q}'
    if len(values) == 0:
        return None

    # 1) 정렬
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    # 2) 위치 = (개수-1) × q/100 — 정수가 아니면 앞뒤 값을 선형으로 섞음
    position = (len(sorted_values) - 1) * q / 100.0
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    lower_value = float(sorted_values[lower_index])
    upper_value = float(sorted_values[upper_index])
    fraction = position - lower_index
    return lower_value + (upper_value - lower_value) * fraction


#----------------------------------------------------------------------
# 단계 지표 요약 — 기간 안의 stage_metrics 를 (stage, name) 별로 묶어 건수 · p50 · p95 · 평균 · 실패 수 (US3, FR-007)
# => 시계열 컬렉션이라 ts 범위 조건이 빠르다. 값은 커서로 흘려 읽으며 파이썬에서 모음 (문서 16MB 제한을 피하려고 $push 안 씀)
# -in : db = pymongo Database, since = datetime, until = datetime (포함 안 함)
# -out: rows:list = [{"stage","name","count","p50_ms","p95_ms","avg_ms","errors"}, …] (stage · name 순)
#----------------------------------------------------------------------
def stage_summary(db, since:datetime, until:datetime)->list:
    assert db is not None, f'db is empty'
    assert since is not None and until is not None, f'since · until is empty'

    # 1) 기간 안 지표를 (stage, name) 별로 모으기
    durations_by_key:dict = {}
    errors_by_key:dict = {}
    query = {"ts": {"$gte": since, "$lt": until}}
    projection = {"_id": 0, "m": 1, "duration_ms": 1}
    for metric in db.stage_metrics.find(query, projection, batch_size=5000):
        meta = metric.get("m") or {}
        key = (meta.get("stage", ""), meta.get("name", ""))
        if key not in durations_by_key:
            durations_by_key[key] = []
            errors_by_key[key] = 0
        duration = metric.get("duration_ms")
        if isinstance(duration, (int, float)):
            durations_by_key[key].append(float(duration))
        if meta.get("status") == "error":
            errors_by_key[key] += 1

    # 2) 묶음마다 통계
    rows:list = []
    for key in sorted(durations_by_key):
        durations = durations_by_key[key]
        p50 = percentile(values=durations, q=50)
        p95 = percentile(values=durations, q=95)
        average = None
        if len(durations) > 0:
            average = sum(durations) / len(durations)
        rows.append({
            "stage": key[0],
            "name": key[1],
            "count": len(durations),
            "p50_ms": round(p50, 2) if p50 is not None else None,
            "p95_ms": round(p95, 2) if p95 is not None else None,
            "avg_ms": round(average, 2) if average is not None else None,
            "errors": errors_by_key[key],
        })
    return rows
