#----------------------------------------------------------------------
# 운영 콘솔 1단계 HTTP 서버 (AR-006) — obs 실행 기록을 읽기 전용 JSON API + 정적 화면으로 내놓음
# - 설치 : uv pip install -e "packages/arag_app[console]"   (fastapi==0.165.1 · uvicorn==0.55.0)
# - 실행 : python -m arag_app console  → http://127.0.0.1:8090/  (직접 띄울 일은 없음, CLI 가 create_app 을 부름)
# - API (모두 GET — 쓰기 라우트가 없어서 POST · PUT · PATCH · DELETE 는 FastAPI 가 405 로 돌려줌, FR-004)
#     GET /api/runs?route=&status=&user=&kind=&since=&until=&min_ms=&sort=recent|slow&page=1&size=50
#     GET /api/runs/{run_id}              → run + spans(시간 순) + evidence(근거 표) + verify(문장 판정) + level
#     GET /api/runs/{run_id}/payloads     → 원문 payload (level=full 일 때만, 없으면 expired)
#     GET /api/stages?since=&until=&days= → 단계별 건수 · p50 · p95 · 평균 · 실패 수
#     GET /api/health                     → obs DB 연결 상태 + 화면 기본값(page_size · stage_days)
#     GET /  · /static/*                  → 화면 (index.html · console.js · console.css)
# - 안전 : obs DB 에 읽기만(obs_query.py), 색인 DB 는 열지 않음, 화면은 값을 textContent 로만 넣음,
#          CSP 로 바깥 · 인라인 스크립트 금지, API 문서(/docs) 끔
# - 출처 : https://fastapi.tiangolo.com/ko/
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.console.server import create_app
# app = create_app(settings={"mongo_uri": "mongodb://127.0.0.1:27017/?directConnection=true",
#                            "obs_db": "agentic_rag_obs", "page_size": 50, "stage_days": 7})
# import uvicorn; uvicorn.run(app, host="127.0.0.1", port=8090)
#--------------------------------------------------------------------------------
import os
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, HTTPException, Request      # pip install fastapi==0.165.1
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pymongo import MongoClient                          # pip install pymongo
from pymongo.errors import PyMongoError

from arag_adapters.obs_query import (build_evidence, build_verify, get_payloads, get_run, list_runs, ping_obs,
                                     stage_summary, SORT_CHOICES)

__all__ = ["create_app", "parse_time"]   # 내보낼 이름

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")   # 화면 파일 폴더
MONGO_TIMEOUT_MS = 3000         # obs DB 가 죽어 있으면 3초 안에 포기하고 503 (화면이 오래 멈추지 않게)
MAX_STAGE_DAYS = 400            # 단계 지표 기간 상한(일) — stage_metrics 보존 기간([obs].metrics_retention_days)과 같게

# 모든 응답에 붙이는 보안 머리글
#   => CSP : 스크립트 · 스타일 · 연결은 이 서버 것만, 인라인 스크립트 · 플러그인 · 다른 사이트 안에 넣기 금지
#      (기록 원문에 <script> 가 있어도 화면은 textContent 로만 넣지만, 혹시 실수가 있어도 실행되지 않게 한 겹 더)
SECURITY_HEADERS = {
    "Content-Security-Policy": ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                                "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
                                "form-action 'none'"),
    "X-Content-Type-Options": "nosniff",        # 파일 형식을 브라우저가 추측하지 않게
    "Referrer-Policy": "no-referrer",           # 다른 곳으로 run id 가 든 주소를 흘리지 않게
    "X-Frame-Options": "DENY",                  # 옛 브라우저용 — 다른 페이지 안에 못 넣게
}


#----------------------------------------------------------------------
# 화면에서 받은 시각 글자 → UTC datetime
#   => '2026-12-18' (그날 0시), '2026-12-18T09:30' (브라우저 datetime-local), '2026-12-18T00:30:00+00:00' (ISO)
#   => 시간대 표시가 없으면 이 컴퓨터 시간(KST)으로 보고 UTC 로 바꿈 (obs 의 created_at · ts 는 UTC)
# -in : text = '2026-12-18T09:30'
# -out: value:datetime | None (빈 글자)  — 형식이 틀리면 ValueError
#----------------------------------------------------------------------
def parse_time(text:str)->datetime|None:
    if text is None or text.strip() == "":
        return None
    cleaned = text.strip()
    if cleaned.endswith("Z"):                   # 'Z'(UTC) 표기는 fromisoformat 이 판마다 달라서 +00:00 으로
        cleaned = cleaned[:-1] + "+00:00"
    value = datetime.fromisoformat(cleaned)     # 틀리면 ValueError
    if value.tzinfo is None:
        value = value.astimezone()              # 시간대 없음 → 이 컴퓨터 시간대로 봄
    return value.astimezone(timezone.utc)


#----------------------------------------------------------------------
# 시각 글자 읽기 — 틀리면 400 (한국어 안내)
# -in : name = 'since', text = '2026-12-18'
# -out: datetime | None
#----------------------------------------------------------------------
def parse_time_or_400(name:str, text:str)->datetime|None:
    try:
        return parse_time(text)
    except ValueError:
        raise HTTPException(status_code=400,
                            detail=f'{name} 시각 형식이 틀렸습니다:{text} (예: 2026-12-18 또는 2026-12-18T09:30)')


#----------------------------------------------------------------------
# obs DB 오류 → 503 (화면에 한 줄로 보여 줄 한국어 문구)
# -in : error = PyMongoError
# -out: HTTPException
#----------------------------------------------------------------------
def db_error(error:Exception)->HTTPException:
    print(f'[error]console=>obs DB 오류:{type(error).__name__}: {error}'[:500])
    return HTTPException(status_code=503, detail=f'obs DB 연결 실패: {type(error).__name__} (MongoDB 가 떠 있는지 확인)')


#----------------------------------------------------------------------
# 콘솔 앱 만들기
# -in : settings = console_settings() 결과 {"mongo_uri","obs_db","page_size","stage_days",…}
# -option : db = 이미 만든 pymongo Database (시험에서 쓰기 감시 클라이언트를 넣을 때). None 이면 settings 로 만듦 (default=None)
# -out: app:FastAPI
#----------------------------------------------------------------------
def create_app(settings:dict, db=None)->FastAPI:
    assert settings, f'settings is empty'

    #==============================================================
    # 1) obs DB 연결 (읽기만 씀 — 쓰기 함수는 이 파일 어디에서도 부르지 않음)
    #==============================================================
    if db is None:
        assert settings.get("mongo_uri"), f'mongo_uri is empty'
        client = MongoClient(settings["mongo_uri"], tz_aware=True, serverSelectionTimeoutMS=MONGO_TIMEOUT_MS,
                             appname="arag-console")     # appname : MongoDB 로그에서 콘솔 접속을 알아보게
        db = client[settings["obs_db"]]

    page_size_default = int(settings.get("page_size", 50))
    stage_days_default = int(settings.get("stage_days", 7))

    #==============================================================
    # 2) 앱 — API 문서 화면(/docs · /redoc · /openapi.json)은 끔 (로컬 도구라 필요 없고 공격 면만 늘어남)
    #==============================================================
    app = FastAPI(title="AgenticRAG 운영 콘솔", docs_url=None, redoc_url=None, openapi_url=None)

    #------------------------------------------------------------------
    # 모든 응답에 보안 머리글 + API 는 캐시 안 함 (방금 들어온 기록이 바로 보이게)
    #------------------------------------------------------------------
    @app.middleware("http")
    async def add_security_headers(request:Request, call_next):
        response = await call_next(request)
        for header_name, header_value in SECURITY_HEADERS.items():
            response.headers[header_name] = header_value
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    #------------------------------------------------------------------
    # 화면 — index.html, 나머지 파일은 /static
    #------------------------------------------------------------------
    @app.get("/")
    def index_page():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"), media_type="text/html; charset=utf-8")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    #------------------------------------------------------------------
    # 연결 상태 + 화면 기본값
    # -out: {"ok": bool, "error": str, "db": obs DB 이름, "page_size", "stage_days"}
    #------------------------------------------------------------------
    @app.get("/api/health")
    def health():
        ok, message = ping_obs(db)
        return {"ok": ok, "error": message, "db": db.name, "page_size": page_size_default,
                "stage_days": stage_days_default}

    #------------------------------------------------------------------
    # run 목록 (FR-001)
    # -in : route · status · user · kind = 거르기 글자, since · until = 시각 글자, min_ms = 최소 총 시간
    # -in : sort = 'recent' | 'slow', page = 1부터, size = 한 쪽 줄 수 (없으면 [console].page_size)
    # -out: {"total","page","size","items":[…]}
    #------------------------------------------------------------------
    @app.get("/api/runs")
    def runs_list(route:str="", status:str="", user:str="", kind:str="", since:str="", until:str="",
                  min_ms:float|None=None, sort:str="recent", page:int=1, size:int|None=None):
        if sort not in SORT_CHOICES:
            raise HTTPException(status_code=400, detail=f'sort 값이 틀렸습니다:{sort} (recent | slow)')
        since_time = parse_time_or_400(name="since", text=since)
        until_time = parse_time_or_400(name="until", text=until)
        if size is None:
            size = page_size_default

        try:
            return list_runs(db=db, route=route, status=status, user=user, kind=kind, since=since_time,
                             until=until_time, min_ms=min_ms, sort=sort, page=page, size=size)
        except PyMongoError as e:
            raise db_error(e)

    #------------------------------------------------------------------
    # run 상세 (FR-002 · FR-003) => run + spans + 근거 표 + Verify
    # -in : run_id = 'r_20261218_…'
    # -out: {"run","spans","level","evidence","verify"} | 없으면 404
    #------------------------------------------------------------------
    @app.get("/api/runs/{run_id}")
    def run_detail(run_id:str):
        try:
            detail = get_run(db=db, run_id=run_id)
        except PyMongoError as e:
            raise db_error(e)
        if detail is None:
            raise HTTPException(status_code=404, detail=f'run 이 없습니다:{run_id} (보존 기간이 지나 지워졌을 수 있음)')

        detail["evidence"] = build_evidence(run=detail["run"], spans=detail["spans"])
        detail["verify"] = build_verify(spans=detail["spans"])
        return detail

    #------------------------------------------------------------------
    # run 원문 payload (level=full 일 때만, 14일 보존)
    # -in : run_id
    # -out: {"level","recorded","expired","items"} | 없으면 404
    #------------------------------------------------------------------
    @app.get("/api/runs/{run_id}/payloads")
    def run_payloads(run_id:str):
        try:
            result = get_payloads(db=db, run_id=run_id)
        except PyMongoError as e:
            raise db_error(e)
        if result is None:
            raise HTTPException(status_code=404, detail=f'run 이 없습니다:{run_id}')
        return result

    #------------------------------------------------------------------
    # 단계 지표 (US3, FR-007)
    # -in : since · until = 시각 글자 (없으면 지금부터 days 일 전 ~ 지금), days = 기간(일, 없으면 [console].stage_days)
    # -out: {"since","until","days","rows":[{"stage","name","count","p50_ms","p95_ms","avg_ms","errors"}, …]}
    #------------------------------------------------------------------
    @app.get("/api/stages")
    def stages(since:str="", until:str="", days:int|None=None):
        # 1) 기간 정하기
        if days is None:
            days = stage_days_default
        if days < 1:
            days = 1
        if days > MAX_STAGE_DAYS:
            days = MAX_STAGE_DAYS
        until_time = parse_time_or_400(name="until", text=until)
        if until_time is None:
            until_time = datetime.now(timezone.utc)
        since_time = parse_time_or_400(name="since", text=since)
        if since_time is None:
            since_time = until_time - timedelta(days=days)
        if since_time >= until_time:
            raise HTTPException(status_code=400, detail='since 가 until 보다 앞이어야 합니다')

        # 2) 요약
        try:
            rows = stage_summary(db=db, since=since_time, until=until_time)
        except PyMongoError as e:
            raise db_error(e)
        return {"since": since_time.isoformat(), "until": until_time.isoformat(), "days": days, "rows": rows}

    return app
