#----------------------------------------------------------------------
# AR-006 운영 콘솔 목록 응답 시간 측정 (SC-002 : obs run 10만 건에서 첫 화면 1초 안, 로컬)
# - 하는 일 : 시험 obs DB 에 run 10만 건(obs.py 인덱스 포함)을 넣고 GET /api/runs 첫 쪽을 조건별로 잰다
#     기본(최신순) · 경로+상태 · 느린 순 · 최소 시간 · 사용자 · 기간
# - 오래 걸려서(10만 건 넣기 · 인덱스 · 지우기) 기본은 건너뜀 → ARAG_CONSOLE_PERF=1 일 때만 돈다
# - 필요 : fastapi · httpx (console 선택 설치) + MongoDB
# - 시험 DB : agentic_rag_obs_test_ar006_bulk (끝나면 지움, 운영 obs DB 는 건드리지 않음)
# - 실행 : cd AgenticRAG && ARAG_CONSOLE_PERF=1 .venv/bin/python -m pytest tests/test_console_perf.py -q -s
#----------------------------------------------------------------------
import os
import random
import time
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("fastapi")      # console 선택 설치가 없으면 건너뜀
pytest.importorskip("httpx")

from fastapi.testclient import TestClient            # noqa: E402
from pymongo import MongoClient                      # noqa: E402

from arag_adapters.obs import ensure_obs_schema      # noqa: E402
from arag_app.console.server import create_app       # noqa: E402
from fixtures_obs import MONGO_URI, mongo_ready      # noqa: E402

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
BULK_DB = "agentic_rag_obs_test_ar006_bulk"     # 10만 건 전용 시험 DB
RUN_COUNT = 100_000                             # 넣을 run 수 (SC-002 규모)
INSERT_BATCH = 5_000                            # 한 번에 넣을 건수
LIMIT_SEC = 1.0                                 # 첫 화면 응답 상한(초)

SKIP_REASON = mongo_ready()
if os.environ.get("ARAG_CONSOLE_PERF", "") != "1":
    SKIP_REASON = "ARAG_CONSOLE_PERF=1 일 때만 (10만 건 넣기가 오래 걸림)"
pytestmark = pytest.mark.skipif(SKIP_REASON != "", reason=SKIP_REASON)


#----------------------------------------------------------------------
# run 10만 건 넣기 => 경로 4종 · 상태 3종 · 사용자 50명 · 지난 60일에 고르게, 총 시간 0.5~30초
# -in : db = 시험 DB
# -out: now:datetime = 기준 시각
#----------------------------------------------------------------------
def seed_bulk(db)->datetime:
    assert db.name == BULK_DB, f'시험 DB 가 아님:{db.name}'
    ensure_obs_schema(db)                       # 운영과 같은 인덱스 (시험의 핵심 — 인덱스를 타는지)
    random_gen = random.Random(6)               # 씨앗 고정
    now = datetime.now(timezone.utc).replace(microsecond=0)
    routes = ["simple", "complex", "search", "get_source"]
    statuses = ["ok", "ok", "ok", "ok", "error", "timeout"]

    batch:list = []
    for index in range(RUN_COUNT):
        created_at = now - timedelta(seconds=random_gen.uniform(0, 60 * 86400))
        batch.append({
            "_id": f'r_bulk_{index:07d}',
            "kind": "ask", "created_at": created_at, "keep": True, "level": "summary",
            "question": f'시험 질문 {index} 경조휴가는 며칠인가요?', "route": random_gen.choice(routes),
            "status": random_gen.choice(statuses), "user": {"id": f'u{index % 50}', "groups": ["all"]},
            "timings_ms": {"total": round(random_gen.uniform(500, 30000), 1)},
            "answer": "답 " * 50,
        })
        if len(batch) >= INSERT_BATCH:
            db.runs.insert_many(batch, ordered=False)
            batch = []
    if len(batch) > 0:
        db.runs.insert_many(batch, ordered=False)
    return now


#----------------------------------------------------------------------
# 시험 DB 준비 · 정리
#----------------------------------------------------------------------
@pytest.fixture(scope="module")
def bulk_client():
    writer_client = MongoClient(MONGO_URI, tz_aware=True)
    writer_client.drop_database(BULK_DB)
    start_time = time.time()
    now = seed_bulk(writer_client[BULK_DB])
    print(f'\n*run {RUN_COUNT}건 넣기:{time.time() - start_time:.1f}초')

    reader_client = MongoClient(MONGO_URI, tz_aware=True)
    settings = {"mongo_uri": MONGO_URI, "obs_db": BULK_DB, "page_size": 50, "stage_days": 7}
    with TestClient(create_app(settings=settings, db=reader_client[BULK_DB])) as client:
        yield client, now

    reader_client.close()
    writer_client.drop_database(BULK_DB)
    writer_client.close()


#----------------------------------------------------------------------
# 첫 쪽 응답 시간 재기 (같은 요청 3번 중 가장 느린 값 — 첫 요청의 캐시 효과를 빼지 않으려고 최댓값)
# -in : client, params = 거르기
# -out: (slowest_sec:float, body:dict)
#----------------------------------------------------------------------
def time_first_page(client, params:dict)->tuple:
    slowest_sec = 0.0
    body = {}
    for _ in range(3):
        start_time = time.perf_counter()
        response = client.get("/api/runs", params=params)
        elapsed = time.perf_counter() - start_time
        assert response.status_code == 200
        body = response.json()
        if elapsed > slowest_sec:
            slowest_sec = elapsed
    return slowest_sec, body


@pytest.mark.parametrize("label, params", [
    ("기본(최신순)", {}),
    ("경로+상태", {"route": "complex", "status": "error"}),
    ("느린 순", {"sort": "slow"}),
    ("최소 20초", {"min_ms": 20000}),
    ("사용자", {"user": "u7"}),
    ("느린 순+경로", {"sort": "slow", "route": "simple"}),
])
def test_first_page_under_one_second(bulk_client, label, params):
    client, _ = bulk_client
    slowest_sec, body = time_first_page(client=client, params=params)
    print(f'*{label}: {slowest_sec * 1000:.0f} ms, 전체 {body["total"]}건, 첫 쪽 {len(body["items"])}줄')
    assert len(body["items"]) == 50
    assert slowest_sec < LIMIT_SEC


def test_period_first_page(bulk_client):
    client, now = bulk_client
    params = {"since": (now - timedelta(days=7)).isoformat(), "until": now.isoformat()}
    slowest_sec, body = time_first_page(client=client, params=params)
    print(f'*기간 7일: {slowest_sec * 1000:.0f} ms, 전체 {body["total"]}건')
    assert slowest_sec < LIMIT_SEC
