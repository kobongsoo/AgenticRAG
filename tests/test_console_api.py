#----------------------------------------------------------------------
# AR-006 운영 콘솔 API 시험 (FastAPI TestClient)
# - 확인 : 1) GET /api/runs 목록 · 거르기 · 정렬 · 쪽, 잘못된 값 400
#          2) GET /api/runs/{id} 상세 (span 순서 · level=off), 없는 id 404
#          3) 쓰기 메서드(POST · PUT · PATCH · DELETE) 는 405
#          4) US2 : summary run 은 원문 없음, full run 은 근거 원문 · Verify · payload
#          5) US3 : GET /api/stages 단계 지표
#          6) 화면 파일 · 보안 머리글(CSP), obs DB 가 죽어도 서버는 살아 있고 오류 한 줄
#          7) 모든 엔드포인트를 불러도 MongoDB 쓰기 명령 0건 (SC-003)
# - 필요 : fastapi · httpx (선택 설치 console) + MongoDB — 없으면 건너뜀 (SC-004 : 선택 설치 없이도 pytest 통과)
# - 시험 DB : agentic_rag_obs_test_ar006 (끝나면 지움)
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_console_api.py -q
#----------------------------------------------------------------------
from datetime import timedelta

import pytest

pytest.importorskip("fastapi")      # console 선택 설치가 없으면 이 파일은 건너뜀
pytest.importorskip("httpx")        # TestClient 가 씀

from fastapi.testclient import TestClient   # noqa: E402  (선택 설치 확인 뒤에 가져옴)
from pymongo import MongoClient             # noqa: E402

from arag_app.console.server import create_app   # noqa: E402
from fixtures_obs import (HTML_TEXT, MONGO_URI, RUN_EXPIRED, RUN_FULL, RUN_OFF, RUN_SUMMARY,  # noqa: E402
                          TEST_OBS_DB, WriteWatcher, drop_obs, mongo_ready, seed_obs)

#----------------------------------------------------------------------
# MongoDB 가 없으면 이 파일 시험 전체를 건너뜀
#----------------------------------------------------------------------
SKIP_REASON = mongo_ready()
pytestmark = pytest.mark.skipif(SKIP_REASON != "", reason=SKIP_REASON)

# 시험용 콘솔 설정 (console_settings 결과 모양)
TEST_SETTINGS = {"host": "127.0.0.1", "port": 8090, "page_size": 50, "allow_remote": False,
                 "mongo_uri": MONGO_URI, "obs_db": TEST_OBS_DB, "stage_days": 7}


#----------------------------------------------------------------------
# 시험 obs DB 준비 (모듈 한 번) => 기록 넣고, 쓰기 감시기가 달린 읽기 클라이언트로 앱을 만듦
# -out: (client:TestClient, watcher:WriteWatcher, info:dict)
#----------------------------------------------------------------------
@pytest.fixture(scope="module")
def console():
    writer_client = MongoClient(MONGO_URI, tz_aware=True)       # 준비 · 정리용 (쓰기는 여기서만)
    drop_obs(writer_client)
    info = seed_obs(writer_client[TEST_OBS_DB])

    watcher = WriteWatcher()
    reader_client = MongoClient(MONGO_URI, tz_aware=True, event_listeners=[watcher])
    app = create_app(settings=TEST_SETTINGS, db=reader_client[TEST_OBS_DB])
    with TestClient(app) as client:
        yield client, watcher, info

    reader_client.close()
    drop_obs(writer_client)
    writer_client.close()


#----------------------------------------------------------------------
# 목록 응답에서 run id 만
#----------------------------------------------------------------------
def ids_of(body:dict)->list:
    return [item["run_id"] for item in body["items"]]     # 목록 줄마다 run_id 만 모음


#==============================================================
# 1) 목록
#==============================================================
def test_runs_list(console):
    client, _, _ = console
    response = client.get("/api/runs")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 4
    assert ids_of(body) == [RUN_EXPIRED, RUN_OFF, RUN_FULL, RUN_SUMMARY]
    assert body["size"] == 50                                   # [console].page_size 기본값


def test_runs_list_filters(console):
    client, _, info = console
    assert ids_of(client.get("/api/runs", params={"route": "complex"}).json()) == [RUN_FULL]
    assert ids_of(client.get("/api/runs", params={"status": "error"}).json()) == [RUN_EXPIRED]
    assert ids_of(client.get("/api/runs", params={"user": "u1"}).json()) == [RUN_EXPIRED]
    assert ids_of(client.get("/api/runs", params={"min_ms": 5000}).json()) == [RUN_EXPIRED, RUN_FULL]
    assert ids_of(client.get("/api/runs", params={"sort": "slow", "size": 2}).json()) == [RUN_EXPIRED, RUN_FULL]
    assert ids_of(client.get("/api/runs", params={"page": 2, "size": 3}).json()) == [RUN_SUMMARY]

    # 기간 — ISO 시각(UTC 표시 포함)으로
    since = (info["now"] - timedelta(minutes=3, seconds=30)).isoformat()
    until = (info["now"] - timedelta(minutes=1, seconds=30)).isoformat()
    body = client.get("/api/runs", params={"since": since, "until": until}).json()
    assert ids_of(body) == [RUN_OFF, RUN_FULL]


def test_runs_list_bad_params(console):
    client, _, _ = console
    assert client.get("/api/runs", params={"sort": "drop"}).status_code == 400
    assert client.get("/api/runs", params={"since": "어제"}).status_code == 400
    assert client.get("/api/runs", params={"min_ms": "abc"}).status_code == 422    # 숫자 아님 (FastAPI 검증)


#==============================================================
# 2) 상세
#==============================================================
def test_run_detail(console):
    client, _, _ = console
    body = client.get(f'/api/runs/{RUN_SUMMARY}').json()
    assert body["run"]["run_id"] == RUN_SUMMARY
    assert body["level"] == "summary"
    assert [span["name"] for span in body["spans"]] == ["version", "retrieve", "rerank", "analyze", "generate"]


def test_run_detail_level_off(console):
    client, _, _ = console
    body = client.get(f'/api/runs/{RUN_OFF}').json()
    assert body["level"] == "off"
    assert body["spans"] == []


def test_run_detail_missing(console):
    client, _, _ = console
    response = client.get("/api/runs/r_없는_id")
    assert response.status_code == 404
    assert "없" in response.json()["detail"]
    assert client.get("/api/runs/r_없는_id/payloads").status_code == 404


#==============================================================
# 3) 쓰기 메서드 405 (FR-004)
#==============================================================
@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
@pytest.mark.parametrize("path", ["/api/runs", f'/api/runs/{RUN_FULL}', f'/api/runs/{RUN_FULL}/payloads', "/api/stages"])
def test_write_methods_not_allowed(console, method, path):
    client, _, _ = console
    response = client.request(method, path, json={"status": "ok"})
    assert response.status_code == 405


#==============================================================
# 4) US2 — 답 · 근거 · Verify · payload
#==============================================================
def test_summary_run_has_no_raw_text(console):
    client, _, _ = console
    body = client.get(f'/api/runs/{RUN_SUMMARY}').json()
    evidence = body["evidence"]
    assert evidence["raw_recorded"] is False
    assert len(evidence["rows"]) == 3
    for row in evidence["rows"]:
        assert row["text"] is None                      # 원문은 기록 안 됨
    assert body["verify"]["recorded"] is False
    payloads = client.get(f'/api/runs/{RUN_SUMMARY}/payloads').json()
    assert payloads["recorded"] is False and payloads["items"] == []


def test_full_run_has_evidence_verify_payloads(console):
    client, _, _ = console
    body = client.get(f'/api/runs/{RUN_FULL}').json()
    assert body["run"]["answer"].startswith("본인 결혼은 5일")
    evidence = body["evidence"]
    assert evidence["raw_recorded"] is True
    assert [row["rank"] for row in evidence["rows"]] == [1, 2, 3]
    assert evidence["rows"][0]["text"] == HTML_TEXT     # API 는 글 그대로 (화면이 textContent 로 넣음)
    assert len(evidence["rows"][1]["text"]) == 300
    assert body["verify"]["verdict"] == "pass"
    assert len(body["verify"]["sentences"]) == 2

    payloads = client.get(f'/api/runs/{RUN_FULL}/payloads').json()
    assert payloads["recorded"] is True and payloads["expired"] is False
    assert len(payloads["items"]) == 2

    expired = client.get(f'/api/runs/{RUN_EXPIRED}/payloads').json()
    assert expired["expired"] is True


#==============================================================
# 5) US3 — 단계 지표
#==============================================================
def test_stages(console):
    client, _, info = console
    since = (info["now"] - timedelta(days=2)).isoformat()
    until = (info["now"] + timedelta(minutes=1)).isoformat()
    body = client.get("/api/stages", params={"since": since, "until": until}).json()
    names = [(row["stage"], row["name"]) for row in body["rows"]]     # 묶음 이름만
    assert names == [("generate", "generate"), ("retrieve", "retrieve")]
    counts = [row["count"] for row in body["rows"]]
    assert counts == [40, 60]
    assert body["rows"][0]["errors"] == 5

    # 기간을 안 주면 [console].stage_days(7일) 기본
    default_body = client.get("/api/stages").json()
    assert default_body["days"] == 7
    assert len(default_body["rows"]) == 2


#==============================================================
# 6) 화면 · 보안 머리글 · 상태
#==============================================================
def test_index_and_static(console):
    client, _, _ = console
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "console.js" in response.text
    assert "default-src 'self'" in response.headers["content-security-policy"]     # 바깥 스크립트 · 인라인 스크립트 막음
    assert response.headers["x-content-type-options"] == "nosniff"
    assert client.get("/static/console.js").status_code == 200
    assert client.get("/docs").status_code == 404           # API 문서 화면은 끔 (공격 면 줄임)


def test_health(console):
    client, _, _ = console
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["db"] == TEST_OBS_DB


def test_db_down_keeps_server_alive():
    # 아무도 안 듣는 포트 → 연결 실패. 서버는 503 + 오류 한 줄, 죽지 않음
    dead_client = MongoClient("mongodb://127.0.0.1:1/?directConnection=true", serverSelectionTimeoutMS=200)
    app = create_app(settings=TEST_SETTINGS, db=dead_client[TEST_OBS_DB])
    with TestClient(app) as client:
        response = client.get("/api/runs")
        assert response.status_code == 503
        assert "obs DB" in response.json()["detail"]
        health = client.get("/api/health").json()
        assert health["ok"] is False and health["error"] != ""
        assert client.get("/").status_code == 200           # 화면은 그대로 뜸
    dead_client.close()


#==============================================================
# 7) 읽기 전용 (SC-003) — 앞 시험들이 모든 엔드포인트를 불렀음. 이 파일 마지막에 확인
#==============================================================
def test_zz_no_write_commands(console):
    client, watcher, _ = console
    client.get(f'/api/runs/{RUN_EXPIRED}')
    client.get(f'/api/runs/{RUN_FULL}/payloads')
    client.get("/api/stages")
    assert len(watcher.commands) > 0
    assert watcher.writes() == []
