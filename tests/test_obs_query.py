#----------------------------------------------------------------------
# AR-006 obs 기록 읽기 모듈(arag_adapters.obs_query) 시험
# - 확인 : 1) run 목록 최신순 · 느린 순 · 경로 · 상태 · 사용자 · 종류 · 기간 · 최소 시간 거르기 · 쪽 나누기
#          2) run 상세 span 이 시작 시각 순, level=off run 은 span 0건
#          3) payload : full 은 있음, 만료(full 인데 없음) 표시, summary 는 '기록 안 됨'
#          4) 근거 : full 은 원문 앞 300자, summary 는 원문 없이 doc · 점수만 / Verify 문장 판정
#          5) 단계 지표 p50 · p95 가 numpy 계산과 같음, 실패 수 (US3)
#          6) 쓰기 명령 0건 (SC-003)
# - 필요 : MongoDB(127.0.0.1:27017) — 없으면 건너뜀. fastapi 는 필요 없음
# - 시험 DB : agentic_rag_obs_test_ar006 (끝나면 지움)
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_obs_query.py -q
#----------------------------------------------------------------------
from datetime import timedelta

import pytest
from pymongo import MongoClient

from arag_adapters.obs_query import (build_evidence, build_verify, get_payloads, get_run, list_runs, percentile,
                                     stage_summary)
from fixtures_obs import (HTML_TEXT, MONGO_URI, RUN_EXPIRED, RUN_FULL, RUN_OFF, RUN_SUMMARY, TEST_OBS_DB,
                          WriteWatcher, drop_obs, mongo_ready, seed_obs)

#----------------------------------------------------------------------
# MongoDB 가 없으면 이 파일 시험 전체를 건너뜀
#----------------------------------------------------------------------
SKIP_REASON = mongo_ready()
pytestmark = pytest.mark.skipif(SKIP_REASON != "", reason=SKIP_REASON)


#----------------------------------------------------------------------
# 시험 obs DB 준비 (모듈 한 번) => 기록 넣고, 끝나면 DB 지움
# -out: (db, info) = 읽기용 Database, seed_obs 가 돌려준 정보
#----------------------------------------------------------------------
@pytest.fixture(scope="module")
def obs_db():
    writer_client = MongoClient(MONGO_URI, tz_aware=True)     # 준비 · 정리용 (쓰기는 여기서만)
    drop_obs(writer_client)
    info = seed_obs(writer_client[TEST_OBS_DB])

    reader_client = MongoClient(MONGO_URI, tz_aware=True)     # 시험 대상이 쓰는 읽기용
    yield reader_client[TEST_OBS_DB], info

    reader_client.close()
    drop_obs(writer_client)
    writer_client.close()


#----------------------------------------------------------------------
# 목록 결과에서 run id 만 뽑기
#----------------------------------------------------------------------
def ids_of(result:dict)->list:
    return [item["run_id"] for item in result["items"]]     # 목록 줄마다 run_id 만 모음


#==============================================================
# 1) run 목록
#==============================================================
def test_list_runs_recent_first(obs_db):
    db, _ = obs_db
    result = list_runs(db=db)
    assert result["total"] == 4
    assert ids_of(result) == [RUN_EXPIRED, RUN_OFF, RUN_FULL, RUN_SUMMARY]     # 최신순
    first = result["items"][0]
    assert first["total_ms"] == 9000.0
    assert first["user_id"] == "u1"
    assert first["question"] == "사내 와이파이 비번 뭐야?"
    assert "answer" not in first            # 목록에는 답 원문을 싣지 않음 (가볍게)


def test_list_runs_slow_first(obs_db):
    db, _ = obs_db
    result = list_runs(db=db, sort="slow")
    assert ids_of(result) == [RUN_EXPIRED, RUN_FULL, RUN_SUMMARY, RUN_OFF]     # 총 시간 큰 순


def test_list_runs_filters(obs_db):
    db, info = obs_db
    assert ids_of(list_runs(db=db, route="complex")) == [RUN_FULL]
    assert ids_of(list_runs(db=db, status="error")) == [RUN_EXPIRED]
    assert ids_of(list_runs(db=db, user="u1")) == [RUN_EXPIRED]
    assert ids_of(list_runs(db=db, kind="eval")) == [RUN_EXPIRED]
    assert ids_of(list_runs(db=db, route="simple", status="ok")) == [RUN_OFF, RUN_SUMMARY]
    assert ids_of(list_runs(db=db, min_ms=5000)) == [RUN_EXPIRED, RUN_FULL]

    # 기간 : summary(4분 전) · full(3분 전) 사이만
    now = info["now"]
    since = now - timedelta(minutes=3, seconds=30)
    until = now - timedelta(minutes=1, seconds=30)
    assert ids_of(list_runs(db=db, since=since, until=until)) == [RUN_OFF, RUN_FULL]


def test_list_runs_paging(obs_db):
    db, _ = obs_db
    page2 = list_runs(db=db, page=2, size=2)
    assert page2["total"] == 4
    assert page2["page"] == 2 and page2["size"] == 2
    assert ids_of(page2) == [RUN_FULL, RUN_SUMMARY]
    assert ids_of(list_runs(db=db, page=3, size=2)) == []      # 넘어가면 빈 목록

    # 크기 상한 · 하한
    assert list_runs(db=db, size=100000)["size"] == 200
    assert list_runs(db=db, size=0)["size"] == 1


#==============================================================
# 2) run 상세
#==============================================================
def test_get_run_spans_in_order(obs_db):
    db, _ = obs_db
    detail = get_run(db=db, run_id=RUN_SUMMARY)
    assert detail["run"]["run_id"] == RUN_SUMMARY
    assert detail["level"] == "summary"
    names = [span["name"] for span in detail["spans"]]          # span 이름만 시작 순서대로
    assert names == ["version", "retrieve", "rerank", "analyze", "generate"]
    assert detail["spans"][2]["offset_ms"] == 150.0             # run 시작부터 몇 ms 뒤 (시간 막대 위치)
    assert detail["spans"][2]["depth"] == 1                     # retrieve 의 자식 → 한 칸 들여씀
    assert isinstance(detail["run"]["created_at"], str)         # 날짜는 ISO 글자로


def test_get_run_level_off_and_missing(obs_db):
    db, _ = obs_db
    detail = get_run(db=db, run_id=RUN_OFF)
    assert detail["level"] == "off"
    assert detail["spans"] == []
    assert get_run(db=db, run_id="r_없는_id") is None


#==============================================================
# 3) payload
#==============================================================
def test_payloads(obs_db):
    db, _ = obs_db
    full = get_payloads(db=db, run_id=RUN_FULL)
    assert full["recorded"] is True and full["expired"] is False
    assert [item["name"] for item in full["items"]] == ["generate", "verify"]

    expired = get_payloads(db=db, run_id=RUN_EXPIRED)
    assert expired["recorded"] is True and expired["expired"] is True and expired["items"] == []

    summary = get_payloads(db=db, run_id=RUN_SUMMARY)
    assert summary["recorded"] is False and summary["items"] == []
    assert summary["level"] == "summary"

    assert get_payloads(db=db, run_id="r_없는_id") is None


#==============================================================
# 4) 근거 · Verify
#==============================================================
def test_evidence_full_has_text(obs_db):
    db, _ = obs_db
    detail = get_run(db=db, run_id=RUN_FULL)
    evidence = build_evidence(run=detail["run"], spans=detail["spans"])
    assert evidence["raw_recorded"] is True
    assert len(evidence["rows"]) == 3
    first = evidence["rows"][0]
    assert first["rank"] == 1 and first["doc_id"] == "d_fc28" and first["page"] == 2 and first["score"] == 0.91
    assert first["text"] == HTML_TEXT                       # HTML 은 바꾸지 않고 그대로 (화면이 글자로만 넣음)
    assert len(evidence["rows"][1]["text"]) == 300          # 앞 300자로 자름


def test_evidence_summary_without_text(obs_db):
    db, _ = obs_db
    detail = get_run(db=db, run_id=RUN_SUMMARY)
    evidence = build_evidence(run=detail["run"], spans=detail["spans"])
    assert evidence["raw_recorded"] is False
    assert [row["chunk_id"] for row in evidence["rows"]] == ["d_fc28:3", "d_fc28:2", "d_bb22:5"]
    first = evidence["rows"][0]
    assert first["doc_id"] == "d_fc28" and first["score"] == 0.63 and first["text"] is None
    assert first["doc_title"] == "03.경조사지원규정" and first["page"] == 2 and first["cited"] is True   # 인용(citations)에서 채움
    assert evidence["rows"][2]["cited"] is False


def test_verify(obs_db):
    db, _ = obs_db
    full = get_run(db=db, run_id=RUN_FULL)
    verify = build_verify(spans=full["spans"])
    assert verify["recorded"] is True and verify["verdict"] == "pass"
    assert [sentence["ok"] for sentence in verify["sentences"]] == [True, False]

    summary = get_run(db=db, run_id=RUN_SUMMARY)
    assert build_verify(spans=summary["spans"])["recorded"] is False


#==============================================================
# 5) 단계 지표 (US3)
#==============================================================
def test_percentile_matches_numpy():
    numpy = pytest.importorskip("numpy")
    values = [5.0, 1.0, 9.0, 3.0, 7.5, 2.25, 8.0]
    for q in [0, 10, 50, 95, 100]:
        assert percentile(values=values, q=q) == pytest.approx(float(numpy.percentile(values, q)))
    assert percentile(values=[4.0], q=95) == 4.0
    assert percentile(values=[], q=50) is None


def test_stage_summary_matches_numpy(obs_db):
    numpy = pytest.importorskip("numpy")
    db, info = obs_db
    now = info["now"]
    rows = stage_summary(db=db, since=now - timedelta(days=2), until=now)

    rows_by_key:dict = {}
    for row in rows:
        rows_by_key[(row["stage"], row["name"])] = row
    assert set(rows_by_key) == {("retrieve", "retrieve"), ("generate", "generate")}

    for key, durations in info["metric_durations"].items():
        row = rows_by_key[key]
        assert row["count"] == len(durations)
        assert row["p50_ms"] == pytest.approx(float(numpy.percentile(durations, 50)), abs=0.01)
        assert row["p95_ms"] == pytest.approx(float(numpy.percentile(durations, 95)), abs=0.01)
        assert row["errors"] == info["metric_errors"][key]

    # 기간 밖이면 비어 있음
    assert stage_summary(db=db, since=now + timedelta(days=1), until=now + timedelta(days=2)) == []


#==============================================================
# 6) 읽기 전용 (SC-003) — 모든 읽기 함수를 돌려도 쓰기 명령 0건
#==============================================================
def test_read_only(obs_db):
    _, info = obs_db
    watcher = WriteWatcher()
    client = MongoClient(MONGO_URI, tz_aware=True, event_listeners=[watcher])
    db = client[TEST_OBS_DB]
    try:
        list_runs(db=db)
        list_runs(db=db, route="simple", status="ok", sort="slow", min_ms=1)
        for run_id in [RUN_SUMMARY, RUN_FULL, RUN_OFF, RUN_EXPIRED, "r_없는_id"]:
            detail = get_run(db=db, run_id=run_id)
            get_payloads(db=db, run_id=run_id)
            if detail is not None:
                build_evidence(run=detail["run"], spans=detail["spans"])
        stage_summary(db=db, since=info["now"] - timedelta(days=2), until=info["now"])
    finally:
        client.close()
    assert len(watcher.commands) > 0          # 감시기가 실제로 명령을 봤는지
    assert watcher.writes() == []
