#----------------------------------------------------------------------
# AR-016 모순 라벨 사람 검수 대기열 시험 — 서버 · DB · GPU 없이 돈다 (가짜 문장 · 키 입력 흉내)
# - 대상 : arag_app.polarity (load_label_rows · append_label · latest_by_id · review_queue · review_agreement · merge_reviews),
#          eval/polarity/make_labels.py --merge (검수 필드 보존 · 합의 규칙)
# - 근거 : specs/AR-016-evalset-expansion-review-labels/spec.md US1 · FR-001~003, tasks T004 · T005 · T008 · T009
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_polarity_review.py -q
#----------------------------------------------------------------------
import importlib.util
import io
import json
import os

import pytest

from arag_app import polarity as pol
from arag_app.compare import cohen_kappa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # AgenticRAG 폴더
FIXED_NOW = "2026-12-18T10:00:00+09:00"                                   # 시험용 고정 시각 (늘 같은 결과)


#######################################################################################################
# 도움 함수
#######################################################################################################
#----------------------------------------------------------------------
# 가짜 후보 n 건 (원문 없는 문장) → jsonl 파일
# -in : path, count = 10
# -out: rows:list
#----------------------------------------------------------------------
def write_candidates(path:str, count:int=10)->list:
    rows:list = []
    for index in range(count):
        long_evidence = "가" * 900                       # 600자를 넘는 근거 (펼치기 키 시험)
        row = {"id": f'M{index + 1:04d}', "item_id": f'A{index + 1:03d}', "set": "v2", "run": "fake_run",
               "sentence": f'가짜 문장 {index + 1} 은 {index + 1}일이다 [E1].',
               "evidence": [f'근거 글 {index + 1}', long_evidence],
               "label": "", "source": "manual", "kind": "j9_failed", "note": ""}
        rows.append(row)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


#----------------------------------------------------------------------
# 검수 대기열 한 번 돌리기 (키 입력은 문자열로 흉내)
# -in : candidates_path, out_path, keys = "c\ns\nq\n"
# -option : redo = True 면 이미 판정한 줄도
# -out: (summary:dict, screen:str)
#----------------------------------------------------------------------
def run_queue(candidates_path:str, out_path:str, keys:str, redo:bool=False, reviewer:str="bong")->tuple:
    screen = io.StringIO()
    summary = pol.review_queue(candidates_path=candidates_path, reviewer=reviewer, out_path=out_path, redo=redo,
                               input_stream=io.StringIO(keys), output_stream=screen, now_fn=lambda: FIXED_NOW)
    return summary, screen.getvalue()


#######################################################################################################
# 1) 라벨 줄 읽기 · 추가 쓰기 · 마지막 판정 우선 (T004)
#######################################################################################################
def test_load_append_latest(tmp_path):
    path = str(tmp_path / "labels_review_bong.jsonl")
    # 파일이 없으면 빈 목록
    assert pol.load_label_rows(path) == []

    # 추가 쓰기 3번 — 같은 id(M0001) 를 두 번 판정
    pol.append_label(path, {"id": "M0001", "verdict": "supported"})
    pol.append_label(path, {"id": "M0002", "verdict": "unsupported"})
    pol.append_label(path, {"id": "M0001", "verdict": "contradict"})

    rows = pol.load_label_rows(path)
    assert len(rows) == 3                                   # 덮어쓰지 않고 줄이 쌓임

    latest = pol.latest_by_id(rows)
    assert list(latest.keys()) == ["M0001", "M0002"]       # 처음 나온 순서 유지
    assert latest["M0001"]["verdict"] == "contradict"      # 마지막 판정이 이김


def test_load_label_rows_skips_broken_line(tmp_path):
    # 강제 종료로 마지막 줄이 반쯤 쓰여도 앞 줄은 읽혀야 함 (중단 후 재개)
    path = tmp_path / "labels_review_bong.jsonl"
    path.write_text('{"id": "M0001", "verdict": "supported"}\n\n# 주석\n{"id": "M0002", "verd', encoding="utf-8")
    rows = pol.load_label_rows(str(path))
    assert [row["id"] for row in rows] == ["M0001"]


#######################################################################################################
# 2) 검수 대기열 (T005)
#######################################################################################################
def test_review_queue_five_then_resume(tmp_path):
    candidates_path = str(tmp_path / "manual_candidates.jsonl")
    out_path = str(tmp_path / "labels_review_bong.jsonl")
    write_candidates(candidates_path, count=10)

    # 1) 5건 판정 (중간에 메모 · 건너뜀 · 잘못된 키 · 펼치기 섞음) 후 q
    #    M0001=c, M0002=k(건너뜀), M0002=s, M0003=n(메모)→u, M0004=x(잘못)→e(펼치기)→c, M0005=s, M0006=q
    keys = "c\nk\nq\n"
    summary, _screen = run_queue(candidates_path, out_path, keys)
    assert summary["judged"] == 1 and summary["skipped"] == 1 and summary["quit"] is True

    keys = "s\nn\n숫자 다름\nu\nx\ne\nc\ns\nq\n"
    summary, screen = run_queue(candidates_path, out_path, keys)
    assert summary["judged"] == 4                           # 이번에 4건 (모두 5건)
    assert "알 수 없는 키" in screen                        # 잘못된 키 안내
    assert "가" * 900 in screen                              # 펼치면 긴 근거 전부
    assert "(+300자" in screen                              # 펼치기 전에는 앞 600자 + 남은 글자 수

    # 2) 파일 5줄 · 필드
    rows = pol.load_label_rows(out_path)
    assert len(rows) == 5
    by_id = pol.latest_by_id(rows)
    assert by_id["M0001"]["verdict"] == "contradict"
    assert by_id["M0002"]["verdict"] == "supported"        # 건너뛴 뒤 다시 열었을 때 판정
    assert by_id["M0003"]["verdict"] == "unsupported"
    assert by_id["M0003"]["note"] == "숫자 다름"
    assert by_id["M0004"]["verdict"] == "contradict"
    for row in rows:
        assert row["reviewer"] == "bong"
        assert row["reviewed_at"] == FIXED_NOW
        assert row["label"] == row["verdict"]               # 혼자 검수일 때 label = verdict
        assert row["sentence"].startswith("가짜 문장")      # 기존 필드는 그대로 (FR-002)
        assert row["source"] == "manual" and row["kind"] == "j9_failed"

    # 3) 다시 열면 6번째(M0006)부터
    summary, screen = run_queue(candidates_path, out_path, "q\n")
    assert summary["remaining"] == 5
    assert "M0006" in screen and "M0001" not in screen


def test_review_queue_redo_and_eof(tmp_path):
    candidates_path = str(tmp_path / "manual_candidates.jsonl")
    out_path = str(tmp_path / "labels_review_bong.jsonl")
    write_candidates(candidates_path, count=3)

    # 입력이 끝나면(EOF) q 처럼 멈춤
    summary, _screen = run_queue(candidates_path, out_path, "c\n")
    assert summary["judged"] == 1 and summary["quit"] is True

    # --redo : 판정한 M0001 도 다시 보이고, 새 판정이 마지막이라 이김
    summary, screen = run_queue(candidates_path, out_path, "s\nq\n", redo=True)
    assert "M0001" in screen
    latest = pol.latest_by_id(pol.load_label_rows(out_path))
    assert latest["M0001"]["verdict"] == "supported"
    assert len(pol.load_label_rows(out_path)) == 2         # 덮어쓰지 않고 한 줄 더


def test_review_queue_dedup_by_id(tmp_path):
    # 같은 id 가 두 번 있으면 하나만 보임 (spec Edge Case)
    candidates_path = tmp_path / "cands.jsonl"
    row = {"id": "M0001", "sentence": "가짜 문장.", "evidence": ["근거"], "label": ""}
    candidates_path.write_text(json.dumps(row, ensure_ascii=False) + "\n" + json.dumps(row, ensure_ascii=False) + "\n",
                               encoding="utf-8")
    summary, _screen = run_queue(str(candidates_path), str(tmp_path / "out.jsonl"), "q\n")
    assert summary["remaining"] == 1


#######################################################################################################
# 3) 두 검수자 일치도 (T008) — AR-014 cohen_kappa 를 그대로 씀
#######################################################################################################
def test_review_agreement_kappa_and_disagreements(tmp_path):
    rows_a = [{"id": "M1", "verdict": "contradict"}, {"id": "M2", "verdict": "supported"},
              {"id": "M3", "verdict": "unsupported"}, {"id": "M4", "verdict": "supported"},
              {"id": "M5", "verdict": "contradict"}]
    rows_b = [{"id": "M1", "verdict": "contradict"}, {"id": "M2", "verdict": "supported"},
              {"id": "M3", "verdict": "contradict"}, {"id": "M4", "verdict": "supported"},
              {"id": "M6", "verdict": "supported"}]
    result = pol.review_agreement(rows_a=rows_a, rows_b=rows_b)
    assert result["n_common"] == 4                          # M1~M4 (M5 · M6 은 한쪽만)
    assert result["n_a_only"] == 1 and result["n_b_only"] == 1
    expected_rate, expected_kappa = cohen_kappa(["contradict", "supported", "unsupported", "supported"],
                                                ["contradict", "supported", "contradict", "supported"])
    assert result["agree_rate"] == pytest.approx(expected_rate)
    assert result["kappa"] == pytest.approx(expected_kappa)
    assert [row["id"] for row in result["disagreements"]] == ["M3"]
    assert result["confusion"]["unsupported"]["contradict"] == 1

    # 마지막 판정 우선 — A 가 M3 을 contradict 로 고치면 완전 일치
    rows_a.append({"id": "M3", "verdict": "contradict"})
    result = pol.review_agreement(rows_a=rows_a, rows_b=rows_b)
    assert result["kappa"] == pytest.approx(1.0)
    assert result["disagreements"] == []


#######################################################################################################
# 4) 합의 규칙 · make_labels --merge (T009)
#######################################################################################################
def test_merge_reviews_consensus():
    reviews = {
        "bong": [{"id": "M1", "verdict": "contradict", "reviewed_at": "t1", "label": "contradict", "sentence": "s1"},
                 {"id": "M2", "verdict": "supported", "reviewed_at": "t1", "label": "supported", "sentence": "s2"},
                 {"id": "M3", "verdict": "unsupported", "reviewed_at": "t1", "label": "unsupported", "sentence": "s3"}],
        "kim": [{"id": "M1", "verdict": "contradict", "reviewed_at": "t2", "label": "contradict", "sentence": "s1"},
                {"id": "M2", "verdict": "contradict", "reviewed_at": "t2", "label": "contradict", "sentence": "s2"}],
    }
    merged, pending = pol.merge_reviews(reviews)
    merged_by_id = {row["id"]: row for row in merged}
    # M1 : 둘 다 contradict → 확정, 검수자 둘 다 기록
    assert merged_by_id["M1"]["label"] == "contradict"
    assert merged_by_id["M1"]["reviewer"] == "bong,kim"
    assert merged_by_id["M1"]["verdicts"] == {"bong": "contradict", "kim": "contradict"}
    assert merged_by_id["M1"]["reviewed_at"] == "t2"        # 늦은 쪽 시각
    # M3 : 한 사람만 → 그 판정
    assert merged_by_id["M3"]["label"] == "unsupported" and merged_by_id["M3"]["reviewer"] == "bong"
    # M2 : 불일치 → 확정하지 않고 재검수 대기
    assert "M2" not in merged_by_id
    assert [row["id"] for row in pending] == ["M2"]
    assert pending[0]["label"] == ""


def load_make_labels_module():
    # eval/polarity/make_labels.py 는 패키지가 아니라 파일 경로로 불러옴
    path = os.path.join(ROOT, "eval", "polarity", "make_labels.py")
    spec = importlib.util.spec_from_file_location("make_labels_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_labels_merge_keeps_review_fields(tmp_path, monkeypatch):
    make_labels = load_make_labels_module()
    # 경로를 임시 폴더로 바꿈 (실제 eval/polarity 파일은 건드리지 않음)
    monkeypatch.setattr(make_labels, "HERE", str(tmp_path))
    monkeypatch.setattr(make_labels, "PERTURB_PATH", str(tmp_path / "labels_perturb.jsonl"))
    monkeypatch.setattr(make_labels, "MANUAL_PATH", str(tmp_path / "labels_manual.jsonl"))
    monkeypatch.setattr(make_labels, "LABELS_PATH", str(tmp_path / "labels.jsonl"))
    monkeypatch.setattr(make_labels, "PENDING_PATH", str(tmp_path / "review_pending.jsonl"))

    def write(name:str, rows:list):
        with open(tmp_path / name, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write("labels_perturb.jsonl", [{"id": "P0001", "label": "contradict", "source": "perturb"}])
    write("labels_manual.jsonl", [{"id": "M0001", "label": "unsupported", "source": "manual"},
                                  {"id": "M0002", "label": "supported", "source": "manual"},
                                  {"id": "M0003", "label": "", "source": "manual"}])
    # 검수 : M0001 은 사람이 contradict 로 고침, M0003 은 두 사람 불일치
    write("labels_review_bong.jsonl", [{"id": "M0001", "label": "contradict", "verdict": "contradict", "reviewer": "bong",
                                        "reviewed_at": "t1", "source": "manual"},
                                       {"id": "M0003", "label": "supported", "verdict": "supported", "reviewer": "bong",
                                        "reviewed_at": "t1", "source": "manual"}])
    write("labels_review_kim.jsonl", [{"id": "M0003", "label": "contradict", "verdict": "contradict", "reviewer": "kim",
                                       "reviewed_at": "t2", "source": "manual"}])
    make_labels.merge_labels()

    merged = [json.loads(line) for line in open(tmp_path / "labels.jsonl", encoding="utf-8")]
    by_id = {row["id"]: row for row in merged}
    assert set(by_id.keys()) == {"P0001", "M0001", "M0002"}         # M0003 은 불일치라 빠짐
    assert by_id["M0001"]["label"] == "contradict"                  # 검수 판정이 기존 수작업 라벨을 이김
    assert by_id["M0001"]["reviewer"] == "bong" and by_id["M0001"]["verdict"] == "contradict"
    assert by_id["M0001"]["reviewed_at"] == "t1"
    assert by_id["M0002"]["label"] == "supported" and "reviewer" not in by_id["M0002"]   # 검수 없는 줄은 그대로
    pending = [json.loads(line) for line in open(tmp_path / "review_pending.jsonl", encoding="utf-8")]
    assert [row["id"] for row in pending] == ["M0003"]


def test_merge_without_review_files_is_unchanged(tmp_path, monkeypatch):
    # 검수 파일이 없으면 예전 --merge 와 같은 결과 (변조 + label 채운 수작업)
    make_labels = load_make_labels_module()
    monkeypatch.setattr(make_labels, "HERE", str(tmp_path))
    monkeypatch.setattr(make_labels, "PERTURB_PATH", str(tmp_path / "labels_perturb.jsonl"))
    monkeypatch.setattr(make_labels, "MANUAL_PATH", str(tmp_path / "labels_manual.jsonl"))
    monkeypatch.setattr(make_labels, "LABELS_PATH", str(tmp_path / "labels.jsonl"))
    monkeypatch.setattr(make_labels, "PENDING_PATH", str(tmp_path / "review_pending.jsonl"))
    (tmp_path / "labels_perturb.jsonl").write_text('{"id": "P0001", "label": "contradict"}\n', encoding="utf-8")
    (tmp_path / "labels_manual.jsonl").write_text('{"id": "M0001", "label": "supported"}\n{"id": "M0002", "label": ""}\n',
                                                  encoding="utf-8")
    make_labels.merge_labels()
    merged = [json.loads(line) for line in open(tmp_path / "labels.jsonl", encoding="utf-8")]
    assert merged == [{"id": "P0001", "label": "contradict"}, {"id": "M0001", "label": "supported"}]
    assert not (tmp_path / "review_pending.jsonl").exists()
