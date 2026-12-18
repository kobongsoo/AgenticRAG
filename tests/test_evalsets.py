#----------------------------------------------------------------------
# AR-016 평가셋 · 보정용 분할 검사 시험 — 서버 · DB · GPU 없이 돈다 (가짜 문항)
# - 대상 : arag_app.evalsets (normalize_question · group_of · group_counts · split_check · run_split_check)
# - 근거 : specs/AR-016-evalset-expansion-review-labels/spec.md US3 · FR-006 · FR-007 · SC-002 · SC-003, tasks T015
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_evalsets.py -q
#----------------------------------------------------------------------
import json

from arag_app import evalsets


#----------------------------------------------------------------------
# 가짜 문항 jsonl 쓰기
#----------------------------------------------------------------------
def write_rows(path, rows:list):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_item(item_id:str, question:str, group:str="", doc_ids:list|None=None)->dict:
    item = {"id": item_id, "question": question, "reference": "가짜 정답", "answerable": True}
    if group:
        item["group"] = group
    if doc_ids is not None:
        item["doc_ids"] = doc_ids
    return item


#######################################################################################################
# 1) 정규화 · 문서군
#######################################################################################################
def test_normalize_question_ignores_space_punct_case():
    # 띄어쓰기 · 문장부호 · 영문 대소문자 · 전각 차이는 같은 질문으로 봄
    first = evalsets.normalize_question("출장비 한도는 얼마인가요?")
    second = evalsets.normalize_question("  출장비  한도는 얼마인가요 ? ")
    assert first == second
    assert evalsets.normalize_question("KTX 요금은?") == evalsets.normalize_question("ktx 요금은")
    assert evalsets.normalize_question("출장비 한도는?") != evalsets.normalize_question("숙박비 한도는?")


def test_group_of_fallbacks():
    assert evalsets.group_of(make_item("G1", "질문", group="인사규정")) == "인사규정"
    assert evalsets.group_of(make_item("G2", "질문", doc_ids=["G7", "G8"])) == "doc:G7"     # group 없으면 첫 문서
    assert evalsets.group_of(make_item("G3", "질문")) == evalsets.GROUP_UNKNOWN


def test_group_counts_sorted():
    rows = [make_item("1", "a", group="보안규정"), make_item("2", "b", group="인사규정"),
            make_item("3", "c", group="인사규정"), make_item("4", "d")]
    counts = evalsets.group_counts(rows)
    assert counts == {"인사규정": 2, "보안규정": 1, evalsets.GROUP_UNKNOWN: 1}
    assert list(counts.keys())[0] == "인사규정"                  # 많은 순


#######################################################################################################
# 2) 겹침 검사 (FR-006)
#######################################################################################################
def test_split_check_finds_id_and_question_overlap():
    eval_rows = [make_item("G101", "출장비 한도는 얼마인가요?", group="여비"),
                 make_item("G102", "연차는 며칠인가요?", group="인사"),
                 make_item("G103", "보안 서약서는 언제 쓰나요?", group="보안")]
    calib_rows = [make_item("C001", "출장비 한도는 얼마인가요", group="여비"),      # 질문이 겹침 (부호만 다름)
                  make_item("G102", "다른 질문입니다", group="인사"),               # id 가 겹침
                  make_item("C003", "완전히 새 질문", group="보안")]
    result = evalsets.split_check(eval_sets={"gov_v2": eval_rows}, calib_rows=calib_rows)
    assert result["n_calib"] == 3
    assert [entry["calib_id"] for entry in result["overlap_ids"]] == ["G102"]
    assert [(entry["eval_id"], entry["calib_id"]) for entry in result["overlap_questions"]] == [("G101", "C001")]
    assert result["overlap_total"] == 2


def test_split_check_no_overlap_and_duplicates_inside():
    eval_rows = [make_item("A", "질문 하나"), make_item("B", "질문 하나 ")]   # 평가셋 안 중복 (같은 질문 두 번)
    calib_rows = [make_item("C", "질문 둘")]
    result = evalsets.split_check(eval_sets={"gov_v2": eval_rows}, calib_rows=calib_rows)
    assert result["overlap_total"] == 0
    assert result["duplicates"]["gov_v2"] == [["A", "B"]]


#######################################################################################################
# 3) 명령 — 파일 · 목표 확인 (SC-002 · SC-003)
#######################################################################################################
def test_run_split_check_files_and_targets(tmp_path, capsys):
    eval_path = tmp_path / "evalset_gov_v2.jsonl"
    calib_path = tmp_path / "calibset_gov_v1.jsonl"
    eval_rows:list = []
    for index in range(12):
        group_name = "인사" if index < 9 else "보안"
        eval_rows.append(make_item(f'G{index:03d}', f'평가 질문 {index}', group=group_name))
    write_rows(eval_path, eval_rows)
    write_rows(calib_path, [make_item("C001", "보정 질문 1", group="인사"), make_item("C002", "평가 질문 3", group="인사")])
    config = {"_root": str(tmp_path), "eval": {}}

    result = evalsets.run_split_check(config=config, evalset_paths=[str(eval_path)], calibset_path=str(calib_path),
                                      min_group_items=5)
    screen = capsys.readouterr().out
    assert result["exit_code"] == 1                                 # 겹침 1건 → 1
    assert result["check"]["overlap_total"] == 1
    assert result["groups"]["evalset_gov_v2"] == {"인사": 9, "보안": 3}
    assert result["short_groups"]["evalset_gov_v2"] == ["보안"]       # 5 문항 미만 문서군
    assert result["targets"]["evalset_items"]["ok"] is False          # 12 < 100 (SC-003)
    assert result["targets"]["calib_items"]["ok"] is False            # 2 < 30 (SC-002)
    assert "겹침" in screen and "보안" in screen


def test_run_split_check_missing_files(tmp_path, capsys):
    config = {"_root": str(tmp_path), "eval": {"evalset_gov_v2": "dataset/eval/evalset_gov_v2.jsonl",
                                               "calibset_gov": "dataset/eval/calibset_gov_v1.jsonl"}}
    result = evalsets.run_split_check(config=config)
    assert result["exit_code"] == 2
    assert "없음" in capsys.readouterr().out


def test_run_split_check_evalset_only(tmp_path):
    # 보정용 셋이 아직 없어도 문서군 집계는 나옴 (겹침 검사는 건너뜀)
    eval_path = tmp_path / "e.jsonl"
    write_rows(eval_path, [make_item("A", "질문", group="인사")])
    result = evalsets.run_split_check(config={"_root": str(tmp_path), "eval": {}}, evalset_paths=[str(eval_path)],
                                      calibset_path=str(tmp_path / "없는파일.jsonl"))
    assert result["exit_code"] == 0
    assert result["groups"]["e"] == {"인사": 1}
    assert result["check"] is None
