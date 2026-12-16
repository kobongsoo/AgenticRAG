#----------------------------------------------------------------------
# OKF 번들 점검 lint-okf 시험 (AR-002) — OKF-WikiBuilder DLL okfb_validate_ex 연동
# - 실행 : .venv/bin/python -m pytest tests/test_okf_lint.py -q
# - 시험 번들 : OKF-WikiBuilder tests/samples/lint_defects (결함 5종) · lint_clean (결함 없음)
# - 바인딩 · DLL 위치 : OKFB_BINDING · OKFB_LIB 환경변수 → 없으면 옆 저장소 ../OKF-WikiBuilder (test_okf_dll.py 와 같음)
# - DLL 이 없거나 0.1.2 이전이면 DLL 시험은 건너뛴다. --fail-on · 표 만들기 같은 순수 함수 시험은 늘 돈다
#----------------------------------------------------------------------
import argparse
import json
import os
import shutil
import subprocess

import pytest

from arag_okf import okfdll
from arag_app.cli import (LINT_EXIT_FAIL, LINT_EXIT_MISSING, LINT_EXIT_PASS, format_lint_suggestions, format_lint_table,
                          lint_exit_code, lint_paths, parse_fail_on, run_lint_okf)

#----------------------------------------------------------------------
# 전역 변수 — WikiBuilder 저장소 = 바인딩 폴더(…/bindings/python)의 두 단계 위
#----------------------------------------------------------------------
BINDING_DIR = os.environ.get("OKFB_BINDING", "") or okfdll.default_binding_dir()
WIKIBUILDER_ROOT = os.path.normpath(os.path.join(BINDING_DIR, "..", ".."))
SAMPLES = os.path.join(WIKIBUILDER_ROOT, "tests", "samples")
DEFECT_CODES = {"broken_link": 1, "duplicate_title": 2, "empty_body": 1, "no_sources": 1, "orphan_concept": 1}


#------------------------------------------------------------------
# 새 DLL(okfb_validate_ex) 을 쓸 수 있는지 — 못 쓰면 건너뛸 이유
#
# -in: 없음
#
# -out: reason = '' 이면 쓸 수 있음, 아니면 건너뛸 이유
# -out: error = 예외 없음
#------------------------------------------------------------------
def new_dll_unavailable_reason()->str:
    if not os.path.isdir(os.path.join(SAMPLES, "lint_defects")):
        return f'OKF-WikiBuilder 점검 시험 번들이 없음 (0.1.2 이상 필요): {SAMPLES}'
    try:
        okfdll.configure()
        report = okfdll.validate_bundle(os.path.join(SAMPLES, "lint_clean"))
    except Exception as e:
        return f'OKF-WikiBuilder DLL 을 열 수 없음: {e}'
    if report.get("legacy"):
        return f'DLL · 바인딩이 0.1.2 이전: {report.get("legacy_reason")}'
    return ""


SKIP_REASON = new_dll_unavailable_reason()
needs_dll = pytest.mark.skipif(bool(SKIP_REASON), reason=SKIP_REASON or "ok")


#------------------------------------------------------------------
# 결함 시험 번들을 tmp 로 복사 (오류장부를 번들 아래에 쓰므로 원본 샘플을 더럽히지 않게)
#------------------------------------------------------------------
def copy_sample(tmp_path, name:str="lint_defects")->str:
    bundle_dir = os.path.join(str(tmp_path), name)
    shutil.copytree(os.path.join(SAMPLES, name), bundle_dir)
    return bundle_dir


#------------------------------------------------------------------
# run_lint_okf 에 넘길 설정 · 인자
#------------------------------------------------------------------
def lint_config(tmp_path, fail_on=None)->dict:
    lint_section:dict = {"errorbook_dir": ".okf-lint", "all_warnings": True}
    if fail_on is not None:
        lint_section["fail_on"] = fail_on
    return {"_root": str(tmp_path), "okf": {"bundles": [], "lint": lint_section}}


def lint_args(bundle:str, fail_on=None, as_json:bool=False, no_errorbook:bool=False, status_trust:bool=False):
    return argparse.Namespace(bundle=bundle, fail_on=fail_on, json=as_json, no_errorbook=no_errorbook, status_trust=status_trust)


#------------------------------------------------------------------
# 가짜 보고서 (순수 함수 시험용)
#------------------------------------------------------------------
def fake_report(errors:dict=None, warnings:dict=None)->dict:
    return {"conformant": not errors, "error_counts": errors or {}, "warning_counts": warnings or {},
            "errors": [], "warnings": []}


#######################################################################################################
# 순수 함수 — --fail-on · 표 (DLL 없이)
#######################################################################################################
def test_parse_fail_on():
    assert parse_fail_on("broken_link, no_sources,,broken_link") == ["broken_link", "no_sources"]
    assert parse_fail_on(["frontmatter", "broken_link"]) == ["frontmatter", "broken_link"]
    assert parse_fail_on("") == []


def test_fail_on_modes():
    only_warning = fake_report(warnings={"orphan_concept": 2})
    with_error = fake_report(errors={"frontmatter": 1}, warnings={"broken_link": 1})
    # error — 적합성 오류가 있을 때만
    assert lint_exit_code(only_warning, ["error"])[0] == LINT_EXIT_PASS
    assert lint_exit_code(with_error, ["error"]) == (LINT_EXIT_FAIL, ["error"])
    # warn — 경고만 있어도
    assert lint_exit_code(only_warning, ["warn"])[0] == LINT_EXIT_FAIL
    # never — 늘 통과
    assert lint_exit_code(with_error, ["never", "error"])[0] == LINT_EXIT_PASS
    # 코드 목록 — 등급과 상관없이 그 코드만
    assert lint_exit_code(only_warning, ["broken_link", "no_sources"])[0] == LINT_EXIT_PASS
    assert lint_exit_code(with_error, ["broken_link", "no_sources"]) == (LINT_EXIT_FAIL, ["broken_link"])
    assert lint_exit_code(with_error, ["frontmatter"]) == (LINT_EXIT_FAIL, ["frontmatter"])


def test_legacy_report_counts_errors_from_list():
    # 옛 DLL 결과에는 error_counts 가 없음 → 오류 목록에서 센다
    legacy = {"conformant": False, "errors": [{"code": "frontmatter"}], "warnings": [], "warning_counts": {}}
    assert lint_exit_code(legacy, ["frontmatter"]) == (LINT_EXIT_FAIL, ["frontmatter"])


def test_table_and_suggestions():
    report = fake_report(warnings={"broken_link": 1})
    report["warnings"] = [{"code": "broken_link", "path": "a.md", "target": "/b.md", "suggestion": "/c.md", "status": "new"}]
    report["errorbook"] = {"path": "x", "summary": {"new": 1, "open": 0, "closed": 1},
                           "closed": [{"code": "empty_body", "status": "closed"}]}
    table = "\n".join(format_lint_table(report))
    assert "broken_link" in table and "empty_body" in table       # closed 만 남은 코드도 줄이 있음
    assert format_lint_suggestions(report) == ["  [broken_link] a.md : /b.md → /c.md"]


def test_lint_paths_default_errorbook(tmp_path):
    config = lint_config(tmp_path)
    config["okf"]["bundles"] = ["dataset/_okf_bundle/company"]
    bundle_dir, errorbook = lint_paths(config, lint_args(bundle=None))
    assert bundle_dir == os.path.join(str(tmp_path), "dataset", "_okf_bundle", "company")
    assert errorbook == os.path.join(bundle_dir, ".okf-lint", "errorbook.yaml")
    assert lint_paths(config, lint_args(bundle=None, no_errorbook=True))[1] == ""


#######################################################################################################
# 번들 · DLL 없음 → 종료 코드 2
#######################################################################################################
def test_missing_bundle_exit_2(tmp_path):
    exit_code = run_lint_okf(lint_config(tmp_path), lint_args(bundle=os.path.join(str(tmp_path), "없는-번들")))
    assert exit_code == LINT_EXIT_MISSING


def test_missing_dll_exit_2(tmp_path):
    # 없는 바인딩 폴더를 설정 → DLL 을 못 열어 2. 끝나면 기본 위치로 되돌림
    bundle_dir = str(tmp_path)
    config = lint_config(tmp_path)
    config["okf"]["dll"] = {"binding_dir": os.path.join(str(tmp_path), "없는-바인딩"), "lib_path": ""}
    saved_binding = os.environ.pop("OKFB_BINDING", None)
    try:
        assert run_lint_okf(config, lint_args(bundle=bundle_dir)) == LINT_EXIT_MISSING
    finally:
        if saved_binding is not None:
            os.environ["OKFB_BINDING"] = saved_binding
        okfdll.configure()


#######################################################################################################
# DLL 연동 (OKF-WikiBuilder 0.1.2)
#######################################################################################################
@needs_dll
def test_defects_five_codes(tmp_path):
    bundle_dir = copy_sample(tmp_path)
    report = okfdll.validate_bundle(bundle_dir)
    assert report["conformant"] is True
    assert report["warning_counts"] == DEFECT_CODES
    broken = [issue for issue in report["warnings"] if issue["code"] == "broken_link"][0]
    assert broken["suggestion"] == "/notes/출장비-규정.md"
    assert len(broken["issue_id"]) == 12


@needs_dll
def test_clean_bundle_zero(tmp_path):
    bundle_dir = copy_sample(tmp_path, "lint_clean")
    report = okfdll.validate_bundle(bundle_dir, status_trust_mismatch=True)
    assert report["warning_count"] == 0 and report["error_count"] == 0
    assert run_lint_okf(lint_config(tmp_path, fail_on=["warn"]), lint_args(bundle=bundle_dir)) == LINT_EXIT_PASS


@needs_dll
def test_exit_codes_on_defects(tmp_path):
    bundle_dir = copy_sample(tmp_path)
    config = lint_config(tmp_path, fail_on=["frontmatter", "broken_link", "no_sources", "empty_body"])
    assert run_lint_okf(config, lint_args(bundle=bundle_dir)) == LINT_EXIT_FAIL                       # 설정 기본
    assert run_lint_okf(config, lint_args(bundle=bundle_dir, fail_on="error")) == LINT_EXIT_PASS       # 경고만 있음
    assert run_lint_okf(config, lint_args(bundle=bundle_dir, fail_on="warn")) == LINT_EXIT_FAIL
    assert run_lint_okf(config, lint_args(bundle=bundle_dir, fail_on="never")) == LINT_EXIT_PASS
    assert run_lint_okf(config, lint_args(bundle=bundle_dir, fail_on="orphan_concept")) == LINT_EXIT_FAIL
    assert run_lint_okf(config, lint_args(bundle=bundle_dir, fail_on="stale,bad_timestamp")) == LINT_EXIT_PASS


@needs_dll
def test_json_output_is_dll_result(tmp_path, capsys):
    bundle_dir = copy_sample(tmp_path)
    run_lint_okf(lint_config(tmp_path, fail_on=["never"]), lint_args(bundle=bundle_dir, as_json=True))
    printed = json.loads(capsys.readouterr().out)
    assert printed["warning_counts"] == DEFECT_CODES
    assert printed["errorbook"]["summary"]["new"] == 6


@needs_dll
def test_errorbook_two_runs(tmp_path):
    # 1) 첫 회차 — 모두 new, 장부 파일이 번들 아래 .okf-lint 에 생김
    bundle_dir = copy_sample(tmp_path)
    errorbook = os.path.join(bundle_dir, ".okf-lint", "errorbook.yaml")
    first = okfdll.validate_bundle(bundle_dir, errorbook=errorbook)
    assert first["errorbook"]["summary"]["new"] == 6
    assert os.path.isfile(errorbook)
    # 2) 빈 본문을 고치고 다시 — closed 1, 나머지는 open 이고 first_seen 유지, issue_id 같음
    empty_path = os.path.join(bundle_dir, "notes", "빈-본문.md")
    with open(empty_path, "a", encoding="utf-8") as file:
        file.write("내용을 채움.\n")
    second = okfdll.validate_bundle(bundle_dir, errorbook=errorbook)
    summary = second["errorbook"]["summary"]
    assert (summary["new"], summary["open"], summary["closed"]) == (0, 5, 1)
    first_ids = {issue["issue_id"]: issue for issue in first["warnings"]}
    for issue in second["warnings"]:
        assert issue["status"] == "open"
        assert issue["first_seen"] == first_ids[issue["issue_id"]]["first_seen"]
    assert second["errorbook"]["closed"][0]["code"] == "empty_body"


@needs_dll
def test_cli_and_dll_same_ids(tmp_path):
    # SC-004 — WikiBuilder CLI(okfb validate) 와 DLL 경유(lint-okf) 의 항목 id · 코드가 100% 같다
    okfb_path = os.path.join(WIKIBUILDER_ROOT, "target", "release", "okfb")
    if not os.path.isfile(okfb_path):
        pytest.skip(f'okfb CLI 가 없음: {okfb_path}')
    bundle_dir = copy_sample(tmp_path)
    completed = subprocess.run([okfb_path, "validate", bundle_dir, "--json", "--all"], capture_output=True, text=True)
    cli_report = json.loads(completed.stdout)
    dll_report = okfdll.validate_bundle(bundle_dir)
    cli_pairs = sorted((issue["issue_id"], issue["code"]) for issue in cli_report["warnings"] + cli_report["errors"])
    dll_pairs = sorted((issue["issue_id"], issue["code"]) for issue in dll_report["warnings"] + dll_report["errors"])
    assert cli_pairs == dll_pairs
    assert len(cli_pairs) == 6


@needs_dll
def test_lint_does_not_modify_bundle(tmp_path):
    bundle_dir = copy_sample(tmp_path)
    before:dict = {}
    for folder, _, files in os.walk(bundle_dir):
        for name in files:
            path = os.path.join(folder, name)
            with open(path, "rb") as file:
                before[path] = file.read()
    run_lint_okf(lint_config(tmp_path, fail_on=["never"]), lint_args(bundle=bundle_dir))
    for path, content in before.items():
        with open(path, "rb") as file:
            assert file.read() == content
