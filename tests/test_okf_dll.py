#----------------------------------------------------------------------
# [bong][2026-12-10] OKF-WikiBuilder DLL 연결 시험 — 번들 읽기(okfb_read_bundle) · 만들기(okfb_build) · 펼치기
# - LLM · struct_docparse 없이 돈다 : OKF-WikiBuilder 저장소의 시험 원본 + 가짜 파싱 캐시(tests/samples/parse)
# - DLL 이 없으면(빌드 전) 건너뜀 : cargo build --release -p okfb-ffi (OKF-WikiBuilder)
#----------------------------------------------------------------------
import asyncio
import os
import shutil

import pytest

from arag_core.contracts import LLMResult
from arag_okf import okfdll
from arag_okf.model import Bundle, load_bundle, parse_json_content

WIKIBUILDER_ROOT = os.path.normpath(os.path.join(okfdll.PROJECT_ROOT, "..", "OKF-WikiBuilder"))
SAMPLES = os.path.join(WIKIBUILDER_ROOT, "tests", "samples")


#------------------------------------------------------------------
# DLL 을 열 수 있는지 (못 열면 이 파일 시험을 모두 건너뜀)
#
# -in: 없음
#
# -out: reason = '' 이면 열림, 아니면 건너뛸 이유
# -out: error = 예외 없음 (실패는 이유 글로)
#------------------------------------------------------------------
def dll_unavailable_reason()->str:
    try:
        okfdll.configure()
        okfdll.dll_version()
    except Exception as e:
        return f'OKF-WikiBuilder DLL 을 열 수 없음: {e}'
    if not os.path.isdir(SAMPLES):
        return f'OKF-WikiBuilder 시험 샘플이 없음: {SAMPLES}'
    return ""


SKIP_REASON = dll_unavailable_reason()
pytestmark = pytest.mark.skipif(bool(SKIP_REASON), reason=SKIP_REASON or "ok")


#------------------------------------------------------------------
# 샘플 원본으로 번들 만들기 (규칙 모드 · 파싱 캐시)
#=> 원본을 tmp 로 복사하고, 가짜 파싱 결과를 번들 캐시 폴더에 넣어 sdp 없이 빌드한다.
#    1) 원본 · 파싱 캐시 복사
#    2) okfdll.build_bundle (LLM 끔)
#
# -in: tmp_path = pytest 임시 폴더
#
# -out: (result, bundle_dir) = 빌드 결과 dict, 번들 폴더
# -out: error = 빌드 실패면 OkfbError 전파
#------------------------------------------------------------------
def build_sample_bundle(tmp_path)->tuple:
    src_root = os.path.join(str(tmp_path), "dataset")
    shutil.copytree(os.path.join(SAMPLES, "src"), os.path.join(src_root, "회사문서"))
    bundle_dir = os.path.join(str(tmp_path), "bundle")
    # 파싱 캐시 키는 원본 sha256 이라, 줄바꿈이 바뀌지 않은 원본이면 sdp 를 부르지 않는다
    shutil.copytree(os.path.join(SAMPLES, "parse"), os.path.join(bundle_dir, ".okf-cache", "parse"))
    options = {"plan": {"mode": "rule"}, "summary": {"enabled": False}, "kinds": "company-v1"}
    result = okfdll.build_bundle(src_dirs=[os.path.join(src_root, "회사문서")], bundle_dir=bundle_dir, options=options,
                                 call={"source_root": src_root, "now": "2026-12-10T00:00:00+09:00"})
    return result, bundle_dir


#----------------------------------------------------------------------
# 빌드 → 읽기 : 개념 · 확장 키 · 상태 · 신뢰 등급 · 링크 표
#----------------------------------------------------------------------
def test_build_and_read(tmp_path):
    result, bundle_dir = build_sample_bundle(tmp_path)
    assert result["conformant"] is True
    assert result["counts"]["failed"] == 0 and result["counts"]["documents"] == 3

    bundle = load_bundle(bundle_dir)
    assert bundle.okf_version == "0.3"
    regulation = bundle.concepts["regulations/복리후생규정@2024-01-01"]
    assert regulation.type == "Regulation"
    assert regulation.status() == "deprecated"                                 # 새 판(2025-03-01)이 있음
    assert regulation.trust_tier() == "machine-confirmed"                      # verified.by = process:okf-validate
    assert regulation.meta["x-arag-src"]["path"] == "회사문서/규정/복리후생규정_24.01.01.txt"   # source_root 기준

    article = bundle.concept_at("/regulations/복리후생규정@2024-01-01/경조금.md")
    assert article is not None and article.type == "Article"
    assert bundle.concept_at(article.meta["x-arag-regulation"]) is regulation  # 앞머리 경로로 찾기

    # 규정 본문 링크 → DLL 이 이 파일 위치 기준으로 푼 번들 안 경로
    resolved = {target for target in regulation.links.values() if target}
    assert "regulations/복리후생규정@2024-01-01/경조금.md" in resolved


#----------------------------------------------------------------------
# 빌드 → 펼치기(export_bundle) : 색인기가 쓸 정보
#----------------------------------------------------------------------
def test_export_from_dll_bundle(tmp_path):
    from arag_okf.export import export_bundle

    _, bundle_dir = build_sample_bundle(tmp_path)
    stage_root = os.path.join(str(tmp_path), "stage")
    staged = export_bundle(bundle_root=bundle_dir, bundle_name="sample", stage_root=stage_root,
                           options={"src_prefixes": ["회사문서/"], "include_deprecated": True})

    by_id = {info["okf"]["concept_id"]: info for info in staged.values()}
    article = by_id["regulations/복리후생규정@2025-03-01/경조금"]
    assert article["doc_id"] == "k_sample:regulations/복리후생규정@2025-03-01/경조금"
    assert article["path"] == "dataset/회사문서/규정/복리후생규정_25.03.01.txt"
    assert article["title"].startswith("복리후생규정(2025-03-01)")              # 규정 이름 + 시행일 + 조항
    assert article["okf"]["trust"] == "machine-confirmed"
    assert all(info["okf"]["type"] != "Reference" for info in staged.values())   # 원본 파일 정보는 색인하지 않음

    # 펼친 파일에는 앞머리 · 링크 문법이 없음
    with open(next(path for path, info in staged.items() if info is article), encoding="utf-8") as file:
        text = file.read()
    assert not text.startswith("---") and "](" not in text


#----------------------------------------------------------------------
# 빌드 → 탐색(가짜 LLM) : 목차에서 규정 → 조항 링크 → 답
#----------------------------------------------------------------------
def test_navigate_dll_bundle(tmp_path):
    from arag_okf.navigate import NavConfig, OkfNavigator

    class FakeLLM:
        def __init__(self, replies):
            self.replies = list(replies)
        async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
            return LLMResult(text=self.replies.pop(0), tokens_in=1, tokens_out=1)

    _, bundle_dir = build_sample_bundle(tmp_path)
    replies = ['{"open": ["regulations/복리후생규정@2025-03-01"], "ready": false}',
               '{"open": ["regulations/복리후생규정@2025-03-01/경조금"], "ready": false}',
               '{"open": [], "ready": true}', "본인 결혼 시 경조금 [E2]"]
    navigator = OkfNavigator(bundle_root=bundle_dir, bundle_name="sample", llm=FakeLLM(replies), answer_system_prompt="답하라",
                             nav_config=NavConfig(src_prefixes=["회사문서/"]))
    assert "regulations/복리후생규정@2025-03-01 | Regulation" in navigator.catalog_text
    shown = navigator.render_for_nav("regulations/복리후생규정@2025-03-01")
    assert "](regulations/복리후생규정@2025-03-01/경조금)" in shown              # 조항 링크가 개념 id 로

    result = asyncio.run(navigator.ask(question="결혼하면 경조금?"))
    assert result["nav"]["opened"] == ["regulations/복리후생규정@2025-03-01", "regulations/복리후생규정@2025-03-01/경조금"]
    assert result["evidence"][1]["path"] == "dataset/회사문서/규정/복리후생규정_25.03.01.txt"


#----------------------------------------------------------------------
# 없는 폴더 · JSON 꺼내기 · 빌드 옵션
#----------------------------------------------------------------------
def test_missing_bundle_and_helpers(tmp_path):
    with pytest.raises(AssertionError):
        load_bundle(os.path.join(str(tmp_path), "없음"))
    assert parse_json_content('생각…\n```json\n{"open": ["a",], "ready": false}\n```')[0] == {"open": ["a"], "ready": False}
    assert parse_json_content("JSON 아님")[0] is None
    assert Bundle({"concepts": []}).concept_at("") is None


def test_build_options_from_config():
    pytest.importorskip("pymongo")          # arag_app.cli 가 가져옴 (.venv 에는 있음)
    from arag_app.cli import okf_build_options

    config = {"_root": "/p", "parser": {"lib_path": "sdp/lib.so"}, "llm": {"url": "http://x/v1", "model": "m"},
              "okf": {"build": {"options": {"kinds": "company-v1", "llm": {"label": "qwen4"}}}}}
    options = okf_build_options(config=config, no_llm=True)
    assert options["llm"] == {"label": "qwen4", "url": "http://x/v1", "model": "m"}
    assert options["sdp"]["lib"].replace("\\", "/").endswith("/p/sdp/lib.so")
    assert options["plan"]["mode"] == "rule" and options["summary"]["enabled"] is False
    assert config["okf"]["build"]["options"] == {"kinds": "company-v1", "llm": {"label": "qwen4"}}   # 설정은 그대로
