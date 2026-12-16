#----------------------------------------------------------------------
# [bong][2026-12-10] OKF-WikiBuilder DLL(okf_builder) 연결 — 번들 읽기 · 번들 만들기를 DLL 로 한다
# - 예전 : Python OKF 패키지(../OKF 의 okf · okf_gen)로 번들을 읽고 만들었다
# - 지금 : Rust DLL 하나(okf_builder.dll · libokf_builder.so · .dylib)를 ctypes 바인딩으로 부른다
#   => 읽기 = okfb_read_bundle (LLM · 파서 없이), 만들기 = okfb_build (struct_docparse + LLM 선택)
# - 찾는 순서
#   바인딩 폴더 : configure(binding_dir=…) → 환경변수 OKFB_BINDING → ../OKF-WikiBuilder/bindings/python
#   DLL         : configure(lib_path=…) → 환경변수 OKFB_LIB → 바인딩이 찾는 저장소 target/release
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_okf.okfdll import configure, read_bundle, build_bundle
# configure(binding_dir="../OKF-WikiBuilder/bindings/python", lib_path="")
# data = read_bundle("/…/bundles/company")         # {"concepts": [...], ...}
# [bong][2026-12-16] 번들 점검 (AR-002, DLL 0.1.2 okfb_validate_ex — 옛 DLL 이면 okfb_validate 로 legacy=True)
# report = validate_bundle("/…/bundles/company", errorbook="/…/bundles/company/.okf-lint/errorbook.yaml", all_warnings=True)
# result = build_bundle(src_dirs=["/…/dataset/회사문서"], bundle_dir="/…/bundles/company",
#                       options={"plan": {"mode": "rule"}, "summary": {"enabled": False}})
#--------------------------------------------------------------------------------

import importlib
import os
import sys
import threading

__all__ = ["configure", "configure_from_config", "read_bundle", "build_bundle", "dll_version", "default_binding_dir",
           "validate_bundle"]     # [bong][2026-12-16] 번들 점검 (AR-002)

#----------------------------------------------------------------------
# 전역 변수
#----------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))   # AgenticRAG 폴더
_settings = {"binding_dir": "", "lib_path": ""}     # configure() 로 바꾸는 값
_reader = None                                      # 읽기 전용 핸들 (한 번 열어 계속 씀)
_reader_lock = threading.Lock()                     # 핸들 하나는 한 번에 작업 하나 (DLL 규칙)


#------------------------------------------------------------------
# 기본 바인딩 폴더
#=> AgenticRAG 옆에 OKF-WikiBuilder 저장소가 있다고 보고 그 bindings/python 을 쓴다.
#
# -in: 없음
#
# -out: path = '/…/OKF-WikiBuilder/bindings/python' (절대경로, 있는지는 보지 않음)
# -out: error = 예외 없음
#------------------------------------------------------------------
def default_binding_dir()->str:
    return os.path.normpath(os.path.join(PROJECT_ROOT, "..", "OKF-WikiBuilder", "bindings", "python"))


#------------------------------------------------------------------
# DLL · 바인딩 위치 정하기
#=> config.toml [okf.dll] 값을 넣을 때 쓴다. 빈 값은 "기본값을 써라" 는 뜻이다.
#    이미 열어 둔 읽기 핸들은 닫아서 다음 호출 때 새 위치로 다시 연다.
#
# -in: binding_dir = okf_builder 패키지가 든 폴더 (상대경로면 project_root 기준, 기본 '')
# -in: lib_path    = DLL 파일 경로 (상대경로면 project_root 기준, 기본 '')
# -in: project_root = 상대경로 기준 폴더 (기본 AgenticRAG 폴더)
#
# -out: 없음
# -out: error = 예외 없음
#------------------------------------------------------------------
def configure(binding_dir:str="", lib_path:str="", project_root:str=""):
    global _reader
    base = project_root or PROJECT_ROOT
    # 상대경로는 config.toml 이 있는 폴더 기준으로 풀어 둔다 (실행 폴더가 달라도 같은 파일을 찾게)
    _settings["binding_dir"] = os.path.normpath(os.path.join(base, binding_dir)) if binding_dir else ""
    _settings["lib_path"] = os.path.normpath(os.path.join(base, lib_path)) if lib_path else ""
    with _reader_lock:
        if _reader is not None:
            _reader.close()
            _reader = None


#------------------------------------------------------------------
# config.toml [okf.dll] 로 위치 정하기
#=> CLI · 평가가 시작할 때 부른다. 절이 없으면 기본 위치(옆 저장소 · 환경변수)를 쓴다.
#
# -in: config = load_config 결과 dict ("_root" = config.toml 폴더)
#
# -out: 없음
# -out: error = 예외 없음
#------------------------------------------------------------------
def configure_from_config(config:dict):
    dll_config = config.get("okf", {}).get("dll", {})
    configure(binding_dir=dll_config.get("binding_dir", ""), lib_path=dll_config.get("lib_path", ""),
              project_root=config.get("_root", ""))


#------------------------------------------------------------------
# okf_builder 바인딩 모듈 가져오기
#=> 바인딩은 OKF-WikiBuilder 저장소 안에 있으므로 그 폴더를 sys.path 에 넣고 import 한다.
#    1) 바인딩 폴더 고르기 (configure → OKFB_BINDING → 기본)
#    2) sys.path 맨 앞에 넣고 import
#
# -in: 없음
#
# -out: module = okf_builder 모듈 (OkfBuilder · OkfbError 를 가짐)
# -out: error = 폴더나 모듈이 없으면 ImportError
#------------------------------------------------------------------
def _binding_module():
    binding_dir = _settings["binding_dir"] or os.environ.get("OKFB_BINDING", "") or default_binding_dir()
    if not os.path.isdir(os.path.join(binding_dir, "okf_builder")):
        raise ImportError(f'okf_builder 바인딩 폴더가 없음:{binding_dir} ([okf.dll].binding_dir 또는 OKFB_BINDING 으로 지정)')
    # 같은 이름의 다른 모듈보다 먼저 찾히게 맨 앞에 넣는다
    if binding_dir not in sys.path:
        sys.path.insert(0, binding_dir)
    return importlib.import_module("okf_builder")


#------------------------------------------------------------------
# DLL 핸들 하나 열기
#=> 옵션을 넣어 OkfBuilder 를 만든다. DLL 경로는 configure 값이 있으면 그것, 없으면 바인딩이 찾는다.
#
# -in: options = DLL 열기 옵션 dict (OKF-WikiBuilder doc/연동설명서.md 7.1, 기본 {})
# -in: log     = 로그 함수 (level:int, msg:str) (기본 None)
# -in: llm     = 호스트 LLM 함수 (request:dict)->dict (기본 None = DLL 이 HTTP 로 부름)
#
# -out: builder = OkfBuilder
# -out: error = DLL 을 못 찾거나 ABI 가 다르면 OkfbError, 옵션 키가 틀리면 OkfbError(EINVAL)
#------------------------------------------------------------------
def open_builder(options:dict|None=None, log=None, llm=None):
    module = _binding_module()
    return module.OkfBuilder(options=options or {}, lib_path=_settings["lib_path"], log=log, llm=llm)


#------------------------------------------------------------------
# DLL 판 글
#
# -in: 없음
#
# -out: text = '0.1.1 okf=0.3 sdp>=0.7.0 prompts=plan-p2'
# -out: error = DLL 을 못 찾으면 OkfbError / ImportError
#------------------------------------------------------------------
def dll_version()->str:
    with _reader_lock:
        return _get_reader().version()


#------------------------------------------------------------------
# 읽기 핸들 (한 번 열고 재사용) — _reader_lock 을 잡은 상태에서만 부른다
#
# -in: 없음
#
# -out: builder = 읽기용 OkfBuilder
# -out: error = DLL 을 못 열면 OkfbError / ImportError
#------------------------------------------------------------------
def _get_reader():
    global _reader
    # 번들 읽기는 옵션이 필요 없으므로 기본값 핸들 하나를 계속 쓴다
    if _reader is None:
        _reader = open_builder(options={})
    return _reader


#------------------------------------------------------------------
# 번들 읽기 (DLL okfb_read_bundle)
#=> 번들 폴더의 개념 파일을 DLL 이 읽어 JSON 으로 준다. 앞머리 이름은 판과 상관없이 내부 이름(v0.3)으로 맞춰 온다.
#    1) 읽기 핸들 얻기 (한 번에 하나만 쓰도록 잠금)
#    2) okfb_read_bundle 호출 → dict
#
# -in: bundle_root = 번들 루트 폴더 (절대경로 권장)
#
# -out: data = {"root", "okf_version", "metadata", "concepts":[{rel_path, concept_id, type, title, description,
#               status, trust, tags, meta, body, links}], "non_concepts", "parse_errors"}
# -out: error = 폴더가 없으면 OkfbError(EIO), DLL 이 옛 판이면 OkfbError(ERUNTIME)
#------------------------------------------------------------------
def read_bundle(bundle_root:str)->dict:
    with _reader_lock:
        return _get_reader().read_bundle(os.path.abspath(bundle_root))


#------------------------------------------------------------------
# 번들 만들기 (DLL okfb_build) — 없으면 새로, 있으면 증분
#=> 원본 문서 폴더를 struct_docparse 로 파싱하고, (켜져 있으면) LLM 으로 구조 계획 · 요약 개념을 만들어 번들 폴더에 쓴다.
#    LLM 서버가 없으면 options 에 {"plan": {"mode": "rule"}, "summary": {"enabled": False}} 를 주면 규칙만으로 만든다.
#    1) 탐색기가 읽는 확장 키 접두어(x-arag-)를 기본으로 넣음
#    2) okfb_build 호출 (진행은 progress 함수로)
#
# -in: src_dirs   = 원본 폴더 목록 (절대경로)
# -in: bundle_dir = 번들 폴더 (절대경로)
# -in: options    = DLL 열기 옵션 dict (sdp · llm · plan · summary · kinds · bundle · host …)
# -in: call       = 호출 옵션 dict (source_root · files · only · replan …, 기본 {})
# -in: progress   = 함수(stage, done, total, item) (기본 None)
# -in: log        = 함수(level, msg) (기본 None)
#
# -out: result = 빌드 결과 JSON dict (counts · documents · failed · validate · conformant …)
# -out: error = 실패 시 OkfbError (EINVALID 면 result 속성에 결과가 있음 — 호출자가 판단)
#------------------------------------------------------------------
def build_bundle(src_dirs:list, bundle_dir:str, options:dict, call:dict|None=None, progress=None, log=None)->dict:
    build_options = dict(options or {})
    # 탐색기 · 색인기가 x-arag-src · x-arag-regulation 같은 키를 읽으므로 기본 접두어를 맞춘다
    host_options = dict(build_options.get("host", {}))
    host_options.setdefault("extension_prefix", "x-arag-")
    build_options["host"] = host_options

    builder = open_builder(options=build_options, log=log)
    try:
        return builder.build([os.path.abspath(path) for path in src_dirs], os.path.abspath(bundle_dir),
                             call=call or {}, progress=progress)
    finally:
        # 빌드 핸들은 일회용 — 옵션이 빌드마다 다를 수 있다
        builder.close()


#------------------------------------------------------------------
# [bong][2026-12-16] 번들 점검 (AR-002) — DLL okfb_validate_ex (OKF-WikiBuilder 0.1.2)
#=> 검사 규칙 · 수정 제안 · 오류장부 비교는 모두 WikiBuilder(Rust) 가 한다. 여기서는 부르기만 한다(규칙 이중 구현 없음).
#    1) 읽기 핸들 얻기 (한 번에 하나만 쓰도록 잠금)
#    2) 바인딩 · DLL 이 okfb_validate_ex 를 알면 그것으로 (경고 전부 · 오류장부)
#    3) 옛 DLL(0.1.1 이하)이면 okfb_validate 로 기존 규칙만 보고, 결과에 legacy=True 를 붙인다
#    4) 부적합(EINVALID)이어도 결과 JSON 은 있으므로 돌려준다 (종료 코드는 호출자가 정함)
#
# -in: bundle_root = 번들 루트 폴더 (절대경로 권장)
# -in: errorbook   = 오류장부 파일 경로 ('' 이면 장부를 쓰지 않음, 기본 '')
# -in: all_warnings = True 면 경고를 200개에서 자르지 않음 (기본 True)
# -in: status_trust_mismatch = stable 인데 verified 없음 규칙 켜기 (기본 False — WikiBuilder 기본값과 같게)
#
# -out: report = {"root","okfb_version","conformant","concepts","error_count","warning_count","error_counts",
#                 "warning_counts","errors":[…],"warnings":[…],("errorbook":{path,summary,closed,warning}),"legacy":bool}
#                 항목 = {issue_id, code, severity, path, message, (target), (suggestion), (status, first_seen, last_seen)}
# -out: error = 폴더가 없으면 OkfbError(EIO), DLL · 바인딩을 못 찾으면 OkfbError / ImportError
#------------------------------------------------------------------
def validate_bundle(bundle_root:str, errorbook:str="", all_warnings:bool=True, status_trust_mismatch:bool=False)->dict:
    bundle_path:str = os.path.abspath(bundle_root)
    errorbook_path:str = ""
    if errorbook:
        errorbook_path = os.path.abspath(errorbook)

    with _reader_lock:
        reader = _get_reader()

        # 1) 새 DLL 인지 — 바인딩에 validate_ex 가 있고 DLL 에 okfb_validate_ex 기호가 있어야 함
        has_binding_method = hasattr(reader, "validate_ex")
        has_dll_symbol = hasattr(reader.lib, "okfb_validate_ex")
        is_new_dll = has_binding_method and has_dll_symbol

        # 2) 부르기 — 부적합이면 OkfbError(EINVALID) 지만 result 에 보고서가 있다
        try:
            if is_new_dll:
                report = reader.validate_ex(bundle_path, all_warnings=all_warnings, errorbook=errorbook_path,
                                            status_trust_mismatch=status_trust_mismatch)
            else:
                report = reader.validate(bundle_path)
        except Exception as e:
            report = getattr(e, "result", None)
            has_report = isinstance(report, dict) and "conformant" in report
            if not has_report:
                raise   # 폴더 없음 · DLL 오류 등 — 보고서가 없으면 그대로 올림

    # 3) 옛 판 표시 (lint-okf 가 'WikiBuilder 0.1.2 이상 필요' 안내를 붙임)
    #    DLL 은 새 판인데 바인딩 폴더가 옛 판인 경우(바인딩 · DLL 을 다른 곳에서 가져옴)도 구분해 알린다
    report["legacy"] = not is_new_dll
    if not is_new_dll:
        if has_dll_symbol:
            report["legacy_reason"] = "바인딩(okf_builder)이 옛 판 — DLL 은 okfb_validate_ex 가 있음, [okf.dll].binding_dir 확인"
        else:
            report["legacy_reason"] = "DLL 이 0.1.1 이하 — okfb_validate_ex 없음"
    return report
