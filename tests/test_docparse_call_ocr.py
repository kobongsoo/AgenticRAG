#----------------------------------------------------------------------
# AR-013 2차 — DocParserWrapper 의 파싱 호출 OCR 옵션 (missing_digits) 시험
# - 실행 : .venv/bin/python -m pytest tests/test_docparse_call_ocr.py -q
# - 실제 파서 DLL 을 쓴다 (config/config.toml [parser]) — 없으면 건너뜀
#----------------------------------------------------------------------
import os

import pytest

from arag_app.config import load_config
from arag_parse.docparse import DocParserWrapper

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config.toml")


#----------------------------------------------------------------------
# 설정 읽기 => 파서 DLL 이 없으면 시험을 건너뜀
# -out: config:dict
#----------------------------------------------------------------------
def load_parser_config()->dict:
    if not os.path.isfile(CONFIG_PATH):
        pytest.skip("config/config.toml 없음")
    config = load_config(CONFIG_PATH)
    if not os.path.isfile(config["parser"]["lib_path"]):
        pytest.skip("파서 DLL 없음")
    return config


#----------------------------------------------------------------------
# 래퍼 만들기
# -option : call_ocr_options = 호출 OCR 옵션 (default=None)
# -out: parser:DocParserWrapper
#----------------------------------------------------------------------
def make_wrapper(call_ocr_options:dict|None=None)->DocParserWrapper:
    config = load_parser_config()
    parser = DocParserWrapper(lib_path=config["parser"]["lib_path"], binding_dir=config["parser"]["binding_dir"],
                              min_version=config["parser"]["min_version"], chunk_options=config["parser"]["chunk"],
                              call_ocr_options=call_ocr_options)
    return parser


#----------------------------------------------------------------------
# 옵션이 없으면 지문이 예전과 같아야 함 (운영 DB 를 다시 색인하지 않도록)
#----------------------------------------------------------------------
def test_hash_unchanged_without_call_options():
    plain = make_wrapper()
    empty = make_wrapper(call_ocr_options={})
    with_option = make_wrapper(call_ocr_options={"force_when": "missing_digits", "force_mode": "fill"})
    try:
        assert plain.options_hash == empty.options_hash          # 빈 사전 = 안 준 것과 같음
        assert plain.call_ocr_options == {}
        assert with_option.options_hash != plain.options_hash    # 켜면 지문이 바뀜 → 다시 색인
        assert with_option.call_ocr_options["force_when"] == "missing_digits"
    finally:
        plain.close()
        empty.close()
        with_option.close()


#----------------------------------------------------------------------
# 호출 옵션이 파서 바인딩의 parse(ocr=…) 로 그대로 넘어가는지 (바인딩을 가짜로 바꿔 확인)
#----------------------------------------------------------------------
def test_parse_passes_ocr_option(tmp_path):
    parser = make_wrapper(call_ocr_options={"force_when": "missing_digits"})
    calls:list = []

    # 가짜 바인딩 parse — 받은 인자만 기록
    def fake_parse(path, title=None, chunk=None, ocr=None):
        calls.append({"path": path, "chunk": chunk, "ocr": ocr})
        return {"blocks": [], "chunks": []}

    real_parser = parser.parser
    try:
        parser.parser = type("FakeBinding", (), {})()
        parser.parser.parse = fake_parse
        sample_path = str(tmp_path / "a.pdf")
        outcome = parser.parse(sample_path)
        assert outcome.rc == 0
        assert calls[0]["ocr"] == {"force_when": "missing_digits"}
        assert calls[0]["chunk"] is True
    finally:
        parser.parser = real_parser
        parser.close()


#----------------------------------------------------------------------
# 옵션이 없으면 ocr 인자를 아예 넘기지 않음 (예전 호출 그대로)
#----------------------------------------------------------------------
def test_parse_without_option_keeps_old_call(tmp_path):
    parser = make_wrapper()
    calls:list = []

    def fake_parse(path, title=None, chunk=None, **kwargs):
        calls.append(kwargs)
        return {"blocks": [], "chunks": []}

    real_parser = parser.parser
    try:
        parser.parser = type("FakeBinding", (), {})()
        parser.parser.parse = fake_parse
        parser.parse(str(tmp_path / "a.pdf"))
        assert calls[0] == {}                                    # ocr 키가 없어야 함
    finally:
        parser.parser = real_parser
        parser.close()
