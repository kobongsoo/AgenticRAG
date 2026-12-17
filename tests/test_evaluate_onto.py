#----------------------------------------------------------------------
# 온톨로지 평가셋 · 평가 지표 단위 시험 — 서버 · DB 없이 돈다
# - 대상 : arag_app.evaluate 의 핵심값 채점 · 정답 문서 재현율 · 유형 목록 · 판정 대상 · 판정 묶음 · 평가셋 읽기
# - 근거 : Plan/AgenticRAG_온톨로지통합_설계서_20261201.md 9.3 · 9.4
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests -q
#----------------------------------------------------------------------
import os

from arag_app.config import load_config
from arag_app.evaluate import (canonical_value_text, doc_recall, has_value, key_value_check, load_items,
                               make_packet, should_judge, types_of)

AGENTIC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 저장소 루트
CONFIG = {"eval": {"doc_prefix": "dataset/"}}                                # doc_recall 이 쓰는 설정만


#----------------------------------------------------------------------
# 금액은 원 단위 정수로, 공백 · 콤마는 지운다
#----------------------------------------------------------------------
def test_canonical_value_text():
    assert canonical_value_text("50만 원") == "500000원"
    assert canonical_value_text("500,000원") == "500000원"
    assert canonical_value_text("자녀당 연간 2백만원") == "자녀당연간2000000원"
    assert canonical_value_text("총액 8억원") == "총액800000000원"
    assert canonical_value_text("연 1 %") == "연1%"


#----------------------------------------------------------------------
# 앞뒤에 다른 숫자가 붙으면 다른 값 ("3일" ≠ "13일", "111" ≠ "1111")
#----------------------------------------------------------------------
def test_has_value_number_boundary():
    assert has_value("3일", canonical_value_text("예전에는 3일이었습니다"))
    assert not has_value("3일", canonical_value_text("13일입니다"))
    assert has_value("111", canonical_value_text("합계 111달러"))
    assert not has_value("111", canonical_value_text("합계 1111달러"))
    assert not has_value("1%", canonical_value_text("이자율 11%"))
    assert has_value("2025년 7월", canonical_value_text("2025년 7월 1일 개정부터"))


#----------------------------------------------------------------------
# 표기가 달라도 같은 금액이면 맞음 (O021: 50만원 = 500,000원)
#----------------------------------------------------------------------
def test_key_value_check_equal_amounts():
    item = {"must_include": ["50만원"], "must_not_include": []}
    result = key_value_check(item, "(150만원 - 50만원) × 50% = 500,000원을 받을 수 있습니다.")
    assert result["ok"] is True


#----------------------------------------------------------------------
# 있으면 안 되는 값이 있으면 틀림 (O022: 구버전 150,000원)
#----------------------------------------------------------------------
def test_key_value_check_forbidden():
    item = {"must_include": ["300,000원"], "must_not_include": ["150,000원"]}
    wrong = key_value_check(item, "15명 × 10,000원 = 15만원입니다.")
    assert wrong["ok"] is False
    assert wrong["missing"] == ["300,000원"]
    assert wrong["forbidden"] == ["150,000원"]
    right = key_value_check(item, "15명 × 2만원 = 30만원입니다.")
    assert right["ok"] is True


#----------------------------------------------------------------------
# 핵심값이 없는 문항은 채점하지 않는다 (None)
#----------------------------------------------------------------------
def test_key_value_check_none():
    assert key_value_check({"id": "O001"}, "아무 답") is None


#----------------------------------------------------------------------
# 정답 문서 재현율 = 정답 문서 중 들어온 비율 (중복 경로는 한 번만)
#----------------------------------------------------------------------
def test_doc_recall():
    item = {"doc_paths": ["doc/a.doc", "doc2/b.doc", "doc/a.doc"]}
    assert doc_recall(item, ["dataset/doc/a.doc", "dataset/doc1/x.pdf"], CONFIG) == 0.5
    assert doc_recall(item, ["dataset/doc/a.doc", "dataset/doc2/b.doc"], CONFIG) == 1.0
    assert doc_recall({"doc_paths": []}, ["dataset/doc/a.doc"], CONFIG) is None


#----------------------------------------------------------------------
# 유형 목록 — v2 유형이 앞, 나머지는 나온 순서
#----------------------------------------------------------------------
def test_types_of():
    assert types_of(["version", "single", "calc", "version", "reasoning"]) == ["single", "reasoning", "version", "calc"]


#----------------------------------------------------------------------
# 판정 대상 — 답 있는 문항 + judge_ac 문항, 오류 줄은 빼기
#----------------------------------------------------------------------
def test_should_judge():
    assert should_judge({"answerable": True}, {})
    assert not should_judge({"answerable": False}, {})
    assert should_judge({"answerable": False}, {"judge_ac": True})
    assert not should_judge({"answerable": True, "error": "x"}, {})


#----------------------------------------------------------------------
# 판정 묶음 — v2 는 예전과 같은 4칸, onto 는 type · note 를 더함
#----------------------------------------------------------------------
def test_make_packet_shape():
    item = {"question": "질문", "reference": "정답", "type": "version", "note": "흔한 오답"}
    v2_packet = make_packet("run", {"id": "A001", "set": "v2", "answer": "답"}, item)
    assert sorted(v2_packet.keys()) == ["answer", "pid", "question", "reference"]
    mismatch_packet = make_packet("run", {"id": "A001", "set": "mismatch", "answer": "답"}, item)
    assert sorted(mismatch_packet.keys()) == ["answer", "pid", "question", "reference"]
    onto_packet = make_packet("run", {"id": "O012", "set": "onto", "answer": "답"}, item)
    assert onto_packet["type"] == "version"
    assert onto_packet["note"] == "흔한 오답"


#----------------------------------------------------------------------
# 실제 온톨로지 평가셋 — 26문항, 경로는 doc2 (sample4 아님), 판정 대상 2개, 문서 파일이 있음
#----------------------------------------------------------------------
def test_onto_evalset_file():
    config = load_config(os.path.join(AGENTIC_ROOT, "config", "config.toml"))   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
    evalset_path = os.path.join(AGENTIC_ROOT, config["eval"]["evalset_onto"])
    if not os.path.isfile(evalset_path):
        return      # dataset/ 은 git 밖 — 평가셋이 없는 곳에서는 건너뜀

    os.chdir(AGENTIC_ROOT)          # load_items 는 설정의 상대 경로를 쓴다
    items = load_items(config, "onto")
    assert len(items) == 26
    judge_ac_count = 0
    for item in items:
        for path in item["doc_paths"]:
            assert not path.startswith("sample4/"), f'{item["id"]} 경로가 sample4:{path}'
            assert os.path.isfile(os.path.join(AGENTIC_ROOT, "dataset", path)), f'{item["id"]} 문서 없음:{path}'
        if item.get("judge_ac"):
            judge_ac_count += 1
    assert judge_ac_count == 2
