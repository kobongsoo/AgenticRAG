#----------------------------------------------------------------------
# arag_parse.normalize 단위 시험 — 서버 · DB 없이 돈다
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests -q
#----------------------------------------------------------------------
import unicodedata
from datetime import datetime, timezone

from arag_parse.normalize import (make_card, make_chunk_rows, make_doc_id, make_section_rows,
                                  strip_prefix_line)


#----------------------------------------------------------------------
# 시험용 파서 결과 (절 2개 + 절 없는 청크 1개)
# -out: result:dict = 파서 결과 모양
#----------------------------------------------------------------------
def make_fake_result()->dict:
    chunks = [
        {"no": 0, "section_id": 1, "path": ["제1조 목적"], "tokens": 10, "hash": "h0", "body_hash": "b0",
         "page_from": 1, "page_to": 1, "text": "[규정 > 제1조 목적]\n이 규정은 …"},
        {"no": 1, "section_id": 2, "path": ["제2조 적용"], "tokens": 20, "hash": "h1", "body_hash": "b1",
         "page_from": 1, "page_to": 2, "text": "[규정 > 제2조 적용]\n① 모든 직원에게"},
        {"no": 2, "section_id": 2, "path": ["제2조 적용"], "tokens": 30, "hash": "h2", "body_hash": "b2",
         "page_from": 2, "page_to": 3, "text": "[규정 > 제2조 적용]\n② 다만 …"},
        {"no": 3, "section_id": None, "path": [], "tokens": 5, "hash": "h3", "body_hash": "b3",
         "page_from": None, "page_to": None, "text": "[규정]\n부칙"},
    ]
    return {"format": "docx", "chunks": chunks}


# doc_id 는 NFD · NFC 경로에서 같아야 한다 (macOS 파일 이름이 NFD 로 올 때가 있음)
def test_doc_id_same_for_nfd_and_nfc():
    nfc_path = "/tmp/경조사규정.doc"
    nfd_path = unicodedata.normalize("NFD", nfc_path)
    assert nfd_path != nfc_path
    assert make_doc_id(nfc_path) == make_doc_id(nfd_path)
    assert make_doc_id(nfc_path).startswith("d_")


# 접두 줄 떼기 — 접두 줄이 없으면 그대로
def test_strip_prefix_line():
    assert strip_prefix_line("[문서 > 절]\n본문") == "본문"
    assert strip_prefix_line("본문만") == "본문만"
    assert strip_prefix_line("[문서]") == "[문서]"       # 줄바꿈이 없으면 본문이 없는 것이라 그대로


# 청크 행 · 절 행 — 절 2개만 생기고(절 없는 청크 제외), 둘째 절은 접두 줄이 한 번만
def test_chunk_and_section_rows():
    now = datetime.now(timezone.utc)
    chunk_rows = make_chunk_rows(result=make_fake_result(), doc_id="d_x", doc_title="규정",
                                 acl_groups=["all"], now=now)
    assert [row["_id"] for row in chunk_rows] == ["d_x:0", "d_x:1", "d_x:2", "d_x:3"]
    assert chunk_rows[0]["acl_groups"] == ["all"]

    section_rows = make_section_rows(chunk_rows=chunk_rows)
    assert len(section_rows) == 2
    second = section_rows[1]
    assert second["_id"] == "d_x:2"
    assert second["nos"] == [1, 2]
    assert second["tokens"] == 50
    assert second["page_from"] == 1 and second["page_to"] == 3
    assert second["text"].count("[규정 > 제2조 적용]") == 1
    assert "② 다만" in second["text"]


# 문서 카드 — 절 경로를 겹치지 않게, 글자 수 상한
def test_card():
    now = datetime.now(timezone.utc)
    chunk_rows = make_chunk_rows(result=make_fake_result(), doc_id="d_x", doc_title="규정",
                                 acl_groups=["all"], now=now)
    card = make_card(doc_title="규정", chunk_rows=chunk_rows, max_chars=300)
    assert card == "규정 — 제1조 목적 · 제2조 적용"
    assert len(make_card(doc_title="규정", chunk_rows=chunk_rows, max_chars=5)) == 5
