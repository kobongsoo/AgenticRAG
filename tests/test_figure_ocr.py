#----------------------------------------------------------------------
# AR-017 그림 · 표 쪽 숫자 채움 OCR 시험
#   1) 순수 함수 : 숫자 덩어리 · 쪽 요약 · 쪽 고르기 · 합침 기준(×1.5+3) · 합칠 줄 · 새 청크 행
#   2) 채움기    : 가짜 렌더 · 가짜 OCR(parse(png) 대신) 로 고르기 → 판단 → 채울 글
#   3) 색인기    : 가짜 파서 · 임베딩 · 저장소로 켬/끔 — 켬에서만 source='ocr_fill' 청크 · 기록, 끔은 예전과 같음
#   4) 지문      : 끔이면 options_hash 가 예전 값 그대로, 켜면 바뀜 (실제 파서 DLL — 없으면 건너뜀)
#   5) 통합      : 시험 PDF(그림 안에만 숫자)를 실제 파서 · 실제 OCR(CPU) 로 — pypdfium2 · DLL 없으면 건너뜀
# - 실행 : .venv/bin/python -m pytest tests/test_figure_ocr.py -q
# - 주의 : 파서 OCR 은 CPU(onnxruntime CPUExecutionProvider) — LLM 서버 · 맥 GPU 를 쓰지 않는다
#----------------------------------------------------------------------
import asyncio
import hashlib
import importlib.util
import os
import sys
from datetime import datetime, timezone

import pytest

from arag_parse.docparse import ParseOutcome, chunk_options_hash
from arag_parse.figure_ocr import (FILL_SOURCE, FigureOcrFiller, FigureOcrSettings, digit_groups, fill_lines,
                                   figure_hash_options, merge_rows, page_summaries, pick_pages, should_merge)
from arag_parse.indexer import Indexer, IndexerConfig
from arag_parse.normalize import append_extra_rows, count_ocr_pages, make_chunk_rows

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config.toml")
SAMPLES_DIR = os.path.join(PROJECT_ROOT, "tests", "samples", "figure_ocr")
NOW = datetime(2026, 12, 18, tzinfo=timezone.utc)


#======================================================================
# 시험 재료
#======================================================================

#----------------------------------------------------------------------
# 가짜 파서 결과 — 1쪽: 그림 제목(캡션)만, 2쪽: 표(숫자 적음), 3쪽: 숫자 많은 본문, 4쪽: 파서가 이미 OCR(ocr_fix)
#----------------------------------------------------------------------
def fake_result(fmt:str="pdf")->dict:
    blocks = [
        {"type": "caption", "text": "그림 1. 국방 R&D 예산 추이", "page": 1, "source": "parser"},
        {"type": "table", "text": "| 구분 | 비고 |\n| 가 | 나 |", "page": 2, "source": "parser"},
        {"type": "paragraph", "text": " ".join([f'{number}억' for number in range(10, 30)]), "page": 3, "source": "parser"},
        {"type": "paragraph", "text": "제8조제1항", "page": 4, "source": "ocr_fix"},
    ]
    chunks = [
        {"no": 0, "section_id": 1, "path": ["예산"], "page": 1, "page_from": 1, "page_to": 1, "tokens": 10,
         "source": "parser", "hash": "h0", "body_hash": "b0", "text": "[국방예산 > 예산]\n그림 1. 국방 R&D 예산 추이"},
        {"no": 1, "section_id": 1, "path": ["예산"], "page": 2, "page_from": 2, "page_to": 3, "tokens": 20,
         "source": "parser", "hash": "h1", "body_hash": "b1", "text": "[국방예산 > 예산]\n| 구분 | 비고 |"},
    ]
    return {"format": fmt, "pages": 4, "blocks": blocks, "chunks": chunks,
            "ocr": {"enabled": True, "done": [], "pending": [], "whole": False}}


# 가짜 OCR 글 — 1쪽(그림)에만 새 숫자가 많음
OCR_TEXT_BY_PAGE = {
    1: "국방 R&D 예산\n2,345억\n2,108억\n1,987억\n2021년 2022년 2023년\n2,345억",
    2: "구분 비고\n가 나",
}


#----------------------------------------------------------------------
# 가짜 채움기 부품 — 렌더는 쪽 번호를 담은 빈 파일, OCR 은 그 쪽 번호로 위 표에서 글을 꺼냄
#----------------------------------------------------------------------
def fake_render(pdf_path:str, page:int, dpi:int, out_path:str)->str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(str(page))
    return out_path


def fake_ocr(png_path:str)->str:
    with open(png_path, encoding="utf-8") as f:
        page = int(f.read())
    return OCR_TEXT_BY_PAGE.get(page, "")


def fake_figure_count(pdf_path:str, min_area:float)->dict:
    return {1: 1}                                   # 1쪽에만 그림 하나


def make_fake_filler(settings:FigureOcrSettings|None=None)->FigureOcrFiller:
    if settings is None:
        settings = FigureOcrSettings()
    return FigureOcrFiller(settings=settings, ocr_text_fn=fake_ocr, render_fn=fake_render,
                           figure_count_fn=fake_figure_count)


#======================================================================
# 1) 순수 함수
#======================================================================

def test_digit_groups_normalizes_commas_and_trailing_dots():
    assert digit_groups("2023년 예산 2,345억 원 (전년 대비 12.5%). 1개 항목 12.") == ["2023", "2345", "12.5", "12"]
    assert digit_groups("") == []
    assert digit_groups("1. 2. 3") == []           # 한 자리 수는 숫자 덩어리가 아님


def test_should_merge_rule_is_strictly_greater():
    assert should_merge(ocr_count=14, text_count=1) is True       # 14 > 4.5
    assert should_merge(ocr_count=4, text_count=0) is True        # 4 > 3
    assert should_merge(ocr_count=3, text_count=0) is False       # 3 > 3 아님 (ourfill 과 같은 '넘을 때만')
    assert should_merge(ocr_count=9, text_count=4) is False       # 9 > 9 아님
    assert should_merge(ocr_count=6, text_count=0, min_gain=[2.0, 5]) is True


def test_page_summaries_counts_tables_digits_and_ocr_pages():
    result = fake_result()
    result["ocr"]["done"] = [2]
    summaries = page_summaries(result)
    assert sorted(summaries.keys()) == [1, 2, 3, 4]
    assert summaries[1]["caption_blocks"] == 1 and summaries[1]["text_digit_groups"] == 0
    assert summaries[2]["table_blocks"] == 1 and summaries[2]["already_ocr"] is True     # ocr.done
    assert summaries[3]["text_digit_groups"] == 20
    assert summaries[4]["already_ocr"] is True                                           # ocr_fix 블록


def test_pick_pages_reasons_default_skips_table_only():
    # [bong][2026-12-18] 사용자 결정 — 표만 있는 쪽은 기본으로 고르지 않음 (figure_ocr_tables = false)
    summaries = page_summaries(fake_result())
    picks = pick_pages(summaries=summaries, figure_objects={1: 1, 3: 2, 4: 1}, max_text_digits=10, max_pages=50)
    reasons = {pick["page"]: pick["reason"] for pick in picks}
    assert reasons == {1: "figure", 2: "table_only_skipped", 3: "enough_digits", 4: "already_ocr"}
    assert [pick["page"] for pick in picks if pick["picked"]] == [1]
    assert [pick["page"] for pick in picks] == [1, 2, 3, 4]                 # 결과는 늘 쪽 번호 순서


def test_pick_pages_tables_on_reasons():
    summaries = page_summaries(fake_result())
    picks = pick_pages(summaries=summaries, figure_objects={1: 1}, max_text_digits=10, max_pages=50,
                       include_tables=True)
    reasons = {pick["page"]: pick["reason"] for pick in picks}
    assert reasons[1] == "figure" and reasons[2] == "table"
    assert [pick["page"] for pick in picks if pick["picked"]] == [1, 2]


#----------------------------------------------------------------------
# 표 켬 + 상한 — 그림 쪽을 먼저 채우고 남는 자리만 표 쪽 (앞쪽 표 쪽이 뒤쪽 그림 쪽을 밀어내지 않음)
#----------------------------------------------------------------------
def make_mixed_summaries()->dict:
    blocks:list = []
    for page in [1, 2, 3]:                          # 1~3쪽 = 표만
        blocks.append({"type": "table", "text": "| 가 | 나 |", "page": page, "source": "parser"})
    for page in [4, 5]:                             # 4~5쪽 = 그림 (아래 figure_objects)
        blocks.append({"type": "paragraph", "text": "그림 설명", "page": page, "source": "parser"})
    blocks.append({"type": "table", "text": "| 다 |", "page": 6, "source": "parser"})   # 6쪽 = 그림 + 표
    result = {"format": "pdf", "pages": 6, "blocks": blocks, "ocr": {"done": [], "whole": False}}
    return page_summaries(result)


def test_pick_pages_tables_on_figure_pages_first_under_cap():
    summaries = make_mixed_summaries()
    figure_objects = {4: 1, 5: 1, 6: 1}
    picks = pick_pages(summaries=summaries, figure_objects=figure_objects, max_text_digits=10, max_pages=4,
                       include_tables=True)
    reasons = {pick["page"]: pick["reason"] for pick in picks}
    assert reasons == {1: "table", 2: "page_limit", 3: "page_limit", 4: "figure", 5: "figure", 6: "figure+table"}
    assert [pick["page"] for pick in picks if pick["picked"]] == [1, 4, 5, 6]

    # 상한이 그림 쪽 수보다 작으면 그림 쪽만 (쪽 번호 앞에서부터), 표 쪽은 모두 page_limit
    tight = pick_pages(summaries=summaries, figure_objects=figure_objects, max_text_digits=10, max_pages=2,
                       include_tables=True)
    assert [pick["page"] for pick in tight if pick["picked"]] == [4, 5]
    assert {pick["page"]: pick["reason"] for pick in tight}[1] == "page_limit"

    # 표 끔이면 표 쪽은 상한과 상관없이 table_only_skipped
    off = pick_pages(summaries=summaries, figure_objects=figure_objects, max_text_digits=10, max_pages=2)
    assert {pick["page"]: pick["reason"] for pick in off}[1] == "table_only_skipped"
    assert {pick["page"]: pick["reason"] for pick in off}[6] == "page_limit"


def test_fill_lines_keeps_only_new_digit_lines_without_duplicates():
    lines = fill_lines(ocr_text=OCR_TEXT_BY_PAGE[1], text_digits={"2021"})
    assert lines == ["2,345억", "2,108억", "1,987억", "2021년 2022년 2023년"]    # 숫자 없는 줄 · 같은 줄 빠짐
    assert fill_lines(ocr_text="2021년\n가나다", text_digits={"2021"}) == []      # 이미 있는 숫자만


def test_merge_rows_inherits_page_acl_and_marks_source():
    result = fake_result()
    chunk_rows = make_chunk_rows(result=result, doc_id="d_1", doc_title="국방예산", acl_groups=["team_a"], now=NOW)
    rows = merge_rows(chunk_rows=chunk_rows, fills={3: "2,345억", 1: "1,987억"}, doc_id="d_1", doc_title="국방예산",
                      now=NOW)
    assert [row["page"] for row in rows] == [1, 3]
    assert [row["no"] for row in rows] == [2, 3]                  # 원문 마지막 번호(1) 다음부터
    for row in rows:
        assert row["source"] == FILL_SOURCE
        assert row["section_id"] is None                          # 부모 절 글은 그대로
        assert row["acl_groups"] == ["team_a"]
        assert row["page_from"] == row["page_to"] == row["page"]
        assert row["hash"].startswith("ocrfill_")
    assert rows[1]["text"].startswith("[국방예산 > 예산 > 3쪽 그림 · 표 숫자(OCR)]\n")   # 3쪽 = 1번 청크(2~3쪽) 경로

    merged = append_extra_rows(chunk_rows=chunk_rows, extra_rows=rows)
    assert [row["no"] for row in merged] == [0, 1, 2, 3]
    assert merged[0] is chunk_rows[0] and merged[0]["text"] == chunk_rows[0]["text"]   # 원문 행 그대로 (FR-005)
    assert append_extra_rows(chunk_rows=chunk_rows, extra_rows=[]) is chunk_rows


def test_count_ocr_pages_adds_fill_pages():
    result = fake_result()
    result["ocr"]["done"] = [4]
    assert count_ocr_pages(result) == 1
    assert count_ocr_pages(result, extra_pages=2) == 3


def test_settings_from_parser_config():
    assert FigureOcrSettings.from_parser_config({}) is None
    assert FigureOcrSettings.from_parser_config({"figure_ocr": ""}) is None
    settings = FigureOcrSettings.from_parser_config({"figure_ocr": "missing_numbers", "figure_ocr_max_pages": 7,
                                                     "figure_ocr_min_gain": [2, 1], "figure_ocr_dpi": 150})
    assert settings.max_pages == 7 and settings.min_gain == [2.0, 1.0] and settings.dpi == 150
    assert settings.tables is False                                    # 표만 있는 쪽은 기본 끔
    tables_on = FigureOcrSettings.from_parser_config({"figure_ocr": "missing_numbers", "figure_ocr_tables": True})
    assert tables_on.tables is True
    assert figure_hash_options(tables_on) != figure_hash_options(FigureOcrSettings())
    with pytest.raises(AssertionError):
        FigureOcrSettings.from_parser_config({"figure_ocr": "everything"})


#======================================================================
# 2) 채움기 (가짜 OCR)
#======================================================================

def test_filler_merges_only_figure_page(tmp_path):
    filler = make_fake_filler(settings=FigureOcrSettings(tables=True))   # 표 쪽도 OCR 하는 경로
    report = filler.run(pdf_path=str(tmp_path / "x.pdf"), result=fake_result())
    assert report["picked_pages"] == 2 and report["merged_pages"] == 1           # 1쪽(그림) · 2쪽(표) OCR, 1쪽만 합침
    assert list(report["fills"].keys()) == [1]
    assert "2,345억" in report["fills"][1]
    pages = {record["page"]: record for record in report["pages"]}
    assert pages[1]["merged"] is True and pages[1]["ocr_digits"] == 7
    assert pages[2]["merged"] is False                                             # 표 쪽은 새 숫자 없음
    assert pages[4]["reason"] == "already_ocr" and pages[4]["picked"] is False   # 중복 OCR 없음 (T014)


def test_filler_default_skips_table_only_page(tmp_path):
    report = make_fake_filler().run(pdf_path=str(tmp_path / "x.pdf"), result=fake_result())
    assert report["picked_pages"] == 1 and report["merged_pages"] == 1              # 1쪽(그림)만 OCR
    assert {record["page"]: record["reason"] for record in report["pages"]}[2] == "table_only_skipped"


def test_filler_skips_non_pdf():
    report = make_fake_filler().run(pdf_path="/x.docx", result=fake_result(fmt="docx"))
    assert report["skipped"] == "not_pdf" and report["picked_pages"] == 0 and report["fills"] == {}


def test_filler_survives_ocr_error(tmp_path):
    def broken_ocr(png_path:str)->str:
        raise RuntimeError("OCR 엔진 오류")
    filler = FigureOcrFiller(settings=FigureOcrSettings(), ocr_text_fn=broken_ocr, render_fn=fake_render,
                             figure_count_fn=fake_figure_count)
    report = filler.run(pdf_path=str(tmp_path / "x.pdf"), result=fake_result())
    assert report["merged_pages"] == 0 and report["fills"] == {}
    assert {record["page"]: record["reason"] for record in report["pages"]}[1] == "ocr_error"


#----------------------------------------------------------------------
# T014 — missing_digits 와 함께 켬: 파서가 고친 쪽(ocr_fix · ocr.done)은 다시 OCR 하지 않음
#----------------------------------------------------------------------
def test_filler_never_reocrs_parser_fixed_page(tmp_path):
    ocr_calls:list = []

    def counting_ocr(png_path:str)->str:
        ocr_calls.append(png_path)
        return fake_ocr(png_path)

    result = fake_result()
    result["blocks"][0]["source"] = "ocr_fix"      # 1쪽(그림 쪽)을 파서가 missing_digits 로 이미 고침
    filler = FigureOcrFiller(settings=FigureOcrSettings(tables=True), ocr_text_fn=counting_ocr, render_fn=fake_render,
                             figure_count_fn=fake_figure_count)
    report = filler.run(pdf_path=str(tmp_path / "x.pdf"), result=result)
    assert {record["page"]: record["reason"] for record in report["pages"]}[1] == "already_ocr"
    assert len(ocr_calls) == 1 and ocr_calls[0].endswith("page_2.png")         # 2쪽(표)만 OCR
    assert report["fills"] == {}


#======================================================================
# 3) 색인기 (가짜 파서 · 임베딩 · 저장소)
#======================================================================

class FakeParser:
    parser_name = "struct_docparse 0.7.0"
    options_hash = "fakehash0001"

    def __init__(self, result:dict):
        self.result = result

    def parse(self, file_path:str, title:str|None=None)->ParseOutcome:
        return ParseOutcome(result=self.result, rc=0, error=None, parse_ms=1.0)


class FakeEmbedder:
    model_name = "fake-embed"
    dim = 4

    async def embed(self, texts:list)->list:
        vectors:list = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([digest[0] / 255.0, digest[1] / 255.0, digest[2] / 255.0, digest[3] / 255.0])
        return vectors


class FakeStore:
    def __init__(self):
        self.documents:dict = {}
        self.chunks:dict = {}
        self.cache:dict = {}

    async def list_documents(self)->dict:
        return dict(self.documents)

    async def replace_document(self, document:dict, chunks:list, sections:list):
        self.documents[document["_id"]] = document
        self.chunks[document["_id"]] = chunks

    async def mark_document(self, doc_id:str, fields:dict):
        self.documents.setdefault(doc_id, {"_id": doc_id}).update(fields)

    async def get_cached_embeddings(self, keys:list)->dict:
        return {key: self.cache[key] for key in keys if key in self.cache}

    async def put_cached_embeddings(self, vectors:dict):
        self.cache.update(vectors)

    async def remove_document(self, doc_id:str):
        self.documents.pop(doc_id, None)


class FakeRecorder:
    def __init__(self):
        self.ended:dict = {}
        self.events:list = []

    def start_run(self, kind:str, data:dict)->str:
        return "j_test"

    def end_run(self, job_id:str, status:str, data:dict):
        self.ended = dict(data)

    def event(self, name:str, event:dict):
        self.events.append(event)

    def span(self, *args, **kwargs):
        return FakeSpan()


class FakeSpan:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def set(self, **kwargs):
        pass


#----------------------------------------------------------------------
# 시험 폴더에 PDF 하나 두고 색인 한 번
# -out: (store, recorder, summary)
#----------------------------------------------------------------------
def index_once(tmp_path, figure_filler)->tuple:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(exist_ok=True)
    (docs_dir / "국방예산.pdf").write_bytes(b"%PDF-fake")
    store = FakeStore()
    recorder = FakeRecorder()
    indexer = Indexer(parser=FakeParser(result=fake_result()), embedder=FakeEmbedder(), store=store,
                      config=IndexerConfig(project_root=str(tmp_path), roots=["docs"], extensions=[".pdf"]),
                      recorder=recorder, figure_filler=figure_filler)
    summary = asyncio.run(indexer.run())
    return store, recorder, summary


def test_indexer_off_keeps_old_shape(tmp_path):
    store, recorder, summary = index_once(tmp_path, figure_filler=None)
    document = list(store.documents.values())[0]
    chunks = list(store.chunks.values())[0]
    assert "ocr_fill" not in document and "ocr_fill" not in summary
    assert [chunk["source"] for chunk in chunks] == ["parser", "parser"]
    assert "ocr_fill_pages" not in recorder.ended                      # index_jobs 기록 모양도 예전 그대로
    assert recorder.events[0]["ocr_fill_pages"] == 0


def test_indexer_on_adds_fill_chunk_and_stats(tmp_path):
    store, recorder, summary = index_once(tmp_path, figure_filler=make_fake_filler(settings=FigureOcrSettings(tables=True)))
    document = list(store.documents.values())[0]
    chunks = list(store.chunks.values())[0]
    fill_chunks = [chunk for chunk in chunks if chunk["source"] == FILL_SOURCE]
    assert len(chunks) == 3 and len(fill_chunks) == 1
    assert fill_chunks[0]["page"] == 1 and "2,345억" in fill_chunks[0]["text"]
    assert len(fill_chunks[0]["embedding"]) == 4                        # 새 청크도 임베딩됨
    assert document["ocr_fill"]["picked_pages"] == 2 and document["ocr_fill"]["merged_pages"] == 1
    assert document["ocr_pages"] == 2                                   # 파서 OCR 0 + 그림 OCR 2쪽
    assert document["counts"]["chunks"] == 3
    assert recorder.ended["ocr_fill_pages"] == 2 and recorder.ended["ocr_fill_merged"] == 1   # FR-007 index_jobs
    assert recorder.events[0]["ocr_fill_pages"] == 2                    # index_events
    assert summary["ocr_fill"]["merged"] == 1


#======================================================================
# 4) status --ocr-pages 표 (US3)
#======================================================================

def test_status_ocr_pages_table(tmp_path):
    from arag_app.cli import format_ocr_fill_lines
    store, recorder, summary = index_once(tmp_path, figure_filler=make_fake_filler())
    document = list(store.documents.values())[0]
    lines = format_ocr_fill_lines(document)
    assert lines[0].startswith("*국방예산: OCR 1쪽 · 합침 1쪽")
    assert any(line.startswith("\t2 | 표만 있는 쪽 (figure_ocr_tables 끔)") for line in lines)
    assert any(line.startswith("\t1 | 그림 | 1 | 0 | 0 | 7 | 예") for line in lines)
    assert any(line.startswith("\t4 | 파서가 이미 OCR") for line in lines)
    assert "기록 없음" in format_ocr_fill_lines({"title": "x"})[0]


#======================================================================
# 5) 지문 (실제 파서 DLL)
#======================================================================

#----------------------------------------------------------------------
# 실제 파서 설정 읽기 (없으면 건너뜀)
#----------------------------------------------------------------------
def load_parser_config()->dict:
    from arag_app.config import load_config
    if not os.path.isfile(CONFIG_PATH):
        pytest.skip("config/config.toml 없음")
    config = load_config(CONFIG_PATH)
    if not os.path.isfile(config["parser"]["lib_path"]):
        pytest.skip("파서 DLL 없음")
    return config


def make_wrapper(config:dict, call_ocr_options:dict|None=None, figure_ocr_options:dict|None=None):
    from arag_parse.docparse import DocParserWrapper
    return DocParserWrapper(lib_path=config["parser"]["lib_path"], binding_dir=config["parser"]["binding_dir"],
                            min_version=config["parser"]["min_version"], chunk_options=config["parser"]["chunk"],
                            call_ocr_options=call_ocr_options, figure_ocr_options=figure_ocr_options)


def test_options_hash_unchanged_when_off_and_changes_when_on():
    config = load_parser_config()
    figure_options = figure_hash_options(FigureOcrSettings())
    missing_digits = {"force_when": "missing_digits", "force_mode": "fill"}
    wrappers = {
        "plain": make_wrapper(config),
        "empty": make_wrapper(config, figure_ocr_options={}),
        "figure": make_wrapper(config, figure_ocr_options=figure_options),
        "call": make_wrapper(config, call_ocr_options=missing_digits),
        "call_figure": make_wrapper(config, call_ocr_options=missing_digits, figure_ocr_options=figure_options),
        "figure_tables": make_wrapper(config, figure_ocr_options=figure_hash_options(FigureOcrSettings(tables=True))),
    }
    try:
        # 끔 = 오늘 지문 (청킹 옵션만으로 낸 값) → 운영 DB 다시 색인 없음 (SC-004)
        assert wrappers["plain"].options_hash == chunk_options_hash(config["parser"]["chunk"])
        assert wrappers["plain"].options_hash == "d0d43b4c1126"            # 운영 sdp07 · gov07 에 적힌 지문 (12-18 확인)
        assert wrappers["empty"].options_hash == wrappers["plain"].options_hash
        # AR-013 missing_digits 만 켠 지문도 예전 계산 그대로
        old_call_input = dict(config["parser"]["chunk"])
        old_call_input["_call_ocr"] = missing_digits
        assert wrappers["call"].options_hash == chunk_options_hash(old_call_input)
        # 켜면 바뀜
        assert wrappers["figure"].options_hash != wrappers["plain"].options_hash
        assert wrappers["call_figure"].options_hash not in [wrappers["call"].options_hash,
                                                             wrappers["figure"].options_hash]
        # [bong][2026-12-18] 그림 OCR 켬일 때 표 쪽 옵션도 지문을 바꿈
        assert wrappers["figure_tables"].options_hash != wrappers["figure"].options_hash
    finally:
        for wrapper in wrappers.values():
            wrapper.close()


#======================================================================
# 6) 통합 (T013) — 실제 파서 · 실제 OCR(CPU) · pypdfium2, 임베딩 · 저장소는 가짜
#======================================================================

def test_sample_pdf_figure_numbers_only_when_on(tmp_path):
    if importlib.util.find_spec("pypdfium2") is None:
        pytest.skip("pypdfium2 미설치 (선택 설치 arag_parse[figure_ocr])")
    pytest.importorskip("reportlab")
    pytest.importorskip("PIL")
    config = load_parser_config()
    sys.path.insert(0, SAMPLES_DIR)
    from make_samples import FIGURE_NUMBERS, make_figure_pdf
    try:
        pdf_path = make_figure_pdf(out_dir=str(tmp_path / "docs"))
    except FileNotFoundError:
        pytest.skip("한글 글꼴 없음")

    settings = FigureOcrSettings()
    plain = make_wrapper(config)
    figure = make_wrapper(config, figure_ocr_options=figure_hash_options(settings))
    try:
        # 끔 — 파서 결과에는 그림 속 숫자가 없음
        outcome = plain.parse(pdf_path)
        assert outcome.ok
        off_rows = make_chunk_rows(result=outcome.result, doc_id="d_s", doc_title="sample", acl_groups=["all"], now=NOW)
        off_text = "\n".join(row["text"] for row in off_rows)
        assert "2,345" not in off_text and "2345" not in off_text

        # 켬 — 그림 쪽만 OCR, 그림 속 숫자가 ocr_fill 청크로
        filler = FigureOcrFiller(settings=settings, ocr_text_fn=figure.ocr_image_text)
        report = filler.run(pdf_path=pdf_path, result=outcome.result)
        assert report["picked_pages"] == 1 and report["merged_pages"] == 1
        fill_rows = merge_rows(chunk_rows=off_rows, fills=report["fills"], doc_id="d_s", doc_title="sample", now=NOW)
        assert len(fill_rows) == 1 and fill_rows[0]["page"] == 1 and fill_rows[0]["source"] == FILL_SOURCE
        fill_digits = set(digit_groups(fill_rows[0]["text"]))
        found = [number for number in FIGURE_NUMBERS if digit_groups(number)[0] in fill_digits]
        assert len(found) >= 2, f'그림 속 숫자를 못 읽음:{fill_rows[0]["text"]}'

        # 검색 대용 확인 — "2,345" 를 담은 청크는 켬일 때 그림 쪽(1쪽) 청크뿐 (ask 는 LLM(GPU)이라 여기서 안 돌림)
        on_rows = append_extra_rows(chunk_rows=off_rows, extra_rows=fill_rows)
        matching_pages = [row["page"] for row in on_rows if "2345" in digit_groups(row["text"])]
        assert matching_pages == [1]
    finally:
        plain.close()
        figure.close()
