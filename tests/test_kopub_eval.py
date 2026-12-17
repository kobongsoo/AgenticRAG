#----------------------------------------------------------------------
# AR-013 KoPub-VDR 페이지 검색 평가 단위 시험 — 서버 · DB 없이 돈다 (가짜 hits · 가짜 parquet)
# - 대상 : arag_app.kopub (페이지 적중 · 변환 · 원인 분류 · 방식 비교 · DB 보호),
#          arag_app.evaluate (score_hits 회귀 · kopub 페이지 키 · load_items), arag_app.cli (kopub 인자)
# - 근거 : specs/AR-013-kopub-vdr-page-eval/tasks.md T004 · T006 · T008 · T010 · T015
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_kopub_eval.py -q
#----------------------------------------------------------------------
import json
import os

import pytest

from arag_app import evaluate as ev
from arag_app import kopub

DOC_PREFIX = "dataset/"
DOC_A = "KoPub_VDR/docs/prism/보고서A.pdf"
DOC_B = "KoPub_VDR/docs/prism/보고서B.pdf"
PATH_BY_DOC_ID = {"d_a": DOC_PREFIX + DOC_A, "d_b": DOC_PREFIX + DOC_B}


#----------------------------------------------------------------------
# 도우미 — 평가 문항 · 청크 · 설정
#----------------------------------------------------------------------
def make_item(gold_pages:list, item_type:str="visual")->dict:
    doc_paths:list = []
    for gold in gold_pages:
        if gold["doc"] not in doc_paths:
            doc_paths.append(gold["doc"])
    return {"id": "kopub-0001", "question": "q", "type": item_type, "answerable": True,
            "doc_paths": doc_paths, "gold_pages": gold_pages, "answer": "51,963가구에서 52,694가구로"}


def hit(doc_id:str, page_from, page_to=None)->dict:
    if page_to is None:
        page_to = page_from
    return {"doc_id": doc_id, "text": "글", "page_from": page_from, "page_to": page_to}


def make_config(tmp_path, db:str="agentic_rag_kopub")->dict:
    return {"_root": str(tmp_path),
            "mongo": {"db": db, "uri": "mongodb://unused"},
            "eval": {"doc_prefix": DOC_PREFIX, "distractor_prefix": "dataset/회사문서_방해문서/",
                     "runs_dir": str(tmp_path / "runs"), "kopub_db": "agentic_rag_kopub",
                     "evalset_kopub": "dataset/eval/evalset_kopub_v1.jsonl",
                     "kopub": {"page_ks": [1, 3, 5], "page_match": "any"}}}


#######################################################################################################
# T004 — page_hits
#######################################################################################################
def test_single_page_hit_rank_and_ks():
    item = make_item([{"doc": DOC_A, "page": 12}])
    hits = [hit("d_a", 3), hit("d_b", 12), hit("d_a", 12), hit("d_a", 20)]
    scores = kopub.page_hits(item=item, hits=hits, ks=[1, 3, 5], path_by_doc_id=PATH_BY_DOC_ID, doc_prefix=DOC_PREFIX)
    assert scores["page_recall@1"] == 0
    assert scores["page_recall@3"] == 1          # 3위 청크가 정답 쪽
    assert scores["page_recall@5"] == 1
    assert scores["first_page_rank"] == 3


def test_multi_page_chunk_covers_range():
    item = make_item([{"doc": DOC_A, "page": 12}])
    hits = [hit("d_a", 11, 13)]                  # page_from ≠ page_to — 범위 안이면 적중
    scores = kopub.page_hits(item=item, hits=hits, ks=[1], path_by_doc_id=PATH_BY_DOC_ID, doc_prefix=DOC_PREFIX)
    assert scores["page_recall@1"] == 1
    assert scores["pages_in_top@1"] == 3


def test_pageless_chunk_not_hit_and_counted():
    item = make_item([{"doc": DOC_A, "page": 12}])
    hits = [hit("d_a", None, None), hit("d_a", None, None), hit("d_a", 12)]
    scores = kopub.page_hits(item=item, hits=hits, ks=[1, 3], path_by_doc_id=PATH_BY_DOC_ID, doc_prefix=DOC_PREFIX)
    assert scores["page_recall@1"] == 0
    assert scores["page_recall@3"] == 1
    assert scores["pageless"] == 2


def test_same_page_number_other_doc_is_not_hit():
    item = make_item([{"doc": DOC_A, "page": 12}])
    hits = [hit("d_b", 12), hit("d_b", 11, 13)]
    scores = kopub.page_hits(item=item, hits=hits, ks=[1, 3, 5], path_by_doc_id=PATH_BY_DOC_ID, doc_prefix=DOC_PREFIX)
    assert scores["page_recall@5"] == 0
    assert scores["first_page_rank"] is None


def test_multiple_gold_pages_any_vs_all():
    item = make_item([{"doc": DOC_A, "page": 3}, {"doc": DOC_A, "page": 9}])
    hits = [hit("d_a", 9), hit("d_b", 1), hit("d_a", 3)]
    any_scores = kopub.page_hits(item=item, hits=hits, ks=[1, 3], path_by_doc_id=PATH_BY_DOC_ID, doc_prefix=DOC_PREFIX)
    all_scores = kopub.page_hits(item=item, hits=hits, ks=[1, 3], path_by_doc_id=PATH_BY_DOC_ID, doc_prefix=DOC_PREFIX,
                                 match="all")
    assert any_scores["page_recall@1"] == 1
    assert all_scores["page_recall@1"] == 0      # 9쪽만 들었음
    assert all_scores["page_recall@3"] == 1      # 3위에서 3쪽까지 다 들어옴


def test_no_gold_pages_returns_empty():
    assert kopub.page_hits(item={"id": "A1"}, hits=[hit("d_a", 1)], ks=[1], path_by_doc_id=PATH_BY_DOC_ID,
                           doc_prefix=DOC_PREFIX) == {}


def test_fewer_hits_than_k():
    item = make_item([{"doc": DOC_A, "page": 2}])
    scores = kopub.page_hits(item=item, hits=[hit("d_a", 2)], ks=[1, 5], path_by_doc_id=PATH_BY_DOC_ID,
                             doc_prefix=DOC_PREFIX)
    assert scores["page_recall@5"] == 1
    empty_scores = kopub.page_hits(item=item, hits=[], ks=[1, 5], path_by_doc_id=PATH_BY_DOC_ID, doc_prefix=DOC_PREFIX)
    assert empty_scores["page_recall@5"] == 0


#######################################################################################################
# T008 — score_hits 회귀 (v2 문항은 키가 예전과 같음) · kopub 문항은 페이지 키 추가
#######################################################################################################
def test_score_hits_v2_keys_unchanged(tmp_path):
    config = make_config(tmp_path)
    v2_item = {"id": "A001", "question": "q", "doc_paths": ["회사문서/규정.pdf"], "answerable": True,
               "evidence": [{"quote": "숙박비"}]}
    path_by_doc_id = {"d_1": "dataset/회사문서/규정.pdf"}
    hits = [{"doc_id": "d_1", "text": "숙박비 한도"}]
    scores = ev.score_hits(item=v2_item, hits=hits, path_by_doc_id=path_by_doc_id, config=config)
    assert set(scores.keys()) == {"distractors", "doc_recall", "doc_hit", "rr", "evidence_hits"}
    # 쪽 정보가 있는 hits 를 줘도 정답 쪽이 없으면 키가 늘지 않음
    hits_with_pages = [{"doc_id": "d_1", "text": "숙박비 한도", "page_from": 1, "page_to": 1}]
    scores_with_pages = ev.score_hits(item=v2_item, hits=hits_with_pages, path_by_doc_id=path_by_doc_id, config=config)
    assert scores_with_pages == scores


def test_score_hits_kopub_adds_page_keys(tmp_path):
    config = make_config(tmp_path)
    item = make_item([{"doc": DOC_A, "page": 12}])
    scores = ev.score_hits(item=item, hits=[hit("d_b", 1), hit("d_a", 12)], path_by_doc_id=PATH_BY_DOC_ID,
                           config=config)
    assert scores["doc_hit"] == 1
    assert scores["page_recall@1"] == 0
    assert scores["page_recall@3"] == 1
    assert scores["rr"] == 0.5


def test_summarize_page_scores_types_and_failed(tmp_path):
    items = [make_item([{"doc": DOC_A, "page": 1}], "visual"), make_item([{"doc": DOC_B, "page": 1}], "text")]
    scores_list = [{"page_recall@1": 1, "page_recall@3": 1, "pages_in_top@1": 1, "pages_in_top@3": 3, "pageless": 0},
                   {"page_recall@1": 0, "page_recall@3": 0, "pages_in_top@1": 1, "pages_in_top@3": 3, "pageless": 3}]
    ok_paths = {DOC_PREFIX + DOC_A}               # B 문서는 색인 실패
    summary = kopub.summarize_page_scores(items=items, scores_list=scores_list, ks=[1, 3], ok_paths=ok_paths,
                                          doc_prefix=DOC_PREFIX)
    assert summary["page_recall@1"] == 0.5
    assert summary["page_recall@1.indexed"] == 1.0
    assert summary["page_recall@3.visual"] == 1.0
    assert summary["page_recall@3.text"] == 0.0
    assert summary["index_failed_items"] == 1
    assert summary["pageless_hits"] == 0.5        # 3 / (2문항 × 3)
    # 정답 쪽 없는 평가셋이면 빈 dict
    assert kopub.summarize_page_scores(items=[{"id": "A"}], scores_list=[{}], ks=[1], ok_paths=set(),
                                       doc_prefix=DOC_PREFIX) == {}


#######################################################################################################
# T010 — 운영 DB 보호
#######################################################################################################
def test_kopub_db_allowed(tmp_path):
    config = make_config(tmp_path)
    assert kopub.kopub_db_allowed("agentic_rag_kopub", config)
    assert kopub.kopub_db_allowed("agentic_rag_kopub_smoke", config)
    assert kopub.kopub_db_allowed("agentic_rag_kopub_ocr", config)
    assert not kopub.kopub_db_allowed("agentic_rag_sdp07", config)
    assert not kopub.kopub_db_allowed("agentic_rag_kopubx", config)
    config["eval"]["kopub_db"] = "agentic_rag_sdp07"          # 설정 실수여도 운영 DB 는 거부
    assert not kopub.kopub_db_allowed("agentic_rag_sdp07", config)


def test_run_search_compare_refuses_service_db(tmp_path):
    import asyncio
    config = make_config(tmp_path, db="agentic_rag_sdp07")
    with pytest.raises(ValueError):
        asyncio.run(ev.run_search_compare(config=config, set_name="kopub", name="x", variants=["text"]))


def test_cli_search_kopub_service_db_exit_2(tmp_path):
    import asyncio
    from arag_app import cli
    args = cli.build_arg_parser().parse_args(["eval", "search", "--set", "kopub", "--name", "x"])
    config = make_config(tmp_path, db="agentic_rag_sdp07")
    assert asyncio.run(cli.run_eval_command(config=config, args=args)) == 2


def test_cli_kopub_args():
    from arag_app import cli
    args = cli.build_arg_parser().parse_args(["eval", "kopub-import", "--name", "kopub", "--src", "dataset/KoPub_VDR/_raw",
                                              "--limit-docs", "20"])
    assert args.action == "kopub-import"
    assert args.limit_docs == 20
    assert "kopub" in ev.SET_NAMES


#######################################################################################################
# T006 — 변환 (원본 형식 흡수 · 평가셋 줄 모양 · 유형 매핑 · 누락 · --limit-docs)
#######################################################################################################
def test_map_query_type_and_ocr_text():
    assert kopub.map_query_type("Visual") == "visual"
    assert kopub.map_query_type("cross") == "cross"
    assert kopub.map_query_type("chart") == "unknown"
    assert kopub.ocr_to_text('[{"text": "가"}, {"text": "나"}]') == "가\n나"
    assert kopub.ocr_to_text("그냥 글") == "그냥 글"
    assert kopub.ocr_to_text(None) == ""


def test_choose_page_text_fallback():
    assert kopub.choose_page_text("본문 글자가 충분히 많은 쪽입니다 가나다라마바사", "ocr")[1] == "text"
    page_text, source = kopub.choose_page_text("", "스캔 쪽 OCR 글")
    assert (page_text, source) == ("스캔 쪽 OCR 글", "ocr")
    assert kopub.choose_page_text("  ", None) == ("", "empty")


def test_doc_rel_path_long_name_truncated():
    rel_path = kopub.doc_rel_path("public_pdf/prism/" + "가" * 120)
    assert rel_path.startswith("prism/")
    assert len(os.path.basename(rel_path).encode("utf-8")) <= kopub.MAX_NAME_BYTES + 4
    assert kopub.doc_rel_path("assembly_raw/국회/보고서") == "국회/보고서.pdf"


def test_build_evalset_rows_shape_and_missing():
    qa_rows = [{"id": "p_1", "query": "질문1", "answer": "답", "type": "visual", "domain": "사회", "ground_truth": [11]},
               {"id": "p_2", "query": "질문2", "answer": "답", "type": "text", "domain": "외교", "ground_truth": [99]},
               {"id": "p_3", "query": "질문3", "answer": "답", "type": "cross", "domain": "금융", "ground_truth": [20]}]
    page_location = {10: ("prism/A.pdf", 1), 11: ("prism/A.pdf", 2), 20: ("prism/B.pdf", 1)}
    rows, missing = kopub.build_evalset_rows(qa_rows=qa_rows, page_location=page_location)
    assert [row["id"] for row in rows] == ["kopub-0001", "kopub-0003"]
    assert rows[0]["gold_pages"] == [{"doc": "KoPub_VDR/docs/prism/A.pdf", "page": 2}]
    assert rows[0]["doc_paths"] == ["KoPub_VDR/docs/prism/A.pdf"]
    assert rows[0]["type"] == "visual"
    assert rows[0]["source"]["qid"] == "p_1"
    assert len(missing) == 1 and missing[0]["id"] == "kopub-0002"
    # --limit-docs : A 문서만 골랐으면 B 문항은 빠짐 (누락 아님)
    limited_rows, _ = kopub.build_evalset_rows(qa_rows=qa_rows, page_location=page_location,
                                               selected_paths={"prism/A.pdf"})
    assert [row["id"] for row in limited_rows] == ["kopub-0001"]


#----------------------------------------------------------------------
# 가짜 원본 parquet 3개 만들기 (문서 2 · 쪽 3 · 문항 3)
#----------------------------------------------------------------------
def write_fake_raw(raw_dir):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    os.makedirs(raw_dir, exist_ok=True)
    corpus = [{"id": "public_pdf/prism/B_1", "file_name": "B.pdf", "text": "B 문서 첫 쪽 본문 글자가 충분히 많습니다 가나다", "ocr": ""},
              {"id": "public_pdf/prism/A_1", "file_name": "A.pdf", "text": "", "ocr": "A 문서 스캔 쪽 OCR 글"},
              {"id": "public_pdf/prism/A_2", "file_name": "A.pdf", "text": "A 문서 둘째 쪽 표 2018 51,963 가구 본문", "ocr": ""}]
    annotations = [{"file_id": "public_pdf/prism/B", "file_name": "B.pdf", "down_url": "u", "page_indices": [0],
                    "query_indices": [1], "indication_of_the_source": "공공누리 제1유형"},
                   {"file_id": "public_pdf/prism/A", "file_name": "A.pdf", "down_url": "u", "page_indices": [1, 2],
                    "query_indices": [0, 2], "indication_of_the_source": "공공누리 제1유형"}]
    qa = [{"id": "public_pdf/prism/A_2", "query": "A 질문", "answer": "51,963", "type": "visual", "domain": "사회",
           "ground_truth": [2]},
          {"id": "public_pdf/prism/B_1", "query": "B 질문", "answer": "답", "type": "text", "domain": "외교",
           "ground_truth": [0]},
          {"id": "public_pdf/prism/A_1", "query": "A 질문2", "answer": "답", "type": "cross", "domain": "금융",
           "ground_truth": [1]}]
    pq.write_table(pa.Table.from_pylist(corpus), os.path.join(raw_dir, "SDS-KoPub-corpus.parquet"))
    pq.write_table(pa.Table.from_pylist(annotations), os.path.join(raw_dir, "SDS-KoPub-annotations.parquet"))
    pq.write_table(pa.Table.from_pylist(qa), os.path.join(raw_dir, "SDS-KoPub-QA.parquet"))


def test_import_kopub_end_to_end(tmp_path):
    pytest.importorskip("reportlab")
    try:
        kopub.find_font()
    except FileNotFoundError:
        pytest.skip("한글 글꼴 없음")
    raw_dir = tmp_path / "raw"
    write_fake_raw(str(raw_dir))
    out_docs = tmp_path / "KoPub_VDR" / "docs"
    out_evalset = tmp_path / "eval" / "evalset_kopub_v1.jsonl"
    summary = kopub.import_kopub(src=str(raw_dir), out_docs=str(out_docs), out_evalset=str(out_evalset))
    assert summary["docs"] == 2 and summary["pages"] == 3 and summary["items"] == 3 and summary["missing"] == 0
    assert summary["page_sources"] == {"text": 2, "ocr": 1, "empty": 0, "absent": 0}
    assert summary["types"] == {"visual": 1, "text": 1, "cross": 1}
    rows = [json.loads(line) for line in open(out_evalset, encoding="utf-8")]
    assert rows[0]["gold_pages"] == [{"doc": "KoPub_VDR/docs/prism/A.pdf", "page": 2}]
    assert (out_docs / "prism" / "A.pdf").is_file()
    # PDF 는 원본 쪽 수 그대로 (쪽 번호 유지)
    pdf_bytes = (out_docs / "prism" / "A.pdf").read_bytes()
    assert pdf_bytes.count(b"/Type /Page\n") + pdf_bytes.count(b"/Type /Page ") >= 2 or b"/Count 2" in pdf_bytes
    # 쪽 출처 목록 (docs 폴더 부모)
    manifest_rows = [json.loads(line) for line in open(tmp_path / "KoPub_VDR" / "_manifest.jsonl", encoding="utf-8")]
    sources_by_doc = {row["doc"]: row["page_sources"] for row in manifest_rows}
    assert sources_by_doc["KoPub_VDR/docs/prism/A.pdf"] == ["ocr", "text"]
    # 다시 돌리면 PDF 는 그대로 두고(지문 유지), --limit-docs 1 이면 이름순 첫 문서(A)의 문항만
    first_bytes = pdf_bytes
    again = kopub.import_kopub(src=str(raw_dir), out_docs=str(out_docs), out_evalset=str(out_evalset), limit_docs=1)
    assert again["docs"] == 1 and again["items"] == 2 and again["skipped_pdf"] == 1
    assert (out_docs / "prism" / "A.pdf").read_bytes() == first_bytes


def test_write_text_pdf_is_deterministic(tmp_path):
    pytest.importorskip("reportlab")
    try:
        font_path = kopub.find_font()
    except FileNotFoundError:
        pytest.skip("한글 글꼴 없음")
    pages = ["첫 쪽 " * 300, "", "셋째 쪽"]
    kopub.write_text_pdf(pdf_path=str(tmp_path / "a.pdf"), pages=pages, font_path=font_path)
    kopub.write_text_pdf(pdf_path=str(tmp_path / "b.pdf"), pages=pages, font_path=font_path)
    assert (tmp_path / "a.pdf").read_bytes() == (tmp_path / "b.pdf").read_bytes()


#######################################################################################################
# T015 — 원인 분류 · 유형별 비율 · 답 수치 포함률
#######################################################################################################
def test_answer_numbers_and_coverage():
    numbers = kopub.answer_numbers("2018년부터 51,963가구에서 52,694가구로, 64.8% 1곳")
    assert numbers == ["2018", "51963", "52694", "64.8"]
    assert kopub.number_coverage(numbers, "2018 51,963 52.694") == 0.5     # 공백 · 콤마는 지우고 비교, 52.694 ≠ 52694
    assert kopub.number_coverage([], "글") is None


def test_classify_miss():
    assert kopub.classify_miss(doc_indexed=False, gold_chunks=0) == "doc_failed"
    assert kopub.classify_miss(doc_indexed=True, gold_chunks=0) == "no_chunk"
    assert kopub.classify_miss(doc_indexed=True, gold_chunks=2) == "out_of_k"


def test_diagnose_misses_causes_and_ratios():
    items_by_id = {
        "k1": make_item([{"doc": DOC_A, "page": 5}], "visual") | {"id": "k1"},
        "k2": make_item([{"doc": DOC_A, "page": 7}], "visual") | {"id": "k2"},
        "k3": make_item([{"doc": DOC_B, "page": 1}], "text") | {"id": "k3"},
        "k4": make_item([{"doc": DOC_A, "page": 1}], "text") | {"id": "k4"},
    }
    page_rows = [{"id": "k1", "variant": "h", "type": "visual", "page_recall@3": 0},
                 {"id": "k2", "variant": "h", "type": "visual", "page_recall@3": 0},
                 {"id": "k3", "variant": "h", "type": "text", "page_recall@3": 0},
                 {"id": "k4", "variant": "h", "type": "text", "page_recall@3": 1}]      # 맞춘 문항은 빠짐
    chunk_index = {(DOC_PREFIX + DOC_A, 5): ["d_a:4"]}                                   # 7쪽 청크 없음
    chunk_text = {"d_a:4": "표 51,963 가구"}
    ok_paths = {DOC_PREFIX + DOC_A}                                                      # B 색인 실패
    candidates_by_id = {"k1": ["d_b:0", "d_a:9", "d_a:4"]}
    page_source = {(DOC_A, 5): "text", (DOC_A, 7): "ocr"}
    rows, summary = kopub.diagnose_misses(page_rows=page_rows, items_by_id=items_by_id, chunk_index=chunk_index,
                                          chunk_text=chunk_text, ok_paths=ok_paths, candidates_by_id=candidates_by_id,
                                          page_source=page_source, k=3, doc_prefix=DOC_PREFIX)
    by_id = {row["id"]: row for row in rows}
    assert set(by_id) == {"k1", "k2", "k3"}
    assert by_id["k1"]["cause"] == "out_of_k" and by_id["k1"]["best_rank"] == 3
    assert by_id["k1"]["number_coverage"] == 0.5                  # 51963 있음 · 52694 없음
    assert by_id["k2"]["cause"] == "no_chunk" and by_id["k2"]["ocr"] is True
    assert by_id["k3"]["cause"] == "doc_failed"
    visual = summary["by_type"]["visual"]
    assert visual["misses"] == 2 and visual["no_chunk"] == 0.5 and visual["out_of_k"] == 0.5
    assert visual["extraction_failed"] == 0.5
    assert summary["by_type"]["all"]["misses"] == 3


#######################################################################################################
# 방식 비교 — AR-014 쌍대 부트스트랩 재사용
#######################################################################################################
def test_compare_variants_uses_bootstrap():
    pytest.importorskip("numpy")
    page_rows:list = []
    for index in range(40):
        item_id = f'k{index}'
        item_type = "visual" if index % 2 == 0 else "text"
        page_rows.append({"id": item_id, "variant": "text", "type": item_type, "page_recall@3": 0})
        page_rows.append({"id": item_id, "variant": "hybrid", "type": item_type,
                          "page_recall@3": 1 if index < 30 else 0})
    result = kopub.compare_variants(page_rows=page_rows, base_variant="text", new_variants=["hybrid"], ks=[3])
    stats = result["hybrid"]["page_recall@3"]["all"]
    assert stats["n"] == 40
    assert stats["diff"] == pytest.approx(0.75)
    assert stats["verdict"] == "채택 가능"
    assert result["hybrid"]["page_recall@3"]["visual"]["n"] == 20
    # 같은 입력이면 같은 결과 (시드 고정)
    again = kopub.compare_variants(page_rows=page_rows, base_variant="text", new_variants=["hybrid"], ks=[3])
    assert again == result


def test_format_kopub_report_has_tables():
    report = {"name": "x", "variant": "h", "base_variant": "text",
              "diag": {"k": 3, "misses": 1, "by_type": {"all": {"misses": 1, "doc_failed": 0.0, "no_chunk": 1.0,
                                                                 "out_of_k": 0.0, "extraction_failed": 1.0,
                                                                 "in_candidates": 0.0, "numbers_checked": 0,
                                                                 "numbers_missing_in_text": None, "ocr_pages": 0}}},
              "compare": None}
    text = kopub.format_kopub_report(report)
    assert "놓친 문항 원인" in text and "| all | 1 |" in text


def test_choose_page_text_prefer_ocr():
    long_text = "pypdf 로 뽑은 본문 글자가 충분히 많은 쪽입니다"
    long_ocr = "| 구분 | 2018 | 2022 |\n| 주택소유 | 51,963 | 52,694 |"
    assert kopub.choose_page_text(long_text, long_ocr, prefer="ocr") == (long_ocr, "ocr")
    assert kopub.choose_page_text(long_text, "", prefer="ocr") == (long_text, "text")
    assert kopub.choose_page_text(long_text, long_ocr)[1] == "text"


#######################################################################################################
# 쪽 단위 적중 page_unit_recall@k — 청크가 덮는 쪽을 순위대로 펼쳐 앞 k쪽 (논문 Recall@k 와 같은 단위)
#######################################################################################################
def test_page_unit_recall_counts_pages_not_chunks():
    item = make_item([{"doc": DOC_A, "page": 13}])
    # 1위 청크가 11~12쪽(두 쪽), 2위가 정답 13쪽 → 청크 기준 @1 은 놓침, @3 은 적중 / 쪽 단위 @1·@2 놓침, @3 적중
    hits = [hit("d_a", 11, 12), hit("d_a", 13), hit("d_b", 13)]
    scores = kopub.page_hits(item=item, hits=hits, ks=[1, 2, 3], path_by_doc_id=PATH_BY_DOC_ID, doc_prefix=DOC_PREFIX)
    assert scores["page_recall@2"] == 1
    assert scores["page_unit_recall@2"] == 0      # 앞 두 쪽 = 11 · 12
    assert scores["page_unit_recall@3"] == 1
    # 같은 쪽을 여러 청크가 덮으면 한 번만 셈
    hits_dup = [hit("d_a", 5), hit("d_a", 5), hit("d_a", 13)]
    dup_scores = kopub.page_hits(item=item, hits=hits_dup, ks=[2], path_by_doc_id=PATH_BY_DOC_ID, doc_prefix=DOC_PREFIX)
    assert dup_scores["page_unit_recall@2"] == 1


def test_summary_has_page_unit_recall():
    items = [make_item([{"doc": DOC_A, "page": 1}], "visual")]
    scores_list = [{"page_recall@1": 1, "page_unit_recall@1": 0, "pages_in_top@1": 2, "pageless": 0}]
    summary = kopub.summarize_page_scores(items=items, scores_list=scores_list, ks=[1], ok_paths={DOC_PREFIX + DOC_A},
                                          doc_prefix=DOC_PREFIX)
    assert summary["page_unit_recall@1"] == 0.0
    assert summary["page_unit_recall@1.visual"] == 0.0


def test_diagnose_misses_unit_metric():
    items_by_id = {"k1": make_item([{"doc": DOC_A, "page": 5}], "visual") | {"id": "k1"}}
    page_rows = [{"id": "k1", "variant": "h", "type": "visual", "page_recall@3": 1, "page_unit_recall@3": 0}]
    rows, summary = kopub.diagnose_misses(page_rows=page_rows, items_by_id=items_by_id,
                                          chunk_index={(DOC_PREFIX + DOC_A, 5): ["d_a:4"]}, chunk_text={},
                                          ok_paths={DOC_PREFIX + DOC_A}, candidates_by_id={}, page_source={},
                                          k=3, doc_prefix=DOC_PREFIX, metric="page_unit_recall")
    assert len(rows) == 1 and summary["metric"] == "page_unit_recall"
