#----------------------------------------------------------------------
# AR-017 T015 — KoPub 가져오기 --with-image 시험 (쪽 그림 + 보이지 않는 글자층 PDF)
#   1) write_image_pdf : 그림 쪽은 그림 1장 + 글자층(추출하면 원래 글), 글자는 보이지 않게(Tr 3), 그림 없는 쪽은 보이는 글
#   2) import_kopub(with_image=True) : 가짜 parquet(image 열 포함) → docs_img 폴더 · 평가셋 경로 앞부분 · 목록 이름
# - 실행 : .venv/bin/python -m pytest tests/test_kopub_with_image.py -q
# - 필요 : reportlab · pillow · pyarrow, 글 추출 확인은 pypdfium2 (없으면 건너뜀)
#----------------------------------------------------------------------
import io
import json
import os

import pytest

from arag_app import kopub


#----------------------------------------------------------------------
# 시험용 쪽 그림 바이트 (PNG)
# -in : width, height
# -out: bytes
#----------------------------------------------------------------------
def make_png_bytes(width:int=400, height:int=600)->bytes:
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([40, 300, 160, 560], fill=(70, 110, 180))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


#----------------------------------------------------------------------
# 시험 재료 확인 (없으면 건너뜀) → 글꼴 경로
#----------------------------------------------------------------------
def require_tools()->str:
    pytest.importorskip("reportlab")
    pytest.importorskip("PIL")
    try:
        return kopub.find_font()
    except FileNotFoundError:
        pytest.skip("한글 글꼴 없음")


#----------------------------------------------------------------------
# pypdfium2 로 쪽마다 (글, 이미지 수) 읽기
#----------------------------------------------------------------------
def read_pdf_pages(pdf_path:str)->list:
    pdfium = pytest.importorskip("pypdfium2")
    import pypdfium2.raw as pdfium_raw
    pages:list = []
    pdf = pdfium.PdfDocument(pdf_path)
    for page_index in range(len(pdf)):
        page = pdf[page_index]
        text = page.get_textpage().get_text_range()
        images = list(page.get_objects(filter=(pdfium_raw.FPDF_PAGEOBJ_IMAGE,)))
        pages.append((text, len(images), page.get_size()))
    pdf.close()
    return pages


#----------------------------------------------------------------------
# 쪽 하나의 글자 객체 그리기 방식 모음 (0 = 채움 · 보임, 3 = 보이지 않음)
#----------------------------------------------------------------------
def text_render_modes(pdf_path:str, page_index:int)->set:
    pdfium = pytest.importorskip("pypdfium2")
    import pypdfium2.raw as pdfium_raw
    modes:set = set()
    pdf = pdfium.PdfDocument(pdf_path)
    page = pdf[page_index]
    for text_object in page.get_objects(filter=(pdfium_raw.FPDF_PAGEOBJ_TEXT,)):
        modes.add(int(pdfium_raw.FPDFTextObj_GetTextRenderMode(text_object.raw)))
    pdf.close()
    return modes


def test_write_image_pdf_has_image_and_invisible_text(tmp_path):
    font_path = require_tools()
    image_path = tmp_path / "p1.img"
    image_path.write_bytes(make_png_bytes())
    long_text = "\n".join([f'{number}번째 줄 예산 2,345억 원' for number in range(1, 120)])   # 넘치면 줄 간격을 줄임
    pdf_path = str(tmp_path / "out" / "a.pdf")

    count = kopub.write_image_pdf(pdf_path=pdf_path, pages=[(long_text, str(image_path)), ("그림 없는 쪽 글", None)],
                                  font_path=font_path)
    assert count == 2
    pdf_bytes = open(pdf_path, "rb").read()

    pages = read_pdf_pages(pdf_path)
    assert text_render_modes(pdf_path, page_index=0) == {kopub.INVISIBLE_TEXT_MODE}   # 그림 쪽 글은 모두 보이지 않음
    assert text_render_modes(pdf_path, page_index=1) == {0}                           # 그림 없는 쪽은 보이는 글(채움)
    assert len(pages) == 2                                          # 원본 한 쪽 = PDF 한 쪽
    first_text, first_images, first_size = pages[0]
    assert first_images == 1
    assert abs(first_size[1] / first_size[0] - 600 / 400) < 0.01   # 쪽 비율 = 그림 비율
    flat_text = first_text.replace("\r", "").replace("\n", "")
    assert "1번째 줄 예산 2,345억 원" in flat_text and "119번째 줄" in flat_text   # 글자층 = 원래 글 (모두 쪽 안에)
    second_text, second_images, _ = pages[1]
    assert second_images == 0 and "그림 없는 쪽 글" in second_text

    # 같은 입력이면 같은 파일 (색인 지문 유지)
    again_path = str(tmp_path / "out" / "b.pdf")
    kopub.write_image_pdf(pdf_path=again_path, pages=[(long_text, str(image_path)), ("그림 없는 쪽 글", None)],
                          font_path=font_path)
    assert open(again_path, "rb").read() == pdf_bytes


#----------------------------------------------------------------------
# 가짜 원본 parquet 3개 (image 열 포함, 문서 1 · 쪽 2 — 2쪽은 그림 없음)
#----------------------------------------------------------------------
def write_fake_raw_with_images(raw_dir:str):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    os.makedirs(raw_dir, exist_ok=True)
    corpus = [{"id": "public_pdf/prism/A_1", "file_name": "A.pdf", "text": "A 문서 첫 쪽 본문 글자가 충분히 많습니다 가나다",
               "ocr": "", "image": {"bytes": make_png_bytes(), "path": "A_1.png"}},
              {"id": "public_pdf/prism/A_2", "file_name": "A.pdf", "text": "A 문서 둘째 쪽 표 2018 51,963 가구 본문",
               "ocr": "", "image": {"bytes": b"", "path": ""}}]
    annotations = [{"file_id": "public_pdf/prism/A", "file_name": "A.pdf", "down_url": "u", "page_indices": [0, 1],
                    "query_indices": [0], "indication_of_the_source": "공공누리 제1유형"}]
    qa = [{"id": "public_pdf/prism/A_2", "query": "A 질문", "answer": "51,963", "type": "visual", "domain": "사회",
           "ground_truth": [1]}]
    pq.write_table(pa.Table.from_pylist(corpus), os.path.join(raw_dir, "SDS-KoPub-corpus.parquet"))
    pq.write_table(pa.Table.from_pylist(annotations), os.path.join(raw_dir, "SDS-KoPub-annotations.parquet"))
    pq.write_table(pa.Table.from_pylist(qa), os.path.join(raw_dir, "SDS-KoPub-QA.parquet"))


def test_import_kopub_with_image(tmp_path):
    require_tools()
    raw_dir = tmp_path / "raw"
    write_fake_raw_with_images(str(raw_dir))
    out_docs = tmp_path / "KoPub_VDR" / "docs_img"
    out_evalset = tmp_path / "eval" / "evalset_kopub_v1_img.jsonl"

    summary = kopub.import_kopub(src=str(raw_dir), out_docs=str(out_docs), out_evalset=str(out_evalset),
                                 with_image=True)
    assert summary["docs"] == 1 and summary["items"] == 1 and summary["images"] == 1
    assert (out_docs / "prism" / "A.pdf").is_file()
    assert not (tmp_path / "KoPub_VDR" / kopub.IMAGE_CACHE_NAME).exists()          # 임시 그림 폴더 지움

    # 평가셋 · 목록의 문서 경로가 docs_img 를 따름 (색인 path 와 맞아야 쪽 적중이 잡힘)
    rows = [json.loads(line) for line in open(out_evalset, encoding="utf-8")]
    assert rows[0]["gold_pages"] == [{"doc": "KoPub_VDR/docs_img/prism/A.pdf", "page": 2}]
    manifest_path = tmp_path / "KoPub_VDR" / "_manifest_docs_img.jsonl"
    assert manifest_path.is_file() and not (tmp_path / "KoPub_VDR" / "_manifest.jsonl").exists()

    pages = read_pdf_pages(str(out_docs / "prism" / "A.pdf"))
    assert [image_count for _, image_count, _ in pages] == [1, 0]
    assert "51,963" in pages[1][0]
