#----------------------------------------------------------------------
# AR-013 KoPub-VDR 페이지 검색 평가 (1단계) — 공개 한국어 공공문서 셋으로 페이지 단위 Recall@k
# - 원본 : Hugging Face SamsungSDS-Research/SDS-KoPub-VDR-Benchmark (CC BY-SA 4.0, 문서 361 · 쪽 40,781 · 문항 600)
#          SDS-KoPub-QA.parquet (질문 · 정답 쪽 번호) · SDS-KoPub-annotations.parquet (문서 → 쪽 · 문항)
#          SDS-KoPub-corpus.parquet (쪽 이미지 · pypdf 추출 글 · OCR 글, 약 22GB)
#          => 공개본에는 원본 PDF 가 없다(쪽 이미지 + 추출 글만). 그래서 쪽마다 추출 글(없으면 OCR 글)을
#             글자 층이 있는 PDF 한 쪽으로 다시 써서 기존 색인(index --root)이 쪽 번호(page_from · page_to)를 그대로 얻게 한다
# - 하는 일
#     · import_kopub     : 원본 → 색인용 PDF 폴더 + 평가셋(evalset_kopub_v1.jsonl) + 쪽 출처 목록(_manifest.jsonl)
#                          [bong][2026-12-18] AR-017 with_image=True 면 쪽 그림을 바탕에 깔고 글을 보이지 않는 글자층으로
#                          얹은 PDF (그림 · 표 쪽 OCR 채움을 실제 색인 경로로 재려고) — write_image_pdf
#     · page_hits        : 검색 결과 청크의 (문서, 쪽 범위)로 정답 쪽 적중 — page_recall@1 · @3 · @5 (any-hit)
#     · kopub_db_allowed : 운영 DB 로 이 평가를 돌리지 않게 DB 이름 검사
#     · diagnose_misses  : 놓친 문항의 원인 (doc_failed · no_chunk · out_of_k) + 정답 쪽 글에 답의 수치가 있는지
#     · compare_variants : 방식끼리 문항별 page_recall 차이 — AR-014 쌍대 부트스트랩(summarize_pairs) 그대로
# - 설치 : pyarrow (이미 있음), reportlab (PDF 쓰기 — uv pip install --python .venv/bin/python "reportlab==4.*")
# - 실행 : .venv/bin/python -m arag_app eval kopub-import --src dataset/KoPub_VDR/_raw [--limit-docs 20]
#          .venv/bin/python -m arag_app --db agentic_rag_kopub index --root dataset/KoPub_VDR/docs --no-prune
#          .venv/bin/python -m arag_app --db agentic_rag_kopub eval search --set kopub --name kopub_base \
#                  --variants text,vector,hybrid_1_1+rerank
#          .venv/bin/python -m arag_app --db agentic_rag_kopub eval kopub-diag --name kopub_base [--vs-name kopub_dump]
# - 출처 : https://huggingface.co/datasets/SamsungSDS-Research/SDS-KoPub-VDR-Benchmark
#          https://arxiv.org/abs/2511.04910 (SDS KoPub VDR 기술 보고서)
# - 근거 : specs/AR-013-kopub-vdr-page-eval/spec.md · plan.md · tasks.md
# - 주의 : 원본 · 변환 PDF 는 dataset/ 아래(git 제외)에만 둔다. 원본 안의 코드는 실행하지 않고 parquet 만 읽는다
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.kopub import page_hits, import_kopub
# scores = page_hits(item=item, hits=[{"doc_id": "d_1", "page_from": 3, "page_to": 4}], ks=[1, 3, 5],
#                    path_by_doc_id={"d_1": "dataset/KoPub_VDR/docs/prism/보고서.pdf"}, doc_prefix="dataset/")
# => {"page_recall@1": 1, "page_recall@3": 1, "page_recall@5": 1, "first_page_rank": 1, "pageless": 0, ...}
#--------------------------------------------------------------------------------
import hashlib
import json
import os
import re

__all__ = ["KOPUB_SET", "DEFAULT_PAGE_KS", "map_query_type", "ocr_to_text", "choose_page_text", "doc_rel_path",
           "build_evalset_rows", "import_kopub", "write_text_pdf", "write_image_pdf", "read_corpus_images",
           "page_hits", "kopub_settings",
           "kopub_db_allowed", "load_indexed_paths", "diagnose_misses", "compare_variants", "classify_miss",
           "answer_numbers", "number_coverage", "run_kopub_diag", "summarize_page_scores"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
KOPUB_SET = "kopub"                         # 평가셋 이름 (eval --set kopub)
DEFAULT_PAGE_KS = [1, 3, 5]                 # 페이지 Recall 을 낼 k 값들 (논문 표와 같은 1 · 3 · 5)
DEFAULT_PAGE_MATCH = "any"                  # 정답 쪽이 여러 개면 하나라도 맞으면 적중 (spec [NEEDS CLARIFICATION] 2 가정)
DEFAULT_KOPUB_DB = "agentic_rag_kopub"      # 이 평가 전용 DB (운영 DB 와 분리)
SMOKE_SUFFIX = "_smoke"                     # 스모크 DB 이름 꼬리 (agentic_rag_kopub_smoke 도 허용)
SERVICE_DB = "agentic_rag_sdp07"            # 운영 DB — 어떤 설정이어도 kopub 평가 거부
DEFAULT_EVALSET_KOPUB = "dataset/eval/evalset_kopub_v1.jsonl"   # 설정에 [eval].evalset_kopub 이 없을 때
DEFAULT_DOCS_DIR = "dataset/KoPub_VDR/docs"                     # 변환한 PDF 폴더 (색인 대상)
DOC_PATH_PREFIX = "KoPub_VDR/docs/"         # 평가셋 doc_paths 앞부분 (+ [eval].doc_prefix "dataset/" = 색인 path)
MANIFEST_NAME = "_manifest.jsonl"           # 문서별 쪽 출처(text · ocr · empty) 목록 — docs 폴더 바깥(부모)에 둠
MIN_TEXT_CHARS = 20                         # pypdf 추출 글이 이보다 짧으면(공백 뺀 글자 수) OCR 글을 씀 (스캔 쪽 · 그림 쪽)
MAX_NAME_BYTES = 180                        # 파일 이름 최대 바이트 (macOS 한계 255 — 한글은 3바이트라 넉넉히 자름)
QUERY_TYPES = {"text": "text", "visual": "visual", "cross": "cross"}   # 원본 유형 값 → 평가셋 유형 (모르면 unknown)
FONT_CANDIDATES = [                         # PDF 글자 층에 쓸 한글 글꼴 (앞에서부터 있는 것)
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/Library/Fonts/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]
PAGE_WIDTH = 595.0                          # A4 폭(pt)
PAGE_MIN_HEIGHT = 842.0                     # A4 높이(pt) — 글이 많으면 쪽 높이를 늘려 원본 한 쪽 = PDF 한 쪽을 지킨다
PAGE_MARGIN = 36.0                          # 여백(pt)
FONT_SIZE = 9.0                             # 글자 크기(pt) — 색인에는 글만 쓰이므로 보기 좋음보다 줄 수가 적은 쪽
LINE_HEIGHT = 12.0                          # 줄 간격(pt)
NUMBER_PATTERN = re.compile(r'\d[\d,]*(?:\.\d+)?')   # 답 속 수치 (51,963 · 64.8 · 2018)
MIN_NUMBER_DIGITS = 2                       # 한 자리 수(1 · 2 …)는 어디에나 있어 진단에서 뺌
# [bong][2026-12-18] AR-017 쪽 그림 PDF (with_image)
IMAGE_CACHE_NAME = "_page_img_cache"        # 코퍼스에서 꺼낸 쪽 그림을 잠시 두는 폴더 (out_docs 부모 아래, 끝나면 지움)
IMAGE_READ_BATCH = 64                       # 그림 열을 읽을 때 한 번에 읽는 행 수 (22GB 를 메모리에 다 올리지 않게)
INVISIBLE_TEXT_MODE = 3                     # PDF 글자 그리기 방식 3 = 보이지 않음 (글자층만 있고 그림 위에 안 보임)


#======================================================================
# 1) 원본 읽기 · 변환 (US1 FR-001 · FR-002)
#======================================================================

#----------------------------------------------------------------------
# parquet 읽기 => 행 dict 목록 (필요한 열만)
# -in : path = '.../SDS-KoPub-QA.parquet'
# -option : columns = ['id', 'query'] (default=None → 전부)
# -out: rows:list
#----------------------------------------------------------------------
def read_parquet_rows(path:str, columns:list|None=None)->list:
    import pyarrow.parquet as pq        # pip install pyarrow (evaluate 를 가져올 때 늘 필요하지 않게 함수 안에서)
    assert os.path.isfile(path), f'parquet not found:{path}'
    table = pq.read_table(path, columns=columns)
    return table.to_pylist()


#----------------------------------------------------------------------
# 코퍼스 쪽 읽기 => 원하는 행 번호의 (id · file_name · text · ocr) 만 — 이미지 열은 읽지 않음 (22GB 중 글만)
#   => annotations 의 page_indices 는 코퍼스 parquet 의 행 번호(0부터)다 (QA 의 ground_truth 도 같은 번호)
# -in : corpus_path, wanted = {14330, 14331, …} (None 이면 전부)
# -out: pages:dict = {행 번호: {"id","file_name","text","ocr"}}
#----------------------------------------------------------------------
def read_corpus_pages(corpus_path:str, wanted:set|None=None)->dict:
    import pyarrow.parquet as pq
    assert os.path.isfile(corpus_path), f'corpus not found:{corpus_path}'
    parquet_file = pq.ParquetFile(corpus_path)
    pages:dict = {}
    row_number = 0                          # 지금 읽는 묶음의 첫 행 번호
    for batch in parquet_file.iter_batches(batch_size=2048, columns=["id", "file_name", "text", "ocr"]):
        batch_rows = batch.to_pylist()
        for offset, row in enumerate(batch_rows):
            global_index = row_number + offset
            if wanted is None or global_index in wanted:
                pages[global_index] = row
        row_number += len(batch_rows)
    return pages


#----------------------------------------------------------------------
# [bong][2026-12-18] AR-017 코퍼스 쪽 그림 꺼내기 => 원하는 행의 image 열 바이트를 파일로 (메모리에 모으지 않음)
# -in : corpus_path, wanted = {14330, …}, cache_dir = '/…/KoPub_VDR/_page_img_cache'
# -out: image_paths:dict = {행 번호: 그림 파일 경로} — 그림이 비어 있는 행은 빠짐
#----------------------------------------------------------------------
def read_corpus_images(corpus_path:str, wanted:set, cache_dir:str)->dict:
    import pyarrow.parquet as pq
    assert os.path.isfile(corpus_path), f'corpus not found:{corpus_path}'
    os.makedirs(cache_dir, exist_ok=True)
    parquet_file = pq.ParquetFile(corpus_path)
    image_paths:dict = {}
    row_number = 0
    for batch in parquet_file.iter_batches(batch_size=IMAGE_READ_BATCH, columns=["image"]):
        image_column = batch.column(0).to_pylist()      # [{"bytes": b'…', "path": '…'}, …]
        for offset, image_value in enumerate(image_column):
            global_index = row_number + offset
            if global_index not in wanted:
                continue
            image_bytes = b""
            if isinstance(image_value, dict):
                image_bytes = image_value.get("bytes") or b""
            if len(image_bytes) == 0:
                continue                                # 그림이 없는 행 — 글만 있는 쪽으로 씀
            image_path = os.path.join(cache_dir, f'{global_index}.img')
            with open(image_path, "wb") as f:
                f.write(image_bytes)
            image_paths[global_index] = image_path
        row_number += len(image_column)
    return image_paths


#----------------------------------------------------------------------
# 원본 질의 유형 → 평가셋 유형
# -in : raw_type = 'visual'
# -out: type:str = 'text' | 'visual' | 'cross' | 'unknown'
#----------------------------------------------------------------------
def map_query_type(raw_type)->str:
    key = str(raw_type or "").strip().lower()
    if key in QUERY_TYPES:
        return QUERY_TYPES[key]
    return "unknown"


#----------------------------------------------------------------------
# OCR 열 → 글 => 원본 OCR 출력이 문자열이면 그대로, JSON(목록 · dict)이면 'text' 값들을 줄로 이음
# -in : ocr = '…' 또는 '[{"text": "…", "bbox": …}, …]' 또는 None
# -out: text:str
#----------------------------------------------------------------------
def ocr_to_text(ocr)->str:
    if ocr is None:
        return ""
    value = ocr
    # 1) 문자열이 JSON 모양이면 풀어 봄 (아니면 그대로 글)
    if isinstance(value, str):
        stripped = value.strip()
        if not (stripped.startswith("[") or stripped.startswith("{")):
            return stripped
        try:
            value = json.loads(stripped)
        except ValueError:
            return stripped
    # 2) 구조에서 글 모으기
    lines:list = []
    collect_ocr_texts(value=value, lines=lines)
    return "\n".join(lines)


#----------------------------------------------------------------------
# OCR 구조 안의 글 모으기 (재귀) => dict 의 'text' · 'content' 값, 목록은 차례로
# -in : value = dict | list | str, lines = 결과를 덧붙일 목록
#----------------------------------------------------------------------
def collect_ocr_texts(value, lines:list):
    if isinstance(value, str):
        if value.strip():
            lines.append(value.strip())
        return
    if isinstance(value, list):
        for element in value:
            collect_ocr_texts(value=element, lines=lines)
        return
    if isinstance(value, dict):
        for key in ["text", "content", "markdown"]:
            if key in value and isinstance(value[key], str):
                if value[key].strip():
                    lines.append(value[key].strip())
                return
        # 글 키가 없으면 안쪽 값들을 봄 (예: {"pages": [...]})
        for inner_value in value.values():
            if isinstance(inner_value, (list, dict)):
                collect_ocr_texts(value=inner_value, lines=lines)


#----------------------------------------------------------------------
# 쪽 글 고르기 => pypdf 추출 글이 충분하면 그것, 아니면 OCR 글, 둘 다 없으면 빈 글
#   => 논문의 텍스트 기반 검색도 같은 두 글(text · ocr)을 썼다. 원본이 글자 층 PDF 라 대부분 text 가 있다
#   => prefer='ocr' 이면 OCR 글(마크다운 — 표가 | 칸 | 으로 남음)을 먼저 쓰고 없으면 pypdf 글 (비교 실험용)
# -in : text = pypdf 추출 글, ocr = OCR 출력
# -option : prefer = 'text' | 'ocr' (default='text')
# -out: (page_text:str, source:str = 'text' | 'ocr' | 'empty')
#----------------------------------------------------------------------
def choose_page_text(text, ocr, prefer:str="text")->tuple:
    assert prefer in ["text", "ocr"], f'prefer is wrong:{prefer}'
    text_value = (text or "").strip()
    ocr_value = ocr_to_text(ocr)
    # OCR 우선이면 OCR 글이 충분할 때 그것
    if prefer == "ocr" and len(re.sub(r'\s', '', ocr_value)) >= MIN_TEXT_CHARS:
        return ocr_value, "ocr"
    if len(re.sub(r'\s', '', text_value)) >= MIN_TEXT_CHARS:
        return text_value, "text"
    if len(re.sub(r'\s', '', ocr_value)) > 0:
        return ocr_value, "ocr"
    if text_value:
        return text_value, "text"           # 짧아도 글이 조금 있으면 그대로 (표지 · 간지)
    return "", "empty"


#----------------------------------------------------------------------
# 문서 id → 색인 폴더 안 상대경로 => '<출처 폴더>/<파일 이름>.pdf', 이름이 길면 자르고 지문 8자를 붙임
#   => file_id 예) 'public_pdf/prism/230127_[최종보고서]…_인쇄본' → 'prism/230127_[최종보고서]…_인쇄본.pdf'
# -in : file_id
# -out: rel_path:str (docs 폴더 기준)
#----------------------------------------------------------------------
def doc_rel_path(file_id:str)->str:
    assert file_id, f'file_id is empty'
    parts = file_id.split("/")
    source_folder = "etc"
    if len(parts) >= 2:
        source_folder = parts[-2]           # prism · 생활법령 · 국회입법조사처제공자료통합API …
    base_name = parts[-1]
    base_name = base_name.replace("\\", "_").replace(":", "_").strip() or "noname"

    # 이름이 너무 길면 (바이트 기준) 앞부분만 + 지문
    if len(base_name.encode("utf-8")) > MAX_NAME_BYTES:
        digest = hashlib.sha1(file_id.encode("utf-8")).hexdigest()[:8]
        short_name = base_name
        while len(short_name.encode("utf-8")) > MAX_NAME_BYTES - 9:
            short_name = short_name[:-1]
        base_name = f'{short_name}_{digest}'
    return f'{source_folder}/{base_name}.pdf'


#----------------------------------------------------------------------
# 평가셋 줄 만들기 => QA 행마다 정답 쪽(코퍼스 행 번호)을 (문서 경로, 쪽 번호)로 바꿈
# -in : qa_rows = QA parquet 행들 (순서 그대로 → id kopub-0001 …)
# -in : page_location = {코퍼스 행 번호: (문서 상대경로 'prism/….pdf', 쪽 번호 1부터)}
# -option : selected_paths = 변환한 문서 경로 집합 (None 이면 전부 — --limit-docs 때 이 문서의 문항만)
# -option : doc_prefix = [bong][2026-12-18] AR-017 문서 경로 앞부분 (default=DOC_PATH_PREFIX 'KoPub_VDR/docs/')
#           => 그림 PDF 폴더(docs_img)로 만들면 'KoPub_VDR/docs_img/' — 색인 path 와 맞춰야 쪽 적중이 잡힘
# -out: (rows:list, missing:list = [{"id","qid","reason"}])
#----------------------------------------------------------------------
def build_evalset_rows(qa_rows:list, page_location:dict, selected_paths:set|None=None,
                       doc_prefix:str=DOC_PATH_PREFIX)->tuple:
    rows:list = []
    missing:list = []
    for position, qa_row in enumerate(qa_rows):
        item_id = f'kopub-{position + 1:04d}'
        # 1) 정답 쪽 → 문서 · 쪽
        gold_pages:list = []
        doc_paths:list = []
        unknown_pages:list = []
        for global_index in qa_row.get("ground_truth") or []:
            location = page_location.get(int(global_index))
            if location is None:
                unknown_pages.append(int(global_index))
                continue
            rel_path, page_number = location
            doc_path = doc_prefix + rel_path               # [bong][2026-12-18] AR-017 폴더 앞부분을 바꿀 수 있게
            gold_pages.append({"doc": doc_path, "page": page_number})
            if doc_path not in doc_paths:
                doc_paths.append(doc_path)

        # 2) 정답 문서가 없으면 누락 (원본 연결이 깨진 문항)
        if len(doc_paths) == 0:
            missing.append({"id": item_id, "qid": qa_row.get("id", ""), "reason": f'정답 쪽 연결 없음:{unknown_pages}'})
            continue
        # 3) --limit-docs 로 고른 문서 밖이면 뺌 (누락으로 세지 않음)
        if selected_paths is not None:
            outside = False
            for doc_path in doc_paths:
                if doc_path[len(doc_prefix):] not in selected_paths:
                    outside = True
            if outside:
                continue

        rows.append({
            "id": item_id,
            "question": qa_row.get("query", ""),
            "type": map_query_type(qa_row.get("type")),
            "answerable": True,
            "doc_paths": doc_paths,
            "gold_pages": gold_pages,
            "answer": qa_row.get("answer", ""),            # 진단(정답 쪽 글에 답 수치가 있는지)에만 씀
            "source": {"dataset": "SDS-KoPub-VDR", "qid": qa_row.get("id", ""),
                       "query_type": qa_row.get("type", ""), "domain": qa_row.get("domain", ""),
                       "ground_truth": list(qa_row.get("ground_truth") or [])},
        })
    return rows, missing


#----------------------------------------------------------------------
# 한글 글꼴 찾기
# -option : font_path = 직접 줄 때 (default='' → FONT_CANDIDATES 에서 있는 것)
# -out: path:str
#----------------------------------------------------------------------
def find_font(font_path:str="")->str:
    if font_path:
        assert os.path.isfile(font_path), f'font not found:{font_path}'
        return font_path
    for candidate in FONT_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f'한글 글꼴이 없습니다 — --font 로 TTF 경로를 주세요 ({FONT_CANDIDATES})')


#----------------------------------------------------------------------
# 한 줄을 폭에 맞게 나누기 => 글자 폭(stringWidth)을 더해 가며 넘으면 줄을 바꿈 (한글은 띄어쓰기가 드물어 글자 단위)
# -in : line, font_name, max_width (pt)
# -out: pieces:list
#----------------------------------------------------------------------
def wrap_line(line:str, font_name:str, max_width:float)->list:
    from reportlab.pdfbase.pdfmetrics import stringWidth     # pip install reportlab
    pieces:list = []
    current = ""
    current_width = 0.0
    for character in line:
        character_width = stringWidth(character, font_name, FONT_SIZE)
        if current and current_width + character_width > max_width:
            pieces.append(current)
            current = ""
            current_width = 0.0
        current += character
        current_width += character_width
    if current or len(pieces) == 0:
        pieces.append(current)
    return pieces


#----------------------------------------------------------------------
# 글자 층 PDF 쓰기 => 원본 한 쪽 = PDF 한 쪽 (글이 길면 그 쪽 높이를 늘림 — 쪽 번호가 어긋나지 않게)
#   invariant=1 : 만든 시각 · 무작위 id 를 넣지 않아 같은 글이면 같은 파일 (다시 변환해도 색인 지문이 안 바뀜)
# -in : pdf_path, pages = ['1쪽 글', '2쪽 글', …], font_path
# -out: page_count:int
#----------------------------------------------------------------------
def write_text_pdf(pdf_path:str, pages:list, font_path:str)->int:
    from reportlab.pdfgen import canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    font_name = "KoPubFont"
    if font_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(font_name, font_path))
    max_width = PAGE_WIDTH - PAGE_MARGIN * 2

    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
    pdf = canvas.Canvas(pdf_path, invariant=1)
    for page_text in pages:
        # 1) 줄 나누기
        lines:list = []
        for raw_line in page_text.split("\n"):
            lines.extend(wrap_line(line=raw_line.replace("\t", " "), font_name=font_name, max_width=max_width))
        # 2) 쪽 높이 — 줄이 많으면 늘림
        needed_height = len(lines) * LINE_HEIGHT + PAGE_MARGIN * 2
        page_height = max(PAGE_MIN_HEIGHT, needed_height)
        pdf.setPageSize((PAGE_WIDTH, page_height))
        # 3) 글 쓰기 (빈 쪽도 쪽은 만든다 — 쪽 번호 유지)
        pdf.setFont(font_name, FONT_SIZE)
        y_position = page_height - PAGE_MARGIN
        for line in lines:
            if line:
                pdf.drawString(PAGE_MARGIN, y_position, line)
            y_position -= LINE_HEIGHT
        pdf.showPage()
    pdf.save()
    return len(pages)


#----------------------------------------------------------------------
# [bong][2026-12-18] AR-017 쪽 그림 + 보이지 않는 글자층 PDF 쓰기 (FR-008)
#   => 그림이 있는 쪽 : 쪽 크기 = 그림 비율(폭 595pt), 그림을 쪽 전체에 깔고 글을 보이지 않게(Tr 3) 얹음
#      글이 많으면 줄 간격을 줄여 한 쪽 안에 넣는다 (보이지 않으니 겹쳐도 됨, 쪽 번호 유지가 중요)
#   => 그림이 없는 쪽 : write_text_pdf 와 같은 보이는 글 쪽
#   invariant=1 : 같은 입력이면 같은 파일 (다시 변환해도 색인 지문이 안 바뀜)
# -in : pdf_path, pages = [(쪽 글, 그림 경로 또는 None), …], font_path
# -out: page_count:int
#----------------------------------------------------------------------
def write_image_pdf(pdf_path:str, pages:list, font_path:str)->int:
    from reportlab.lib.utils import ImageReader     # pip install reportlab (그림 읽기는 pillow)
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    font_name = "KoPubFont"
    if font_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(font_name, font_path))
    max_width = PAGE_WIDTH - PAGE_MARGIN * 2

    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
    pdf = canvas.Canvas(pdf_path, invariant=1)
    for page_text, image_path in pages:
        # 1) 줄 나누기
        lines:list = []
        for raw_line in page_text.split("\n"):
            lines.extend(wrap_line(line=raw_line.replace("\t", " "), font_name=font_name, max_width=max_width))

        #==============================================================
        # 2-1) 그림 없는 쪽 — 보이는 글 (write_text_pdf 와 같은 모양)
        #==============================================================
        if image_path is None:
            needed_height = len(lines) * LINE_HEIGHT + PAGE_MARGIN * 2
            page_height = max(PAGE_MIN_HEIGHT, needed_height)
            pdf.setPageSize((PAGE_WIDTH, page_height))
            pdf.setFont(font_name, FONT_SIZE)
            y_position = page_height - PAGE_MARGIN
            for line in lines:
                if line:
                    pdf.drawString(PAGE_MARGIN, y_position, line)
                y_position -= LINE_HEIGHT
            pdf.showPage()
            continue

        #==============================================================
        # 2-2) 그림 쪽 — 그림 바탕 + 보이지 않는 글자층
        #==============================================================
        image_reader = ImageReader(image_path)
        image_width, image_height = image_reader.getSize()
        page_height = PAGE_WIDTH * image_height / max(1, image_width)   # 그림 비율 그대로
        pdf.setPageSize((PAGE_WIDTH, page_height))
        pdf.drawImage(image_reader, 0, 0, width=PAGE_WIDTH, height=page_height)

        # 줄 간격 — 기본 간격으로 넘치면 쪽 높이에 맞게 줄임 (최소 1pt)
        usable_height = max(1.0, page_height - PAGE_MARGIN * 2)
        line_height = LINE_HEIGHT
        if len(lines) * LINE_HEIGHT > usable_height:
            line_height = max(1.0, usable_height / max(1, len(lines)))
        text_object = pdf.beginText()
        text_object.setTextRenderMode(INVISIBLE_TEXT_MODE)              # 3 = 보이지 않는 글 (OCR PDF 와 같은 방식)
        text_object.setFont(font_name, FONT_SIZE, leading=line_height)
        text_object.setTextOrigin(PAGE_MARGIN, page_height - PAGE_MARGIN)
        for line in lines:
            text_object.textLine(line)
        pdf.drawText(text_object)
        pdf.showPage()
    pdf.save()
    return len(pages)


#----------------------------------------------------------------------
# 원본 → 색인용 PDF 폴더 + 평가셋 + 쪽 출처 목록 (FR-001 · FR-002)
# -in : src = 원본 폴더 ('…/KoPub_VDR/_raw' — parquet 3개)
# -in : out_docs = 변환 PDF 폴더 ('…/KoPub_VDR/docs'), out_evalset = 평가셋 파일
# -option : limit_docs = 앞에서 N 문서만 (file_id 이름순, default=0 → 전부)
# -option : font_path = 한글 TTF (default='' → 자동), force = 이미 있는 PDF 도 다시 씀 (default=False)
# -option : prefer = 쪽 글 우선순위 'text'(pypdf) | 'ocr'(OCR 마크다운) (default='text') — 바꾸면 out_docs 도 다른 폴더로
# -option : with_image = [bong][2026-12-18] AR-017 True 면 쪽 그림 + 보이지 않는 글자층 PDF (default=False)
#           => out_docs 를 다른 폴더(예: docs_img)로 주고, 평가셋 · 쪽 출처 목록의 문서 경로도 그 폴더 이름을 따른다
# -out: summary:dict = {"docs","pages","items","missing","types","page_sources","skipped_pdf","written_pdf","images"}
#----------------------------------------------------------------------
def import_kopub(src:str, out_docs:str, out_evalset:str, limit_docs:int=0, font_path:str="", force:bool=False,
                 prefer:str="text", with_image:bool=False)->dict:
    assert os.path.isdir(src), f'src not found:{src}'
    qa_path = os.path.join(src, "SDS-KoPub-QA.parquet")
    annotation_path = os.path.join(src, "SDS-KoPub-annotations.parquet")
    corpus_path = os.path.join(src, "SDS-KoPub-corpus.parquet")
    for need_path in [qa_path, annotation_path, corpus_path]:
        assert os.path.isfile(need_path), f'원본 파일 없음:{need_path}'
    font_path = find_font(font_path=font_path)
    print('=' * 80)
    print(f'*원본:{src}')

    # 1) 문서 목록 (이름순 → --limit-docs 가 늘 같은 문서를 고름 — 재현성)
    annotations = read_parquet_rows(annotation_path)
    annotations = sorted(annotations, key=lambda row: row["file_id"])
    if limit_docs > 0:
        annotations = annotations[:limit_docs]

    # 2) 쪽 행 번호 → (문서 경로, 쪽 번호) 표 + 읽을 쪽 모음
    page_location:dict = {}
    wanted_pages:set = set()
    rel_paths:list = []
    for annotation in annotations:
        rel_path = doc_rel_path(annotation["file_id"])
        assert rel_path not in rel_paths, f'문서 경로 겹침:{rel_path}'
        rel_paths.append(rel_path)
        for position, global_index in enumerate(annotation["page_indices"]):
            page_location[int(global_index)] = (rel_path, position + 1)
            wanted_pages.add(int(global_index))
    print(f'*문서:{len(annotations)}  쪽:{len(wanted_pages)} — 코퍼스에서 글 읽는 중 (이미지 열은 안 읽음)', flush=True)

    # 3) 코퍼스 글 읽기
    corpus_pages = read_corpus_pages(corpus_path=corpus_path, wanted=wanted_pages)

    #==============================================================
    # [bong][2026-12-18] 3-1) AR-017 쪽 그림 꺼내기 (with_image 일 때만) + 문서 경로 앞부분
    #   => 기본 폴더(docs)면 'KoPub_VDR/docs/' 그대로, docs_img 면 'KoPub_VDR/docs_img/'
    #==============================================================
    out_parent = os.path.dirname(os.path.normpath(out_docs))
    doc_prefix = DOC_PATH_PREFIX
    docs_folder_name = os.path.basename(os.path.normpath(out_docs))
    if docs_folder_name != "docs":
        doc_prefix = f'KoPub_VDR/{docs_folder_name}/'
    image_paths:dict = {}
    image_cache_dir = os.path.join(out_parent, IMAGE_CACHE_NAME)
    if with_image:
        print(f'*쪽 그림 꺼내는 중 (image 열, {len(wanted_pages)}쪽) → {image_cache_dir}', flush=True)
        image_paths = read_corpus_images(corpus_path=corpus_path, wanted=wanted_pages, cache_dir=image_cache_dir)
        print(f'*쪽 그림:{len(image_paths)}/{len(wanted_pages)}')
    #==============================================================

    # 4) 문서마다 PDF 쓰기 + 쪽 출처 기록
    manifest_rows:list = []
    page_sources = {"text": 0, "ocr": 0, "empty": 0, "absent": 0}
    written_pdf = 0
    skipped_pdf = 0
    for doc_position, annotation in enumerate(annotations):
        rel_path = doc_rel_path(annotation["file_id"])
        pdf_path = os.path.join(out_docs, rel_path)
        page_texts:list = []
        page_images:list = []                       # [bong][2026-12-18] AR-017 쪽마다 그림 경로 (없으면 None)
        sources:list = []
        for global_index in annotation["page_indices"]:
            page_images.append(image_paths.get(int(global_index)))
            page_row = corpus_pages.get(int(global_index))
            if page_row is None:
                page_texts.append("")
                sources.append("absent")            # 코퍼스에 행이 없음 (원본 연결 문제)
                page_sources["absent"] += 1
                continue
            page_text, source = choose_page_text(text=page_row.get("text"), ocr=page_row.get("ocr"), prefer=prefer)
            page_texts.append(page_text)
            sources.append(source)
            page_sources[source] += 1
        if force or not os.path.isfile(pdf_path):
            if with_image:
                # [bong][2026-12-18] AR-017 쪽 그림 + 보이지 않는 글자층
                write_image_pdf(pdf_path=pdf_path, pages=list(zip(page_texts, page_images)), font_path=font_path)
            else:
                write_text_pdf(pdf_path=pdf_path, pages=page_texts, font_path=font_path)
            written_pdf += 1
        else:
            skipped_pdf += 1
        manifest_rows.append({"doc": doc_prefix + rel_path, "file_id": annotation["file_id"],
                              "file_name": annotation.get("file_name", ""), "pages": len(page_texts),
                              "page_sources": sources, "down_url": annotation.get("down_url", ""),
                              "license": annotation.get("indication_of_the_source", "")})
        if (doc_position + 1) % 20 == 0:
            print(f'\t[{doc_position + 1}/{len(annotations)}] PDF 변환', flush=True)

    # 5) 평가셋
    qa_rows = read_parquet_rows(qa_path)
    selected_paths = None
    if limit_docs > 0:
        selected_paths = set(rel_paths)
    evalset_rows, missing = build_evalset_rows(qa_rows=qa_rows, page_location=page_location,
                                               selected_paths=selected_paths, doc_prefix=doc_prefix)
    if limit_docs > 0:
        missing = []                    # 일부 문서만 변환할 때 나머지 문서 문항은 누락이 아님
    os.makedirs(os.path.dirname(out_evalset), exist_ok=True)
    with open(out_evalset, "w", encoding="utf-8") as f:
        for row in evalset_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 6) 쪽 출처 목록 (docs 폴더 부모에 — 색인 대상 폴더를 어지럽히지 않게)
    # [bong][2026-12-18] AR-017 그림 PDF 폴더는 목록 이름을 따로 (_manifest_docs_img.jsonl) — 글 PDF 목록을 덮지 않게
    manifest_name = MANIFEST_NAME
    if docs_folder_name != "docs":
        manifest_name = f'_manifest_{docs_folder_name}.jsonl'
    manifest_path = os.path.join(out_parent, manifest_name)
    with open(manifest_path, "w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 7) 요약
    type_counts:dict = {}
    for row in evalset_rows:
        type_counts[row["type"]] = type_counts.get(row["type"], 0) + 1
    summary = {"docs": len(annotations), "pages": len(wanted_pages), "items": len(evalset_rows),
               "missing": len(missing), "missing_items": missing, "types": type_counts,
               "page_sources": page_sources, "written_pdf": written_pdf, "skipped_pdf": skipped_pdf,
               "evalset": out_evalset, "docs_dir": out_docs, "manifest": manifest_path,
               "images": len(image_paths)}         # [bong][2026-12-18] AR-017 그림을 깐 쪽 수

    # [bong][2026-12-18] AR-017 쪽 그림 임시 폴더 지우기 (PDF 안에 들어갔으므로)
    if with_image and os.path.isdir(image_cache_dir):
        import shutil
        shutil.rmtree(image_cache_dir)
    print(f'*변환 끝 — 문서 {summary["docs"]} · 쪽 {summary["pages"]} · 문항 {summary["items"]} · 누락 {summary["missing"]}')
    print(f'*유형:{type_counts}  쪽 글 출처:{page_sources}  PDF 새로 {written_pdf} · 그대로 {skipped_pdf}')
    print(f'*평가셋:{out_evalset}')
    return summary


#======================================================================
# 2) 페이지 적중 (US1 FR-004 · FR-006)
#======================================================================

#----------------------------------------------------------------------
# [eval.kopub] 설정 읽기 (없으면 코드 기본값)
# -in : config
# -out: settings:dict = {"page_ks","page_match","db","evalset","docs_dir"}
#----------------------------------------------------------------------
def kopub_settings(config:dict)->dict:
    eval_section = config.get("eval", {})
    kopub_section = eval_section.get("kopub", {})
    settings = {
        "page_ks": list(kopub_section.get("page_ks", DEFAULT_PAGE_KS)),
        "page_match": kopub_section.get("page_match", DEFAULT_PAGE_MATCH),
        "db": eval_section.get("kopub_db", DEFAULT_KOPUB_DB),
        "evalset": eval_section.get("evalset_kopub", DEFAULT_EVALSET_KOPUB),
        "docs_dir": kopub_section.get("docs_dir", DEFAULT_DOCS_DIR),
        "diag_k": int(kopub_section.get("diag_k", 3)),          # 진단에서 "놓침" 으로 볼 k (SC-004 가 Recall@3 기준)
        "diag_metric": kopub_section.get("diag_metric", "page_recall"),   # 놓침 판정 지표 page_recall(청크 기준) | page_unit_recall(쪽 단위)
    }
    assert settings["diag_metric"] in ["page_recall", "page_unit_recall"], f'diag_metric is wrong:{settings["diag_metric"]}'
    assert settings["page_match"] in ["any", "all"], f'page_match is wrong:{settings["page_match"]}'
    return settings


#----------------------------------------------------------------------
# 청크 하나가 정답 쪽을 덮는지 => 같은 문서이고 page_from ≤ 쪽 ≤ page_to
# -in : hit_path = 'dataset/KoPub_VDR/docs/….pdf', page_from, page_to, gold = {"doc": 'dataset/…', "page": 12}
# -out: True/False
#----------------------------------------------------------------------
def chunk_covers(hit_path:str, page_from, page_to, gold:dict)->bool:
    if hit_path != gold["doc"]:
        return False                        # 다른 문서의 같은 쪽 번호는 적중 아님 (Edge case)
    if page_from is None:
        return False                        # 쪽 정보 없는 청크는 적중으로 세지 않음
    last_page = page_to
    if last_page is None:
        last_page = page_from
    return page_from <= gold["page"] <= last_page


#----------------------------------------------------------------------
# 페이지 적중 => top-k 청크의 (문서, 쪽 범위) 안에 정답 쪽이 들었는지 (k 마다 0/1)
#   any : 정답 쪽 중 하나라도 들면 적중 (기본, 논문 비교용) / all : 정답 쪽이 모두 top-k 안에 들어야 적중
# -in : item = {"gold_pages": [{"doc": 'KoPub_VDR/docs/….pdf', "page": 12}]}
# -in : hits = [{"doc_id","page_from","page_to"}, …] (순위 순)
# -in : ks = [1, 3, 5], path_by_doc_id = {doc_id: 'dataset/…'}, doc_prefix = 'dataset/'
# -option : match = 'any' | 'all' (default='any')
# -out: scores:dict = {"page_recall@1":0|1, …, "first_page_rank":int|None, "pageless":청크 수(top max k),
#                      "pages_in_top@k": 서로 다른 (문서, 쪽) 수,
#                      "page_unit_recall@k":0|1 — 쪽 단위(논문과 같은 단위) 적중} — gold_pages 가 없으면 {}
#   => page_recall@k 는 청크 k개 기준이라 청크가 두 쪽에 걸치면 쪽을 k개보다 많이 본다(후하게 셈).
#      page_unit_recall@k 는 청크들이 덮는 쪽을 순위대로 펼쳐(page_from → page_to) 중복을 빼고 앞 k쪽만 본다
#      — "쪽 k개를 가져왔을 때" 라는 논문의 Recall@k 와 같은 단위 (같은 쪽을 여러 청크가 덮으면 한 번만)
#----------------------------------------------------------------------
def page_hits(item:dict, hits:list, ks:list, path_by_doc_id:dict, doc_prefix:str, match:str="any")->dict:
    gold_pages_raw = item.get("gold_pages") or []
    if len(gold_pages_raw) == 0:
        return {}                           # 정답 쪽이 없는 평가셋(v2 등)은 페이지 키를 만들지 않음 (FR-008)
    assert len(ks) > 0, f'ks is empty'

    # 1) 정답 쪽을 색인 path 모양으로
    gold_pages:list = []
    for gold in gold_pages_raw:
        gold_pages.append({"doc": doc_prefix + gold["doc"], "page": int(gold["page"])})

    # 2) 순위마다 그 청크가 덮는 정답 쪽 번호들
    max_k = max(ks)
    covered_by_rank:list = []               # [{정답 순번, …}, …] (순위 순)
    pageless = 0
    first_page_rank = None
    for position, hit in enumerate(hits):
        hit_path = path_by_doc_id.get(hit["doc_id"], "")
        page_from = hit.get("page_from")
        page_to = hit.get("page_to")
        if page_from is None and position < max_k:
            pageless += 1
        covered:set = set()
        for gold_number, gold in enumerate(gold_pages):
            if chunk_covers(hit_path=hit_path, page_from=page_from, page_to=page_to, gold=gold):
                covered.add(gold_number)
        covered_by_rank.append(covered)
        if len(covered) > 0 and first_page_rank is None:
            first_page_rank = position + 1

    # 3) k 마다 적중
    scores:dict = {}
    for k in ks:
        found:set = set()
        distinct_pages:set = set()
        for position in range(min(k, len(hits))):
            found = found | covered_by_rank[position]
            hit = hits[position]
            page_from = hit.get("page_from")
            if page_from is not None:
                page_to = hit.get("page_to") or page_from
                for page_number in range(page_from, page_to + 1):
                    distinct_pages.add((hit["doc_id"], page_number))
        if match == "all":
            scores[f'page_recall@{k}'] = 1 if len(found) == len(gold_pages) else 0
        else:
            scores[f'page_recall@{k}'] = 1 if len(found) > 0 else 0
        scores[f'pages_in_top@{k}'] = len(distinct_pages)     # top-k 청크가 덮는 쪽 수 (청크 하나가 여러 쪽이면 늘어남)
    # 4) 쪽 단위 적중 — 순위대로 덮는 쪽을 펼친 목록의 앞 k쪽
    ordered_pages:list = []                 # [(문서 path, 쪽), …] 처음 나온 순서, 중복 없음
    for hit in hits:
        page_from = hit.get("page_from")
        if page_from is None:
            continue
        page_to = hit.get("page_to") or page_from
        hit_path = path_by_doc_id.get(hit["doc_id"], "")
        for page_number in range(page_from, page_to + 1):
            page_key = (hit_path, page_number)
            if page_key not in ordered_pages:
                ordered_pages.append(page_key)
    gold_keys = [(gold["doc"], gold["page"]) for gold in gold_pages]     # 정답 (문서 path, 쪽)
    for k in ks:
        top_pages = ordered_pages[:k]
        found_count = 0
        for gold_key in gold_keys:
            if gold_key in top_pages:
                found_count += 1
        if match == "all":
            scores[f'page_unit_recall@{k}'] = 1 if found_count == len(gold_keys) else 0
        else:
            scores[f'page_unit_recall@{k}'] = 1 if found_count > 0 else 0

    scores["first_page_rank"] = first_page_rank
    scores["pageless"] = pageless
    return scores


#----------------------------------------------------------------------
# 운영 DB 보호 (FR-003) => kopub 평가는 [eval].kopub_db 또는 그 이름 + '_<꼬리>' 에서만
#   (예: agentic_rag_kopub · agentic_rag_kopub_smoke · agentic_rag_kopub_ocr — OCR 우선 변환 비교용)
#   => 운영 DB(agentic_rag_sdp07)는 [eval].kopub_db 로 설정해도 거부 (설정 실수로 운영 DB 를 쓰지 않게)
# -in : db_name = 지금 [mongo].db, config
# -out: True/False
#----------------------------------------------------------------------
def kopub_db_allowed(db_name:str, config:dict)->bool:
    settings = kopub_settings(config=config)
    if db_name == SERVICE_DB:
        return False
    if db_name == settings["db"]:
        return True
    return db_name.startswith(settings["db"] + "_")


#----------------------------------------------------------------------
# 색인에 성공한 문서 경로들 (FR-006 '문서 색인 실패' 문항 분리용)
# -in : config
# -out: (ok_paths:set, failed_paths:set) — 색인 path ('dataset/KoPub_VDR/docs/…')
#----------------------------------------------------------------------
def load_indexed_paths(config:dict)->tuple:
    from pymongo import MongoClient     # pip install pymongo
    client = MongoClient(config["mongo"]["uri"])
    ok_paths:set = set()
    failed_paths:set = set()
    try:
        for row in client[config["mongo"]["db"]].documents.find({}, {"path": 1, "status": 1}):
            if row.get("status") in ["ok", "partial"]:
                ok_paths.add(row.get("path", ""))
            else:
                failed_paths.add(row.get("path", ""))
    finally:
        client.close()
    return ok_paths, failed_paths


#----------------------------------------------------------------------
# 방식 하나의 kopub 요약 => page_recall@k (전체 · 유형별) · 색인된 문항만 · 쪽 없는 청크 비율 · 색인 실패 문항 수
# -in : items = 답 있는 문항들, scores_list = score_hits 결과들 (같은 순서), ks, ok_paths, doc_prefix
# -out: summary:dict
#----------------------------------------------------------------------
def summarize_page_scores(items:list, scores_list:list, ks:list, ok_paths:set, doc_prefix:str)->dict:
    summary:dict = {}
    page_items:list = []                    # (문항, 점수, 색인됨 여부) — 정답 쪽이 있는 문항만
    for item, scores in zip(items, scores_list):
        if not item.get("gold_pages"):
            continue
        indexed = True
        for doc_path in item.get("doc_paths", []):
            if doc_prefix + doc_path not in ok_paths:
                indexed = False
        page_items.append((item, scores, indexed))
    if len(page_items) == 0:
        return summary

    type_names:list = []
    for item, _, _ in page_items:
        if item.get("type", "") not in type_names:
            type_names.append(item.get("type", ""))

    max_k = max(ks)
    for k in ks:
        key = f'page_recall@{k}'
        # 전체 (분모에 색인 실패 문항 포함 — 현실 성능)
        values = [scores.get(key, 0) for _, scores, _ in page_items]
        summary[key] = sum(values) / len(values)
        # 색인된 문항만
        indexed_values = [scores.get(key, 0) for _, scores, indexed in page_items if indexed]
        summary[f'{key}.indexed'] = None
        if indexed_values:
            summary[f'{key}.indexed'] = sum(indexed_values) / len(indexed_values)
        # 유형별
        for type_name in type_names:
            typed_values = [scores.get(key, 0) for item, scores, _ in page_items if item.get("type", "") == type_name]
            summary[f'{key}.{type_name}'] = sum(typed_values) / len(typed_values)
        # 쪽 단위 적중 (논문과 같은 단위) — 전체 · 유형별
        unit_key = f'page_unit_recall@{k}'
        unit_values = [scores.get(unit_key, 0) for _, scores, _ in page_items]
        summary[unit_key] = sum(unit_values) / len(unit_values)
        for type_name in type_names:
            typed_values = [scores.get(unit_key, 0) for item, scores, _ in page_items if item.get("type", "") == type_name]
            summary[f'{unit_key}.{type_name}'] = sum(typed_values) / len(typed_values)
        # top-k 청크가 덮는 쪽 수 평균
        page_counts = [scores.get(f'pages_in_top@{k}', 0) for _, scores, _ in page_items]
        summary[f'pages_in_top@{k}'] = sum(page_counts) / len(page_counts)

    # 쪽 없는 청크 비율 (top max k 청크 중) · 색인 실패 문항 수 · 문항 수
    pageless_total = sum(scores.get("pageless", 0) for _, scores, _ in page_items)
    summary["pageless_hits"] = pageless_total / (len(page_items) * max_k)
    summary["index_failed_items"] = sum(1 for _, _, indexed in page_items if not indexed)
    summary["page_items"] = len(page_items)
    for type_name in type_names:
        summary[f'page_items.{type_name}'] = sum(1 for item, _, _ in page_items if item.get("type", "") == type_name)
    return summary


#======================================================================
# 3) 놓친 문항 진단 (US2 FR-007)
#======================================================================

#----------------------------------------------------------------------
# 답 속 수치 => 두 자리 이상 숫자들 (콤마 지움, 중복 뺌) — 정답 쪽 글에 답의 근거 수치가 있는지 보는 데 씀
# -in : answer = '… 51,963가구에서 52,694가구로 …'
# -out: numbers:list = ['51963', '52694', …]
#----------------------------------------------------------------------
def answer_numbers(answer:str)->list:
    numbers:list = []
    for match in NUMBER_PATTERN.findall(answer or ""):
        number = match.replace(",", "").rstrip(".")
        digit_count = len(re.sub(r'\D', '', number))
        if digit_count < MIN_NUMBER_DIGITS:
            continue
        if number not in numbers:
            numbers.append(number)
    return numbers


#----------------------------------------------------------------------
# 수치 포함률 => 답 수치 중 쪽 글(콤마 · 공백 지움)에 들어 있는 비율 (답에 수치가 없으면 None)
# -in : numbers = ['51963', …], page_text
# -out: ratio:float|None
#----------------------------------------------------------------------
def number_coverage(numbers:list, page_text:str)->float|None:
    if len(numbers) == 0:
        return None
    compact_text = re.sub(r'[\s,]', '', page_text or "")
    found = 0
    for number in numbers:
        if number in compact_text:
            found += 1
    return found / len(numbers)


#----------------------------------------------------------------------
# 놓친 문항 원인 분류
#   doc_failed : 정답 문서가 색인되지 않음 (파서 실패 · 청크 0)
#   no_chunk   : 문서는 있으나 정답 쪽을 덮는 청크가 없음 → 그 쪽에서 글이 안 나옴 (추출 실패)
#   out_of_k   : 정답 쪽 청크는 있으나 top-k 밖 (후보 순위 best_rank, 후보에도 없으면 None) → 순위 문제
# -in : doc_indexed:bool, gold_chunks:int
# -out: cause:str
#----------------------------------------------------------------------
def classify_miss(doc_indexed:bool, gold_chunks:int)->str:
    if not doc_indexed:
        return "doc_failed"
    if gold_chunks == 0:
        return "no_chunk"
    return "out_of_k"


#----------------------------------------------------------------------
# 진단 => 방식 하나의 문항별 페이지 기록(<name>.kopub_pages.jsonl)에서 k 안에 못 든 문항마다
#         정답 쪽 청크 수 · 후보 내 최고 순위(<dump>.candidates.jsonl 이 있으면) · 쪽 글 출처(OCR 여부) · 답 수치 포함률
# -in : page_rows = [{"id","variant","type","gold_pages","page_recall@k",…}] (한 방식만)
# -in : items_by_id = {id: 평가 문항}, chunk_index = {(path, page): [chunk_id, …]} (정답 문서 청크만)
# -in : chunk_text = {chunk_id: 글}, ok_paths = 색인 성공 문서 path, candidates_by_id = {id: [chunk_id …]} (없으면 {})
# -in : page_source = {(path, page): 'text'|'ocr'|'empty'}, k, doc_prefix
# -option : metric = 놓침 판정 지표 'page_recall'(청크 기준) | 'page_unit_recall'(쪽 단위) (default='page_recall')
# -out: (diag_rows:list, summary:dict)
#----------------------------------------------------------------------
def diagnose_misses(page_rows:list, items_by_id:dict, chunk_index:dict, chunk_text:dict, ok_paths:set,
                    candidates_by_id:dict, page_source:dict, k:int, doc_prefix:str, metric:str="page_recall")->tuple:
    diag_rows:list = []
    key = f'{metric}@{k}'
    for page_row in page_rows:
        if page_row.get(key, 0) == 1:
            continue                        # 맞춘 문항은 진단하지 않음
        item = items_by_id.get(page_row["id"], {})
        gold_pages = item.get("gold_pages") or page_row.get("gold_pages") or []

        # 1) 정답 쪽마다 청크 · 출처 · 글
        doc_indexed = True
        gold_chunk_ids:list = []
        sources:list = []
        gold_text_parts:list = []
        for gold in gold_pages:
            gold_path = doc_prefix + gold["doc"]
            if gold_path not in ok_paths:
                doc_indexed = False
            for chunk_id in chunk_index.get((gold_path, int(gold["page"])), []):
                if chunk_id not in gold_chunk_ids:
                    gold_chunk_ids.append(chunk_id)
                    gold_text_parts.append(chunk_text.get(chunk_id, ""))
            sources.append(page_source.get((gold["doc"], int(gold["page"])), "unknown"))

        # 2) 후보 안 최고 순위 (리랭커 앞 후보 목록 기준, 1부터)
        best_rank = None
        candidate_ids = candidates_by_id.get(page_row["id"], [])
        for position, chunk_id in enumerate(candidate_ids):
            if chunk_id in gold_chunk_ids:
                best_rank = position + 1
                break

        # 3) 원인 · 답 수치 포함률
        cause = classify_miss(doc_indexed=doc_indexed, gold_chunks=len(gold_chunk_ids))
        numbers = answer_numbers(item.get("answer", ""))
        coverage = number_coverage(numbers=numbers, page_text="\n".join(gold_text_parts))
        diag_rows.append({"id": page_row["id"], "type": item.get("type", page_row.get("type", "")),
                          "variant": page_row.get("variant", ""), "gold_pages": gold_pages,
                          "gold_chunks": len(gold_chunk_ids), "best_rank": best_rank,
                          "in_candidates": best_rank is not None, "first_page_rank": page_row.get("first_page_rank"),
                          "ocr": "ocr" in sources, "page_sources": sources,
                          "answer_numbers": len(numbers), "number_coverage": coverage, "cause": cause})

    # 4) 유형별 원인 비율
    summary:dict = {"k": k, "metric": metric, "misses": len(diag_rows), "by_type": {}}
    type_names:list = []
    for row in diag_rows:
        if row["type"] not in type_names:
            type_names.append(row["type"])
    for type_name in ["all"] + type_names:
        typed_rows:list = []
        for row in diag_rows:
            if type_name == "all" or row["type"] == type_name:
                typed_rows.append(row)
        if len(typed_rows) == 0:
            continue
        cause_counts = {"doc_failed": 0, "no_chunk": 0, "out_of_k": 0}
        for row in typed_rows:
            cause_counts[row["cause"]] += 1
        in_candidates = sum(1 for row in typed_rows if row["in_candidates"])
        coverages = [row["number_coverage"] for row in typed_rows if row["number_coverage"] is not None]
        low_coverage = sum(1 for value in coverages if value < 0.5)       # 답 수치 절반 이상이 쪽 글에 없음
        summary["by_type"][type_name] = {
            "misses": len(typed_rows),
            "doc_failed": cause_counts["doc_failed"] / len(typed_rows),
            "no_chunk": cause_counts["no_chunk"] / len(typed_rows),
            "out_of_k": cause_counts["out_of_k"] / len(typed_rows),
            "extraction_failed": (cause_counts["doc_failed"] + cause_counts["no_chunk"]) / len(typed_rows),
            "in_candidates": in_candidates / len(typed_rows),
            "numbers_checked": len(coverages),
            "numbers_missing_in_text": (low_coverage / len(coverages)) if coverages else None,
            "ocr_pages": sum(1 for row in typed_rows if row["ocr"]),
        }
    return diag_rows, summary


#======================================================================
# 4) 방식 비교 — AR-014 쌍대 부트스트랩 (문항별 0/1 page_recall)
#======================================================================

#----------------------------------------------------------------------
# 방식끼리 비교 => 같은 문항의 page_recall@k 를 짝지어 AR-014 summarize_pairs (차이 · 95% 구간 · 부호 검정 · 판정)
# -in : page_rows = 여러 방식의 문항별 기록, base_variant = 'text', new_variants = ['hybrid_1_1+rerank']
# -option : ks = [1, 3, 5], settings = AR-014 compare_settings (default=코드 기본값)
# -out: result:dict = {new_variant: {f'page_recall@{k}': {"all": stats, "<type>": stats}}}
#----------------------------------------------------------------------
def compare_variants(page_rows:list, base_variant:str, new_variants:list, ks:list|None=None,
                     settings:dict|None=None)->dict:
    from .compare import COMPARE_DEFAULTS, summarize_pairs, VERDICT_FEW
    if ks is None:
        ks = list(DEFAULT_PAGE_KS)
    if settings is None:
        settings = dict(COMPARE_DEFAULTS)

    # 1) 방식 → {id: 기록}
    rows_by_variant:dict = {}
    for row in page_rows:
        rows_by_variant.setdefault(row["variant"], {})[row["id"]] = row
    assert base_variant in rows_by_variant, f'base_variant not found:{base_variant}'

    result:dict = {}
    for new_variant in new_variants:
        assert new_variant in rows_by_variant, f'variant not found:{new_variant}'
        base_rows = rows_by_variant[base_variant]
        new_rows = rows_by_variant[new_variant]
        common_ids = sorted(set(base_rows.keys()) & set(new_rows.keys()))
        result[new_variant] = {}
        metric_keys:list = []
        for k in ks:
            metric_keys.append(f'page_recall@{k}')
            metric_keys.append(f'page_unit_recall@{k}')         # 쪽 단위 (논문 단위)
        for key in metric_keys:
            has_key = any(key in row for row in base_rows.values())
            if not has_key:
                continue                    # 이 지표가 없는 옛 기록 (page_unit_recall 추가 전)
            type_names = ["all"]
            for item_id in common_ids:
                type_name = base_rows[item_id].get("type", "")
                if type_name not in type_names:
                    type_names.append(type_name)
            result[new_variant][key] = {}
            for type_name in type_names:
                base_scores:list = []
                new_scores:list = []
                for item_id in common_ids:
                    if type_name != "all" and base_rows[item_id].get("type", "") != type_name:
                        continue
                    base_scores.append(float(base_rows[item_id].get(key, 0)))
                    new_scores.append(float(new_rows[item_id].get(key, 0)))
                stats = summarize_pairs(base_scores=base_scores, new_scores=new_scores, rounds=settings["rounds"],
                                        seed=settings["seed"], alpha=settings["alpha"],
                                        require_sign_p=settings["require_sign_p"])
                if type_name != "all" and len(base_scores) < settings["min_type_items"]:
                    stats["verdict"] = VERDICT_FEW
                result[new_variant][key][type_name] = stats
    return result


#----------------------------------------------------------------------
# 진단 + 방식 비교 실행 (eval kopub-diag) => <name>.kopub_diag.jsonl · <name>.kopub_report.json · .md
# -in : config, name = eval search 실행 이름 (<name>.kopub_pages.jsonl 필요)
# -option : variant = 진단할 방식 (default='' → 기록의 마지막 방식 — 보통 운영 방식 hybrid_1_1+rerank)
# -option : candidates_name = 후보 내보내기 실행 이름 (default='' → <name>.candidates.jsonl 이 있으면 그것)
# -option : base_variant = 비교 기준 방식 (default='' → 'text' 가 있으면 그것, 아니면 첫 방식)
# -option : vs_names = 다른 실행 이름들 (default=None) — 그 실행의 방식을 '<실행>:<방식>' 으로 붙여 함께 비교
#           (예: OCR 우선 색인 DB 에서 돌린 kopub_ocr 의 hybrid_1_1+rerank 를 kopub_base 의 같은 방식과)
# -option : diag_metric = 놓침 판정 지표 'page_recall' | 'page_unit_recall' (default='' → [eval.kopub].diag_metric)
# -out: result:dict = {"exit_code", "diag_summary", "compare", "paths"}
#----------------------------------------------------------------------
def run_kopub_diag(config:dict, name:str, variant:str="", candidates_name:str="", base_variant:str="",
                   vs_names:list|None=None, diag_metric:str="")->dict:
    from pymongo import MongoClient
    from .compare import compare_settings
    from .evaluate import read_jsonl, load_items

    settings = kopub_settings(config=config)
    runs_dir = config["eval"]["runs_dir"]
    doc_prefix = config["eval"]["doc_prefix"]
    outcome:dict = {"exit_code": 0, "diag_summary": None, "compare": None, "paths": []}

    # 1) 문항별 페이지 기록
    pages_path = os.path.join(runs_dir, f'{name}.kopub_pages.jsonl')
    page_rows = read_jsonl(pages_path)
    if len(page_rows) == 0:
        print(f'[error][kopub-diag] 페이지 기록 없음:{pages_path} — 먼저 eval search --set kopub --name {name}')
        outcome["exit_code"] = 2
        return outcome
    variants:list = []
    for row in page_rows:
        if row["variant"] not in variants:
            variants.append(row["variant"])
    if not variant:
        variant = variants[-1]
    if variant not in variants:
        print(f'[error][kopub-diag] 방식 없음:{variant} (있는 것:{variants})')
        outcome["exit_code"] = 2
        return outcome
    variant_rows = [row for row in page_rows if row["variant"] == variant]

    # 2) 평가 문항 · 색인 상태 · 쪽 출처
    items_by_id = {item["id"]: item for item in load_items(config=config, set_name=KOPUB_SET)}
    ok_paths, _ = load_indexed_paths(config=config)
    page_source:dict = {}
    manifest_path = os.path.join(os.path.dirname(os.path.normpath(project_dir_path(config, settings["docs_dir"]))),
                                 MANIFEST_NAME)
    for manifest_row in read_jsonl(manifest_path):
        for position, source in enumerate(manifest_row.get("page_sources", [])):
            page_source[(manifest_row["doc"], position + 1)] = source

    # 3) 놓친 문항의 정답 문서 청크 (쪽 → chunk_id) — 필요한 문서만 읽음
    k = settings["diag_k"]
    if not diag_metric:
        diag_metric = settings["diag_metric"]
    gold_paths:set = set()
    for row in variant_rows:
        if row.get(f'{diag_metric}@{k}', 0) == 1:
            continue
        for gold in items_by_id.get(row["id"], {}).get("gold_pages", []):
            gold_paths.add(doc_prefix + gold["doc"])
    chunk_index:dict = {}
    chunk_text:dict = {}
    client = MongoClient(config["mongo"]["uri"])
    try:
        database = client[config["mongo"]["db"]]
        gold_path_by_doc_id:dict = {}           # 놓친 문항 정답 문서의 doc_id → path
        for row in database.documents.find({"path": {"$in": sorted(gold_paths)}}, {"path": 1}):
            gold_path_by_doc_id[row["_id"]] = row["path"]
        query = {"doc_id": {"$in": sorted(gold_path_by_doc_id.keys())}}
        for chunk in database.chunks.find(query, {"doc_id": 1, "page_from": 1, "page_to": 1, "text": 1}):
            if chunk.get("page_from") is None:
                continue
            path = gold_path_by_doc_id[chunk["doc_id"]]
            page_to = chunk.get("page_to") or chunk["page_from"]
            for page_number in range(chunk["page_from"], page_to + 1):
                chunk_index.setdefault((path, page_number), []).append(chunk["_id"])
            chunk_text[chunk["_id"]] = chunk.get("text", "")
    finally:
        client.close()

    # 4) 후보 목록 (리랭커 앞 후보 순서)
    candidates_by_id:dict = {}
    candidate_path = os.path.join(runs_dir, f'{candidates_name or name}.candidates.jsonl')
    for candidate_row in read_jsonl(candidate_path):
        candidates_by_id[candidate_row["id"]] = [entry["chunk_id"] for entry in candidate_row.get("candidates", [])]
    if len(candidates_by_id) == 0:
        print(f'*후보 파일 없음({candidate_path}) — best_rank 는 비움 (eval search --dump-candidates 로 만들 수 있음)')

    # 5) 진단
    diag_rows, diag_summary = diagnose_misses(page_rows=variant_rows, items_by_id=items_by_id,
                                              chunk_index=chunk_index, chunk_text=chunk_text, ok_paths=ok_paths,
                                              candidates_by_id=candidates_by_id, page_source=page_source,
                                              k=k, doc_prefix=doc_prefix, metric=diag_metric)
    diag_summary["variant"] = variant
    file_tail = ""
    if diag_metric != "page_recall":
        file_tail = ".unit"                 # 쪽 단위 진단은 따로 저장 (청크 기준 진단을 덮지 않게)
    diag_path = os.path.join(runs_dir, f'{name}.kopub_diag{file_tail}.jsonl')
    with open(diag_path, "w", encoding="utf-8") as f:
        for row in diag_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 6) 방식 비교 (방식이 2개 이상일 때) — 다른 실행(vs_names)의 기록은 '<실행>:<방식>' 으로 붙임
    for vs_name in vs_names or []:
        vs_path = os.path.join(runs_dir, f'{vs_name}.kopub_pages.jsonl')
        vs_rows = read_jsonl(vs_path)
        if len(vs_rows) == 0:
            print(f'[error][kopub-diag] 비교 실행 기록 없음:{vs_path}')
            outcome["exit_code"] = 2
            return outcome
        for vs_row in vs_rows:
            renamed_row = dict(vs_row)
            renamed_row["variant"] = f'{vs_name}:{vs_row["variant"]}'
            page_rows.append(renamed_row)
            if renamed_row["variant"] not in variants:
                variants.append(renamed_row["variant"])
    comparison = None
    if len(variants) >= 2:
        if not base_variant:
            base_variant = "text" if "text" in variants else variants[0]
        new_variants = [variant_name for variant_name in variants if variant_name != base_variant]   # 기준 뺀 나머지
        comparison = compare_variants(page_rows=page_rows, base_variant=base_variant, new_variants=new_variants,
                                      ks=settings["page_ks"], settings=compare_settings(config=config))

    # 7) 저장 · 출력
    report = {"name": name, "variant": variant, "base_variant": base_variant, "diag": diag_summary,
              "compare": comparison}
    report_path = os.path.join(runs_dir, f'{name}.kopub_report{file_tail}.json')
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    markdown_path = os.path.join(runs_dir, f'{name}.kopub_report{file_tail}.md')
    with open(markdown_path, "w", encoding="utf-8") as f:
        f.write(format_kopub_report(report=report))
    print(format_kopub_report(report=report))
    print(f'*진단 저장:{diag_path}')
    print(f'*보고 저장:{report_path}')
    outcome.update({"diag_summary": diag_summary, "compare": comparison,
                    "paths": [diag_path, report_path, markdown_path]})
    return outcome


#----------------------------------------------------------------------
# 프로젝트 기준 경로 => 상대경로면 config["_root"] 에 붙임
# -in : config, path = 'dataset/KoPub_VDR/docs'
# -out: abs_path:str
#----------------------------------------------------------------------
def project_dir_path(config:dict, path:str)->str:
    if os.path.isabs(path):
        return path
    return os.path.join(config.get("_root", os.getcwd()), path)


#----------------------------------------------------------------------
# 진단 · 비교 보고 → 마크다운 표
# -in : report = run_kopub_diag 의 report dict
# -out: text:str
#----------------------------------------------------------------------
def format_kopub_report(report:dict)->str:
    lines:list = [f'# KoPub-VDR 진단 — {report["name"]} (방식 {report["variant"]})', ""]
    diag = report["diag"]
    lines.append(f'## 놓친 문항 원인 ({diag.get("metric", "page_recall")}@{diag["k"]} 기준, 놓친 {diag["misses"]}문항)')
    lines.append("")
    lines.append("| 유형 | 놓침 | 색인 실패 | 정답 쪽 청크 없음 | 순위 밖 | 추출 실패 합 | 후보 안에 있음 | 답 수치 절반↑ 없음 | OCR 쪽 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for type_name, stats in diag["by_type"].items():
        missing_numbers = "-"
        if stats["numbers_missing_in_text"] is not None:
            missing_numbers = f'{stats["numbers_missing_in_text"]:.2f} ({stats["numbers_checked"]})'
        lines.append(f'| {type_name} | {stats["misses"]} | {stats["doc_failed"]:.2f} | {stats["no_chunk"]:.2f} | '
                     f'{stats["out_of_k"]:.2f} | {stats["extraction_failed"]:.2f} | {stats["in_candidates"]:.2f} | '
                     f'{missing_numbers} | {stats["ocr_pages"]} |')
    lines.append("")
    if report.get("compare"):
        lines.append(f'## 방식 비교 (기준 {report["base_variant"]}, AR-014 쌍대 부트스트랩 95% 구간)')
        lines.append("")
        lines.append("| 비교 방식 | 지표 | 유형 | n | 기준 | 비교 | 차이 | 95% 구간 | 승/패/무 | 부호 p | 판정 |")
        lines.append("|---|---|---|---:|---:|---:|---:|---|---|---:|---|")
        for new_variant, by_metric in report["compare"].items():
            for metric, by_type in by_metric.items():
                for type_name, stats in by_type.items():
                    if stats["n"] == 0:
                        continue
                    ci_text = "-"
                    if stats["ci_low"] is not None:
                        ci_text = f'[{stats["ci_low"]:+.3f}, {stats["ci_high"]:+.3f}]'
                    lines.append(f'| {new_variant} | {metric} | {type_name} | {stats["n"]} | {stats["mean_base"]:.3f} | '
                                 f'{stats["mean_new"]:.3f} | {stats["diff"]:+.3f} | {ci_text} | '
                                 f'{stats["wins"]}/{stats["losses"]}/{stats["ties"]} | {stats["sign_p"]:.3g} | '
                                 f'{stats["verdict"]} |')
        lines.append("")
    return "\n".join(lines) + "\n"
