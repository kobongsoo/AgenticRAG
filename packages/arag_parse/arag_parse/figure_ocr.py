#----------------------------------------------------------------------
# AR-017 그림 · 표 쪽 숫자 채움 OCR (설계 specs/AR-017-figure-page-ocr-fill/plan.md)
#   1) 쪽 고르기 : 파서 결과에서 쪽마다 표 블록 수 · 글자층 숫자 덩어리 수를 세고,
#                  PDF 쪽 안의 그림(이미지 객체) 수를 pypdfium2 로 센다
#                  => 그림 · 표가 있고 글자층 숫자가 적은 쪽만 OCR 대상
#                  [bong][2026-12-18] 사용자 결정 — 표만 있는 쪽은 figure_ocr_tables 를 켰을 때만, 그림 쪽을 먼저 채움
#   2) 쪽 그림 만들기 : pypdfium2 로 그 쪽을 PNG 로 렌더 (dpi 설정)
#   3) OCR : 파서 DLL 의 parse(png) — 파서 OCR 은 CPU(onnxruntime CPUExecutionProvider) 에서 돈다
#   4) 합칠지 판단 : OCR 숫자 덩어리 수 > 글자층 × 1.5 + 3 (보고서 11장 ourfill 규칙, 정답을 보지 않음)
#   5) 합치기 : 원문 청크는 그대로 두고, 글자층에 없던 숫자가 든 OCR 줄만 같은 쪽 · 같은 ACL 의 새 청크로
#               (source = "ocr_fill") — 원문 글은 지우거나 바꾸지 않는다 (FR-005)
# - 설치 : uv pip install -e "packages/arag_parse[figure_ocr]"   (pypdfium2 — 선택 설치, 없으면 켤 때 분명한 오류)
# - 주의 : 파서 블록 라벨(0.7.0)에는 그림 종류가 없다(heading · paragraph · list_item · table · caption · code …)
#          => 그림은 PDF 쪽의 이미지 객체로 센다 (T001 조사 결과, tasks.md)
#          벡터로 그린 차트는 숫자 라벨이 보통 글자층에 있어 이 규칙의 대상이 아니다
# - 주의 : 파서가 이미 OCR 한 쪽(ocr.done · 블록 source=ocr/ocr_fix — 스캔 쪽, missing_digits 로 고친 쪽)은
#          다시 OCR 하지 않는다 (같은 쪽 중복 OCR 금지, spec Edge Cases)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_parse.figure_ocr import FigureOcrSettings, FigureOcrFiller, merge_rows
# settings = FigureOcrSettings.from_parser_config(config["parser"])     # 끔이면 None
# filler = FigureOcrFiller(settings=settings, ocr_text_fn=parser.ocr_image_text)
# report = filler.run(pdf_path="/abs/x.pdf", result=parse_result)
# => {"picked_pages": 2, "merged_pages": 1, "ocr_ms": 1830.2, "pages": [...], "fills": {3: "2,345억 …"}}
# fill_rows = merge_rows(chunk_rows=chunk_rows, fills=report["fills"], doc_id=doc_id, doc_title=title, now=now)
#--------------------------------------------------------------------------------
import hashlib
import importlib.util
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime

__all__ = ["FIGURE_OCR_MODES", "FILL_SOURCE", "FigureOcrSettings", "FigureOcrFiller", "digit_groups",
           "page_summaries", "pick_pages", "should_merge", "fill_lines", "merge_rows", "render_page_png",
           "count_figure_objects", "require_pdfium", "figure_hash_options"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
FIGURE_OCR_MODES = ["", "missing_numbers"]  # "" = 끔(기본) | missing_numbers = 그림 · 표 있고 글자층 숫자 적은 쪽만
FILL_SOURCE = "ocr_fill"                    # 합친 청크의 출처 표시 (chunks.source)

# 숫자 덩어리 = 숫자로 시작해 숫자 · 쉼표 · 점이 1개 이상 이어지는 것 (2,345 · 64.8 · 2023 · 12.)
# => 보고서 11장 build_ourfill.py 와 같은 식 — 한 자리 수(1 · 2)는 어디에나 있어 세지 않는다
DIGIT_GROUP_PATTERN = re.compile(r'\d[\d,.]+')

TABLE_BLOCK_TYPES = ["table"]                       # 파서 0.7.0 블록 라벨 중 표
FIGURE_BLOCK_TYPES = ["figure", "picture", "image", "chart"]   # 0.7.0 에는 없음 — 나중 판이 넣으면 바로 쓰려고
OCR_BLOCK_SOURCES = ["ocr", "ocr_fix"]              # 파서가 이미 OCR 한 블록 (스캔 쪽 · missing_digits 로 고친 블록)

DEFAULT_MAX_PAGES = 50                      # 문서당 OCR 쪽 상한 (거대 문서 보호)
DEFAULT_MIN_GAIN = [1.5, 3]                 # OCR 숫자 > 글자층 × 1.5 + 3 일 때만 합침
DEFAULT_DPI = 170                           # 쪽 그림 해상도 (150~200 사이 — 작은 차트 숫자도 읽히게)
DEFAULT_MAX_TEXT_DIGITS = 10                # 글자층 숫자 덩어리가 이보다 많은 쪽은 이미 숫자가 충분하다고 보고 건너뜀
DEFAULT_MIN_FIGURE_AREA = 0.05              # 쪽 면적의 5% 보다 작은 이미지(로고 · 아이콘)는 그림으로 안 셈
MAX_FILL_CHARS = 800                        # 합친 청크 하나의 최대 글자 수 (넘으면 줄 경계에서 나눔 — 임베딩 입력 한계 안쪽)
POINTS_PER_INCH = 72.0                      # PDF 1인치 = 72pt (렌더 배율 = dpi / 72)


#######################################################################################################
# 설정 (config.toml [parser] figure_ocr* 키)
#######################################################################################################
@dataclass
class FigureOcrSettings:
    mode:str = "missing_numbers"                                    # 켠 모드 (끔이면 이 객체를 만들지 않는다)
    max_pages:int = DEFAULT_MAX_PAGES                               # 문서당 OCR 쪽 상한
    min_gain:list = field(default_factory=lambda: list(DEFAULT_MIN_GAIN))   # [배수, 더하는 수]
    dpi:int = DEFAULT_DPI                                           # 렌더 해상도
    max_text_digits:int = DEFAULT_MAX_TEXT_DIGITS                   # 글자층 숫자가 이보다 많으면 고르지 않음
    min_figure_area:float = DEFAULT_MIN_FIGURE_AREA                 # 그림으로 셀 이미지의 최소 면적 비율
    # [bong][2026-12-18] AR-017 사용자 결정 — 표만 있는 쪽도 고를지 (기본 False = 그림이 있는 쪽만)
    #   => 표 글은 보통 글자층에 이미 있어 OCR 로 숫자가 늘 가능성이 낮다 (T001: ISM 매뉴얼 표만 있는 쪽 32개)
    tables:bool = False

    #------------------------------------------------------------------
    # [parser] 설정 dict → 설정 객체 (끔이면 None)
    # -in : parser_config = {"figure_ocr": "missing_numbers", "figure_ocr_max_pages": 50, …}
    # -out: FigureOcrSettings | None  (figure_ocr = "" 또는 키가 없으면 None)
    #------------------------------------------------------------------
    @classmethod
    def from_parser_config(cls, parser_config:dict):
        mode = str(parser_config.get("figure_ocr", "") or "").strip()
        if mode == "":
            return None                                             # 끔 (기본)
        assert mode in FIGURE_OCR_MODES, f'figure_ocr is wrong:{mode} (가능한 값 {FIGURE_OCR_MODES})'

        min_gain = list(parser_config.get("figure_ocr_min_gain", DEFAULT_MIN_GAIN))
        assert len(min_gain) == 2, f'figure_ocr_min_gain is wrong:{min_gain} (예: [1.5, 3])'

        settings = cls(
            mode=mode,
            max_pages=int(parser_config.get("figure_ocr_max_pages", DEFAULT_MAX_PAGES)),
            min_gain=[float(min_gain[0]), float(min_gain[1])],
            dpi=int(parser_config.get("figure_ocr_dpi", DEFAULT_DPI)),
            max_text_digits=int(parser_config.get("figure_ocr_max_text_digits", DEFAULT_MAX_TEXT_DIGITS)),
            min_figure_area=float(parser_config.get("figure_ocr_min_figure_area", DEFAULT_MIN_FIGURE_AREA)),
            tables=bool(parser_config.get("figure_ocr_tables", False)),     # [bong][2026-12-18] 표만 있는 쪽 (기본 끔)
        )
        assert settings.max_pages > 0, f'figure_ocr_max_pages is wrong'
        assert settings.dpi >= 72, f'figure_ocr_dpi is wrong'
        return settings


#----------------------------------------------------------------------
# 청크 지문(options_hash)에 넣을 그림 OCR 옵션 => 결과 청크를 바꾸는 값만
# -in : settings = FigureOcrSettings
# -out: dict = {"mode": "missing_numbers", "max_pages": 50, "min_gain": [1.5, 3.0], "dpi": 170, …}
#----------------------------------------------------------------------
def figure_hash_options(settings:FigureOcrSettings)->dict:
    return {
        "mode": settings.mode,
        "max_pages": settings.max_pages,
        "min_gain": list(settings.min_gain),
        "dpi": settings.dpi,
        "max_text_digits": settings.max_text_digits,
        "min_figure_area": settings.min_figure_area,
        "tables": settings.tables,                  # [bong][2026-12-18] 표만 있는 쪽 옵션 (그림 OCR 켬일 때만 지문에 들어감)
    }


#======================================================================
# 1) 숫자 세기 · 쪽 요약 · 쪽 고르기 (순수 함수 — 파서 · PDF 없이 시험 가능)
#======================================================================

#----------------------------------------------------------------------
# 숫자 덩어리 뽑기 => 비교하기 좋게 쉼표를 빼고 끝의 점 · 쉼표를 뗀다 ('2,345억' → '2345')
# -in : text = '2023년 국방 R&D 예산 2,345억 원 (전년 대비 12.5%)'
# -out: groups:list = ['2023', '2345', '12.5']
#----------------------------------------------------------------------
def digit_groups(text:str)->list:
    groups:list = []
    for match in DIGIT_GROUP_PATTERN.findall(text or ""):
        trimmed = match.rstrip(".,")                # '12.' → '12' (문장 끝 점)
        normalized = trimmed.replace(",", "")       # '2,345' → '2345' (천 단위 쉼표 차이를 같게)
        if len(normalized) < 2:
            continue                                # 다듬고 나니 한 자리면 숫자 덩어리가 아님 ('1.' → '1')
        groups.append(normalized)
    return groups


#----------------------------------------------------------------------
# 쪽 그림을 셀 수 있는 PDF 인지 => 파서 결과 format 이 pdf 일 때만 (HWP · DOCX 는 쪽 그림을 못 만듦)
# -in : result = 파서 결과 dict
# -out: bool
#----------------------------------------------------------------------
def is_pdf_result(result:dict)->bool:
    return str(result.get("format", "")).lower() == "pdf"


#----------------------------------------------------------------------
# 파서 결과 → 쪽별 블록 요약 (T006 · Key Entities "쪽 선택 결과")
# -in : result = 파서 결과 dict (blocks · pages · ocr)
# -out: summaries:dict = {쪽 번호: {"page", "table_blocks", "figure_blocks", "caption_blocks",
#                                 "text_digit_groups", "text_chars", "already_ocr", "digits":set}}
#       => 블록이 없는 쪽도 1..pages 까지 빈 요약으로 넣는다 (그림만 있는 쪽을 놓치지 않게)
#----------------------------------------------------------------------
def page_summaries(result:dict)->dict:
    summaries:dict = {}

    # 1) 빈 요약 만들기 — 쪽 번호는 1부터
    page_count = result.get("pages") or 0
    for page in range(1, int(page_count) + 1):
        summaries[page] = new_page_summary(page=page)

    # 2) 블록마다 그 쪽 요약에 더하기
    for block in result.get("blocks") or []:
        page = block.get("page")
        if page is None:
            continue                                # 쪽 번호가 없는 블록(드묾)은 셀 수 없음
        if page not in summaries:
            summaries[page] = new_page_summary(page=page)
        summary = summaries[page]

        block_type = str(block.get("type", ""))
        block_text = str(block.get("text", "") or "")
        if block_type in TABLE_BLOCK_TYPES:
            summary["table_blocks"] += 1
        if block_type in FIGURE_BLOCK_TYPES:
            summary["figure_blocks"] += 1
        if block_type == "caption":
            summary["caption_blocks"] += 1
        if block.get("source") in OCR_BLOCK_SOURCES:
            summary["already_ocr"] = True           # 이 쪽은 파서가 이미 OCR 함 → 다시 하지 않음

        block_digits = digit_groups(block_text)
        summary["text_digit_groups"] += len(block_digits)
        summary["digits"].update(block_digits)
        summary["text_chars"] += len(re.sub(r'\s', '', block_text))   # 공백 뺀 글자 수

    # 3) 파서가 OCR 한 쪽 목록(ocr.done)도 '이미 OCR' 로
    ocr_info = result.get("ocr") or {}
    for done_page in ocr_info.get("done") or []:
        if done_page in summaries:
            summaries[done_page]["already_ocr"] = True
    if ocr_info.get("whole") is True:
        for summary in summaries.values():
            summary["already_ocr"] = True           # 문서 전체를 OCR 한 경우 (그림 파일 · 스캔 PDF)

    return summaries


#----------------------------------------------------------------------
# 빈 쪽 요약 하나
# -in : page = 3
# -out: dict
#----------------------------------------------------------------------
def new_page_summary(page:int)->dict:
    return {"page": page, "table_blocks": 0, "figure_blocks": 0, "caption_blocks": 0,
            "text_digit_groups": 0, "text_chars": 0, "already_ocr": False, "digits": set()}


#----------------------------------------------------------------------
# OCR 할 쪽 고르기 (FR-002) => 모든 쪽에 이유를 달아 돌려준다 (status --ocr-pages 로 보이려고)
#   [bong][2026-12-18] 사용자 결정 반영
#   => include_tables=False(기본) : 그림(이미지 객체 · 그림 블록)이 있는 쪽만 고르고, 표만 있는 쪽은 table_only_skipped
#   => include_tables=True : 그림 쪽을 먼저(쪽 번호 순서) 채우고, 상한이 남으면 표만 있는 쪽을 채운다
#      (앞쪽 표 쪽이 뒤쪽 그림 쪽 자리를 빼앗지 않게 — 상한은 이 순서에 적용)
# -in : summaries = page_summaries 결과
# -in : figure_objects = {쪽 번호: 그림(이미지) 수} — count_figure_objects 결과 (없으면 {})
# -in : max_text_digits = 10 (글자층 숫자 덩어리가 이보다 많으면 건너뜀)
# -in : max_pages = 50 (문서당 상한)
# -option : include_tables = 표만 있는 쪽도 고를지 (default=False)
# -out: picks:list = [{"page", "figure_blocks", "table_blocks", "figure_objects", "text_digits",
#                      "reason", "picked"}, …] (늘 쪽 번호 순서)
#       reason = figure | table | figure+table (골라짐) | no_figure | enough_digits | already_ocr
#                | table_only_skipped | page_limit
#----------------------------------------------------------------------
def pick_pages(summaries:dict, figure_objects:dict, max_text_digits:int, max_pages:int,
               include_tables:bool=False)->list:
    assert max_pages > 0, f'max_pages is wrong'
    picks:list = []
    figure_candidates:list = []                     # 고를 수 있는 그림 쪽 (쪽 번호 순서)
    table_candidates:list = []                      # 고를 수 있는 표만 있는 쪽

    # 1) 쪽마다 기록 만들고, 먼저 걸러지는 이유 정하기
    for page in sorted(summaries.keys()):
        summary = summaries[page]
        object_count = int(figure_objects.get(page, 0))
        figure_count = summary["figure_blocks"] + object_count      # 그림 = 파서 그림 블록 + PDF 이미지 객체
        table_count = summary["table_blocks"]
        has_figure = figure_count > 0
        has_table = table_count > 0
        has_few_digits = summary["text_digit_groups"] <= max_text_digits

        pick = {"page": page, "figure_blocks": summary["figure_blocks"], "table_blocks": table_count,
                "figure_objects": object_count, "text_digits": summary["text_digit_groups"],
                "reason": "", "picked": False}
        picks.append(pick)

        if summary["already_ocr"]:
            pick["reason"] = "already_ocr"          # 파서가 이미 OCR 한 쪽 — 중복 OCR 금지
        elif not has_figure and not has_table:
            pick["reason"] = "no_figure"            # 그림도 표도 없는 쪽
        elif not has_few_digits:
            pick["reason"] = "enough_digits"        # 글자층에 숫자가 이미 충분
        elif has_figure and has_table:
            pick["reason"] = "figure+table"
            figure_candidates.append(pick)
        elif has_figure:
            pick["reason"] = "figure"
            figure_candidates.append(pick)
        elif include_tables:
            pick["reason"] = "table"
            table_candidates.append(pick)
        else:
            pick["reason"] = "table_only_skipped"   # 표만 있는 쪽 — figure_ocr_tables 가 꺼져 있음

    # 2) 상한 적용 — 그림 쪽 먼저, 그다음 표만 있는 쪽
    ordered_candidates:list = []
    ordered_candidates.extend(figure_candidates)
    ordered_candidates.extend(table_candidates)
    picked_count = 0
    for pick in ordered_candidates:
        if picked_count >= max_pages:
            pick["reason"] = "page_limit"           # 문서당 상한을 넘음
            continue
        pick["picked"] = True
        picked_count += 1

    return picks


#----------------------------------------------------------------------
# 합칠지 판단 (FR-003) => OCR 숫자 덩어리 수 > 글자층 숫자 덩어리 수 × 배수 + 더하는 수
# -in : ocr_count = 14, text_count = 1
# -option : min_gain = [1.5, 3] (default=DEFAULT_MIN_GAIN)
# -out: bool  (14 > 1 × 1.5 + 3 = 4.5 → True)
#----------------------------------------------------------------------
def should_merge(ocr_count:int, text_count:int, min_gain:list|None=None)->bool:
    if min_gain is None:
        min_gain = DEFAULT_MIN_GAIN
    multiplier = float(min_gain[0])
    addition = float(min_gain[1])
    threshold = text_count * multiplier + addition
    return ocr_count > threshold


#----------------------------------------------------------------------
# OCR 글에서 합칠 줄 고르기 => 글자층에 없던 숫자가 하나라도 든 줄만, 같은 줄은 한 번만 (줄바꿈 유지)
#   => OCR 이 표 칸을 늘어놓아도 이미 있는 숫자 줄 · 숫자 없는 줄은 빠져 엉뚱한 질의에 덜 걸린다
# -in : ocr_text = '국방 R&D 예산\n2,345억\n2023 2024'
# -in : text_digits = {'2023'} (그 쪽 글자층 숫자 덩어리 — page_summaries 의 digits)
# -out: lines:list = ['2,345억', '2023 2024']
#----------------------------------------------------------------------
def fill_lines(ocr_text:str, text_digits:set)->list:
    lines:list = []
    seen_lines:set = set()
    for raw_line in (ocr_text or "").split("\n"):
        line = raw_line.strip()
        if line == "" or line in seen_lines:
            continue                                # 빈 줄 · 이미 넣은 줄
        line_digits = digit_groups(line)
        has_new_digit = False
        for digit in line_digits:
            if digit not in text_digits:
                has_new_digit = True                # 글자층에 없던 숫자
                break
        if not has_new_digit:
            continue
        seen_lines.add(line)
        lines.append(line)
    return lines


#----------------------------------------------------------------------
# 줄 목록을 청크 크기에 맞게 묶기 (줄 경계에서만 자름)
# -in : lines = ['2,345억', …], max_chars = 800
# -out: pieces:list = ['2,345억\n…', …]
#----------------------------------------------------------------------
def pack_lines(lines:list, max_chars:int)->list:
    pieces:list = []
    current_lines:list = []
    current_chars = 0
    for line in lines:
        line_chars = len(line) + 1                  # 줄바꿈 포함
        is_full = current_chars + line_chars > max_chars
        if current_lines and is_full:
            pieces.append("\n".join(current_lines))
            current_lines = []
            current_chars = 0
        current_lines.append(line[:max_chars])      # 한 줄이 상한보다 길면 잘라 냄 (드묾)
        current_chars += line_chars
    if current_lines:
        pieces.append("\n".join(current_lines))
    return pieces


#----------------------------------------------------------------------
# 같은 쪽의 원문 청크 하나 찾기 => ACL · 절 경로를 물려받으려고 (없으면 첫 청크)
# -in : chunk_rows = 원문 청크 행, page = 3
# -out: row:dict | None
#----------------------------------------------------------------------
def find_page_chunk(chunk_rows:list, page:int):
    for chunk_row in chunk_rows:
        page_from = chunk_row.get("page_from")
        page_to = chunk_row.get("page_to")
        if page_from is None:
            page_from = chunk_row.get("page")
        if page_to is None:
            page_to = page_from
        if page_from is None:
            continue
        if page_from <= page <= page_to:
            return chunk_row
    if len(chunk_rows) > 0:
        return chunk_rows[0]
    return None


#----------------------------------------------------------------------
# OCR 채움 글 → 새 청크 행 (FR-004 · FR-005) — 원문 청크는 건드리지 않고 뒤에 붙일 행만 만든다
# -in : chunk_rows = make_chunk_rows 결과 (원문)
# -in : fills = {쪽 번호: 합칠 글('줄\n줄')} — FigureOcrFiller.run 결과의 fills
# -in : doc_id = 'd_…', doc_title = '국방예산_2023'
# -in : now = 색인 시각
# -option : acl_groups = 같은 쪽 청크가 없을 때 쓸 그룹 (default=None → 첫 청크 것, 그것도 없으면 [])
# -out: rows:list = 새 청크 행 (no 는 원문 마지막 번호 다음부터, source='ocr_fill', section_id=None)
#       => section_id 를 비워 부모 절 글(sections)은 바뀌지 않는다
#----------------------------------------------------------------------
def merge_rows(chunk_rows:list, fills:dict, doc_id:str, doc_title:str, now:datetime,
               acl_groups:list|None=None)->list:
    assert doc_id, f'doc_id is empty'
    rows:list = []

    # 1) 새 번호는 원문 마지막 번호 다음부터 (원문 청크 id 와 안 부딪히게)
    next_no = 0
    for chunk_row in chunk_rows:
        if chunk_row["no"] + 1 > next_no:
            next_no = chunk_row["no"] + 1

    # 2) 쪽 번호 순서로 청크 만들기
    for page in sorted(fills.keys()):
        fill_text = fills[page]
        if not fill_text or not fill_text.strip():
            continue
        same_page_chunk = find_page_chunk(chunk_rows=chunk_rows, page=page)

        # 물려받을 ACL · 절 경로 · 형식
        groups:list = []
        path:list = []
        doc_format = "pdf"
        if same_page_chunk is not None:
            groups = list(same_page_chunk.get("acl_groups") or [])
            path = list(same_page_chunk.get("path") or [])
            doc_format = same_page_chunk.get("format") or "pdf"
        elif acl_groups is not None:
            groups = list(acl_groups)

        # 접두 줄 '[문서 > 절 > N쪽 그림 · 표 숫자(OCR)]' — 원문 청크와 같은 모양이라 strip_prefix_line 이 뗄 수 있다
        prefix_parts:list = [doc_title]
        prefix_parts.extend(path)
        prefix_parts.append(f'{page}쪽 그림 · 표 숫자(OCR)')
        prefix_line = "[" + " > ".join(prefix_parts) + "]"

        pieces = pack_lines(lines=fill_text.split("\n"), max_chars=MAX_FILL_CHARS)
        for piece in pieces:
            chunk_text = f'{prefix_line}\n{piece}'
            text_digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
            body_digest = hashlib.sha256(piece.encode("utf-8")).hexdigest()
            row = {
                "_id": f'{doc_id}:{next_no}',
                "doc_id": doc_id,
                "no": next_no,
                "section_id": None,                         # 절에 넣지 않음 (부모 절 글 불변)
                "path": path,
                "page": page,
                "page_from": page,
                "page_to": page,
                "tokens": estimate_tokens(chunk_text),
                "source": FILL_SOURCE,                      # 'ocr_fill' — 그림 · 표 쪽 OCR 채움
                "hash": f'ocrfill_{text_digest[:24]}',      # 임베딩 캐시 키 (원문 청크 hash 와 안 겹치게 접두어)
                "body_hash": f'ocrfill_{body_digest[:24]}',
                "text": chunk_text,
                "acl_groups": groups,
                "format": doc_format,
                "doc_title": doc_title,
                "updated_at": now,
            }
            rows.append(row)
            next_no += 1
    return rows


#----------------------------------------------------------------------
# 토큰 수 어림 => 정확한 토크나이저 없이 글자 수의 절반 (한글 bge-m3 토큰은 대략 1~2글자)
#   => tokens 는 부모 절 합계 · 문맥 예산에만 쓰여 어림값이면 충분하다
# -in : text
# -out: int
#----------------------------------------------------------------------
def estimate_tokens(text:str)->int:
    return max(1, len(text) // 2)


#======================================================================
# 2) PDF 쪽 그림 (pypdfium2 — 선택 설치)
#======================================================================

#----------------------------------------------------------------------
# pypdfium2 가 있는지 확인 => 없으면 분명한 한국어 오류 (T009 "시작 때 분명한 오류")
# -out: module = pypdfium2
#----------------------------------------------------------------------
def require_pdfium():
    if importlib.util.find_spec("pypdfium2") is None:
        raise RuntimeError('그림 쪽 OCR([parser] figure_ocr)을 켜려면 pypdfium2 가 필요합니다 — '
                           'uv pip install -e "packages/arag_parse[figure_ocr]"')
    import pypdfium2                                # pip install pypdfium2==5.15.2
    return pypdfium2


#----------------------------------------------------------------------
# 쪽마다 그림(이미지 객체) 수 세기 => 쪽 면적의 min_area 이상인 이미지만 (로고 · 아이콘 제외)
# -in : pdf_path = '/abs/x.pdf'
# -option : min_area = 0.05 (쪽 면적 대비 비율, default=DEFAULT_MIN_FIGURE_AREA)
# -out: counts:dict = {쪽 번호(1부터): 그림 수} — 그림이 없는 쪽은 빠짐
#----------------------------------------------------------------------
def count_figure_objects(pdf_path:str, min_area:float=DEFAULT_MIN_FIGURE_AREA)->dict:
    pdfium = require_pdfium()
    import pypdfium2.raw as pdfium_raw              # 객체 종류 상수 (FPDF_PAGEOBJ_IMAGE)
    counts:dict = {}
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            page_width, page_height = page.get_size()
            page_area = max(1.0, page_width * page_height)
            figure_count = 0
            for image_object in page.get_objects(filter=(pdfium_raw.FPDF_PAGEOBJ_IMAGE,)):
                left, bottom, right, top = image_object.get_bounds()
                object_area = abs(right - left) * abs(top - bottom)
                if object_area / page_area >= min_area:
                    figure_count += 1
            if figure_count > 0:
                counts[page_index + 1] = figure_count
            page.close()
    finally:
        pdf.close()
    return counts


#----------------------------------------------------------------------
# 쪽 하나를 PNG 로 렌더
# -in : pdf_path = '/abs/x.pdf', page = 3 (1부터), dpi = 170, out_path = '/tmp/…/p3.png'
# -out: out_path:str
#----------------------------------------------------------------------
def render_page_png(pdf_path:str, page:int, dpi:int, out_path:str)->str:
    assert page >= 1, f'page is wrong'
    pdfium = require_pdfium()
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        pdf_page = pdf[page - 1]
        bitmap = pdf_page.render(scale=dpi / POINTS_PER_INCH)   # 배율 1 = 72dpi
        image = bitmap.to_pil()                                 # Pillow 이미지 (pip install pillow)
        image.save(out_path, format="PNG")
        pdf_page.close()
    finally:
        pdf.close()
    return out_path


#######################################################################################################
# 문서 하나 채우기 (쪽 고르기 → 렌더 → OCR → 합칠지 판단)
#######################################################################################################
class FigureOcrFiller:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : settings = FigureOcrSettings
    # -in : ocr_text_fn = PNG 경로 → OCR 글 (예: DocParserWrapper.ocr_image_text). 시험은 가짜 함수
    # -option : render_fn = (pdf_path, page, dpi, out_path) → out_path (default=render_page_png)
    # -option : figure_count_fn = (pdf_path, min_area) → {쪽: 그림 수} (default=count_figure_objects)
    #           => 기본 함수(pypdfium2)를 쓸 때만 pypdfium2 를 확인한다 (시험은 가짜로 바꿔 끼움)
    #------------------------------------------------------------------
    def __init__(self, settings:FigureOcrSettings, ocr_text_fn, render_fn=None, figure_count_fn=None):
        assert settings is not None, f'settings is empty'
        assert ocr_text_fn is not None, f'ocr_text_fn is empty'
        if render_fn is None or figure_count_fn is None:
            require_pdfium()                        # 켰는데 pypdfium2 가 없으면 색인 시작 때 바로 멈춤
        if render_fn is None:
            render_fn = render_page_png
        if figure_count_fn is None:
            figure_count_fn = count_figure_objects

        self.settings = settings                    # 그림 OCR 설정
        self.ocr_text_fn = ocr_text_fn              # PNG → 글
        self.render_fn = render_fn                  # PDF 쪽 → PNG
        self.figure_count_fn = figure_count_fn      # PDF → 쪽별 그림 수

    #------------------------------------------------------------------
    # 문서 하나 처리
    # -in : pdf_path = '/abs/x.pdf'
    # -in : result = 그 PDF 의 파서 결과 dict
    # -out: report:dict = {"picked_pages", "merged_pages", "ocr_ms", "skipped", "error",
    #                      "pages": [{page, figure_blocks, table_blocks, figure_objects, text_digits, reason,
    #                                 picked, ocr_digits, merged, added_chars, ocr_ms}],
    #                      "fills": {쪽: 합칠 글}}
    #       skipped = '' (처리함) | 'not_pdf' (PDF 아님 — 로그에 남김)
    #------------------------------------------------------------------
    def run(self, pdf_path:str, result:dict)->dict:
        report = {"picked_pages": 0, "merged_pages": 0, "ocr_ms": 0.0, "skipped": "", "error": "",
                  "pages": [], "fills": {}}

        # 1) PDF 만 (HWP · DOCX 는 쪽 그림을 만들 수 없음 — 1단계 범위)
        if not is_pdf_result(result):
            report["skipped"] = "not_pdf"
            return report

        # 2) 쪽 요약 · 그림 수 · 쪽 고르기
        summaries = page_summaries(result)
        try:
            figure_objects = self.figure_count_fn(pdf_path, self.settings.min_figure_area)
        except Exception as e:
            print(f'[error]FigureOcrFiller.run=>그림 세기 실패 {os.path.basename(pdf_path)}:{e}')
            report["error"] = f'figure_count: {e}'[:300]
            figure_objects = {}                     # 그림 수를 못 세면 표 블록만으로 고른다
        picks = pick_pages(summaries=summaries, figure_objects=figure_objects,
                           max_text_digits=self.settings.max_text_digits, max_pages=self.settings.max_pages,
                           include_tables=self.settings.tables)     # [bong][2026-12-18] 표만 있는 쪽 (기본 끔)

        # 3) 골라진 쪽마다 렌더 → OCR → 판단
        with tempfile.TemporaryDirectory(prefix="arag_figocr_") as temp_dir:
            for pick in picks:
                page_record = dict(pick)
                page_record.update({"ocr_digits": 0, "merged": False, "added_chars": 0, "ocr_ms": 0.0})
                if pick["picked"]:
                    self._fill_page(pdf_path=pdf_path, page_record=page_record,
                                    text_digits=summaries[pick["page"]]["digits"], temp_dir=temp_dir, report=report)
                report["pages"].append(page_record)

        report["ocr_ms"] = round(report["ocr_ms"], 1)
        return report

    #------------------------------------------------------------------
    # 쪽 하나 OCR · 판단 (report 를 제자리에서 고침)
    # -in : pdf_path, page_record = 그 쪽 기록, text_digits = 그 쪽 글자층 숫자 모음, temp_dir, report
    #------------------------------------------------------------------
    def _fill_page(self, pdf_path:str, page_record:dict, text_digits:set, temp_dir:str, report:dict):
        page = page_record["page"]
        start_time = time.perf_counter()
        report["picked_pages"] += 1

        # 1) 렌더 + OCR — 실패해도 문서 색인은 계속 (원문 청크는 그대로)
        try:
            png_path = os.path.join(temp_dir, f'page_{page}.png')
            self.render_fn(pdf_path, page, self.settings.dpi, png_path)
            ocr_text = self.ocr_text_fn(png_path) or ""
        except Exception as e:
            print(f'[error]FigureOcrFiller._fill_page=>{os.path.basename(pdf_path)} {page}쪽:{e}')
            page_record["reason"] = "ocr_error"
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            page_record["ocr_ms"] = round(elapsed_ms, 1)
            report["ocr_ms"] += elapsed_ms
            return
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        page_record["ocr_ms"] = round(elapsed_ms, 1)
        report["ocr_ms"] += elapsed_ms

        # 2) 숫자 비교 — OCR 숫자가 글자층보다 충분히 많을 때만
        ocr_count = len(digit_groups(ocr_text))
        page_record["ocr_digits"] = ocr_count
        is_enough_gain = should_merge(ocr_count=ocr_count, text_count=page_record["text_digits"],
                                      min_gain=self.settings.min_gain)
        if not is_enough_gain:
            return

        # 3) 글자층에 없던 숫자가 든 줄만
        lines = fill_lines(ocr_text=ocr_text, text_digits=text_digits)
        if len(lines) == 0:
            return
        added_text = "\n".join(lines)
        page_record["merged"] = True
        page_record["added_chars"] = len(added_text)
        report["fills"][page] = added_text
        report["merged_pages"] += 1
