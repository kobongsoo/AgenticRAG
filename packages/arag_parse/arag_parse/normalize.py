#----------------------------------------------------------------------
# 파서 결과 → MongoDB 저장 모양 (설계서 4.1 · 4.2.1 · 4.3.2)
# - doc_id 만들기, 청크 행(chunks), 부모 절 행(sections), 문서 요약 카드(card)
# - 모두 순수 함수 (DB · 모델을 부르지 않는다) → 서버 없이 시험할 수 있다
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# doc_id = make_doc_id("/Volumes/데이터/project/AgenticRAG/dataset/doc/03.경조사지원규정_12.01.01.doc")
# chunk_rows = make_chunk_rows(result=parse_result, doc_id=doc_id, doc_title="03.경조사지원규정_12.01.01",
#                              acl_groups=["all"], now=now)
# section_rows = make_section_rows(chunk_rows=chunk_rows)
# card = make_card(doc_title="…", chunk_rows=chunk_rows, max_chars=300)
#--------------------------------------------------------------------------------
import hashlib
import os
import unicodedata
from datetime import datetime

# [bong][2026-12-01] 접두 줄 떼기는 블록도 쓰므로 arag_core 로 옮김
from arag_core.textutil import strip_prefix_line

__all__ = ["make_doc_id", "nfc", "file_sha256", "make_chunk_rows", "make_section_rows", "make_card",
           "strip_prefix_line", "count_ocr_pages", "text_key", "append_extra_rows"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
FILE_READ_BLOCK = 1024 * 1024   # 파일 지문을 낼 때 한 번에 읽을 크기 (1MB)


#----------------------------------------------------------------------
# 글을 NFC 로 => macOS 파일 이름은 한글이 자모로 풀린 NFD 로 올 때가 있어 같은 이름이 다르게 보인다
# -in : text = '경조사' (NFD 일 수도)
# -out: NFC 글
#----------------------------------------------------------------------
def nfc(text:str)->str:
    return unicodedata.normalize("NFC", text)


#----------------------------------------------------------------------
# 문서 id 만들기 => 'd_' + sha256(정규화한 절대경로)[:16]  (설계서 4.1 문서 ID)
# -in : abs_path = '/Volumes/데이터/project/AgenticRAG/dataset/doc/03.경조사지원규정_12.01.01.doc'
# -out: doc_id:str = 'd_3f2a9c…'
#----------------------------------------------------------------------
def make_doc_id(abs_path:str)->str:
    assert abs_path, f'abs_path is empty'
    normalized_path = nfc(os.path.normpath(os.path.abspath(abs_path)))
    digest = hashlib.sha256(normalized_path.encode("utf-8")).hexdigest()
    return f'd_{digest[:16]}'


#----------------------------------------------------------------------
# 파일 내용 지문 (증분 색인 비교용, documents.content_hash)
# -in : file_path = '/abs/…/x.pdf'
# -out: sha256 16진수 글
#----------------------------------------------------------------------
def file_sha256(file_path:str)->str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            block = f.read(FILE_READ_BLOCK)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


#----------------------------------------------------------------------
# 짧은 글 지문 (문서 카드 임베딩 캐시 키용)
# -in : text = '인사규정 — 제1장 총칙 · …'
# -out: 16자 16진수
#----------------------------------------------------------------------
def text_key(text:str)->str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


#----------------------------------------------------------------------
# OCR 로 읽은 쪽 수 => 파서 결과 ocr.done 의 길이 (whole=true 면 전체 쪽)
# -in : result = 파서 결과 dict
# -option : extra_pages = [bong][2026-12-18] AR-017 그림 · 표 쪽 OCR 로 더 읽은 쪽 수 (default=0)
#           => 그림 OCR 은 파서가 이미 OCR 한 쪽을 고르지 않으므로 그냥 더해도 겹치지 않는다
# -out: count:int
#----------------------------------------------------------------------
def count_ocr_pages(result:dict, extra_pages:int=0)->int:
    ocr_info = result.get("ocr") or {}
    if ocr_info.get("whole") is True:
        pages = result.get("pages")
        if pages is None:
            return 0
        return pages                                # 전체 OCR 이면 그림 OCR 은 하지 않음 (extra_pages = 0)
    done_pages = ocr_info.get("done") or []
    return len(done_pages) + extra_pages


#----------------------------------------------------------------------
# 파서 청크 → chunks 행 (설계서 4.3.2) — embedding 은 아직 없음 (색인기가 채움)
# -in : result = 파서 결과 dict (chunks 포함)
# -in : doc_id = 'd_3f2a…'
# -in : doc_title = '03.경조사지원규정_12.01.01'
# -in : acl_groups = ['all']
# -in : now = 색인 시각 (UTC datetime)
# -out: rows:list = chunks 행 목록 (no 순서)
#----------------------------------------------------------------------
def make_chunk_rows(result:dict, doc_id:str, doc_title:str, acl_groups:list, now:datetime)->list:
    assert doc_id, f'doc_id is empty'
    rows:list = []
    doc_format = result.get("format", "")       # 'pdf' | 'docx' | 'legacy' …

    for chunk in result.get("chunks") or []:
        row = {
            "_id": f'{doc_id}:{chunk["no"]}',       # 문서 id : 청크 번호
            "doc_id": doc_id,
            "no": chunk["no"],                      # 문서 안 순번 (0부터)
            "section_id": chunk.get("section_id"),  # 같은 절 = 같은 값 (평문 폴백은 None)
            "path": chunk.get("path") or [],        # 절 경로
            "page": chunk.get("page"),
            "page_from": chunk.get("page_from"),
            "page_to": chunk.get("page_to"),
            "tokens": chunk.get("tokens") or 0,
            "source": chunk.get("source") or "",    # 'parser' | 'ocr' | 'legacy' | 'regex' …
            "hash": chunk.get("hash") or "",        # 청크 글 지문 = 임베딩 캐시 키
            "body_hash": chunk.get("body_hash") or "",  # 접두 줄 뺀 본문 지문 = 중복 합치기 키
            "text": chunk["text"],                  # MD 청크 글 (접두 [문서 > 절] 포함)
            "acl_groups": list(acl_groups),         # 이 청크를 볼 수 있는 그룹 (검색 단계 필터)
            "format": doc_format,
            "doc_title": doc_title,
            "updated_at": now,
        }
        rows.append(row)

    # 혹시 순서가 섞여 와도 no 순서로
    rows_sorted = sorted(rows, key=lambda row: row["no"])
    return rows_sorted


#----------------------------------------------------------------------
# [bong][2026-12-18] AR-017 원문 청크 뒤에 추가 청크(그림 · 표 쪽 OCR 채움, source='ocr_fill') 합치기
#   => 원문 행은 그대로 두고(FR-005) 추가 행만 붙인다. 번호(no) · id 가 겹치면 바로 멈춘다
# -in : chunk_rows = make_chunk_rows 결과
# -in : extra_rows = figure_ocr.merge_rows 결과 (없으면 [])
# -out: rows:list = no 순서로 합친 목록
#----------------------------------------------------------------------
def append_extra_rows(chunk_rows:list, extra_rows:list)->list:
    if len(extra_rows) == 0:
        return chunk_rows                           # 끔이거나 합칠 쪽이 없으면 원래 목록 그대로

    used_ids:set = set()
    for chunk_row in chunk_rows:
        used_ids.add(chunk_row["_id"])
    for extra_row in extra_rows:
        assert extra_row["_id"] not in used_ids, f'chunk id 겹침:{extra_row["_id"]}'
        used_ids.add(extra_row["_id"])

    rows = list(chunk_rows)
    rows.extend(extra_rows)
    rows_sorted = sorted(rows, key=lambda row: row["no"])
    return rows_sorted


#----------------------------------------------------------------------
# 부모 절 행 만들기 (설계서 4.2.1-4 · 4.3.2 sections)
# => (doc_id, section_id) 별로 청크를 no 순서로 모아 절 글 · 토큰 합 · 쪽 범위를 저장
# => section_id 가 없는 청크(평문 폴백 hwp 등)는 절을 만들지 않는다 (앞뒤 청크로 넓힘)
# -in : chunk_rows = make_chunk_rows 결과 (no 순서)
# -out: rows:list = sections 행 목록
#----------------------------------------------------------------------
def make_section_rows(chunk_rows:list)->list:
    # 1) 절별로 청크 모으기
    chunks_by_section:dict = {}
    for chunk_row in chunk_rows:
        section_id = chunk_row["section_id"]
        if section_id is None:
            continue
        if section_id not in chunks_by_section:
            chunks_by_section[section_id] = []
        chunks_by_section[section_id].append(chunk_row)

    # 2) 절마다 한 행
    rows:list = []
    for section_id, section_chunks in chunks_by_section.items():
        first_chunk = section_chunks[0]

        # 절 글 = 첫 청크는 접두 줄째로, 나머지는 접두 줄을 떼고 이어 붙임
        text_parts:list = [first_chunk["text"]]
        for chunk_row in section_chunks[1:]:
            text_parts.append(strip_prefix_line(chunk_row["text"]))
        section_text = "\n\n".join(text_parts)

        # 토큰 합 · 쪽 범위
        total_tokens:int = 0
        page_numbers:list = []
        for chunk_row in section_chunks:
            total_tokens += chunk_row["tokens"]
            if chunk_row["page_from"] is not None:
                page_numbers.append(chunk_row["page_from"])
            if chunk_row["page_to"] is not None:
                page_numbers.append(chunk_row["page_to"])

        page_from = None
        page_to = None
        if len(page_numbers) > 0:
            page_from = min(page_numbers)
            page_to = max(page_numbers)

        nos = [chunk_row["no"] for chunk_row in section_chunks]    # 이 절의 청크 번호 목록

        row = {
            "_id": f'{first_chunk["doc_id"]}:{section_id}',         # 문서 id : 절 번호 (설계서 4.3.2, 컬렉션이 달라 청크 id 와 안 부딪힘)
            "doc_id": first_chunk["doc_id"],
            "section_id": section_id,
            "path": first_chunk["path"],
            "nos": nos,
            "tokens": total_tokens,
            "page_from": page_from,
            "page_to": page_to,
            "text": section_text,
            "acl_groups": first_chunk["acl_groups"],
        }
        rows.append(row)

    rows_sorted = sorted(rows, key=lambda row: row["section_id"])
    return rows_sorted


#----------------------------------------------------------------------
# 문서 요약 카드 => 제목 + 절 경로 목록 앞부분 (문서 라우팅 · 재검색 문서 좁히기용, 4.2.1-5)
# -in : doc_title = '25.출장여비규정_16.04.01'
# -in : chunk_rows = 청크 행 목록
# -in : max_chars = 300
# -out: card:str = '25.출장여비규정_16.04.01 — 제1조 목적 · 제2조 적용범위 · …'
# => 평문 폴백 문서(절 경로 없음)는 첫 청크 본문 앞부분을 쓴다
#----------------------------------------------------------------------
def make_card(doc_title:str, chunk_rows:list, max_chars:int)->str:
    assert max_chars > 0, f'max_chars is wrong'

    # 1) 절 경로를 처음 나온 순서대로, 겹치지 않게
    headings:list = []
    seen:set = set()
    for chunk_row in chunk_rows:
        path = chunk_row["path"]
        if len(path) == 0:
            continue
        heading = " > ".join(path)
        if heading in seen:
            continue
        seen.add(heading)
        headings.append(heading)

    # 2) 카드 글
    if len(headings) > 0:
        body = " · ".join(headings)
    elif len(chunk_rows) > 0:
        body = strip_prefix_line(chunk_rows[0]["text"]).replace("\n", " ")
    else:
        body = ""

    card = f'{doc_title} — {body}'
    return card[:max_chars]
