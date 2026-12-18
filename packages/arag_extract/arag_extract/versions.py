#----------------------------------------------------------------------
# 규정 판(버전) 규칙 — 그래프 구축(kgbuild)과 일반 색인기가 함께 쓰는 공유 함수 (AR-003)
# - 무엇
#   1) 판 묶기     : 같은 규정 이름(정규화)의 판들을 시행일 순으로 줄 세움 (시행일 모르는 판은 사슬에서 뺌)
#   2) 판 잇기     : 앞 판의 valid_to = 다음 판 시행일 전날, 다음 판이 앞 판을 대체(SUPERSEDES)
#   3) 문서 판 메타 : 문서 제목('07.동호회규정_25.04.01')에서 규정 이름 · 시행일을 뽑아 위 1) 2) 를 적용
#   4) 판 상태     : 기준일 대비 current(현행) · superseded(대체됨) · future(시행 전) · unknown(시행일 미상)
# - 그래프 구축은 LLM 이 뽑은 규정 이름 · 시행일로, 일반 색인은 문서 제목으로 판을 묶는다
#   => 같은 '잇기' 규칙(chain_versions)을 쓰므로 두 결과가 갈라지지 않는다 (복제 금지 — spec FR-002)
# - 상태는 저장하지 않는다 (valid_from · valid_to 만 저장, 질의 때 기준일로 판단 — 날짜가 지나면 상태가 바뀌므로)
# - 출처 : specs/AR-003-chunk-version-filter/spec.md · plan.md
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_extract.versions import compute_document_versions, version_status
# meta_by_doc = compute_document_versions([{"_id": "d_1", "title": "07.동호회규정_11.06.01"},
#                                          {"_id": "d_2", "title": "07.동호회규정_25.04.01"}])
# => {"d_1": {"version_group": "동호회규정", "valid_from": "2011-06-01", "valid_to": "2025-03-31", "superseded_by": "d_2"},
#     "d_2": {"version_group": "동호회규정", "valid_from": "2025-04-01", "valid_to": None, "superseded_by": None}}
# version_status("2011-06-01", "2025-03-31", "2026-12-01")   # => 'superseded'
#--------------------------------------------------------------------------------
import re
from datetime import date, timedelta

from .normalize import norm_name, parse_title_meta

__all__ = ["VERSION_FIELDS", "EMPTY_VERSION_META", "is_iso_date", "day_before", "chain_versions",
           "document_version_key", "compute_document_versions", "version_status",
           "previous_version_map"]   # [bong][2026-12-18] AR-004 US2 앞 판 id (개정 요지용)

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")      # 'YYYY-MM-DD'
MIN_GROUP_NAME_CHARS = 2                                    # 규정 이름(정규화)이 이보다 짧으면 판 묶기를 안 함 (잘못 묶기 방지)
MIN_GROUP_SIZE = 2                                          # 판이 이 개수 이상인 묶음만 판 메타를 채움 (하나뿐이면 늘 통과 — spec Edge Cases)
# 문서 · 청크에 저장하는 판 필드 (모두 None = 판 묶음 밖 → 검색 필터를 늘 통과)
VERSION_FIELDS = ["version_group", "valid_from", "valid_to", "superseded_by"]
EMPTY_VERSION_META = {"version_group": None, "valid_from": None, "valid_to": None, "superseded_by": None}


#----------------------------------------------------------------------
# 'YYYY-MM-DD' 형식인지
# -in : text = '2025-04-01'
# -out: True/False ('unknown' · None · '25.04.01' 은 False)
#----------------------------------------------------------------------
def is_iso_date(text)->bool:
    if text is None:
        return False
    return ISO_DATE_PATTERN.match(str(text)) is not None


#----------------------------------------------------------------------
# 날짜 하루 전 ('2025-04-01' → '2025-03-31'), 형식이 틀리면 None
# => kgbuild.day_before 를 여기로 옮김 (동작 같음)
#----------------------------------------------------------------------
def day_before(date_text:str):
    try:
        year, month, day = [int(part) for part in date_text.split("-")]
        return (date(year, month, day) - timedelta(days=1)).isoformat()
    except (ValueError, AttributeError):
        return None


#----------------------------------------------------------------------
# 판 잇기 => 묶음마다 시행일 순으로 줄 세워 앞 판의 valid_to = 다음 판 시행일 전날
#   => kgbuild.link_versions 의 잇기 부분을 그대로 옮김 (그래프 · 일반 색인이 같은 규칙을 쓰게)
# -in : versions_by_group = {묶음 키: [(시행일, id), …]} — 시행일은 'YYYY-MM-DD' 만 (모르는 판은 넣지 않는다)
# -out: (valid_to_by_id:dict = {id: valid_to|None (맨 뒤 판 = None)},
#        supersedes:list = [(새 판 id, 앞 판 id), …] — 새 판이 앞 판을 대체)
#----------------------------------------------------------------------
def chain_versions(versions_by_group:dict):
    valid_to_by_id:dict = {}
    supersedes:list = []

    for group_key, versions in versions_by_group.items():
        # 시행일 → id 순으로 줄 세우기 (같은 날이면 id 순 — 늘 같은 결과가 나오게)
        sorted_versions = sorted(versions)
        for position, (effective_date, version_id) in enumerate(sorted_versions):
            is_latest = position == len(sorted_versions) - 1     # 맨 뒤(가장 늦은) 판인지
            if is_latest:
                valid_to_by_id[version_id] = None                 # 아직 대체되지 않음
                continue
            next_date, next_id = sorted_versions[position + 1]
            valid_to_by_id[version_id] = day_before(next_date)   # 다음 판 시행일 전날까지 유효
            supersedes.append((next_id, version_id))

    return valid_to_by_id, supersedes


#----------------------------------------------------------------------
# 문서 제목 → (판 묶음 키, 시행일)
#   => 제목에서 규정 이름 · 날짜를 뽑는 규칙은 Extract 블록의 예비값(parse_title_meta)과 같다
# -in : title = '07.동호회규정_25.04.01'
# -out: (group_key:str|None, valid_from:str|None) = ('동호회규정', '2025-04-01')
#       날짜가 없거나 이름이 너무 짧으면 (None, None) — 규정 문서가 아닌 것으로 본다
#----------------------------------------------------------------------
def document_version_key(title:str):
    name, effective_date = parse_title_meta(title)
    group_key = norm_name(name)                       # 공백 · 문장부호를 뺀 이름 ('프로젝트교통비지원')

    has_date = is_iso_date(effective_date)
    has_name = len(group_key) >= MIN_GROUP_NAME_CHARS
    if not has_date or not has_name:
        return None, None
    return group_key, effective_date


#----------------------------------------------------------------------
# 문서들의 판 메타 계산 (일반 색인기용)
#   1) 문서마다 제목에서 (묶음 키, 시행일)
#   2) 같은 묶음 키끼리 모아서, 판이 2개 이상인 묶음만 chain_versions 로 잇기
#   3) 묶음 밖 · 판 하나뿐인 문서는 모든 필드 None (검색 필터를 늘 통과)
# -in : docs = [{"_id": "d_…", "title": "07.동호회규정_25.04.01"}, …] (documents 행 — status 가 'ok' 인 것)
# -out: meta_by_doc:dict = {doc_id: {"version_group", "valid_from", "valid_to", "superseded_by"}} — 모든 문서
#----------------------------------------------------------------------
def compute_document_versions(docs:list)->dict:
    meta_by_doc:dict = {}

    # 1) 문서마다 묶음 키 · 시행일, 묶음별로 모으기
    versions_by_group:dict = {}
    for doc in docs:
        doc_id = doc["_id"]
        meta_by_doc[doc_id] = dict(EMPTY_VERSION_META)              # 기본 = 판 묶음 밖
        group_key, valid_from = document_version_key(doc.get("title") or "")
        if group_key is None:
            continue
        versions_by_group.setdefault(group_key, []).append((valid_from, doc_id))

    # 2) 판이 2개 이상인 묶음만 남기기
    multi_version_groups:dict = {}
    for group_key, versions in versions_by_group.items():
        if len(versions) >= MIN_GROUP_SIZE:
            multi_version_groups[group_key] = versions

    # 3) 잇기 → 문서 메타 채우기
    valid_to_by_id, supersedes = chain_versions(multi_version_groups)
    superseded_by:dict = {}                                       # 앞 판 id → 새 판 id
    for new_id, old_id in supersedes:
        superseded_by[old_id] = new_id

    for group_key, versions in multi_version_groups.items():
        for valid_from, doc_id in versions:
            meta_by_doc[doc_id] = {"version_group": group_key, "valid_from": valid_from,
                                   "valid_to": valid_to_by_id.get(doc_id),
                                   "superseded_by": superseded_by.get(doc_id)}
    return meta_by_doc


#----------------------------------------------------------------------
# 판 상태 (기준일 기준) — 그래프의 GraphExpand._status 와 같은 규칙
#   => 블록끼리 import 를 못 하므로(설계서 16.7) 같은 규칙을 시험(tests/test_version_filter.py)으로 맞춰 둔다
# -in : valid_from = '2025-04-01', valid_to = None, as_of = '2024-12-31'
# -out: 'current' | 'superseded' | 'future' | 'unknown'
#----------------------------------------------------------------------
def version_status(valid_from, valid_to, as_of:str)->str:
    if not is_iso_date(valid_from):
        return "unknown"                       # 시행일을 모름 → 거르지 않음
    if as_of < valid_from:
        return "future"                        # 기준일엔 아직 시행 전
    if valid_to and as_of > valid_to:
        return "superseded"                    # 기준일엔 이미 다음 판으로 바뀜
    return "current"


#==============================================================
# [bong][2026-12-18] AR-004 US2 앞 판 지도 — 개정 요지를 '바로 앞 판 대비' 로 만들 때 쓴다
#==============================================================
#----------------------------------------------------------------------
# 판마다 바로 앞 판 id => superseded_by(앞 판 → 새 판)를 거꾸로 뒤집은 것
#   => 사슬은 compute_document_versions · chain_versions 가 이미 만들었으므로 새 규칙 없이 뒤집기만 한다
# -in : meta_by_doc = {doc_id: {"version_group", "valid_from", "valid_to", "superseded_by"}} (compute_document_versions 결과 · DB 저장값)
# -out: previous_by_doc:dict = {새 판 id: 바로 앞 판 id} — 첫 판 · 판 묶음 밖 · 시행일 미상 판은 넣지 않는다
#       예) 2판 사슬 d_1 → d_2  => {"d_2": "d_1"}
#           3판 사슬 d_1 → d_2 → d_3  => {"d_2": "d_1", "d_3": "d_2"}
#----------------------------------------------------------------------
def previous_version_map(meta_by_doc:dict)->dict:
    previous_by_doc:dict = {}
    for old_id, meta in meta_by_doc.items():
        if not meta or not meta.get("version_group"):
            continue                                        # 판 묶음 밖 문서
        if not is_iso_date(meta.get("valid_from")):
            continue                                        # 시행일 미상 판은 사슬에 없음 (잇지 않는다)
        new_id = meta.get("superseded_by")
        if not new_id:
            continue                                        # 맨 뒤(현행 · 마지막) 판 — 뒤 판이 없음

        # 새 판도 같은 묶음 · 시행일 있는 판일 때만 (지운 문서 · 묶음이 바뀐 옛 값 방어)
        new_meta = meta_by_doc.get(new_id)
        if not new_meta:
            continue
        is_same_group = new_meta.get("version_group") == meta.get("version_group")
        has_new_date = is_iso_date(new_meta.get("valid_from"))
        if not (is_same_group and has_new_date):
            continue
        previous_by_doc[new_id] = old_id
    return previous_by_doc
#==============================================================
