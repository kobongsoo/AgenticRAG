#----------------------------------------------------------------------
# 판(버전) 필터 규칙 — 질문마다 기준일 · 필터 방식 정하기, 근거 판 표시 글 (AR-003)
# - 기준일 우선순위 (spec FR-008)
#     질문 속 기준일(resolve_as_of) > [retrieve].version_today > [graph].today > 오늘(로컬 날짜)
# - 필터 방식 (spec FR-003)
#     all     : 설정이 all 이거나, 질문이 판 비교("예전과 뭐가 바뀌었어?") → 모든 판 검색
#     as_of   : 질문에 기준일("2020년 기준") → 그 날 유효했던 판만
#     current : 그 밖 → 기준일(version_today …)에 유효한 판만 (판 묶음 밖 · 시행일 미상은 늘 통과)
#     off     : DB 에 판 메타가 아직 없음 (versions --apply · index 전) → 거르지 않음 (빈 결과를 막으려고)
# - 블록이 아니라 조립기 규칙이다 (설계서 16.8 — 경로 · 상한 같은 규칙은 조립기에)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# base_date, base_source = resolve_base_date(retrieve_config={"version_today": ""}, graph_config={}, today="2026-12-16")
# decision = decide_version(question="2020년 기준 육아휴직 대상은?", setting="current",
#                           base_date=base_date, base_source=base_source, ready=True, docs_meta=docs_meta)
# => {"filter": "as_of", "date": "2020-12-31", "source": "question", …}
# version_label({"version_group": "동호회규정", "valid_from": "2025-04-01", "valid_to": None}, "2026-12-01")
# => '2025-04-01 시행 · 현행'
#--------------------------------------------------------------------------------
from datetime import date

from arag_extract.versions import is_iso_date, version_status
from arag_graph import resolve_as_of
from arag_graph.block import STATUS_LABEL      # 판 상태 글 (현행 · 대체된 이전 판 …) — 그래프 근거와 같은 표시

__all__ = ["VERSION_FILTERS", "resolve_base_date", "decide_version", "version_label", "fixed_date_warning"]

VERSION_FILTERS = ["current", "all"]     # [retrieve].version_filter 에 쓸 수 있는 값 (as_of 는 질문마다 정해짐)
# 날짜가 있는 질문에서만 판 비교로 보는 낱말 — "2023년에 받을 때도 30만원 한도가 있었어?" 처럼 그때와 지금을 견주는 말
#   => 평가(onto O015)에서 as_of 로 옛 판만 남기니 새 판의 '30만원 한도' 근거가 사라져 "없었다" 를 못 하고 거절함
#   => 그래프의 판 비교 낱말(HISTORY_WORDS)은 건드리지 않고 판 필터에만 더한다 (날짜 없는 "결혼할 때도 휴가 줘?" 는 그대로 current)
DATED_HISTORY_WORDS = ["때도", "당시에도", "그때도", "시절에도"]


#----------------------------------------------------------------------
# 기준일(질문에 날짜가 없을 때) 정하기 => version_today > graph.today > 오늘
# -in : retrieve_config = [retrieve] 절 dict, graph_config = [graph] 절 dict
# -option : today = 오늘 날짜 'YYYY-MM-DD' (default=None → 로컬 날짜, 시험에서 시계를 바꿔 볼 때 씀)
# -out: (base_date:str, base_source:str) = ('2026-12-01', 'retrieve' | 'graph' | 'today')
#----------------------------------------------------------------------
def resolve_base_date(retrieve_config:dict, graph_config:dict, today:str|None=None):
    version_today = str(retrieve_config.get("version_today") or "").strip()
    graph_today = str(graph_config.get("today") or "").strip()

    #-------------------------------------------------------------------
    if version_today:
        assert is_iso_date(version_today), f'retrieve.version_today is wrong:{version_today}'
        return version_today, "retrieve"
    #-------------------------------------------------------------------
    elif graph_today:
        assert is_iso_date(graph_today), f'graph.today is wrong:{graph_today}'
        return graph_today, "graph"
    #-------------------------------------------------------------------
    else:
        if today is None:
            today = date.today().isoformat()       # 질의 시점 로컬 날짜 (운영 — 날짜가 지나면 새 판이 저절로 현행)
        return today, "today"


#----------------------------------------------------------------------
# 질문 하나의 판 필터 정하기
# -in : question = '배우자 출산 휴가 며칠?'
# -in : setting = [retrieve].version_filter ('current' | 'all')
# -in : base_date, base_source = resolve_base_date 결과
# -in : ready = DB 에 판 메타 · 검색 인덱스 판 필드가 다 있는지
# -option : docs_meta = {doc_id: {"version_group","valid_from","valid_to","superseded_by","chunks"}} — 걸러질 문서 세기용
# -out: decision:dict = {
#         "filter": 'current' | 'as_of' | 'all' | 'off',
#         "date": 검색에 넘길 기준일 (all · off 면 None),
#         "label_date": 근거 판 상태를 볼 날짜 (질문 기준일 또는 기본 기준일),
#         "source": 'question' | 'retrieve' | 'graph' | 'today',
#         "base_date": 질문에 날짜가 없을 때의 기준일,
#         "excluded_docs": 걸러지는 문서 id (정렬), "excluded_chunks": 그 청크 수 }
#----------------------------------------------------------------------
def decide_version(question:str, setting:str, base_date:str, base_source:str, ready:bool,
                   docs_meta:dict|None=None)->dict:
    assert setting in VERSION_FILTERS, f'retrieve.version_filter is wrong:{setting}'
    if docs_meta is None:
        docs_meta = {}

    # 1) 질문 속 기준일 · 판 비교 신호 (그래프와 같은 규칙)
    as_of, want_history = resolve_as_of(question=question, today=base_date)
    has_question_date = as_of != base_date

    # 1-1) 날짜 + '때도' 류 → 그때와 지금 비교 (판 비교로)
    if has_question_date and not want_history:
        for word in DATED_HISTORY_WORDS:
            if word in (question or ""):
                want_history = True
                break
    label_date = as_of
    source = base_source
    if has_question_date:
        source = "question"

    # 2) 방식 정하기
    #-------------------------------------------------------------------
    if setting == "all":
        filter_name = "all"                # 기능 끔 (FR-007)
    #-------------------------------------------------------------------
    elif want_history:
        filter_name = "all"                # 판 비교 질문 → 두 판 모두
    #-------------------------------------------------------------------
    elif not ready:
        filter_name = "off"                # 판 메타가 없는 DB → 거르면 다 빠지므로 끔
    #-------------------------------------------------------------------
    elif has_question_date:
        filter_name = "as_of"
    #-------------------------------------------------------------------
    else:
        filter_name = "current"

    filter_date = None
    if filter_name in ["current", "as_of"]:
        filter_date = as_of

    # 3) 걸러지는 문서 (기록 · 재현성 확인용 — 날짜만으로 정해지므로 같은 기준일이면 늘 같다)
    excluded_docs:list = []
    excluded_chunks = 0
    if filter_date is not None:
        for doc_id in sorted(docs_meta):
            meta = docs_meta[doc_id]
            status = version_status(meta.get("valid_from"), meta.get("valid_to"), filter_date)
            if status in ["superseded", "future"]:
                excluded_docs.append(doc_id)
                excluded_chunks += int(meta.get("chunks") or 0)

    return {"filter": filter_name, "date": filter_date, "label_date": label_date, "source": source,
            "base_date": base_date, "excluded_docs": excluded_docs, "excluded_chunks": excluded_chunks}


#----------------------------------------------------------------------
# 근거 판 표시 글 => 판 묶음(판 2개 이상) 문서만. 묶음 밖 문서는 '' (근거 줄을 바꾸지 않음)
# -in : meta = {"version_group", "valid_from", "valid_to"}, label_date = '2026-12-01'
# -out: label:str = '2025-04-01 시행 · 현행' | '2011-06-01 시행 · 대체된 이전 판' | ''
#----------------------------------------------------------------------
def version_label(meta:dict|None, label_date:str)->str:
    if not meta or not meta.get("version_group"):
        return ""
    status = version_status(meta.get("valid_from"), meta.get("valid_to"), label_date)
    valid_from = meta.get("valid_from") or "?"
    return f'{valid_from} 시행 · {STATUS_LABEL[status]}'


#----------------------------------------------------------------------
# 운영 설정에 고정 기준일이 남아 있으면 경고 글 (spec 위험: 새 판이 영영 현행이 안 됨)
# -in : config_path = 읽은 설정 파일 경로, retrieve_config = [retrieve] 절
# -option : default_name = 운영 설정 파일 이름 (default='config.toml')
# -out: warning:str = '' (괜찮음) 또는 경고 글
#----------------------------------------------------------------------
def fixed_date_warning(config_path:str, retrieve_config:dict, default_name:str="config.toml")->str:
    version_today = str(retrieve_config.get("version_today") or "").strip()
    is_default_config = str(config_path or "").replace("\\", "/").split("/")[-1] == default_name
    if version_today and is_default_config:
        return (f'[warn]운영 설정({default_name})에 [retrieve].version_today = "{version_today}" 고정 — '
                f'날짜가 지나도 새 판이 현행이 되지 않습니다 (평가 전용이면 평가 설정 파일 · --override 로 옮기세요)')
    return ""
