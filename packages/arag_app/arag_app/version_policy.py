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

from arag_core import Evidence                 # [bong][2026-12-18] AR-004 US3 개정 요지 근거
from arag_extract.versions import is_iso_date, version_status
from arag_graph import resolve_as_of
from arag_graph.block import STATUS_LABEL      # 판 상태 글 (현행 · 대체된 이전 판 …) — 그래프 근거와 같은 표시

__all__ = ["VERSION_FILTERS", "resolve_base_date", "decide_version", "version_label", "fixed_date_warning",
           "CONFLICT_POLICIES", "conflict_version_note",   # [bong][2026-12-17] AR-004 판 간 상충 시점 안내
           "revision_line", "revision_evidence", "REVISION_TITLE"]   # [bong][2026-12-18] AR-004 US2 · US3 개정 요지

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


#==============================================================
# [bong][2026-12-17] AR-004 US1 판끼리 상충할 때 시점으로 설명하기 (LLM 호출 없음)
# - 상충(J5) 두 사실의 근거 문서가 같은 판 묶음(version_group)의 다른 판이면
#   "어느 판이 언제부터 유효한지" 를 한 줄로 만든다 → Conflict.version_note → Generate [상충] 줄
# - 판 묶기 · 상태는 AR-003 규칙(version_status · STATUS_LABEL) 그대로, 새 날짜 규칙 없음
#==============================================================
CONFLICT_POLICIES = ["current_first", "ask"]   # [versions].conflict_policy — 현행 판 기준으로 답 | 지금처럼 확인 필요 안내


#----------------------------------------------------------------------
# 사실 하나를 대표하는 판 메타 고르기 => 사실의 근거(eids) 문서 중 판 묶음 문서만, 가장 최근 시행 판
# -in : fact = Fact (eids 가 근거 번호 목록)
# -in : doc_id_by_eid = {"E1": "d_1", …} (이번 답의 근거 목록에서 만든 것)
# -in : version_docs = {doc_id: {"version_group","valid_from","valid_to",…}} (Pipeline.version_docs)
# -out: (doc_id:str|None, meta:dict|None) — 판 묶음 근거가 없으면 (None, None)
#       => 근거 여러 개의 판이 섞이면 가장 최근 시행 판이 대표 (spec Edge Case — 섞임은 안내하지 않음)
#       => 시행일 미상 판은 시행일 있는 판보다 뒤로 (대표로 고르지 않음, 그것뿐이면 그것)
#----------------------------------------------------------------------
def _representative_version(fact, doc_id_by_eid:dict, version_docs:dict):
    best_doc_id = None
    best_meta = None
    best_key = None
    for eid in fact.eids:
        doc_id = doc_id_by_eid.get(eid)
        if doc_id is None:
            continue                                   # 근거 목록에 없는 번호 (있을 수 없지만 안전하게)
        meta = version_docs.get(doc_id)
        if not meta or not meta.get("version_group"):
            continue                                   # 판 묶음 밖 문서 · 그래프 · OKF 근거 → 판 안내 대상 아님

        # 비교 열쇠 — (시행일 있는지, 시행일) : 시행일 있는 판이 미상 판보다 앞, 그 안에서는 늦은 시행일이 앞
        valid_from = meta.get("valid_from")
        has_date = is_iso_date(valid_from)
        date_text = ""
        if has_date:
            date_text = valid_from
        sort_key = (has_date, date_text)

        if best_key is None or sort_key > best_key:
            best_doc_id = doc_id
            best_meta = meta
            best_key = sort_key
    return best_doc_id, best_meta


#----------------------------------------------------------------------
# 판 한쪽 글 => '2011-06-01 시행 · 대체된 이전 판(~2025-03-31)' · '2025-04-01 시행 · 현행' · '2027-01-01 시행 예정' · '시행일 미상'
# -in : meta = {"valid_from","valid_to"}, label_date = 판 상태를 볼 날짜
# -option : from_question = True 면 질문 기준일로 본 상태 → 현행을 '그 당시 현행(기준일 …)' 으로 (default=False)
# -out: text:str
#----------------------------------------------------------------------
def _version_side_text(meta:dict, label_date:str, from_question:bool=False)->str:
    valid_from = meta.get("valid_from")
    valid_to = meta.get("valid_to")
    status = version_status(valid_from, valid_to, label_date)

    #-------------------------------------------------------------------
    if status == "unknown":
        return STATUS_LABEL["unknown"]                                  # '시행일 미상' — 현행으로 단정하지 않음
    #-------------------------------------------------------------------
    elif status == "future":
        return f'{valid_from} 시행 예정'                                # 기준일엔 아직 시행 전
    #-------------------------------------------------------------------
    elif status == "superseded":
        if valid_to:
            return f'{valid_from} 시행 · {STATUS_LABEL["superseded"]}(~{valid_to})'   # 언제까지 유효했는지
        return f'{valid_from} 시행 · {STATUS_LABEL["superseded"]}'
    #-------------------------------------------------------------------
    else:
        if from_question:
            return f'{valid_from} 시행 · 그 당시 현행(기준일 {label_date})'   # 질문 기준일에 유효했던 판
        return f'{valid_from} 시행 · {STATUS_LABEL["current"]}'


#----------------------------------------------------------------------
# 상충 하나의 판 시점 안내 글 (spec FR-001 · FR-002 · FR-004)
# -in : conflict = Conflict (a · b = 사실 id)
# -in : facts = Aggregate 가 낸 사실 목록 (fid → eids)
# -in : evidence = 이번 답의 근거 목록 (eid → doc_id)
# -in : version_docs = {doc_id: 판 메타} (Pipeline.version_docs)
# -in : label_date = 판 상태를 볼 날짜 (decide_version 의 label_date — 질문 기준일 > version_today > graph.today > 오늘)
# -option : from_question = 질문에 기준일이 있었는지 (decision["source"] == 'question') (default=False)
# -option : with_summary = [bong][2026-12-18] AR-004 US2 새 판(시행일이 늦은 쪽)의 개정 요지 한 줄도 붙임
#           ([versions].summary_in_conflict, 요지가 있을 때만) (default=False → US1 과 같은 글)
# -out: note:str = '2011-06-01 시행 · 대체된 이전 판(~2025-03-31) ↔ 2025-04-01 시행 · 현행'
#                  (with_summary 면 끝에 ' / 개정: 제5조 지원금 월 3만원 → 5만원')
#       => 판 묶음이 다르거나 · 판 묶음 밖이거나 · 판 메타가 없거나 · 같은 판이면 '' (기존 동작 그대로)
#----------------------------------------------------------------------
def conflict_version_note(conflict, facts:list, evidence:list, version_docs:dict, label_date:str,
                          from_question:bool=False, with_summary:bool=False)->str:
    assert label_date, f'label_date is empty'
    if not version_docs:
        return ""                                      # 판 메타가 없는 DB → 안내 없음

    # 1) 사실 id → 사실, 근거 번호 → 문서 id
    fact_by_fid:dict = {}
    for fact in facts:
        fact_by_fid[fact.fid] = fact
    doc_id_by_eid:dict = {}
    for item in evidence:
        doc_id_by_eid[item.eid] = item.doc_id

    fact_a = fact_by_fid.get(conflict.a)
    fact_b = fact_by_fid.get(conflict.b)
    if fact_a is None or fact_b is None:
        return ""

    # 2) 두 사실 각각의 대표 판
    doc_a, meta_a = _representative_version(fact=fact_a, doc_id_by_eid=doc_id_by_eid, version_docs=version_docs)
    doc_b, meta_b = _representative_version(fact=fact_b, doc_id_by_eid=doc_id_by_eid, version_docs=version_docs)

    # 3) 같은 판 묶음의 서로 다른 판일 때만 (FR-004)
    has_both = meta_a is not None and meta_b is not None
    if not has_both:
        return ""
    is_same_group = meta_a.get("version_group") == meta_b.get("version_group")
    is_other_version = doc_a != doc_b
    if not (is_same_group and is_other_version):
        return ""

    # 4) 두 판 글 이어 붙이기 (상충 글 'a ↔ b' 와 같은 순서)
    side_a = _version_side_text(meta=meta_a, label_date=label_date, from_question=from_question)
    side_b = _version_side_text(meta=meta_b, label_date=label_date, from_question=from_question)
    note = f'{side_a} ↔ {side_b}'

    # 5) [bong][2026-12-18] AR-004 US2 새 판의 개정 요지 한 줄 (FR-008)
    if with_summary:
        newer_doc_id = _newer_doc(doc_a=doc_a, meta_a=meta_a, doc_b=doc_b, meta_b=meta_b)
        summary_text = revision_line(doc_id=newer_doc_id, version_docs=version_docs)
        if summary_text:
            note = f'{note} / 개정: {summary_text}'
    return note
#==============================================================


#==============================================================
# [bong][2026-12-18] AR-004 US2 · US3 개정 요지 쓰기 (요지는 versions --summarize --apply 가 documents 에 저장)
# - 질의 시점에는 메모리(version_docs)만 본다 — LLM · DB 호출 없음 (SC-006)
#==============================================================
REVISION_TITLE = "[개정 요지]"      # 개정 요지 근거의 문서 제목 머리 (Generate 근거 줄 · 다시 생성 때 중복 막기)
MAX_REVISION_LINE_CHARS = 160       # 상충 안내에 붙일 요지 한 줄 최대 글자 수


#----------------------------------------------------------------------
# 두 판 중 새 판(시행일이 늦은 쪽) id => 시행일 미상 판은 새 판으로 보지 않는다
#----------------------------------------------------------------------
def _newer_doc(doc_a:str, meta_a:dict, doc_b:str, meta_b:dict)->str|None:
    date_a = meta_a.get("valid_from")
    date_b = meta_b.get("valid_from")
    has_a = is_iso_date(date_a)
    has_b = is_iso_date(date_b)
    #-------------------------------------------------------------------
    if has_a and has_b:
        if date_a >= date_b:
            return doc_a
        return doc_b
    #-------------------------------------------------------------------
    elif has_a:
        return doc_a
    #-------------------------------------------------------------------
    elif has_b:
        return doc_b
    #-------------------------------------------------------------------
    else:
        return None


#----------------------------------------------------------------------
# 판 하나의 저장된 개정 요지가 지금 사슬과 맞는지 => 요지의 앞 판(prev_id)이 지금도 이 판의 바로 앞 판이어야 한다
#   => 새 판이 끼어들거나 앞 판이 지워진 뒤 versions --summarize 를 안 돌렸으면 '오래됨' → 쓰지 않음 (spec Edge Case)
# -in : doc_id = 새 판 id, version_docs = {doc_id: 판 메타 (+ revision_summary)}
# -out: summary:dict|None = 쓸 수 있는 요지 (없거나 오래되면 None)
#----------------------------------------------------------------------
def _fresh_revision(doc_id:str|None, version_docs:dict)->dict|None:
    if not doc_id:
        return None
    meta = version_docs.get(doc_id) or {}
    summary = meta.get("revision_summary")
    if not summary or not summary.get("summary"):
        return None
    prev_meta = version_docs.get(summary.get("prev_id")) or {}
    is_linked = prev_meta.get("superseded_by") == doc_id         # 앞 판이 지금도 이 판으로 대체되는지
    if not is_linked:
        return None
    return summary


#----------------------------------------------------------------------
# 상충 안내에 붙일 요지 한 줄 => '제5조 지원금 월 3만원 → 5만원' (길면 자름)
# -in : doc_id = 새 판 id, version_docs = 판 메타
# -out: text:str = 요지 한 줄 ('' = 요지 없음 · 오래됨 · 본문 변경 없음)
#----------------------------------------------------------------------
def revision_line(doc_id:str|None, version_docs:dict)->str:
    summary = _fresh_revision(doc_id=doc_id, version_docs=version_docs)
    if summary is None:
        return ""
    if summary.get("summary_source") == "none":
        return ""                                    # '본문 변경 없음' 은 상충 설명이 되지 못함
    text = str(summary["summary"]).strip()
    if len(text) > MAX_REVISION_LINE_CHARS:
        text = text[:MAX_REVISION_LINE_CHARS].rstrip() + "…"
    return text


#----------------------------------------------------------------------
# 개정 요지 근거 글 => '[개정 요지] 2025-04-01 판(이전 2011-06-01 판 대비) 제5조 … · 변경: 제5조(지원금) · 부칙 시행일 2025-04-01'
#----------------------------------------------------------------------
def _revision_text(meta:dict, summary:dict)->str:
    valid_from = meta.get("valid_from") or "?"
    prev_valid_from = summary.get("prev_valid_from") or "?"
    parts:list = [f'{REVISION_TITLE} {valid_from} 판(이전 {prev_valid_from} 판 대비) {summary["summary"]}']
    if summary.get("summary_source") == "llm":
        # LLM 요약이면 조 목록을 따로 덧붙임 (조 목록 요지면 요약 글이 곧 조 목록이라 겹침)
        if summary.get("changed"):
            parts.append("변경: " + ", ".join(summary["changed"]))
        if summary.get("added"):
            parts.append("신설: " + ", ".join(summary["added"]))
        if summary.get("removed"):
            parts.append("삭제: " + ", ".join(summary["removed"]))
    if summary.get("addendum_date") and summary.get("addendum_source") == "addendum":
        parts.append(f'부칙 시행일 {summary["addendum_date"]}')
    return " · ".join(parts)


#----------------------------------------------------------------------
# 다음 근거 번호 => 'E1' … 'E7' 이 있으면 'E8'
#----------------------------------------------------------------------
def _next_eid(evidence:list)->str:
    max_no = 0
    for item in evidence:
        eid_text = str(item.eid)
        if eid_text.startswith("E") and eid_text[1:].isdigit():
            max_no = max(max_no, int(eid_text[1:]))
    return f'E{max_no + 1}'


#----------------------------------------------------------------------
# 판 비교 질문의 개정 요지 근거 1개 (spec US3 · FR-009)
#   1) 근거 순서대로 훑어 처음 만나는 판 묶음 (가장 관련 높은 규정)
#   2) 그 묶음에서 기준일(label_date)에 현행인 판 — 없으면 시행일이 가장 늦은 판
#   3) 그 판에 쓸 수 있는 요지가 있으면 Evidence 1개 (판 표시 포함), 없으면 None (지금과 같은 경로, 오류 없음)
# -in : evidence = 이번 답의 근거 목록
# -in : version_docs = {doc_id: 판 메타 (+ revision_summary)}
# -in : decision = 이 질문의 판 결정 (label_date 를 씀)
# -option : doc_titles = {doc_id: 문서 제목} (근거에 없는 판의 제목) (default=None)
# -out: item:Evidence|None
#----------------------------------------------------------------------
def revision_evidence(evidence:list, version_docs:dict, decision:dict|None,
                      doc_titles:dict|None=None)->Evidence|None:
    if decision is None or not decision.get("label_date") or not version_docs:
        return None
    label_date = decision["label_date"]
    if doc_titles is None:
        doc_titles = {}

    # 0) 이미 넣었으면 다시 넣지 않음 (Verify 뒤 다시 생성)
    title_by_doc:dict = dict(doc_titles)
    for item in evidence:
        if str(item.doc_title).startswith(REVISION_TITLE):
            return None
        title_by_doc.setdefault(item.doc_id, item.doc_title)

    # 1) 근거 순서대로 처음 만나는 판 묶음
    group_key = None
    for item in evidence:
        meta = version_docs.get(item.doc_id) or {}
        if meta.get("version_group"):
            group_key = meta["version_group"]
            break
    if group_key is None:
        return None

    # 2) 그 묶음에서 기준일 현행 판 (없으면 가장 늦은 시행 판)
    current_doc_id = None
    latest_doc_id = None
    latest_date = ""
    for doc_id in sorted(version_docs):
        meta = version_docs[doc_id] or {}
        if meta.get("version_group") != group_key:
            continue
        valid_from = meta.get("valid_from")
        if not is_iso_date(valid_from):
            continue
        if version_status(valid_from, meta.get("valid_to"), label_date) == "current":
            current_doc_id = doc_id
        if valid_from > latest_date:
            latest_date = valid_from
            latest_doc_id = doc_id
    target_doc_id = current_doc_id
    if target_doc_id is None:
        target_doc_id = latest_doc_id

    # 3) 요지 → 근거
    summary = _fresh_revision(doc_id=target_doc_id, version_docs=version_docs)
    if summary is None:
        return None
    meta = version_docs[target_doc_id]
    text = _revision_text(meta=meta, summary=summary)
    doc_title = f'{REVISION_TITLE} {title_by_doc.get(target_doc_id) or group_key}'
    return Evidence(eid=_next_eid(evidence), doc_id=target_doc_id, doc_title=doc_title, text=text,
                    text_format="text", tokens=max(1, len(text) // 2),     # 토큰 수는 대략 (한국어 글자 2개 ≈ 1토큰)
                    version=version_label(meta=meta, label_date=label_date))
#==============================================================

