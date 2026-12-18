#----------------------------------------------------------------------
# 규정 판별 '개정 요지' 만들기 (AR-004 US2)
# - 무엇
#   1) 조문 나누기   : 본문을 '제n조(…)' · '제n조의m' 경계로 자르고, '부 칙' 뒤는 부칙으로 따로 모음
#   2) 조문 차이     : 바로 앞 판과 조 번호로 짝지어 추가 · 삭제 · 변경 조 (공백만 다른 조는 변경 아님) — 결정적
#   3) 부칙 시행일   : 마지막 부칙의 '이 규정은 2025년 4월 1일부터 시행한다' → '2025-04-01' (없으면 판 valid_from)
#   4) 요약 한 줄    : 변경 조 본문 쌍만 LLM 에 넣어 한 줄 요약 → 요약 속 숫자가 두 판 본문에 없으면 버리고 조 목록만
#   5) 캐시 판단     : 두 판 본문 해시 · 앞 판 id 가 저장값과 같으면 다시 만들지 않음 (재실행 LLM 0회, SC-005)
# - 바뀐 조 목록은 틀리면 안 되는 사실이라 규칙으로, 자연어 요약만 LLM 으로 (plan R3)
# - LLM 은 이 모듈이 만들지 않는다 => 부르는 쪽(versions 명령)이 llm 객체를 넘긴다 (시험은 가짜 LLM)
#   => versions.py(색인기 · kgbuild 공용)가 LLM 의존을 갖지 않게 따로 모듈로 뺌 (plan Complexity Tracking)
# - 출처 : specs/AR-004-revision-summary/spec.md · plan.md (R3 · R4 · R5 · data-model)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_extract.revisions import split_articles, diff_articles, addendum_date, build_revision_summary
# prev_parts = split_articles(prev_text)      # {"articles": [{"key","title","body","order"}, …], "addenda": ["…"]}
# cur_parts = split_articles(cur_text)
# diff = diff_articles(prev_parts["articles"], cur_parts["articles"])
# => {"added": ["제7조의2(온라인 동호회)"], "removed": [], "changed": ["제5조(지원금)"], "pairs": [...]}
# date_text, date_source = addendum_date(cur_parts["addenda"], fallback="2025-04-01")   # ('2025-04-01', 'addendum')
# record = await build_revision_summary(llm=llm, prev_id="d_1", prev_valid_from="2011-06-01",
#                                       prev_text=prev_text, cur_text=cur_text, cur_valid_from="2025-04-01")
#--------------------------------------------------------------------------------
import difflib
import hashlib
import re
from datetime import datetime, timezone

__all__ = ["REVISION_VERSION", "split_articles", "diff_articles", "addendum_date", "text_sha256",
           "article_list_text", "numbers_supported", "summarize_revision", "build_revision_summary",
           "revision_is_fresh"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
REVISION_VERSION = "rev/0"          # 개정 요지 형식 판 — 형식이 바뀌면 올려서 옛 요지를 '오래됨' 으로 만든다

# 조문 제목 줄 — 줄 맨 앞의 '제5조(지원금)' · '제 7 조의 2 (온라인 동호회)' · '**제3조** 목적'
#   => 앞의 MD 기호(#, *, -, 공백)는 건너뜀, 조 번호 뒤에는 공백 · 괄호 · 줄 끝만 (본문 첫머리 '제5조에 따라 …' 는 제목 아님)
ARTICLE_PATTERN = re.compile(r"^[\s#*>\-]*제\s*(\d+)\s*조(?:\s*의\s*(\d+))?(?=[\s(（【*]|$)(.*)$")
# 부칙 제목 줄 — '부칙' · '부 칙' · '## 부칙 (2025.4.1)'
ADDENDUM_PATTERN = re.compile(r"^[\s#*>\-]*부\s*칙(?=[\s(（<*]|$)")
# 부칙 시행일 — '이 규정은 2025년 4월 1일부터 시행한다' · '2025. 4. 1.부터 시행' · '2025-04-01부터'
ADDENDUM_DATE_PATTERNS = [
    re.compile(r"(\d{4})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일\s*부터"),
    re.compile(r"(\d{4})\s*[.\-]\s*(\d{1,2})\s*[.\-]\s*(\d{1,2})\s*\.?\s*부터"),
]
NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)*")   # 요약 속 숫자 ('5', '30,000', '1.5')
WHITESPACE_PATTERN = re.compile(r"\s+")           # 공백만 다른 조는 변경이 아님 (비교 전에 지움)

DEFAULT_MAX_ARTICLES = 12           # 바뀐 조(추가+삭제+변경)가 이보다 많으면 LLM 없이 '전면 개정' 으로 요약 ([versions].summary_max_articles)
MAX_BODY_CHARS = 600                # LLM 입력에 넣을 조 본문 한 쪽 최대 글자 수 (긴 조는 바뀐 줄 위주로 자름)
BULK_SHOWN_TITLES = 5               # [bong][2026-12-18] '전면 개정' 요지에 보일 신설 조 제목 수
MAX_SUMMARY_CHARS = 200             # 요약 한 줄 최대 글자 수 (넘으면 자름)
SUMMARY_MAX_TOKENS = 300            # 요약 LLM 출력 토큰 상한
NO_CHANGE_SUMMARY = "본문 변경 없음(조문 차이 0)"   # 앞 판과 조문이 같을 때 (LLM 호출 없음 — spec Edge Case)

SUMMARY_PROMPT = """다음은 같은 회사 규정의 이전 판과 새 판에서 바뀐 조문이다.
바뀐 내용을 한국어 한 문장(200자 이내)으로 요약하라.
- 조 번호와 바뀐 값(금액 · 일수 · 대상)을 그대로 적어라. 예) 제5조 지원금 월 3만원 → 5만원, 제7조의2 온라인 동호회 조항 신설
- 아래 글에 없는 숫자나 내용을 지어내지 마라.
- 요약 문장만 써라(머리말 · 따옴표 · 목록 기호 없이).

{body}
"""


#----------------------------------------------------------------------
# 조 번호 정렬 열쇠 => '제7조의2' → (7, 2), '제5조' → (5, 0)
#----------------------------------------------------------------------
def _article_order(main_no:str, sub_no:str|None)->tuple:
    sub_value = 0
    if sub_no:
        sub_value = int(sub_no)
    return (int(main_no), sub_value)


#----------------------------------------------------------------------
# 조 번호 글 => (5, 0) → '제5조', (7, 2) → '제7조의2'
#----------------------------------------------------------------------
def _article_key(order:tuple)->str:
    main_no, sub_no = order
    if sub_no == 0:
        return f'제{main_no}조'
    return f'제{main_no}조의{sub_no}'


#----------------------------------------------------------------------
# 조 제목 글 => '제5조' + ' (지원금) 회원에게 …' → '제5조(지원금)'
#   => 괄호 제목이 있으면 붙이고, 없으면 조 번호만 (본문 첫 문장을 제목으로 쓰지 않음)
#----------------------------------------------------------------------
def _article_title(key:str, rest:str)->str:
    clean_rest = rest.strip().strip("*").strip()           # '**제5조**(지원금)' 처럼 굵게 표시가 남은 경우
    title_match = re.match(r"^[(（【]\s*([^)）】]{1,40})\s*[)）】]", clean_rest)
    if title_match is None:
        return key
    return f'{key}({title_match.group(1).strip()})'


#==============================================================
# [bong][2026-12-18] AR-004 실제 회사 규정 형식 3가지 (T030 문항을 만들며 원문을 보니 '제n조' 는 취업규칙뿐)
#   1) 조문     : '## 제19조 (육아휴직)'                        — 취업규칙
#   2) 번호 제목 : '# 13. 동호회 지원금 지급' (MD 제목 + 번호)     — 동호회규정 등
#   3) 구분 없음 : '- 목적' 글머리만 있는 짧은 문서                — 프로젝트 교통비 지원 등 → 본문 통째로 한 단위
#   => 1) 이 있으면 1), 없으면 2), 그것도 없으면 짧은 문서만 3). 긴 문서인데 구분이 없으면 '조문 구분 실패'
#==============================================================
# 번호 제목 줄 — MD 제목 기호(#) 뒤 '13. 동호회 지원금 지급' · '3 용어의 정의' ('13.2 …' 같은 본문 줄은 # 가 없어 제외)
HEADING_PATTERN = re.compile(r"^\s*#{1,6}\s*(\d+)\s*\.?\s+(\S.*)$")
WHOLE_TEXT_MAX_CHARS = 8000         # 구분 없는 문서를 본문 통째로 비교할 최대 글자 수 (넘으면 조문 구분 실패)
WHOLE_KEY = "본문"                  # 구분 없는 문서의 단위 이름
SPLIT_MODES = ["articles", "headings", "whole", "none"]   # 나눈 방식 (기록 · 출력용)


#----------------------------------------------------------------------
# 시행일 줄인지 => '이 규정은 2025년 4월 1일부터 개정 시행한다' · '본 규정은 2016년 4월 1일부터 적용한다'
#   => 번호 제목 · 구분 없는 문서에서는 부칙 제목이 없어 시행일 줄이 본문에 섞인다 → 비교에서 빼고 부칙으로 모은다
#      (판마다 시행일 줄은 늘 달라서, 빼지 않으면 내용이 같아도 '변경' 이 된다)
#----------------------------------------------------------------------
def _is_effective_date_line(line:str)->bool:
    has_word = "시행" in line or "적용" in line
    if not has_word:
        return False
    for pattern in ADDENDUM_DATE_PATTERNS:
        if pattern.search(line):
            return True
    return False


#----------------------------------------------------------------------
# 제목 줄 → (순서 열쇠, 단위 이름, 제목) — 나누기 방식마다
# -in : mode = 'articles' | 'headings', line = 한 줄
# -out: (order:tuple, key:str, title:str) | None (제목 줄이 아님)
#----------------------------------------------------------------------
def _match_unit_heading(mode:str, line:str):
    #-------------------------------------------------------------------
    if mode == "articles":
        article_match = ARTICLE_PATTERN.match(line)
        if article_match is None:
            return None
        order = _article_order(main_no=article_match.group(1), sub_no=article_match.group(2))
        key = _article_key(order)
        return order, key, _article_title(key=key, rest=article_match.group(3))
    #-------------------------------------------------------------------
    else:
        heading_match = HEADING_PATTERN.match(line)
        if heading_match is None:
            return None
        number = int(heading_match.group(1))
        heading_text = heading_match.group(2).strip().strip("*").strip()
        key = f'{number}.'
        return (number, 0), key, f'{key} {heading_text}'


#----------------------------------------------------------------------
# 한 방식으로 나누기 (안쪽 함수 split_articles 가 부름)
#   1) 줄마다 부칙 제목인지 → 부칙 모드 (이후 '제1조(시행일)' 같은 줄도 부칙 안에 둔다 — 본칙 제1조와 섞이지 않게)
#   2) 본칙에서 단위 제목 줄이면 새 단위 시작
#   3) 첫 단위 앞의 글(제목 · 목적 설명 · 목차)은 버린다 (비교 대상 아님)
#   4) 같은 번호가 또 나오면(목차 줄 + 본문) 본문이 긴 쪽을 남긴다
#   5) move_date_lines 면 본칙의 시행일 줄을 부칙(addenda)으로 옮긴다
# -in : text, mode = 'articles' | 'headings', move_date_lines = 시행일 줄 옮기기
# -out: (articles:list (번호 순), addenda:list)
#----------------------------------------------------------------------
def _split_units(text:str, mode:str, move_date_lines:bool)->tuple:
    articles_by_order:dict = {}         # (5, 0) → 단위 dict
    addenda:list = []                   # 부칙 글 목록
    date_lines:list = []                # 본칙에서 옮긴 시행일 줄
    current_article = None              # 지금 모으는 단위 (본칙)
    current_lines:list = []             # 지금 모으는 단위 · 부칙의 줄
    in_addendum = False                 # 부칙 안인지

    #----------------------------------------------------------------------
    # 모으던 단위 · 부칙 하나를 마감 (안쪽 함수 — 위 변수들을 같이 쓴다)
    #----------------------------------------------------------------------
    def close_current():
        body = "\n".join(current_lines).strip()
        #-------------------------------------------------------------------
        if in_addendum:
            addenda.append(body)
        #-------------------------------------------------------------------
        elif current_article is not None:
            current_article["body"] = body
            order = current_article["order"]
            stored = articles_by_order.get(order)
            # 같은 번호가 또 나옴(목차 줄 · 본문) → 본문이 긴 쪽만 남긴다
            if stored is None or len(body) > len(stored["body"]):
                articles_by_order[order] = current_article

    for line in (text or "").splitlines():
        # 1) 부칙 제목 줄 → 앞의 것을 마감하고 부칙 모드
        if ADDENDUM_PATTERN.match(line):
            close_current()
            in_addendum = True
            current_article = None
            current_lines = [line.strip()]
            continue

        # 2) 본칙의 단위 제목 줄 → 새 단위
        heading = None
        if not in_addendum:
            heading = _match_unit_heading(mode=mode, line=line)
        if heading is not None:
            close_current()
            order, key, title = heading
            current_article = {"key": key, "title": title, "body": "", "order": order}
            current_lines = [line.strip()]
            continue

        # 3) 본칙의 시행일 줄 → 부칙으로 (번호 제목 방식만)
        if move_date_lines and not in_addendum and _is_effective_date_line(line):
            date_lines.append(line.strip())
            continue

        # 4) 그 밖의 줄 → 지금 모으는 단위 · 부칙에 (첫 단위 앞의 글은 버림)
        if in_addendum or current_article is not None:
            current_lines.append(line)

    close_current()                     # 마지막 단위 · 부칙 마감
    if len(date_lines) > 0:
        addenda.append("\n".join(date_lines))                 # 본칙에서 모은 시행일 줄 (가장 뒤 — 문서 끝의 개정 시행일이 마지막)

    sorted_orders = sorted(articles_by_order)                  # 번호 순
    articles:list = []
    for order in sorted_orders:
        articles.append(articles_by_order[order])
    return articles, addenda


#----------------------------------------------------------------------
# 구분 없는 짧은 문서 → 본문 통째로 한 단위 (시행일 줄은 부칙으로)
# -out: (articles:list, addenda:list) — 너무 길거나 비었으면 ([], 시행일 줄)
#----------------------------------------------------------------------
def _whole_unit(text:str)->tuple:
    body_lines:list = []
    date_lines:list = []
    for line in (text or "").splitlines():
        if _is_effective_date_line(line):
            date_lines.append(line.strip())
        else:
            body_lines.append(line)
    body = "\n".join(body_lines).strip()
    addenda:list = []
    if len(date_lines) > 0:
        addenda.append("\n".join(date_lines))
    is_usable = 0 < len(body) <= WHOLE_TEXT_MAX_CHARS
    if not is_usable:
        return [], addenda
    unit = {"key": WHOLE_KEY, "title": f'{WHOLE_KEY}(조문 구분 없음)', "body": body, "order": (0, 0)}
    return [unit], addenda


#----------------------------------------------------------------------
# 본문을 조문(단위) · 부칙으로 나누기 (plan R4 + [bong][2026-12-18] 번호 제목 · 구분 없는 문서)
#   1) '제n조' 조문으로 → 있으면 끝 (mode='articles')
#   2) 없으면 MD 번호 제목('# 13. …')으로 (mode='headings', 시행일 줄은 부칙으로)
#   3) 그것도 없으면 짧은 문서(8,000자 이하)는 본문 통째로 (mode='whole')
#   4) 아니면 조문 구분 실패 (mode='none', articles=[] — 요지를 만들지 않는다, plan 위험 대책)
# -in : text = 문서 본문 (청크를 이어 붙인 글)
# -out: parts:dict = {"articles": [{"key": "제5조", "title": "제5조(지원금)", "body": "…", "order": (5, 0)}, …] (번호 순),
#                     "addenda": ["부칙 글", …] (나온 순서 — 마지막이 가장 최근 개정의 부칙),
#                     "mode": 'articles' | 'headings' | 'whole' | 'none'}
#----------------------------------------------------------------------
def split_articles(text:str)->dict:
    # 1) 조문
    articles, addenda = _split_units(text=text, mode="articles", move_date_lines=False)
    if len(articles) > 0:
        return {"articles": articles, "addenda": addenda, "mode": "articles"}

    # 2) 번호 제목
    articles, addenda = _split_units(text=text, mode="headings", move_date_lines=True)
    if len(articles) > 0:
        return {"articles": articles, "addenda": addenda, "mode": "headings"}

    # 3) 구분 없는 짧은 문서
    articles, addenda = _whole_unit(text=text)
    if len(articles) > 0:
        return {"articles": articles, "addenda": addenda, "mode": "whole"}

    # 4) 실패
    return {"articles": [], "addenda": addenda, "mode": "none"}
#==============================================================


#----------------------------------------------------------------------
# 비교용 본문 => 공백(줄바꿈 · 띄어쓰기 · 탭)을 모두 지움 — 공백만 다른 조는 같은 조로 본다
#----------------------------------------------------------------------
def _compare_text(body:str)->str:
    return WHITESPACE_PATTERN.sub("", body or "")


#----------------------------------------------------------------------
# 조 본문 줄이기 => 두 판 본문에서 바뀐 줄 위주로 MAX_BODY_CHARS 안에 들게 (LLM 입력용)
# -in : prev_body, cur_body = 두 판 조 본문
# -out: (prev_short:str, cur_short:str)
#----------------------------------------------------------------------
def _shorten_pair(prev_body:str, cur_body:str)->tuple:
    is_short = len(prev_body) <= MAX_BODY_CHARS and len(cur_body) <= MAX_BODY_CHARS
    if is_short:
        return prev_body, cur_body

    # 줄 단위로 비교해 바뀐 줄만 남김 (difflib — 표준 라이브러리)
    prev_lines = prev_body.splitlines()
    cur_lines = cur_body.splitlines()
    prev_changed:list = []
    cur_changed:list = []
    for diff_line in difflib.ndiff(prev_lines, cur_lines):
        if diff_line.startswith("- "):
            prev_changed.append(diff_line[2:])            # 앞 판에만 있는 줄
        elif diff_line.startswith("+ "):
            cur_changed.append(diff_line[2:])             # 새 판에만 있는 줄
    prev_short = "\n".join(prev_changed)[:MAX_BODY_CHARS]
    cur_short = "\n".join(cur_changed)[:MAX_BODY_CHARS]
    return prev_short, cur_short


#----------------------------------------------------------------------
# [bong][2026-12-18] 조 이름 => 제목에서 번호를 뺀 것 ('제20조(복직)' → '복직', '13. 동호회 지원금 지급' → '동호회지원금지급')
#   => 새 조가 끼어들어 뒤 조 번호가 밀려도(취업규칙 2020 판 제19조 신설) 같은 조끼리 짝짓기 위해 (공백은 지움, 없으면 '')
#----------------------------------------------------------------------
def _article_name(article:dict)->str:
    title = article.get("title") or ""
    key = article.get("key") or ""
    name = title[len(key):] if title.startswith(key) else title
    name = name.strip().strip("()（）").strip()
    return _compare_text(name)


# 첫 줄 맨 앞의 조 · 절 번호 ('## 제20조' · '제 7 조의 2' · '# 13.') — 비교 때 지운다
UNIT_NUMBER_PREFIX = re.compile(r"^[\s#*>\-]*(?:제\s*\d+\s*조(?:\s*의\s*\d+)?|\d+\s*\.)")


#----------------------------------------------------------------------
# [bong][2026-12-18] 비교용 조 본문 => 첫 줄 맨 앞의 조 번호를 지우고 공백 제거 — 번호만 밀린 조는 같은 조
#   ('## 제20조 (복직)' 과 '## 제19조 (복직)' 은 같음, '제1조(목적) 이 규정은 …' 처럼 한 줄짜리 조도 본문은 남음)
#----------------------------------------------------------------------
def _compare_body(body:str)->str:
    first_line, separator, rest = (body or "").partition("\n")
    first_line = UNIT_NUMBER_PREFIX.sub("", first_line, count=1)
    return _compare_text(first_line + separator + rest)


#----------------------------------------------------------------------
# 두 판 조문 차이 (결정적 — LLM 없음)
#   1) 조 이름이 두 판에서 하나씩만 있으면 이름으로 짝 (번호가 밀려도 같은 조)  [bong][2026-12-18]
#   2) 남은 조는 번호로 짝
#   3) 짝 없는 새 판 조 = 신설, 짝 없는 앞 판 조 = 삭제, 짝인데 본문(제목 줄 뺀, 공백 무시)이 다르면 변경
# -in : prev_articles = 앞 판 split_articles(...)["articles"]
# -in : cur_articles = 새 판 split_articles(...)["articles"]
# -out: diff:dict = {
#         "added": ["제7조의2(온라인 동호회)"],          새 판에만 있는 조 (새 판 순서)
#         "removed": ["제9조(폐지된 조)"],               앞 판에만 있는 조
#         "changed": ["제5조(지원금)"],                  둘 다 있고 본문이 다른 조 (새 판 제목)
#         "pairs": [{"key","title","kind": added|removed|changed, "prev": 앞 판 본문, "cur": 새 판 본문}, …] }
#----------------------------------------------------------------------
def diff_articles(prev_articles:list, cur_articles:list)->dict:
    # 1) 이름 세기 — 한 판 안에서 이름이 겹치면 이름 짝짓기를 안 씀
    prev_name_count:dict = {}
    for article in prev_articles:
        name = _article_name(article)
        prev_name_count[name] = prev_name_count.get(name, 0) + 1
    cur_name_count:dict = {}
    for article in cur_articles:
        name = _article_name(article)
        cur_name_count[name] = cur_name_count.get(name, 0) + 1

    # 2) 이름으로 짝
    prev_by_name:dict = {}
    for index, article in enumerate(prev_articles):
        name = _article_name(article)
        if name and prev_name_count[name] == 1:
            prev_by_name[name] = index
    match_by_cur:dict = {}             # 새 판 위치 → 앞 판 위치
    used_prev:set = set()
    for cur_index, article in enumerate(cur_articles):
        name = _article_name(article)
        is_unique = bool(name) and cur_name_count.get(name) == 1
        if is_unique and name in prev_by_name:
            match_by_cur[cur_index] = prev_by_name[name]
            used_prev.add(prev_by_name[name])

    # 3) 남은 것은 번호로 짝
    prev_index_by_order:dict = {}
    for prev_index, article in enumerate(prev_articles):
        if prev_index not in used_prev:
            prev_index_by_order[article["order"]] = prev_index
    for cur_index, article in enumerate(cur_articles):
        if cur_index in match_by_cur:
            continue
        prev_index = prev_index_by_order.get(article["order"])
        if prev_index is not None and prev_index not in used_prev:
            match_by_cur[cur_index] = prev_index
            used_prev.add(prev_index)

    # 4) 새 판 순서로 신설 · 변경, 그다음 앞 판 순서로 삭제
    added:list = []
    removed:list = []
    changed:list = []
    pairs:list = []
    for cur_index, cur_article in enumerate(cur_articles):
        prev_index = match_by_cur.get(cur_index)
        #-------------------------------------------------------------------
        if prev_index is None:                                      # 새로 생긴 조
            added.append(cur_article["title"])
            pairs.append({"key": cur_article["key"], "title": cur_article["title"], "kind": "added",
                          "prev": "", "cur": cur_article["body"]})
        #-------------------------------------------------------------------
        else:                                                       # 짝 있음 → 제목 줄 빼고 공백 무시 비교
            prev_article = prev_articles[prev_index]
            is_same = _compare_body(prev_article["body"]) == _compare_body(cur_article["body"])
            if is_same:
                continue
            changed.append(cur_article["title"])
            pairs.append({"key": cur_article["key"], "title": cur_article["title"], "kind": "changed",
                          "prev": prev_article["body"], "cur": cur_article["body"]})
    for prev_index, prev_article in enumerate(prev_articles):
        if prev_index in used_prev:
            continue
        removed.append(prev_article["title"])                       # 없어진 조
        pairs.append({"key": prev_article["key"], "title": prev_article["title"], "kind": "removed",
                      "prev": prev_article["body"], "cur": ""})
    return {"added": added, "removed": removed, "changed": changed, "pairs": pairs}


#----------------------------------------------------------------------
# 부칙 시행일 (plan R5) => 마지막 부칙(가장 최근 개정)부터 거꾸로 '…부터 시행' 날짜를 찾음
# -in : addenda = split_articles(...)["addenda"]
# -option : fallback = 부칙에서 못 찾을 때 쓸 날짜 (판 valid_from) (default=None)
# -out: (date_text:str|None, source:str) = ('2025-04-01', 'addendum') | ('2025-04-01', 'valid_from') | (None, 'none')
#       => '공포한 날부터 시행' 처럼 날짜가 없으면 fallback
#       => [bong][2026-12-18] 가장 뒤 부칙의 날짜가 fallback(판 시행일)보다 이르면(최초 제정일) fallback
#----------------------------------------------------------------------
def addendum_date(addenda:list, fallback:str|None=None)->tuple:
    for addendum_text in reversed(addenda or []):
        # [bong][2026-12-18] 글 하나에 날짜가 여럿이면('2016년 4월 1일부터 적용' … '2022년 2월 1일부터 개정시행') 글에서 가장 뒤의 것
        found_dates:list = []           # (글 안 위치, 날짜)
        for pattern in ADDENDUM_DATE_PATTERNS:
            for date_match in pattern.finditer(addendum_text):
                year = int(date_match.group(1))
                month = int(date_match.group(2))
                day = int(date_match.group(3))
                try:
                    date_text = datetime(year, month, day).date().isoformat()     # 없는 날짜(2월 30일)면 ValueError
                except ValueError:
                    continue
                found_dates.append((date_match.start(), date_text))
        if len(found_dates) > 0:
            last_position, last_date = max(found_dates)
            # [bong][2026-12-18] 부칙 날짜가 이 판 시행일보다 이르면 최초 제정일이다 (취업규칙 2020 판 부칙엔 '2007년 9월 14일부터 시행' 만 있음)
            #   => 개정 시행일로 쓰지 않고 판 시행일로 (아래 fallback)
            is_older_than_version = bool(fallback) and last_date < str(fallback)
            if is_older_than_version:
                break
            return last_date, "addendum"
    if fallback:
        return fallback, "valid_from"
    return None, "none"


#----------------------------------------------------------------------
# 본문 해시 => 두 판 본문이 그대로면 요지를 다시 만들지 않는 열쇠 (공백 차이는 무시)
# -in : text = 문서 본문
# -out: sha256 16진 글
#----------------------------------------------------------------------
def text_sha256(text:str)->str:
    compare_text = _compare_text(text)
    return hashlib.sha256(compare_text.encode("utf-8")).hexdigest()


#----------------------------------------------------------------------
# 조 목록 글 => '변경: 제5조(지원금) · 신설: 제7조의2(온라인 동호회) · 삭제: 제9조'
#   => LLM 요약을 못 쓸 때(환각 · 실패 · 전면 개정)의 요지, 상충 안내 · 근거에도 그대로 쓴다
#----------------------------------------------------------------------
def article_list_text(diff:dict)->str:
    parts:list = []
    if diff.get("changed"):
        parts.append("변경: " + ", ".join(diff["changed"]))
    if diff.get("added"):
        parts.append("신설: " + ", ".join(diff["added"]))
    if diff.get("removed"):
        parts.append("삭제: " + ", ".join(diff["removed"]))
    if len(parts) == 0:
        return NO_CHANGE_SUMMARY
    return " · ".join(parts)


#----------------------------------------------------------------------
# 요약 속 숫자가 두 판 본문에 다 있는지 (환각 검사 — plan 위험 대책)
#   => '5만원' 의 5, '30,000' 의 30000 처럼 쉼표를 뺀 숫자로 비교
# -in : summary = LLM 요약, source_text = 두 판 바뀐 조 본문을 이은 글
# -out: (ok:bool, missing:list) = (True, []) | (False, ['7'])
#----------------------------------------------------------------------
def numbers_supported(summary:str, source_text:str)->tuple:
    source_numbers:set = set()
    for number_text in NUMBER_PATTERN.findall(source_text or ""):
        source_numbers.add(number_text.replace(",", ""))
    missing:list = []
    for number_text in NUMBER_PATTERN.findall(summary or ""):
        clean_number = number_text.replace(",", "")
        if clean_number not in source_numbers:
            missing.append(clean_number)
    return len(missing) == 0, missing


#----------------------------------------------------------------------
# LLM 입력 글 => 바뀐 조마다 '[변경] 제5조(지원금)\n(이전) …\n(새) …'
#----------------------------------------------------------------------
def _summary_input(diff:dict)->str:
    kind_label = {"added": "신설", "removed": "삭제", "changed": "변경"}
    blocks:list = []
    for pair in diff["pairs"]:
        prev_short, cur_short = _shorten_pair(prev_body=pair["prev"], cur_body=pair["cur"])
        lines = [f'[{kind_label[pair["kind"]]}] {pair["title"]}']
        if prev_short:
            lines.append(f'(이전) {prev_short}')
        if cur_short:
            lines.append(f'(새) {cur_short}')
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


#----------------------------------------------------------------------
# 개정 요약 한 줄 => 바뀐 조 본문 쌍만 LLM 에 넣는다 (두 판 전체를 넣지 않음 — 토큰 · 조 번호 환각 방지)
#   1) 바뀐 조가 0개 → '본문 변경 없음' (LLM 없음)
#   2) 바뀐 조가 max_articles 보다 많음 → '전면 개정 — …' (LLM 없음)
#   3) LLM 요약 → 숫자 검사 통과면 요약, 아니면 조 목록 글
# -in : llm = chat(messages, max_tokens=…) 를 가진 객체 (OpenAICompatLLM · 시험은 가짜) — None 이면 조 목록만
# -in : diff = diff_articles 결과
# -option : max_articles = 바뀐 조 상한 (default=12)
# -out: result:dict = {"summary": str, "source": 'none' | 'bulk' | 'llm' | 'articles', "llm_calls": int, "note": str}
#       source — none=변경 없음, bulk=전면 개정, llm=LLM 요약 채택, articles=조 목록(LLM 없음 · 실패 · 숫자 검사 탈락)
#----------------------------------------------------------------------
async def summarize_revision(llm, diff:dict, max_articles:int=DEFAULT_MAX_ARTICLES)->dict:
    assert max_articles > 0, f'max_articles is wrong'
    articles_text = article_list_text(diff)
    changed_count = len(diff["added"]) + len(diff["removed"]) + len(diff["changed"])

    # 1) 변경 없음
    if changed_count == 0:
        return {"summary": NO_CHANGE_SUMMARY, "source": "none", "llm_calls": 0, "note": ""}

    # 2) 전면 개정 (바뀐 조가 너무 많음 — 한 줄 요약이 의미 없고 입력도 길다)
    if changed_count > max_articles:
        summary = (f'전면 개정 — 변경 {len(diff["changed"])}개 · 신설 {len(diff["added"])}개 · '
                   f'삭제 {len(diff["removed"])}개 조')
        # [bong][2026-12-18] 신설 조 제목 몇 개 (개수만으로는 상충 안내 · 근거로 쓸모가 없어서 — 취업규칙 2020 판)
        if len(diff["added"]) > 0:
            shown_titles = diff["added"][:BULK_SHOWN_TITLES]
            summary += " (신설: " + ", ".join(shown_titles)
            if len(diff["added"]) > BULK_SHOWN_TITLES:
                summary += " 등"
            summary += ")"
        return {"summary": summary, "source": "bulk", "llm_calls": 0, "note": ""}

    # 3) LLM 이 없으면 조 목록만
    if llm is None:
        return {"summary": articles_text, "source": "articles", "llm_calls": 0, "note": "LLM 없음"}

    # 4) LLM 요약
    body = _summary_input(diff)
    prompt = SUMMARY_PROMPT.format(body=body)
    try:
        llm_result = await llm.chat([{"role": "user", "content": prompt}], max_tokens=SUMMARY_MAX_TOKENS)
    except Exception as e:
        print(f'[error]summarize_revision=>LLM 호출 실패, 조 목록으로 저장:{e}')
        return {"summary": articles_text, "source": "articles", "llm_calls": 1, "note": f'LLM 실패: {e}'}

    # 4-1) 첫 줄만 · 앞뒤 기호 정리 · 길이 제한
    summary = (llm_result.text or "").strip()
    summary = summary.splitlines()[0].strip() if summary else ""
    summary = summary.strip("\"'`-• ").strip()
    if len(summary) > MAX_SUMMARY_CHARS:
        summary = summary[:MAX_SUMMARY_CHARS].rstrip() + "…"
    if not summary:
        return {"summary": articles_text, "source": "articles", "llm_calls": 1, "note": "LLM 빈 답"}

    # 4-2) 숫자 검사 — 요약 속 숫자가 바뀐 조 본문 · 조 제목에 다 있어야 채택
    source_text = body
    ok, missing = numbers_supported(summary=summary, source_text=source_text)
    if not ok:
        return {"summary": articles_text, "source": "articles", "llm_calls": 1,
                "note": f'요약 숫자 본문에 없음: {", ".join(missing)}'}
    return {"summary": summary, "source": "llm", "llm_calls": 1, "note": ""}


#----------------------------------------------------------------------
# 판 하나의 개정 요지 레코드 만들기 (documents.revision_summary 에 저장할 모양 — plan data-model)
# -in : llm = 요약 LLM (None 이면 조 목록만)
# -in : prev_id = 바로 앞 판 문서 id, prev_valid_from = 앞 판 시행일
# -in : prev_text, cur_text = 두 판 본문
# -in : cur_valid_from = 새 판 시행일 (부칙 시행일이 없을 때 대신)
# -option : max_articles = 바뀐 조 상한 (default=12), model = 기록할 모델 이름 (default="")
# -option : now = 만든 시각 (default=None → 지금 UTC, 시험에서 고정)
# -out: (record:dict|None, info:dict)
#       record = {"prev_id","prev_valid_from","added","removed","changed","summary","summary_source",
#                 "addendum_date","addendum_source","text_sha256": {"prev","cur"},"model","made_at","version"}
#       info = {"llm_calls": int, "reason": ''} — 조문 구분 실패면 record=None, reason='조문 구분 실패'
#----------------------------------------------------------------------
async def build_revision_summary(llm, prev_id:str, prev_valid_from:str|None, prev_text:str, cur_text:str,
                                 cur_valid_from:str|None, max_articles:int=DEFAULT_MAX_ARTICLES,
                                 model:str="", now:str|None=None)->tuple:
    assert prev_id, f'prev_id is empty'

    # 1) 조문 나누기 — 어느 한 판이라도 조문이 0개면 요지를 만들지 않음 (hwp 변환 · 표 안 조문 등)
    prev_parts = split_articles(prev_text)
    cur_parts = split_articles(cur_text)
    has_articles = len(prev_parts["articles"]) > 0 and len(cur_parts["articles"]) > 0
    if not has_articles:
        return None, {"llm_calls": 0, "reason": "조문 구분 실패"}

    # 2) 조문 차이 · 부칙 시행일
    diff = diff_articles(prev_parts["articles"], cur_parts["articles"])
    date_text, date_source = addendum_date(cur_parts["addenda"], fallback=cur_valid_from)

    # 3) 요약 한 줄
    summary_result = await summarize_revision(llm=llm, diff=diff, max_articles=max_articles)

    # 4) 레코드
    if now is None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record = {"prev_id": prev_id,
              "prev_valid_from": prev_valid_from,
              "added": diff["added"], "removed": diff["removed"], "changed": diff["changed"],
              "split_mode": cur_parts["mode"],                       # [bong][2026-12-18] articles | headings | whole
              "summary": summary_result["summary"],
              "summary_source": summary_result["source"],          # none | bulk | llm | articles
              "addendum_date": date_text,
              "addendum_source": date_source,                       # addendum | valid_from | none
              "text_sha256": {"prev": text_sha256(prev_text), "cur": text_sha256(cur_text)},
              "model": model if summary_result["llm_calls"] > 0 else "",
              "made_at": now,
              "version": REVISION_VERSION}
    if summary_result["note"]:
        record["note"] = summary_result["note"]                     # 왜 조 목록으로 남았는지 (운영자 확인용)
    return record, {"llm_calls": summary_result["llm_calls"], "reason": ""}


#----------------------------------------------------------------------
# 저장된 요지를 그대로 써도 되는지 (FR-007 · spec Edge Case '사슬이 바뀐 경우')
# -in : stored = documents.revision_summary (없으면 None)
# -in : prev_id = 지금 사슬의 바로 앞 판 id
# -in : prev_text, cur_text = 지금 두 판 본문
# -out: (fresh:bool, reason:str) = (True, '') | (False, '요지 없음' | '앞 판 바뀜' | '본문 바뀜' | '형식 판 바뀜')
#----------------------------------------------------------------------
def revision_is_fresh(stored:dict|None, prev_id:str, prev_text:str, cur_text:str)->tuple:
    if not stored:
        return False, "요지 없음"
    if stored.get("version") != REVISION_VERSION:
        return False, "형식 판 바뀜"
    if stored.get("prev_id") != prev_id:
        return False, "앞 판 바뀜"                         # 새 판이 끼어들었거나 앞 판이 지워짐
    stored_hash = stored.get("text_sha256") or {}
    is_same_text = stored_hash.get("prev") == text_sha256(prev_text) and stored_hash.get("cur") == text_sha256(cur_text)
    if not is_same_text:
        return False, "본문 바뀜"
    return True, ""
