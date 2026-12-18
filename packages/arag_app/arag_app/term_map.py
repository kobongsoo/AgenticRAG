#----------------------------------------------------------------------
# AR-015 일상어 → 규정 용어 사전 (spec US2 · plan D5 · D6)
# - 질문에 "할아버지" · "와이프" 같은 일상어가 있으면 규정 용어("조부모" · "배우자")를 덧붙인 검색 질의를 하나 더 만든다
# - 원래 질의는 그대로 첫째(queries[0] = 리랭커 기준)에 두고 추가 질의만 붙이므로 원래 검색 결과를 해치지 않는다
# - 사전은 config/term_map.yaml (사람이 고치는 표) — 코드에 단어를 박지 않는다
# - 설치 : PyYAML (.venv 에 6.0.4 있음, 새 의존성 아님)
# - 찾는 규칙
#   terms : 부분 문자열로 찾음 — 한국어는 조사가 붙으므로 ('할아버지가' · '할아버지는') · min_len 글자 미만은 무시
#           긴 말부터 찾고 찾은 자리는 지운다 => '외할아버지' 가 '할아버지' 로 한 번 더 걸리지 않게
#   exact : 띄어 쓴 낱말 그대로일 때만 ('애' 는 '애완' · '사랑애' 같은 다른 말 속에도 있어서)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.term_map import load_term_map, find_terms, term_query
# term_map = load_term_map("config/term_map.yaml")
# terms = find_terms(question="할아버지 돌아가시면 유급휴가는 며칠", term_map=term_map)   # → ['조부모']
# term_query(query_text="할아버지 돌아가시면 유급휴가는 며칠", terms=terms)            # → '할아버지 돌아가시면 유급휴가는 며칠 조부모'
#--------------------------------------------------------------------------------
import os
import re

import yaml  # pip install PyYAML

__all__ = [
    "EMPTY_TERM_MAP",
    "find_matches",
    "find_terms",
    "hint_lines",
    "load_term_map",
    "make_term_map",
    "queries_with_terms",
    "term_query",
]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
DEFAULT_MIN_LEN = 2            # terms 일상어 최소 글자 수 (이보다 짧으면 무시 — 짧은 말은 exact 로)
EMPTY_TERM_MAP = {"min_len": DEFAULT_MIN_LEN, "terms": {}, "exact": {}}   # 사전이 없거나 꺼졌을 때
# exact 낱말을 가를 때 쓰는 구분 글자 — 띄어쓰기 · 문장부호 (예: '애 학자금?' → ['애', '학자금'])
WORD_SPLIT_PATTERN = re.compile(r"[\s?!.,·~/()\[\]\"'“”‘’]+")


#----------------------------------------------------------------------
# 값 하나를 규정 용어 목록으로 => 'a' → ['a'], ['a','b'] → ['a','b'], None → []
# -in : value = '조부모' | ['조부모'] | None
# -out: terms:list
#----------------------------------------------------------------------
def _as_term_list(value)->list:
    terms:list = []
    if value is None:
        return terms
    if isinstance(value, str):
        value = [value]
    for term in value:
        term_text = str(term).strip()
        if term_text != "":
            terms.append(term_text)
    return terms


#----------------------------------------------------------------------
# dict(YAML 을 읽은 값) → 사전 => 모양을 고르게 맞춤 (값은 늘 목록, 빈 말은 버림)
# -in : raw = {"min_len": 2, "terms": {"할아버지": ["조부모"]}, "exact": {"애": ["자녀"]}}
# -out: term_map:dict = {"min_len":int, "terms":{말:[용어]}, "exact":{말:[용어]}}
#----------------------------------------------------------------------
def make_term_map(raw:dict|None)->dict:
    term_map:dict = {"min_len": DEFAULT_MIN_LEN, "terms": {}, "exact": {}}
    if not raw:
        return term_map

    # 최소 글자 수
    min_len = raw.get("min_len", DEFAULT_MIN_LEN)
    term_map["min_len"] = int(min_len)

    # terms · exact 를 같은 규칙으로 옮김
    for section in ["terms", "exact"]:
        section_raw = raw.get(section) or {}
        for word, value in section_raw.items():
            word_text = str(word).strip()            # 일상어
            terms = _as_term_list(value)             # 규정 용어 목록
            if word_text == "" or len(terms) == 0:
                continue                             # 빈 줄은 무시
            term_map[section][word_text] = terms
    return term_map


#----------------------------------------------------------------------
# 사전 파일 읽기 => 파일이 없거나 깨졌으면 빈 사전 (경고 한 줄) — 검색은 지금과 같게 돈다
# -in : path = 'config/term_map.yaml' (상대경로면 root 기준)
# -option : root = 프로젝트 폴더 (default='' — 지금 폴더 기준)
# -out: term_map:dict
#----------------------------------------------------------------------
def load_term_map(path:str, root:str="")->dict:
    assert path, f'path is empty'
    full_path = path
    if not os.path.isabs(full_path) and root != "":
        full_path = os.path.join(root, full_path)    # 프로젝트 폴더 기준

    # 파일 없음 → 빈 사전
    if not os.path.exists(full_path):
        print(f'[warn][load_term_map] 사전 파일이 없어 용어 질의를 만들지 않습니다: {full_path}')
        return make_term_map(None)

    try:
        with open(full_path, encoding="utf-8") as file:
            raw = yaml.safe_load(file)
    except Exception as e:
        print(f'[error][load_term_map] 사전 파일을 읽지 못했습니다: {full_path} => {e}')
        return make_term_map(None)

    if not isinstance(raw, dict):
        print(f'[warn][load_term_map] 사전 파일 모양이 dict 가 아닙니다: {full_path}')
        return make_term_map(None)
    return make_term_map(raw)


#----------------------------------------------------------------------
# 질문에서 걸린 일상어 찾기 => [{"word": '할아버지', "terms": ['조부모']}] (질문에 나온 순서)
# -in : question = '할아버지가 돌아가시면 휴가 며칠?'
# -in : term_map = load_term_map() 결과
# -out: matches:list = 걸린 것 [{"word","terms","pos"}] — 없으면 []
#----------------------------------------------------------------------
def find_matches(question:str, term_map:dict)->list:
    matches:list = []
    if not question or not term_map:
        return matches

    #==============================================================
    # 1) terms — 긴 말부터 부분 문자열로 찾고, 찾은 자리는 빈칸으로 지움
    #==============================================================
    min_len = term_map.get("min_len", DEFAULT_MIN_LEN)
    remaining_text = question                                   # 찾은 자리를 지워 가는 질문 사본
    words_by_length = sorted(term_map.get("terms", {}).keys(), key=lambda word: len(word), reverse=True)
    for word in words_by_length:
        if len(word) < min_len:
            continue                                            # 너무 짧은 말은 무시 (오탐 방지)
        position = remaining_text.find(word)
        if position < 0:
            continue                                            # 질문에 없음
        matches.append({"word": word, "terms": term_map["terms"][word], "pos": position})
        # 같은 말이 여러 번 나와도 한 번만 — 모든 자리를 지워 짧은 말이 다시 걸리지 않게
        blank = " " * len(word)
        remaining_text = remaining_text.replace(word, blank)

    #==============================================================
    # 2) exact — 띄어 쓴 낱말 그대로일 때만
    #==============================================================
    exact_map = term_map.get("exact", {})
    if len(exact_map) > 0:
        words_in_question = WORD_SPLIT_PATTERN.split(question)  # 질문을 낱말로 가름
        for word, terms in exact_map.items():
            if word in words_in_question:
                position = question.find(word)
                matches.append({"word": word, "terms": terms, "pos": position})

    # 질문에 나온 순서로
    matches = sorted(matches, key=lambda match: match["pos"])
    return matches


#----------------------------------------------------------------------
# 질문에서 걸린 규정 용어 목록 => 중복 빼고 나온 순서대로, 질문에 이미 있는 용어는 뺌
# -in : question = '할아버지 할머니 돌아가시면?'
# -in : term_map = 사전
# -out: terms:list = ['조부모'] (없으면 [])
#----------------------------------------------------------------------
def find_terms(question:str, term_map:dict)->list:
    terms:list = []
    for match in find_matches(question=question, term_map=term_map):
        for term in match["terms"]:
            already_in_question = term in question              # 질문에 이미 규정 용어가 있으면 덧붙일 필요 없음
            if term in terms or already_in_question:
                continue
            terms.append(term)
    return terms


#----------------------------------------------------------------------
# 규정 용어를 덧붙인 질의 => '{질의} {용어1} {용어2}'
# -in : query_text = '할아버지 돌아가시면 유급휴가는 며칠'
# -in : terms = ['조부모']
# -out: query:str = '할아버지 돌아가시면 유급휴가는 며칠 조부모' (용어가 없으면 query_text 그대로)
#----------------------------------------------------------------------
def term_query(query_text:str, terms:list)->str:
    if len(terms) == 0:
        return query_text
    joined_terms = " ".join(terms)
    return f'{query_text} {joined_terms}'


#----------------------------------------------------------------------
# 검색 질의 목록 => [원래 질의] 또는 [원래 질의, 용어 붙인 질의]
#   => 원래 질의가 늘 첫째(리랭커 기준). 사전 단어가 없으면 지금과 같은 [query_text] 하나
# -in : query_text = 검색 질의 (앞 질문이 붙어 있을 수 있음)
# -in : question = 이번 질문 (사전 단어는 이번 질문에서만 찾음 — 앞 질문 단어로 엉뚱한 질의가 붙지 않게)
# -in : term_map = 사전 (None 이면 끔)
# -out: queries:list, terms:list = (검색 질의 목록, 덧붙인 용어)
#----------------------------------------------------------------------
def queries_with_terms(query_text:str, question:str, term_map:dict|None)->tuple:
    queries:list = [query_text]
    if not term_map:
        return queries, []

    terms = find_terms(question=question, term_map=term_map)
    if len(terms) == 0:
        return queries, []

    extra_query = term_query(query_text=query_text, terms=terms)
    if extra_query != query_text:
        queries.append(extra_query)
    return queries, terms


#----------------------------------------------------------------------
# 답 생성 힌트 줄 (선택 실험 T017) => ['할아버지 = 조부모'] — 질문에 이미 있는 용어만 걸린 말은 뺌
# -in : question = '할아버지 돌아가시면 유급휴가는 며칠'
# -in : term_map = 사전
# -out: lines:list = ['할아버지 = 조부모']
#----------------------------------------------------------------------
def hint_lines(question:str, term_map:dict|None)->list:
    lines:list = []
    if not term_map:
        return lines
    for match in find_matches(question=question, term_map=term_map):
        joined_terms = ", ".join(match["terms"])
        line = f'{match["word"]} = {joined_terms}'
        if line not in lines:
            lines.append(line)
    return lines
