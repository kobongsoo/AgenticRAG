#----------------------------------------------------------------------
# 평가 (설계서 11장) — 2단계 기본선(simple 경로) 측정
# - run    : 평가셋을 돌려 문항마다 결과를 eval/runs/<이름>.jsonl 에 한 줄씩 (끊겨도 이어서)
# - report : 결과 파일 → 지표 (정답 문서@10 · MRR · 근거 포함률 · 거절 · 시간 · 호출 수)
# - search : 검색 방식 비교 (벡터 · 전문 · 혼합 1:1 · 2:1 × 리랭커 유무) — 생성 없이 (11.3-5-1)
# - packets / score : Answer Correctness — DecideRAG eval/ac.py 와 같은 방식
#     사실 F1 (Claude 판정, eval/ac/packets → verdicts) × 0.75 + 코사인(답, 정답) × 0.25
#     => DecideRAG 는 코사인에 e5-small-ko 를 썼다. 이 Mac 에는 없어 BGE-m3-ko 로 잰다 (차이는 결과 문서에 적음)
# - 평가셋 문항의 doc_paths("doc/…") 를 색인 documents.path("dataset/doc/…") 와 맞춰 정답 문서를 찾는다
# - 근거 포함률 = 정답 근거 인용문이 글 안에 들어 있는 비율 (DecideRAG evidence_ratio 와 같은 규칙)
# - [bong][2026-12-01] 온톨로지 평가셋(--set onto) 추가 — Plan/AgenticRAG_온톨로지통합_설계서_20261201.md 9.3 · 9.4
#     · 유형 집계는 결과에 나온 유형을 모두 (v2 3유형 고정 → 온톨로지 6유형도)
#     · doc_recall@10 · doc_recall_final = 정답 문서 중 들어온 비율 (다중 홉 · 열거는 문서가 다 있어야 답함)
#     · key_value_acc = 답에 must_include 값이 다 있고 must_not_include 값이 없는 비율 (판정 없이 자동)
#     · packets · score 는 결과 줄의 set 으로 평가셋을 고른다 (v2 고정이던 것)
# - [bong][2026-12-16] AR-009 검색 비교 확장
#     · 분석기 변형 이름 '<방식>@<분석기>' (예: hybrid_1_1+rerank@nori+bigram_0.3, text@kiwi) — eval search --variants
#     · --dump-candidates : 갈래 정보 · 후보 · 리랭커 점수를 eval/runs/<이름>.candidates.jsonl 로 (eval rerank-sim 입력)
#     · spacing 평가셋 (띄어쓰기 · 고유명사 · 조사 · 오타 20문항, Claude 작성) — 운영 DB 문서로 답함
# - [bong][2026-12-17] AR-013 KoPub-VDR 페이지 검색 평가 (kopub.py)
#     · --set kopub : 공개 공공문서 600문항, 정답 쪽(gold_pages)이 있어 page_recall@1 · @3 · @5 를 더 냄
#     · 전용 DB([eval].kopub_db 또는 그 이름 + '_꼬리', 예: _smoke · _ocr)에서만 — 운영 DB 로는 거부
#     · 문항별 페이지 기록 eval/runs/<이름>.kopub_pages.jsonl (eval kopub-diag 입력)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시 (cli.py 가 부름)
# .venv/bin/python -m arag_app eval run --set v2 --name base
# .venv/bin/python -m arag_app eval report --name base
# .venv/bin/python -m arag_app eval search --set mismatch --name search_mismatch
# .venv/bin/python -m arag_app --db agentic_rag_onto eval run --set onto --mode auto --name o0a   # [bong][2026-12-01]
#--------------------------------------------------------------------------------
import json
import math
import os
import random
import re
import time

from pymongo import MongoClient     # pip install pymongo

from arag_adapters import BgeEmbedder
from arag_core.textutil import normalize_for_match

from .pipeline import Pipeline, make_query_text
from .stream_view import StreamCheck        # [bong][2026-12-16] AR-010 --stream-check (화면 답 = 저장 답 확인)
from .pipeline import okf_search_config     # [bong][2026-12-11] 세 갈래 검색이면 OKF DB 문서 경로도 읽기
# [bong][2026-12-17] AR-014 판정 방식 기록 · 판정자 꼬리표 verdicts 파일 고르기 (compare.py 는 numpy 를 함수 안에서만 가져옴)
from .compare import DEFAULT_JUDGE_INPUT, JUDGE_INPUTS, verdict_file_names
# [bong][2026-12-17] AR-013 KoPub-VDR 페이지 적중 · 설정 · DB 보호 · 요약
from .kopub import KOPUB_SET, kopub_settings, kopub_db_allowed, load_indexed_paths, page_hits, summarize_page_scores

__all__ = ["run_eval", "run_eval_nav", "report", "run_search_compare", "make_packets", "score_ac", "SEARCH_VARIANTS",
           "variant_overrides", "ANALYZER_NAMES"]   # [bong][2026-12-16] AR-009

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
TYPES = ["single", "multi", "reasoning"]   # v2 유형 — [bong][2026-12-01] 집계는 types_of() 로 결과에 나온 유형을 모두 본다 (이 순서가 앞)
SET_NAMES = ["v2", "mismatch", "onto", "gov", "multi", "spacing"]     # [bong][2026-12-01] 평가셋 이름 (cli --set 선택지) · [bong][2026-12-02] gov = 정부문서 새 문항(E1)
                                                           # [bong][2026-12-16] multi = 다항목 질문 20문항 (AR-001 클레임 판정 측정용)
                                                           # [bong][2026-12-16] spacing = 띄어쓰기 · 고유명사 · 조사 · 오타 20문항 (AR-009 분석기 비교)
SET_NAMES.append(KOPUB_SET)    # [bong][2026-12-17] AR-013 kopub = KoPub-VDR 공공문서 600문항 (페이지 Recall, 전용 DB 에서만)
SET_NAMES.append("shift")      # [bong][2026-12-17] shift = 멀티턴 주제 바뀜 30문항 (앞 대화 뒤 다른 문서 질문)
SET_NAMES.append("shift2")     # [bong][2026-12-18] AR-015 shift2 = 사례 모양 (같은 문서 주변 거절 1~2턴 뒤 다른 문서 질문, 일상어 1/3 이상)
SET_NAMES.append("vconf")      # [bong][2026-12-18] AR-004 vconf = 판 간 상충 12문항 (동호회 · 교통비 · 취업규칙 옛 판 ↔ 새 판, onto DB 에서)
SET_NAMES.append("mhop")       # [bong][2026-12-24] AR-018 mhop = 다중 홉 39문항 (첫 근거를 알아야 둘째 근거를 찾음, 회사 + 정부 DB 에서)
DEFAULT_EVALSET_MULTI = "dataset/eval/evalset_multi_v1.jsonl"   # [bong][2026-12-16] 설정에 [eval].evalset_multi 가 없을 때 (실험 설정 파일들)
DEFAULT_EVALSET_SPACING = "dataset/eval/evalset_spacing_v1.jsonl"
# [bong][2026-12-17] 멀티턴 주제 바뀜 평가셋 — 앞 대화(다른 문서 질문 · 답, 또는 거절 2턴) 뒤 새 주제 질문 (v2 문항 근거 재사용, Claude 작성)
DEFAULT_EVALSET_SHIFT = "dataset/eval/evalset_shift_v1.jsonl"   # [bong][2026-12-16] AR-009 설정에 [eval].evalset_spacing 이 없을 때
DEFAULT_EVALSET_SHIFT2 = "dataset/eval/evalset_shift_v2.jsonl"  # [bong][2026-12-18] AR-015 설정에 [eval].evalset_shift2 가 없을 때
DEFAULT_EVALSET_VCONF = "dataset/eval/evalset_vconflict_v1.jsonl"   # [bong][2026-12-18] AR-004 설정에 [eval].evalset_vconf 가 없을 때
DEFAULT_EVALSET_MHOP = "dataset/eval/evalset_multihop_v1.jsonl"     # [bong][2026-12-24] AR-018 설정에 [eval].evalset_mhop 가 없을 때
# [bong][2026-12-18] AR-004 유형별 판정 지침(eval/ac_judge_guide_onto.md)을 쓰는 평가셋 — 판정 묶음에 type · note 를 넣는다
TYPED_JUDGE_SETS = ["onto", "vconf"]
W_FACT = 0.75           # Answer Correctness 사실 F1 비중 (RAGAS, DecideRAG 와 같음)
W_SIM = 0.25            # 코사인 비중

# 검색 비교 방식 (이름 → 덮어쓸 retrieve 설정)
SEARCH_VARIANTS = {
    "text":            {"mode": "text", "use_rerank": False},
    "vector":          {"mode": "vector", "use_rerank": False},
    "hybrid_1_1":      {"mode": "hybrid", "weights": {"vec": 1.0, "txt": 1.0}, "use_rerank": False},
    "hybrid_2_1":      {"mode": "hybrid", "weights": {"vec": 2.0, "txt": 1.0}, "use_rerank": False},
    "vector+rerank":   {"mode": "vector", "use_rerank": True},
    "hybrid_1_1+rerank": {"mode": "hybrid", "weights": {"vec": 1.0, "txt": 1.0}, "use_rerank": True},
    "hybrid_2_1+rerank": {"mode": "hybrid", "weights": {"vec": 2.0, "txt": 1.0}, "use_rerank": True},
}

# [bong][2026-12-16] AR-009 분석기 변형 이름 (방식 이름 뒤 '@' 로 붙임) → retrieve 덮어쓰기
#   nori+bigram_0.3 = Nori 1.0 + 바이그램 0.3 가중치. 다른 이름은 가중치 없음
ANALYZER_NAMES = ["nori", "nori+bigram_0.3", "nori+bigram_0.5", "bigram", "kiwi"]


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-009 검색 비교 방식 이름 → retrieve 덮어쓰기
#   => '<방식>' 은 SEARCH_VARIANTS 그대로, '<방식>@<분석기>' 는 text_variant · text_weights 를 더함
# -in : variant_name = 'hybrid_1_1+rerank@nori+bigram_0.3'
# -out: overrides:dict = {"mode": "hybrid", …, "text_variant": "nori+bigram", "text_weights": {"nori": 1.0, "bigram": 0.3}}
#----------------------------------------------------------------------
def variant_overrides(variant_name:str)->dict:
    base_name, _, analyzer_name = variant_name.partition("@")
    assert base_name in SEARCH_VARIANTS, f'variant is wrong:{variant_name}'
    overrides = dict(SEARCH_VARIANTS[base_name])
    if analyzer_name == "":
        return overrides                                  # 분석기를 안 적으면 설정 그대로 (지금 동작)
    assert analyzer_name in ANALYZER_NAMES, f'analyzer is wrong:{analyzer_name}'

    #-------------------------------------------------------------------
    if analyzer_name.startswith("nori+bigram_"):
        bigram_weight = float(analyzer_name.split("_", 1)[1])     # 'nori+bigram_0.3' → 0.3
        overrides["text_variant"] = "nori+bigram"
        overrides["text_weights"] = {"nori": 1.0, "bigram": bigram_weight}
    #-------------------------------------------------------------------
    else:
        overrides["text_variant"] = analyzer_name             # nori | bigram | kiwi
    return overrides


#======================================================================
# 공통 — 평가셋 · 정답 문서 · 점수
#======================================================================

#----------------------------------------------------------------------
# jsonl 읽기
# -in : path
# -out: rows:list
#----------------------------------------------------------------------
def read_jsonl(path:str)->list:
    rows:list = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


#----------------------------------------------------------------------
# 평가셋 읽기 => mismatch 는 근거 · 답할 수 있음을 같은 id 의 v2 문항에서 가져온다
# -in : config, set_name = 'v2' | 'mismatch' | 'onto'
# -out: items:list
# [bong][2026-12-01] onto = 온톨로지 평가셋 (config [eval] evalset_onto) — 그대로 읽는다
#----------------------------------------------------------------------
def load_items(config:dict, set_name:str)->list:
    assert set_name in SET_NAMES, f'set_name is wrong:{set_name}'
    if set_name == "onto":
        return read_jsonl(config["eval"]["evalset_onto"])
    # [bong][2026-12-02] 정부문서 새 문항(E1) — 회사 문서 + 정부문서를 함께 색인한 DB(agentic_rag_gov)에서만 돌린다
    if set_name == "gov":
        return read_jsonl(config["eval"]["evalset_gov"])
    # [bong][2026-12-16] 다항목 질문(AR-001) — 회사문서만 근거라 운영 DB(agentic_rag_sdp07)에서 돌린다
    if set_name == "multi":
        multi_path = config["eval"].get("evalset_multi", DEFAULT_EVALSET_MULTI)
        if not os.path.isabs(multi_path):
            multi_path = os.path.join(config["_root"], multi_path)       # 프로젝트 폴더 기준
        return read_jsonl(multi_path)
    # [bong][2026-12-16] AR-009 띄어쓰기 · 고유명사 · 조사 · 오타 평가셋 — 회사문서가 근거라 운영 DB(또는 그 복사본)에서
    if set_name == "spacing":
        spacing_path = config["eval"].get("evalset_spacing", DEFAULT_EVALSET_SPACING)
        if not os.path.isabs(spacing_path):
            spacing_path = os.path.join(config["_root"], spacing_path)   # 프로젝트 폴더 기준
        return read_jsonl(spacing_path)
    # [bong][2026-12-17] 멀티턴 주제 바뀜 평가셋 — 회사문서가 근거라 운영 DB 에서
    if set_name == "shift":
        shift_path = config["eval"].get("evalset_shift", DEFAULT_EVALSET_SHIFT)
        if not os.path.isabs(shift_path):
            shift_path = os.path.join(config["_root"], shift_path)       # 프로젝트 폴더 기준
        return read_jsonl(shift_path)
    # [bong][2026-12-18] AR-015 사례 모양 멀티턴 평가셋 — shift 와 같은 모양, 회사문서가 근거라 운영 DB 에서
    if set_name == "shift2":
        shift2_path = config["eval"].get("evalset_shift2", DEFAULT_EVALSET_SHIFT2)
        if not os.path.isabs(shift2_path):
            shift2_path = os.path.join(config["_root"], shift2_path)     # 프로젝트 폴더 기준
        return read_jsonl(shift2_path)
    # [bong][2026-12-18] AR-004 판 간 상충 평가셋 — 옛 판 · 새 판이 함께 색인된 온톨로지 DB(agentic_rag_onto)에서
    if set_name == "vconf":
        vconf_path = config["eval"].get("evalset_vconf", DEFAULT_EVALSET_VCONF)
        if not os.path.isabs(vconf_path):
            vconf_path = os.path.join(config["_root"], vconf_path)       # 프로젝트 폴더 기준
        return read_jsonl(vconf_path)
    # [bong][2026-12-24] AR-018 다중 홉 평가셋 — 회사문서 · 정부문서가 함께 색인된 DB(agentic_rag_gov07)에서
    if set_name == "mhop":
        mhop_path = config["eval"].get("evalset_mhop", DEFAULT_EVALSET_MHOP)
        if not os.path.isabs(mhop_path):
            mhop_path = os.path.join(config["_root"], mhop_path)         # 프로젝트 폴더 기준
        return read_jsonl(mhop_path)
    #==============================================================
    # [bong][2026-12-17] AR-013 KoPub-VDR 평가셋 (eval kopub-import 가 만듦) — 전용 DB(agentic_rag_kopub)에서만
    #==============================================================
    if set_name == KOPUB_SET:
        kopub_path = kopub_settings(config=config)["evalset"]
        if not os.path.isabs(kopub_path):
            kopub_path = os.path.join(config["_root"], kopub_path)       # 프로젝트 폴더 기준
        return read_jsonl(kopub_path)
    #==============================================================

    v2_items = read_jsonl(config["eval"]["evalset_v2"])
    if set_name == "v2":
        return v2_items

    v2_by_id = {item["id"]: item for item in v2_items}          # id → v2 문항
    items:list = []
    for item in read_jsonl(config["eval"]["evalset_mismatch"]):
        source = v2_by_id.get(item["id"], {})
        merged = dict(item)
        merged["history"] = []                                   # 맥락은 질문 안에 녹아 있음
        merged["answerable"] = True
        merged["evidence"] = source.get("evidence", [])
        merged["reference"] = source.get("reference", "")
        items.append(merged)
    return items


#----------------------------------------------------------------------
# [bong][2026-12-01] 판정에 쓸 평가셋 이름 => mismatch 는 지금까지처럼 v2 문항(질문 · 정답)으로 판정한다
#   (판정 묶음을 v2 질문으로 만들던 동작을 그대로 두려고 — 바꾸면 이전 판정과 비교가 어긋남)
# -in : set_name = 결과 줄의 set ('v2' | 'mismatch' | 'onto')
# -out: judge_set:str
#----------------------------------------------------------------------
def judge_set_of(set_name:str)->str:
    if set_name == "mismatch":
        return "v2"
    return set_name


#----------------------------------------------------------------------
# [bong][2026-12-01] 결과 줄들에 맞는 평가 문항 => 결과 줄의 set 마다 평가셋을 읽어 id → 문항
# -in : config, rows = 결과 줄 목록 (row["set"] 이 있음, 없으면 v2)
# -out: items_by_id:dict = {id: 문항}
#----------------------------------------------------------------------
def items_for_rows(config:dict, rows:list)->dict:
    judge_sets:list = []
    for row in rows:
        judge_set = judge_set_of(row.get("set", "v2"))
        if judge_set not in judge_sets:
            judge_sets.append(judge_set)

    items_by_id:dict = {}
    for judge_set in judge_sets:
        for item in load_items(config=config, set_name=judge_set):
            items_by_id[item["id"]] = item
    return items_by_id


#----------------------------------------------------------------------
# [bong][2026-12-01] AC 판정 대상인지 => 답이 있는 문항 + judge_ac 표시가 있는 '답 없음' 문항
#   온톨로지 O025 · O026 은 "답할 수 없음" 이 정답이지만 그 이유(고교만 지원 · 별도로 정함)도 정답의 일부라 판정한다
#   (설계서 9.4-①). v2 의 '문서에 없는 질문' 은 judge_ac 가 없어 지금처럼 빠진다
# -in : row = 결과 줄, item = 평가 문항
# -out: True/False
#----------------------------------------------------------------------
def should_judge(row:dict, item:dict)->bool:
    if "error" in row:
        return False
    if row.get("answerable", True):
        return True
    return bool(item.get("judge_ac", False))


#----------------------------------------------------------------------
# [bong][2026-12-01] 결과에 나온 유형 목록 => v2 유형(TYPES)을 앞에 두고 나머지는 나온 순서대로
# -in : values = 유형 이름 목록 (중복 있음)
# -out: type_names:list
#----------------------------------------------------------------------
def types_of(values:list)->list:
    type_names:list = []
    for type_name in TYPES:
        if type_name in values:
            type_names.append(type_name)
    for type_name in values:
        if type_name and type_name not in type_names:
            type_names.append(type_name)
    return type_names


#----------------------------------------------------------------------
# [bong][2026-12-01] 정답 문서 재현율 => 정답 문서 중 주어진 경로 목록에 들어 있는 비율 (정답 문서가 없으면 None)
# -in : item = 평가 문항 (doc_paths = ["doc/…"]), paths = 검색 · 근거 문서 경로 목록 ("dataset/doc/…"), config
# -out: recall:float|None
#----------------------------------------------------------------------
def doc_recall(item:dict, paths:list, config:dict):
    doc_prefix = config["eval"]["doc_prefix"]
    gold_paths:list = []
    for path in item.get("doc_paths", []):
        gold_path = doc_prefix + path               # 색인 경로 모양으로
        if gold_path not in gold_paths:
            gold_paths.append(gold_path)
    if len(gold_paths) == 0:
        return None

    found = 0
    for gold_path in gold_paths:
        if gold_path in paths:
            found += 1
    return found / len(gold_paths)


#======================================================================
# [bong][2026-12-01] 핵심값 자동 채점 (설계서 9.4-②)
#======================================================================

# 금액 단위 → 곱할 수 (긴 것부터 맞춰야 "백만" 이 "만" 보다 먼저 잡힌다)
MONEY_UNITS = {"억": 100000000, "천만": 10000000, "백만": 1000000, "만": 10000, "천": 1000, "백": 100}
MONEY_PATTERN = re.compile(r'(\d+(?:\.\d+)?)(억|천만|백만|만|천|백)?원')   # 예: 50만원 · 2백만원 · 500000원 (공백 · 콤마는 미리 지움)


#----------------------------------------------------------------------
# 비교용 글 정리 => 공백 · 콤마를 지우고 금액은 원 단위 정수로 바꾼다
#   "50만 원" → "500000원", "500,000원" → "500000원", "2백만원" → "2000000원", "연 1 %" → "연1%"
# -in : text = '경조금은 50만 원입니다'
# -out: canonical:str = '경조금은500000원입니다'
#----------------------------------------------------------------------
def canonical_value_text(text:str)->str:
    compact_text = re.sub(r'[\s,]', '', text)        # 공백 · 천 단위 콤마 지움

    #------------------------------------------------------------------
    # 금액 하나를 원 단위 정수 글로
    #------------------------------------------------------------------
    def to_won(match)->str:
        number = float(match.group(1))
        unit = match.group(2)
        if unit:
            number = number * MONEY_UNITS[unit]
        return f'{int(round(number))}원'

    return MONEY_PATTERN.sub(to_won, compact_text)


#----------------------------------------------------------------------
# 값 하나가 글에 있는지 => 숫자로 시작 · 끝나는 값은 앞뒤에 다른 숫자가 붙어 있으면 다른 값으로 본다
#   ("3일" 은 "13일" 에 들어 있지 않다, "111" 은 "1111" 에 들어 있지 않다)
# -in : value = '3일', canonical_text = canonical_value_text(답)
# -out: True/False
#----------------------------------------------------------------------
def has_value(value:str, canonical_text:str)->bool:
    canonical_value = canonical_value_text(value)
    pattern = re.escape(canonical_value)
    if canonical_value[:1].isdigit():
        pattern = r'(?<![\d.])' + pattern            # 앞에 숫자 · 소수점이 붙으면 다른 수
    if canonical_value[-1:].isdigit():
        pattern = pattern + r'(?![\d.]\d|\d)'        # 뒤에 숫자가 이어지면 다른 수
    return re.search(pattern, canonical_text) is not None


#----------------------------------------------------------------------
# 핵심값 채점 => must_include 가 다 있고 must_not_include 가 하나도 없으면 맞음
# -in : item = 평가 문항, answer = 답 글
# -out: result:dict|None = {"ok": bool, "missing": [...], "forbidden": [...]}, 핵심값이 없는 문항은 None
#----------------------------------------------------------------------
def key_value_check(item:dict, answer:str):
    must_include = item.get("must_include") or []
    must_not_include = item.get("must_not_include") or []
    if len(must_include) == 0 and len(must_not_include) == 0:
        return None

    canonical_answer = canonical_value_text(answer or "")
    missing:list = []
    for value in must_include:
        if not has_value(value, canonical_answer):
            missing.append(value)
    forbidden:list = []
    for value in must_not_include:
        if has_value(value, canonical_answer):
            forbidden.append(value)

    is_ok = len(missing) == 0 and len(forbidden) == 0
    return {"ok": is_ok, "missing": missing, "forbidden": forbidden}


#----------------------------------------------------------------------
# 색인 documents 의 doc_id → path (프로젝트 기준 상대경로)
# [bong][2026-12-11] 세 갈래 검색([retrieve.okf].enabled)이면 OKF 개념 DB 의 문서도 더함
#   => OKF 개념 문서의 path 는 원본 파일 경로(dataset/회사문서/…)라 정답 문서 비교가 그대로 된다
# -in : config
# -option : overrides = 비교 실험 덮어쓰기 (default=None)
# -out: path_by_doc_id:dict
#----------------------------------------------------------------------
def load_doc_paths(config:dict, overrides:dict|None=None)->dict:
    client = MongoClient(config["mongo"]["uri"])
    path_by_doc_id:dict = {}

    # 1) 원본 DB 문서
    db_names:list = [config["mongo"]["db"]]

    # 2) 세 갈래 검색이면 OKF 개념 DB 문서도
    okf_config = okf_search_config(config=config, overrides=overrides)
    if okf_config["enabled"] and okf_config["source"] == "db":      # [bong][2026-12-11] nav 갈래는 DB 가 없음
        db_names.append(okf_config["db"])

    for db_name in db_names:
        for row in client[db_name].documents.find({}, {"path": 1}):
            path_by_doc_id[row["_id"]] = row.get("path", "")
    client.close()
    return path_by_doc_id


#----------------------------------------------------------------------
# 근거 포함률 => 인용문 중 글 목록 안에 들어 있는 비율 (문서에 없는 질문 · 근거 없음은 None)
# -in : item = 평가 문항, texts = ['근거 글', …]
# -out: ratio:float|None
#----------------------------------------------------------------------
def evidence_ratio(item:dict, texts:list):
    quotes = item.get("evidence") or []
    if not item.get("answerable", True) or len(quotes) == 0:
        return None
    normalized_texts = [normalize_for_match(text) for text in texts]     # 비교용으로 정리한 글
    found = 0
    for quote in quotes:
        normalized_quote = normalize_for_match(quote["quote"])
        for text in normalized_texts:
            if normalized_quote in text:
                found += 1
                break
    return found / len(quotes)


#----------------------------------------------------------------------
# 검색 결과 점수 => 정답 문서@10 · 역순위 · 근거 포함률@10 · 방해 문서 수
# -in : item, hits = [{"doc_id","text"}, …] (순위 순), path_by_doc_id, config
# -out: scores:dict
#----------------------------------------------------------------------
def score_hits(item:dict, hits:list, path_by_doc_id:dict, config:dict)->dict:
    doc_prefix = config["eval"]["doc_prefix"]
    distractor_prefix = config["eval"]["distractor_prefix"]
    gold_paths = {doc_prefix + path for path in item.get("doc_paths", [])}   # 정답 문서 경로들

    first_rank = None
    distractor_count = 0
    for position, hit in enumerate(hits):
        hit_path = path_by_doc_id.get(hit["doc_id"], "")
        if hit_path in gold_paths and first_rank is None:
            first_rank = position + 1
        if hit_path.startswith(distractor_prefix):
            distractor_count += 1

    scores = {"distractors": distractor_count}
    if len(gold_paths) == 0:
        return scores
    # [bong][2026-12-01] 정답 문서 중 상위 10 에 든 비율 (doc_hit 은 첫 정답 문서만 봄 — 다중 홉 · 열거는 다 있어야 함)
    hit_paths = [path_by_doc_id.get(hit["doc_id"], "") for hit in hits]    # 검색된 청크의 문서 경로
    scores["doc_recall"] = doc_recall(item=item, paths=hit_paths, config=config)
    scores["doc_hit"] = 1 if first_rank is not None else 0
    scores["rr"] = 1.0 / first_rank if first_rank is not None else 0.0
    hit_texts = [hit["text"] for hit in hits]                   # 검색된 청크 글
    scores["evidence_hits"] = evidence_ratio(item, hit_texts)
    #==============================================================
    # [bong][2026-12-17] AR-013 정답 쪽(gold_pages)이 있는 문항만 페이지 적중을 더함
    #   => v2 등 다른 평가셋은 page_hits 가 {} 를 돌려 결과 키가 예전과 똑같다 (FR-008 · SC-003)
    #==============================================================
    if item.get("gold_pages"):
        page_config = kopub_settings(config=config)
        scores.update(page_hits(item=item, hits=hits, ks=page_config["page_ks"], path_by_doc_id=path_by_doc_id,
                                doc_prefix=doc_prefix, match=page_config["page_match"]))
    #==============================================================
    return scores


#----------------------------------------------------------------------
# 평균 (None 은 뺌)
#----------------------------------------------------------------------
def mean(values:list):
    clean = [value for value in values if value is not None]    # None 뺀 값
    if len(clean) == 0:
        return None
    return sum(clean) / len(clean)


#----------------------------------------------------------------------
# 분위수 (선형 보간)
# -in : values, p = 0.9
#----------------------------------------------------------------------
def quantile(values:list, p:float):
    clean = sorted(value for value in values if value is not None)
    if len(clean) == 0:
        return None
    position = (len(clean) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    return clean[lower] + (clean[upper] - clean[lower]) * (position - lower)


#----------------------------------------------------------------------
# 판정자에게 보낼 질문 => 멀티턴이면 "[이전 대화] … [현재 질문] …" (DecideRAG judge_question 과 같음)
# -in : item
# -out: text:str
#----------------------------------------------------------------------
def judge_question(item:dict)->str:
    history = item.get("history") or []
    if len(history) == 0:
        return item["question"]
    lines:list = []
    for turn in history:
        lines.append(f'사용자: {turn["q"]}\n도우미: {turn["a"]}')
    return "[이전 대화]\n" + "\n".join(lines) + f'\n[현재 질문] {item["question"]}'


#======================================================================
# run — 평가셋 돌리기
#======================================================================

#----------------------------------------------------------------------
# 평가 실행 (이어서 하기 — 이미 성공한 id 는 건너뜀)
# -in : config, set_name = 'v2' | 'mismatch', name = 결과 이름
# -option : limit = 문항 수 제한 (0=전부), generate = 답 생성까지, overrides = 설정 덮어쓰기, recorder
# -out: path:str = 결과 파일
#----------------------------------------------------------------------
# [bong][2026-12-16] AR-010 -option : stream_check = True 면 사건 콜백으로 화면 정리기(StreamFilter)를 돌려
#           "화면 마지막 답 = 저장된 답" 을 문항마다 확인 (결과 줄 stream_check, 요약 stream_mismatch) (default=False)
async def run_eval(config:dict, set_name:str, name:str, limit:int=0, generate:bool=True,
                   overrides:dict|None=None, recorder=None, mode:str="simple", stream_check:bool=False)->str:
    runs_dir = config["eval"]["runs_dir"]
    os.makedirs(runs_dir, exist_ok=True)
    out_path = os.path.join(runs_dir, f'{name}.jsonl')

    # 1) 이미 한 문항 (오류 줄은 다시)
    done_rows = [row for row in read_jsonl(out_path) if "error" not in row]   # 성공한 줄만
    done_ids = {row["id"] for row in done_rows}
    with open(out_path, "w", encoding="utf-8") as f:
        for row in done_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    items = load_items(config=config, set_name=set_name)
    if limit > 0:
        items = items[:limit]
    path_by_doc_id = load_doc_paths(config, overrides=overrides)   # [bong][2026-12-11] 세 갈래면 OKF DB 문서도

    kwargs = {}
    if recorder is not None:
        kwargs["recorder"] = recorder
    overrides = eval_version_overrides(config=config, set_name=set_name, overrides=overrides)   # [bong][2026-12-16] AR-003
    pipeline = Pipeline.from_config(config, overrides=overrides, **kwargs)
    print(f'*평가:{set_name} {len(items)}문항 (이미 {len(done_ids)}) → {out_path}')

    start_time = time.time()
    try:
        for position, item in enumerate(items):
            if item["id"] in done_ids:
                continue
            row = await evaluate_item(pipeline=pipeline, item=item, set_name=set_name, name=name,
                                      generate=generate, path_by_doc_id=path_by_doc_id, config=config, mode=mode,
                                      stream_check=stream_check)      # [bong][2026-12-16] AR-010
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

            # 진행 한 줄
            total_ms = row.get("timings_ms", {}).get("total", 0)
            elapsed_min = (time.time() - start_time) / 60
            print(f'\t[{position + 1}/{len(items)}] {item["id"]} {item.get("type", "")} '
                  f'doc@10={row.get("doc_hit")} 근거={row.get("evidence_final")} 거절={row.get("refused")} '
                  f'{total_ms / 1000:.1f}초 (경과 {elapsed_min:.1f}분){" 오류:" + row["error"] if "error" in row else ""}',
                  flush=True)
    finally:
        await pipeline.aclose()

    return out_path


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-003 평가 판 기준일 고정 => [eval.version_today] 에 이 평가셋 날짜가 있으면 [retrieve].version_today 로
#   => 평가셋을 만든 날 기준으로 판 상태를 보게 해서, 실행 날짜가 바뀌어도 같은 판이 걸러진다 (spec SC-004 · plan 결정 5)
#   => 설정 파일이나 --override 로 version_today 를 이미 줬으면 그 값을 그대로 쓴다
# -in : config, set_name = 'onto', overrides = {"retrieve": {...}} 또는 None
# -out: overrides:dict (복사본 — 받은 dict 는 바꾸지 않음)
#----------------------------------------------------------------------
# 설정에 [eval.version_today] 가 없을 때 쓰는 기본 기준일 — 평가셋을 만든 날 (onto 는 2026-12-01 에 만듦)
#   => 설정 파일 없이도 평가 결과가 실행 날짜에 따라 바뀌지 않게 함
DEFAULT_EVAL_VERSION_TODAY = {"onto": "2026-12-01", "vconf": "2026-12-01"}   # [bong][2026-12-18] AR-004 vconf 도 onto 와 같은 날


def eval_version_overrides(config:dict, set_name:str, overrides:dict|None)->dict:
    result:dict = {}
    for section_name, values in (overrides or {}).items():
        result[section_name] = dict(values)

    fixed_dates = config.get("eval", {}).get("version_today", DEFAULT_EVAL_VERSION_TODAY)   # {"onto": "2026-12-01", …} (설정에 없으면 기본값)
    fixed_date = fixed_dates.get(set_name, "")
    retrieve_values = result.get("retrieve", {})
    already_set = bool(retrieve_values.get("version_today") or config.get("retrieve", {}).get("version_today"))
    if fixed_date and not already_set:
        result.setdefault("retrieve", {})["version_today"] = fixed_date
        print(f'*판 기준일 고정:{fixed_date} ([eval.version_today].{set_name})')
    return result


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-005 결과 줄에 근거 글을 저장할지 => [eval].save_evidence_text (설정에 없으면 켬)
#   => 문항당 수 KB (v2 100문항이면 수백 KB). 끄면 그 결과로는 eval ragas 를 못 돌린다
# -in : config
# -out: enabled:bool
#----------------------------------------------------------------------
DEFAULT_SAVE_EVIDENCE_TEXT = True      # 설정 파일에 키가 없을 때 (config/ 가 아직 커밋 전이라 코드 기본값으로도 돌게)


def save_evidence_text_enabled(config:dict)->bool:
    eval_config = config.get("eval", {})
    return bool(eval_config.get("save_evidence_text", DEFAULT_SAVE_EVIDENCE_TEXT))


#----------------------------------------------------------------------
# 문항 하나 평가
# -out: row:dict = 결과 한 줄
#----------------------------------------------------------------------
async def evaluate_item(pipeline:Pipeline, item:dict, set_name:str, name:str, generate:bool,
                        path_by_doc_id:dict, config:dict, mode:str="simple", stream_check:bool=False)->dict:
    row = {"id": item["id"], "set": set_name, "type": item.get("type", ""), "answerable": item.get("answerable", True)}
    #==============================================================
    # [bong][2026-12-16] AR-010 --stream-check — 콜백을 줄 때만 스트리밍 경로 (안 주면 지금과 같은 경로)
    #==============================================================
    checker = None
    ask_kwargs:dict = {}
    if stream_check:
        evidence_line = bool((config.get("generate") or {}).get("evidence_line", False))
        checker = StreamCheck(evidence_line=evidence_line)
        ask_kwargs["on_event"] = checker.on_event
    #==============================================================
    try:
        result = await pipeline.ask(item["question"], history=item.get("history") or [], kind="eval", mode=mode,
                                    run_fields={"eval": {"name": name, "set": set_name, "id": item["id"]}, "keep": True},
                                    generate=generate, **ask_kwargs)
    except Exception as e:
        row["error"] = f'{type(e).__name__}: {e}'[:500]
        return row

    if result.get("error"):
        row["error"] = result["error"]

    # 검색 점수 (리랭커 뒤 상위 10)
    row.update(score_hits(item=item, hits=result["hits"], path_by_doc_id=path_by_doc_id, config=config))

    # 최종 근거 점수 (Generate 에 들어간 글)
    evidence_texts = [evidence["text"] for evidence in result["evidence"]]   # 근거 글
    row["evidence_final"] = evidence_ratio(item, evidence_texts)
    row["evidence_docs"] = [path_by_doc_id.get(evidence["doc_id"], "") for evidence in result["evidence"]]
    row["doc_recall_final"] = doc_recall(item=item, paths=row["evidence_docs"], config=config)   # [bong][2026-12-01] 최종 근거의 정답 문서 재현율
    # [bong][2026-12-16] AR-005 최종 근거 글 저장 — 평가 뒤 eval ragas 가 검색 · 답변을 다시 하지 않고 이 글로 채점 (FR-005b)
    if save_evidence_text_enabled(config):
        row["evidence_texts"] = evidence_texts

    row.update({
        "run_id": result["run_id"], "query": result["query"], "answer": result["answer"], "refused": result["refused"],
        "citations": [citation["eid"] for citation in result["citations"]],
        "hit_ids": [hit["chunk_id"] for hit in result["hits"]],
        "judged": result["judged"], "evidence_ids": [evidence["chunk_ids"] for evidence in result["evidence"]],
        "timings_ms": result["timings_ms"], "stage_timings_ms": result.get("stage_timings_ms", {}),   # [bong][2026-12-01] auto simple 경로엔 없음
        "counts": result["counts"], "degraded": result["degraded"],
        # [bong][2026-12-01] complex 경로 기록
        "mode": mode, "rounds": result.get("rounds", 1), "sufficient": result.get("sufficient"),
        "p_sufficient": result.get("p_sufficient"), "rounds_trace": result.get("rounds_trace"),
        "next_question": result.get("next_question"),       # [bong][2026-12-24] AR-018 다음 질문 기록 (끔이면 None)
        "reasoning": result.get("reasoning"), "calc_warnings": result.get("calc_warnings", []),
        "conflicts": result.get("conflicts", []), "notes": result.get("notes"),
        # [bong][2026-12-01] auto 경로 기록
        "route": result.get("route"), "qtype": result.get("qtype"), "chitchat_p": result.get("chitchat_p"),
        "p_j4": result.get("p_j4"), "route_upgraded": result.get("route_upgraded", False),
        "upgrade_reason": result.get("upgrade_reason"), "verify": result.get("verify"),
        "refusal_retry": result.get("refusal_retry"),          # [bong][2026-12-01] 4회차
        # [bong][2026-12-18] AR-015 앞 대화 없이 다시 답하기(시도했을 때만 값) · 사전이 붙인 추가 질의(사전 켬일 때만 값)
        "history_free_retry": result.get("history_free_retry"),
        "term_queries": result.get("term_queries"),
        # [bong][2026-12-17] 멀티턴 주제 바뀜 — 후속 판정 확률 · 앞 질문 붙임 · 답 생성에서 앞 대화 뺌
        "follow_up_p": result.get("follow_up_p"), "history_used": result.get("history_used"),
        "history_dropped": result.get("history_dropped", False),
        "graph": result.get("graph"),                          # [bong][2026-12-02] 온톨로지 2단계 — 그래프 사실 수 · 신호 · 기준일 (켰을 때만)
        "evidence_sources": [evidence.get("source", "search") for evidence in result["evidence"]],   # [bong][2026-12-02] search | graph
        # [bong][2026-12-16] AR-003 판 필터 — 방식 · 기준일 · 출처 · 걸러진 문서, 근거마다 판 표시
        "version": result.get("version"),
        "evidence_versions": [evidence.get("version", "") for evidence in result["evidence"]],
    })
    # [bong][2026-12-16] AR-010 화면 답 = 저장 답 확인 결과 (mismatch 0 · screen_equals True 여야 정상)
    if checker is not None:
        row["stream_check"] = checker.summary(final_answer=result["answer"])
    return row


#======================================================================
# [bong][2026-12-09] nav — OKF 번들 목차 · 링크 탐색으로 답하기 (OKF/plan/OKF_nav_설계서_20261209.md)
# => 검색 파이프라인 대신 arag_okf.OkfNavigator 를 부르고, 결과 줄은 run 과 같은 필드로 쓴다
#    (그래서 packets · score · report 를 그대로 쓴다)
#======================================================================

#----------------------------------------------------------------------
# 탐색기 만들기 => [okf] 첫 번들 · [okf.nav] 설정 · [llm] qwen4 · [generate] 답 프롬프트
# -in : config
# -out: (navigator, llm)
#----------------------------------------------------------------------
def make_navigator(config:dict):
    from arag_adapters import OpenAICompatLLM
    from arag_generate import fill_refusal_text
    from arag_okf.navigate import NavConfig, OkfNavigator
    from arag_okf.okfdll import configure_from_config

    configure_from_config(config)          # [bong][2026-12-10] 번들은 OKF-WikiBuilder DLL 로 읽음 ([okf.dll])
    okf_config = config.get("okf", {})
    nav_section = dict(okf_config.get("nav", {}))
    assert len(okf_config.get("bundles", [])) > 0, f'[okf].bundles is empty'
    bundle_root = os.path.normpath(os.path.join(config["_root"], okf_config["bundles"][0]))

    nav_config = NavConfig(
        max_rounds=nav_section.get("max_rounds", 3),
        max_open_per_round=nav_section.get("max_open_per_round", 5),
        max_files=nav_section.get("max_files", 12),
        file_chars=nav_section.get("file_chars", 4000),
        round_chars=nav_section.get("round_chars", 16000),
        history_turns=config["generate"].get("history_turns", 2),          # 기준 답 쓰기와 같게
        answer_max_tokens=config["generate"].get("max_tokens", 600),
        src_prefixes=list(okf_config.get("src_prefixes", [])),
        include_deprecated=okf_config.get("include_deprecated", True))

    llm_config = config["llm"]
    llm = OpenAICompatLLM(url=llm_config["url"], model=llm_config["model"], concurrency=llm_config["concurrency"],
                          temperature=llm_config["temperature"], supports_json_schema=llm_config["json_schema"],
                          timeout_sec=llm_config["timeout_sec"], name="qwen_large")
    system_prompt = fill_refusal_text(config["generate"].get("system_prompt", ""))   # 기준과 같은 q2 답 프롬프트
    navigator = OkfNavigator(bundle_root=bundle_root, bundle_name=os.path.basename(bundle_root), llm=llm,
                             answer_system_prompt=system_prompt, nav_config=nav_config)
    return navigator, llm


#----------------------------------------------------------------------
# 탐색 평가 실행 (이어서 하기 — 이미 성공한 id 는 건너뜀)
# -in : config, set_name = 'v2', name = 'okfnav_v2'
# -option : limit = 문항 수 제한 (0=전부)
# -out: path:str = 결과 파일
#----------------------------------------------------------------------
async def run_eval_nav(config:dict, set_name:str, name:str, limit:int=0)->str:
    runs_dir = config["eval"]["runs_dir"]
    os.makedirs(runs_dir, exist_ok=True)
    out_path = os.path.join(runs_dir, f'{name}.jsonl')

    # 1) 이미 한 문항 (오류 줄은 다시)
    done_rows = [row for row in read_jsonl(out_path) if "error" not in row]
    done_ids = {row["id"] for row in done_rows}
    with open(out_path, "w", encoding="utf-8") as f:
        for row in done_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    items = load_items(config=config, set_name=set_name)
    if limit > 0:
        items = items[:limit]
    navigator, llm = make_navigator(config)
    print(f'*탐색 평가:{set_name} {len(items)}문항 (이미 {len(done_ids)}) → {out_path}')
    print(f'*번들:{navigator.bundle_name} 보이는 개념 {len(navigator.visible)}개 · 목차 {len(navigator.catalog_text)}자')

    start_time = time.time()
    try:
        for position, item in enumerate(items):
            if item["id"] in done_ids:
                continue
            row = await evaluate_item_nav(navigator=navigator, item=item, set_name=set_name, config=config)
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

            total_ms = row.get("timings_ms", {}).get("total", 0)
            elapsed_min = (time.time() - start_time) / 60
            opened_count = len(row.get("nav", {}).get("opened", []))
            print(f'\t[{position + 1}/{len(items)}] {item["id"]} {item.get("type", "")} '
                  f'doc@10={row.get("doc_hit")} 근거={row.get("evidence_final")} 거절={row.get("refused")} '
                  f'연파일={opened_count} 호출={row.get("counts", {}).get("qwen_large")} '
                  f'{total_ms / 1000:.1f}초 (경과 {elapsed_min:.1f}분){" 오류:" + row["error"] if "error" in row else ""}',
                  flush=True)
    finally:
        await llm.aclose()
    return out_path


#----------------------------------------------------------------------
# 탐색으로 문항 하나 평가 => run 과 같은 필드 + nav
# -out: row:dict
#----------------------------------------------------------------------
async def evaluate_item_nav(navigator, item:dict, set_name:str, config:dict)->dict:
    row = {"id": item["id"], "set": set_name, "type": item.get("type", ""), "answerable": item.get("answerable", True)}
    try:
        result = await navigator.ask(question=item["question"], history=item.get("history") or [])
    except Exception as e:
        row["error"] = f'{type(e).__name__}: {e}'[:500]
        return row

    # 연 파일 = 검색 결과 자리 (연 순서), 문서 경로는 개념의 원본 경로
    path_by_doc_id = {evidence["concept_id"]: evidence["path"] for evidence in result["evidence"]}
    hits = [{"doc_id": evidence["concept_id"], "text": evidence["text"]} for evidence in result["evidence"]]
    row.update(score_hits(item=item, hits=hits, path_by_doc_id=path_by_doc_id, config=config))

    evidence_texts = [evidence["text"] for evidence in result["evidence"]]
    row["evidence_final"] = evidence_ratio(item, evidence_texts)
    row["evidence_docs"] = [evidence["path"] for evidence in result["evidence"]]
    row["doc_recall_final"] = doc_recall(item=item, paths=row["evidence_docs"], config=config)
    if save_evidence_text_enabled(config):     # [bong][2026-12-16] AR-005 근거 글 저장 (eval ragas 용)
        row["evidence_texts"] = evidence_texts
    row.update({
        "run_id": "", "query": item["question"], "answer": result["answer"], "refused": result["refused"],
        "citations": sorted(set(re.findall(r"E\d+", result["answer"]))),
        "hit_ids": [evidence["concept_id"] for evidence in result["evidence"]],
        "evidence_ids": [[evidence["concept_id"]] for evidence in result["evidence"]],
        "timings_ms": result["timings_ms"], "stage_timings_ms": {}, "counts": result["counts"], "degraded": [],
        "mode": "nav", "rounds": result["nav"]["rounds"], "route": "nav", "nav": result["nav"],
        "evidence_sources": ["nav"] * len(result["evidence"]),
    })
    return row


#======================================================================
# report — 지표
#======================================================================

#----------------------------------------------------------------------
# 결과 파일 → 지표 dict
# -in : config, name
# -out: summary:dict
#----------------------------------------------------------------------
def report(config:dict, name:str)->dict:
    #==============================================================
    # [bong][2026-12-24] 오류 줄은 지표에서 빼되 몇 개인지 요약에 남김 (예전에는 늘 0 이라 빠진 문항이 안 보였음)
    #   => errors 가 0 이 아니면 같은 이름으로 eval run 을 다시 돌려 그 문항만 다시 잰다
    #==============================================================
    rows:list = []                  # 성공한 줄 (지표를 내는 문항)
    error_count:int = 0             # 오류 줄 수 (검색 · 생성 실패, 예외)
    for row in read_jsonl(os.path.join(config["eval"]["runs_dir"], f'{name}.jsonl')):
        if "error" in row:
            error_count += 1
        else:
            rows.append(row)
    #==============================================================
    answerable = [row for row in rows if row["answerable"]]          # 답이 있는 문항
    unanswerable = [row for row in rows if not row["answerable"]]    # 문서에 없는 문항

    summary = {"name": name, "count": len(rows), "errors": error_count}
    summary["doc_hit@10"] = mean([row.get("doc_hit") for row in answerable])
    summary["mrr"] = mean([row.get("rr") for row in answerable])
    summary["evidence@10"] = mean([row.get("evidence_hits") for row in answerable])
    summary["evidence_final"] = mean([row.get("evidence_final") for row in answerable])
    summary["distractors@10"] = mean([row.get("distractors") for row in rows])

    #==============================================================
    # [bong][2026-12-01] 정답 문서 재현율 · 핵심값 정확도 (온톨로지통합 설계서 9.3 · 9.4)
    # => 이전 실행 결과에도 쓸 수 있게 결과 줄(evidence_docs · answer)과 평가 문항으로 여기서 다시 계산한다
    #==============================================================
    items_by_id = items_for_rows(config=config, rows=rows)
    summary["doc_recall@10"] = mean([row.get("doc_recall") for row in answerable])
    final_recalls:list = []
    key_checks:dict = {}
    for row in rows:
        item = items_by_id.get(row["id"])
        if item is None:
            continue
        if row["answerable"] and row.get("evidence_docs") is not None:
            final_recalls.append(doc_recall(item=item, paths=row["evidence_docs"], config=config))
        key_check = key_value_check(item=item, answer=row.get("answer", ""))
        if key_check is not None:
            key_checks[row["id"]] = key_check
    summary["doc_recall_final"] = mean(final_recalls)
    if len(key_checks) > 0:
        summary["key_value_acc"] = mean([1.0 if check["ok"] else 0.0 for check in key_checks.values()])
        summary["key_value_count"] = len(key_checks)
        failed_checks:dict = {}
        for item_id, check in key_checks.items():
            if not check["ok"]:
                failed_checks[item_id] = {"missing": check["missing"], "forbidden": check["forbidden"]}
        summary["key_value_failed"] = failed_checks
    #==============================================================

    refused_answerable = [row["refused"] for row in answerable if row.get("refused") is not None]
    refused_unanswerable = [row["refused"] for row in unanswerable if row.get("refused") is not None]
    summary["refused_answerable"] = mean([1.0 if value else 0.0 for value in refused_answerable])
    summary["refused_unanswerable"] = mean([1.0 if value else 0.0 for value in refused_unanswerable])

    # 유형별 근거 포함률 — [bong][2026-12-01] 결과에 나온 유형 모두 (온톨로지 유형 포함) + 정답 문서 재현율
    for type_name in types_of([row["type"] for row in answerable]):
        typed = [row for row in answerable if row["type"] == type_name]
        summary[f'evidence_final.{type_name}'] = mean([row.get("evidence_final") for row in typed])
        summary[f'doc_recall@10.{type_name}'] = mean([row.get("doc_recall") for row in typed])

    # 시간 (초) · 호출
    for stage_name in ["total", "retrieve", "analyze", "summarize", "aggregate", "reason", "replan", "generate"]:
        values = [row["timings_ms"].get(stage_name) for row in rows]
        seconds = [value / 1000 for value in values if value is not None]
        summary[f'{stage_name}_mean_s'] = mean(seconds)
        summary[f'{stage_name}_p90_s'] = quantile(seconds, 0.9)
    summary["jev_calls_mean"] = mean([row["counts"]["jev"] for row in rows])
    summary["qwen_calls_mean"] = mean([row["counts"]["qwen_large"] for row in rows])
    # [bong][2026-12-01] complex 경로 지표
    summary["qwen_small_calls_mean"] = mean([row["counts"].get("qwen_small", 0) for row in rows])
    summary["rounds_mean"] = mean([row.get("rounds", 1) for row in rows])
    rounds_hist:dict = {}
    for row in rows:
        rounds_key = str(row.get("rounds", 1))
        rounds_hist[rounds_key] = rounds_hist.get(rounds_key, 0) + 1
    summary["rounds_hist"] = rounds_hist
    sufficient_values = [row.get("sufficient") for row in answerable if row.get("sufficient") is not None]
    summary["sufficient_answerable"] = mean([1.0 if value else 0.0 for value in sufficient_values])
    summary["calc_warnings"] = sum(len(row.get("calc_warnings") or []) for row in rows)
    summary["conflicts"] = sum(len(row.get("conflicts") or []) for row in rows)
    # [bong][2026-12-01] auto 경로 지표 — 경로 분포 · 올림 · 검증
    route_hist:dict = {}
    for row in rows:
        route_key = str(row.get("route"))
        route_hist[route_key] = route_hist.get(route_key, 0) + 1
    summary["route_hist"] = route_hist
    summary["route_upgraded"] = sum(1 for row in rows if row.get("route_upgraded"))
    verify_rows = [row["verify"] for row in rows if row.get("verify") and row["verify"].get("verdict") != "skipped"]
    summary["verify_fail"] = sum(1 for verify in verify_rows if verify.get("verdict") == "fail")
    summary["verify_checked"] = len(verify_rows)
    #==============================================================
    # [bong][2026-12-17] AR-011 polarity 를 켠 run 에만 — 걸린 문장 중 모순 · 미지지 수, 모순 문장이 있는 문항 수
    #==============================================================
    polarity_rows = [verify for verify in verify_rows if "contradicted" in verify]    # polarity 켬으로 검증한 문항만
    if len(polarity_rows) > 0:
        contradict_count = 0
        unsupported_count = 0
        for verify in polarity_rows:
            for sentence_row in verify.get("sentences") or []:
                if sentence_row.get("polarity") == "contradict":
                    contradict_count += 1
                elif sentence_row.get("polarity") == "unsupported":
                    unsupported_count += 1
        failed_count = contradict_count + unsupported_count
        summary["verify_polarity_checked"] = len(polarity_rows)
        summary["verify_contradict"] = contradict_count
        summary["verify_unsupported"] = unsupported_count
        summary["verify_contradict_ratio"] = (contradict_count / failed_count) if failed_count > 0 else 0.0
        summary["verify_contradict_items"] = sum(1 for verify in polarity_rows if len(verify.get("contradicted") or []) > 0)
    #==============================================================
    #==============================================================
    # [bong][2026-12-18] AR-012 conformal 거르기를 실제로 적용한 run 에만 — 문장 유지율 · 빈 응답률 (spec FR-011)
    #   => 문장 유지율 = 남은 문장 수 합 / 검사한 문장 수 합, 빈 응답률 = 전부 걸러진 문항 / 적용 문항
    #   => 적용 안 됨(보정 끔 등, applied=False) 문항은 세지 않음 — 그런 run 은 키를 아예 안 넣음
    #==============================================================
    conformal_records:list = []
    for verify in verify_rows:
        conformal_record = verify.get("conformal") or {}
        if conformal_record.get("applied"):
            conformal_records.append(conformal_record)
    if len(conformal_records) > 0:
        checked_total = 0
        kept_total = 0
        empty_count = 0
        refused_count = 0
        for conformal_record in conformal_records:
            checked_total += conformal_record.get("checked", 0)
            kept_total += conformal_record.get("kept", 0)
            if conformal_record.get("empty"):
                empty_count += 1
            if conformal_record.get("refused_empty"):
                refused_count += 1
        summary["conformal_applied"] = len(conformal_records)
        summary["conformal_keep_rate"] = (kept_total / checked_total) if checked_total > 0 else 0.0
        summary["conformal_empty_rate"] = empty_count / len(conformal_records)
        summary["conformal_refused"] = refused_count
    #==============================================================
    #==============================================================
    # [bong][2026-12-18] AR-015 앞 대화 없이 다시 답하기 — 시도 · 답함 수 (시도한 문항이 있는 run 에만 키를 넣음)
    #   => 사전 추가 질의가 붙은 문항 수도 (사전 켬 run 에만)
    #==============================================================
    history_free_tried = 0
    history_free_answered = 0
    term_query_rows = 0
    for row in rows:
        history_free_record = row.get("history_free_retry") or {}
        if history_free_record.get("tried"):
            history_free_tried += 1
        if history_free_record.get("answered"):
            history_free_answered += 1
        if row.get("term_queries"):
            term_query_rows += 1
    if history_free_tried > 0:
        summary["history_free_tried"] = history_free_tried
        summary["history_free_answered"] = history_free_answered
    if term_query_rows > 0:
        summary["term_query_items"] = term_query_rows
    #==============================================================
    summary["evidence_tokens_mean"] = mean([row["counts"]["evidence_tokens"] for row in rows])
    summary["tokens_in_mean"] = mean([row["counts"]["tokens_in_large"] for row in rows
                                      if row["counts"]["qwen_large"] > 0])
    summary["tokens_out_mean"] = mean([row["counts"]["tokens_out_large"] for row in rows
                                       if row["counts"]["qwen_large"] > 0])
    summary["degraded"] = sum(1 for row in rows if row.get("degraded"))
    #==============================================================
    # [bong][2026-12-16] AR-010 --stream-check 요약 (그 옵션으로 돌린 run 에만)
    #==============================================================
    stream_rows = [row["stream_check"] for row in rows if row.get("stream_check")]   # 확인한 문항만
    if len(stream_rows) > 0:
        summary["stream_checked"] = len(stream_rows)
        summary["stream_mismatch"] = sum(1 for check in stream_rows if check.get("mismatch"))
        summary["stream_screen_equals"] = sum(1 for check in stream_rows if check.get("screen_equals"))
        reset_hist:dict = {}
        for check in stream_rows:
            for reason in check.get("resets") or []:
                reset_hist[reason] = reset_hist.get(reason, 0) + 1
        summary["stream_resets"] = reset_hist
        summary["stream_fallback"] = sum(1 for check in stream_rows if "stream_fallback" in (check.get("degraded") or []))
    #==============================================================

    # Answer Correctness (score 를 돌렸으면)
    ac_path = os.path.join(config["eval"]["runs_dir"], f'{name}.ac.json')
    if os.path.isfile(ac_path):
        with open(ac_path, encoding="utf-8") as f:
            summary["ac"] = json.load(f)["summary"]

    #==============================================================
    # [bong][2026-12-16] AR-005 RAGAS (eval ragas 를 돌렸으면) — AC 옆 참고 지표, 채점 모델마다 따로
    #==============================================================
    ragas_summaries = load_ragas_summaries(runs_dir=config["eval"]["runs_dir"], name=name)
    if len(ragas_summaries) > 0:
        summary["ragas"] = ragas_summaries
    #==============================================================
    return summary


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-005 RAGAS 요약 파일 읽기 => <이름>.ragas.<채점모델>[.<꼬리표>].json 을 모두
# -in : runs_dir = 'eval/runs', name = 'r1'
# -out: summaries:dict = {"qwen3.8-27b-4bit": {"context_precision": 0.8, …, "judge_model": …, "null_count": …}}
#----------------------------------------------------------------------
def load_ragas_summaries(runs_dir:str, name:str)->dict:
    summaries:dict = {}
    if not os.path.isdir(runs_dir):
        return summaries

    prefix = f'{name}.ragas.'
    for file_name in sorted(os.listdir(runs_dir)):
        is_summary_file = file_name.startswith(prefix) and file_name.endswith(".json")
        if not is_summary_file:
            continue
        label = file_name[len(prefix):-len(".json")]       # 'qwen3.8-27b-4bit' 또는 'qwen3.8-27b-4bit.t2'
        with open(os.path.join(runs_dir, file_name), encoding="utf-8") as f:
            data = json.load(f)
        summaries[label] = data.get("summary", {})
    return summaries


#======================================================================
# search — 검색 방식 비교 (생성 없이)
#======================================================================

#----------------------------------------------------------------------
# 검색 방식 비교 => 방식마다 Retrieve 블록만 돌려 점수
# -in : config, set_name, name
# -option : variants = 방식 이름 목록 (default=SEARCH_VARIANTS 전부)
#           [bong][2026-12-16] AR-009 '<방식>@<분석기>' 도 받음 (variant_overrides)
# -option : dump_candidates = [bong][2026-12-16] AR-009 True 면 갈래 정보 · 후보 · 리랭커 점수를
#           eval/runs/<name>.candidates.jsonl 로 (방식 1개만, default=False → variants 기본 ['hybrid_1_1+rerank'])
# -out: summary:dict = {방식: {"doc_hit@10", "mrr", "evidence@10", "distractors@10", "ms_mean"}}
#----------------------------------------------------------------------
async def run_search_compare(config:dict, set_name:str, name:str, variants:list|None=None,
                             dump_candidates:bool=False)->dict:
    from arag_retrieve import RetrieveInput

    if variants is None or len(variants) == 0:
        variants = list(SEARCH_VARIANTS.keys())
        if dump_candidates:
            variants = ["hybrid_1_1+rerank"]          # [bong][2026-12-16] 후보 내보내기는 운영과 같은 방식 하나로
    assert not dump_candidates or len(variants) == 1, f'dump_candidates 는 방식 1개만:{variants}'
    for variant_name in variants:
        variant_overrides(variant_name)               # [bong][2026-12-16] 이름이 틀리면 돌리기 전에 멈춤
    #==============================================================
    # [bong][2026-12-17] AR-013 kopub 은 전용 DB 에서만 (운영 DB 보호, FR-003) — cli 가 먼저 막지만 직접 부를 때도
    #==============================================================
    is_kopub = set_name == KOPUB_SET
    if is_kopub and not kopub_db_allowed(db_name=config["mongo"]["db"], config=config):
        raise ValueError(f'kopub 평가는 {kopub_settings(config=config)["db"]}(또는 그 이름_꼬리) DB 에서만:{config["mongo"]["db"]}')
    #==============================================================
    items = load_items(config=config, set_name=set_name)
    answerable_items = [item for item in items if item.get("answerable", True)]   # 답 있는 문항만
    path_by_doc_id = load_doc_paths(config)
    history_count = config["retrieve"].get("history_queries", 2)

    # [bong][2026-12-16] AR-009 후보 내보내기 파일 (처음부터 새로)
    dump_file = None
    if dump_candidates:
        os.makedirs(config["eval"]["runs_dir"], exist_ok=True)
        dump_path = os.path.join(config["eval"]["runs_dir"], f'{name}.candidates.jsonl')
        dump_file = open(dump_path, "w", encoding="utf-8")

    #==============================================================
    # [bong][2026-12-17] AR-013 kopub — 색인 성공 문서(색인 실패 문항 분리용) · 문항별 페이지 기록 파일(처음부터 새로)
    #==============================================================
    ok_paths:set = set()
    pages_file = None
    if is_kopub:
        ok_paths, _ = load_indexed_paths(config=config)
        os.makedirs(config["eval"]["runs_dir"], exist_ok=True)
        pages_path = os.path.join(config["eval"]["runs_dir"], f'{name}.kopub_pages.jsonl')
        pages_file = open(pages_path, "w", encoding="utf-8")
    #==============================================================

    summary:dict = {}
    for variant_name in variants:
        retrieve_overrides = variant_overrides(variant_name)          # [bong][2026-12-16] AR-009 분석기 변형 포함
        if dump_candidates:
            retrieve_overrides["keep_branches"] = True                # 갈래 정보 · 후보를 출력에 담게
        pipeline = Pipeline.from_config(config, overrides={"retrieve": retrieve_overrides})
        scores_list:list = []
        elapsed_list:list = []
        rerank_ms_list:list = []                                      # [bong][2026-12-16] 리랭커 단계 ms
        try:
            for item in answerable_items:
                query_text = make_query_text(item["question"], item.get("history") or [], history_count)
                start_time = time.perf_counter()
                output = await pipeline.retrieve.run(RetrieveInput(queries=[query_text], groups=["all"]))
                elapsed_list.append((time.perf_counter() - start_time) * 1000)
                rerank_ms_list.append(output.timings_ms.get("rerank"))
                hits = [{"doc_id": hit.doc_id, "text": hit.text} for hit in output.hits]   # 점수 계산용 모양
                #==============================================================
                # [bong][2026-12-17] AR-013 정답 쪽이 있는 문항이면 청크 쪽 범위도 넘김 (다른 평가셋은 hits 모양 그대로)
                #==============================================================
                if item.get("gold_pages"):
                    for hit_row, hit in zip(hits, output.hits):
                        hit_row["page_from"] = hit.page_from
                        hit_row["page_to"] = hit.page_to
                #==============================================================
                scores_list.append(score_hits(item=item, hits=hits, path_by_doc_id=path_by_doc_id, config=config))
                #==============================================================
                # [bong][2026-12-17] AR-013 문항별 페이지 기록 한 줄 (진단 · 방식 비교 입력)
                #==============================================================
                if pages_file is not None:
                    page_record = {"id": item["id"], "variant": variant_name, "type": item.get("type", ""),
                                   "gold_pages": item.get("gold_pages", [])}
                    for score_key, score_value in scores_list[-1].items():
                        if score_key.startswith("page") or score_key in ["first_page_rank", "doc_hit", "rr"]:
                            page_record[score_key] = score_value
                    page_record["top"] = [[hit_row["doc_id"], hit_row.get("page_from"), hit_row.get("page_to")]
                                          for hit_row in hits]      # 순위 순 (문서, 시작 쪽, 끝 쪽)
                    pages_file.write(json.dumps(page_record, ensure_ascii=False) + "\n")
                #==============================================================
                if dump_file is not None:
                    dump_row = candidate_dump_row(set_name=set_name, item=item, query_text=query_text,
                                                  output=output, path_by_doc_id=path_by_doc_id)
                    dump_file.write(json.dumps(dump_row, ensure_ascii=False) + "\n")
        finally:
            await pipeline.aclose()

        summary[variant_name] = {
            "doc_hit@10": mean([scores.get("doc_hit") for scores in scores_list]),
            "doc_recall@10": mean([scores.get("doc_recall") for scores in scores_list]),   # [bong][2026-12-01]
            "mrr": mean([scores.get("rr") for scores in scores_list]),
            "evidence@10": mean([scores.get("evidence_hits") for scores in scores_list]),
            "distractors@10": mean([scores.get("distractors") for scores in scores_list]),
            "ms_mean": mean(elapsed_list),
            "rerank_ms_mean": mean(rerank_ms_list),                  # [bong][2026-12-16] AR-009 리랭커 단계 ms
        }
        # [bong][2026-12-01] 유형별 정답 문서 재현율 (온톨로지 평가셋은 유형마다 필요한 문서 수가 다름)
        for type_name in types_of([item.get("type", "") for item in answerable_items]):
            typed_scores:list = []
            for item, scores in zip(answerable_items, scores_list):
                if item.get("type", "") == type_name:
                    typed_scores.append(scores.get("doc_recall"))
            summary[variant_name][f'doc_recall@10.{type_name}'] = mean(typed_scores)
        #==============================================================
        # [bong][2026-12-17] AR-013 페이지 Recall 요약 (정답 쪽 있는 문항이 있을 때만 키가 생김)
        #==============================================================
        page_summary = summarize_page_scores(items=answerable_items, scores_list=scores_list,
                                             ks=kopub_settings(config=config)["page_ks"], ok_paths=ok_paths,
                                             doc_prefix=config["eval"]["doc_prefix"])
        summary[variant_name].update(page_summary)
        if page_summary:
            page_text = "  ".join(f'p@{k} {page_summary[f"page_recall@{k}"]:.3f}'
                                  for k in kopub_settings(config=config)["page_ks"])
            page_text += "  | 쪽단위 " + "  ".join(f'@{k} {page_summary[f"page_unit_recall@{k}"]:.3f}'
                                                 for k in kopub_settings(config=config)["page_ks"])
            print(f'\t{"":<18} 페이지 {page_text}  쪽없는청크 {page_summary["pageless_hits"]:.3f}  '
                  f'색인실패문항 {page_summary["index_failed_items"]}', flush=True)
        #==============================================================
        line = summary[variant_name]
        # [bong][2026-12-17] AR-013 kopub 처럼 근거 인용문이 없는 평가셋은 evidence@10 이 None → '-' 로 찍음 (전에는 형식 오류)
        evidence_text = "-" if line["evidence@10"] is None else f'{line["evidence@10"]:.3f}'
        print(f'\t{variant_name:<18} doc@10 {line["doc_hit@10"]:.3f}  문서재현@10 {line["doc_recall@10"]:.3f}  '
              f'MRR {line["mrr"]:.3f}  '
              f'근거@10 {evidence_text}  방해@10 {line["distractors@10"]:.2f}  {line["ms_mean"]:.0f}ms',
              flush=True)

    if dump_file is not None:
        dump_file.close()
        print(f'*후보 저장:{dump_path}')                              # [bong][2026-12-16] AR-009
    if pages_file is not None:
        pages_file.close()
        print(f'*페이지 기록 저장:{pages_path}')                      # [bong][2026-12-17] AR-013

    # 저장
    os.makedirs(config["eval"]["runs_dir"], exist_ok=True)
    out_path = os.path.join(config["eval"]["runs_dir"], f'{name}.search.json')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"set": set_name, "count": len(answerable_items), "variants": summary}, f, ensure_ascii=False, indent=2)
    print(f'*저장:{out_path}')
    return summary


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-009 후보 내보내기 한 줄 (CandidateDump) => eval rerank-sim 이 DB 없이 다시 점수를 낼 수 있게
#   후보마다 문서 경로 · body_hash(같은 본문 하나만) · 글 · 리랭커 점수를 담는다 (검색 순서 그대로)
# -in : set_name, item, query_text, output = RetrieveOutput (keep_branches=True 로 돌린 것), path_by_doc_id
# -out: row:dict = {"id","set","query","vec","txt","rrf","candidates","timings_ms","top_k"}
#----------------------------------------------------------------------
def candidate_dump_row(set_name:str, item:dict, query_text:str, output, path_by_doc_id:dict)->dict:
    branches = output.branches or {}
    candidates:list = []
    for candidate_row in output.candidate_rows:
        entry = dict(candidate_row)
        entry["path"] = path_by_doc_id.get(candidate_row["doc_id"], "")     # 정답 문서 비교용 경로
        candidates.append(entry)
    return {"id": item["id"], "set": set_name, "query": query_text,
            "vec": branches.get("vec", []), "txt": branches.get("txt", []), "rrf": branches.get("rrf", []),
            "candidates": candidates, "timings_ms": dict(output.timings_ms), "top_k": len(output.hits)}


#======================================================================
# Answer Correctness — packets (판정 묶음) · score
#======================================================================

#----------------------------------------------------------------------
# [bong][2026-12-01] 판정 묶음 한 줄 => v2 · mismatch 는 지금까지와 같은 4칸.
#   온톨로지 평가셋은 유형별 판정 규칙(eval/ac_judge_guide_onto.md)을 쓰므로 type 과 note(흔한 오답)를 더한다
#   (어느 시스템의 답인지는 여전히 넣지 않는다)
# -in : name = 실행 이름, row = 결과 줄, item = 평가 문항
# -out: packet:dict
#----------------------------------------------------------------------
def make_packet(name:str, row:dict, item:dict, judge_input:str=DEFAULT_JUDGE_INPUT)->dict:
    packet = {"pid": f'{name}-{row["id"]}', "question": judge_question(item),
              "answer": row["answer"], "reference": item["reference"]}
    if judge_set_of(row.get("set", "v2")) in TYPED_JUDGE_SETS:     # [bong][2026-12-18] AR-004 vconf 도 유형별 지침
        packet["type"] = item.get("type", "")
        packet["note"] = item.get("note", "")
    #==============================================================
    # [bong][2026-12-17] AR-014 판정 입력 방식 (FR-009) — answer = 답만, answer_evidence = 답 + 최종 근거 글
    #   => 기본(답만) 묶음은 지금까지와 똑같은 칸 그대로 (판정자가 보는 글이 바뀌면 그것만으로 점수가 흔들림 — MARO)
    #   => 답+근거일 때만 판정자가 알 수 있게 줄에 방식 · 근거를 더함. 방식 기록은 make_packets 의 .meta.json 에
    #==============================================================
    if judge_input == "answer_evidence":
        packet["judge_input"] = judge_input
        packet["evidence"] = row.get("evidence_texts") or []     # eval run 이 저장한 최종 근거 글 (AR-005)
    #==============================================================
    return packet


#----------------------------------------------------------------------
# 판정 묶음 만들기 => 답이 있는 문항만, 순서를 섞어 batches 개 파일로 (어느 시스템 답인지는 넣지 않음)
# -in : config, name, batches = 3
# -out: paths:list = eval/ac/packets_<name>_<NN>.jsonl
# [bong][2026-12-01] 평가셋을 결과 줄의 set 으로 고름 (v2 고정 → onto 도), 판정 대상은 should_judge
#----------------------------------------------------------------------
def make_packets(config:dict, name:str, batches:int=3, judge_input:str="")->list:
    all_rows = read_jsonl(os.path.join(config["eval"]["runs_dir"], f'{name}.jsonl'))
    items_by_id = items_for_rows(config=config, rows=all_rows)                  # id → 평가 문항

    #==============================================================
    # [bong][2026-12-17] AR-014 판정 입력 방식 — 명령줄 > [eval].judge_input > 기본 "answer"(답만)
    #==============================================================
    if not judge_input:
        judge_input = config.get("eval", {}).get("judge_input", DEFAULT_JUDGE_INPUT)
    assert judge_input in JUDGE_INPUTS, f'judge_input is wrong:{judge_input}'
    #==============================================================

    packets:list = []
    for row in all_rows:
        item = items_by_id[row["id"]]
        if not should_judge(row=row, item=item):
            continue
        packets.append(make_packet(name=name, row=row, item=item, judge_input=judge_input))   # [bong][2026-12-17] AR-014 judge_input
    random.Random(7).shuffle(packets)       # 순서 섞기 (씨앗 고정 — 다시 만들어도 같게)

    ac_dir = os.path.join(os.path.dirname(config["eval"]["runs_dir"]), "ac")
    os.makedirs(ac_dir, exist_ok=True)
    per_batch = -(-len(packets) // batches)     # 올림 나눗셈
    paths:list = []
    for batch_no in range(batches):
        part = packets[batch_no * per_batch:(batch_no + 1) * per_batch]
        if len(part) == 0:
            continue
        path = os.path.join(ac_dir, f'packets_{name}_{batch_no + 1:02d}.jsonl')
        with open(path, "w", encoding="utf-8") as f:
            for packet in part:
                f.write(json.dumps(packet, ensure_ascii=False) + "\n")
        paths.append(path)
    #==============================================================
    # [bong][2026-12-17] AR-014 판정 방식 기록 파일 — score_ac 가 읽어 .ac.json summary 에 옮김 (FR-009)
    #==============================================================
    meta_path = os.path.join(ac_dir, f'packets_{name}.meta.json')
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"judge_input": judge_input, "count": len(packets), "batches": len(paths)}, f, ensure_ascii=False, indent=2)
    #==============================================================
    print(f'*판정 묶음 {len(packets)}개 (판정 방식:{judge_input}) → {paths}')     # [bong][2026-12-17] AR-014 방식 표시
    return paths


#----------------------------------------------------------------------
# 사실 F1 => TP / (TP + 0.5·(FP + FN))
#----------------------------------------------------------------------
def fact_f1(verdict:dict)->float:
    tp = len(verdict["tp"])
    fp = len(verdict["fp"])
    fn = len(verdict["fn"])
    denominator = tp + 0.5 * (fp + fn)
    if denominator == 0:
        return 0.0
    return tp / denominator


#----------------------------------------------------------------------
# AC 점수 => verdicts 파일을 읽고, 답 · 정답 코사인(BGE-m3-ko)을 재서 합친다
# -in : config, name
# -option : judge = 판정자 꼬리표 (default='' = 기본 판정자). 주면 verdicts_<name>__<judge>_*.jsonl 을 읽어
#           <name>.ac.<judge>.json 에 저장 ([bong][2026-12-17] AR-014 판정자 2종 일치도 · 비교용)
# -out: result:dict = {"summary": {..., "judge_input", "judge"}, "items": {id: {...}}}
#----------------------------------------------------------------------
async def score_ac(config:dict, name:str, judge:str="")->dict:
    ac_dir = os.path.join(os.path.dirname(config["eval"]["runs_dir"]), "ac")
    # [bong][2026-12-01] 평가셋은 결과 줄의 set 으로 (v2 고정이던 것), 판정 대상은 make_packets 와 같은 should_judge
    all_rows = read_jsonl(os.path.join(config["eval"]["runs_dir"], f'{name}.jsonl'))
    items_by_id = items_for_rows(config=config, rows=all_rows)
    rows_by_id:dict = {}
    for row in all_rows:
        if should_judge(row=row, item=items_by_id[row["id"]]):
            rows_by_id[row["id"]] = row

    # 1) 판정 모으기
    #==============================================================
    # [bong][2026-12-17] AR-014 판정자 꼬리표 — 기본은 지금처럼 verdicts_<name>_* (단 '__<판정자>' 꼬리표 파일은 뺌),
    #   judge 를 주면 verdicts_<name>__<judge>_* 만. pid 가 '<name>-' 로 시작하는 줄만 (이름이 겹치는 a5_calc_r2 판정 섞임 방지)
    #==============================================================
    verdicts:dict = {}
    for file_name in verdict_file_names(file_names=os.listdir(ac_dir), name=name, judge=judge):
        for verdict in read_jsonl(os.path.join(ac_dir, file_name)):
            if not verdict["pid"].startswith(f'{name}-'):
                continue
            item_id = verdict["pid"][len(name) + 1:]          # '<name>-A001' → 'A001'
            verdicts[item_id] = verdict
    #==============================================================
    missing = [item_id for item_id in rows_by_id if item_id not in verdicts]
    assert len(missing) == 0, f'판정 없는 문항 {len(missing)}개: {missing[:5]}'

    # 2) 코사인 (답 · 정답 임베딩)
    embedder = BgeEmbedder(url=config["embed"]["url"], model=config["embed"]["model"], dim=config["embed"]["dim"])
    item_ids = sorted(rows_by_id.keys())
    answers = [rows_by_id[item_id]["answer"] for item_id in item_ids]            # 답 글
    references = [items_by_id[item_id]["reference"] for item_id in item_ids]     # 정답 글
    try:
        answer_vectors = await embedder.embed(answers)
        reference_vectors = await embedder.embed(references)
    finally:
        await embedder.aclose()

    # 3) 문항별 점수
    per_item:dict = {}
    for item_id, answer_vector, reference_vector in zip(item_ids, answer_vectors, reference_vectors):
        cosine = cosine_similarity(answer_vector, reference_vector)
        f1 = fact_f1(verdicts[item_id])
        per_item[item_id] = {"type": rows_by_id[item_id]["type"], "f1": f1, "cos": cosine,
                             "ac": W_FACT * f1 + W_SIM * cosine}

    # 4) 합계 (전체 · 유형별)
    summary = {"count": len(per_item),
               "ac": mean([value["ac"] for value in per_item.values()]),
               "f1": mean([value["f1"] for value in per_item.values()]),
               "cos": mean([value["cos"] for value in per_item.values()]),
               "cos_model": config["embed"]["model"]}
    for type_name in types_of([value["type"] for value in per_item.values()]):   # [bong][2026-12-01] 나온 유형 모두
        typed = [value for value in per_item.values() if value["type"] == type_name]
        summary[f'ac.{type_name}'] = mean([value["ac"] for value in typed])

    #==============================================================
    # [bong][2026-12-17] AR-014 판정 방식 · 판정자 기록 (FR-009) — eval compare 가 방식이 다른 두 결과를 거부할 때 씀
    #==============================================================
    summary["judge_input"] = packet_judge_input(ac_dir=ac_dir, name=name)
    summary["judge"] = judge or config.get("eval", {}).get("compare", {}).get("default_judge", "claude")
    #==============================================================

    result = {"summary": summary, "items": per_item}
    out_path = os.path.join(config["eval"]["runs_dir"], f'{name}.ac.json')
    if judge:                                   # [bong][2026-12-17] AR-014 판정자 꼬리표 결과는 따로 (기본 결과를 덮지 않음)
        out_path = os.path.join(config["eval"]["runs_dir"], f'{name}.ac.{judge}.json')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f'*AC 저장:{out_path}')
    return result


#----------------------------------------------------------------------
# [bong][2026-12-17] AR-014 판정 묶음의 판정 방식 읽기 => packets_<name>.meta.json, 없으면 packets_<name>_NN.jsonl 줄의 judge_input
#   기록 없는 옛 묶음은 "answer"(답만 — 지금까지 판정은 모두 답만 봤음), 한 실행 묶음에 방식이 섞이면 멈춤
# -in : ac_dir = 'eval/ac', name = 'v2_base'
# -out: judge_input:str = 'answer' | 'answer_evidence'
#----------------------------------------------------------------------
def packet_judge_input(ac_dir:str, name:str)->str:
    # 1) 기록 파일 (make_packets 가 씀)
    meta_path = os.path.join(ac_dir, f'packets_{name}.meta.json')
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f).get("judge_input", DEFAULT_JUDGE_INPUT)

    # 2) 기록 파일이 없으면 묶음 줄을 봄 (답+근거 줄에만 judge_input 이 있음)
    packet_pattern = re.compile(rf'^packets_{re.escape(name)}_\d+\.jsonl$')     # 이름이 겹치는 다른 실행 묶음은 빼려고 번호까지
    judge_inputs:list = []
    for file_name in sorted(os.listdir(ac_dir)):
        if not packet_pattern.match(file_name):
            continue
        for packet in read_jsonl(os.path.join(ac_dir, file_name)):
            value = packet.get("judge_input", DEFAULT_JUDGE_INPUT)
            if value not in judge_inputs:
                judge_inputs.append(value)
    if len(judge_inputs) == 0:
        return DEFAULT_JUDGE_INPUT
    assert len(judge_inputs) == 1, f'판정 묶음에 방식이 섞임:{judge_inputs}'
    return judge_inputs[0]


#----------------------------------------------------------------------
# 코사인 유사도
#----------------------------------------------------------------------
def cosine_similarity(vector_a:list, vector_b:list)->float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for value_a, value_b in zip(vector_a, vector_b):
        dot += value_a * value_b
        norm_a += value_a * value_a
        norm_b += value_b * value_b
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
