#----------------------------------------------------------------------
# 조립기 — 포트를 만들어 블록에 넣고 경로대로 잇는다 (설계서 16.6 · 7장)
# - simple  : Retrieve → Analyze → Generate                                      (2단계 기본선)
# - complex : Retrieve → Analyze → Summarize → Aggregate → Reason ↺ Replan → Generate  (3단계)
#             되돌이 상한 — 라운드 · Jev 호출 · Qwen 호출 · 시간 (7장)
# - auto    : [bong][2026-12-01] QueryAnalyze(J0 · J1) → direct | Retrieve → Analyze → J4 → simple | complex
#             simple 은 J6 이 부족하면 complex 로 올리고, 거절했는데 J6 가 높으면 complex 로 1회 다시 (6.8)
#             끝에 Verify(J9) — 걸린 문장 처리는 [verify].action (mark | regenerate | delete)
# - 질문 하나 = run 하나 (실행 기록 runs · spans, 15장)
# - 경로 선택 · 상한 같은 규칙은 블록이 아니라 여기에만 둔다 (16.8)
# - [bong][2026-12-16] AR-003 판 필터 — 질문마다 기준일 · 방식(current | as_of | all | off)을 정해 모든 Retrieve 에 넘기고,
#   Generate 직전 근거에 판 표시('2025-04-01 시행 · 현행')를 붙인다 (규칙은 version_policy.py)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# pipeline = Pipeline.from_config(config, recorder)
# result = await pipeline.ask("부장 출장 숙박비 한도는?", history=[], groups=["all"], mode="complex")
# await pipeline.aclose()
#--------------------------------------------------------------------------------
import contextvars # [bong][2026-12-16] AR-003 질문마다의 판 결정 — 동시에 도는 질문끼리 섞이지 않게 (asyncio 작업마다 따로)
import hashlib     # [bong][2026-12-07] 설정 프롬프트 글 해시 (실행 기록 versions)
import time

from arag_adapters import (BgeEmbedder, JevHttpDecider, MongoChunkStore, MongoGraphStore, MongoSearchStore,
                           OpenAICompatLLM, VllmReranker)
from arag_adapters import MongoIndexStore      # [bong][2026-12-16] AR-003 판 메타 읽기 · 판 필터 준비 확인
# [bong][2026-12-11] 세 갈래 검색 — 원본 DB + OKF 개념 DB 를 하나처럼 ([retrieve.okf])
from arag_adapters import MultiChunkStore, MultiSearchStore
from arag_aggregate import Aggregate, AggregateConfig, AggregateInput
from arag_analyze import Analyze, AnalyzeConfig, AnalyzeInput
from arag_core.contracts import Note
from arag_core.recorder import NOOP_RECORDER
from arag_generate import Generate, GenerateConfig, GenerateInput, REFUSAL_TEXT
from arag_core.contracts import Evidence                                         # [bong][2026-12-02] 그래프 근거 만들기
from arag_graph import GraphExpand, GraphExpandConfig, GraphExpandInput, graph_gate   # [bong][2026-12-02] 온톨로지 2단계
from arag_query import QueryAnalyze, QueryAnalyzeConfig, QueryAnalyzeInput     # [bong][2026-12-01] 4단계
from arag_reason import Reason, ReasonConfig, ReasonInput
from arag_replan import NextQuestion, NextQuestionInput, Replan, ReplanConfig, ReplanInput   # [bong][2026-12-24] AR-018 NextQuestion
from arag_retrieve import Retrieve, RetrieveConfig, RetrieveInput
from arag_summarize import Summarize, SummarizeConfig, SummarizeInput
from arag_verify import Verify, VerifyConfig, VerifyInput                      # [bong][2026-12-01] 4단계
# [bong][2026-12-16] AR-003 판 필터 규칙 (기준일 우선순위 · 방식 · 근거 판 표시)
from .version_policy import decide_version, fixed_date_warning, resolve_base_date, version_label
# [bong][2026-12-17] AR-004 판끼리 상충할 때 시점 안내 (LLM 호출 없음)
from .version_policy import CONFLICT_POLICIES, conflict_version_note
from .version_policy import revision_evidence     # [bong][2026-12-18] AR-004 US3 판 비교 질문의 개정 요지 근거
# [bong][2026-12-16] AR-008 Jev 보정표 — 판정 id ↔ 질문 표 · [jev.calibration] 읽기
from arag_adapters.jev import load_calibration_table
from .jev_judges import calibration_settings, judge_questions
# [bong][2026-12-16] AR-010 답변 스트리밍 — 사건 받는 곳 (on_event 를 줄 때만 쓰임)
from arag_core.contracts import EVENT_SINK, EventSink, current_sink, emit_reset, emit_stage
# [bong][2026-12-18] AR-012 conformal 선택적 답변 — 적용 여부 판단 · 문장 거르기
from .conformal_apply import CONFORMAL_ACTION, UNVERIFIED_NOTE, conformal_settings, filter_answer
# [bong][2026-12-18] AR-015 일상어 → 규정 용어 사전 (검색 추가 질의 · 선택 실험 용어 한 줄)
from .term_map import hint_lines, load_term_map, queries_with_terms

__all__ = ["Pipeline", "make_query_text", "MODES", "attach_otel"]   # [bong][2026-12-16] AR-005 attach_otel 추가

APP_VERSION = "0.4.0"
MODES = ["simple", "complex", "auto"]      # [bong][2026-12-01] auto = 4단계 Adaptive (J0 · J1 · J4)
J4_QUESTION = "남은 근거를 그대로 주면 짧게 정확히 답할 수 있는가?"
VERIFY_ACTIONS = ["mark", "regenerate", "delete", "conformal"]   # [bong][2026-12-18] AR-012 conformal 추가
# [bong][2026-12-18] AR-012 UNVERIFIED_NOTE 는 conformal_apply 로 옮김 (같은 글, delete · conformal 이 함께 씀)
# [bong][2026-12-16] AR-003 지금 질문의 판 결정 (ask 가 정하고 _retrieve · _generate 가 읽음)
VERSION_DECISION = contextvars.ContextVar("arag_version_decision", default=None)
#==============================================================
# [bong][2026-12-24] 검색 실패를 '문서에 없음' 거절과 구분하기
#   => 검색 DB 가 멈추면 근거 0개 → 거절 답이 되어, 사용자는 문서에 없다고 오해하고 평가 점수도 조용히 틀어졌다
#==============================================================
# 이 질문에서 난 검색 오류 글 목록 (_ask_core 가 빈 목록을 걸고 _retrieve 가 더함) — 동시 질문끼리 안 섞이게 contextvar
SEARCH_ERRORS = contextvars.ContextVar("arag_search_errors", default=None)
SEARCH_ERROR_NAME = "retrieve"             # 결과 degraded 에 넣는 이름 (생성 실패가 'generate' 인 것과 같은 방식)
# 사용자에게 보이는 답 — 거절 판정(REFUSAL_MARK '찾을 수 없')에 걸리는 말을 쓰지 않는다
SEARCH_ERROR_TEXT = "문서 검색 서버에 오류가 나서 답하지 못했습니다. 문서에 내용이 없다는 뜻이 아니니 잠시 뒤 다시 질문해 주세요."
#==============================================================


#======================================================================
# [bong][2026-12-16] AR-005 표준 관측 내보내기 — 기록기에 OTel 사본을 덧붙임
#======================================================================

#----------------------------------------------------------------------
# [obs.otel].enabled 면 기록기를 TeeRecorder(원본 + OTel) 로 감싼다
# => 꺼져 있으면 opentelemetry 를 import 조차 하지 않는다 (선택 설치 — plan Complexity Tracking)
# => 켰는데 opentelemetry 가 없으면 경고 한 줄 후 원본 기록기만 (plan 위험과 대책)
# => 설정 파일에 [obs.otel] 절이 없어도 돌게 기본값은 코드에 둔다 (꺼짐)
# -in : config = 설정 dict, recorder = MongoRecorder 또는 NOOP_RECORDER
# -out: recorder (감쌌으면 TeeRecorder)
#----------------------------------------------------------------------
def attach_otel(config:dict, recorder):
    obs_config = config.get("obs", {})
    otel_config = obs_config.get("otel", {})
    is_enabled = bool(otel_config.get("enabled", False))
    if not is_enabled:
        return recorder

    level = obs_config.get("level", "summary")      # 원문 포함 여부는 [obs].level 을 그대로 따름 (FR-003)
    try:
        from arag_adapters.otel import TeeRecorder, make_otel_recorder   # 켰을 때만 가져옴
    except ImportError as e:
        print(f'[warn]attach_otel=>[obs.otel].enabled 인데 opentelemetry 가 없어 MongoDB 에만 기록 ({e.name})')
        print('\t설치 : uv pip install opentelemetry-sdk==1.46.1 opentelemetry-exporter-otlp-proto-http==1.46.1')
        return recorder

    try:
        otel_recorder = make_otel_recorder(otel_config=otel_config, level=level)
    except Exception as e:
        print(f'[error]attach_otel=>OTel 준비 실패, MongoDB 에만 기록:{e}')
        return recorder
    return TeeRecorder(primary=recorder, otel=otel_recorder)


#----------------------------------------------------------------------
# [bong][2026-12-17] 멀티턴 주제 바뀜 · 질의 다시 쓰기 기본값 (설정 [routing] 에 없을 때)
#----------------------------------------------------------------------
DEFAULT_HISTORY_FREE_RETRY = False   # [bong][2026-12-18] AR-015 멀티턴 거절이면 앞 대화 없이 1회 더 — 검증 전이라 기본 끔
DEFAULT_TERM_MAP_FILE = "config/term_map.yaml"   # [bong][2026-12-18] AR-015 [retrieve].term_map_file 이 없을 때
DEFAULT_DROP_HISTORY_ON_NEW_TOPIC = False    # 새 주제면 답 생성 · 다시 쓰기에 앞 대화를 넣지 않음 — J_FOLLOW 가 불안정해 기본 끔
NEXT_QUESTION_MODES = ["off", "always", "needed"]      # [bong][2026-12-24] AR-018 [agent].next_question 값
DEFAULT_REWRITE_LLM = "small"                # 거절 재시도의 질의 다시 쓰기 모델 — small(요약 모델, 예전) | large(답 생성 모델)


#----------------------------------------------------------------------
# [bong][2026-12-17] 새 주제인가 => 후속 판정(J_FOLLOW)이 "이어진 질문 아님" 으로 판정했을 때만 True
#   => 판정을 못 했으면(follow_up_p=None · Jev 실패 · 앞 대화 없음) 예전처럼 이어진 것으로 본다 (멀티턴을 놓치지 않는 쪽)
#   => 학자금 2턴 뒤 "할아버지 돌아가시면 유급휴가는?" 에서, 검색 질의는 새 주제로 잘 바꿨지만
#      답 생성 프롬프트에 앞 대화(거절 답 2개)가 그대로 들어가 모델이 따라 거절하던 문제 (재현: 앞 대화 빼면 3일 정답)
# -in : history = [{"q","a"}], follow_up_p = 0.19, history_used = False
# -out: is_new_topic:bool
#----------------------------------------------------------------------
def is_new_topic(history:list, follow_up_p:float|None, history_used:bool|None)->bool:
    has_history = len(history) > 0                    # 앞 대화가 있는지
    was_judged = follow_up_p is not None               # 후속 판정을 실제로 했는지
    judged_not_follow = history_used is False          # 판정 결과 앞 질문을 안 붙였는지
    return has_history and was_judged and judged_not_follow


#----------------------------------------------------------------------
# [bong][2026-12-17] 질의 다시 쓰기 결과가 쓸 만한가 => 지시문을 베끼거나 JSON 으로 답한 것은 버린다
#   => 요약 모델이 scout-0.8b(요약 학습)로 바뀐 뒤 '{"query": "구어체·일상어는 …"' 처럼 지시문을 베낀 JSON 이 나왔다
# -in : rewritten = '조부모 사망 시 경조휴가 일수'
# -out: is_ok:bool
#----------------------------------------------------------------------
REWRITE_ECHO_MARKS = ["구어체", "회사 규정에 쓰일 말", "질의 한 줄", "[이전 질문]", "[질문]"]   # 지시문에만 있는 말


def is_usable_rewrite(rewritten:str)->bool:
    text = rewritten.strip()
    if text == "":
        return False
    if text.startswith("{") or text.startswith("["):        # JSON · 목록 꼴
        return False
    for mark in REWRITE_ECHO_MARKS:
        if mark in text:                                    # 지시문을 베낌
            return False
    return True


#----------------------------------------------------------------------
# 검색 질의 만들기 => 이전 사용자 질문 N개 + 현재 질문 (설계서 6.1, DecideRAG 규칙)
# -in : question = '그럼 배우자 부모님은?'
# -in : history = [{"q": "…", "a": "…"}]
# -in : history_count = 2
# -out: query_text:str
#----------------------------------------------------------------------
def make_query_text(question:str, history:list, history_count:int)->str:
    previous_questions:list = []
    for turn in history:
        previous_questions.append(turn.get("q", ""))

    recent_questions:list = []
    if history_count > 0:
        recent_questions = previous_questions[-history_count:]

    parts = recent_questions + [question]
    return " ".join(parts)


#----------------------------------------------------------------------
# [bong][2026-12-11] 세 갈래 검색 설정 읽기 => [retrieve.okf] + 덮어쓰기 + 기본값
# - 덮어쓰기는 --override 'retrieve.okf={"enabled":true}' 처럼 dict 로 준다 (있는 키만 바꿈)
# -in : config = load_config 결과
# -option : overrides = {"retrieve": {"okf": {"enabled": true}}} (default=None)
# -out: okf_config:dict = {"enabled", "db", "mode", "weights", "inner_weights", "dedupe", "dedupe_threshold", "dedupe_min_chars", "dedupe_prefer"}
#----------------------------------------------------------------------
def okf_search_config(config:dict, overrides:dict|None=None)->dict:
    # 1) 기본값 — enabled=false 면 지금과 같은 한 DB 검색
    okf_config:dict = {
        "enabled": False,                                   # 세 갈래 검색을 쓸지
        "db": "",                                           # OKF 개념만 색인한 DB 이름
        "mode": "hybrid",                                   # OKF 갈래 안의 방식 (hybrid = 벡터 + 전문)
        "weights": {"vec": 1.0, "txt": 1.0, "okf": 1.0},    # 세 갈래 RRF 가중치
        "inner_weights": {"vec": 1.0, "txt": 1.0},          # OKF 갈래 안 벡터 · 전문 가중치
        "dedupe": True,                                     # 출처 다른 중복 없애기
        "dedupe_threshold": 0.6,                            # 본문 겹침 문턱 (0~1)
        "dedupe_min_chars": 40,                             # 이보다 짧은 본문은 비교 안 함
        "dedupe_prefer": "rank",                            # [bong][2026-12-11] 겹칠 때 남길 것 — 'rank'(앞 순위) | 'okf'(OKF 개념)
        "source": "db",                                     # [bong][2026-12-11] 세 번째 갈래 — 'db'(OKF 개념 DB 검색) | 'nav'(위키 목차 · 링크 탐색)
        "nav_max_hits": 12,                                 # [bong][2026-12-11] nav 갈래가 넘길 최대 파일(쪽) 수
        "nav_pin": 0,                                       # [bong][2026-12-11] nav 상위 몇 파일을 리랭커와 상관없이 근거에 얹을지 (0 = 안 함)
    }

    # 2) 설정 파일 값
    file_config = config.get("retrieve", {}).get("okf", {})
    okf_config.update(file_config)

    # 3) 덮어쓰기 값 (비교 실험용)
    if overrides is not None:
        override_config = overrides.get("retrieve", {}).get("okf", {})
        if isinstance(override_config, dict):
            okf_config.update(override_config)

    # [bong][2026-12-11] nav 갈래는 DB 를 쓰지 않으므로 db 검사는 source='db' 일 때만
    assert okf_config["source"] in ("db", "nav"), f'[retrieve.okf].source is wrong:{okf_config["source"]}'
    if okf_config["enabled"] and okf_config["source"] == "db":
        assert okf_config["db"], f'[retrieve.okf].db is empty'
    return okf_config


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-009 리랭커 생략 설정 읽기 => [retrieve.adaptive_rerank] + 덮어쓰기 + 기본값 (기본 끔)
# - 덮어쓰기는 --override 'retrieve.adaptive_rerank={"enabled":true,"rule":"vec_gap","threshold":0.02}' (있는 키만 바꿈)
# -in : config = load_config 결과
# -option : overrides = {"retrieve": {"adaptive_rerank": {...}}} (default=None)
# -out: adaptive_config:dict = {"enabled", "rule", "threshold", "agree_k", "agree_m"}
#----------------------------------------------------------------------
def adaptive_rerank_config(config:dict, overrides:dict|None=None)->dict:
    # 1) 기본값 — enabled=false 면 지금처럼 늘 리랭커
    adaptive_config:dict = {
        "enabled": False,                    # 생략 규칙을 쓸지
        "rule": "vec_gap_and_agree",         # rrf_gap | vec_gap | branch_agree | vec_gap_and_agree
        "threshold": 0.02,                   # rrf_gap · vec_gap 문턱
        "agree_k": 3,                        # 두 갈래 상위 몇 개를 비교
        "agree_m": 2,                        # 그중 몇 개 이상 같으면 일치
    }

    # 2) 설정 파일 값
    file_config = config.get("retrieve", {}).get("adaptive_rerank", {})
    if isinstance(file_config, dict):
        adaptive_config.update(file_config)

    # 3) 덮어쓰기 값 (비교 실험용)
    if overrides is not None:
        override_config = overrides.get("retrieve", {}).get("adaptive_rerank", {})
        if isinstance(override_config, dict):
            adaptive_config.update(override_config)
    return adaptive_config


#######################################################################################################
# 조립기
#######################################################################################################
class Pipeline:

    #------------------------------------------------------------------
    # 클래스 초기화 => 블록 · 포트는 from_config 가 만들어 넣는다
    # -in : blocks = {"retrieve","analyze","generate","summarize","aggregate","reason","replan"}
    # -in : chunks = ChunkStore 포트 (재검색 문서 카드)
    # -in : closers = 끝날 때 닫을 어댑터 목록
    # -in : config = 설정 dict
    # -option : recorder
    #------------------------------------------------------------------
    def __init__(self, blocks:dict, chunks, closers:list, config:dict, recorder=NOOP_RECORDER):
        self.retrieve = blocks["retrieve"]
        self.analyze = blocks["analyze"]
        self.generate = blocks["generate"]
        self.summarize = blocks["summarize"]
        self.aggregate = blocks["aggregate"]
        self.reason = blocks["reason"]
        self.replan = blocks["replan"]
        self.next_question = blocks.get("next_question")   # [bong][2026-12-24] AR-018 다음 질문 (시험용 조립에는 없을 수 있음 → 끔)
        self.query = blocks["query"]            # [bong][2026-12-01]
        self.verify = blocks["verify"]
        self.graph = blocks.get("graph")        # [bong][2026-12-02] GraphExpand — [graph] enabled 일 때만 (없으면 None)
        self.graph_config = dict(config.get("graph", {}))
        self.routing_config = dict(config.get("routing", {}))
        self.verify_config = dict(config.get("verify", {}))
        # [bong][2026-12-18] AR-012 conformal 적용 설정 — 기본은 끔(보정 적용 여부를 모르므로), from_config 가 다시 정함
        self.conformal_settings = conformal_settings(verify_section=self.verify_config, calibration_active=False)
        self.chunks = chunks
        self.closers = closers
        self.config = config
        self.recorder = recorder
        self.history_queries = config["retrieve"].get("history_queries", 2)
        self.retrieve_config = dict(config["retrieve"])    # 실행 기록용 (from_config 가 덮어쓴 값으로 바꿈)
        self.analyze_config = dict(config["analyze"])
        self.agent_config = dict(config["agent"])
        #==============================================================
        # [bong][2026-12-16] AR-003 판 필터 — version_store 는 from_config 가 넣는다 (없으면 판 필터 off)
        #==============================================================
        self.version_setting:str = config["retrieve"].get("version_filter", "current")   # current | all
        self.version_store = None           # MongoIndexStore (판 메타 읽기)
        self.version_loaded:bool = False    # 판 메타를 한 번 읽었는지 (실행 동안 캐시)
        self.version_ready:bool = False     # DB 에 판 메타 · 인덱스 판 필드가 다 있는지
        self.version_reason:str = ""        # 준비 안 된 이유
        self.version_docs:dict = {}         # {doc_id: {"version_group","valid_from","valid_to","superseded_by","chunks"}}
        #==============================================================
        #==============================================================
        # [bong][2026-12-17] AR-004 [versions] 절 — 판 간 상충 시점 안내 (from_config 가 덮어쓰기까지 반영해 넣음)
        #   => 절이 없으면 conflict_note = false 와 같게 동작 (기준 커밋과 같은 결과, FR-011)
        #==============================================================
        self.versions_config:dict = dict(config.get("versions", {}))
        #==============================================================
        # [bong][2026-12-18] AR-015 일상어 사전 — 처음 쓸 때 한 번 읽음 (_term_map). 켬/끔은 [retrieve].term_map
        self.term_map_cache:dict|None = None       # 읽은 사전 (None = 아직 안 읽음)
        self.term_map_path:str = ""                # 읽은 사전 파일 경로 (설정이 바뀌면 다시 읽으려고)
        self.term_hint_on:bool = bool(config.get("generate", {}).get("term_hint", False))   # 선택 실험 (from_config 가 덮어쓰기 반영)

    #------------------------------------------------------------------
    # 설정으로 조립
    # -in : config = load_config 결과
    # -option : recorder = Recorder 포트
    # -option : overrides = 비교 실험용 덮어쓰기 {"retrieve": {"mode": "vector"}, "analyze": {…}, "agent": {…}}
    # -out: Pipeline
    #------------------------------------------------------------------
    @staticmethod
    def from_config(config:dict, recorder=NOOP_RECORDER, overrides:dict|None=None)->"Pipeline":
        if overrides is None:
            overrides = {}

        # 절마다 설정 + 덮어쓰기
        sections:dict = {}
        for section_name in ["retrieve", "analyze", "agent", "summarize", "reason", "llm_small", "generate",
                             "routing", "verify"]:
            section = dict(config.get(section_name, {}))
            section.update(overrides.get(section_name, {}))
            sections[section_name] = section
        retrieve_config = sections["retrieve"]
        analyze_config = sections["analyze"]
        mongo_config = config["mongo"]

        # 1) 포트 (어댑터)
        embedder = BgeEmbedder(url=config["embed"]["url"], model=config["embed"]["model"], dim=config["embed"]["dim"],
                               batch=config["embed"]["batch"], recorder=recorder)
        #==============================================================
        # [bong][2026-12-16] AR-009 전문 분석기 변형 — 덮어쓰기 retrieve.text_variant > [mongo].text_variant > 'nori'
        #   => 'nori' 면 지금과 같은 인덱스 · 질의. 다른 변형은 그 인덱스가 있는 시험 DB 에서만 (index-text-variant)
        #==============================================================
        text_variant = retrieve_config.get("text_variant", mongo_config.get("text_variant", "nori"))
        text_weights = retrieve_config.get("text_weights", None)          # nori+bigram 때 {"nori":1.0,"bigram":0.3}
        search = MongoSearchStore(uri=mongo_config["uri"], db=mongo_config["db"], mode=retrieve_config["mode"],
                                  weights=retrieve_config["weights"], num_candidates=retrieve_config["num_candidates"],
                                  branch_limit=retrieve_config["branch_limit"],
                                  vector_index=mongo_config["vector_index"], text_index=mongo_config["text_index"],
                                  text_variant=text_variant, text_weights=text_weights)
        if text_variant != "nori":
            print(f'*전문 분석기 변형:{text_variant} 인덱스:{search.variant_text_index} 가중치:{search.text_weights}')
        #==============================================================
        reranker = VllmReranker(url=config["rerank"]["url"], model=config["rerank"]["model"], recorder=recorder)
        chunks = MongoChunkStore(uri=mongo_config["uri"], db=mongo_config["db"])
        #==============================================================
        # [bong][2026-12-11] 세 갈래 검색 — [retrieve.okf].enabled 면 원본 · OKF 개념 DB 를 하나처럼 묶는다
        #   => 검색 : 원본 벡터 + 원본 BM25 + OKF 개념(자체 혼합) 을 RRF 로 합치고 출처 다른 중복 제거
        #   => 부모 넓히기 · 문서 카드 : doc_id 가 'k_' 로 시작하면 OKF DB 로
        #==============================================================
        okf_retrieve_config = okf_search_config(config=config, overrides=overrides)
        is_nav_branch = okf_retrieve_config["enabled"] and okf_retrieve_config["source"] == "nav"
        is_db_branch = okf_retrieve_config["enabled"] and okf_retrieve_config["source"] == "db"
        #==============================================================
        # [bong][2026-12-11] 세 번째 갈래 = 위키 nav — 원본 BM25 + 원본 벡터 + 위키 목차 · 링크 탐색
        #   => nav 가 연 파일을 청크로 받아 RRF 에 넣는다. 같은 조항이 원본 청크로도 오면 둘 다 남김 (dedupe 설정대로)
        #   => 번들 = [okf].bundles 첫 번들, 탐색 설정 = [okf.nav], LLM = [llm] (qwen4) — eval nav 와 같은 탐색기
        #==============================================================
        if is_nav_branch:
            from arag_okf.nav_search import NavChunkStore, NavSearchStore
            from .evaluate import make_navigator            # 함수 안 import => evaluate 가 pipeline 을 import 하므로 순환을 피함
            navigator, nav_llm = make_navigator(config)
            nav_search = NavSearchStore(navigator=navigator, llm=nav_llm, max_hits=okf_retrieve_config["nav_max_hits"])
            search = MultiSearchStore(primary=search, okf=nav_search, weights=okf_retrieve_config["weights"],
                                      branch_limit=retrieve_config["branch_limit"], okf_mode="nav",
                                      dedupe=okf_retrieve_config["dedupe"],
                                      dedupe_threshold=okf_retrieve_config["dedupe_threshold"],
                                      dedupe_min_chars=okf_retrieve_config["dedupe_min_chars"],
                                      dedupe_prefer=okf_retrieve_config["dedupe_prefer"])
            chunks = MultiChunkStore(primary=chunks, okf=NavChunkStore(nav_search=nav_search))
            print(f'*세 갈래 검색(nav):원본 {mongo_config["db"]} BM25 + 벡터 + 위키 nav {config["okf"]["bundles"][0]}'
                  f' (개념 {len(navigator.visible)}) 가중치 {okf_retrieve_config["weights"]} 중복 제거 {okf_retrieve_config["dedupe"]}')
        #==============================================================
        if is_db_branch:
            okf_search = MongoSearchStore(uri=mongo_config["uri"], db=okf_retrieve_config["db"],
                                          mode=okf_retrieve_config["mode"],
                                          weights=okf_retrieve_config["inner_weights"],
                                          num_candidates=retrieve_config["num_candidates"],
                                          branch_limit=retrieve_config["branch_limit"],
                                          vector_index=mongo_config["vector_index"], text_index=mongo_config["text_index"])
            search = MultiSearchStore(primary=search, okf=okf_search, weights=okf_retrieve_config["weights"],
                                      branch_limit=retrieve_config["branch_limit"], okf_mode=okf_retrieve_config["mode"],
                                      dedupe=okf_retrieve_config["dedupe"],
                                      dedupe_threshold=okf_retrieve_config["dedupe_threshold"],
                                      dedupe_min_chars=okf_retrieve_config["dedupe_min_chars"],
                                      dedupe_prefer=okf_retrieve_config["dedupe_prefer"])   # [bong][2026-12-11] OKF 우선
            okf_chunks = MongoChunkStore(uri=mongo_config["uri"], db=okf_retrieve_config["db"])
            chunks = MultiChunkStore(primary=chunks, okf=okf_chunks)
            print(f'*세 갈래 검색:원본 {mongo_config["db"]} + OKF {okf_retrieve_config["db"]}'
                  f' 가중치 {okf_retrieve_config["weights"]} 중복 제거 {okf_retrieve_config["dedupe"]}'
                  f' ({okf_retrieve_config["dedupe_prefer"]} 우선)')   # [bong][2026-12-11]
        #==============================================================
        #==============================================================
        # [bong][2026-12-16] AR-008 Jev 보정표 — [jev.calibration] enabled 일 때만 (기본 끔)
        #   => 보정표 모델 이름이 [jev].model 과 다르면 경고하고 원래 확률을 씀 (spec US2-2)
        #==============================================================
        calibration_table = None
        calibration_enabled, calibration_file = calibration_settings(config=config)
        if calibration_enabled:
            calibration_table, calibration_warning = load_calibration_table(path=calibration_file,
                                                                            model=config["jev"]["model"])
            if calibration_table is None:
                print(f'[warn]Jev 보정표 안 씀:{calibration_warning}')
            else:
                print(f'*Jev 보정표:{calibration_file}')
        jev = JevHttpDecider(url=config["jev"]["url"], model=config["jev"]["model"],
                             timeout_sec=config["jev"]["timeout_sec"], recorder=recorder,
                             calibration=calibration_table, judge_questions=judge_questions(config=config))
        #==============================================================
        llm_config = config["llm"]
        qwen_large = OpenAICompatLLM(url=llm_config["url"], model=llm_config["model"],
                                     concurrency=llm_config["concurrency"], temperature=llm_config["temperature"],
                                     supports_json_schema=llm_config["json_schema"],
                                     timeout_sec=llm_config["timeout_sec"], name="qwen_large", recorder=recorder)
        small_config = sections["llm_small"]
        qwen_small = OpenAICompatLLM(url=small_config["url"], model=small_config["model"],
                                     concurrency=small_config["concurrency"], temperature=small_config["temperature"],
                                     supports_json_schema=small_config["json_schema"],
                                     timeout_sec=small_config["timeout_sec"], name="qwen_small", recorder=recorder)

        # 2) 블록
        # [bong][2026-12-11] nav 예약 — nav 갈래일 때만 nav 상위 nav_pin 개를 리랭커와 상관없이 남김
        pin_prefix:str = ""; pin_count:int = 0
        if is_nav_branch and okf_retrieve_config["nav_pin"] > 0:
            pin_prefix = "k_nav:"
            pin_count = okf_retrieve_config["nav_pin"]
            print(f'*nav 예약:nav 상위 {pin_count}개 — 리랭커 상위에 없어도 J2 문턱만 넘으면 근거 상한 밖에 얹음')
        blocks:dict = {}
        adaptive_config = adaptive_rerank_config(config=config, overrides=overrides)   # [bong][2026-12-16] AR-009
        if adaptive_config["enabled"]:
            print(f'*리랭커 생략 규칙:{adaptive_config["rule"]} 문턱 {adaptive_config["threshold"]} '
                  f'(상위 {adaptive_config["agree_k"]} 중 {adaptive_config["agree_m"]} 일치)')
        blocks["retrieve"] = Retrieve(embedder=embedder, search=search, reranker=reranker, recorder=recorder,
                                      cfg=RetrieveConfig(candidates=retrieve_config["candidates"],
                                                         top_k=retrieve_config["rerank_top"],
                                                         use_rerank=retrieve_config["use_rerank"],
                                                         pin_prefix=pin_prefix, pin_count=pin_count,
                                                         # [bong][2026-12-16] AR-009 리랭커 생략 (기본 끔) · 후보 내보내기
                                                         adaptive_rerank=adaptive_config["enabled"],
                                                         skip_rule=adaptive_config["rule"],
                                                         skip_threshold=float(adaptive_config["threshold"]),
                                                         agree_k=int(adaptive_config["agree_k"]),
                                                         agree_m=int(adaptive_config["agree_m"]),
                                                         keep_branches=bool(retrieve_config.get("keep_branches", False))))
        blocks["analyze"] = Analyze(decider=jev, chunks=chunks, recorder=recorder,
                                    cfg=AnalyzeConfig(drop_threshold=analyze_config["drop"],
                                                      min_keep=analyze_config["min_keep"],
                                                      use_target_check=analyze_config["target_check"],
                                                      target_check_min=analyze_config["target_min"],
                                                      target_check_top=analyze_config["target_top"],
                                                      target_threshold=analyze_config["target"],
                                                      max_evidence=analyze_config["max_evidence"],
                                                      parent_max_tokens=analyze_config["parent_max_tokens"],
                                                      total_max_tokens=analyze_config["total_max_tokens"],
                                                      j2_question=analyze_config.get("j2_question",
                                                                                     AnalyzeConfig.j2_question)))
        generate_config = sections["generate"]
        blocks["generate"] = Generate(llm=qwen_large, recorder=recorder,
                                      cfg=GenerateConfig(max_tokens=generate_config["max_tokens"],
                                                         history_turns=generate_config["history_turns"],
                                                         prompt=generate_config.get("prompt", "g3"),
                                                         # [bong][2026-12-07] config.toml 에 직접 쓴 프롬프트 글
                                                         system_prompt=generate_config.get("system_prompt", ""),
                                                         complex_prompt=generate_config.get("complex_prompt", ""),
                                                         # [bong][2026-12-14] 답 첫 줄 '근거: …' 떼기 (소형 SFT 3차, 기본 끔)
                                                         evidence_line=generate_config.get("evidence_line", False),
                                                         # [bong][2026-12-17] 이전 대화의 거절 답은 프롬프트에서 뺌 (기본 켬)
                                                         history_skip_refusal=generate_config.get("history_skip_refusal", True)))
        summarize_config = sections["summarize"]
        blocks["summarize"] = Summarize(llm=qwen_small, recorder=recorder,
                                        cfg=SummarizeConfig(passthrough_tokens=summarize_config["passthrough_tokens"],
                                                            passthrough_rel=summarize_config["passthrough_rel"],
                                                            max_tokens=small_config["max_tokens_summarize"],
                                                            use_json_schema=small_config["json_schema"]))
        blocks["aggregate"] = Aggregate(decider=jev, llm=qwen_small, recorder=recorder,
                                        cfg=AggregateConfig(conflict_threshold=config["jev"]["thresholds"]["conflict"],
                                                            max_tokens=small_config["max_tokens_aggregate"],
                                                            min_claim_overlap=sections["agent"].get("min_claim_overlap", 0.3)))
        reason_config = sections["reason"]
        #==============================================================
        # [bong][2026-12-13] Reason 단계에 쓸 모델 고르기 — [reason] llm = "large"(기본) | "small"
        # => 소형 답 모델 SFT 평가에서 [llm] 은 답 쓰기만 맡기고, 계산 · 비교 따지기는 [llm_small](qwen4) 에 남기려고
        # => 설정이 없으면 예전처럼 qwen_large 를 씀 (기존 동작 그대로)
        #==============================================================
        reason_llm_name:str = reason_config.get("llm", "large")
        if reason_llm_name == "small":
            reason_llm = qwen_small                      # [llm_small] 서버로 따지기
        else:
            reason_llm = qwen_large                      # [llm] 서버로 따지기 (기본)
        #==============================================================
        blocks["reason"] = Reason(decider=jev, llm=reason_llm, recorder=recorder,
                                  cfg=ReasonConfig(sufficient_threshold=config["jev"]["thresholds"]["sufficient"],
                                                   missing_threshold=config["jev"]["thresholds"]["missing"],
                                                   thinking=reason_config["thinking"],
                                                   max_tokens=reason_config["max_tokens"],
                                                   # [bong][2026-12-16] AR-001 클레임 단위 충분성 판정 (설정 없으면 꺼짐 — 예전 동작)
                                                   claim_mode=sections["agent"].get("claim_mode", "off"),
                                                   claim_threshold=sections["agent"].get("claim_threshold", 0.5),
                                                   # [bong][2026-12-16] 질문 항목 J7 전용 문턱 (없으면 claim_threshold 와 같음)
                                                   question_item_threshold=sections["agent"].get("question_item_threshold"),
                                                   max_claims=sections["agent"].get("max_claims", 6),
                                                   claim_merge_overlap=sections["agent"].get("min_claim_overlap", 0.3)))
        blocks["replan"] = Replan(decider=jev, recorder=recorder,
                                  cfg=ReplanConfig(second_threshold=config["jev"]["thresholds"]["route_second"]))
        # [bong][2026-12-24] AR-018 다음 질문 — 값이 틀리면 조용히 끄지 않고 멈춤
        next_mode = sections["agent"].get("next_question", "off")
        assert next_mode in NEXT_QUESTION_MODES, f'[agent].next_question is wrong:{next_mode}'
        blocks["next_question"] = NextQuestion(llm=qwen_large, recorder=recorder)

        # [bong][2026-12-01] 4단계 블록
        blocks["query"] = QueryAnalyze(decider=jev, recorder=recorder,
                                       cfg=QueryAnalyzeConfig(chitchat_threshold=config["jev"]["thresholds"]["chitchat"],
                                                              history_queries=retrieve_config.get("history_queries", 2),
                                                              # [bong][2026-12-07] 이어서 묻는 질문일 때만 앞 질문 붙이기
                                                              history_mode=retrieve_config.get("history_mode", "always"),
                                                              follow_up_threshold=retrieve_config.get("follow_up_threshold", 0.2),
                                                              # [bong][2026-12-07] 잡담 보강 판정 (정체 · 사용법 질문)
                                                              self_threshold=config["jev"]["thresholds"].get("chitchat_self", 0.0),
                                                              meta_threshold=config["jev"]["thresholds"].get("chitchat_meta", 0.0)))
        #==============================================================
        # [bong][2026-12-17] AR-011 [verify].polarity · contradict_threshold 전달 (없으면 끔 — 예전과 같음)
        #==============================================================
        verify_section = sections["verify"]
        #==============================================================
        # [bong][2026-12-18] AR-012 conformal 거르기 — action="conformal" · basis="cal" · threshold>0 · 보정표 적용 중일 때만
        #   => 하나라도 어긋나면 경고만 남기고 문턱을 안 넘김 (Verify 결과 · 답이 예전과 똑같음, spec FR-007 · FR-008)
        #==============================================================
        calibration_active = calibration_table is not None
        conformal = conformal_settings(verify_section=verify_section, calibration_active=calibration_active)
        if conformal["warning"]:
            print(f'[warn]conformal 거르기 안 씀:{conformal["warning"]}')
        elif conformal["active"]:
            print(f'*conformal 거르기:α={conformal["alpha"]} 문턱={conformal["threshold"]} ({conformal["basis"]})'
                  f' 빈 답 거절={conformal["refuse_when_empty"]}')
        #==============================================================
        blocks["verify"] = Verify(decider=jev, recorder=recorder,
                                  cfg=VerifyConfig(fail_threshold=config["jev"]["thresholds"]["verify"],
                                                   polarity=bool(verify_section.get("polarity", False)),
                                                   contradict_threshold=float(verify_section.get("contradict_threshold", 0.5)),
                                                   conformal_threshold=conformal["threshold"]))   # [bong][2026-12-18] AR-012 끔이면 None
        #==============================================================

        closers = [embedder, search, reranker, chunks, jev, qwen_large, qwen_small]

        #==============================================================
        # [bong][2026-12-02] 온톨로지 그래프 (온톨로지통합 설계서 6.6) — enabled 일 때만 블록을 만든다
        #   => 꺼 두면 블록도 저장소 연결도 없어서 지금 경로와 완전히 같다 (2단계 끝 기준)
        #==============================================================
        graph_config = dict(config.get("graph", {}))
        graph_config.update(overrides.get("graph", {}))
        if graph_config.get("enabled", False):
            graph_store = MongoGraphStore(uri=mongo_config["uri"], db=mongo_config["db"],
                                          entities=graph_config.get("entities", "kg_entities"),
                                          relations=graph_config.get("relations", "kg_relations"))
            blocks["graph"] = GraphExpand(store=graph_store, recorder=recorder,
                                          cfg=GraphExpandConfig(link_limit=graph_config.get("link_limit", 10),
                                                                max_facts=graph_config.get("max_facts", 30),
                                                                max_sections=graph_config.get("max_sections", 4),
                                                                time_filter=graph_config.get("time_filter", True),
                                                                conflict_edges=graph_config.get("conflict_edges", True)))
            closers.append(graph_store)
        #==============================================================
        #==============================================================
        # [bong][2026-12-16] AR-003 판 필터 — 설정 확인 · 운영 설정 고정 날짜 경고 · 판 메타 읽을 저장소
        #   => 원본 DB([mongo].db)만 본다 (세 갈래의 OKF 개념 DB 에는 판 필드가 없고, 필터도 원본 갈래에만 건다)
        #==============================================================
        version_setting = retrieve_config.get("version_filter", "current")
        assert version_setting in ["current", "all"], f'retrieve.version_filter is wrong:{version_setting}'
        # 경고는 설정 파일 값만 본다 (평가의 [eval.version_today] · --override 덮어쓰기는 일부러 고정한 것이라 경고하지 않음)
        warning = fixed_date_warning(config_path=config.get("_config_path", ""), retrieve_config=config.get("retrieve", {}))
        if warning:
            print(warning)
        #==============================================================
        # [bong][2026-12-17] AR-004 [versions] 절 + 덮어쓰기 — 판 필터가 all 이어도 판 간 상충 안내를 켜면 판 메타를 읽는다
        #   => 판 필터 all(옛 판 · 새 판 근거가 함께 들어옴)이 판 간 상충이 가장 잘 생기는 경우라서
        #==============================================================
        versions_config = dict(config.get("versions", {}))
        versions_config.update(overrides.get("versions", {}))
        conflict_policy = versions_config.get("conflict_policy", "current_first")
        assert conflict_policy in CONFLICT_POLICIES, f'versions.conflict_policy is wrong:{conflict_policy}'
        need_version_docs = version_setting != "all" or bool(versions_config.get("conflict_note", False))
        # [bong][2026-12-18] AR-004 US3 개정 요지 근거는 판 필터 all 질문에서만 쓰므로 판 메타가 꼭 있어야 한다
        if bool(versions_config.get("summary_evidence", False)):
            need_version_docs = True
        #==============================================================
        version_store = None
        if need_version_docs:                            # [bong][2026-12-17] AR-004 (예전: version_setting != "all")
            version_store = MongoIndexStore(uri=mongo_config["uri"], db=mongo_config["db"],
                                            vector_index=mongo_config["vector_index"],
                                            text_index=mongo_config["text_index"])
            closers.append(version_store)
        #==============================================================
        pipeline = Pipeline(blocks=blocks, chunks=chunks, closers=closers, config=config, recorder=recorder)
        pipeline.version_setting = version_setting       # [bong][2026-12-16] 덮어쓰기(--override) 반영 값
        pipeline.version_store = version_store
        pipeline.versions_config = versions_config      # [bong][2026-12-17] AR-004 덮어쓰기 반영 값
        pipeline.graph_config = graph_config
        pipeline.retrieve_config = retrieve_config
        pipeline.analyze_config = analyze_config
        pipeline.agent_config = sections["agent"]
        pipeline.routing_config = sections["routing"]
        pipeline.term_hint_on = bool(sections["generate"].get("term_hint", False))   # [bong][2026-12-18] AR-015 (덮어쓰기 반영)
        pipeline.verify_config = sections["verify"]
        pipeline.conformal_settings = conformal          # [bong][2026-12-18] AR-012 보정 적용 여부를 반영한 값
        return pipeline

    #------------------------------------------------------------------
    # 실행 기록에 남길 판 정보 (15.3 versions)
    # -out: versions:dict
    #------------------------------------------------------------------
    #------------------------------------------------------------------
    # [bong][2026-12-07] 실행 기록에 남길 답 생성 프롬프트 이름 => 설정 글이면 'config:해시 앞 8자리' (글이 바뀌면 이름도 바뀜)
    #------------------------------------------------------------------
    def _generate_prompt_name(self)->str:
        system_prompt = self.generate.cfg.system_prompt
        if not system_prompt:
            return self.generate.cfg.prompt
        prompt_text = system_prompt + "\n" + self.generate.cfg.complex_prompt
        return "config:" + hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:8]

    def versions(self)->dict:
        return {
            "app": APP_VERSION,
            "config_hash": self.config.get("_hash", ""),
            "prompts": {"generate": self._generate_prompt_name(), "summarize": self.summarize.info()["prompt"],
                        "aggregate": self.aggregate.info()["prompt"], "reason": self.reason.info()["prompt"]},
            "models": {"jev": self.config["jev"]["model"], "large": self.config["llm"]["model"] + "+MTP",
                       "small": self.config["llm_small"]["model"],
                       "embed": self.config["embed"]["model"], "rerank": self.config["rerank"]["model"]},
            "retrieve": {"mode": self.retrieve_config["mode"], "weights": self.retrieve_config["weights"],
                         "use_rerank": self.retrieve_config["use_rerank"],
                         # [bong][2026-12-16] AR-003 판 필터 설정
                         "version_filter": self.version_setting,
                         "version_today": self.retrieve_config.get("version_today", "")},
            "analyze": {"drop": self.analyze_config["drop"], "max_evidence": self.analyze_config["max_evidence"]},
        }

    #------------------------------------------------------------------
    # 질문 하나 답하기
    # -in : question = '부장 출장 숙박비 한도는?'
    # -option : history = [{"q","a"}] (default=[]), groups = ['all']
    # -option : mode = 'simple' | 'complex' (default='simple' — 자동 선택은 4단계)
    # -option : kind = 'ask' | 'eval' (실행 기록 종류), run_fields = runs 에 더 넣을 값
    # -option : generate = False 면 검색 · 판단까지만 (simple 검색 비교용)
    # -out: result:dict = {"run_id","answer","refused","hits","evidence","judged","timings_ms","counts",…}
    # [bong][2026-12-16] AR-010 -option : on_event = async def on_event(event:dict) — 주면 단계 · 근거 · 토큰 · reset · done
    #           사건을 차례로 보낸다 (CLI 스트리밍). 안 주면(default=None) 지금과 같은 경로 · 같은 결과 (평가 · MCP)
    #------------------------------------------------------------------
    async def ask(self, question:str, history:list|None=None, groups:list|None=None, mode:str="simple",
                  kind:str="ask", run_fields:dict|None=None, generate:bool=True, on_event=None)->dict:
        #==============================================================
        # [bong][2026-12-16] AR-010 사건 콜백이 없으면 예전 그대로
        #==============================================================
        if on_event is None:
            return await self._ask_core(question=question, history=history, groups=groups, mode=mode,
                                        kind=kind, run_fields=run_fields, generate=generate)

        # 사건 받는 곳을 이 질문(asyncio 작업)에만 걸고 끝나면 뗀다 — 블록들은 current_sink() 로 꺼내 씀
        sink = EventSink(on_event)
        sink_token = EVENT_SINK.set(sink)
        try:
            result = await self._ask_core(question=question, history=history, groups=groups, mode=mode,
                                          kind=kind, run_fields=run_fields, generate=generate)
        finally:
            EVENT_SINK.reset(sink_token)

        # 끝 — 최종 결과 그대로 + 스트리밍 기록 (reset 사유 · 잘림 · 빠진 기능)
        stream_info = {"resets": list(sink.resets), "truncated": sink.truncated, "degraded": list(sink.degraded),
                       "attempt": sink.attempt}
        await sink.emit({"type": "done", "result": result, "stream": stream_info})
        return result
        #==============================================================

    #------------------------------------------------------------------
    # [bong][2026-12-16] AR-010 질문 하나 답하기 본체 (예전 ask) — ask 가 사건 받는 곳을 걸고 부른다
    #------------------------------------------------------------------
    async def _ask_core(self, question:str, history:list|None=None, groups:list|None=None, mode:str="simple",
                        kind:str="ask", run_fields:dict|None=None, generate:bool=True)->dict:
        assert question, f'question is empty'
        assert mode in MODES, f'mode is wrong:{mode}'
        if history is None:
            history = []
        if groups is None:
            groups = ["all"]
        if run_fields is None:
            run_fields = {}

        query_text = make_query_text(question=question, history=history, history_count=self.history_queries)
        fields = {"question": question, "query": query_text, "mode": mode, "route": mode,
                  "turn": len(history) + 1, "user": {"id": "", "groups": groups}, "versions": self.versions()}
        fields.update(run_fields)
        run_id = self.recorder.start_run(kind, fields)

        #==============================================================
        # [bong][2026-12-07] simple · complex 경로도 후속 질문 판정으로 검색 질의를 정한다
        #   => auto 는 QueryAnalyze.run 안에서 J0 와 함께 판정하므로 여기서는 안 한다
        #==============================================================
        follow_output = None
        history_dropped = False          # [bong][2026-12-17] 새 주제라 답 생성에서 앞 대화를 뺐는지 (simple · complex 경로)
        if mode != "auto" and len(history) > 0:
            follow_output = await self.query.make_query(question=question, history=history)
            query_text = follow_output.query
            # [bong][2026-12-17] 새 주제면 답 생성에도 앞 대화를 넣지 않음 ([routing].drop_history_on_new_topic)
            if self._drop_history_on_new_topic() and is_new_topic(history=history, follow_up_p=follow_output.follow_up_p,
                                                                  history_used=follow_output.history_used):
                history = []
                history_dropped = True
        #==============================================================

        #==============================================================
        # [bong][2026-12-16] AR-003 판 결정 — 이 질문의 모든 검색(재검색 포함)에 같은 기준일을 쓴다
        #==============================================================
        version_decision = await self._decide_version(question=question)
        version_token = VERSION_DECISION.set(version_decision)
        search_errors:list = []                                # [bong][2026-12-24] 이 질문의 검색 오류 (_retrieve 가 더함)
        search_token = SEARCH_ERRORS.set(search_errors)
        try:
            #-------------------------------------------------------------------
            if mode == "auto":
                result = await self._ask_auto(question=question, history=history, groups=groups)
            #-------------------------------------------------------------------
            elif mode == "complex":
                result = await self._ask_complex(question=question, history=history, groups=groups, query_text=query_text)
            #-------------------------------------------------------------------
            else:
                result = await self._ask_simple(question=question, history=history, groups=groups, query_text=query_text,
                                                generate=generate)
        finally:
            VERSION_DECISION.reset(version_token)
            SEARCH_ERRORS.reset(search_token)
        await self._mark_search_errors(result=result, search_errors=search_errors)   # [bong][2026-12-24] 오류를 결과에 남김
        result["version"] = version_decision           # [bong][2026-12-16] 쓴 기준일 · 출처 · 걸러진 문서 (평가 행에도 남김)
        # [bong][2026-12-17] AR-004 판 시점 안내가 붙은 상충 수 (평가에서 켬/끔 비교, FR-010)
        version_notes = 0
        for conflict in result.get("conflicts") or []:
            if conflict.get("version_note"):
                version_notes += 1
        result["version_notes"] = version_notes
        #==============================================================
        # [bong][2026-12-18] AR-004 US3 개정 요지 근거 — 켬일 때만 결과 키를 넣음 (끔이면 결과 모양이 예전과 같음)
        #==============================================================
        revision_row = version_decision.pop("_revision_row", None)
        if bool(self.versions_config.get("summary_evidence", False)):
            result["revision_evidence"] = revision_row is not None
            evidence_rows = result.get("evidence")
            if revision_row is not None and isinstance(evidence_rows, list):
                known_eids = [row.get("eid") for row in evidence_rows]       # 근거 목록에 이미 있는 번호
                if revision_row["eid"] not in known_eids:
                    evidence_rows.append(revision_row)
        #==============================================================
        result["run_id"] = run_id
        #==============================================================
        # [bong][2026-12-18] AR-015 사전이 붙인 추가 질의 (사전 켬일 때만 키를 넣음 — 끔이면 결과 모양이 예전과 같음)
        #==============================================================
        if self._term_map() is not None:
            used_query = result.get("query", query_text)
            queries_used = self._queries_with_terms(query_text=used_query, question=question)
            result["term_queries"] = queries_used[1:]
        #==============================================================
        # [bong][2026-12-07] simple · complex 에서 한 후속 판정을 결과 · 호출 수에 더함
        if follow_output is not None:
            result["follow_up_p"] = follow_output.follow_up_p
            result["history_used"] = follow_output.history_used
            result["history_dropped"] = history_dropped      # [bong][2026-12-17]
            result["counts"]["jev"] += follow_output.jev_calls
            result["degraded"].extend(follow_output.degraded)
        result.pop("_evidence_objects", None)     # 내부 전달용 (complex 강제 때 남아 있음)
        result.pop("_generate_extra", None)
        if "route" not in result:
            result["route"] = mode
        # [bong][2026-12-16] AR-010 스트리밍이 대체(한 번에 받기)로 바뀌었으면 빠진 기능에 'stream_fallback'
        stream_sink = current_sink()
        if stream_sink is not None:
            for degraded_name in stream_sink.degraded:
                if degraded_name not in result["degraded"]:
                    result["degraded"].append(degraded_name)

        status = "error" if result.get("error") else "ok"
        run_output = {
            "answer": result["answer"], "refused": result["refused"], "sufficient": result.get("sufficient"),
            "route": result["route"], "route_upgraded": result.get("route_upgraded", False),
            "qtype": result.get("qtype"),
            # [bong][2026-12-07] 실제로 쓴 검색 질의 · 후속 판정 (시작 때 적은 query 는 앞 질문을 붙인 값이라 덮어씀)
            "query": result.get("query", query_text), "follow_up_p": result.get("follow_up_p"),
            "history_used": result.get("history_used"),
            "degraded": result["degraded"], "rounds": result.get("rounds", 1),
            "citations": result["citations"], "timings_ms": dict(result["timings_ms"]), "counts": result["counts"],
            "version": result["version"],              # [bong][2026-12-16] AR-003 판 필터 기준일 · 출처
            "version_notes": result["version_notes"],  # [bong][2026-12-17] AR-004 판 시점 안내 붙은 상충 수
        }
        # [bong][2026-12-18] AR-004 개정 요지 근거를 넣었는지 — summary_evidence 켬일 때만 (끔이면 기록 모양 그대로)
        if "revision_evidence" in result:
            run_output["revision_evidence"] = result["revision_evidence"]
        self.recorder.end_run(run_id, status, run_output)
        return result

    #==================================================================
    # [bong][2026-12-16] AR-003 판 필터
    #==================================================================

    #------------------------------------------------------------------
    # 판 메타 읽기 (실행 동안 한 번) => 준비 확인 + 문서별 판 메타
    # -out: 없음 (self.version_ready · version_reason · version_docs 채움)
    #------------------------------------------------------------------
    async def _load_versions(self):
        if self.version_loaded:
            return
        self.version_loaded = True
        if self.version_store is None:
            self.version_reason = "판 필터 설정 all 또는 저장소 없음"
            return

        try:
            ready, reason = await self.version_store.version_filter_ready()
            docs = await self.version_store.list_version_docs()
        except Exception as e:
            print(f'[error]Pipeline._load_versions=>판 메타 읽기 실패, 판 필터 끔:{e}')
            self.version_reason = f'판 메타 읽기 실패: {e}'
            return

        for doc in docs:
            counts = doc.get("counts") or {}
            self.version_docs[doc["_id"]] = {"version_group": doc.get("version_group"),
                                             "valid_from": doc.get("valid_from"), "valid_to": doc.get("valid_to"),
                                             "superseded_by": doc.get("superseded_by"),
                                             "chunks": counts.get("chunks", 0)}
            # [bong][2026-12-18] AR-004 개정 요지 · 제목 (versions --summarize --apply 가 저장한 것만 — 없으면 키 없음)
            if doc.get("revision_summary"):
                self.version_docs[doc["_id"]]["revision_summary"] = doc["revision_summary"]
                self.version_docs[doc["_id"]]["title"] = doc.get("title") or ""
        self.version_ready = ready
        self.version_reason = reason
        if not ready:
            print(f'[warn]판 필터 꺼짐({reason}) — `versions --apply` 나 `index` 를 한 번 돌리면 켜집니다')

    #------------------------------------------------------------------
    # 질문 하나의 판 결정 => 기준일(질문 > version_today > graph.today > 오늘) · 방식 · 걸러지는 문서
    # -in : question
    # -out: decision:dict (version_policy.decide_version 참고)
    #------------------------------------------------------------------
    async def _decide_version(self, question:str)->dict:
        await self._load_versions()
        base_date, base_source = resolve_base_date(retrieve_config=self.retrieve_config, graph_config=self.graph_config)
        with self.recorder.span("version", stage="retrieve", kind="stage") as span:
            decision = decide_version(question=question, setting=self.version_setting, base_date=base_date,
                                      base_source=base_source, ready=self.version_ready, docs_meta=self.version_docs)
            # retrieve 단계 기록 — 방식 · 기준일 · 출처 · 걸러진 문서 · 청크 수 (FR-009, plan obs)
            span.set(input={"setting": self.version_setting, "base_date": base_date, "base_source": base_source,
                            "ready": self.version_ready, "reason": self.version_reason},
                     output={"filter": decision["filter"], "date": decision["date"], "source": decision["source"],
                             "excluded_docs": decision["excluded_docs"],
                             "excluded_chunks": decision["excluded_chunks"]})
        return decision

    #------------------------------------------------------------------
    # Retrieve 부르기 => 이 질문의 판 기준일을 입력에 넣는다 (방식이 all · off 면 None)
    # -in : inp = RetrieveInput
    # -out: RetrieveOutput
    #------------------------------------------------------------------
    async def _retrieve(self, inp:RetrieveInput):
        decision = VERSION_DECISION.get()
        if decision is not None and decision.get("date"):
            inp.version_date = decision["date"]
        # [bong][2026-12-16] AR-010 진행 표시 — 검색 시작 · 끝(후보 수). 사건 받는 곳이 없으면 예전 그대로
        sink = current_sink()
        if sink is None:
            retrieve_output = await self.retrieve.run(inp)
            self._note_search_error(retrieve_output)           # [bong][2026-12-24]
            return retrieve_output
        await sink.stage(name="retrieve", status="start", info={"queries": len(inp.queries)})
        retrieve_output = await self.retrieve.run(inp)
        self._note_search_error(retrieve_output)               # [bong][2026-12-24]
        await sink.stage(name="retrieve", status="end", info={"hits": len(retrieve_output.hits)})
        return retrieve_output

    #==================================================================
    # [bong][2026-12-24] 검색 실패 처리 — 검색 서버 오류를 '문서에 없음' 거절로 보이지 않게
    #   1) 첫 검색 실패              → 근거 고르기 · 생성 없이 바로 오류 답 (_search_error_result)
    #   2) 뒤 검색(재검색 · 재시도) 실패 → 더 검색하지 않음 (실패할 때마다 30초씩 기다리므로)
    #        마지막 답이 거절이면 오류 답으로 바꾸고, 앞 근거로 답했으면 답은 두고 degraded 에만 남김
    #==================================================================

    #------------------------------------------------------------------
    # 검색이 실패했는지
    # -in : retrieve_output = RetrieveOutput (status 가 없는 시험용 가짜는 성공으로 봄)
    # -out: is_failed:bool
    #------------------------------------------------------------------
    @staticmethod
    def _is_search_failed(retrieve_output)->bool:
        return getattr(retrieve_output, "status", "ok") == "error"

    #------------------------------------------------------------------
    # 검색이 실패했으면 이 질문의 오류 목록에 더함
    # -in : retrieve_output = RetrieveOutput
    #------------------------------------------------------------------
    def _note_search_error(self, retrieve_output):
        if not self._is_search_failed(retrieve_output):
            return
        error_text = retrieve_output.error
        if not error_text:
            error_text = "검색 실패 (이유 없음)"
        print(f'[error]Pipeline._retrieve=>검색 실패:{error_text}')
        search_errors = SEARCH_ERRORS.get()
        if search_errors is not None:                          # _ask_core 밖에서 부르면(시험) 목록이 없음
            search_errors.append(error_text)

    #------------------------------------------------------------------
    # 이 질문에서 검색이 한 번이라도 실패했는지 => True 면 거절 재시도 같은 추가 검색을 하지 않음
    # -out: bool
    #------------------------------------------------------------------
    @staticmethod
    def _has_search_error()->bool:
        search_errors = SEARCH_ERRORS.get()
        return search_errors is not None and len(search_errors) > 0

    #------------------------------------------------------------------
    # 첫 검색이 실패했을 때의 결과 => 근거 · 생성 없이 오류 답 (키 모양은 다른 경로의 공통 부분과 같음)
    # -in : query_text, error = 'mongo: 검색 실패(hybrid): …', timings = 단계별 ms, degraded, counts
    # -out: result:dict (refused = False — 거절이 아니라 오류, error = 오류 글)
    #------------------------------------------------------------------
    def _search_error_result(self, query_text:str, error:str|None, timings:dict, degraded:list, counts:dict)->dict:
        result = self._base_result(query_text=query_text, hits=[], evidence=[], judged=[], generate_output=None,
                                   timings=self._round_timings(timings), degraded=degraded + [SEARCH_ERROR_NAME],
                                   counts=counts)
        result["answer"] = SEARCH_ERROR_TEXT
        result["refused"] = False
        result["error"] = error or "검색 실패 (이유 없음)"
        return result

    #------------------------------------------------------------------
    # 검색 오류를 최종 결과에 남기기 (모든 경로 공통, 오류가 없으면 아무것도 안 함)
    #   => 거절로 끝났으면 '문서에 없다' 고 말할 수 없으므로 오류 답으로 바꿈 (평가에서는 오류 줄 → 다시 잼)
    # -in : result = 경로가 만든 결과 (고침), search_errors = 이 질문의 검색 오류 글 목록
    #------------------------------------------------------------------
    async def _mark_search_errors(self, result:dict, search_errors:list):
        if len(search_errors) == 0:
            return

        # 1) 빠진 기능 표시
        if SEARCH_ERROR_NAME not in result["degraded"]:
            result["degraded"].append(SEARCH_ERROR_NAME)

        # 2) 거절이면 오류 답으로 바꿈 (근거 · 재시도 기록은 원인을 볼 수 있게 그대로 둠)
        if result.get("refused"):
            result["answer"] = SEARCH_ERROR_TEXT
            result["refused"] = False
            result["citations"] = []
            result["generation"] = None                        # 이 글은 모델이 쓴 답이 아님
            if not result.get("error"):
                result["error"] = search_errors[0]

        # 3) 스트리밍이면 화면에도 — 이미 흘린 거절 답이 있으면 지우고 오류 답을 보냄
        sink = current_sink()
        is_error_answer = result["answer"] == SEARCH_ERROR_TEXT
        if sink is not None and is_error_answer:
            if sink.tokens_in_attempt > 0:
                await sink.reset("search_error")
            await sink.token(SEARCH_ERROR_TEXT)

    #==================================================================
    # [bong][2026-12-17] AR-004 US1 판끼리 상충할 때 시점으로 설명하기
    #==================================================================

    #------------------------------------------------------------------
    # 상충마다 판 시점 안내 채우기 => 같은 규정의 다른 판끼리 상충이면 Conflict.version_note (생성 직전, 모든 경로 공통)
    # -in : inp = GenerateInput (conflicts · facts · evidence 를 봄, conflicts 의 version_note 를 고침)
    # -in : decision = 이 질문의 판 결정 (None 이면 판 기능 없음)
    # -out: notes:int = 안내가 붙은 상충 수
    #       => 끄면(conflict_note=false) 모든 version_note 를 '' 로 (Verify 뒤 다시 생성에서도 같은 결과)
    #------------------------------------------------------------------
    def _attach_version_notes(self, inp:GenerateInput, decision:dict|None)->int:
        is_enabled = bool(self.versions_config.get("conflict_note", False))
        can_label = decision is not None and bool(decision.get("label_date")) and len(self.version_docs) > 0

        # 1) 판 정책 — current_first 일 때만 Generate 가 "현행 판 기준" 지시를 붙인다
        if is_enabled:
            inp.version_conflict_policy = self.versions_config.get("conflict_policy", "current_first")
        else:
            inp.version_conflict_policy = ""

        # 2) 상충마다 안내 글
        notes = 0
        for conflict in inp.conflicts:
            if not (is_enabled and can_label):
                conflict.version_note = ""
                continue
            conflict.version_note = conflict_version_note(conflict=conflict, facts=inp.facts, evidence=inp.evidence,
                                                          version_docs=self.version_docs,
                                                          label_date=decision["label_date"],
                                                          from_question=decision.get("source") == "question",
                                                          # [bong][2026-12-18] AR-004 US2 새 판 개정 요지 한 줄 (기본 끔)
                                                          with_summary=bool(self.versions_config.get("summary_in_conflict", False)))
            if conflict.version_note:
                notes += 1
        return notes

    #------------------------------------------------------------------
    # [bong][2026-12-18] AR-004 US3 판 비교 질문에 개정 요지 근거 1개 더하기 (spec FR-009, 기본 끔)
    #   => 판 필터가 all 로 정해진 질문 + [versions].summary_evidence = true 일 때만
    #   => 더한 근거는 decision 에 적어 두고(같은 질문의 모든 생성 경로가 같은 dict 를 봄) ask 끝에서 결과 근거 목록에 넣는다
    # -in : inp = GenerateInput (evidence 끝에 하나 더함)
    # -in : decision = 이 질문의 판 결정 (None 이면 아무것도 안 함)
    # -out: added:bool = 근거를 더했는지
    #------------------------------------------------------------------
    def _attach_revision_evidence(self, inp:GenerateInput, decision:dict|None)->bool:
        is_enabled = bool(self.versions_config.get("summary_evidence", False))
        if not is_enabled or decision is None:
            return False
        if decision.get("filter") != "all" or inp.direct:
            return False                                   # 판 비교 질문이 아님 · 잡담 답

        # 근거에 없는 판의 제목 (요지가 있는 판만 title 을 들고 있음)
        doc_titles:dict = {}
        for doc_id, meta in self.version_docs.items():
            if meta.get("title"):
                doc_titles[doc_id] = meta["title"]
        item = revision_evidence(evidence=inp.evidence, version_docs=self.version_docs, decision=decision,
                                 doc_titles=doc_titles)
        if item is None:
            return False
        inp.evidence.append(item)
        decision["revision_evidence"] = item.eid           # 결과 · 실행 기록용 (켬일 때만 키가 생김)
        decision["_revision_row"] = {"eid": item.eid, "doc_id": item.doc_id, "doc_title": item.doc_title,
                                     "chunk_ids": [], "rel": None, "round": 0, "tokens": item.tokens,
                                     "text": item.text, "source": item.source, "version": item.version,
                                     "section_id": None, "path": [], "page_from": None, "page_to": None}
        return True
    #==================================================================

    #------------------------------------------------------------------
    # Generate 부르기 => 근거마다 판 표시를 붙인다 (판 묶음 문서만, 기준일 = 질문 기준일 또는 기본 기준일)
    # -in : inp = GenerateInput
    # -out: GenerateOutput
    #------------------------------------------------------------------
    async def _generate(self, inp:GenerateInput):
        decision = VERSION_DECISION.get()
        # [bong][2026-12-17] AR-004 판 필터 all 이면 근거 판 표시는 예전처럼 안 붙임
        #   => AR-004 가 all 에서도 판 메타를 읽게 되어(상충 안내용) 이 조건이 없으면 all 의 근거 줄이 바뀐다
        if decision is not None and self.version_setting != "all":
            for item in inp.evidence:
                meta = self.version_docs.get(item.doc_id)          # 그래프 · OKF 근거는 없을 수 있음 → ''
                item.version = version_label(meta=meta, label_date=decision["label_date"])
        self._attach_version_notes(inp=inp, decision=decision)    # [bong][2026-12-17] AR-004 판 간 상충 시점 안내
        self._attach_revision_evidence(inp=inp, decision=decision)  # [bong][2026-12-18] AR-004 US3 개정 요지 근거
        #==============================================================
        # [bong][2026-12-18] AR-015 (선택 실험) [generate].term_hint 켬 + 사전 켬 → 걸린 일상어만 '[용어] 할아버지 = 조부모'
        #   => 기본 끔 — 끔이면 term_hints 가 비어 프롬프트가 지금과 같다. 잡담(direct) 답에는 안 붙임
        #==============================================================
        if self.term_hint_on and not inp.direct:
            inp.term_hints = hint_lines(question=inp.question, term_map=self._term_map())
        #==============================================================
        #==============================================================
        # [bong][2026-12-16] AR-010 생성 직전 — 근거 목록 사건(인용 번호 범위) + 진행 표시
        # => 이 질문에서 이미 흘린 답이 있는데 다시 생성하면(정해진 reset 을 안 낸 경로) 안전하게 reset("regenerate")
        #==============================================================
        sink = current_sink()
        if sink is None:
            return await self.generate.run(inp)
        if sink.tokens_in_attempt > 0:
            await sink.reset("regenerate")
        evidence_items:list = []
        for item in inp.evidence:
            evidence_items.append({"eid": item.eid, "doc_name": item.doc_title, "snippet": item.text[:160],
                                   "version": item.version, "rel": item.rel, "chunk_ids": list(item.chunk_ids)})
        await sink.emit({"type": "evidence", "items": evidence_items, "direct": inp.direct})
        await sink.stage(name="generate", status="start", info={"evidence": len(evidence_items)})
        generate_output = await self.generate.run(inp)
        await sink.stage(name="generate", status="end", info={"refused": generate_output.refused})
        return generate_output
        #==============================================================

    #==================================================================
    # simple 경로 (2단계)
    #==================================================================

    #------------------------------------------------------------------
    # simple => Retrieve → Analyze → Generate
    #------------------------------------------------------------------
    async def _ask_simple(self, question:str, history:list, groups:list, query_text:str, generate:bool)->dict:
        start_time = time.perf_counter()
        timings:dict = {}
        degraded:list = []

        # 1) Retrieve — [bong][2026-12-18] AR-015 사전 단어가 있으면 용어 붙인 질의를 추가 (끔이면 [query_text] 그대로)
        queries = self._queries_with_terms(query_text=query_text, question=question)
        retrieve_output = await self._retrieve(RetrieveInput(queries=queries, groups=groups))
        timings["retrieve"] = round(sum(retrieve_output.timings_ms.values()), 1)
        degraded.extend(retrieve_output.degraded)
        # [bong][2026-12-24] 검색 실패면 여기서 끝 — 근거 0개로 이어 가면 '문서에 없음' 거절이 됨
        if self._is_search_failed(retrieve_output):
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            timings["retrieve"] = elapsed_ms                   # 실패하면 블록이 검색 시간을 안 주므로 직접 잰 값
            timings["total"] = elapsed_ms
            result = self._search_error_result(query_text=query_text, error=retrieve_output.error, timings=timings,
                                               degraded=degraded, counts=self._empty_counts())
            result["stage_timings_ms"] = {"retrieve": retrieve_output.timings_ms, "analyze": {}}
            if not generate:                                   # 검색만 비교할 때는 답 글이 없음 (정상일 때와 같게)
                result["answer"] = ""
                result["refused"] = None
            return result

        # 2) Analyze — 판단 기준 질문은 검색 질의와 같게 (멀티턴 생략 질문을 이전 질문으로 보충)
        start_stage = time.perf_counter()
        analyze_output = await self.analyze.run(AnalyzeInput(question=query_text, hits=retrieve_output.hits,
                                                             pinned_chunk_ids=retrieve_output.pinned))   # [bong][2026-12-11]
        timings["analyze"] = round((time.perf_counter() - start_stage) * 1000, 1)
        degraded.extend(analyze_output.degraded)

        # 3) Generate
        generate_output = None
        if generate:
            start_stage = time.perf_counter()
            generate_output = await self._generate(GenerateInput(question=question, history=history,
                                                                    evidence=analyze_output.evidence))
            timings["generate"] = round((time.perf_counter() - start_stage) * 1000, 1)
        timings["total"] = round((time.perf_counter() - start_time) * 1000, 1)

        counts = self._empty_counts()
        counts["jev"] = analyze_output.jev_calls
        result = self._base_result(query_text=query_text, hits=retrieve_output.hits, evidence=analyze_output.evidence,
                                   judged=analyze_output.judged, generate_output=generate_output, timings=timings,
                                   degraded=degraded, counts=counts)
        result["stage_timings_ms"] = {"retrieve": retrieve_output.timings_ms, "analyze": analyze_output.timings_ms}
        result["counts"]["evidence_tokens"] = analyze_output.evidence_tokens
        return result

    #==================================================================
    # complex 경로 (3단계, 7장 루프)
    #==================================================================

    #------------------------------------------------------------------
    # complex => 라운드마다 Retrieve → Analyze → Summarize(새 근거) → Aggregate → Reason
    #            충분하거나 상한에 걸리면 멈추고, 아니면 Replan → 다음 라운드. 끝에 Generate
    #------------------------------------------------------------------
    async def _ask_complex(self, question:str, history:list, groups:list, query_text:str,
                           first_round:dict|None=None, reason_llm:bool=True, generate_prompt:str|None=None)->dict:
        # [bong][2026-12-01] first_round = auto 경로가 이미 한 첫 라운드 (검색 · 판단 결과, 시작 시각, 호출 수, 시간)
        start_time = first_round["start_time"] if first_round else time.perf_counter()
        agent = self.agent_config
        timings = {"retrieve": 0.0, "analyze": 0.0, "summarize": 0.0, "aggregate": 0.0, "reason": 0.0,
                   "replan": 0.0, "generate": 0.0}
        counts = self._empty_counts()
        degraded:list = []
        if first_round:
            timings.update(first_round["timings"])
            counts = first_round["counts"]
            degraded = list(first_round["degraded"])

        seen_chunk_ids:set = set()          # 이미 판정한 청크 (재판정하지 않음)
        evidence_all:list = []
        notes_all:list = []
        first_hits:list = []
        judged_all:list = []
        queries = self._queries_with_terms(query_text=query_text, question=question)   # [bong][2026-12-18] AR-015 첫 라운드만 (재검색은 Replan 질의)
        doc_filter = None
        aggregate_output = None
        reason_output = None
        rounds_trace:list = []
        rounds_done = 0
        #==============================================================
        # [bong][2026-12-24] AR-018 다음 질문 상태
        #   finished = 모델이 "더 없음" 이라 했거나 횟수를 다 씀 → Replan 으로 가지 않음 (모델 실패면 False → 예전 방식)
        #   prefilled = needed 방식에서 이미 찾아 둔 새 근거 → 다음 라운드는 검색 없이 정리(3~5단계)만
        #==============================================================
        next_mode = self._next_question_mode()
        next_state:dict = {"asked": [], "trace": [], "used": False, "finished": False}
        prefilled:list|None = None
        #==============================================================

        for round_no in range(agent["max_rounds"]):
            round_trace = {"round": round_no, "queries": list(queries), "doc_filter": doc_filter}

            # 0) 상한 — 둘째 라운드부터 시간 · 호출 수 확인 (7장)
            elapsed_sec = time.perf_counter() - start_time
            used_qwen = counts["qwen_large"] + counts["qwen_small"]
            remaining_evidence = agent["complex_max_evidence"] - len(evidence_all)
            remaining_tokens = agent["complex_total_max_tokens"] - self._tokens_of(evidence_all)
            over_budget = (elapsed_sec > agent["time_budget_complex"] or counts["jev"] >= agent["max_jev_calls"]
                           or used_qwen >= agent["max_qwen_calls"] or remaining_evidence <= 0 or remaining_tokens <= 0)
            if round_no > 0 and over_budget and prefilled is None:       # [bong][2026-12-24] AR-018 이미 찾아 둔 근거는 정리까지 함
                round_trace["stopped"] = "budget"
                rounds_trace.append(round_trace)
                break
            rounds_done = round_no + 1
            await emit_stage(name="reason", status="start", info={"round": round_no + 1})   # [bong][2026-12-16] AR-010 라운드 진행 표시

            #==============================================================
            # [bong][2026-12-24] AR-018 다음 질문으로 이미 찾아 둔 근거면 1) · 2) 를 건너뜀
            #==============================================================
            if prefilled is not None:
                new_evidence = prefilled
                prefilled = None
                round_trace["new_evidence"] = [item.eid for item in new_evidence]
            #==============================================================
            else:
                # 1) Retrieve — 재검색은 새 청크만, 상한 research_new_max
                #    [bong][2026-12-01] auto 가 넘긴 첫 라운드는 다시 하지 않는다
                reuse_first = first_round is not None and round_no == 0
                stage_start = time.perf_counter()
                #-------------------------------------------------------------------
                if reuse_first:
                    retrieve_output = first_round["retrieve_output"]
                #-------------------------------------------------------------------
                else:
                    top_k = self.retrieve_config["rerank_top"] if round_no == 0 else agent["research_new_max"]
                    retrieve_output = await self._retrieve(RetrieveInput(queries=queries, groups=groups,
                                                                            doc_ids=doc_filter,
                                                                            exclude_chunk_ids=sorted(seen_chunk_ids),
                                                                            top_k=top_k))
                    timings["retrieve"] += (time.perf_counter() - stage_start) * 1000
                    degraded.extend(retrieve_output.degraded)
                    #==============================================================
                    # [bong][2026-12-24] 검색 실패 — 첫 라운드면 오류 답으로 끝, 재검색이면 앞 근거로 답함
                    #==============================================================
                    if self._is_search_failed(retrieve_output):
                        round_trace["stopped"] = "search_error"
                        rounds_trace.append(round_trace)
                        if round_no > 0:
                            break
                        timings["total"] = (time.perf_counter() - start_time) * 1000
                        result = self._search_error_result(query_text=query_text, error=retrieve_output.error,
                                                           timings=timings, degraded=degraded, counts=counts)
                        result.update({"rounds": rounds_done, "rounds_trace": rounds_trace, "sufficient": None,
                                       "p_sufficient": None})
                        return result
                    #==============================================================
                if round_no == 0:
                    first_hits = list(retrieve_output.hits)
                for hit in retrieve_output.hits:
                    seen_chunk_ids.add(hit.chunk_id)
                round_trace["hits"] = len(retrieve_output.hits)

                # 2) Analyze — 새 근거만 (앞 라운드 근거 뒤 번호, 남은 근거 수 · 토큰)
                stage_start = time.perf_counter()
                used_chunk_ids:list = []
                for item in evidence_all:
                    used_chunk_ids.extend(item.chunk_ids)
                #-------------------------------------------------------------------
                if reuse_first:
                    analyze_output = first_round["analyze_output"]       # 호출 수 · 시간은 이미 counts · timings 에
                #-------------------------------------------------------------------
                else:
                    analyze_output = await self.analyze.run(AnalyzeInput(
                        question=query_text, hits=retrieve_output.hits, max_evidence=max(remaining_evidence, 1),
                        total_max_tokens=max(remaining_tokens, 1), eid_start=len(evidence_all) + 1,
                        used_chunk_ids=used_chunk_ids, round=round_no,
                        pinned_chunk_ids=retrieve_output.pinned))           # [bong][2026-12-11] nav 예약
                    timings["analyze"] += (time.perf_counter() - stage_start) * 1000
                    counts["jev"] += analyze_output.jev_calls
                    degraded.extend(analyze_output.degraded)
                judged_all.extend(analyze_output.judged)
                new_evidence = list(analyze_output.evidence)
                evidence_all.extend(new_evidence)
                round_trace["new_evidence"] = [item.eid for item in new_evidence]

            #==============================================================
            # [bong][2026-12-24] AR-018 always — 첫 근거를 고른 직후 빠진 단계를 물어 채움 (근거가 하나도 없어도 물음)
            #   => 근거를 다시 담았으므로 이번 라운드의 '새 근거' 는 담은 근거 전부
            #==============================================================
            if next_mode == "always" and round_no == 0:
                evidence_all, notes_all, _ = await self._fill_missing_steps(
                    query_text=query_text, groups=groups, evidence=evidence_all, notes=notes_all, state=next_state,
                    start_time=start_time, timings=timings, counts=counts, degraded=degraded)
                new_evidence = list(evidence_all)
                round_trace["new_evidence"] = [item.eid for item in new_evidence]
            #==============================================================

            # 근거가 하나도 없으면 더 볼 것이 없다 (첫 라운드) → 거절로
            if len(evidence_all) == 0:
                round_trace["stopped"] = "no_evidence"
                rounds_trace.append(round_trace)
                break
            # 재검색에서 새 근거가 없으면 앞 라운드 추론 그대로 (27B 를 다시 부르지 않음)
            if round_no > 0 and len(new_evidence) == 0:
                round_trace["stopped"] = "no_new_evidence"
                rounds_trace.append(round_trace)
                break

            # 3) Summarize — 새 근거만 (4B, 동시에)
            #    [bong][2026-12-01] ablation: agent.use_summarize = false 면 모두 원문 통과
            stage_start = time.perf_counter()
            if len(new_evidence) > 0 and not agent.get("use_summarize", True):
                for item in new_evidence:
                    notes_all.append(Note(eid=item.eid, passthrough=True))
            elif len(new_evidence) > 0:
                summarize_output = await self.summarize.run(SummarizeInput(question=query_text, evidence=new_evidence))
                notes_all.extend(summarize_output.notes)
                counts["qwen_small"] += summarize_output.llm_calls
                counts["tokens_in_small"] += summarize_output.tokens_in
                counts["tokens_out_small"] += summarize_output.tokens_out
                degraded.extend(summarize_output.degraded)
            timings["summarize"] += (time.perf_counter() - stage_start) * 1000

            # 4) Aggregate — 노트 전체
            #    [bong][2026-12-01] ablation: agent.use_aggregate = false 면 사실을 합치지 않고 노트 사실 그대로 (상충 판정 없음)
            stage_start = time.perf_counter()
            if agent.get("use_aggregate", True):
                aggregate_output = await self.aggregate.run(AggregateInput(question=query_text, notes=notes_all))
            else:
                aggregate_output = await Aggregate(decider=None, llm=None).run(AggregateInput(question=query_text,
                                                                                               notes=notes_all))
            timings["aggregate"] += (time.perf_counter() - stage_start) * 1000
            counts["jev"] += aggregate_output.jev_calls
            counts["qwen_small"] += aggregate_output.llm_calls
            degraded.extend(aggregate_output.degraded)

            # 5) Reason
            stage_start = time.perf_counter()
            reason_output = await self.reason.run(ReasonInput(
                question=query_text, evidence=evidence_all, notes=notes_all, facts=aggregate_output.facts,
                topics=aggregate_output.topics, conflicts=aggregate_output.conflicts, use_llm=reason_llm,
                jev_budget=max(0, agent["max_jev_calls"] - counts["jev"])))     # [bong][2026-12-16] AR-001 Jev 상한 안에서만 클레임 판정
            timings["reason"] += (time.perf_counter() - stage_start) * 1000
            counts["jev"] += reason_output.jev_calls
            counts["qwen_large"] += reason_output.llm_calls
            counts["tokens_in_large"] += reason_output.tokens_in
            counts["tokens_out_large"] += reason_output.tokens_out
            degraded.extend(reason_output.degraded)
            round_trace["p_sufficient"] = reason_output.p_sufficient
            round_trace["missing"] = list(reason_output.reasoning.missing)
            # [bong][2026-12-16] AR-001 라운드마다 클레임 판정 요약 (켜져 있을 때만 — 꺼져 있으면 기록 모양 그대로)
            if len(reason_output.claims) > 0 or reason_output.claim_note:
                round_trace["claims"] = [{"text": claim.text, "source": claim.source, "p": claim.p,
                                          "sufficient": claim.sufficient} for claim in reason_output.claims]
                if reason_output.claim_note:
                    round_trace["claim_note"] = reason_output.claim_note

            # 6) 충분하면 멈춤, 마지막 라운드면 멈춤
            is_last_round = round_no == agent["max_rounds"] - 1
            if reason_output.sufficient or is_last_round:
                round_trace["stopped"] = "sufficient" if reason_output.sufficient else "max_rounds"
                rounds_trace.append(round_trace)
                break

            #==============================================================
            # [bong][2026-12-24] AR-018 근거가 부족할 때 — Replan(원래 질문 되풀이) 대신 빠진 단계를 물어 찾음
            #   => always 는 첫 라운드에 이미 물었으므로 여기서 끝냄. needed 는 지금 묻고, 새 근거가 있으면 정리 라운드로
            #==============================================================
            if next_mode == "needed" and not next_state["used"]:
                evidence_all, notes_all, added = await self._fill_missing_steps(
                    query_text=query_text, groups=groups, evidence=evidence_all, notes=notes_all, state=next_state,
                    start_time=start_time, timings=timings, counts=counts, degraded=degraded)
                if len(added) > 0:
                    prefilled = added
                    round_trace["stopped"] = "next_question"
                    rounds_trace.append(round_trace)
                    continue
            if next_state["finished"]:
                round_trace["stopped"] = "next_question_done"
                rounds_trace.append(round_trace)
                break
            #==============================================================

            # 7) Replan — 후보 문서 = 이번 검색 결과 · 근거에 나온 문서 (순서 유지, ≤ 8)
            stage_start = time.perf_counter()
            candidate_doc_ids:list = []
            for hit in list(retrieve_output.hits) + list(evidence_all):
                if hit.doc_id not in candidate_doc_ids:
                    candidate_doc_ids.append(hit.doc_id)
            doc_cards = await self.chunks.doc_cards(candidate_doc_ids[:8])
            replan_output = await self.replan.run(ReplanInput(query=query_text, missing=reason_output.reasoning.missing,
                                                              doc_cards=doc_cards))
            timings["replan"] += (time.perf_counter() - stage_start) * 1000
            counts["jev"] += replan_output.jev_calls
            degraded.extend(replan_output.degraded)
            queries = replan_output.queries
            doc_filter = replan_output.doc_filter
            round_trace["stopped"] = "replan"
            rounds_trace.append(round_trace)

        # 8) Generate — 원문 근거 + 통합 근거 + 추론 결과
        stage_start = time.perf_counter()
        generate_input = GenerateInput(question=question, history=history, evidence=evidence_all,
                                       prompt=generate_prompt)       # [bong][2026-12-01] 계산 유형만 다른 판
        if aggregate_output is not None:
            generate_input.facts = aggregate_output.facts
            generate_input.topics = aggregate_output.topics
            generate_input.conflicts = aggregate_output.conflicts
        if reason_output is not None:
            generate_input.reasoning = reason_output.reasoning
        generate_output = await self._generate(generate_input)
        timings["generate"] = (time.perf_counter() - stage_start) * 1000

        #==============================================================
        # [bong][2026-12-24] AR-018 needed — J6 은 충분하다고 했지만 답이 거절이면 빠진 단계를 물어 1회 다시 답함
        #   => 새 근거가 없으면 거절 그대로 (뒤의 거절 재시도 _retry_refusal 이 예전처럼 이어 감)
        #==============================================================
        can_ask_next = not next_state["used"] and not self._has_search_error()     # [bong][2026-12-24] 검색이 실패했으면 또 찾지 않음
        if next_mode == "needed" and generate_output.refused and can_ask_next:
            evidence_all, notes_all, added = await self._fill_missing_steps(
                query_text=query_text, groups=groups, evidence=evidence_all, notes=notes_all, state=next_state,
                start_time=start_time, timings=timings, counts=counts, degraded=degraded)
            if len(added) > 0:
                counts["qwen_large"] += generate_output.llm_calls       # 버린 거절 답의 호출도 셈
                counts["tokens_in_large"] += generate_output.tokens_in
                counts["tokens_out_large"] += generate_output.tokens_out
                await emit_reset("next_question")                        # 화면에 흘린 거절 답을 지움
                stage_start = time.perf_counter()
                # 앞에서 정리한 사실 · 추론은 새 근거를 못 본 것이라 빼고, 원문 근거만으로 답함
                generate_input = GenerateInput(question=question, history=history, evidence=evidence_all,
                                               prompt=generate_prompt)
                generate_output = await self._generate(generate_input)
                timings["generate"] += (time.perf_counter() - stage_start) * 1000
        #==============================================================
        timings["total"] = (time.perf_counter() - start_time) * 1000
        # [bong][2026-12-01] auto 의 Verify 뒤 다시 생성용 (결과 dict 에 담아 넘김 — 동시 요청에도 안 섞이게)
        generate_extra = {"facts": generate_input.facts, "topics": generate_input.topics,
                          "conflicts": generate_input.conflicts, "reasoning": generate_input.reasoning}
        for stage_name in timings:
            timings[stage_name] = round(timings[stage_name], 1)

        result = self._base_result(query_text=query_text, hits=first_hits, evidence=evidence_all, judged=judged_all,
                                   generate_output=generate_output, timings=timings, degraded=degraded, counts=counts)
        result["counts"]["evidence_tokens"] = self._tokens_of(evidence_all)
        result["rounds"] = rounds_done
        result["rounds_trace"] = rounds_trace
        if next_mode != "off":
            # [bong][2026-12-24] AR-018 켰을 때만 키를 넣음 — 꺼짐이면 결과 모양이 예전과 같음
            result["next_question"] = {"mode": next_mode, "asked": list(next_state["asked"]),
                                       "finished": next_state["finished"], "trace": next_state["trace"]}
        result["sufficient"] = reason_output.sufficient if reason_output is not None else None
        result["p_sufficient"] = reason_output.p_sufficient if reason_output is not None else None
        result["reasoning"] = reason_output.reasoning.model_dump(by_alias=True) if reason_output is not None else None
        result["calc_warnings"] = reason_output.calc_warnings if reason_output is not None else []
        # [bong][2026-12-16] AR-001 마지막 라운드 클레임 판정 (claim_mode = off 면 빈 목록)
        result["claims"] = ([claim.model_dump(exclude={"schema_"}) for claim in reason_output.claims]
                            if reason_output is not None else [])
        result["notes"] = [note.model_dump(by_alias=True) for note in notes_all]
        result["conflicts"] = ([conflict.model_dump(by_alias=True) for conflict in aggregate_output.conflicts]
                               if aggregate_output is not None else [])
        result["stage_timings_ms"] = {}
        result["_evidence_objects"] = list(evidence_all)      # auto 가 꺼내 쓰고 지운다
        result["_generate_extra"] = generate_extra
        return result

    #==================================================================
    # [bong][2026-12-24] AR-018 다음 질문 — 근거로 확인되지 않은 단계를 물어 다시 찾기
    #==================================================================

    #------------------------------------------------------------------
    # 다음 질문 방식 -out: mode:str = 'off' | 'always' | 'needed' (블록이 없으면 off)
    #------------------------------------------------------------------
    def _next_question_mode(self)->str:
        if self.next_question is None:
            return "off"
        return self.agent_config.get("next_question", "off")

    #------------------------------------------------------------------
    # 빠진 단계 채우기 => [다음 질문 만들기 → 모든 문서에서 검색 → 그 질문으로 근거 고르기] 를 최대 next_question_max 번
    #   => 문서 좁히기(J8) 없음, 앞서 버린 청크도 다시 봄 (원래 질문으로는 버렸어도 다음 질문의 답일 수 있음)
    #   => 권한 그룹 · 판 기준일은 첫 검색과 같음 (_retrieve)
    # -in : query_text = 원래 질문(멀티턴이면 앞 질문을 붙인 질의), groups, evidence = 지금 근거, notes = 근거 노트
    # -in : state = {"asked","trace","used","finished"} (고침), start_time = 질문 시작 시각 (시간 상한용)
    # -in : timings · counts · degraded (더함)
    # -out: (evidence:list = 다시 담고 번호를 새로 매긴 근거, notes:list = 번호를 맞춘 노트, added:list = 그중 새 근거)
    #------------------------------------------------------------------
    async def _fill_missing_steps(self, query_text:str, groups:list, evidence:list, notes:list, state:dict,
                                  start_time:float, timings:dict, counts:dict, degraded:list):
        agent = self.agent_config
        stage_start = time.perf_counter()
        state["used"] = True
        state["finished"] = True            # 모델이 실패할 때만 False 로 바꿈
        added:list = []

        for ask_no in range(agent.get("next_question_max", 2)):
            # 1) 상한 — 시간 · Jev · 모델 호출 (FR-012)
            elapsed_sec = time.perf_counter() - start_time
            used_qwen = counts["qwen_large"] + counts["qwen_small"]
            is_over = (elapsed_sec > agent["time_budget_complex"] or counts["jev"] >= agent["max_jev_calls"]
                       or used_qwen >= agent["max_qwen_calls"])
            if is_over:
                state["trace"].append({"stopped": "budget"})
                break

            # 2) 다음 질문 만들기
            seen_evidence = list(evidence) + added
            question_output = await self.next_question.run(NextQuestionInput(question=query_text, evidence=seen_evidence,
                                                                             asked=state["asked"]))
            counts["qwen_large"] += question_output.llm_calls
            counts["tokens_in_large"] += question_output.tokens_in
            counts["tokens_out_large"] += question_output.tokens_out
            row = {"question": question_output.next_question, "steps": question_output.steps,
                   "dropped": question_output.dropped}
            state["trace"].append(row)
            if question_output.status == "error":
                degraded.append("next_question")
                row["stopped"] = "error"
                state["finished"] = len(state["asked"]) > 0      # 한 번도 못 물었으면 예전 방식(Replan)으로 이어 감
                break
            if not question_output.next_question:
                row["stopped"] = "dropped" if question_output.dropped else "nothing_missing"
                break
            state["asked"].append(question_output.next_question)
            await emit_stage(name="next_question", status="start", info={"question": question_output.next_question})

            # 3) 다음 질문만으로 검색 → 다음 질문으로 근거 고르기
            retrieve_output = await self._retrieve(RetrieveInput(queries=[question_output.next_question], groups=groups))
            degraded.extend(retrieve_output.degraded)
            if self._is_search_failed(retrieve_output):          # [bong][2026-12-24] 검색 실패 — 더 묻지 않고 지금 근거로
                row["stopped"] = "search_error"
                break
            used_chunk_ids:list = []
            for item in seen_evidence:
                used_chunk_ids.extend(item.chunk_ids)
            analyze_output = await self.analyze.run(AnalyzeInput(
                question=question_output.next_question, hits=retrieve_output.hits,
                max_evidence=agent.get("next_question_evidence", 2),
                total_max_tokens=agent.get("next_question_tokens", 1200),
                eid_start=len(seen_evidence) + 1, used_chunk_ids=used_chunk_ids, round=ask_no + 1))
            counts["jev"] += analyze_output.jev_calls
            degraded.extend(analyze_output.degraded)
            added.extend(analyze_output.evidence)
            row["judged"] = analyze_output.judged                # J2 점수는 여기만 (결과의 judged 는 원래 질문 기준이라 섞지 않음)
            row["new_chunks"] = [item.chunk_ids for item in analyze_output.evidence]
            if len(analyze_output.evidence) == 0:
                row["stopped"] = "no_new_evidence"
                break

        packed, notes, added = self._pack_evidence(evidence=evidence, added=added, notes=notes,
                                                   max_tokens=agent["complex_total_max_tokens"])
        timings["next_question"] = timings.get("next_question", 0.0) + (time.perf_counter() - stage_start) * 1000
        return packed, notes, added

    #------------------------------------------------------------------
    # 근거 다시 담기 => 토큰 합 상한 안에서 새 근거를 먼저 담고, 남는 자리에 앞 근거를 순서대로 (FR-009)
    #   => 보이는 순서는 앞 근거 → 새 근거, 번호는 E1 부터 새로. 노트 번호도 맞추고 빠진 근거의 노트는 뺌
    #   => 그래프 근거(source='graph')는 검색 상한과 따로 재던 것이라 늘 남김
    # -in : evidence = 앞 근거, added = 새 근거, notes, max_tokens = 3000
    # -out: (packed:list, notes:list, added_kept:list)
    #------------------------------------------------------------------
    @staticmethod
    def _pack_evidence(evidence:list, added:list, notes:list, max_tokens:int):
        if len(added) == 0:
            return evidence, notes, []

        # 1) 새 근거 먼저
        total = 0
        kept_added:list = []
        for item in added:
            if len(kept_added) == 0 or total + item.tokens <= max_tokens:
                kept_added.append(item)
                total += item.tokens

        # 2) 남는 자리에 앞 근거
        kept_before:list = []
        for item in evidence:
            if item.source == "graph":
                kept_before.append(item)
                continue
            if total + item.tokens <= max_tokens:
                kept_before.append(item)
                total += item.tokens

        # 3) 번호 새로 매기기
        packed:list = []
        new_eid_by_old:dict = {}
        for position, item in enumerate(kept_before + kept_added):
            new_eid = f'E{position + 1}'
            new_eid_by_old[item.eid] = new_eid
            packed.append(item.model_copy(update={"eid": new_eid}))

        # 4) 노트 번호 맞추기 (빠진 근거의 노트는 버림)
        kept_notes:list = []
        for note in notes:
            if note.eid in new_eid_by_old:
                kept_notes.append(note.model_copy(update={"eid": new_eid_by_old[note.eid]}))
        return packed, kept_notes, packed[len(kept_before):]

    #==================================================================
    # [bong][2026-12-01] auto 경로 (4단계 Adaptive, 설계서 5장)
    #==================================================================

    #------------------------------------------------------------------
    # auto => QueryAnalyze → (direct) | Retrieve → Analyze → J4 → simple | complex → Verify
    # -out: result:dict (route = 'direct' | 'simple' | 'complex', route_upgraded, qtype …)
    #------------------------------------------------------------------
    async def _ask_auto(self, question:str, history:list, groups:list)->dict:
        start_time = time.perf_counter()
        routing = self.routing_config
        agent = self.agent_config
        counts = self._empty_counts()
        timings = {"analyze_query": 0.0, "retrieve": 0.0, "analyze": 0.0, "route": 0.0}
        degraded:list = []

        # 1) QueryAnalyze — J0 · J1 · 검색 질의
        stage_start = time.perf_counter()
        await emit_stage(name="route", status="start")      # [bong][2026-12-16] AR-010 진행 표시
        query_output = await self.query.run(QueryAnalyzeInput(question=question, history=history))
        timings["analyze_query"] = (time.perf_counter() - stage_start) * 1000
        counts["jev"] += query_output.jev_calls
        degraded.extend(query_output.degraded)
        query_text = query_output.query
        route_info = {"qtype": query_output.qtype, "qtype_probs": query_output.qtype_probs,
                      "chitchat_p": query_output.chitchat_p, "p_j4": None, "route_upgraded": False,
                      "upgrade_reason": None,
                      "follow_up_p": query_output.follow_up_p, "history_used": query_output.history_used,   # [bong][2026-12-07]
                      "self_p": query_output.self_p, "meta_p": query_output.meta_p,
                      "chitchat_by": query_output.chitchat_by}

        #==============================================================
        # [bong][2026-12-17] 새 주제면 이 뒤(답 생성 · 거절 재시도 · 검증 재생성)에 앞 대화를 넣지 않음
        #   => 검색 질의는 위 QueryAnalyze 가 이미 이번 질문만으로 정했다. 끄려면 [routing].drop_history_on_new_topic = false
        #==============================================================
        history_dropped = False
        if self._drop_history_on_new_topic() and is_new_topic(history=history, follow_up_p=query_output.follow_up_p,
                                                              history_used=query_output.history_used):
            history = []
            history_dropped = True
        route_info["history_dropped"] = history_dropped
        #==============================================================

        # 2) direct — 잡담이면 검색 없이
        if query_output.is_chitchat:
            await emit_stage(name="route", status="end", info={"path": "direct"})   # [bong][2026-12-16] AR-010
            stage_start = time.perf_counter()
            generate_output = await self._generate(GenerateInput(question=question, history=history, direct=True))
            timings["generate"] = (time.perf_counter() - stage_start) * 1000
            timings["total"] = (time.perf_counter() - start_time) * 1000
            result = self._base_result(query_text=query_text, hits=[], evidence=[], judged=[],
                                       generate_output=generate_output, timings=self._round_timings(timings),
                                       degraded=degraded, counts=counts)
            result.update(route_info)
            result["route"] = "direct"
            return result

        # 3) 첫 라운드 Retrieve → Analyze (complex 상한으로 — simple 로 가면 그대로 씀)
        stage_start = time.perf_counter()
        # [bong][2026-12-18] AR-015 사전 단어가 있으면 용어 붙인 질의를 추가 (끔이면 [query_text] 그대로)
        first_queries = self._queries_with_terms(query_text=query_text, question=question)
        retrieve_output = await self._retrieve(RetrieveInput(queries=first_queries, groups=groups))
        timings["retrieve"] = (time.perf_counter() - stage_start) * 1000
        degraded.extend(retrieve_output.degraded)
        # [bong][2026-12-24] 첫 검색 실패면 오류 답으로 끝 — 경로 판정 · 거절 재시도로 또 기다리지 않음
        if self._is_search_failed(retrieve_output):
            timings["total"] = (time.perf_counter() - start_time) * 1000
            result = self._search_error_result(query_text=query_text, error=retrieve_output.error, timings=timings,
                                               degraded=degraded, counts=counts)
            result.update(route_info)
            return result                                      # route 는 _ask_core 가 'auto' 로 채움 (아직 안 정해짐)
        stage_start = time.perf_counter()
        analyze_output = await self.analyze.run(AnalyzeInput(question=query_text, hits=retrieve_output.hits,
                                                             max_evidence=agent["complex_max_evidence"],
                                                             total_max_tokens=agent["complex_total_max_tokens"],
                                                             pinned_chunk_ids=retrieve_output.pinned))   # [bong][2026-12-11] nav 예약
        timings["analyze"] = (time.perf_counter() - stage_start) * 1000
        counts["jev"] += analyze_output.jev_calls
        degraded.extend(analyze_output.degraded)
        evidence = list(analyze_output.evidence)

        #==============================================================
        # [bong][2026-12-02] 3-1) 그래프 근거 더하기 (온톨로지통합 설계서 6장) — [graph] enabled 일 때만
        #   => 검색 근거는 그대로 두고 뒤에 [구조화 사실] 근거 하나 + 출처 청크를 더한다
        #   => analyze_output.evidence 도 바꿔 complex 경로(첫 라운드를 이어받음)에도 들어가게 한다
        #==============================================================
        graph_signals:dict = {}
        if self.graph is not None:
            stage_start = time.perf_counter()
            evidence, graph_info = await self._graph_expand(question=question, qtype=query_output.qtype,
                                                            evidence=evidence, degraded=degraded)
            timings["graph"] = (time.perf_counter() - stage_start) * 1000
            analyze_output.evidence = evidence
            route_info["graph"] = graph_info
            graph_signals = graph_info.get("signals", {})
        #==============================================================

        # 4) 경로 — J1 유형 · J4 · 근거 양 (5장 simple 조건)
        stage_start = time.perf_counter()
        p_j4 = await self._judge_j4(question=query_text, evidence=evidence, counts=counts, degraded=degraded)
        route_info["p_j4"] = p_j4
        # [bong][2026-12-11] 근거 양은 nav 예약 근거를 빼고 잼 — 예약 하나 때문에 complex 로 가지 않게
        pinned_ids = set(retrieve_output.pinned)
        routed_evidence:list = []
        for item in evidence:
            is_pinned_item = len(pinned_ids.intersection(item.chunk_ids)) > 0
            if not is_pinned_item:
                routed_evidence.append(item)
        evidence_tokens = self._tokens_of(routed_evidence)
        is_simple_type = query_output.qtype is None or query_output.qtype in routing["simple_types"]
        is_short = len(routed_evidence) <= routing["simple_max_evidence"] and evidence_tokens <= routing["simple_max_tokens"]
        is_easy = p_j4 is not None and p_j4 >= routing["simple_threshold"]
        route = "simple" if (is_simple_type and is_short and is_easy) else "complex"
        # [bong][2026-12-02] 그래프 신호 — 상충 · 여러 규정 · 판 비교면 complex (온톨로지통합 설계서 6.5)
        if self.graph is not None and self.graph_config.get("route_signals", True):
            has_conflict = graph_signals.get("conflicts", 0) > 0
            spans_docs = graph_signals.get("docs", 0) >= 2
            wants_history = route_info.get("graph", {}).get("want_history", False)
            if route == "simple" and (has_conflict or spans_docs or wants_history):
                route = "complex"
                route_info["upgrade_reason"] = "graph_signals"
        reason_llm = query_output.qtype in routing["reason_types"]       # 27B 추론은 계산 · 비교 유형만 (6.6-2)
        # [bong][2026-12-01] 계산 유형만 다른 프롬프트 판 (config routing.calc_prompt, 비우면 그대로) — A026 처럼
        #   "규정의 공식에 질문의 값을 넣어 계산" 하는 질문을 g2 는 "문서에 없다" 며 거절한다
        generate_prompt = None
        if query_output.qtype == "calc" and routing.get("calc_prompt"):
            generate_prompt = routing["calc_prompt"]
        timings["route"] = (time.perf_counter() - stage_start) * 1000
        await emit_stage(name="route", status="end", info={"path": route, "qtype": query_output.qtype,
                                                           "evidence": len(evidence)})   # [bong][2026-12-16] AR-010

        first_round = {"start_time": start_time, "retrieve_output": retrieve_output, "analyze_output": analyze_output,
                       "counts": counts, "timings": timings, "degraded": degraded}

        # 5) simple — J6 확인 → 충분하면 Generate, 부족하면 complex 로 올림
        if route == "simple" and len(evidence) > 0:
            stage_start = time.perf_counter()
            reason_output = await self.reason.run(ReasonInput(question=query_text, evidence=evidence, use_llm=False))
            timings["reason"] = (time.perf_counter() - stage_start) * 1000
            counts["jev"] += reason_output.jev_calls

            if reason_output.sufficient:
                stage_start = time.perf_counter()
                generate_output = await self._generate(GenerateInput(question=question, history=history,
                                                                        evidence=evidence, prompt=generate_prompt))
                timings["generate"] = (time.perf_counter() - stage_start) * 1000

                # 거절했는데 J6 가 높으면 → complex 로 1회 다시 (6.8, DecideRAG A3 재시도 자리)
                p_sufficient = reason_output.p_sufficient or 0.0
                retry_refusal = generate_output.refused and p_sufficient >= routing["refusal_retry_j6"]
                if not retry_refusal:
                    timings["total"] = (time.perf_counter() - start_time) * 1000
                    result = self._base_result(query_text=query_text, hits=retrieve_output.hits, evidence=evidence,
                                               judged=analyze_output.judged, generate_output=generate_output,
                                               timings=self._round_timings(timings), degraded=degraded, counts=counts)
                    result.update(route_info)
                    result["route"] = "simple"
                    result["sufficient"] = True
                    result["p_sufficient"] = reason_output.p_sufficient
                    result["counts"]["evidence_tokens"] = self._tokens_of(evidence)   # [bong][2026-12-11] 예약 근거까지 (경로 판정용 값과 다름)
                    # [bong][2026-12-01] 거절이면 1회 다시 (정답률 개선 4회차) → 검증
                    result, evidence_for_verify = await self._retry_refusal(
                        result=result, question=question, history=history, groups=groups, query_text=query_text,
                        evidence=evidence, counts=counts, generate_prompt=generate_prompt)
                    # [bong][2026-12-18] AR-015 그래도 거절이고 앞 대화가 있으면 앞 대화 없이 1회 더 (기본 끔)
                    result, evidence_for_verify = await self._history_free_retry(
                        result=result, question=question, history=history, groups=groups,
                        evidence=evidence_for_verify, counts=counts, generate_prompt=generate_prompt)
                    return await self._apply_verify(result=result, question=question, history=history,
                                                    evidence=evidence_for_verify, extra_input=None, counts=counts)
                route_info["upgrade_reason"] = "refused_with_high_j6"
                # [bong][2026-12-16] AR-010 거절한 simple 답 대신 complex 로 다시 답함 → 화면의 거절 후보를 버리게
                await emit_reset("refusal_retry")
                await emit_stage(name="route", status="end", info={"path": "complex", "upgraded": "refused_with_high_j6"})
                counts["qwen_large"] += generate_output.llm_calls       # 버린 simple 답의 호출도 센다
                counts["tokens_in_large"] += generate_output.tokens_in
                counts["tokens_out_large"] += generate_output.tokens_out
            else:
                route_info["upgrade_reason"] = "j6_insufficient"
                await emit_stage(name="route", status="end", info={"path": "complex", "upgraded": "j6_insufficient"})   # [bong][2026-12-16] AR-010
            route_info["route_upgraded"] = True

        # 6) complex (처음부터 또는 올림) — 첫 라운드를 이어받는다
        result = await self._ask_complex(question=question, history=history, groups=groups, query_text=query_text,
                                         first_round=first_round, reason_llm=reason_llm,
                                         generate_prompt=generate_prompt)
        result.update(route_info)
        result["route"] = "complex"
        result["timings_ms"]["analyze_query"] = round(timings["analyze_query"], 1)
        extra_input = result.pop("_generate_extra")
        evidence_objects = result.pop("_evidence_objects")
        # [bong][2026-12-01] 거절이면 1회 다시 (정답률 개선 4회차) — 다시 답했으면 검증은 새 근거로, complex 입력 없이
        retried_result, evidence_for_verify = await self._retry_refusal(
            result=result, question=question, history=history, groups=groups, query_text=query_text,
            evidence=evidence_objects, counts=result["counts"], generate_prompt=generate_prompt)
        if retried_result.get("refusal_retry", {}).get("answered"):
            extra_input = None
        # [bong][2026-12-18] AR-015 그래도 거절이고 앞 대화가 있으면 앞 대화 없이 1회 더 (기본 끔) — 답했으면 complex 입력 없이 검증
        retried_result, evidence_for_verify = await self._history_free_retry(
            result=retried_result, question=question, history=history, groups=groups,
            evidence=evidence_for_verify, counts=retried_result["counts"], generate_prompt=generate_prompt)
        if retried_result.get("history_free_retry", {}).get("answered"):
            extra_input = None
        return await self._apply_verify(result=retried_result, question=question, history=history,
                                        evidence=evidence_for_verify, extra_input=extra_input,
                                        counts=retried_result["counts"])

    #------------------------------------------------------------------
    # [bong][2026-12-02] 그래프 근거 만들기 (온톨로지통합 설계서 6.4 — 조립기 몫)
    # => 1) GraphExpand 로 사실 · 출처 청크를 받는다
    #    2) 출처 청크를 ChunkStore 로 읽어 근거로 (검색 근거 뒤, source="graph")
    #    3) 사실들을 [구조화 사실] 근거 하나로 — 사실마다 출처 근거 번호 [출처 En] 를 붙인다
    #    4) 그래프 근거 합이 max_tokens 를 넘지 않게 (넘는 출처 청크 · 사실은 뺀다)
    # -in : question, qtype, evidence = 검색 근거 (Evidence 목록), degraded = 실패 표시 (더함)
    # -out: (evidence:list = 검색 근거 + 그래프 근거, graph_info:dict = 실행 기록용)
    #------------------------------------------------------------------
    async def _graph_expand(self, question:str, qtype, evidence:list, degraded:list):
        max_tokens = self.graph_config.get("max_tokens", 1500)
        chunk_ids:list = []
        for evidence_item in evidence:
            chunk_ids.extend(evidence_item.chunk_ids)
        graph_output = await self.graph.run(GraphExpandInput(question=question, qtype=qtype, chunk_ids=chunk_ids,
                                                             today=self.graph_config.get("today", "")))
        degraded.extend(graph_output.degraded)
        graph_info = {"facts": len(graph_output.facts), "extra_chunks": 0, "as_of": graph_output.as_of,
                      "want_history": graph_output.want_history, "template": graph_output.template,
                      "signals": graph_output.signals, "entry_ids": graph_output.entry_ids[:10],
                      "status": graph_output.status, "used": False, "gate": None}
        if len(graph_output.facts) == 0:
            return evidence, graph_info

        # [bong][2026-12-02] 신호가 있을 때만 붙인다 (graph.gate — 3단계 다음 회차, v2 퇴행 −0.017 대책)
        if self.graph_config.get("gate", True):
            gate_reason = graph_gate(question=question, qtype=qtype, signals=graph_output.signals,
                                     qtypes=self.graph_config.get("gate_qtypes", ["multi_doc", "compare"]))
            graph_info["gate"] = gate_reason
            if gate_reason is None:
                graph_info["signals"] = {}          # 붙이지 않으면 경로 신호도 쓰지 않는다
                return evidence, graph_info
        graph_info["used"] = True

        # 1) 청크 → 근거 번호 (검색 근거에 이미 있는 청크는 그 번호)
        eid_by_chunk:dict = {}
        for evidence_item in evidence:
            for chunk_id in evidence_item.chunk_ids:
                eid_by_chunk.setdefault(chunk_id, evidence_item.eid)
        next_no = len(evidence) + 2                     # E(n+1) 은 [구조화 사실], 출처 청크는 그 뒤
        used_tokens = 0

        # 2) 출처 청크 읽기
        source_evidence:list = []
        for extra in graph_output.extra_chunks:
            doc_id = extra["doc_id"]
            chunk_no = int(extra["chunk_id"].rsplit(":", 1)[1])
            chunk_refs = await self.chunks.neighbor_chunks(doc_id, chunk_no, 0, 0)
            if len(chunk_refs) == 0:
                continue
            chunk_ref = chunk_refs[0]
            chunk_tokens = chunk_ref.tokens or len(chunk_ref.text) // 2
            if used_tokens + chunk_tokens > max_tokens * 2 // 3:      # 출처 청크는 상한의 2/3 까지 (사실 글 자리를 남김)
                continue
            used_tokens += chunk_tokens
            eid = f'E{next_no}'
            next_no += 1
            eid_by_chunk[extra["chunk_id"]] = eid
            source_evidence.append(Evidence(eid=eid, doc_id=doc_id, doc_title=chunk_ref.doc_title,
                                            section_id=chunk_ref.section_id, path=list(chunk_ref.path),
                                            chunk_ids=[chunk_ref.chunk_id], text=chunk_ref.text, tokens=chunk_tokens,
                                            source="graph"))

        # 3) [구조화 사실] 근거
        header = (f'[구조화 사실 — 기준일 {graph_output.as_of}, 회사 규정에서 자동 추출, 원문과 다르면 원문을 따름]')
        lines:list = [header]
        for fact in graph_output.facts:
            line = f'- {fact.text}'
            if fact.chunk_id and fact.chunk_id in eid_by_chunk:
                line += f' [출처 {eid_by_chunk[fact.chunk_id]}]'
            if used_tokens + len(line) // 2 > max_tokens:
                break
            used_tokens += len(line) // 2
            lines.append(line)
        fact_text = "\n".join(lines)
        fact_evidence = Evidence(eid=f'E{len(evidence) + 1}', doc_id="graph", doc_title="구조화 사실 (온톨로지)",
                                 chunk_ids=[], text=fact_text, tokens=len(fact_text) // 2, source="graph")
        graph_info["extra_chunks"] = len(source_evidence)
        graph_info["fact_lines"] = len(lines) - 1
        return evidence + [fact_evidence] + source_evidence, graph_info

    #------------------------------------------------------------------
    # [bong][2026-12-01] 거절 재시도 — 정답률 개선 4회차 (Plan/AgenticRAG_정답률개선_설계서 B3 · B4)
    # => 답이 거절로 끝났을 때만 1회:
    #    1) 4B 로 질의를 규정 용어로 다시 쓴다 (구어체 · 단어 불일치 — C004 · B019)
    #    2) 원 질의 + 새 질의로 검색 (상위 retry_top 개)
    #    3) J2 버림 문턱을 낮춰(retry_drop) 근거를 다시 고른다 (J2 가 정답 청크를 버린 A003 · B019)
    #    4) J6 가 retry_j6 이상일 때만 다시 생성 — 문서에 없는 질문에 답하게 되는 누출을 막는 장치
    #    5) 다시 생성한 답도 거절이면 원래 거절을 그대로 둔다
    # -in : result = 지금 결과 (거절이 아니면 그대로 돌려줌), question · history · groups · query_text
    # -in : evidence = 지금 근거 (Evidence 목록), counts = 호출 수 (더함)
    # -out: (result, evidence) = 다시 답했으면 새 결과 · 새 근거, 아니면 그대로 (+ result["refusal_retry"] 기록)
    #------------------------------------------------------------------
    async def _retry_refusal(self, result:dict, question:str, history:list, groups:list, query_text:str,
                             evidence:list, counts:dict, generate_prompt:str|None=None):
        routing = self.routing_config
        if not result.get("refused") or not routing.get("refusal_retry", False):
            return result, evidence
        # [bong][2026-12-24] 이 질문에서 검색이 이미 실패했으면 다시 찾지 않음 (실패할 검색을 30초 또 기다리므로)
        if self._has_search_error():
            return result, evidence

        stage_start = time.perf_counter()
        trace:dict = {"answered": False}
        await emit_stage(name="retry_refusal", status="start")     # [bong][2026-12-16] AR-010 '다시 찾는 중…'

        # 1) 질의 다시 쓰기 (4B) — 실패하면 원 질의만
        rewritten = await self._rewrite_query(question=question, history=history, counts=counts)
        trace["rewritten"] = rewritten
        queries = self._queries_with_terms(query_text=query_text, question=question)   # [bong][2026-12-18] AR-015 (끔이면 [query_text])
        if rewritten and rewritten not in queries:
            queries.append(rewritten)

        # 2) 검색 · 3) 낮은 문턱으로 근거 고르기
        retrieve_output = await self._retrieve(RetrieveInput(queries=queries, groups=groups,
                                                                top_k=routing.get("retry_top", 15)))
        # [bong][2026-12-24] 재시도 검색 실패 — 기록만 하고 끝 (_mark_search_errors 가 거절을 오류 답으로 바꿈)
        if self._is_search_failed(retrieve_output):
            trace.update({"evidence": 0, "p_sufficient": None, "error": retrieve_output.error})
            retry_ms = (time.perf_counter() - stage_start) * 1000
            result["timings_ms"]["refusal_retry"] = round(retry_ms, 1)
            result["timings_ms"]["total"] = round(result["timings_ms"].get("total", 0) + retry_ms, 1)
            result["refusal_retry"] = trace
            return result, evidence
        analyze_output = await self.analyze.run(AnalyzeInput(
            question=query_text, hits=retrieve_output.hits, drop_threshold=routing.get("retry_drop", 0.05),
            order=routing.get("retry_order", "rel"),            # [bong][2026-12-01] 재시도 근거 순서 (C003)
            max_evidence=self.agent_config["complex_max_evidence"],
            total_max_tokens=self.agent_config["complex_total_max_tokens"],
            pinned_chunk_ids=retrieve_output.pinned))           # [bong][2026-12-11] nav 예약
        counts["jev"] += analyze_output.jev_calls
        new_evidence = list(analyze_output.evidence)
        trace["evidence"] = len(new_evidence)

        # 4) J6 로 충분한지 — 부족하면 거절 그대로
        p_sufficient = None
        if len(new_evidence) > 0:
            reason_output = await self.reason.run(ReasonInput(question=query_text, evidence=new_evidence, use_llm=False))
            counts["jev"] += reason_output.jev_calls
            p_sufficient = reason_output.p_sufficient
        trace["p_sufficient"] = p_sufficient
        is_enough = p_sufficient is not None and p_sufficient >= routing.get("retry_j6", 0.5)

        if is_enough:
            await emit_reset("refusal_retry")                    # [bong][2026-12-16] AR-010 거절 답 대신 새 답을 흘림
            generate_output = await self._generate(GenerateInput(question=question, history=history,
                                                                    evidence=new_evidence, prompt=generate_prompt))
            counts["qwen_large"] += generate_output.llm_calls
            counts["tokens_in_large"] += generate_output.tokens_in
            counts["tokens_out_large"] += generate_output.tokens_out
            # 5) 새 답도 거절이면 원래 결과 그대로
            if not generate_output.refused and generate_output.status != "error":
                trace["answered"] = True
                new_result = dict(result)
                new_result["answer"] = generate_output.answer
                new_result["refused"] = False
                new_result["citations"] = generate_output.citations
                base = self._base_result(query_text=query_text, hits=retrieve_output.hits, evidence=new_evidence,
                                         judged=analyze_output.judged, generate_output=None,
                                         timings={}, degraded=[], counts=dict(counts))
                new_result["evidence"] = base["evidence"]
                # [bong][2026-12-17] 답 끝 줄 생성 정보도 새 답 것으로 (모델 · TTFT · TPS)
                new_result["generation"] = {"model": generate_output.model, "ttft_ms": generate_output.ttft_ms,
                                            "ttft_mode": generate_output.ttft_mode, "tps": generate_output.tps,
                                            "tokens_out": generate_output.tokens_out,
                                            "streamed": generate_output.streamed}
                new_result["counts"]["evidence_tokens"] = self._tokens_of(new_evidence)
                retry_ms = (time.perf_counter() - stage_start) * 1000
                new_result["timings_ms"]["refusal_retry"] = round(retry_ms, 1)
                new_result["timings_ms"]["total"] = round(new_result["timings_ms"].get("total", 0) + retry_ms, 1)
                new_result["refusal_retry"] = trace
                return new_result, new_evidence

        retry_ms = (time.perf_counter() - stage_start) * 1000
        result["timings_ms"]["refusal_retry"] = round(retry_ms, 1)
        result["timings_ms"]["total"] = round(result["timings_ms"].get("total", 0) + retry_ms, 1)
        result["refusal_retry"] = trace
        return result, evidence

    #------------------------------------------------------------------
    # [bong][2026-12-01] 질의를 규정 용어로 다시 쓰기 (4B, 설계서 6.1-3 · 정답률 개선 B4)
    # -in : question, history, counts
    # -out: rewritten:str (실패하면 '')
    #------------------------------------------------------------------
    async def _rewrite_query(self, question:str, history:list, counts:dict)->str:
        #==============================================================
        # [bong][2026-12-17] 다시 쓰기 모델 고르기 — [routing].rewrite_llm = "small"(요약 모델, 기본 · 예전) | "large"(답 생성 모델)
        #   => 요약 모델이 scout-0.8b(요약 학습)로 바뀌어 지시문을 베낀 JSON 을 냄 → 아래에서 그런 출력은 버림
        #   => large 는 "할아버지 …" 를 "직계존속 사망 …" 처럼 바꿔 오히려 거절이 늘어(재현 2/2) 기본으로 안 씀
        #==============================================================
        rewrite_llm_name = self.routing_config.get("rewrite_llm", DEFAULT_REWRITE_LLM)
        if rewrite_llm_name == "large":
            llm = self.generate.llm                 # 답 생성 모델 (qwen4)
            count_key = "qwen_large"
        else:
            llm = self.summarize.llm                # 요약 모델 (예전 동작)
            count_key = "qwen_small"
        if llm is None:
            return ""
        #==============================================================
        # [bong][2026-12-17] 이전 질문은 검색 질의와 같은 규칙으로 (새 주제의 첫 질문 앞은 안 넣음 — QueryAnalyze._recent_questions)
        previous_questions:list = []
        if self.query is not None:
            previous_questions = self.query._recent_questions(history)
        else:
            for turn in history[-2:]:                                    # QueryAnalyze 가 없으면(시험용 조립) 예전처럼 최근 2개
                previous_questions.append(turn.get("q", ""))
        previous = " / ".join(previous_questions)                       # 최근 이전 질문들
        user_content = (
            "다음 질문을 회사 규정 문서에서 찾기 좋은 검색 질의 한 줄로 바꿔라.\n"
            # [bong][2026-12-01] 예시를 넣었더니 4B 가 질문과 상관없는 예시 말(항공운임 · 접대)을 끌어 씀 → 뺌
            "- 구어체 · 일상어는 회사 규정에 쓰일 말로 바꾼다. 질문에 없는 내용은 더하지 않는다.\n"
            "- 이전 질문이 있으면 생략된 대상을 채운다.\n"
            "- 질의 한 줄만 답한다.\n"
            f'[이전 질문] {previous if previous else "(없음)"}\n[질문] {question}'
        )
        try:
            result = await llm.chat([{"role": "user", "content": user_content}], max_tokens=60, thinking=False)
        except Exception as e:
            print(f'[error]Pipeline._rewrite_query=>{e}')
            return ""
        counts[count_key] += 1                     # [bong][2026-12-17] 고른 모델 쪽 호출 수에 더함
        rewritten = result.text.strip().splitlines()[0] if result.text.strip() else ""
        rewritten = rewritten.strip().strip('"')
        # [bong][2026-12-17] 지시문을 베꼈거나 JSON 이면 버림 => 원 질의만으로 다시 검색
        if not is_usable_rewrite(rewritten):
            return ""
        return rewritten

    #==================================================================
    # [bong][2026-12-18] AR-015 멀티턴 거절 회복 — 앞 대화 없이 다시 답하기(US1) · 일상어 사전 추가 질의(US2)
    #==================================================================

    #------------------------------------------------------------------
    # 일상어 사전 => [retrieve].term_map 이 켜져 있으면 사전 dict, 꺼져 있으면 None
    #   => 처음 쓸 때 한 번 읽고 캐시 (파일이 없으면 빈 사전 — 질의가 지금과 같음)
    # -out: term_map:dict|None
    #------------------------------------------------------------------
    def _term_map(self)->dict|None:
        if not self.retrieve_config.get("term_map", False):
            return None                                             # 끔 (기본)
        path = self.retrieve_config.get("term_map_file", DEFAULT_TERM_MAP_FILE)
        if self.term_map_cache is None or self.term_map_path != path:
            self.term_map_cache = load_term_map(path, root=self.config.get("_root", ""))
            self.term_map_path = path
        return self.term_map_cache

    #------------------------------------------------------------------
    # 검색 질의 목록 => 사전 끔이거나 사전 단어가 없으면 [query_text] (지금과 같음), 걸리면 [query_text, 용어 붙인 질의]
    #   => 원래 질의가 늘 queries[0] (리랭커 기준). 사전 단어는 이번 질문(question)에서만 찾는다
    # -in : query_text = 검색 질의 (앞 질문이 붙어 있을 수 있음), question = 이번 질문
    # -out: queries:list
    #------------------------------------------------------------------
    def _queries_with_terms(self, query_text:str, question:str)->list:
        queries, _terms = queries_with_terms(query_text=query_text, question=question, term_map=self._term_map())   # 덧붙인 용어는 여기선 안 씀
        return queries

    #------------------------------------------------------------------
    # 거절이면 앞 대화 없이 한 번 더 켰는지 — [routing].history_free_retry (기본 false)
    # -out: bool
    #------------------------------------------------------------------
    def _history_free_retry_enabled(self)->bool:
        return bool(self.routing_config.get("history_free_retry", DEFAULT_HISTORY_FREE_RETRY))

    #------------------------------------------------------------------
    # [bong][2026-12-18] AR-015 US1 — 멀티턴에서 최종 답이 거절이면 앞 대화 없이 1회 더 (plan Phase 1 · D1~D4)
    # => 작동 조건 : 설정 켬 · 앞 대화 있음(len(history) > 0) · 지금 결과가 거절 — 아니면 아무것도 안 함(호출 수도 같음)
    #    1) 검색 = 이번 질문만 ([question] + 사전 질의, 앞 질문을 붙이지 않음)
    #    2) 근거 고르기 = 첫 시도와 같은 문턱 (낮은 retry_drop 을 안 씀 — 문서에 없는 질문 누출 방지, D3)
    #    3) 근거가 없으면 원래 결과
    #    4) 앞 대화 없이(history=[]) 답 생성 — 화면은 reset('history_free') 뒤 새 답
    #    5) 새 답이 거절 · 오류면 원래 결과, 답이면 새 답 · 새 근거 (_retry_refusal 과 같은 갱신 규칙)
    #    => 진짜 생략 질문("그럼 부장은?")은 앞 대화 없이는 답을 못 해 거절로 남는다 (지어낸 답보다 낫다)
    # -in : result = 지금 결과 (거절 재시도 뒤), question · history · groups
    # -in : evidence = 지금 근거 (Evidence 목록 — 그대로 돌려줄 때 씀), counts = 호출 수 (더함)
    # -option : generate_prompt = 이번만 쓸 프롬프트 판 (계산 유형 등, default=None)
    # -out: (result, evidence) = 답했으면 새 결과 · 새 근거, 아니면 그대로 (+ 시도했으면 result["history_free_retry"])
    #------------------------------------------------------------------
    async def _history_free_retry(self, result:dict, question:str, history:list, groups:list, evidence:list,
                                  counts:dict, generate_prompt:str|None=None):
        # 0) 작동 조건 — 하나라도 아니면 그대로
        is_enabled = self._history_free_retry_enabled()
        has_history = len(history) > 0
        is_refused = bool(result.get("refused"))
        if not (is_enabled and has_history and is_refused):
            return result, evidence
        if self._has_search_error():                           # [bong][2026-12-24] 검색이 이미 실패했으면 또 기다리지 않음
            return result, evidence

        stage_start = time.perf_counter()
        trace:dict = {"tried": True, "answered": False, "evidence": 0, "ms": 0.0}
        await emit_stage(name="history_free_retry", status="start")     # 화면 '앞 대화 없이 다시 찾는 중…'

        # 1) 검색 — 이번 질문만 (+ 사전 추가 질의)
        queries = self._queries_with_terms(query_text=question, question=question)
        retrieve_output = await self._retrieve(RetrieveInput(queries=queries, groups=groups))
        if self._is_search_failed(retrieve_output):
            trace["error"] = retrieve_output.error             # [bong][2026-12-24] 근거 0개로 이어 가 아래에서 원래 결과를 돌려줌

        # 2) 근거 고르기 — 평소 문턱, 상한은 complex 와 같게
        analyze_output = await self.analyze.run(AnalyzeInput(
            question=question, hits=retrieve_output.hits,
            max_evidence=self.agent_config["complex_max_evidence"],
            total_max_tokens=self.agent_config["complex_total_max_tokens"],
            pinned_chunk_ids=retrieve_output.pinned))
        counts["jev"] += analyze_output.jev_calls
        new_evidence = list(analyze_output.evidence)
        trace["evidence"] = len(new_evidence)

        # 3) 근거가 있을 때만 4) 앞 대화 없이 답 생성
        if len(new_evidence) > 0:
            await emit_reset("history_free")                             # 거절 답 대신 새 답을 흘림
            generate_output = await self._generate(GenerateInput(question=question, history=[],
                                                                    evidence=new_evidence, prompt=generate_prompt))
            counts["qwen_large"] += generate_output.llm_calls
            counts["tokens_in_large"] += generate_output.tokens_in
            counts["tokens_out_large"] += generate_output.tokens_out

            # 5) 답이면 새 결과 (거절 · 오류면 아래에서 원래 결과)
            is_answer = not generate_output.refused and generate_output.status != "error"
            if is_answer:
                trace["answered"] = True
                new_result = dict(result)
                new_result["answer"] = generate_output.answer
                new_result["refused"] = False
                new_result["citations"] = generate_output.citations
                base = self._base_result(query_text=question, hits=retrieve_output.hits, evidence=new_evidence,
                                         judged=analyze_output.judged, generate_output=None,
                                         timings={}, degraded=[], counts=dict(counts))
                new_result["evidence"] = base["evidence"]
                # 답 끝 줄 생성 정보도 새 답 것으로 (모델 · TTFT · TPS)
                new_result["generation"] = {"model": generate_output.model, "ttft_ms": generate_output.ttft_ms,
                                            "ttft_mode": generate_output.ttft_mode, "tps": generate_output.tps,
                                            "tokens_out": generate_output.tokens_out,
                                            "streamed": generate_output.streamed}
                new_result["counts"]["evidence_tokens"] = self._tokens_of(new_evidence)
                retry_ms = (time.perf_counter() - stage_start) * 1000
                trace["ms"] = round(retry_ms, 1)
                new_result["timings_ms"]["history_free_retry"] = round(retry_ms, 1)
                new_result["timings_ms"]["total"] = round(new_result["timings_ms"].get("total", 0) + retry_ms, 1)
                new_result["history_free_retry"] = trace
                return new_result, new_evidence

        # 새 답도 거절 · 근거 없음 → 원래 결과 그대로 (시도 기록만)
        retry_ms = (time.perf_counter() - stage_start) * 1000
        trace["ms"] = round(retry_ms, 1)
        result["timings_ms"]["history_free_retry"] = round(retry_ms, 1)
        result["timings_ms"]["total"] = round(result["timings_ms"].get("total", 0) + retry_ms, 1)
        result["history_free_retry"] = trace
        return result, evidence

    #------------------------------------------------------------------
    # [bong][2026-12-17] 새 주제일 때 앞 대화를 뺄지 — [routing].drop_history_on_new_topic (기본 true)
    # -out: bool
    #------------------------------------------------------------------
    def _drop_history_on_new_topic(self)->bool:
        return bool(self.routing_config.get("drop_history_on_new_topic", DEFAULT_DROP_HISTORY_ON_NEW_TOPIC))

    #------------------------------------------------------------------
    # J4 "남은 근거를 그대로 주면 짧게 정확히 답할 수 있는가?" — state = 질문 + 근거 제목 · 길이
    # -out: p:float 또는 None (근거 없음 · 실패)
    #------------------------------------------------------------------
    async def _judge_j4(self, question:str, evidence:list, counts:dict, degraded:list):
        if len(evidence) == 0:
            return None
        lines:list = []
        for item in evidence:
            header = " > ".join([item.doc_title] + list(item.path))
            lines.append(f'- [{item.eid}] {header} ({item.tokens}토큰)')
        state = f'질문: {question}\n\n근거 목록:\n' + "\n".join(lines)
        try:
            decisions = await self.analyze.decider.yesno_many([(state, J4_QUESTION)])
            counts["jev"] += 1
            return decisions[0].p_true
        except Exception as e:
            print(f'[error]Pipeline._judge_j4=>{e}')
            degraded.append("jev")
            return None

    #------------------------------------------------------------------
    # Verify(J9) + [verify].action 처리
    #   mark       : 기록만 (답은 그대로) — 4단계 기본, J9 가 맞는 문장도 8% 걸러 내서 (doc/adaptive_4단계 측정)
    #   regenerate : 걸린 문장을 빼라고 하고 1회 다시 생성 → 다시 검증
    #   delete     : regenerate 뒤에도 걸리면 그 문장을 지우고 안내 문장을 붙임 (6.8 원래 설계)
    #   conformal  : [bong][2026-12-18] AR-012 conformal 문턱 미만 문장을 다시 생성 없이 바로 지우고 안내 문장을 붙임
    #                (전부 걸러지고 refuse_when_empty 면 거절 문구 + 근거 유지) — _apply_conformal
    # -out: result (answer · verify 갱신)
    #------------------------------------------------------------------
    async def _apply_verify(self, result:dict, question:str, history:list, evidence:list, extra_input:dict|None,
                            counts:dict)->dict:
        if not self.verify_config.get("enabled", True) or result.get("refused"):
            result["verify"] = {"verdict": "skipped"}
            return result

        stage_start = time.perf_counter()
        await emit_stage(name="verify", status="start")            # [bong][2026-12-16] AR-010 진행 표시
        verify_output = await self.verify.run(VerifyInput(answer=result["answer"], evidence=evidence))
        counts["jev"] += verify_output.jev_calls
        action = self.verify_config.get("action", "mark")
        result["verify"] = {"verdict": verify_output.verdict, "failed": verify_output.failed,
                            "sentences": verify_output.sentences, "action": action, "regenerated": False}
        # [bong][2026-12-17] AR-011 모순 문장 (polarity 켬일 때만 키를 넣음 — 꺼짐이면 결과 모양이 예전과 같음)
        verify_block_config = getattr(self.verify, "cfg", None)          # 시험용 가짜 Verify 에는 cfg 가 없을 수 있음
        polarity_on = bool(getattr(verify_block_config, "polarity", False))
        if polarity_on:
            result["verify"]["contradicted"] = verify_output.contradicted
            if len(verify_output.degraded) > 0:
                result["verify"]["degraded"] = verify_output.degraded

        #==============================================================
        # [bong][2026-12-18] AR-012 conformal — 재생성 없이 지우기 (regenerate · delete 와 배타: action 하나만 고름)
        #==============================================================
        if action == CONFORMAL_ACTION:
            await self._apply_conformal(result=result, verify_output=verify_output)
        #==============================================================

        should_regenerate = verify_output.verdict == "fail" and action in ["regenerate", "delete"]
        if should_regenerate:
            generate_input = GenerateInput(question=question, history=history, evidence=evidence,
                                           avoid_sentences=verify_output.failed)
            if extra_input:
                generate_input.facts = extra_input.get("facts", [])
                generate_input.topics = extra_input.get("topics", [])
                generate_input.conflicts = extra_input.get("conflicts", [])
                generate_input.reasoning = extra_input.get("reasoning")
            await emit_reset("verify")                           # [bong][2026-12-16] AR-010 근거로 다시 쓴 답을 흘림
            generate_output = await self._generate(generate_input)
            counts["qwen_large"] += generate_output.llm_calls
            counts["tokens_in_large"] += generate_output.tokens_in
            counts["tokens_out_large"] += generate_output.tokens_out
            new_answer = generate_output.answer
            second_output = await self.verify.run(VerifyInput(answer=new_answer, evidence=evidence))
            counts["jev"] += second_output.jev_calls
            if action == "delete" and second_output.verdict == "fail":
                for sentence in second_output.failed:
                    new_answer = new_answer.replace(sentence, "").strip()
                new_answer = (new_answer + "\n" + UNVERIFIED_NOTE).strip()
                #==============================================================
                # [bong][2026-12-16] AR-010 delete — 흘린 뒤 문장을 지웠으므로 화면을 다시 (reset + 고친 답 통째로)
                #==============================================================
                delete_sink = current_sink()
                if delete_sink is not None:
                    await delete_sink.reset("verify")
                    await delete_sink.token(new_answer)
            result["answer"] = new_answer
            result["refused"] = generate_output.refused
            result["citations"] = generate_output.citations
            result["verify"]["regenerated"] = True
            result["verify"]["second_verdict"] = second_output.verdict

        result["timings_ms"]["verify"] = round((time.perf_counter() - stage_start) * 1000, 1)
        await emit_stage(name="verify", status="end", info={"verdict": verify_output.verdict,
                                                            "failed": len(verify_output.failed)})   # [bong][2026-12-16] AR-010
        result["timings_ms"]["total"] = round(result["timings_ms"].get("total", 0) + result["timings_ms"]["verify"], 1)
        return result

    #------------------------------------------------------------------
    # [bong][2026-12-18] AR-012 conformal 문턱으로 답 문장 거르기 (action="conformal" 일 때 _apply_verify 가 부름)
    #   1) 적용 안 됨(보정 끔 · threshold 0 등) → 답 그대로, 기록에 applied=False · 사유
    #   2) 문턱 미만 문장을 답에서 지우고 UNVERIFIED_NOTE (delete 경로와 같은 방식, 다시 생성 안 함)
    #   3) 전부 걸러짐 + refuse_when_empty → REFUSAL_TEXT · refused=True (citations · 근거는 그대로 둠)
    #   4) 답이 바뀌었으면 AR-010 스트리밍 화면을 다시 (reset("verify") + 고친 답 통째로)
    # -in : result = _apply_verify 가 채우던 결과 (answer · refused · verify 를 고침)
    # -in : verify_output = Verify 결과 (sentences 에 conformal_ok)
    #------------------------------------------------------------------
    async def _apply_conformal(self, result:dict, verify_output):
        settings = self.conformal_settings

        # 1) 적용 안 됨 — 사유만 기록
        if not settings["active"]:
            result["verify"]["conformal"] = {"applied": False, "reason": settings["warning"]}
            return

        # 2) 검사한 문장 · 남는 문장 수 (평가 보고서의 문장 유지율용)
        checked_count = len(verify_output.sentences)
        kept_count = 0
        for sentence_row in verify_output.sentences:
            if sentence_row.get("conformal_ok", True):
                kept_count += 1
        removed_texts = list(verify_output.conformal_failed)

        # 3) 문장 지우기 · 빈 답 처리
        new_answer, is_empty = filter_answer(answer=result["answer"], sentences=verify_output.sentences)
        refuse_empty = is_empty and settings["refuse_when_empty"]
        if refuse_empty:
            new_answer = REFUSAL_TEXT              # 틀릴 수 있는 답 대신 "찾을 수 없습니다" (근거 목록은 그대로)
            result["refused"] = True

        result["verify"]["conformal"] = {"applied": True, "alpha": settings["alpha"], "threshold": settings["threshold"],
                                         "basis": settings["basis"], "removed": removed_texts,
                                         "checked": checked_count, "kept": kept_count,
                                         "empty": is_empty, "refused_empty": refuse_empty}

        # 4) 답이 바뀌었을 때만 화면 다시 (지운 문장이 없으면 reset 없음)
        answer_changed = new_answer != result["answer"]
        if not answer_changed:
            return
        result["answer"] = new_answer
        conformal_sink = current_sink()
        if conformal_sink is not None:
            await conformal_sink.reset("verify")
            await conformal_sink.token(new_answer)

    #------------------------------------------------------------------
    # 시간 dict 소수점 정리
    #------------------------------------------------------------------
    @staticmethod
    def _round_timings(timings:dict)->dict:
        rounded:dict = {}
        for key, value in timings.items():
            rounded[key] = round(value, 1)
        return rounded

    #==================================================================
    # 공통
    #==================================================================

    #------------------------------------------------------------------
    # 근거 토큰 합
    #------------------------------------------------------------------
    @staticmethod
    def _tokens_of(evidence:list)->int:
        total = 0
        for item in evidence:
            total += item.tokens
        return total

    #------------------------------------------------------------------
    # 호출 수 빈 틀
    #------------------------------------------------------------------
    @staticmethod
    def _empty_counts()->dict:
        return {"jev": 0, "qwen_large": 0, "qwen_small": 0, "embed": 1, "rerank": 1, "mongo": 1,
                "tokens_in_large": 0, "tokens_out_large": 0, "cached_large": 0,
                "tokens_in_small": 0, "tokens_out_small": 0, "evidence": 0, "evidence_tokens": 0}

    #------------------------------------------------------------------
    # 블록 출력들 → 결과 dict (simple · complex 공통 부분)
    #------------------------------------------------------------------
    @staticmethod
    def _base_result(query_text:str, hits:list, evidence:list, judged:list, generate_output, timings:dict,
                     degraded:list, counts:dict)->dict:
        hit_rows:list = []
        for hit in hits:
            hit_rows.append({"chunk_id": hit.chunk_id, "doc_id": hit.doc_id, "doc_title": hit.doc_title,
                             "score": hit.score, "rank": hit.rank, "text": hit.text})

        evidence_rows:list = []
        for item in evidence:
            evidence_rows.append({"eid": item.eid, "doc_id": item.doc_id, "doc_title": item.doc_title,
                                  "chunk_ids": item.chunk_ids, "rel": item.rel, "round": item.round,
                                  "tokens": item.tokens, "text": item.text,
                                  "source": item.source,       # [bong][2026-12-02] search | graph (온톨로지 2단계 — 평가에서 그래프 근거를 가려내려고)
                                  "version": item.version,     # [bong][2026-12-16] AR-003 판 표시
                                  # [bong][2026-12-16] AR-007 MCP 응답의 구조화 출처(절 · 쪽)용 — 계약 Evidence 값 그대로
                                  "section_id": item.section_id, "path": list(item.path),
                                  "page_from": item.page_from, "page_to": item.page_to})

        answer = ""
        refused = None
        citations:list = []
        error = None
        generation = None      # [bong][2026-12-17] 본 답 생성 정보 (모델 · TTFT · TPS · 출력 토큰) — 답을 안 만들었으면 None
        counts["evidence"] = len(evidence_rows)
        # [bong][2026-12-17] LLM 을 안 부른 답(근거 없음 → 정해진 거절 글)은 생성 정보 없음 — 끝 줄 '*생성:- … 0토큰' 을 안 찍게
        has_llm_answer = generate_output is not None and generate_output.llm_calls > 0
        if generate_output is not None:
            #==============================================================
            # [bong][2026-12-17] 답 끝 줄에 보일 생성 정보 => 본 답 첫 LLM 호출 값 (고쳐 쓰기 호출은 뺌, block.py 와 같음)
            #   ttft_mode = 'stream' 이면 첫 조각 도착 시각으로 직접 잰 값, 'derived' 면 요청~응답 − 생성 시간
            #==============================================================
            if has_llm_answer:
                generation = {"model": generate_output.model,
                              "ttft_ms": generate_output.ttft_ms,          # 요청 → 첫 토큰(ms), 서버가 timings 를 안 주면 None
                              "ttft_mode": generate_output.ttft_mode,
                              "tps": generate_output.tps,                  # 생성 속도(토큰/초)
                              "tokens_out": generate_output.tokens_out,    # 출력 토큰 (고쳐 쓰기 포함)
                              "streamed": generate_output.streamed}
            #==============================================================
            answer = generate_output.answer
            refused = generate_output.refused
            citations = generate_output.citations
            counts["qwen_large"] += generate_output.llm_calls
            counts["tokens_in_large"] += generate_output.tokens_in
            counts["tokens_out_large"] += generate_output.tokens_out
            counts["cached_large"] += generate_output.cached_tokens
            if generate_output.status == "error":
                degraded = degraded + ["generate"]
                error = generate_output.error

        # 빠진 기능 이름은 한 번씩만
        unique_degraded:list = []
        for name in degraded:
            if name not in unique_degraded:
                unique_degraded.append(name)

        return {"query": query_text, "answer": answer, "refused": refused, "citations": citations,
                "hits": hit_rows, "evidence": evidence_rows, "judged": judged, "timings_ms": timings,
                "counts": counts, "degraded": unique_degraded, "error": error,
                "generation": generation}      # [bong][2026-12-17] 답 끝 줄 TTFT · TPS · 모델

    #------------------------------------------------------------------
    # 어댑터 연결 모두 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        for closer in self.closers:
            try:
                await closer.aclose()
            except Exception as e:
                print(f'[error]Pipeline.aclose=>{type(closer).__name__}:{e}')
