#----------------------------------------------------------------------
# AgenticRAG 계약(contracts) — 블록 사이 · 포트 사이에 오가는 JSON 모양 (설계서 16.3)
# - pydantic v2 모델 → JSON 으로 직렬화되므로 다른 언어 · HTTP 로도 그대로 주고받을 수 있다.
# - 모든 계약은 schema 필드에 "이름/판" 을 단다. 1~3단계 동안은 /0 판(바뀔 수 있음) — 4단계 끝에 /1 로 고정(16.8).
# - 필드를 더하는 것은 같은 판, 빼거나 뜻을 바꾸면 판을 올린다.
# - 설치 : pip install pydantic
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_core.contracts import ChunkRef, Evidence
# hit = ChunkRef(chunk_id="d_3f2a:12", doc_id="d_3f2a", text="…", hash="ea50b4…")
# hit.model_dump(by_alias=True)   # => {"schema":"arag.chunk_ref/0", "chunk_id":…}
#--------------------------------------------------------------------------------
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field   # pip install pydantic


#######################################################################################################
# 공통 바탕 — 모르는 키는 거절, schema 는 별칭으로 주고받음
#######################################################################################################
class Contract(BaseModel):
    # extra="forbid" : 모르는 필드가 오면 오류 (오타를 바로 잡기 위해 — 설계서 16.4 "모르는 키는 거절")
    # populate_by_name : 파이썬에서는 schema_ 로, JSON 에서는 schema 로 둘 다 받게
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


#######################################################################################################
# 검색 결과 청크 하나 (Retrieve 블록의 출력 hits[])
#######################################################################################################
class ChunkRef(Contract):
    schema_: Literal["arag.chunk_ref/0"] = Field("arag.chunk_ref/0", alias="schema")
    chunk_id: str                           # "d_3f2a…:12" = 문서 id : 청크 번호
    doc_id: str                             # "d_3f2a…"
    doc_title: str = ""                     # 문서 제목 (파일 이름에서 확장자 뺀 것)
    no: int = 0                             # 문서 안 청크 순번 (0부터)
    section_id: int | None = None           # 같은 절 = 같은 값 (부모 넓히기용). 평문 폴백(hwp 등)은 None
    path: list[str] = []                    # 절 경로 ["제2장 복무", "제9조 안전사고 예방조치"]
    page_from: int | None = None            # 시작 쪽 (PDF 만, 1부터)
    page_to: int | None = None              # 끝 쪽
    tokens: int = 0                         # 청크 토큰 수 (BGE-m3-ko 토크나이저)
    hash: str = ""                          # 청크 글 지문 — 재색인해도 같은 글인지 알 수 있다
    body_hash: str = ""                     # 접두 줄을 뺀 본문 지문 — 중복 합치기 키
    text: str = ""                          # 청크 글 (MD, 접두 [문서 > 절] 포함)
    text_format: Literal["md", "text"] = "md"
    score: float | None = None              # 검색 · 리랭커 점수 (클수록 관련)
    rank: int | None = None                 # 최종 순위 (1부터)


#######################################################################################################
# 근거 하나 (Analyze 블록이 부모 절로 넓힌 결과, 설계서 16.3 예시와 같은 필드)
#######################################################################################################
class Evidence(Contract):
    schema_: Literal["arag.evidence/0"] = Field("arag.evidence/0", alias="schema")
    eid: str                                # "E1" — 답변 인용 번호와 이어진다
    doc_id: str
    doc_title: str = ""
    section_id: int | None = None
    path: list[str] = []
    page_from: int | None = None
    page_to: int | None = None
    chunk_ids: list[str] = []               # 이 근거를 이루는 청크 id (no 순서)
    text: str = ""
    text_format: Literal["md", "text"] = "md"
    rel: float | None = None                # 관련도 (Jev J2 확률 등)
    tokens: int = 0                         # [bong][2026-12-01] 근거 토큰 수 (청크 토큰 합) — Summarize 원문 통과 · 토큰 상한용
    round: int = 0                          # [bong][2026-12-01] 몇 번째 검색 라운드에서 나왔는지 (0부터)
    source: Literal["search", "graph"] = "search"   # [bong][2026-12-02] 그래프가 끌어온 근거인지 (온톨로지통합 설계서 4.2)
    version: str = ""                       # [bong][2026-12-16] AR-003 판 표시 '2025-04-01 시행 · 현행' (판 묶음 문서만, 아니면 '')


#######################################################################################################
# LLM 응답 하나 (LLM 포트의 출력)
#######################################################################################################
class LLMResult(Contract):
    schema_: Literal["arag.llm_result/0"] = Field("arag.llm_result/0", alias="schema")
    text: str = ""                          # 답 글 (thinking 글은 빠진 것)
    thinking: str = ""                      # thinking 글 (켰을 때만)
    finish_reason: str = ""                 # "stop" | "length" …
    tokens_in: int = 0                      # 입력 토큰
    tokens_out: int = 0                     # 출력 토큰
    cached_tokens: int = 0                  # 접두 캐시로 처리된 입력 토큰
    service_ms: float = 0.0                 # 요청 ~ 응답 시간
    raw_timings: dict = {}                  # 서버가 알려 준 timings 그대로 (MLX · vLLM)
    # [bong][2026-12-07] 생성 속도 — 서버가 timings 를 줄 때만 (mlx_vlm 은 줌, vLLM 은 안 줌 → None)
    #   => stream 을 안 쓰므로 TTFT 는 "요청~응답 − 생성 시간" (네트워크 · 서버 줄 · 입력 처리 포함)
    ttft_ms: float | None = None            # 첫 토큰까지 걸린 시간(ms) = service_ms − decode_ms
    tps: float | None = None                # 생성 속도(토큰/초) = 출력 토큰 ÷ 생성 시간
    prefill_ms: float | None = None         # 서버가 입력(프롬프트)을 처리한 시간 (timings.prompt_ms)
    decode_ms: float | None = None          # 서버가 답 토큰을 만든 시간 (timings.predicted_ms)
    # [bong][2026-12-16] AR-010 스트리밍 — 어떻게 받았는지 · TTFT 를 어떻게 쟀는지
    streamed: bool = False                  # True = stream 으로 받음 (chat_stream), False = 한 번에 받음
    ttft_mode: Literal["stream", "derived"] = "derived"   # stream = 첫 조각 도착 시각으로 직접 잼, derived = 요청~응답 − 생성 시간
    stream_fallback: bool = False           # stream 이 실패해서 한 번에 받기로 다시 요청했는지
    tokens_out_estimated: bool = False      # 서버가 usage 를 안 줘서 출력 토큰 수를 조각 수로 어림했는지


#######################################################################################################
# 판단 하나 (Decider 포트의 출력) — yes/no 면 p_true, 다중선택이면 options 별 확률
#######################################################################################################
class Decision(Contract):
    schema_: Literal["arag.decision/0"] = Field("arag.decision/0", alias="schema")
    p_true: float | None = None             # yes 확률 (yes/no 판단)
    probs: dict[str, float] = {}            # 선택지 → 확률 (다중선택 판단)
    service_ms: float = 0.0                 # 서버 계산 시간
    # [bong][2026-12-16] AR-008 보정 전 원래 yes 확률 — 보정표를 적용했을 때만 채움 (p_true 는 보정된 값)
    p_raw: float | None = None


#######################################################################################################
# 색인 결과 — 문서 하나 (indexer 출력, 기록 index_events 와 같은 모양)
#######################################################################################################
class IndexDocResult(Contract):
    schema_: Literal["arag.index_doc/0"] = Field("arag.index_doc/0", alias="schema")
    doc_id: str
    path: str                               # 색인 루트 기준 상대경로 "dataset/doc/03.경조사지원규정_12.01.01.doc"
    status: Literal["ok", "failed", "partial", "skipped", "removed"] = "ok"
    format: str = ""                        # "pdf" | "docx" | "legacy" …
    pages: int | None = None
    ocr_pages: int = 0                      # OCR 로 읽은 쪽 수
    blocks: int = 0
    chunks: int = 0
    sections: int = 0
    embed_new: int = 0                      # 새로 임베딩한 청크 수
    embed_cache_hits: int = 0               # 캐시에서 가져온 청크 수
    sdp_rc: int = 0                         # 파서 반환 코드 (0=성공)
    error: str | None = None
    timings_ms: dict[str, float] = {}       # {"parse":…, "embed":…, "write":…}
    # [bong][2026-12-18] AR-017 그림 · 표 쪽 OCR 채움 — OCR 한 쪽 수 · 합친 쪽 수 (끔이면 0)
    ocr_fill_pages: int = 0
    ocr_fill_merged: int = 0


#######################################################################################################
# [bong][2026-12-01] 3단계 complex 경로 계약 — Summarize · Aggregate · Reason (설계서 6.4 ~ 6.6)
#######################################################################################################

#----------------------------------------------------------------------
# 사실 하나 (근거 노트 안)
#----------------------------------------------------------------------
class Fact(Contract):
    schema_: Literal["arag.fact/0"] = Field("arag.fact/0", alias="schema")
    fid: str = ""                           # "F1" — Aggregate 가 붙인다
    claim: str                              # 사실 한 문장
    quote: str = ""                         # 근거 원문 그대로 (검증됨)
    page: int | None = None
    eids: list[str] = []                    # 출처 근거 번호 (합쳐지면 여러 개)


#----------------------------------------------------------------------
# 근거 노트 하나 (Summarize 출력) — 근거(Evidence) 하나에 하나
#----------------------------------------------------------------------
class Note(Contract):
    schema_: Literal["arag.note/0"] = Field("arag.note/0", alias="schema")
    eid: str                                # 출처 근거
    facts: list[Fact] = []                  # 검증을 통과한 사실
    conditions: list[str] = []              # 예외 · 적용 대상 · 기간 (원문 표현)
    numbers: list[str] = []                 # 원문에 있는 숫자만
    passthrough: bool = False               # True 면 요약 없이 원문 근거를 그대로 쓴다 (짧고 확실한 절 · 요약기 장애)
    rejected: list[dict] = []               # 검증에서 버린 사실 [{"claim","quote","reason"}]


#----------------------------------------------------------------------
# 주제 하나 · 상충 하나 (Aggregate 출력)
#----------------------------------------------------------------------
class Topic(Contract):
    schema_: Literal["arag.topic/0"] = Field("arag.topic/0", alias="schema")
    name: str
    fact_ids: list[str] = []                # ["F1", "F4"]


class Conflict(Contract):
    schema_: Literal["arag.conflict/0"] = Field("arag.conflict/0", alias="schema")
    topic: str
    a: str                                  # fact id
    b: str
    p: float                                # J5 확률
    note: str = ""
    # [bong][2026-12-17] AR-004 같은 규정의 다른 판끼리 상충일 때 판 시점 안내 (조립기가 채움, 없으면 '')
    #   => '2011-06-01 시행 · 대체된 이전 판(~2025-03-31) ↔ 2025-04-01 시행 · 현행'
    #   => 선택 필드라 schema arag.conflict/0 그대로 (필드 없는 옛 기록도 읽힘)
    version_note: str = ""


#----------------------------------------------------------------------
# 추론 결과 (Reason 출력)
#----------------------------------------------------------------------
class Reasoning(Contract):
    schema_: Literal["arag.reasoning/0"] = Field("arag.reasoning/0", alias="schema")
    answerable: bool | None = None          # LLM 판단 (부르지 않았으면 None)
    conclusions: list[dict] = []            # [{"claim","because":[eid],"calc","calc_ok","calc_value"}]
    missing: list[str] = []                 # 근거에서 확인되지 않은 항목 (J7 로 거른 뒤)
    plan: str = ""                          # 답변 구성 방향
    conflict_policy: str = ""


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-001 클레임 하나 (Reason 의 클레임 단위 충분성 판정)
# - source = "fact"     : Summarize · Aggregate 가 만든 사실(Fact.claim) → J6C "근거가 이 주장을 뒷받침하는가?"
# - source = "question" : 질문에 열거된 요구 항목 중 대응하는 사실이 없는 것 → J7 "이 항목은 근거에서 확인되는가?"
# - judged = False 면 판정하지 않음 (Jev 호출 상한 · Jev 장애) → 재검색 대상에서 뺀다
#----------------------------------------------------------------------
class Claim(Contract):
    schema_: Literal["arag.claim/0"] = Field("arag.claim/0", alias="schema")
    text: str                               # 클레임 글 ("출장비 한도는 1일 10만원" 또는 "정산 기한")
    source: Literal["fact", "question"] = "fact"
    eids: list[str] = []                    # 근거 번호 (사실이 나온 근거, 질문 항목이면 빈 목록)
    p: float | None = None                  # Jev 확률 (판정 안 했으면 None)
    sufficient: bool | None = None          # p ≥ claim_threshold 이면 True (판정 안 했으면 None)
    judged: bool = False                    # Jev 로 판정했는지


#######################################################################################################
# [bong][2026-12-02] 온톨로지 그래프 계약 — 엔티티 · 관계 (온톨로지통합 설계서 3장 · 4.2)
# - Extract 블록의 출력이자 GraphWriteStore 포트의 입력
# - id 규칙 : "<클래스 접두사>:<정규화된 이름>" (Plan/ontology/regulation_schema.yaml classes.*.prefix)
#######################################################################################################

#----------------------------------------------------------------------
# 엔티티 하나 (노드)
#----------------------------------------------------------------------
class KgEntity(Contract):
    schema_: Literal["arag.kg_entity/0"] = Field("arag.kg_entity/0", alias="schema")
    id: str                                 # "rule:d_4ff5…:본인결혼" · "ben:경조금" · "amt:500000KRW:once"
    type: str                               # 스키마 클래스 이름 "BenefitRule"
    name: str                               # 사람이 읽는 이름 (BenefitRule 은 summary)
    props: dict = {}                        # 클래스 속성 값 (스키마 properties 에 있는 것만)
    aliases: list[str] = []                 # 원문에 나온 다른 표기
    doc_ids: list[str] = []                 # 이 엔티티를 언급한 문서들 (공유 엔티티는 여러 개)


#----------------------------------------------------------------------
# 관계 하나 (화살표) — 원문 근거(quote · chunk_id)가 반드시 있다 (source="derived" 만 예외)
#----------------------------------------------------------------------
class KgRelation(Contract):
    schema_: Literal["arag.kg_relation/0"] = Field("arag.kg_relation/0", alias="schema")
    s: str                                  # 주어 엔티티 id
    p: str                                  # 관계 이름 "HAS_AMOUNT"
    o: str                                  # 목적어 엔티티 id
    q: dict = {}                            # 관계 한정자 (APPROVED_BY 의 {"type": "전결"} 등)
    doc_id: str = ""                        # 출처 문서 (derived 는 "")
    chunk_id: str = ""                      # 근거 청크
    section_id: int | None = None
    quote: str = ""                         # 원문 근거 (청크 글 안에 있어야 저장됨)
    confidence: float | None = None
    source: Literal["llm", "rule", "derived"] = "llm"   # derived = 버전 연결 · 상충처럼 후처리로 만든 것


#----------------------------------------------------------------------
# [bong][2026-12-02] 그래프에서 찾은 사실 하나 (GraphExpand 출력 — 렌더링 전, 설계서 4.2)
#----------------------------------------------------------------------
class GraphFact(Contract):
    schema_: Literal["arag.graph_fact/0"] = Field("arag.graph_fact/0", alias="schema")
    text: str                               # "경조사지원규정(2012-01-01 시행 · 현행) 본인 결혼 → 경조휴가 5일, 경조금 500,000원"
    entity_ids: list[str] = []
    doc_id: str = ""
    chunk_id: str = ""                      # 근거 청크 (출처 근거로 더할 때 씀)
    quote: str = ""
    reg_id: str = ""
    valid_from: str | None = None
    valid_to: str | None = None
    status: Literal["current", "superseded", "future", "unknown"] = "current"   # 기준일에 대한 상태
    kind: Literal["fact", "version", "conflict"] = "fact"


#######################################################################################################
# [bong][2026-12-16] AR-010 답변 스트리밍 — 파이프라인 사건(event) 모델 (spec FR-002 · FR-003, plan 1장)
# => Pipeline.ask(on_event=콜백) 을 주면 질문 하나를 처리하는 동안 아래 다섯 가지 사건을 차례로 낸다
#      stage    : 단계 시작 · 끝      {"type":"stage", "name":"retrieve", "status":"start", "info":{…}}
#      evidence : 생성 직전 근거 목록  {"type":"evidence", "items":[{"eid":"E1","doc_name":…,"snippet":…}]}
#      token    : 생성 조각 (정리 전)  {"type":"token", "text":"경조", "attempt":1}
#      reset    : 답을 통째로 다시 만들기 직전 {"type":"reset", "reason":"cjk", "attempt":2}
#      done     : 끝                  {"type":"done", "result":{ask 결과 dict}, "stream":{…}}
# => 콜백을 안 주면(평가 · MCP) 사건을 아무 데도 안 보내고 코드 경로도 지금과 같다
# => 사건은 contextvars 로 넘긴다 — 블록 입력(GenerateInput 등)을 경로마다 고치지 않으려고 (AR-003 VERSION_DECISION 과 같은 방식)
# => HTTP 서버를 만들 때 'event: <type>' · 'data: <json>' 으로 그대로 옮긴다 (설계서 861줄)
#######################################################################################################
import contextvars   # [bong][2026-12-16] AR-010 질문마다 사건 받는 곳 (asyncio 작업마다 따로라 동시 질문끼리 안 섞임)
from typing import Any, Awaitable, Callable, TypedDict

EVENT_TYPES = ["stage", "evidence", "token", "reset", "done"]          # 사건 종류 (HTTP SSE event: 이름과 같게)
RESET_REASONS = ["refusal_retry", "cjk", "verify", "fallback", "regenerate"]   # reset 사유 (regenerate = 그 밖의 다시 생성)
RESET_REASONS.append("history_free")   # [bong][2026-12-18] AR-015 멀티턴 거절이면 앞 대화 없이 다시 쓴 답
RESET_REASONS.append("next_question")   # [bong][2026-12-24] AR-018 빠진 단계를 더 찾아 다시 쓴 답
RESET_REASONS.append("search_error")    # [bong][2026-12-24] 다시 찾다가 검색 서버 오류 — 흘린 거절 답 대신 오류 안내


#----------------------------------------------------------------------
# 사건 하나의 모양 (TypedDict — 실제 값은 그냥 dict 라 JSON 으로 바로 보낼 수 있음)
#----------------------------------------------------------------------
class PipelineEvent(TypedDict, total=False):
    type: str           # 'stage' | 'evidence' | 'token' | 'reset' | 'done'
    name: str           # stage: 단계 이름 'route' | 'retrieve' | 'analyze' | 'reason' | 'retry_refusal' | 'generate' | 'verify'
    status: str         # stage: 'start' | 'end'
    info: dict          # stage: 덧붙임 {"path": "complex"} · {"round": 2} · {"evidence": 4}
    items: list         # evidence: [{"eid","doc_name","snippet"}]
    text: str           # token: 생성 조각 원문 (정리는 받는 쪽 StreamFilter 몫)
    attempt: int        # token · reset: 몇 번째 답인지 (reset 마다 1씩 오름 — 늦게 온 옛 조각을 버리려고)
    reason: str         # reset: RESET_REASONS 중 하나
    result: dict        # done: ask 결과 dict 그대로
    stream: dict        # done: {"resets": [...], "truncated": bool, "degraded": [...]}


#######################################################################################################
# 사건 받는 곳 — 질문 하나 동안 attempt · reset 기록 · 받은 토큰 수를 가진다
#######################################################################################################
class EventSink:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : callback = async def on_event(event:dict) — CLI 화면 · 평가 확인기 · (나중) HTTP SSE
    #------------------------------------------------------------------
    def __init__(self, callback:Callable[[dict], Awaitable[Any]]):
        assert callback is not None, f'callback is empty'
        self.callback = callback        # 사건을 받을 비동기 함수
        self.attempt:int = 1            # 지금 답이 몇 번째인지 (reset 마다 +1)
        self.tokens_in_attempt:int = 0  # 지금 답에서 보낸 token 사건 수 (0 이면 화면에 나간 답이 없음)
        self.resets:list = []           # 지금까지 낸 reset 사유 ['cjk', …]
        self.degraded:list = []         # 스트리밍 쪽 빠진 기능 ['stream_fallback']
        self.truncated:bool = False     # 마지막 생성이 max_tokens 로 잘렸는지 (화면 끝에 '(길이 제한으로 잘림)')

    #------------------------------------------------------------------
    # 사건 하나 보내기 — 콜백이 실패해도 답 만들기는 계속 (화면 문제로 질문을 망치지 않으려고)
    # -in : event = {"type": "stage", …}
    #------------------------------------------------------------------
    async def emit(self, event:dict):
        assert event.get("type") in EVENT_TYPES, f'event type is wrong:{event.get("type")}'
        try:
            await self.callback(event)
        except Exception as e:
            print(f'[error]EventSink.emit=>{event.get("type")} 콜백 실패:{e}')

    #------------------------------------------------------------------
    # 생성 조각 하나 => token 사건 (지금 attempt 번호를 붙임)
    # -in : text = '경조'
    #------------------------------------------------------------------
    async def token(self, text:str):
        if text == "":
            return
        self.tokens_in_attempt += 1
        await self.emit({"type": "token", "text": text, "attempt": self.attempt})

    #------------------------------------------------------------------
    # 답을 통째로 다시 만들기 직전 => attempt 를 올리고 reset 사건
    # -in : reason = 'cjk' | 'refusal_retry' | 'verify' | 'fallback' | 'regenerate'
    #------------------------------------------------------------------
    async def reset(self, reason:str):
        assert reason in RESET_REASONS, f'reset reason is wrong:{reason}'
        self.attempt += 1
        self.tokens_in_attempt = 0
        self.resets.append(reason)
        await self.emit({"type": "reset", "reason": reason, "attempt": self.attempt})

    #------------------------------------------------------------------
    # 단계 시작 · 끝 => stage 사건
    # -in : name = 'retrieve', status = 'start' | 'end'
    # -option : info = {"hits": 30}
    #------------------------------------------------------------------
    async def stage(self, name:str, status:str, info:dict|None=None):
        if info is None:
            info = {}
        await self.emit({"type": "stage", "name": name, "status": status, "info": info})


# 질문 하나 동안의 사건 받는 곳 (없으면 None = 스트리밍 안 함, 지금과 같은 경로)
EVENT_SINK:contextvars.ContextVar = contextvars.ContextVar("arag_event_sink", default=None)


#----------------------------------------------------------------------
# 지금 질문의 사건 받는 곳 꺼내기 => 없으면 None
# -out: sink:EventSink|None
#----------------------------------------------------------------------
def current_sink():
    return EVENT_SINK.get()


#----------------------------------------------------------------------
# 단계 사건 보내기 도우미 => 받는 곳이 없으면 아무 일도 안 함
# -in : name = 'retrieve', status = 'start'
# -option : info = {"hits": 30}
#----------------------------------------------------------------------
async def emit_stage(name:str, status:str, info:dict|None=None):
    sink = EVENT_SINK.get()
    if sink is None:
        return
    await sink.stage(name=name, status=status, info=info)


#----------------------------------------------------------------------
# reset 사건 보내기 도우미 => 받는 곳이 없으면 아무 일도 안 함
# -in : reason = 'verify'
#----------------------------------------------------------------------
async def emit_reset(reason:str):
    sink = EVENT_SINK.get()
    if sink is None:
        return
    await sink.reset(reason)
