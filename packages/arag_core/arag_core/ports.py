#----------------------------------------------------------------------
# AgenticRAG 포트(ports) — 블록이 바깥(모델 서버 · DB · 기록)과 이야기하는 유일한 길 (설계서 16.2 · 16.3)
# - 여기에는 "모양(Protocol)" 만 있다. 실제 구현은 arag_adapters 에 있다.
#     예) Embedder ← BgeEmbedder(A30 vLLM),  IndexStore ← MongoIndexStore
# - 블록은 구현을 import 하지 않고, 조립기(arag_app)가 만들어서 넣어 준다(주입).
#   => 그래서 Jev 대신 다른 판단 모델, Qwen 대신 다른 LLM 으로 바꿔 끼울 수 있다.
# - 모델 · DB 호출은 async (한 질문 안에서 여러 호출을 동시에 보내기 위해).
#   기록(Recorder)만 sync — 메모리에 쌓기만 하고 바로 돌아오기 때문.
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_core.ports import Embedder
# async def use(embedder: Embedder):
#     vectors = await embedder.embed(["청크 글1", "청크 글2"])
#--------------------------------------------------------------------------------
from contextlib import AbstractContextManager
from typing import Protocol, runtime_checkable

from .contracts import ChunkRef, Decision, LLMResult


#######################################################################################################
# 임베딩 — 글 → 벡터
#######################################################################################################
@runtime_checkable
class Embedder(Protocol):
    model_name: str         # 임베딩 캐시 키 앞부분 ("bge-m3-ko") — 모델이 바뀌면 캐시가 자동으로 갈린다
    dim: int                # 벡터 차원 (1024)

    #------------------------------------------------------------------
    # 글 목록을 벡터로
    # -in : texts = ['청크 글1', '청크 글2']
    # -out: vectors:list = [[float × dim], …] (texts 와 같은 순서)
    #------------------------------------------------------------------
    async def embed(self, texts:list[str]) -> list[list[float]]: ...


#######################################################################################################
# 리랭커 — (질의, 글) 쌍마다 관련 점수
#######################################################################################################
@runtime_checkable
class Reranker(Protocol):
    model_name: str

    #------------------------------------------------------------------
    # 후보 글마다 점수
    # -in : query = '본인 결혼하면 휴가 며칠?'
    # -in : texts = ['후보 글1', …]
    # -out: scores:list = [float, …] (texts 와 같은 순서, 클수록 관련)
    #------------------------------------------------------------------
    async def rerank(self, query:str, texts:list[str]) -> list[float]: ...


#######################################################################################################
# 판단 모델 — Jev (설계서 4.4)
#######################################################################################################
@runtime_checkable
class Decider(Protocol):
    model_name: str

    #------------------------------------------------------------------
    # yes/no 판단
    # -in : state = '질문: … \n청크: …'   (판단에 쓸 상황 글)
    # -in : question = '이 청크가 질문에 답하는 데 필요한가?'
    # -out: Decision(p_true=0.93)
    #------------------------------------------------------------------
    async def yesno(self, state:str, question:str) -> Decision: ...

    #------------------------------------------------------------------
    # 다중선택 판단
    # -in : options = {"a": "단일사실", "b": "비교", …}
    # -out: Decision(probs={"a":0.7, "b":0.1, …})
    #------------------------------------------------------------------
    async def choice(self, state:str, question:str, options:dict[str, str]) -> Decision: ...

    #------------------------------------------------------------------
    # [bong][2026-12-01] yes/no 판단 여러 건을 한 번에 => A30 왕복(27ms)을 건마다 내지 않게 묶어 보낸다 (4.4.2 측정)
    # -in : items = [(state, question), …]
    # -out: decisions:list[Decision] (items 와 같은 순서, 실패한 건은 p_true=None)
    #------------------------------------------------------------------
    async def yesno_many(self, items:list[tuple[str, str]]) -> list[Decision]: ...


#######################################################################################################
# 생성 모델 — Qwen 27B (Mac MLX) · Qwen3.5-4B (A30 vLLM) 모두 OpenAI 호환
#######################################################################################################
@runtime_checkable
class LLM(Protocol):
    model_name: str

    #------------------------------------------------------------------
    # 채팅 한 번
    # -in : messages = [{"role":"system","content":"…"}, {"role":"user","content":"…"}]
    # -in : max_tokens = 600
    # -option : json_schema = 출력 JSON 모양 강제 (서버가 못 하면 어댑터가 무시하고 프롬프트에 맡김)
    # -option : thinking = True 면 thinking 켬 (default=False — 설계서 4.5.1 요청마다 명시)
    # -out: LLMResult
    #------------------------------------------------------------------
    async def chat(self, messages:list[dict], *, max_tokens:int, json_schema:dict|None=None,
                   thinking:bool=False) -> LLMResult: ...


#######################################################################################################
# 검색 저장소 — 혼합 검색 (설계서 4.3.4)
#######################################################################################################
@runtime_checkable
class SearchStore(Protocol):

    #------------------------------------------------------------------
    # 혼합 검색 (벡터 + 한국어 전문)
    # -in : query_text = '숙박비 한도'
    # -in : query_vector = [float × 1024]
    # -in : groups = ['all']   (ACL — 이 그룹이 볼 수 있는 청크만)
    # -option : doc_ids = 문서 좁히기 (재검색)
    # -option : limit = 후보 수 (default=30)
    # -option : version_date = [bong][2026-12-16] AR-003 판 필터 기준일 'YYYY-MM-DD' — 이 날 유효한 판 청크만
    #           (판 묶음 밖 청크는 늘 통과). 판 필터를 안 쓰는 호출은 이 인자를 넘기지 않는다 (선택 기능)
    # -out: hits:list[ChunkRef] (순위 순)
    #------------------------------------------------------------------
    async def search(self, query_text:str, query_vector:list[float], groups:list[str], *,
                     doc_ids:list[str]|None=None, limit:int=30) -> list[ChunkRef]: ...


#######################################################################################################
# 청크 저장소 — 부모 넓히기용 형제 청크 가져오기 (설계서 4.2.4)
#######################################################################################################
@runtime_checkable
class ChunkStore(Protocol):

    #------------------------------------------------------------------
    # 같은 절의 청크 모두 (no 순서)
    # -in : doc_id = 'd_3f2a…', section_id = 9
    # -out: chunks:list[ChunkRef]
    #------------------------------------------------------------------
    async def section_chunks(self, doc_id:str, section_id:int) -> list[ChunkRef]: ...

    #------------------------------------------------------------------
    # 앞뒤 청크 (절이 없는 평문 폴백 문서용)
    # -in : doc_id = 'd_3f2a…', no = 12, before = 2, after = 2
    # -out: chunks:list[ChunkRef] (no 순서, 가운데 청크 포함)
    #------------------------------------------------------------------
    async def neighbor_chunks(self, doc_id:str, no:int, before:int, after:int) -> list[ChunkRef]: ...

    #------------------------------------------------------------------
    # [bong][2026-12-01] 문서 요약 카드 (재검색 때 J8 문서 좁히기용, 4.2.1-5)
    # -in : doc_ids = ['d_…', …]
    # -out: cards:list[dict] = [{"doc_id","title","card"}] (doc_ids 순서, 없는 것은 빠짐)
    #------------------------------------------------------------------
    async def doc_cards(self, doc_ids:list[str]) -> list[dict]: ...


#######################################################################################################
# 색인 저장소 — 색인기(arag_parse.indexer)가 쓰는 쪽
#######################################################################################################
@runtime_checkable
class IndexStore(Protocol):

    #------------------------------------------------------------------
    # 색인된 문서 목록 (증분 색인 비교용)
    # -out: docs:dict = {doc_id: {"path":…, "content_hash":…, "status":…, "chunk_version":…}}
    #------------------------------------------------------------------
    async def list_documents(self) -> dict[str, dict]: ...

    #------------------------------------------------------------------
    # 임베딩 캐시 조회
    # -in : keys = ['bge-m3-ko:ea50b474b940ba6c', …]
    # -out: found:dict = {key: [float × dim]} (있는 것만)
    #------------------------------------------------------------------
    async def get_cached_embeddings(self, keys:list[str]) -> dict[str, list[float]]: ...

    #------------------------------------------------------------------
    # 임베딩 캐시 저장
    # -in : items = {key: [float × dim]}
    #------------------------------------------------------------------
    async def put_cached_embeddings(self, items:dict[str, list[float]]) -> None: ...

    #------------------------------------------------------------------
    # 문서 하나를 통째로 바꾸기 (documents · chunks · sections 를 한 트랜잭션으로)
    # -in : document = documents 행, chunks = chunks 행 목록, sections = sections 행 목록
    #------------------------------------------------------------------
    async def replace_document(self, document:dict, chunks:list[dict], sections:list[dict]) -> None: ...

    #------------------------------------------------------------------
    # 문서 상태만 기록 (파싱 실패 등 — 이전 판 청크는 그대로 둔다)
    #------------------------------------------------------------------
    async def mark_document(self, doc_id:str, fields:dict) -> None: ...

    #------------------------------------------------------------------
    # 문서 지우기 (폴더에서 사라진 문서)
    #------------------------------------------------------------------
    async def remove_document(self, doc_id:str) -> None: ...


#######################################################################################################
# 기록 — span 하나를 잡는 손잡이 (with 문 안에서 결과를 적는다)
#######################################################################################################
class SpanHandle(Protocol):

    #------------------------------------------------------------------
    # span 에 값 적기 => input · output · wait_ms · service_ms · target · error 등 (설계서 15.3 spans)
    # -in : fields = {"output": {"p_true": 0.93}}
    #------------------------------------------------------------------
    def set(self, **fields) -> None: ...


#######################################################################################################
# 기록 포트 — 블록은 이것만 안다 (설계서 15장, 16.2)
# => 기본은 아무것도 안 하는 NoopRecorder. MongoDB 가 없어도 블록이 돈다.
#######################################################################################################
@runtime_checkable
class Recorder(Protocol):

    #------------------------------------------------------------------
    # run(질문 1건 · 색인 1회) 시작
    # -in : kind = 'ask' | 'index'
    # -in : fields = runs 행에 넣을 값 {"question": …}
    # -out: run_id:str
    #------------------------------------------------------------------
    def start_run(self, kind:str, fields:dict) -> str: ...

    #------------------------------------------------------------------
    # run 끝
    # -in : run_id, status = 'ok' | 'error' | 'timeout', fields = 더 넣을 값
    #------------------------------------------------------------------
    def end_run(self, run_id:str, status:str, fields:dict) -> None: ...

    #------------------------------------------------------------------
    # span 하나 — with recorder.span("jev.J2", stage="analyze", kind="model") as span: …
    # -in : name = 'jev.J2', stage = 'analyze', kind = 'model' | 'db' | 'stage' | 'rule'
    # -out: SpanHandle 을 돌려주는 컨텍스트 관리자 (끝날 때 시간이 재진다)
    #------------------------------------------------------------------
    def span(self, name:str, *, stage:str="", kind:str="stage") -> AbstractContextManager[SpanHandle]: ...

    #------------------------------------------------------------------
    # 자유 형식 기록 한 건 (index_jobs · index_events 등)
    # -in : collection = 'index_events', doc = {…}
    #------------------------------------------------------------------
    def event(self, collection:str, doc:dict) -> None: ...

    #------------------------------------------------------------------
    # 쌓인 기록을 모두 내보내고 닫기 (프로그램 끝날 때)
    #------------------------------------------------------------------
    def close(self) -> None: ...


#######################################################################################################
# [bong][2026-12-02] 그래프 저장소 — 구축용(쓰기) · 조회용(읽기) (온톨로지통합 설계서 4.1)
# - 구현 : arag_adapters.MongoGraphStore (kg_entities · kg_relations · kg_doc_state 컬렉션)
# - 엔티티 · 관계는 dict 로 주고받는다 (KgEntity · KgRelation 의 model_dump 모양, 엔티티는 _id = id)
#######################################################################################################
@runtime_checkable
class GraphWriteStore(Protocol):

    #------------------------------------------------------------------
    # 문서마다 그래프 상태 (증분 구축 비교용)
    # -out: states:dict = {doc_id: {"doc_hash": …, "extract_version": …, "status": …}}
    #------------------------------------------------------------------
    async def doc_states(self) -> dict[str, dict]: ...

    #------------------------------------------------------------------
    # 문서 하나의 그래프를 통째로 바꾸기 (트랜잭션)
    # => 1) 이 문서의 관계 삭제 2) 엔티티에서 이 문서를 뺌 3) 새 엔티티 합쳐 넣기(upsert) 4) 새 관계 넣기 5) 상태 기록
    # -in : doc_id, entities = KgEntity dict 목록, relations = KgRelation dict 목록, state = {"doc_hash", "extract_version", …}
    #------------------------------------------------------------------
    async def replace_doc_graph(self, doc_id:str, entities:list[dict], relations:list[dict], state:dict) -> None: ...

    #------------------------------------------------------------------
    # 후처리 관계(버전 연결 · 상충) 다시 쓰기 => source="derived" 를 모두 지우고 새로 넣는다
    # -in : relations = KgRelation dict 목록 (source="derived")
    #------------------------------------------------------------------
    async def replace_derived(self, relations:list[dict]) -> None: ...

    #------------------------------------------------------------------
    # 엔티티 속성 일부 바꾸기 (버전 연결 뒤 valid_to 등)
    # -in : entity_id, props = {"valid_to": "2025-03-31"}
    #------------------------------------------------------------------
    async def set_entity_props(self, entity_id:str, props:dict) -> None: ...

    #------------------------------------------------------------------
    # 두 엔티티 합치기 => drop_id 를 가리키는 관계를 keep_id 로 바꾸고, 별칭 · 문서를 합친 뒤 drop_id 를 지운다
    #------------------------------------------------------------------
    async def merge_entities(self, keep_id:str, drop_id:str) -> None: ...

    #------------------------------------------------------------------
    # 어느 문서에도 속하지 않는 엔티티 지우기
    # -out: removed:int
    #------------------------------------------------------------------
    async def prune_orphans(self) -> int: ...


@runtime_checkable
class GraphStore(Protocol):

    #------------------------------------------------------------------
    # 엔티티 읽기
    # -in : entity_ids = ['ben:경조금', …]
    # -out: entities:list = [엔티티 dict, …] (있는 것만)
    #------------------------------------------------------------------
    async def entities(self, entity_ids:list[str]) -> list[dict]: ...

    #------------------------------------------------------------------
    # 이웃 관계 (1홉)
    # -in : entity_ids, predicates = None 이면 모두, direction = 'out' | 'in' | 'both'
    # -out: relations:list = [관계 dict, …]
    #------------------------------------------------------------------
    async def neighbors(self, entity_ids:list[str], *, predicates:list[str]|None=None, direction:str="both",
                        limit:int=200) -> list[dict]: ...

    #------------------------------------------------------------------
    # [bong][2026-12-02] 검색된 청크에서 추출된 관계 (그래프 입구 ② — 설계서 6.2)
    # -in : chunk_ids = ['d_…:6', …]
    # -out: relations:list = [관계 dict, …]
    #------------------------------------------------------------------
    async def relations_by_chunks(self, chunk_ids:list[str], *, limit:int=200) -> list[dict]: ...

    #------------------------------------------------------------------
    # [bong][2026-12-02] 질문 글에 이름 · 별칭이 나오는 엔티티 (그래프 입구 ① — 설계서 6.2)
    # -in : text = 질문, types = ['Event', 'Role', …] (None 이면 모두)
    # -out: entities:list = [엔티티 dict, …] (긴 이름 먼저)
    #------------------------------------------------------------------
    async def find_entities_in_text(self, text:str, *, types:list[str]|None=None, limit:int=10) -> list[dict]: ...
