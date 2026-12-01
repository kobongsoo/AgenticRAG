#----------------------------------------------------------------------
# MongoDB 색인 저장소 — IndexStore 포트 구현 + 컬렉션 · 인덱스 준비 (설계서 4.3.2 · 4.3.3)
# - 컬렉션 : documents · chunks · sections · embedding_cache
# - 검색 인덱스 : chunks_vec (vectorSearch, 1024 cosine) · chunks_text (search, lucene.korean)
# - 문서 하나는 트랜잭션으로 통째로 바꾼다 (이전 판 청크 삭제 → 새 판 넣기)
#   => 트랜잭션은 복제 세트에서만 된다. mongodb-atlas-local 은 단일 노드 복제 세트라 된다.
# - 설치 : pip install pymongo   (4.13+ 의 AsyncMongoClient 사용)
# - 출처 : https://pymongo.readthedocs.io/en/stable/api/pymongo/asynchronous/
#          https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-type/
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# store = MongoIndexStore(uri="mongodb://127.0.0.1:27017/?directConnection=true", db="agentic_rag")
# await store.ensure_schema(embed_dim=1024)
# await store.replace_document(document, chunks, sections)
# await store.aclose()
#--------------------------------------------------------------------------------
import asyncio
import time
from datetime import datetime, timezone

from pymongo import AsyncMongoClient, ASCENDING   # pip install pymongo
from pymongo.operations import SearchIndexModel

from arag_core.errors import PortError


__all__ = ["MongoIndexStore"]   # from arag_adapters import * 로 내보낼 이름
#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
INDEX_WAIT_SEC = 300        # 검색 인덱스가 질의 가능해질 때까지 최대 대기(초)
CACHE_READ_BATCH = 500      # 임베딩 캐시를 한 번에 몇 개씩 읽을지 ($in 이 너무 길어지지 않게)


#######################################################################################################
# MongoDB 색인 저장소
#######################################################################################################
class MongoIndexStore:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : uri = 'mongodb://127.0.0.1:27017/?directConnection=true'
    # -in : db = 'agentic_rag'
    # -option : vector_index = 벡터 인덱스 이름 (default='chunks_vec')
    # -option : text_index = 전문 인덱스 이름 (default='chunks_text')
    # -option : text_analyzer = 전문 분석기 (default='lucene.korean' — 4.3.5 측정으로 정함)
    #------------------------------------------------------------------
    def __init__(self, uri:str, db:str, vector_index:str="chunks_vec", text_index:str="chunks_text",
                 text_analyzer:str="lucene.korean"):
        assert uri, f'uri is empty'
        assert db, f'db is empty'

        self.client = AsyncMongoClient(uri, tz_aware=True)  # tz_aware : 꺼낸 시각을 UTC datetime 으로
        self.db = self.client[db]                           # 서비스 DB
        self.vector_index = vector_index
        self.text_index = text_index
        self.text_analyzer = text_analyzer

    #==================================================================
    # 1부. 준비 — 컬렉션 · 일반 인덱스 · 검색 인덱스
    #==================================================================

    #------------------------------------------------------------------
    # 컬렉션 · 인덱스가 없으면 만든다 (있으면 그대로)
    # -in : embed_dim = 1024
    # -option : wait = True 면 검색 인덱스가 질의 가능해질 때까지 기다림 (default=True)
    # -out: 없음
    #------------------------------------------------------------------
    async def ensure_schema(self, embed_dim:int, wait:bool=True):
        assert embed_dim > 0, f'embed_dim is wrong'

        # 1) 컬렉션 — 검색 인덱스를 만들려면 컬렉션이 먼저 있어야 한다
        existing_names = await self.db.list_collection_names()
        for name in ["documents", "chunks", "sections", "embedding_cache"]:
            if name not in existing_names:
                await self.db.create_collection(name)

        # 2) 일반 인덱스 (설계서 4.3.3)
        await self.db.chunks.create_index([("doc_id", ASCENDING), ("section_id", ASCENDING), ("no", ASCENDING)])
        await self.db.chunks.create_index([("doc_id", ASCENDING), ("no", ASCENDING)])
        await self.db.chunks.create_index([("body_hash", ASCENDING)])
        await self.db.documents.create_index([("content_hash", ASCENDING)])
        await self.db.documents.create_index([("path", ASCENDING)])
        await self.db.sections.create_index([("doc_id", ASCENDING), ("section_id", ASCENDING)])

        # 3) 검색 인덱스 — 없는 것만 만든다
        await self._ensure_search_indexes(embed_dim=embed_dim)
        if wait:
            await self.wait_search_ready()

    #------------------------------------------------------------------
    # 검색 인덱스 2개(벡터 · 한국어 전문)가 없으면 만들기
    # -in : embed_dim = 1024
    # -out: 없음
    #------------------------------------------------------------------
    async def _ensure_search_indexes(self, embed_dim:int):
        # 지금 있는 검색 인덱스 이름
        existing_names:list = []
        cursor = await self.db.chunks.list_search_indexes()
        async for index_info in cursor:
            existing_names.append(index_info["name"])

        models:list = []

        # 벡터 인덱스 — 1024차원 cosine, ACL · 문서 · 형식으로 거를 수 있게 (4.3.3)
        if self.vector_index not in existing_names:
            vector_definition = {
                "fields": [
                    {"type": "vector", "path": "embedding", "numDimensions": embed_dim, "similarity": "cosine"},
                    {"type": "filter", "path": "acl_groups"},
                    {"type": "filter", "path": "doc_id"},
                    {"type": "filter", "path": "format"},
                ]
            }
            models.append(SearchIndexModel(definition=vector_definition, name=self.vector_index, type="vectorSearch"))

        # 전문 인덱스 — lucene.korean (Nori 형태소). ACL · 문서는 token 으로 거른다
        if self.text_index not in existing_names:
            text_definition = {
                "mappings": {
                    "dynamic": False,
                    "fields": {
                        "text": {"type": "string", "analyzer": self.text_analyzer},
                        "doc_title": {"type": "string", "analyzer": self.text_analyzer},
                        "acl_groups": {"type": "token"},
                        "doc_id": {"type": "token"},
                    },
                }
            }
            models.append(SearchIndexModel(definition=text_definition, name=self.text_index, type="search"))

        if len(models) > 0:
            await self.db.chunks.create_search_indexes(models)
            print(f'*검색 인덱스 만듦:{[model.document["name"] for model in models]}')

    #------------------------------------------------------------------
    # 검색 인덱스 2개가 질의 가능(queryable)해질 때까지 기다림
    # -out: 없음 (시간 넘기면 PortError)
    #------------------------------------------------------------------
    async def wait_search_ready(self):
        names = [self.vector_index, self.text_index]
        start_time = time.time()

        while time.time() - start_time < INDEX_WAIT_SEC:
            # 이름 → 질의 가능 여부
            ready_by_name:dict = {}
            cursor = await self.db.chunks.list_search_indexes()
            async for index_info in cursor:
                ready_by_name[index_info["name"]] = index_info.get("queryable", False)

            # 모두 준비됐는지
            all_ready = True
            for name in names:
                if ready_by_name.get(name) is not True:
                    all_ready = False

            if all_ready:
                return
            await asyncio.sleep(2)

        raise PortError("mongo", f'검색 인덱스 준비 시간 초과: {names}')

    #==================================================================
    # 2부. IndexStore 포트
    #==================================================================

    #------------------------------------------------------------------
    # 색인된 문서 목록 (증분 색인 비교용)
    # -out: docs:dict = {doc_id: {"path", "content_hash", "status", "chunk_version", "blocks_version", "chunk_options_hash"}}
    #------------------------------------------------------------------
    async def list_documents(self)->dict:
        docs:dict = {}
        projection = {"path": 1, "content_hash": 1, "status": 1, "chunk_version": 1,
                      "blocks_version": 1, "chunk_options_hash": 1, "embed_model": 1}
        cursor = self.db.documents.find({}, projection)
        async for row in cursor:
            docs[row["_id"]] = row
        return docs

    #------------------------------------------------------------------
    # 임베딩 캐시 조회
    # -in : keys = ['bge-m3-ko:ea50b474b940ba6c', …]
    # -out: found:dict = {key: vector} (있는 것만)
    #------------------------------------------------------------------
    async def get_cached_embeddings(self, keys:list)->dict:
        found:dict = {}
        unique_keys = list(dict.fromkeys(keys))     # 같은 키가 여러 번 있으면 한 번만 (순서 유지)

        # 너무 긴 $in 을 피하려고 나눠서 읽는다
        for start in range(0, len(unique_keys), CACHE_READ_BATCH):
            part_keys = unique_keys[start:start + CACHE_READ_BATCH]
            cursor = self.db.embedding_cache.find({"_id": {"$in": part_keys}}, {"embedding": 1})
            async for row in cursor:
                found[row["_id"]] = row["embedding"]

        return found

    #------------------------------------------------------------------
    # 임베딩 캐시 저장 (이미 있으면 그대로 둠)
    # -in : items = {key: vector}
    #------------------------------------------------------------------
    async def put_cached_embeddings(self, items:dict):
        if len(items) == 0:
            return

        now = datetime.now(timezone.utc)
        rows:list = []
        for key, vector in items.items():
            rows.append({"_id": key, "embedding": vector, "created_at": now})

        try:
            # ordered=False : 중복 키(_id) 오류가 나도 나머지는 계속 넣는다
            await self.db.embedding_cache.insert_many(rows, ordered=False)
        except Exception as e:
            # 중복 키(11000)만 난 것이면 정상 — 다른 문서가 같은 청크를 먼저 넣은 것
            details = getattr(e, "details", None) or {}
            write_errors = details.get("writeErrors", [])
            only_duplicates = len(write_errors) > 0
            for write_error in write_errors:
                if write_error.get("code") != 11000:
                    only_duplicates = False
            if not only_duplicates:
                raise PortError("mongo", f'임베딩 캐시 저장 실패: {e}')

    #------------------------------------------------------------------
    # 문서 하나를 통째로 바꾸기 (트랜잭션)
    # -in : document = documents 행 (_id = doc_id)
    # -in : chunks = chunks 행 목록
    # -in : sections = sections 행 목록
    # => 1) 이전 판 chunks · sections 삭제 2) 새 판 넣기 3) documents 바꾸기 — 셋이 한 번에 보이거나 안 보이거나
    #------------------------------------------------------------------
    async def replace_document(self, document:dict, chunks:list, sections:list):
        doc_id = document["_id"]
        assert doc_id, f'doc_id is empty'

        try:
            async with self.client.start_session() as session:
                async with await session.start_transaction():
                    # 1) 이전 판 지우기
                    await self.db.chunks.delete_many({"doc_id": doc_id}, session=session)
                    await self.db.sections.delete_many({"doc_id": doc_id}, session=session)

                    # 2) 새 판 넣기
                    if len(chunks) > 0:
                        await self.db.chunks.insert_many(chunks, session=session)
                    if len(sections) > 0:
                        await self.db.sections.insert_many(sections, session=session)

                    # 3) 문서 행 바꾸기 (없으면 새로)
                    await self.db.documents.replace_one({"_id": doc_id}, document, upsert=True, session=session)
        except Exception as e:
            raise PortError("mongo", f'문서 교체 실패({doc_id}): {e}')

    #------------------------------------------------------------------
    # 문서 상태만 기록 (파싱 실패 등) => 이전 판 청크는 그대로 둔다 (검색이 계속 되게)
    # -in : doc_id = 'd_…', fields = {"status":"failed", "error":"…"}
    #------------------------------------------------------------------
    async def mark_document(self, doc_id:str, fields:dict):
        assert doc_id, f'doc_id is empty'
        await self.db.documents.update_one({"_id": doc_id}, {"$set": fields}, upsert=True)

    #------------------------------------------------------------------
    # 문서 지우기 (폴더에서 사라진 문서) — 트랜잭션
    # -in : doc_id = 'd_…'
    #------------------------------------------------------------------
    async def remove_document(self, doc_id:str):
        assert doc_id, f'doc_id is empty'

        async with self.client.start_session() as session:
            async with await session.start_transaction():
                await self.db.chunks.delete_many({"doc_id": doc_id}, session=session)
                await self.db.sections.delete_many({"doc_id": doc_id}, session=session)
                await self.db.documents.delete_one({"_id": doc_id}, session=session)

    #------------------------------------------------------------------
    # 개수 세기 (확인용)
    # -out: counts:dict = {"documents":27, "chunks":…, "sections":…, "embedding_cache":…}
    #------------------------------------------------------------------
    async def counts(self)->dict:
        counts:dict = {}
        for name in ["documents", "chunks", "sections", "embedding_cache"]:
            counts[name] = await self.db[name].count_documents({})
        return counts

    #------------------------------------------------------------------
    # 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.client.close()
