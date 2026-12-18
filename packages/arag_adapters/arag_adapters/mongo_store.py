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
from arag_core.textutil import strip_prefix_line   # [bong][2026-12-18] AR-004 청크 접두 줄 '[문서 > 절]' 떼기


__all__ = ["MongoIndexStore"]   # from arag_adapters import * 로 내보낼 이름
#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
INDEX_WAIT_SEC = 300        # 검색 인덱스가 질의 가능해질 때까지 최대 대기(초)
CACHE_READ_BATCH = 500      # 임베딩 캐시를 한 번에 몇 개씩 읽을지 ($in 이 너무 길어지지 않게)
# [bong][2026-12-16] AR-003 판 필터 — 검색 인덱스에 filter 로 올릴 판 필드, 문서 · 청크에 저장하는 판 필드
VERSION_FILTER_FIELDS = ["valid_from", "valid_to"]
VERSION_META_FIELDS = ["version_group", "valid_from", "valid_to", "superseded_by"]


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

        vector_definition = self.vector_definition(embed_dim=embed_dim)
        text_definition = self.text_definition()

        # 벡터 인덱스 — 1024차원 cosine, ACL · 문서 · 형식으로 거를 수 있게 (4.3.3)
        if self.vector_index not in existing_names:
            models.append(SearchIndexModel(definition=vector_definition, name=self.vector_index, type="vectorSearch"))

        # 전문 인덱스 — lucene.korean (Nori 형태소). ACL · 문서는 token 으로 거른다
        if self.text_index not in existing_names:
            models.append(SearchIndexModel(definition=text_definition, name=self.text_index, type="search"))

        if len(models) > 0:
            await self.db.chunks.create_search_indexes(models)
            print(f'*검색 인덱스 만듦:{[model.document["name"] for model in models]}')

        #==============================================================
        # [bong][2026-12-16] AR-003 이미 있는 인덱스에 판 필드(valid_from · valid_to)가 없으면 정의만 바꾼다
        #   => 색인 데이터는 그대로, mongot 가 인덱스를 다시 만든다 (그동안은 옛 인덱스로 검색됨)
        #==============================================================
        if self.vector_index in existing_names or self.text_index in existing_names:
            await self.ensure_version_filter_fields(embed_dim=embed_dim)
        #==============================================================

    #------------------------------------------------------------------
    # [bong][2026-12-16] 벡터 인덱스 정의 (AR-003 판 필드 valid_from · valid_to 를 filter 로 추가)
    # -in : embed_dim = 1024
    # -out: definition:dict
    #------------------------------------------------------------------
    def vector_definition(self, embed_dim:int)->dict:
        fields:list = [
            {"type": "vector", "path": "embedding", "numDimensions": embed_dim, "similarity": "cosine"},
            {"type": "filter", "path": "acl_groups"},
            {"type": "filter", "path": "doc_id"},
            {"type": "filter", "path": "format"},
        ]
        for field_name in VERSION_FILTER_FIELDS:
            fields.append({"type": "filter", "path": field_name})     # 판 필터 ($vectorSearch filter 에서 범위 · null 비교)
        return {"fields": fields}

    #------------------------------------------------------------------
    # [bong][2026-12-16] 전문 인덱스 정의 (AR-003 판 필드를 token 으로 — range · equals(null) 로 거름)
    # -out: definition:dict
    #------------------------------------------------------------------
    def text_definition(self)->dict:
        fields:dict = {
            "text": {"type": "string", "analyzer": self.text_analyzer},
            "doc_title": {"type": "string", "analyzer": self.text_analyzer},
            "acl_groups": {"type": "token"},
            "doc_id": {"type": "token"},
        }
        for field_name in VERSION_FILTER_FIELDS:
            fields[field_name] = {"type": "token"}                   # 'YYYY-MM-DD' 글자라 사전순 = 날짜순
        return {"mappings": {"dynamic": False, "fields": fields}}

    #------------------------------------------------------------------
    # [bong][2026-12-16] 이미 있는 검색 인덱스에 판 필드가 없으면 정의를 바꾸기 (AR-003)
    # -in : embed_dim = 1024
    # -out: changed:list = 정의를 바꾼 인덱스 이름
    #------------------------------------------------------------------
    async def ensure_version_filter_fields(self, embed_dim:int)->list:
        changed:list = []
        cursor = await self.db.chunks.list_search_indexes()
        async for index_info in cursor:
            index_name = index_info["name"]
            definition = index_info.get("latestDefinition") or {}
            #-------------------------------------------------------------------
            if index_name == self.vector_index:
                filter_paths:list = []
                for field in definition.get("fields", []):
                    if field.get("type") == "filter":
                        filter_paths.append(field.get("path"))
                has_all = True
                for field_name in VERSION_FILTER_FIELDS:
                    if field_name not in filter_paths:
                        has_all = False
                if not has_all:
                    await self.db.chunks.update_search_index(index_name, self.vector_definition(embed_dim=embed_dim))
                    changed.append(index_name)
            #-------------------------------------------------------------------
            elif index_name == self.text_index:
                mapped_fields = (definition.get("mappings") or {}).get("fields") or {}
                has_all = True
                for field_name in VERSION_FILTER_FIELDS:
                    if field_name not in mapped_fields:
                        has_all = False
                if not has_all:
                    await self.db.chunks.update_search_index(index_name, self.text_definition())
                    changed.append(index_name)
        if len(changed) > 0:
            print(f'*검색 인덱스에 판 필드 추가(다시 만드는 중):{changed}')
        return changed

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
                # [bong][2026-12-16] AR-003 정의를 바꾸면 다시 만드는 동안 queryable 은 True(옛 인덱스)지만 status 가 READY 가 아니다
                #   => 새 정의(판 필드)로 검색하려면 READY 까지 기다려야 한다 (status 가 없으면 queryable 만 봄)
                is_queryable = index_info.get("queryable", False) is True
                is_status_ready = index_info.get("status", "READY") == "READY"
                ready_by_name[index_info["name"]] = is_queryable and is_status_ready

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

    #==================================================================
    # [bong][2026-12-16] AR-003 판 메타 — 문서 · 청크의 version_group · valid_from · valid_to · superseded_by
    #==================================================================

    #------------------------------------------------------------------
    # 판 계산에 쓸 문서 목록 (모든 문서 — 다시 파싱하다 실패한 문서도 이전 판 청크가 검색되므로 넣는다)
    # -out: docs:list = [{"_id", "title", "path", "status", "counts", "version_group", "valid_from", "valid_to", "superseded_by"}, …]
    #------------------------------------------------------------------
    async def list_version_docs(self)->list:
        projection:dict = {"title": 1, "path": 1, "status": 1, "counts": 1}
        projection["revision_summary"] = 1          # [bong][2026-12-18] AR-004 개정 요지 (없으면 키 없음)
        for field_name in VERSION_META_FIELDS:
            projection[field_name] = 1
        cursor = self.db.documents.find({}, projection)
        return await cursor.to_list()

    #------------------------------------------------------------------
    # 판 필터를 켜도 되는지 => 검색 인덱스 두 개에 판 필드가 있고, 판 필드가 빠진 청크가 없어야 한다
    #   => 하나라도 빠지면 $vectorSearch 가 오류를 내거나(인덱스) 청크가 몽땅 빠진다(필드 없음)
    # -out: (ready:bool, reason:str) = (True, '') | (False, '판 필드 없는 청크 2443개 …')
    #------------------------------------------------------------------
    async def version_filter_ready(self)->tuple:
        # 1) 검색 인덱스 정의에 판 필드가 있는지
        vector_ok = False
        text_ok = False
        cursor = await self.db.chunks.list_search_indexes()
        async for index_info in cursor:
            definition = index_info.get("latestDefinition") or {}
            # 다시 만드는 중(READY 아님)이면 지금 쓰이는 것은 옛 정의 → 아직 준비 안 됨
            if index_info.get("status", "READY") != "READY":
                continue
            #-------------------------------------------------------------------
            if index_info["name"] == self.vector_index:
                filter_paths:list = []
                for field in definition.get("fields", []):
                    if field.get("type") == "filter":
                        filter_paths.append(field.get("path"))
                vector_ok = True
                for field_name in VERSION_FILTER_FIELDS:
                    if field_name not in filter_paths:
                        vector_ok = False
            #-------------------------------------------------------------------
            elif index_info["name"] == self.text_index:
                mapped_fields = (definition.get("mappings") or {}).get("fields") or {}
                text_ok = True
                for field_name in VERSION_FILTER_FIELDS:
                    if field_name not in mapped_fields:
                        text_ok = False
        if not vector_ok or not text_ok:
            return False, f'검색 인덱스에 판 필드 없음 (벡터 {vector_ok} · 전문 {text_ok})'

        # 2) 판 필드가 빠진 청크
        missing_chunks = await self.db.chunks.count_documents({"valid_from": {"$exists": False}})
        if missing_chunks > 0:
            return False, f'판 필드 없는 청크 {missing_chunks}개'
        return True, ""

    #------------------------------------------------------------------
    # 판 메타 쓰기 => 문서마다 값이 바뀌었거나 청크에 필드가 없으면 documents · chunks 를 함께 바꾼다
    #   => 청크에 필드가 아예 없으면 검색 필터({valid_from: null})에 안 잡혀 빠지므로, 판 묶음 밖 문서도 null 을 꼭 쓴다
    # -in : meta_by_doc = {doc_id: {"version_group", "valid_from", "valid_to", "superseded_by"}}
    # -out: changed:list = 값을 바꾼 doc_id 목록
    #------------------------------------------------------------------
    async def update_version_meta(self, meta_by_doc:dict)->list:
        changed:list = []
        if len(meta_by_doc) == 0:
            return changed

        # 1) 지금 저장된 값
        stored_by_doc:dict = {}
        for row in await self.list_version_docs():
            stored_by_doc[row["_id"]] = row

        # 2) 판 필드가 빠진 청크가 있는 문서 (새로 넣은 청크 · 기능 도입 전 색인)
        docs_missing_fields = set(await self.db.chunks.distinct("doc_id", {"valid_from": {"$exists": False}}))

        # 3) 바뀐 문서만 쓰기
        for doc_id, meta in meta_by_doc.items():
            stored = stored_by_doc.get(doc_id, {})
            is_same = True
            for field_name in VERSION_META_FIELDS:
                if field_name not in stored or stored.get(field_name) != meta.get(field_name):
                    is_same = False
            if is_same and doc_id not in docs_missing_fields:
                continue
            fields:dict = {}
            for field_name in VERSION_META_FIELDS:
                fields[field_name] = meta.get(field_name)            # None 도 그대로 쓴다 (필터 통과용 null)
            await self.db.documents.update_one({"_id": doc_id}, {"$set": fields})
            await self.db.chunks.update_many({"doc_id": doc_id}, {"$set": fields})
            changed.append(doc_id)
        return changed

    #==================================================================
    # [bong][2026-12-18] AR-004 US2 개정 요지 — 문서 본문 읽기 · 요지 저장
    #==================================================================

    #------------------------------------------------------------------
    # 문서 본문 => 청크를 no 순서로 이어 붙임 (청크마다 붙은 접두 줄 '[문서 > 절]' 은 뗀다)
    #   => 조문 나누기(split_articles)가 줄 맨 앞의 '제n조' 를 보므로 접두 줄이 끼면 안 된다
    # -in : doc_id = 'd_3f2a…'
    # -out: text:str = 문서 본문 (청크가 없으면 '')
    #------------------------------------------------------------------
    async def document_text(self, doc_id:str)->str:
        assert doc_id, f'doc_id is empty'
        cursor = self.db.chunks.find({"doc_id": doc_id}, {"no": 1, "text": 1, "doc_title": 1}).sort("no", ASCENDING)
        chunk_rows = await cursor.to_list()
        text_parts:list = []
        for chunk_row in chunk_rows:
            chunk_text = strip_prefix_line(chunk_row.get("text") or "")
            # [bong][2026-12-18] 청크 하나에 절이 여럿이면 중간에도 '[07.동호회규정_11.06.01 > 2. 적용범위]' 줄이 있다
            #   => 문서 제목(판 날짜 포함)이 들어 있어 두 판 비교 때 모든 절이 '변경' 이 되므로 그 문서 제목으로 시작하는 접두 줄은 모두 뗀다
            doc_title = str(chunk_row.get("doc_title") or "")
            kept_lines:list = []
            for line in chunk_text.splitlines():
                stripped = line.strip()
                is_prefix_line = (doc_title != "" and stripped.startswith(f'[{doc_title}')
                                  and stripped.endswith("]"))
                if is_prefix_line:
                    continue
                kept_lines.append(line)
            text_parts.append("\n".join(kept_lines))
        return "\n".join(text_parts)

    #------------------------------------------------------------------
    # 개정 요지 저장 => documents 한 행의 revision_summary 만 바꾼다 (청크 · 검색 인덱스는 그대로 — 다시 색인 불필요)
    # -in : doc_id = 새 판 문서 id
    # -in : summary = arag_extract.revisions.build_revision_summary 의 record
    # -out: changed:bool = 문서가 있어 썼는지
    #------------------------------------------------------------------
    async def set_revision_summary(self, doc_id:str, summary:dict)->bool:
        assert doc_id, f'doc_id is empty'
        assert summary, f'summary is empty'
        result = await self.db.documents.update_one({"_id": doc_id}, {"$set": {"revision_summary": summary}})
        return result.matched_count > 0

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
