#----------------------------------------------------------------------
# MongoDB 그래프 저장소 — GraphWriteStore · GraphStore 포트 구현 (온톨로지통합 설계서 3장 · 4.1)
# - 컬렉션 : kg_entities (엔티티, _id = 엔티티 id) · kg_relations (관계) · kg_doc_state (문서별 구축 상태)
# - 문서 하나의 그래프는 트랜잭션으로 통째로 바꾼다 (색인 MongoIndexStore.replace_document 와 같은 방식)
#   => 엔티티는 여러 문서가 함께 쓰므로 지우지 않고 doc_ids 에서 이 문서만 뺀 뒤, 새 엔티티를 합쳐 넣는다
# - 구축 입력(절 · 청크)도 같은 DB 에서 읽는다 (load_doc_sections)
# - 설치 : pip install pymongo   (4.13+ 의 AsyncMongoClient)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# store = MongoGraphStore(uri="mongodb://127.0.0.1:27017/?directConnection=true", db="agentic_rag_onto")
# await store.ensure_schema()
# await store.replace_doc_graph(doc_id, entities, relations, state)
# await store.aclose()
#--------------------------------------------------------------------------------
import re
from datetime import datetime, timezone

from pymongo import AsyncMongoClient, ASCENDING   # pip install pymongo

from arag_core.errors import PortError

__all__ = ["MongoGraphStore"]


#######################################################################################################
# MongoDB 그래프 저장소
#######################################################################################################
class MongoGraphStore:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : uri, db = 'agentic_rag_onto'
    # -option : entities = 엔티티 컬렉션 이름 (default='kg_entities')
    # -option : relations = 관계 컬렉션 이름 (default='kg_relations')
    #------------------------------------------------------------------
    def __init__(self, uri:str, db:str, entities:str="kg_entities", relations:str="kg_relations"):
        assert uri, f'uri is empty'
        assert db, f'db is empty'
        self.client = AsyncMongoClient(uri, tz_aware=True)
        self.db = self.client[db]
        self.entities_name = entities
        self.relations_name = relations
        self.entities_col = self.db[entities]           # 엔티티
        self.relations_col = self.db[relations]         # 관계
        self.state_col = self.db["kg_doc_state"]        # 문서별 구축 상태

    #==================================================================
    # 1부. 준비
    #==================================================================

    #------------------------------------------------------------------
    # 컬렉션 · 일반 인덱스 (설계서 3장) — 검색 인덱스(엔티티 연결용)는 2단계에서
    #------------------------------------------------------------------
    async def ensure_schema(self):
        existing_names = await self.db.list_collection_names()
        for name in [self.entities_name, self.relations_name, "kg_doc_state"]:
            if name not in existing_names:
                await self.db.create_collection(name)
        await self.relations_col.create_index([("s", ASCENDING), ("p", ASCENDING)])
        await self.relations_col.create_index([("o", ASCENDING), ("p", ASCENDING)])
        await self.relations_col.create_index([("doc_id", ASCENDING)])
        await self.relations_col.create_index([("chunk_id", ASCENDING)])
        await self.relations_col.create_index([("source", ASCENDING)])
        await self.entities_col.create_index([("type", ASCENDING)])
        await self.entities_col.create_index([("doc_ids", ASCENDING)])

    #==================================================================
    # 2부. 구축 입력 — 색인 컬렉션(documents · sections · chunks) 읽기
    #==================================================================

    #------------------------------------------------------------------
    # 구축 대상 문서 목록
    # -in : roots = ['dataset/doc', 'dataset/doc2'], formats = ['doc', 'docx']
    # -out: docs:list = [{"_id", "path", "title", "format", "content_hash"}, …] (path 순)
    #------------------------------------------------------------------
    async def list_source_documents(self, roots:list, formats:list)->list:
        docs:list = []
        cursor = self.db.documents.find({"status": "ok"}, {"path": 1, "title": 1, "format": 1, "content_hash": 1})
        async for doc in cursor:
            path = doc.get("path", "")
            in_root = False
            for root in roots:
                if path.startswith(root.rstrip("/") + "/"):
                    in_root = True
            if in_root and doc.get("format") in formats:
                docs.append(doc)
        docs.sort(key=lambda doc: doc["path"])
        return docs

    #------------------------------------------------------------------
    # 문서 하나의 절 · 청크 (Extract 입력 모양)
    # -in : doc_id
    # -out: sections:list = [{"section_id", "path", "text", "tokens", "chunks": [{"chunk_id","text"}]}, …] (절 순)
    #------------------------------------------------------------------
    async def load_doc_sections(self, doc_id:str)->list:
        assert doc_id, f'doc_id is empty'
        # 1) 청크 — 절마다 모으기
        chunks_by_section:dict = {}
        cursor = self.db.chunks.find({"doc_id": doc_id}, {"_id": 1, "section_id": 1, "no": 1, "text": 1}).sort("no", ASCENDING)
        async for chunk in cursor:
            section_key = chunk.get("section_id")
            if section_key not in chunks_by_section:
                chunks_by_section[section_key] = []
            chunks_by_section[section_key].append({"chunk_id": chunk["_id"], "text": chunk.get("text", "")})

        # 2) 절
        sections:list = []
        cursor = self.db.sections.find({"doc_id": doc_id}).sort("section_id", ASCENDING)
        async for section in cursor:
            section_id = section.get("section_id")
            sections.append({"section_id": section_id, "path": list(section.get("path") or []),
                             "text": section.get("text", ""), "tokens": int(section.get("tokens") or 0),
                             "chunks": chunks_by_section.pop(section_id, [])})

        # 3) 절이 없는 청크 (평문 폴백) — 청크마다 절 하나로
        for chunk_list in chunks_by_section.values():
            for chunk in chunk_list:
                sections.append({"section_id": None, "path": [], "text": chunk["text"], "tokens": 0, "chunks": [chunk]})
        return sections

    #==================================================================
    # 3부. GraphWriteStore 포트
    #==================================================================

    #------------------------------------------------------------------
    # 문서별 구축 상태
    # -out: states:dict = {doc_id: {"doc_hash", "extract_version", "status", …}}
    #------------------------------------------------------------------
    async def doc_states(self)->dict:
        states:dict = {}
        async for row in self.state_col.find({}):
            states[row["_id"]] = row
        return states

    #------------------------------------------------------------------
    # 문서 하나의 그래프를 통째로 바꾸기 (트랜잭션)
    # -in : doc_id, entities = KgEntity dict 목록 (id 칸), relations = KgRelation dict 목록, state = 상태 칸
    # => 1) 이 문서의 관계 삭제 2) 엔티티 doc_ids 에서 이 문서 빼기 3) 새 엔티티 upsert(별칭 · 문서 합침)
    #    4) 새 관계 넣기 5) 상태 기록  — 고아 엔티티 정리는 prune_orphans 로 따로
    #------------------------------------------------------------------
    async def replace_doc_graph(self, doc_id:str, entities:list, relations:list, state:dict):
        assert doc_id, f'doc_id is empty'
        now = datetime.now(timezone.utc)
        try:
            async with self.client.start_session() as session:
                async with await session.start_transaction():
                    # 1) 이 문서에서 나온 관계 삭제
                    await self.relations_col.delete_many({"doc_id": doc_id, "source": {"$ne": "derived"}}, session=session)
                    # 2) 엔티티에서 이 문서 빼기
                    await self.entities_col.update_many({"doc_ids": doc_id}, {"$pull": {"doc_ids": doc_id}}, session=session)
                    # 3) 새 엔티티 — 없으면 만들고, 있으면 별칭 · 문서를 더한다 (이름 · 타입 · 속성은 처음 것을 지킴)
                    for entity in entities:
                        await self.entities_col.update_one(
                            {"_id": entity["id"]},
                            {"$setOnInsert": {"type": entity["type"], "name": entity["name"], "props": entity.get("props", {}),
                                              "created_at": now},
                             "$addToSet": {"aliases": {"$each": entity.get("aliases", [])},
                                           "doc_ids": {"$each": entity.get("doc_ids", [doc_id])}},
                             "$set": {"updated_at": now}},
                            upsert=True, session=session)
                    # 4) 새 관계
                    if len(relations) > 0:
                        rows:list = []
                        for relation in relations:
                            row = dict(relation)
                            row.pop("schema", None)
                            row["updated_at"] = now
                            rows.append(row)
                        await self.relations_col.insert_many(rows, session=session)
                    # 5) 상태
                    state_row = dict(state)
                    state_row["updated_at"] = now
                    await self.state_col.replace_one({"_id": doc_id}, state_row, upsert=True, session=session)
        except Exception as e:
            raise PortError("mongo", f'그래프 교체 실패({doc_id}): {e}')

    #------------------------------------------------------------------
    # 이 문서의 기존 엔티티 속성 덮어쓰기 (같은 문서를 다시 추출했을 때 — upsert 는 처음 속성을 지키므로)
    # -in : entities = 이번에 추출한 엔티티 목록 (이 문서만 가진 엔티티의 속성 · 이름을 새 값으로)
    #------------------------------------------------------------------
    async def refresh_doc_only_entities(self, doc_id:str, entities:list):
        for entity in entities:
            await self.entities_col.update_one({"_id": entity["id"], "doc_ids": [doc_id]},
                                               {"$set": {"name": entity["name"], "props": entity.get("props", {})}})

    #------------------------------------------------------------------
    # 후처리 관계 다시 쓰기 (source="derived" 전부 지우고 새로)
    #------------------------------------------------------------------
    async def replace_derived(self, relations:list):
        now = datetime.now(timezone.utc)
        await self.relations_col.delete_many({"source": "derived"})
        if len(relations) == 0:
            return
        rows:list = []
        for relation in relations:
            row = dict(relation)
            row.pop("schema", None)
            row["source"] = "derived"
            row["updated_at"] = now
            rows.append(row)
        await self.relations_col.insert_many(rows)

    #------------------------------------------------------------------
    # 엔티티 속성 일부 바꾸기
    # -in : entity_id, props = {"valid_to": "2025-03-31"} — None 값은 그 속성을 지운다
    #------------------------------------------------------------------
    async def set_entity_props(self, entity_id:str, props:dict):
        set_fields:dict = {}
        unset_fields:dict = {}
        for prop_name, prop_value in props.items():
            if prop_value is None:
                unset_fields[f'props.{prop_name}'] = ""
            else:
                set_fields[f'props.{prop_name}'] = prop_value
        update:dict = {}
        if set_fields:
            update["$set"] = set_fields
        if unset_fields:
            update["$unset"] = unset_fields
        if update:
            await self.entities_col.update_one({"_id": entity_id}, update)

    #------------------------------------------------------------------
    # 두 엔티티 합치기 => drop 을 가리키는 관계를 keep 으로, 별칭 · 문서 합치기, drop 지우기
    #------------------------------------------------------------------
    async def merge_entities(self, keep_id:str, drop_id:str):
        assert keep_id and drop_id and keep_id != drop_id, f'merge ids are wrong'
        drop = await self.entities_col.find_one({"_id": drop_id})
        if drop is None:
            return
        await self.relations_col.update_many({"s": drop_id}, {"$set": {"s": keep_id}})
        await self.relations_col.update_many({"o": drop_id}, {"$set": {"o": keep_id}})
        merged_aliases = list(drop.get("aliases") or []) + [drop.get("name", "")]
        await self.entities_col.update_one({"_id": keep_id},
                                           {"$addToSet": {"aliases": {"$each": merged_aliases},
                                                          "doc_ids": {"$each": list(drop.get("doc_ids") or [])}}})
        await self.entities_col.delete_one({"_id": drop_id})

    #------------------------------------------------------------------
    # 어느 문서에도 속하지 않는 엔티티 지우기 (그 엔티티를 가리키는 derived 관계도)
    # -out: removed:int
    #------------------------------------------------------------------
    async def prune_orphans(self)->int:
        orphan_ids:list = []
        async for row in self.entities_col.find({"doc_ids": {"$size": 0}}, {"_id": 1}):
            orphan_ids.append(row["_id"])
        if len(orphan_ids) == 0:
            return 0
        await self.relations_col.delete_many({"$or": [{"s": {"$in": orphan_ids}}, {"o": {"$in": orphan_ids}}]})
        result = await self.entities_col.delete_many({"_id": {"$in": orphan_ids}})
        return result.deleted_count

    #------------------------------------------------------------------
    # 사라진 문서의 그래프 지우기 (색인에서 빠진 문서)
    #------------------------------------------------------------------
    async def remove_doc_graph(self, doc_id:str):
        await self.relations_col.delete_many({"doc_id": doc_id, "source": {"$ne": "derived"}})
        await self.entities_col.update_many({"doc_ids": doc_id}, {"$pull": {"doc_ids": doc_id}})
        await self.state_col.delete_one({"_id": doc_id})

    #==================================================================
    # 4부. GraphStore 포트 (읽기) + 구축 · 검수용 읽기
    #==================================================================

    #------------------------------------------------------------------
    # 엔티티 읽기
    # -in : entity_ids
    # -out: entities:list (있는 것만, id 칸을 더해서)
    #------------------------------------------------------------------
    async def entities(self, entity_ids:list)->list:
        rows:list = []
        async for row in self.entities_col.find({"_id": {"$in": list(entity_ids)}}, {"embedding": 0}):
            row["id"] = row["_id"]
            rows.append(row)
        return rows

    #------------------------------------------------------------------
    # 이웃 관계 (1홉)
    # -in : entity_ids, predicates = None 이면 모두, direction = 'out' | 'in' | 'both'
    # -out: relations:list
    #------------------------------------------------------------------
    async def neighbors(self, entity_ids:list, *, predicates:list|None=None, direction:str="both", limit:int=200)->list:
        assert direction in ["out", "in", "both"], f'direction is wrong'
        id_list = list(entity_ids)
        conditions:list = []
        if direction in ["out", "both"]:
            conditions.append({"s": {"$in": id_list}})
        if direction in ["in", "both"]:
            conditions.append({"o": {"$in": id_list}})
        query:dict = {"$or": conditions}
        if predicates:
            query["p"] = {"$in": list(predicates)}
        rows:list = []
        async for row in self.relations_col.find(query, {"_id": 0}).limit(limit):
            rows.append(row)
        return rows

    #------------------------------------------------------------------
    # [bong][2026-12-02] 검색된 청크에서 추출된 관계 (그래프 입구 ② — 온톨로지통합 설계서 6.2)
    # -in : chunk_ids = ['d_…:6', …]
    # -out: relations:list = [관계 dict, …]
    #------------------------------------------------------------------
    async def relations_by_chunks(self, chunk_ids:list, *, limit:int=200)->list:
        rows:list = []
        if len(chunk_ids) == 0:
            return rows
        async for row in self.relations_col.find({"chunk_id": {"$in": list(chunk_ids)}}, {"_id": 0}).limit(limit):
            rows.append(row)
        return rows

    #------------------------------------------------------------------
    # [bong][2026-12-02] 질문 글에 이름 · 별칭이 나오는 엔티티 (그래프 입구 ① — 설계서 6.2)
    # => 엔티티가 수백 개라 이름 목록을 한 번 읽어 메모리에 두고, 질문(공백 · 기호 뺀 글) 안에 들어 있는지 본다
    #    (설계서의 전문 검색 + 벡터 RRF 대신 — 규정 16개 규모에서는 이름 포함으로 충분하고 검색 인덱스가 필요 없다)
    # -in : text = '배우자 출산하면 휴가 며칠이야?', types = ['Event', …] (None 이면 모두)
    # -option : limit = 돌려줄 수 (default=10), min_chars = 이보다 짧은 이름은 무시 (default=2)
    # -out: entities:list = [엔티티 dict, …] — 긴 이름 먼저 (구체적인 것 우선)
    #------------------------------------------------------------------
    async def find_entities_in_text(self, text:str, *, types:list|None=None, limit:int=10, min_chars:int=2)->list:
        # 1) 이름 목록 캐시 (처음 한 번)
        if getattr(self, "_name_index", None) is None:
            name_index:list = []
            async for row in self.entities_col.find({}, {"embedding": 0}):
                names = [row.get("name", "")] + list(row.get("aliases") or [])
                for name in names:
                    normalized = re.sub(r"[\s\(\)\[\]·,./\-_:'\"]", "", str(name or ""))
                    if len(normalized) >= min_chars:
                        name_index.append((normalized, row["_id"], row.get("type", "")))
            self._name_index = name_index

        # 2) 질문 안에 이름이 있는 엔티티
        normalized_text = re.sub(r"[\s\(\)\[\]·,./\-_:'\"]", "", text or "")
        matched:dict = {}                               # 엔티티 id → 맞은 이름 길이 (가장 긴 것)
        for normalized_name, entity_id, type_name in self._name_index:
            if types is not None and type_name not in types:
                continue
            if normalized_name in normalized_text:
                if len(normalized_name) > matched.get(entity_id, 0):
                    matched[entity_id] = len(normalized_name)

        # 3) 긴 이름 먼저
        ordered_ids = sorted(matched.keys(), key=lambda entity_id: -matched[entity_id])[:limit]
        return await self.entities(ordered_ids)

    #------------------------------------------------------------------
    # 엔티티 전부 (구축 후처리 · 내보내기) — 임베딩 칸은 빼고
    # -option : types = ['Regulation'] 처럼 타입 제한, with_embedding = True 면 임베딩 칸도
    #------------------------------------------------------------------
    async def all_entities(self, types:list|None=None, with_embedding:bool=False)->list:
        query:dict = {}
        if types:
            query["type"] = {"$in": list(types)}
        projection = None if with_embedding else {"embedding": 0}
        rows:list = []
        async for row in self.entities_col.find(query, projection):
            row["id"] = row["_id"]
            rows.append(row)
        return rows

    #------------------------------------------------------------------
    # 관계 전부 (구축 후처리 · 내보내기)
    # -option : predicates = 관계 이름 제한
    #------------------------------------------------------------------
    async def all_relations(self, predicates:list|None=None)->list:
        query:dict = {}
        if predicates:
            query["p"] = {"$in": list(predicates)}
        rows:list = []
        async for row in self.relations_col.find(query, {"_id": 0}):
            rows.append(row)
        return rows

    #------------------------------------------------------------------
    # 엔티티 임베딩 저장 (5.3-3 병합 후보 찾기용, 2단계 엔티티 연결에도 씀)
    # -in : vectors = {entity_id: [float × dim]}
    #------------------------------------------------------------------
    async def set_embeddings(self, vectors:dict):
        for entity_id, vector in vectors.items():
            await self.entities_col.update_one({"_id": entity_id}, {"$set": {"embedding": vector}})

    #------------------------------------------------------------------
    # 개수 (상태 보기)
    # -out: counts:dict = {"entities": …, "relations": …, "docs": …, "by_type": {…}, "by_predicate": {…}}
    #------------------------------------------------------------------
    async def counts(self)->dict:
        counts:dict = {"entities": await self.entities_col.count_documents({}),
                       "relations": await self.relations_col.count_documents({}),
                       "docs": await self.state_col.count_documents({}),
                       "by_type": {}, "by_predicate": {}}
        cursor = await self.entities_col.aggregate([{"$group": {"_id": "$type", "n": {"$sum": 1}}}])
        async for row in cursor:
            counts["by_type"][row["_id"]] = row["n"]
        cursor = await self.relations_col.aggregate([{"$group": {"_id": "$p", "n": {"$sum": 1}}}])
        async for row in cursor:
            counts["by_predicate"][row["_id"]] = row["n"]
        return counts

    #------------------------------------------------------------------
    # 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.client.close()
