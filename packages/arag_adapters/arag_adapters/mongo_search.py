#----------------------------------------------------------------------
# MongoDB 검색 · 청크 저장소 — SearchStore · ChunkStore 포트 구현 (설계서 4.3.4 · 4.2.4)
# - 검색 방식 (mode)
#     hybrid : $rankFusion = $vectorSearch + $search(lucene.korean) 를 RRF 로 합침 (기본, 가중치 설정)
#     vector : $vectorSearch 만
#     text   : $search 만
# - ACL 은 검색 단계에서 거른다 (벡터 filter · 전문 compound.filter) — 권한 없는 청크는 아예 안 나온다
# - [bong][2026-12-16] AR-003 판 필터도 검색 단계에서 (version_date 를 주면) — 기준일에 유효한 판 청크만
#   => 판 묶음 밖 청크(valid_from = null)는 늘 통과. 옛 판이 상위 K 자리를 차지하지 않게 리랭크 전에 거른다
# - 설치 : pip install pymongo
# - 출처 : https://www.mongodb.com/docs/manual/reference/operator/aggregation/rankFusion/
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# search = MongoSearchStore(uri=…, db="agentic_rag", mode="hybrid", weights={"vec":1.0,"txt":1.0})
# hits = await search.search("숙박비 한도", query_vector, ["all"], limit=30)
# chunks = MongoChunkStore(uri=…, db="agentic_rag")
# siblings = await chunks.section_chunks("d_…", 9)
#--------------------------------------------------------------------------------
from pymongo import AsyncMongoClient, ASCENDING   # pip install pymongo

from arag_core.contracts import ChunkRef
from arag_core.errors import PortError

__all__ = ["MongoSearchStore", "MongoChunkStore", "row_to_chunk_ref", "version_vector_filter", "version_text_filter"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# 검색 결과에서 꺼낼 필드 (벡터는 크니까 뺀다)
CHUNK_PROJECTION = {"_id": 1, "doc_id": 1, "doc_title": 1, "no": 1, "section_id": 1, "path": 1,
                    "page_from": 1, "page_to": 1, "tokens": 1, "hash": 1, "body_hash": 1, "text": 1}
SEARCH_MODES = ["hybrid", "vector", "text"]


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-003 판 필터 ($vectorSearch filter 모양) — 기준일 d 에 유효한 판만
#   식 : valid_from 이 null(판 묶음 밖 · 시행일 미상) 이거나, valid_from ≤ d 이고 (valid_to 가 null 이거나 valid_to ≥ d)
#   => 날짜는 'YYYY-MM-DD' 글자라 글자 비교 = 날짜 비교. valid_to 는 그 판의 마지막 유효일(다음 판 시행일 전날)이라 ≥
# -in : version_date = '2026-12-01'
# -out: filter:dict
#----------------------------------------------------------------------
def version_vector_filter(version_date:str)->dict:
    assert version_date, f'version_date is empty'
    still_valid = {"$or": [{"valid_to": None}, {"valid_to": {"$gte": version_date}}]}     # 아직 대체 안 됨
    started = {"valid_from": {"$lte": version_date}}                                    # 이미 시행됨
    return {"$or": [{"valid_from": None}, {"$and": [started, still_valid]}]}


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-003 판 필터 ($search compound.filter 한 항목 모양) — 위 식과 같은 뜻
# -in : version_date = '2026-12-01'
# -out: clause:dict
#----------------------------------------------------------------------
def version_text_filter(version_date:str)->dict:
    assert version_date, f'version_date is empty'
    still_valid = {"compound": {"should": [{"equals": {"path": "valid_to", "value": None}},
                                           {"range": {"path": "valid_to", "gte": version_date}}],
                                "minimumShouldMatch": 1}}
    started_and_valid = {"compound": {"must": [{"range": {"path": "valid_from", "lte": version_date}}, still_valid]}}
    return {"compound": {"should": [{"equals": {"path": "valid_from", "value": None}}, started_and_valid],
                         "minimumShouldMatch": 1}}


#----------------------------------------------------------------------
# MongoDB 청크 행 → ChunkRef 계약
# -in : row = chunks 행 (CHUNK_PROJECTION 필드 + score)
# -option : rank = 순위 (1부터)
# -out: ChunkRef
#----------------------------------------------------------------------
def row_to_chunk_ref(row:dict, rank:int|None=None)->ChunkRef:
    return ChunkRef(
        chunk_id=row["_id"],
        doc_id=row["doc_id"],
        doc_title=row.get("doc_title") or "",
        no=row.get("no") or 0,
        section_id=row.get("section_id"),
        path=row.get("path") or [],
        page_from=row.get("page_from"),
        page_to=row.get("page_to"),
        tokens=row.get("tokens") or 0,
        hash=row.get("hash") or "",
        body_hash=row.get("body_hash") or "",
        text=row.get("text") or "",
        score=row.get("score"),
        rank=rank,
    )


#######################################################################################################
# MongoDB 혼합 검색
#######################################################################################################
class MongoSearchStore:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : uri, db
    # -option : mode = 'hybrid' | 'vector' | 'text' (default='hybrid')
    # -option : weights = RRF 가중치 {"vec":1.0, "txt":1.0} (default=1:1)
    # -option : num_candidates = $vectorSearch HNSW 탐색 폭 (default=300)
    # -option : branch_limit = 혼합 때 갈래(벡터 · 전문)마다 후보 수 (default=30)
    # -option : vector_index · text_index = 인덱스 이름
    #------------------------------------------------------------------
    def __init__(self, uri:str, db:str, mode:str="hybrid", weights:dict|None=None, num_candidates:int=300,
                 branch_limit:int=30, vector_index:str="chunks_vec", text_index:str="chunks_text"):
        assert uri, f'uri is empty'
        assert mode in SEARCH_MODES, f'mode is wrong:{mode}'
        if weights is None:
            weights = {"vec": 1.0, "txt": 1.0}

        self.client = AsyncMongoClient(uri, tz_aware=True)
        self.collection = self.client[db]["chunks"]
        self.mode = mode
        self.weights = weights
        self.num_candidates = num_candidates
        self.branch_limit = branch_limit
        self.vector_index = vector_index
        self.text_index = text_index

    #------------------------------------------------------------------
    # $vectorSearch 단계 하나
    # -in : query_vector, groups, doc_ids, limit
    # -option : version_date = [bong][2026-12-16] 판 필터 기준일 (default=None → 판 필터 없음)
    # -out: stage:dict
    #------------------------------------------------------------------
    def _vector_stage(self, query_vector:list, groups:list, doc_ids:list|None, limit:int,
                      version_date:str|None=None)->dict:
        vector_filter:dict = {"acl_groups": {"$in": groups}}
        conditions:list = [vector_filter]
        if doc_ids:
            conditions.append({"doc_id": {"$in": doc_ids}})
        if version_date:
            conditions.append(version_vector_filter(version_date))       # [bong][2026-12-16] 기준일에 유효한 판만
        if len(conditions) > 1:
            vector_filter = {"$and": conditions}
        return {"$vectorSearch": {"index": self.vector_index, "path": "embedding", "queryVector": query_vector,
                                  "numCandidates": max(self.num_candidates, limit), "limit": limit,
                                  "filter": vector_filter}}

    #------------------------------------------------------------------
    # $search 단계 하나 (한국어 전문 + ACL · 문서 거르기)
    # -in : query_text, groups, doc_ids
    # -option : version_date = [bong][2026-12-16] 판 필터 기준일 (default=None → 판 필터 없음)
    # -out: stage:dict
    #------------------------------------------------------------------
    def _text_stage(self, query_text:str, groups:list, doc_ids:list|None, version_date:str|None=None)->dict:
        filters:list = [{"in": {"path": "acl_groups", "value": groups}}]
        if doc_ids:
            filters.append({"in": {"path": "doc_id", "value": doc_ids}})
        if version_date:
            filters.append(version_text_filter(version_date))           # [bong][2026-12-16] 기준일에 유효한 판만
        return {"$search": {"index": self.text_index,
                            "compound": {"must": [{"text": {"query": query_text, "path": ["text", "doc_title"]}}],
                                         "filter": filters}}}

    #------------------------------------------------------------------
    # 검색
    # -in : query_text = '숙박비 한도', query_vector = [float × 1024], groups = ['all']
    # -option : doc_ids = 문서 좁히기, limit = 결과 수 (default=30)
    # -option : mode = 이번 호출만 방식 바꾸기 (비교 실험용, default=None → 설정값)
    # -option : version_date = [bong][2026-12-16] AR-003 판 필터 기준일 'YYYY-MM-DD' (default=None → 모든 판)
    # -out: hits:list[ChunkRef] (순위 순, score = 방식별 점수)
    #------------------------------------------------------------------
    async def search(self, query_text:str, query_vector:list, groups:list, *, doc_ids:list|None=None,
                     limit:int=30, mode:str|None=None, version_date:str|None=None)->list:
        assert len(groups) > 0, f'groups is empty'
        if mode is None:
            mode = self.mode
        assert mode in SEARCH_MODES, f'mode is wrong:{mode}'

        #-------------------------------------------------------------------
        if mode == "vector":
            pipeline = [self._vector_stage(query_vector, groups, doc_ids, limit, version_date),
                        {"$addFields": {"score": {"$meta": "vectorSearchScore"}}}]
        #-------------------------------------------------------------------
        elif mode == "text":
            pipeline = [self._text_stage(query_text, groups, doc_ids, version_date),
                        {"$limit": limit},
                        {"$addFields": {"score": {"$meta": "searchScore"}}}]
        #-------------------------------------------------------------------
        else:
            # 혼합: 갈래마다 branch_limit 개 → RRF → limit 개
            pipeline = [
                {"$rankFusion": {
                    "input": {"pipelines": {
                        "vec": [self._vector_stage(query_vector, groups, doc_ids, self.branch_limit, version_date)],
                        "txt": [self._text_stage(query_text, groups, doc_ids, version_date), {"$limit": self.branch_limit}],
                    }},
                    "combination": {"weights": self.weights},
                }},
                {"$limit": limit},
                {"$addFields": {"score": {"$meta": "score"}}},
            ]

        projection = dict(CHUNK_PROJECTION)
        projection["score"] = 1
        pipeline.append({"$project": projection})

        try:
            cursor = await self.collection.aggregate(pipeline)
            rows = await cursor.to_list()
        except Exception as e:
            raise PortError("mongo", f'검색 실패({mode}): {e}')

        hits:list = []
        for position, row in enumerate(rows):
            hits.append(row_to_chunk_ref(row=row, rank=position + 1))
        return hits

    #------------------------------------------------------------------
    # 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.client.close()


#######################################################################################################
# MongoDB 청크 저장소 — 부모 넓히기용
#######################################################################################################
class MongoChunkStore:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : uri, db
    #------------------------------------------------------------------
    def __init__(self, uri:str, db:str):
        assert uri, f'uri is empty'
        self.client = AsyncMongoClient(uri, tz_aware=True)
        self.collection = self.client[db]["chunks"]
        self.documents = self.client[db]["documents"]     # [bong][2026-12-01] 문서 카드용

    #------------------------------------------------------------------
    # 같은 절의 청크 모두 (no 순서)
    # -in : doc_id = 'd_…', section_id = 9
    # -out: chunks:list[ChunkRef]
    #------------------------------------------------------------------
    async def section_chunks(self, doc_id:str, section_id:int)->list:
        cursor = self.collection.find({"doc_id": doc_id, "section_id": section_id}, CHUNK_PROJECTION)
        cursor = cursor.sort("no", ASCENDING)
        rows = await cursor.to_list()
        return [row_to_chunk_ref(row) for row in rows]        # 행마다 계약 모양으로

    #------------------------------------------------------------------
    # 앞뒤 청크 (절 없는 평문 폴백 문서용)
    # -in : doc_id = 'd_…', no = 12, before = 2, after = 2
    # -out: chunks:list[ChunkRef] (no 순서, 가운데 포함)
    #------------------------------------------------------------------
    async def neighbor_chunks(self, doc_id:str, no:int, before:int, after:int)->list:
        query = {"doc_id": doc_id, "no": {"$gte": no - before, "$lte": no + after}}
        cursor = self.collection.find(query, CHUNK_PROJECTION).sort("no", ASCENDING)
        rows = await cursor.to_list()
        return [row_to_chunk_ref(row) for row in rows]        # 행마다 계약 모양으로

    #------------------------------------------------------------------
    # [bong][2026-12-01] 문서 요약 카드
    # -in : doc_ids = ['d_…']
    # -out: cards:list[dict] = [{"doc_id","title","card"}] (doc_ids 순서)
    #------------------------------------------------------------------
    async def doc_cards(self, doc_ids:list)->list:
        cursor = self.documents.find({"_id": {"$in": list(doc_ids)}}, {"title": 1, "card": 1})
        rows = await cursor.to_list()
        card_by_id:dict = {}
        for row in rows:
            card_by_id[row["_id"]] = {"doc_id": row["_id"], "title": row.get("title", ""), "card": row.get("card", "")}

        cards:list = []
        for doc_id in doc_ids:
            if doc_id in card_by_id:
                cards.append(card_by_id[doc_id])
        return cards

    #------------------------------------------------------------------
    # 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.client.close()
