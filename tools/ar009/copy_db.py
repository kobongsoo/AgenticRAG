#----------------------------------------------------------------------
# AR-009 시험 DB 만들기 — 운영 DB 를 통째로 복사하고 같은 검색 인덱스(chunks_vec · chunks_text)를 다시 만든다
# - 실행 : .venv/bin/python tools/ar009/copy_db.py agentic_rag_sdp07 agentic_rag_ar009
#          .venv/bin/python tools/ar009/copy_db.py agentic_rag_gov agentic_rag_ar009_gov
# - 운영 DB(원본)는 읽기만 한다. 대상 이름은 agentic_rag_ar009 로 시작해야 한다 (운영 DB 덮어쓰기 방지)
# - 복사 뒤 분석기 변형 인덱스는 index-text-variant --db <대상> 으로 만든다
# - 다 쓰면 지운다 : mongosh 에서 use agentic_rag_ar009 → db.dropDatabase()
#----------------------------------------------------------------------
import sys
import time

from pymongo import MongoClient                          # pip install pymongo
from pymongo.operations import SearchIndexModel

MONGO_URI = "mongodb://127.0.0.1:27017/?directConnection=true"   # 개발 환경 mongodb-atlas-local
COPY_COLLECTIONS = ["chunks", "sections", "documents"]           # 검색 · 평가에 필요한 컬렉션
COPY_INDEX_NAMES = {"chunks_vec": "vectorSearch", "chunks_text": "search"}   # 인덱스 이름 → 종류


#----------------------------------------------------------------------
# 운영 DB → 시험 DB 복사 => $out 으로 컬렉션을 통째로 쓰고, 원본 검색 인덱스 정의를 그대로 만든다
# -in : source_db = 'agentic_rag_sdp07'
# -in : target_db = 'agentic_rag_ar009'
# -out: 없음 (컬렉션별 개수 · 걸린 시간을 출력)
#----------------------------------------------------------------------
def copy_db(source_db:str, target_db:str):
    assert source_db, f'source_db is empty'
    assert target_db.startswith("agentic_rag_ar009"), f'target_db is wrong:{target_db}'
    assert source_db != target_db, f'source_db == target_db'

    client = MongoClient(MONGO_URI)

    # 1) 컬렉션 복사 ($out 은 대상 컬렉션을 통째로 바꿔 씀)
    for collection_name in COPY_COLLECTIONS:
        start_time = time.time()
        pipeline = [{"$match": {}}, {"$out": {"db": target_db, "coll": collection_name}}]
        client[source_db][collection_name].aggregate(pipeline)
        copied_count = client[target_db][collection_name].count_documents({})
        elapsed_time = "{:.1f}".format(time.time() - start_time)
        print(f'*{collection_name}:{copied_count}개 {elapsed_time}초')

    # 2) 원본 검색 인덱스 정의 읽기 (latestDefinition = 지금 쓰는 정의)
    index_models:list = []
    for index_info in client[source_db]["chunks"].list_search_indexes():
        index_name = index_info["name"]
        if index_name not in COPY_INDEX_NAMES:          # 변형 인덱스 등은 복사하지 않음
            continue
        index_kind = COPY_INDEX_NAMES[index_name]
        model = SearchIndexModel(definition=index_info["latestDefinition"], name=index_name, type=index_kind)
        index_models.append(model)

    # 3) 시험 DB 에 같은 인덱스 만들기 요청 (READY 까지는 몇 초 걸림)
    if index_models:
        client[target_db]["chunks"].create_search_indexes(index_models)
    requested_names = [model.document["name"] for model in index_models]   # 만든 인덱스 이름 목록
    print(f'*인덱스 요청:{requested_names}')


if __name__ == "__main__":
    assert len(sys.argv) == 3, f'usage: copy_db.py <원본 DB> <시험 DB>'
    copy_db(source_db=sys.argv[1], target_db=sys.argv[2])
