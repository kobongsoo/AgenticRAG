#----------------------------------------------------------------------
# MongoDB 확인 (AgenticRAG 개발 0단계)
# - 평가 문서 18개를 MD 청크로 만들어 MongoDB 에 넣고, 아래가 되는지 · 얼마나 찾는지 잰다.
#     1) 한국어 전문 검색 ($search, lucene.korean) — 비교용 lucene.standard 도 함께
#     2) 벡터 검색 ($vectorSearch, BGE-m3-ko 1024차원)
#     3) 혼합 검색 ($rankFusion = 벡터 + 한국어 전문, RRF)
# - 설치 : uv pip install pymongo httpx pyyaml   (AgenticRAG/.venv)
# - 실행 : cd AgenticRAG
#          .venv/bin/python tools/mongo_check/mongo_check.py load     # 파싱 → 임베딩 → 넣기 → 인덱스
#          .venv/bin/python tools/mongo_check/mongo_check.py search   # 평가셋으로 검색 확인
# - 출처 : https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-stage/
#          https://www.mongodb.com/docs/atlas/atlas-search/analyzers/language/
#          https://www.mongodb.com/docs/manual/reference/operator/aggregation/rankFusion/
# - MongoDB 는 colima 위 mongodb/mongodb-atlas-local 컨테이너 (검색 기능 mongot 포함)
#----------------------------------------------------------------------
import json
import os
import re
import sys
import time
import unicodedata

import httpx    # pip install httpx
import yaml     # pip install pyyaml
from pymongo import MongoClient                 # pip install pymongo
from pymongo.operations import SearchIndexModel

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
AGENTIC_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # AgenticRAG 폴더
SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.yaml")

# 검색 인덱스 이름
VECTOR_INDEX = "chunks_vec"         # $vectorSearch 용
TEXT_INDEX_KO = "chunks_text_ko"    # $search 용 — 한국어 분석기(lucene.korean, Nori)
TEXT_INDEX_STD = "chunks_text_std"  # $search 용 — 비교용 표준 분석기(lucene.standard)

INDEX_WAIT_SEC = 300                # 검색 인덱스가 READY 가 될 때까지 최대 대기 시간(초)


#----------------------------------------------------------------------
# 설정 파일 읽기 => 경로 값은 AgenticRAG 폴더 기준 절대경로로 바꿔 둔다
# -in : path = 'tools/mongo_check/settings.yaml'
# -out: settings:dict = 설정값
#----------------------------------------------------------------------
def load_settings(path:str)->dict:
    assert os.path.isfile(path), f'settings not found:{path}'

    with open(path, encoding="utf-8") as f:
        settings:dict = yaml.safe_load(f)

    # 경로 키들은 AgenticRAG 기준 절대경로로
    path_keys = ["SDP_LIB", "SDP_BINDING_DIR", "TOKENIZER", "DOC_DIR", "MANIFEST", "EVALSET_V2", "EVALSET_MISMATCH"]
    for key in path_keys:
        settings[key] = os.path.normpath(os.path.join(AGENTIC_ROOT, settings[key]))

    return settings


#----------------------------------------------------------------------
# 비교용 글 정리 => 공백 · MD 기호 · 문장부호를 지워 인용문이 청크 안에 있는지 비교할 수 있게
# => 청크가 MD 라서 표 칸 구분 '|' · 제목 '#' · 목록 '-' 이 끼어 있다 (설계서 6.4 검증 규칙과 같은 생각)
# -in : text = '| 경 사 | 본인 결혼 | 5 |'
# -out: 정리된 글 = '경사본인결혼5'
#----------------------------------------------------------------------
def normalize_for_match(text:str)->str:
    nfc_text = unicodedata.normalize("NFC", text)                                    # 한글 자모 분리 형태(NFD)를 합친 형태로
    cleaned = re.sub(r"[\s|#>*`·\-–—_:;,.()\[\]【】「」『』\"'“”‘’]", "", nfc_text)  # 비교에 방해되는 기호 · 공백 제거
    return cleaned


#######################################################################################################
# 1부. 넣기 (load)
#######################################################################################################

#----------------------------------------------------------------------
# 평가 문서 하나를 MD 청크로 파싱
# -in : parser = struct_docparse.DocParser
# -in : file_path = 'dataset/doc/03.경조사지원규정_12.01.01.doc'
# -in : settings = 설정 dict
# -out: doc:dict = 파싱 결과(blocks · chunks · chunking …), 실패하면 None
# -out: error:int = 0=성공, 1001=파싱 실패
#----------------------------------------------------------------------
def parse_document(parser, file_path:str, settings:dict):
    assert file_path, f'file_path is empty'
    doc = None
    error:int = 0

    # 이번 호출의 청킹 옵션 — 설계서 4.1 (MD 청크, BGE-m3-ko 토큰 256)
    chunk_options = {
        "format": "md",                                     # 청크 text 를 마크다운으로
        "tokens": settings["CHUNK_TOKENS"],                 # 청크 크기(토큰)
        "overlap": settings["CHUNK_OVERLAP"],               # 긴 줄을 자를 때 겹침
        "hard_max": settings["CHUNK_HARD_MAX"],             # 넘으면 다시 자르는 절대 상한
        "table_whole": settings["CHUNK_TABLE_WHOLE"],       # 이보다 작은 표는 통째로
        "heading_level_by_number": True,                    # '1.2' 같은 번호로 제목 수준 정하기
        "demote_sentence_headings": True,                   # 문장처럼 끝나는 가짜 제목은 본문으로
        "short": "merge",                                   # 너무 짧은 청크는 앞뒤에 붙이기
        "sentence_endings": "ko",                           # 한국어 문장 끝(다 · 요 · 음 · 함)
    }

    try:
        doc = parser.parse(file_path, chunk=chunk_options)
    except Exception as e:
        print(f'[error]parse_document=>{os.path.basename(file_path)}:{e}')
        error = 1001

    return doc, error


#----------------------------------------------------------------------
# 글 목록을 임베딩 (A30 vLLM, OpenAI 호환 /v1/embeddings)
# -in : texts = ['청크 글1', '청크 글2', ...]
# -in : settings = 설정 dict
# -out: vectors:list = [[1024개 float], ...] (texts 와 같은 순서)
# => 요청 {"model":"bge-m3-ko","input":[...]} → 응답 {"data":[{"index":0,"embedding":[...]}, ...]}
#----------------------------------------------------------------------
def embed_texts(texts:list, settings:dict)->list:
    assert len(texts) > 0, f'texts is empty'
    vectors:list = []
    batch_size:int = settings["EMBED_BATCH"]

    with httpx.Client(timeout=120) as client:
        # 배치 크기만큼 끊어서 보낸다
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            body = {"model": settings["EMBED_MODEL"], "input": batch}
            response = client.post(settings["EMBED_URL"], json=body)
            response.raise_for_status()

            # 응답 순서가 바뀔 수 있으므로 index 로 다시 줄 세운다
            items = response.json()["data"]
            items_sorted = sorted(items, key=lambda item: item["index"])
            for item in items_sorted:
                vectors.append(item["embedding"])

    return vectors


#----------------------------------------------------------------------
# 파싱 결과의 청크들을 MongoDB 문서 모양으로 바꾸기 (설계서 4.3.2 chunks 와 같은 필드)
# -in : doc = 파싱 결과
# -in : doc_info = manifest 의 문서 정보 {"doc_id":"D01","file":"…"}
# -out: rows:list = MongoDB 에 넣을 dict 목록 (embedding 은 아직 없음)
#----------------------------------------------------------------------
def make_chunk_rows(doc:dict, doc_info:dict)->list:
    rows:list = []
    doc_id:str = doc_info["doc_id"]

    for chunk in doc.get("chunks", []):
        row = {
            "_id": f'{doc_id}:{chunk["no"]}',          # 문서 id : 청크 번호
            "doc_id": doc_id,
            "doc_title": doc.get("title") or doc_info["file"],
            "no": chunk["no"],
            "section_id": chunk.get("section_id"),      # 같은 절 = 같은 값 (부모 넓히기용)
            "path": chunk.get("path", []),              # 절 경로
            "page": chunk.get("page"),
            "tokens": chunk.get("tokens"),
            "source": chunk.get("source"),
            "hash": chunk.get("hash"),                  # 임베딩 재사용 키
            "body_hash": chunk.get("body_hash"),        # 중복 합치기 키
            "text": chunk["text"],                      # MD 청크 글 (접두 [문서 > 절] 포함)
            "format": doc_info["format"],
        }
        rows.append(row)

    return rows


#----------------------------------------------------------------------
# 검색 인덱스 3개 만들기 (벡터 · 한국어 전문 · 표준 전문) => 이미 있으면 지우고 다시
# -in : collection = pymongo 컬렉션
# -in : settings = 설정 dict
# -out: 없음
#----------------------------------------------------------------------
def create_search_indexes(collection, settings:dict):
    # 1) 있던 검색 인덱스 지우기
    for index_info in collection.list_search_indexes():
        collection.drop_search_index(index_info["name"])
    wait_until_dropped(collection=collection)

    # 2) 벡터 인덱스 — 1024차원 cosine, doc_id 로 거를 수 있게
    vector_definition = {
        "fields": [
            {"type": "vector", "path": "embedding", "numDimensions": settings["EMBED_DIM"], "similarity": "cosine"},
            {"type": "filter", "path": "doc_id"},
        ]
    }
    vector_model = SearchIndexModel(definition=vector_definition, name=VECTOR_INDEX, type="vectorSearch")

    # 3) 한국어 전문 인덱스 — lucene.korean (Nori 형태소 분석)
    korean_definition = {
        "mappings": {
            "dynamic": False,
            "fields": {
                "text": {"type": "string", "analyzer": "lucene.korean"},
                "doc_title": {"type": "string", "analyzer": "lucene.korean"},
                "doc_id": {"type": "token"},
            },
        }
    }
    korean_model = SearchIndexModel(definition=korean_definition, name=TEXT_INDEX_KO, type="search")

    # 4) 비교용 표준 전문 인덱스 — lucene.standard (공백 · 문장부호로만 자름)
    standard_definition = {
        "mappings": {
            "dynamic": False,
            "fields": {
                "text": {"type": "string", "analyzer": "lucene.standard"},
                "doc_title": {"type": "string", "analyzer": "lucene.standard"},
            },
        }
    }
    standard_model = SearchIndexModel(definition=standard_definition, name=TEXT_INDEX_STD, type="search")

    collection.create_search_indexes([vector_model, korean_model, standard_model])
    wait_until_ready(collection=collection, names=[VECTOR_INDEX, TEXT_INDEX_KO, TEXT_INDEX_STD])


#----------------------------------------------------------------------
# 검색 인덱스가 모두 지워질 때까지 기다림
# -in : collection = pymongo 컬렉션
# -out: 없음 (시간 넘기면 RuntimeError)
#----------------------------------------------------------------------
def wait_until_dropped(collection):
    start_time = time.time()
    while time.time() - start_time < INDEX_WAIT_SEC:
        remaining = list(collection.list_search_indexes())
        if len(remaining) == 0:
            return
        time.sleep(2)
    raise RuntimeError("검색 인덱스가 지워지지 않습니다")


#----------------------------------------------------------------------
# 검색 인덱스가 모두 질의 가능(queryable)해질 때까지 기다림
# -in : collection = pymongo 컬렉션
# -in : names = ['chunks_vec', 'chunks_text_ko', ...]
# -out: 없음 (시간 넘기면 RuntimeError)
#----------------------------------------------------------------------
def wait_until_ready(collection, names:list):
    start_time = time.time()
    while time.time() - start_time < INDEX_WAIT_SEC:
        # 이름 → 질의 가능 여부
        ready_by_name:dict = {}
        for index_info in collection.list_search_indexes():
            ready_by_name[index_info["name"]] = index_info.get("queryable", False)

        # 모두 준비됐는지 확인
        all_ready = True
        for name in names:
            if ready_by_name.get(name) is not True:
                all_ready = False

        if all_ready:
            elapsed_time = "{:.1f}".format(time.time() - start_time)
            print(f'*검색 인덱스 준비 완료:{names} ({elapsed_time}초)')
            return
        time.sleep(2)

    raise RuntimeError(f"검색 인덱스 준비 시간 초과: {names}")


#----------------------------------------------------------------------
# load 명령 => 문서 18개 파싱 → 청크 임베딩 → MongoDB 넣기 → 검색 인덱스 만들기
# -in : settings = 설정 dict
# -out: 없음
#----------------------------------------------------------------------
def run_load(settings:dict):
    print('=' * 80)

    # 1) 파서 바인딩 불러오기 (struct_docparse 저장소의 ctypes 바인딩)
    sys.path.insert(0, settings["SDP_BINDING_DIR"])
    from struct_docparse import DocParser

    with open(settings["MANIFEST"], encoding="utf-8") as f:
        manifest = json.load(f)

    open_options = {"chunk": {"tokenizer": settings["TOKENIZER"]}}   # 토큰 수는 BGE-m3-ko 토크나이저로 잰다

    # 2) 문서마다 파싱 → 청크 행 만들기
    all_rows:list = []
    parse_start = time.time()
    with DocParser(settings["SDP_LIB"], open_options) as parser:
        print(f'*파서:{parser.version()}')
        for doc_info in manifest["docs"]:
            file_path = os.path.join(settings["DOC_DIR"], doc_info["file"])
            doc, error = parse_document(parser=parser, file_path=file_path, settings=settings)
            if error != 0:
                continue
            rows = make_chunk_rows(doc=doc, doc_info=doc_info)
            print(f'\t{doc_info["doc_id"]} {doc_info["file"]} → 청크 {len(rows)}개 (format={doc["chunking"].get("format")})')
            all_rows.extend(rows)
    parse_sec = "{:.1f}".format(time.time() - parse_start)
    print(f'*파싱 끝: 청크 {len(all_rows)}개 ({parse_sec}초)')

    # 3) 임베딩
    embed_start = time.time()
    texts = [row["text"] for row in all_rows]       # 청크 글만 뽑아 목록으로
    vectors = embed_texts(texts=texts, settings=settings)
    for row, vector in zip(all_rows, vectors):
        row["embedding"] = vector
    embed_sec = "{:.1f}".format(time.time() - embed_start)
    print(f'*임베딩 끝: {len(vectors)}개 ({embed_sec}초)')

    # 4) MongoDB 에 넣기 (확인용 컬렉션은 매번 새로)
    client = MongoClient(settings["MONGO_URI"])
    database = client[settings["MONGO_DB"]]
    database.drop_collection(settings["MONGO_COLLECTION"])
    database.create_collection(settings["MONGO_COLLECTION"])
    collection = database[settings["MONGO_COLLECTION"]]
    collection.insert_many(all_rows)
    print(f'*MongoDB {client.server_info()["version"]} 에 넣음: {collection.count_documents({})}개')

    # 5) 검색 인덱스
    create_search_indexes(collection=collection, settings=settings)
    print('=' * 80)


#######################################################################################################
# 2부. 검색 확인 (search)
#######################################################################################################

#----------------------------------------------------------------------
# 한 질의로 4가지 방식 검색 => 상위 k 청크 목록과 걸린 시간
# -in : collection = pymongo 컬렉션
# -in : query_text = '본인 결혼하면 휴가 며칠?'
# -in : query_vector = [1024개 float]
# -in : settings = 설정 dict
# -out: results:dict = {"방식": {"hits":[{doc_id,text}], "ms":float}}
#----------------------------------------------------------------------
def search_all_modes(collection, query_text:str, query_vector:list, settings:dict)->dict:
    top_k:int = settings["TOP_K"]

    # 방식별 파이프라인
    korean_search = [
        {"$search": {"index": TEXT_INDEX_KO, "text": {"query": query_text, "path": ["text", "doc_title"]}}},
        {"$limit": top_k},
    ]
    standard_search = [
        {"$search": {"index": TEXT_INDEX_STD, "text": {"query": query_text, "path": ["text", "doc_title"]}}},
        {"$limit": top_k},
    ]
    vector_search = [
        {"$vectorSearch": {"index": VECTOR_INDEX, "path": "embedding", "queryVector": query_vector,
                           "numCandidates": settings["NUM_CANDIDATES"], "limit": top_k}},
    ]
    # 혼합: 벡터 + 한국어 전문을 RRF 로 합침 ($rankFusion, 설계서 4.3.4)
    # => 각 파이프라인은 후보를 30개까지 내고, 합친 뒤 상위 k 개
    hybrid_search = [
        {"$rankFusion": {
            "input": {"pipelines": {
                "vec": [{"$vectorSearch": {"index": VECTOR_INDEX, "path": "embedding", "queryVector": query_vector,
                                           "numCandidates": settings["NUM_CANDIDATES"], "limit": 30}}],
                "txt": [{"$search": {"index": TEXT_INDEX_KO, "text": {"query": query_text, "path": ["text", "doc_title"]}}},
                        {"$limit": 30}],
            }},
            "combination": {"weights": {"vec": 1.0, "txt": 1.0}},
        }},
        {"$limit": top_k},
    ]

    pipelines = {
        "text_ko": korean_search,
        "text_std": standard_search,
        "vector": vector_search,
        "hybrid": hybrid_search,
    }

    results:dict = {}
    projection = {"$project": {"_id": 1, "doc_id": 1, "text": 1}}    # 필요한 필드만 (벡터는 크니까 뺀다)
    for mode_name, pipeline in pipelines.items():
        start_time = time.time()
        hits = list(collection.aggregate(pipeline + [projection]))
        elapsed_ms = (time.time() - start_time) * 1000
        results[mode_name] = {"hits": hits, "ms": elapsed_ms}

    #==============================================================
    # [bong][2026-11-30] 리랭커를 붙인 방식 — 후보 30개를 리랭커로 다시 줄 세워 상위 k (설계서 4.2.3)
    # => 벡터 단독 후보 30 → 리랭크, 혼합(RRF) 후보 30 → 리랭크
    #==============================================================
    candidate_count:int = settings["RERANK_CANDIDATES"]
    rerank_bases = {
        "vector+rerank": vector_search[0]["$vectorSearch"] | {"limit": candidate_count},
        "hybrid+rerank": None,
    }
    for mode_name in rerank_bases:
        start_time = time.time()
        #-------------------------------------------------------------------
        if mode_name == "vector+rerank":
            candidate_pipeline = [{"$vectorSearch": rerank_bases[mode_name]}]
        #-------------------------------------------------------------------
        else:
            candidate_pipeline = hybrid_search[:-1] + [{"$limit": candidate_count}]   # 마지막 $limit(top_k) 대신 후보 수
        candidates = list(collection.aggregate(candidate_pipeline + [projection]))
        hits = rerank_hits(query_text=query_text, candidates=candidates, top_k=top_k, settings=settings)
        elapsed_ms = (time.time() - start_time) * 1000
        results[mode_name] = {"hits": hits, "ms": elapsed_ms}
    #==============================================================

    return results


#----------------------------------------------------------------------
# [bong][2026-11-30] 후보 청크를 리랭커로 다시 줄 세우기 (A30 vLLM /v1/rerank)
# -in : query_text = '본인 결혼하면 휴가 며칠?'
# -in : candidates = [{"_id","doc_id","text"}, ...]
# -in : top_k = 10
# -in : settings = 설정 dict
# -out: hits:list = 관련성 높은 순 상위 top_k
# => 요청 {"model","query","documents":[글...]} → 응답 {"results":[{"index":3,"relevance_score":0.91}, ...]} (높은 순)
#----------------------------------------------------------------------
def rerank_hits(query_text:str, candidates:list, top_k:int, settings:dict)->list:
    if len(candidates) == 0:
        return []

    documents = [candidate["text"] for candidate in candidates]     # 후보 청크 글만 뽑아 목록으로
    body = {"model": settings["RERANK_MODEL"], "query": query_text, "documents": documents}
    response = httpx.post(settings["RERANK_URL"], json=body, timeout=60)
    response.raise_for_status()

    # 관련성 점수 높은 순으로 정렬 후 상위 top_k
    results = response.json()["results"]
    results_sorted = sorted(results, key=lambda result: result["relevance_score"], reverse=True)

    hits:list = []
    for result in results_sorted[:top_k]:
        hits.append(candidates[result["index"]])
    return hits


#----------------------------------------------------------------------
# 평가 문항 하나의 검색 질의 만들기 => 이전 사용자 질문 N개 + 현재 질문 (설계서 6.1 규칙)
# -in : item = 평가셋 문항
# -in : history_count = 2
# -out: query_text:str
#----------------------------------------------------------------------
def make_query_text(item:dict, history_count:int)->str:
    previous_questions:list = []
    for turn in item.get("history", []):
        previous_questions.append(turn["q"])

    recent_questions = previous_questions[-history_count:] if history_count > 0 else []
    parts = recent_questions + [item["question"]]
    query_text = " ".join(parts)
    return query_text


#----------------------------------------------------------------------
# 한 문항 · 한 방식의 점수 매기기
# -in : item = 평가셋 문항 (doc_ids, evidence)
# -in : hits = 검색된 청크 목록 (순위 순)
# -out: score:dict = {"doc_hit":0/1, "rr":역순위, "evidence":근거 포함률 또는 None}
#----------------------------------------------------------------------
def score_hits(item:dict, hits:list)->dict:
    gold_doc_ids = set(item.get("doc_ids", []))

    # 1) 정답 문서가 몇 위에 처음 나오는지 → doc_hit · 역순위(MRR 용)
    first_rank = 0
    for rank, hit in enumerate(hits, start=1):
        if hit["doc_id"] in gold_doc_ids:
            first_rank = rank
            break
    doc_hit = 1 if first_rank > 0 else 0
    reciprocal_rank = 1.0 / first_rank if first_rank > 0 else 0.0

    # 2) 근거 인용문이 상위 k 청크 글 안에 있는 비율 (evalset_v2 만 인용문이 있음)
    evidence_ratio = None
    evidences = item.get("evidence", [])
    if len(evidences) > 0:
        hit_bodies = [normalize_for_match(hit["text"]) for hit in hits]   # 청크 글을 비교용으로 정리
        found_count = 0
        for evidence in evidences:
            quote = normalize_for_match(evidence["quote"])
            for body in hit_bodies:
                if quote in body:
                    found_count += 1
                    break
        evidence_ratio = found_count / len(evidences)

    return {"doc_hit": doc_hit, "rr": reciprocal_rank, "evidence": evidence_ratio}


#----------------------------------------------------------------------
# 평가셋 하나를 돌려 방식별 평균 점수 · 시간 계산
# -in : collection = pymongo 컬렉션
# -in : items = 평가 문항 목록 (답할 수 있는 것만)
# -in : settings = 설정 dict
# -out: summary:dict = {"방식": {"doc_hit":평균, "mrr":평균, "evidence":평균, "ms_avg":평균, "ms_p90":p90}}
#----------------------------------------------------------------------
def evaluate_set(collection, items:list, settings:dict)->dict:
    # 1) 질의 글 만들고 한꺼번에 임베딩
    query_texts:list = []
    for item in items:
        query_texts.append(make_query_text(item=item, history_count=settings["HISTORY_QUERIES"]))
    query_vectors = embed_texts(texts=query_texts, settings=settings)

    # 2) 문항마다 4가지 방식 검색 → 점수
    per_mode:dict = {}
    for item, query_text, query_vector in zip(items, query_texts, query_vectors):
        results = search_all_modes(collection=collection, query_text=query_text, query_vector=query_vector, settings=settings)
        for mode_name, result in results.items():
            score = score_hits(item=item, hits=result["hits"])
            score["ms"] = result["ms"]
            per_mode.setdefault(mode_name, []).append(score)

    # 3) 방식별 평균
    summary:dict = {}
    for mode_name, scores in per_mode.items():
        doc_hits = [score["doc_hit"] for score in scores]
        rrs = [score["rr"] for score in scores]
        evidence_values = [score["evidence"] for score in scores if score["evidence"] is not None]
        times = sorted([score["ms"] for score in scores])

        evidence_avg = None
        if len(evidence_values) > 0:
            evidence_avg = sum(evidence_values) / len(evidence_values)

        p90_index = int(len(times) * 0.9) - 1
        summary[mode_name] = {
            "doc_hit": sum(doc_hits) / len(doc_hits),
            "mrr": sum(rrs) / len(rrs),
            "evidence": evidence_avg,
            "ms_avg": sum(times) / len(times),
            "ms_p90": times[max(p90_index, 0)],
        }
    return summary


#----------------------------------------------------------------------
# 평가셋 jsonl 읽기 => 답할 수 있는 문항만 (doc_ids 가 있는 것)
# -in : path = 'dataset/eval/evalset_v2.jsonl'
# -out: items:list
#----------------------------------------------------------------------
def load_answerable_items(path:str)->list:
    items:list = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            item = json.loads(line)
            if len(item.get("doc_ids", [])) == 0:      # 문서에 없는 질문(unanswerable)은 검색 확인에서 뺀다
                continue
            items.append(item)
    return items


#----------------------------------------------------------------------
# 결과 표 출력 (마크다운 표)
# -in : title = 'evalset_v2 (90문항)'
# -in : summary = evaluate_set 결과
# -in : top_k = 10
# -out: 없음 (print)
#----------------------------------------------------------------------
def print_summary(title:str, summary:dict, top_k:int):
    print(f'\n### {title}')
    print(f'| 방식 | 정답 문서 @{top_k} | MRR | 근거 포함률 @{top_k} | 평균 ms | p90 ms |')
    print('|---|---|---|---|---|---|')
    for mode_name, values in summary.items():
        evidence_text = "-" if values["evidence"] is None else "{:.3f}".format(values["evidence"])
        print('| {} | {:.3f} | {:.3f} | {} | {:.1f} | {:.1f} |'.format(
            mode_name, values["doc_hit"], values["mrr"], evidence_text, values["ms_avg"], values["ms_p90"]))


#----------------------------------------------------------------------
# search 명령 => 두 평가셋으로 4가지 방식 검색 확인
# -in : settings = 설정 dict
# -out: 없음
#----------------------------------------------------------------------
def run_search(settings:dict):
    client = MongoClient(settings["MONGO_URI"])
    collection = client[settings["MONGO_DB"]][settings["MONGO_COLLECTION"]]
    print(f'*MongoDB {client.server_info()["version"]}, 청크 {collection.count_documents({})}개')

    v2_items = load_answerable_items(path=settings["EVALSET_V2"])
    mismatch_items = load_answerable_items(path=settings["EVALSET_MISMATCH"])

    v2_summary = evaluate_set(collection=collection, items=v2_items, settings=settings)
    print_summary(title=f'evalset_v2 ({len(v2_items)}문항)', summary=v2_summary, top_k=settings["TOP_K"])

    mismatch_summary = evaluate_set(collection=collection, items=mismatch_items, settings=settings)
    print_summary(title=f'evalset_mismatch — 단어 불일치 ({len(mismatch_items)}문항)', summary=mismatch_summary, top_k=settings["TOP_K"])


#----------------------------------------------------------------------
# 시작점
#----------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("load", "search"):
        raise SystemExit("사용: mongo_check.py <load|search>")

    g_settings = load_settings(SETTINGS_PATH)

    command = sys.argv[1]
    if command == "load":
        run_load(settings=g_settings)
    #-------------------------------------------------------------------
    elif command == "search":
        run_search(settings=g_settings)
