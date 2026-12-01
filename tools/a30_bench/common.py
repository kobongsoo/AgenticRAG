#----------------------------------------------------------------------
# A30 측정 공통 함수 (설정 읽기, 평가셋·청크 읽기, 지연 통계)
# - 설치 : uv pip install --python .venv/bin/python pymongo httpx pyyaml  (이미 설치됨)
# - 실행 : 직접 실행하지 않는다. jev_bench.py · qwen4b_bench.py 가 import 해서 쓴다.
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from common import load_settings, load_jsonl, latency_summary
# settings = load_settings()
# items = load_jsonl(path='/…/yesno.jsonl')
# print(latency_summary(ms_list=[30.1, 28.4, 35.0]))
#--------------------------------------------------------------------------------

import json
import math
import os
import re
import statistics

import yaml        # pip install pyyaml
import pymongo     # pip install pymongo

HERE:str = os.path.dirname(os.path.abspath(__file__))   # 이 폴더 (tools/a30_bench)


#------------------------------------------------------------------
# settings.yaml 읽기 => 상대 경로는 이 폴더 기준 절대 경로로 바꾼다
# -out: settings:dict = {"JEV_URL": "...", ...}
#------------------------------------------------------------------
def load_settings()->dict:
    settings_path = os.path.join(HERE, "settings.yaml")
    with open(settings_path, encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    # 상대 경로 → 절대 경로
    for key in ["EVALSET_PATH", "OUT_DIR"]:
        path_value = settings[key]
        if not os.path.isabs(path_value):
            settings[key] = os.path.normpath(os.path.join(HERE, path_value))
    return settings


#------------------------------------------------------------------
# jsonl 파일 읽기
# -in : path = '/…/yesno.jsonl'
# -out: rows:list = [dict, …]
#------------------------------------------------------------------
def load_jsonl(path:str)->list:
    assert os.path.isfile(path), f'file not found:{path}'
    rows:list = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            rows.append(json.loads(line))
    return rows


#------------------------------------------------------------------
# 결과를 jsonl 로 저장 (logs/ 아래 — git 제외)
# -in : path = '/…/logs/a30_bench/jev_yesno.jsonl'
# -in : rows = [dict, …]
#------------------------------------------------------------------
def save_jsonl(path:str, rows:list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


#------------------------------------------------------------------
# 평가셋 근거 chunk_id(예: 'D01#000') → MongoDB _id(예: 'D01:0') 로 바꾸기
# -in : chunk_id = 'D01#000'
# -out: mongo_id:str = 'D01:0'
#------------------------------------------------------------------
def to_mongo_chunk_id(chunk_id:str)->str:
    doc_id, chunk_no = chunk_id.split("#")
    return f"{doc_id}:{int(chunk_no)}"


#------------------------------------------------------------------
# 같은 문서 청크 중 인용문이 들어 있는 청크 찾기 => MD 기호·공백을 지우고 비교 (설계서 6.4 와 같은 방식)
# -in : collection = pymongo 컬렉션
# -in : doc_id = 'D01'
# -in : quote = '| 경 사 | 본인 결혼 | 5 | 500,000 | 화환 지급 |'
# -out: chunk_doc:dict = {"_id","text","doc_title"}, 못 찾으면 None
#------------------------------------------------------------------
def find_chunk_by_quote(collection, doc_id:str, quote:str):
    plain_quote = re.sub(r"[|#>\-\s]", "", quote)     # MD 기호와 공백 지움
    if plain_quote == "":
        return None

    for chunk_doc in collection.find({"doc_id": doc_id}, {"text": 1, "doc_title": 1}):
        plain_text = re.sub(r"[|#>\-\s]", "", chunk_doc["text"])
        if plain_quote in plain_text:
            return chunk_doc
    return None


#------------------------------------------------------------------
# 평가셋 문항마다 (질문, 근거 청크 글) 짝 만들기 => J2 판단·근거 노트 측정 입력
# => 근거(evidence)가 있는 문항만, 첫 근거 청크를 MongoDB 에서 찾아 붙인다.
# -in : settings = load_settings() 결과
# -option : limit = 최대 짝 수 (default=0 → 전부)
# -out: pairs:list = [{"id":"A001","question":"…","chunk_id":"D01:0","doc_title":"…","text":"…"}, …]
#------------------------------------------------------------------
def load_question_chunk_pairs(settings:dict, limit:int=0)->list:
    # 1) 평가셋 읽기
    eval_items = load_jsonl(path=settings["EVALSET_PATH"])

    # 2) MongoDB 연결
    client = pymongo.MongoClient(settings["MONGO_URI"], serverSelectionTimeoutMS=5000)
    collection = client[settings["MONGO_DB"]][settings["MONGO_COLLECTION"]]

    # 3) 문항마다 첫 근거 청크 찾기
    pairs:list = []
    for eval_item in eval_items:
        evidence_list = eval_item.get("evidence") or []
        if len(evidence_list) == 0:
            continue    # 근거 없는 문항(답할 수 없는 질문)은 건너뜀

        # 평가셋 chunk_id 는 DecideRAG 색인 번호라 이 색인(파서 0.5.0)과 번호가 다르다
        # => 같은 문서의 청크 중 인용문(quote)이 들어 있는 청크를 찾고, 없으면 번호로 찾는다.
        first_evidence = evidence_list[0]
        chunk_doc = find_chunk_by_quote(collection=collection, doc_id=first_evidence["doc_id"],
                                        quote=first_evidence.get("quote", ""))
        if chunk_doc is None:
            mongo_id = to_mongo_chunk_id(chunk_id=first_evidence["chunk_id"])
            chunk_doc = collection.find_one({"_id": mongo_id}, {"text": 1, "doc_title": 1})
        if chunk_doc is None:
            continue    # 둘 다 못 찾으면 건너뜀
        mongo_id = chunk_doc["_id"]

        pair:dict = {}
        pair["id"] = eval_item["id"]
        pair["question"] = eval_item["question"]
        pair["chunk_id"] = mongo_id
        pair["doc_title"] = chunk_doc.get("doc_title", "")
        pair["text"] = chunk_doc["text"]
        pairs.append(pair)

        if limit > 0 and len(pairs) >= limit:
            break

    client.close()
    return pairs


#------------------------------------------------------------------
# 지연 목록 → 통계 (ms)
# -in : ms_list = [30.1, 28.4, …]
# -out: summary:dict = {"n":…, "mean":…, "median":…, "p95":…, "min":…, "max":…}
#------------------------------------------------------------------
def latency_summary(ms_list:list)->dict:
    assert len(ms_list) > 0, f'ms_list is empty'
    sorted_ms = sorted(ms_list)
    count = len(sorted_ms)
    p95_index = min(count - 1, int(math.ceil(0.95 * count)) - 1)   # Decide 벤치와 같은 p95 계산

    summary:dict = {}
    summary["n"] = count
    summary["mean"] = round(statistics.mean(sorted_ms), 2)
    summary["median"] = round(statistics.median(sorted_ms), 2)
    summary["p95"] = round(sorted_ms[p95_index], 2)
    summary["min"] = round(sorted_ms[0], 2)
    summary["max"] = round(sorted_ms[-1], 2)
    return summary
