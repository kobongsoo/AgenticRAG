#----------------------------------------------------------------------
# AR-009 index-text-variant 명령 — 시험 DB 에 BM25 분석기 변형 인덱스 · 필드를 더함
# - 변형 : nori+bigram(chunks_text_multi) · bigram(chunks_text_bigram) · kiwi(chunks_text_morph + text_morph 필드)
#   => 인덱스 정의는 그 DB 의 지금 Nori 인덱스([mongo].text_index) 정의를 복사해 글 필드만 바꾼다 (필터 필드 그대로)
# - 운영 DB(설정 파일의 [mongo].db)에는 거부한다 — 시험 DB 를 따로 만들어 쓴다 (--allow-service-db 로만 풀림)
# - 인덱스마다 색인 시간(만들기 → READY)과 크기(mongot 데이터 폴더 du, 도커 컨테이너)를 재서
#   eval/runs/<DB>.text_variants.json 에 남긴다
# - 실행 : .venv/bin/python -m arag_app --db agentic_rag_ar009 index-text-variant --variant all
#----------------------------------------------------------------------
import json
import os
import subprocess
import time

from pymongo import MongoClient, UpdateOne                 # pip install pymongo
from pymongo.operations import SearchIndexModel

from arag_adapters.text_variants import (KiwiMorph, TEXT_VARIANTS, hangul_bigrams, variant_index_name,
                                         variant_text_definition)

from .config import load_config

__all__ = ["run_index_text_variant", "search_index_bytes"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
BUILD_VARIANTS = ["nori+bigram", "bigram", "kiwi"]   # 이 명령이 만드는 변형 (nori 는 이미 있음)
READY_WAIT_SEC = 900                                 # 인덱스가 READY 될 때까지 기다리는 최대 초
BULK_SIZE = 500                                      # text_morph 를 한 번에 쓰는 청크 수


#----------------------------------------------------------------------
# 검색 인덱스 크기 (byte) => mongodb-atlas-local 컨테이너의 /data/mongot/<인덱스 id>_* 폴더 du
#   => 운영 Atlas 에서는 이 방법이 없다 (Atlas 화면의 인덱스 크기를 봄). 못 재면 None
# -in : index_id = '6b0f5c24…', container = 'agentic-mongo'
# -out: size_bytes:int|None
#----------------------------------------------------------------------
def search_index_bytes(index_id:str, container:str):
    if not container or not index_id:
        return None
    command = ["docker", "exec", container, "sh", "-c", f'du -sk /data/mongot/{index_id}_* 2>/dev/null']
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except Exception as e:
        print(f'[error]search_index_bytes=>{e}')
        return None
    total_kb:int = 0
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 1 and parts[0].isdigit():
            total_kb += int(parts[0])           # 폴더가 여러 개(세대)면 더함
    if total_kb == 0:
        return None
    return total_kb * 1024


#----------------------------------------------------------------------
# 검색 인덱스 목록 → {이름: 정보}
#----------------------------------------------------------------------
def list_indexes(collection)->dict:
    info_by_name:dict = {}
    for index_info in collection.list_search_indexes():
        info_by_name[index_info["name"]] = index_info
    return info_by_name


#----------------------------------------------------------------------
# 인덱스가 READY(검색 가능) 될 때까지 기다리기
# -in : collection, index_name
# -out: ready:bool
#----------------------------------------------------------------------
def wait_ready(collection, index_name:str)->bool:
    start_time = time.time()
    while time.time() - start_time < READY_WAIT_SEC:
        info = list_indexes(collection).get(index_name)
        if info is not None and info.get("status") == "READY" and info.get("queryable", True):
            return True
        time.sleep(2)
    return False


#----------------------------------------------------------------------
# 청크마다 text_morph(Kiwi 형태소) 쓰기 => 이미 있으면 건너뜀 (force 면 다시)
# -in : collection, force
# -out: count:int = 쓴 청크 수, elapsed_sec:float
#----------------------------------------------------------------------
def fill_text_morph(collection, force:bool):
    start_time = time.time()
    query:dict = {}
    if not force:
        query = {"text_morph": {"$exists": False}}
    updates:list = []
    count:int = 0
    for row in collection.find(query, {"_id": 1, "text": 1}):
        morph_text = KiwiMorph.morph_text(row.get("text") or "")
        updates.append(UpdateOne({"_id": row["_id"]}, {"$set": {"text_morph": morph_text}}))
        if len(updates) >= BULK_SIZE:
            collection.bulk_write(updates)
            count += len(updates)
            updates = []
    if len(updates) > 0:
        collection.bulk_write(updates)
        count += len(updates)
    return count, time.time() - start_time


#----------------------------------------------------------------------
# 청크마다 text_bigram(한글 2글자 조각, 2안) 쓰기 — 사용자 정의 분석기를 못 쓰는 mongot 용
# -in : collection, force
# -out: count:int, elapsed_sec:float
#----------------------------------------------------------------------
def fill_text_bigram(collection, force:bool):
    start_time = time.time()
    query:dict = {}
    if not force:
        query = {"text_bigram": {"$exists": False}}
    updates:list = []
    count:int = 0
    for row in collection.find(query, {"_id": 1, "text": 1}):
        updates.append(UpdateOne({"_id": row["_id"]}, {"$set": {"text_bigram": hangul_bigrams(row.get("text") or "")}}))
        if len(updates) >= BULK_SIZE:
            collection.bulk_write(updates)
            count += len(updates)
            updates = []
    if len(updates) > 0:
        collection.bulk_write(updates)
        count += len(updates)
    return count, time.time() - start_time


#----------------------------------------------------------------------
# index-text-variant 명령
# -in : config, args (variant · rebuild · force_fields · size_container · allow_service_db · fields)
# -out: exit_code:int (0=성공, 1=거부 · 실패)
#----------------------------------------------------------------------
def run_index_text_variant(config:dict, args)->int:
    # 1) 운영 DB 막기 — 설정 파일의 [mongo].db 와 같으면 거부 (--db 로 시험 DB 를 줘야 함)
    db_name = config["mongo"]["db"]
    service_db = load_config(args.config)["mongo"]["db"]
    if db_name == service_db and not args.allow_service_db:
        print(f'[error]운영 DB({service_db})에는 변형 인덱스 · 필드를 더하지 않음 => --db 시험DB 로 (복사본)')
        return 1

    client = MongoClient(config["mongo"]["uri"])
    collection = client[db_name]["chunks"]
    base_index = config["mongo"]["text_index"]
    indexes = list_indexes(collection)
    if base_index not in indexes:
        print(f'[error]기준 전문 인덱스가 없음:{db_name}.{base_index}')
        return 1
    base_definition = indexes[base_index]["latestDefinition"]

    # 2) 만들 변형 고르기
    variants = BUILD_VARIANTS if args.variant == "all" else [args.variant]
    report_rows:list = []
    base_bytes = search_index_bytes(index_id=indexes[base_index].get("id"), container=args.size_container)
    report_rows.append({"variant": "nori", "index": base_index, "index_bytes": base_bytes, "index_sec": None})
    print(f'*DB:{db_name} 청크 {collection.count_documents({})}개  기준 {base_index} 크기:{fmt_bytes(base_bytes)}')

    # 2안 필드 (원할 때만)
    if args.fields == "text_bigram":
        count, elapsed_sec = fill_text_bigram(collection=collection, force=args.force_fields)
        print(f'\ttext_bigram 필드 {count}개 {elapsed_sec:.1f}초')

    for variant in variants:
        assert variant in TEXT_VARIANTS, f'variant is wrong:{variant}'
        index_name = variant_index_name(variant=variant, base_index=base_index)
        row:dict = {"variant": variant, "index": index_name, "field_sec": None}

        # 3) kiwi 는 text_morph 필드부터
        if variant == "kiwi":
            count, elapsed_sec = fill_text_morph(collection=collection, force=args.force_fields)
            row["field_sec"] = round(elapsed_sec, 1)
            print(f'\ttext_morph 필드 {count}개 {elapsed_sec:.1f}초 (Kiwi)')

        # 4) 인덱스 만들기 (있으면 --rebuild 일 때만 지우고 다시)
        if index_name in list_indexes(collection):
            if not args.rebuild:
                print(f'\t{index_name} 이미 있음 (다시 만들려면 --rebuild) — 크기만 잼')
                info = list_indexes(collection)[index_name]
                row["index_sec"] = None
                row["index_bytes"] = search_index_bytes(index_id=info.get("id"), container=args.size_container)
                report_rows.append(row)
                continue
            collection.drop_search_index(index_name)
            while index_name in list_indexes(collection):
                time.sleep(2)                                   # 지워질 때까지
        definition = variant_text_definition(variant=variant, base_definition=base_definition)
        start_time = time.time()
        collection.create_search_indexes([SearchIndexModel(definition=definition, name=index_name, type="search")])
        is_ready = wait_ready(collection=collection, index_name=index_name)
        row["index_sec"] = round(time.time() - start_time, 1)
        if not is_ready:
            print(f'[error]{index_name} 이 {READY_WAIT_SEC}초 안에 READY 가 안 됨')
            return 1
        info = list_indexes(collection)[index_name]
        row["index_bytes"] = search_index_bytes(index_id=info.get("id"), container=args.size_container)
        report_rows.append(row)
        print(f'\t{variant:<12} {index_name:<20} {row["index_sec"]:>6.1f}초  크기 {fmt_bytes(row["index_bytes"])}')

    # 5) 기록
    runs_dir = config["eval"]["runs_dir"]
    os.makedirs(runs_dir, exist_ok=True)
    out_path = os.path.join(runs_dir, f'{db_name}.text_variants.json')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"db": db_name, "chunks": collection.count_documents({}), "variants": report_rows},
                  f, ensure_ascii=False, indent=2)
    print(f'*저장:{out_path}')
    client.close()
    return 0


#----------------------------------------------------------------------
# 크기 보기 좋게 (MB)
#----------------------------------------------------------------------
def fmt_bytes(size_bytes):
    if size_bytes is None:
        return "-"
    return f'{size_bytes / 1024 / 1024:.1f}MB'
