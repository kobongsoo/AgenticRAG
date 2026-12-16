#----------------------------------------------------------------------
# versions 명령 — 규정 판(버전) 메타 보기 · 채우기 (AR-003)
# - 다시 색인하지 않고(문서 id · 청크 · 임베딩 그대로) documents · chunks 의 판 필드만 계산해서 쓴다
#   => 기능 도입 전에 색인한 DB 에 판 메타를 채울 때(백필), 판 묶음이 어떻게 잡혔는지 볼 때
# - 기본은 보기만 (DB 를 바꾸지 않음), --apply 면 검색 인덱스에 판 필드를 더하고 판 메타를 씀
# - 실행 : cd AgenticRAG
#          .venv/bin/python -m arag_app --db agentic_rag_onto versions                     # 보기
#          .venv/bin/python -m arag_app --db agentic_rag_onto versions --as-of 2024-10-01  # 기준일 바꿔 상태 보기
#          .venv/bin/python -m arag_app --db agentic_rag_onto versions --apply             # 채우기
#----------------------------------------------------------------------
import time
from datetime import date

from arag_adapters import MongoIndexStore
from arag_extract.versions import compute_document_versions, version_status
from arag_graph.block import STATUS_LABEL      # 판 상태 글 (현행 · 대체된 이전 판 …) — 그래프와 같은 표시

__all__ = ["run_versions"]


#----------------------------------------------------------------------
# versions 명령
# -in : config = 설정 dict, args = 명령줄 인자 (apply · as_of)
# -out: exit_code:int = 0=성공
#----------------------------------------------------------------------
async def run_versions(config:dict, args)->int:
    mongo_config = config["mongo"]
    store = MongoIndexStore(uri=mongo_config["uri"], db=mongo_config["db"],
                            vector_index=mongo_config["vector_index"], text_index=mongo_config["text_index"],
                            text_analyzer=mongo_config["text_analyzer"])
    as_of = args.as_of or date.today().isoformat()       # 상태를 볼 기준일 (보기용)
    print('=' * 80)
    print(f'*DB:{mongo_config["db"]}  기준일:{as_of}  {"채우기(--apply)" if args.apply else "보기만"}')

    try:
        # 1) 문서 → 판 메타 계산
        docs = await store.list_version_docs()
        meta_by_doc = compute_document_versions(docs)
        title_by_doc:dict = {}
        stored_by_doc:dict = {}
        for doc in docs:
            title_by_doc[doc["_id"]] = doc.get("title") or ""
            stored_by_doc[doc["_id"]] = doc

        # 2) 판 묶음별 출력 (시행일 순)
        rows_by_group:dict = {}
        for doc_id, meta in meta_by_doc.items():
            if meta["version_group"] is None:
                continue
            rows_by_group.setdefault(meta["version_group"], []).append((meta["valid_from"], doc_id, meta))
        print(f'*문서 {len(docs)}개 · 판 묶음(판 2개 이상) {len(rows_by_group)}개')
        for group_key in sorted(rows_by_group):
            print(f'  [{group_key}]')
            for valid_from, doc_id, meta in sorted(rows_by_group[group_key]):
                status = version_status(meta["valid_from"], meta["valid_to"], as_of)
                valid_to_text = meta["valid_to"] or "-"
                print(f'    {valid_from} ~ {valid_to_text}  {STATUS_LABEL[status]:<10} {doc_id}  {title_by_doc[doc_id]}')

        # 3) 저장된 값과 다른 문서 수 · 판 필드가 없는 청크 수
        differ_count = 0
        for doc_id, meta in meta_by_doc.items():
            stored = stored_by_doc.get(doc_id, {})
            for field_name in meta:
                if field_name not in stored or stored.get(field_name) != meta[field_name]:
                    differ_count += 1
                    break
        missing_chunks = await store.db.chunks.count_documents({"valid_from": {"$exists": False}})
        print(f'*저장된 값과 다른 문서:{differ_count}개 · 판 필드 없는 청크:{missing_chunks}개')

        # 4) --apply : 검색 인덱스 판 필드 → 판 메타 쓰기 → 인덱스 준비 기다림
        if args.apply:
            start_time = time.time()
            await store.ensure_version_filter_fields(embed_dim=config["embed"]["dim"])
            changed = await store.update_version_meta(meta_by_doc)
            await store.wait_search_ready()
            missing_chunks = await store.db.chunks.count_documents({"valid_from": {"$exists": False}})
            elapsed_time = "{:.1f}".format(time.time() - start_time)
            print(f'*판 메타 씀:문서 {len(changed)}개 · 남은 판 필드 없는 청크 {missing_chunks}개 ({elapsed_time}초)')
    finally:
        await store.aclose()

    print('=' * 80)
    return 0
