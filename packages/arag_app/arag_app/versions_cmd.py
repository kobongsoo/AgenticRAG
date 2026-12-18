#----------------------------------------------------------------------
# versions 명령 — 규정 판(버전) 메타 보기 · 채우기 (AR-003)
# - 다시 색인하지 않고(문서 id · 청크 · 임베딩 그대로) documents · chunks 의 판 필드만 계산해서 쓴다
#   => 기능 도입 전에 색인한 DB 에 판 메타를 채울 때(백필), 판 묶음이 어떻게 잡혔는지 볼 때
# - 기본은 보기만 (DB 를 바꾸지 않음), --apply 면 검색 인덱스에 판 필드를 더하고 판 메타를 씀
# - [bong][2026-12-18] AR-004 US2 --summarize : 판마다 바로 앞 판 대비 '개정 요지' (조문 차이 + LLM 한 줄 요약)
#     --summarize           보기만 (LLM 호출, 저장 안 함)
#     --summarize --apply   documents.revision_summary 에 저장 (두 판 본문 해시가 같으면 LLM 없이 건너뜀)
#     --summarize --force   해시가 같아도 다시 만들기
# - 실행 : cd AgenticRAG
#          .venv/bin/python -m arag_app --db agentic_rag_onto versions                     # 보기
#          .venv/bin/python -m arag_app --db agentic_rag_onto versions --as-of 2024-10-01  # 기준일 바꿔 상태 보기
#          .venv/bin/python -m arag_app --db agentic_rag_onto versions --apply             # 채우기
#          .venv/bin/python -m arag_app --db agentic_rag_onto versions --summarize [--apply] [--force]   # 개정 요지
#----------------------------------------------------------------------
import time
from datetime import date

from arag_adapters import MongoIndexStore
from arag_extract.normalize import norm_name, parse_title_meta          # [bong][2026-12-18] AR-004 시행일 미상 판 찾기
from arag_extract.revisions import DEFAULT_MAX_ARTICLES, build_revision_summary, revision_is_fresh   # [bong][2026-12-18] AR-004
from arag_extract.versions import compute_document_versions, previous_version_map, version_status
from arag_graph.block import STATUS_LABEL      # 판 상태 글 (현행 · 대체된 이전 판 …) — 그래프와 같은 표시

__all__ = ["run_versions", "summarize_versions"]

SUMMARY_LLM_CHOICES = ["large", "small"]       # [versions].summary_llm — [graph.build].llm 과 같은 뜻


#----------------------------------------------------------------------
# versions 명령
# -in : config = 설정 dict, args = 명령줄 인자 (apply · as_of · summarize · force)
# -option : store = 저장소 (default=None → 설정으로 MongoIndexStore 만듦, 시험은 가짜 저장소)
# -option : llm = 요지 LLM (default=None → --summarize 에서 요지를 새로 만들 때 설정으로 만듦, 시험은 가짜 LLM)
# -out: exit_code:int = 0=성공
#----------------------------------------------------------------------
async def run_versions(config:dict, args, store=None, llm=None)->int:
    mongo_config = config["mongo"]
    own_store = store is None                             # 여기서 만든 저장소만 닫는다
    if own_store:
        store = MongoIndexStore(uri=mongo_config["uri"], db=mongo_config["db"],
                                vector_index=mongo_config["vector_index"], text_index=mongo_config["text_index"],
                                text_analyzer=mongo_config["text_analyzer"])
    summarize = bool(getattr(args, "summarize", False))   # [bong][2026-12-18] AR-004 (옛 인자 객체에도 안전하게)
    force = bool(getattr(args, "force", False))
    as_of = args.as_of or date.today().isoformat()       # 상태를 볼 기준일 (보기용)
    print('=' * 80)
    # 머리줄 — 무엇을 할지 (--summarize --apply 는 요지만 저장, 판 메타는 안 씀)
    if summarize and args.apply:
        mode_text = "개정 요지(--summarize) 저장(--apply)"
    elif summarize:
        mode_text = "개정 요지(--summarize) 보기만"
    elif args.apply:
        mode_text = "채우기(--apply)"
    else:
        mode_text = "보기만"
    if force:
        mode_text += "  다시 만들기(--force)"
    print(f'*DB:{mongo_config["db"]}  기준일:{as_of}  {mode_text}')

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
                # [bong][2026-12-18] AR-004 저장된 개정 요지 한 줄 (--summarize 가 아닐 때 — 그때는 아래 4) 에서 자세히)
                stored_summary = stored_by_doc.get(doc_id, {}).get("revision_summary")
                if stored_summary and not summarize:
                    print(f'      개정: {stored_summary.get("summary", "")}')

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

        #==============================================================
        # [bong][2026-12-18] AR-004 US2 개정 요지 (--summarize) — 판 메타 채우기(--apply)와 섞지 않음
        #   => --summarize --apply 는 요지만 저장한다 (판 메타 · 검색 인덱스는 versions --apply 로 따로)
        #==============================================================
        if summarize:
            await summarize_versions(config=config, store=store, docs=docs, meta_by_doc=meta_by_doc,
                                     apply=bool(args.apply), force=force, llm=llm)
            print('=' * 80)
            return 0
        #==============================================================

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
        if own_store:
            await store.aclose()

    print('=' * 80)
    return 0


#==============================================================
# [bong][2026-12-18] AR-004 US2 개정 요지 만들기 · 보기 · 저장
#==============================================================

#----------------------------------------------------------------------
# 요지 LLM 만들기 => [versions].summary_llm (large | small), 그래프 구축과 같은 규칙 (kgbuild.make_llm)
# -in : config = 설정 dict
# -out: llm (OpenAICompatLLM)
#----------------------------------------------------------------------
def make_summary_llm(config:dict):
    from .kgbuild import make_llm          # 요지를 새로 만들 때만 필요 → 여기서 import (보기 · 캐시만이면 LLM 을 안 만든다)
    versions_config = config.get("versions", {})
    which = versions_config.get("summary_llm", "large")
    assert which in SUMMARY_LLM_CHOICES, f'versions.summary_llm is wrong:{which}'
    llm, _supports_json_schema = make_llm(config=config, which=which)
    return llm


#----------------------------------------------------------------------
# 시행일 미상 판 찾기 => 제목에서 규정 이름은 나오는데 날짜가 없어 사슬에 못 들어간 문서
# -in : docs = 문서 목록, group_keys = 판 묶음 키 집합
# -out: unknown_by_group:dict = {묶음 키: [doc_id, …]}
#----------------------------------------------------------------------
def _unknown_date_docs(docs:list, meta_by_doc:dict, group_keys:set)->dict:
    unknown_by_group:dict = {}
    for doc in docs:
        doc_id = doc["_id"]
        if (meta_by_doc.get(doc_id) or {}).get("version_group"):
            continue                                           # 이미 사슬 안
        name, effective_date = parse_title_meta(doc.get("title") or "")
        group_key = norm_name(name)
        if effective_date is None and group_key in group_keys:
            unknown_by_group.setdefault(group_key, []).append(doc_id)
    return unknown_by_group


#----------------------------------------------------------------------
# 판 묶음마다 개정 요지 (spec US2 · FR-005 ~ FR-007)
#   1) 묶음마다 시행일 순으로 — 첫 판 · 시행일 미상 판은 이유만 출력
#   2) 두 번째 판부터 두 판 본문 읽기 → 저장된 요지가 그대로 쓸 만하면(앞 판 · 본문 해시 같음) 건너뜀 (--force 면 다시)
#   3) 새로 만들기 (조문 차이 + LLM 한 줄) → 출력, --apply 면 저장
# -in : config, store, docs, meta_by_doc = run_versions 에서 읽은 것
# -in : apply = 저장할지, force = 해시가 같아도 다시 만들지
# -option : llm = 요지 LLM (default=None → 필요할 때 설정으로 만듦)
# -out: stats:dict = {"made", "saved", "skipped_fresh", "first", "unknown", "failed", "llm_calls"}
#----------------------------------------------------------------------
async def summarize_versions(config:dict, store, docs:list, meta_by_doc:dict, apply:bool, force:bool,
                             llm=None)->dict:
    versions_config = config.get("versions", {})
    max_articles = int(versions_config.get("summary_max_articles", DEFAULT_MAX_ARTICLES))
    stats = {"made": 0, "saved": 0, "skipped_fresh": 0, "first": 0, "unknown": 0, "failed": 0, "llm_calls": 0}
    own_llm = False                         # 여기서 만든 LLM 만 닫는다

    # 1) 묶음 · 앞 판 지도 · 문서 행
    previous_by_doc = previous_version_map(meta_by_doc)
    rows_by_group:dict = {}
    for doc_id, meta in meta_by_doc.items():
        if meta.get("version_group"):
            rows_by_group.setdefault(meta["version_group"], []).append((meta["valid_from"], doc_id))
    doc_by_id:dict = {}
    for doc in docs:
        doc_by_id[doc["_id"]] = doc
    unknown_by_group = _unknown_date_docs(docs=docs, meta_by_doc=meta_by_doc, group_keys=set(rows_by_group))
    text_cache:dict = {}                    # 문서 본문 (가운데 판은 두 번 쓰이므로 한 번만 읽기)

    print(f'*개정 요지 — 판 묶음 {len(rows_by_group)}개 · 바뀐 조 상한 {max_articles}개 · '
          f'{"저장(--apply)" if apply else "보기만"}')
    try:
        for group_key in sorted(rows_by_group):
            print(f'  [{group_key}]')
            for valid_from, doc_id in sorted(rows_by_group[group_key]):
                title = doc_by_id.get(doc_id, {}).get("title") or ""
                prev_id = previous_by_doc.get(doc_id)

                # 2-1) 첫 판 — 앞 판이 없어 요지 없음
                if prev_id is None:
                    stats["first"] += 1
                    print(f'    {valid_from} {doc_id}  {title}  — 첫 판 (요지 없음)')
                    continue

                # 2-2) 두 판 본문
                for text_doc_id in [prev_id, doc_id]:
                    if text_doc_id not in text_cache:
                        text_cache[text_doc_id] = await store.document_text(text_doc_id)
                prev_text = text_cache[prev_id]
                cur_text = text_cache[doc_id]

                # 2-3) 저장된 요지가 그대로면 건너뜀 (LLM 0회 — SC-005)
                stored = doc_by_id.get(doc_id, {}).get("revision_summary")
                fresh, stale_reason = revision_is_fresh(stored=stored, prev_id=prev_id, prev_text=prev_text,
                                                        cur_text=cur_text)
                if fresh and not force:
                    stats["skipped_fresh"] += 1
                    print(f'    {valid_from} {doc_id}  {title}  — 저장된 요지 그대로 (건너뜀)')
                    print(f'      개정: {stored.get("summary", "")}')
                    continue

                # 3) 새로 만들기 — LLM 은 처음 필요할 때 만든다
                if llm is None:
                    llm = make_summary_llm(config=config)
                    own_llm = True
                prev_valid_from = (meta_by_doc.get(prev_id) or {}).get("valid_from")
                record, info = await build_revision_summary(llm=llm, prev_id=prev_id, prev_valid_from=prev_valid_from,
                                                            prev_text=prev_text, cur_text=cur_text,
                                                            cur_valid_from=valid_from, max_articles=max_articles,
                                                            model=str(getattr(llm, "model_name", "") or ""))
                stats["llm_calls"] += info["llm_calls"]
                if record is None:
                    stats["failed"] += 1
                    print(f'    {valid_from} {doc_id}  {title}  — {info["reason"]} (요지 없음, 저장 안 함)')
                    continue
                stats["made"] += 1
                # 왜 만들었는지 — 처음 · 다시(앞 판 바뀜 · 본문 바뀜 · 형식 판 바뀜) · --force
                if force:
                    why_text = " (--force 다시 만듦)"
                elif stale_reason == "요지 없음":
                    why_text = " (새로 만듦)"
                else:
                    why_text = f' (다시 만듦: {stale_reason})'
                print(f'    {valid_from} {doc_id}  {title}  — 이전 판({prev_valid_from}) 대비{why_text}')
                print(f'      개정: {record["summary"]}')
                if record.get("addendum_date"):
                    print(f'      부칙 시행일: {record["addendum_date"]} ({record["addendum_source"]})')
                if record.get("note"):
                    print(f'      [info]{record["note"]}')

                # 3-1) 저장
                if apply:
                    if await store.set_revision_summary(doc_id, record):
                        stats["saved"] += 1

            # 시행일 미상 판 — 사슬 밖이라 요지 없음 (이유 출력)
            for unknown_doc_id in unknown_by_group.get(group_key, []):
                stats["unknown"] += 1
                unknown_title = doc_by_id.get(unknown_doc_id, {}).get("title") or ""
                print(f'    ????-??-?? {unknown_doc_id}  {unknown_title}  — 시행일 미상 (사슬 밖, 요지 없음)')
    finally:
        if own_llm and hasattr(llm, "aclose"):
            await llm.aclose()

    print(f'*요지 만듦:{stats["made"]} · 저장:{stats["saved"]} · 그대로(건너뜀):{stats["skipped_fresh"]} · '
          f'첫 판:{stats["first"]} · 시행일 미상:{stats["unknown"]} · 조문 구분 실패:{stats["failed"]} · '
          f'LLM 호출:{stats["llm_calls"]}')
    return stats
#==============================================================
