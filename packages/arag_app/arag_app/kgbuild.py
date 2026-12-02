#----------------------------------------------------------------------
# 온톨로지 그래프 구축 조립기 (온톨로지통합 설계서 5장) — `onto build / status / show / export`
# - 흐름 (build)
#   1) 대상 문서 고르기 : [graph.build] roots · formats (규정만 — 방해 문서 · PDF 매뉴얼 제외)
#   2) 증분          : 문서 content_hash · extract_version 이 같으면 건너뜀 (--force 면 모두)
#   3) 문서마다 추출  : Extract 블록 → 그래프 교체(트랜잭션)
#   4) 후처리 (문서를 가로지르는 일 — 블록이 아니라 조립기가 한다, 설계서 16.8)
#      a. 다른 규정 언급(reg:이름) → 그 규정의 최신판(reg:이름@날짜)으로 합치기
#      b. 버전 연결 : 같은 규정의 판들을 시행일 순으로 SUPERSEDES, 앞 판 · 그 지급기준의 valid_to 채우기,
#                    같은 조항 제목은 CORRESPONDS_TO
#      c. 비슷한 엔티티 합치기 : 같은 타입 · 이름 임베딩 코사인 ≥ merge_cosine · Jev ≥ merge_jev (5.3-3)
#      d. 상충 찾기 : 같은 급부 · 같은 사유인데 지금 유효한 두 규정의 값이 다르면 CONFLICTS_WITH,
#                    조건 문장은 Jev J5 로 (5.4)
#      e. 고아 엔티티 지우기
#   5) 보고 : eval/kg/build_<시각>.json (문서별 수 · 버린 이유 · 합친 쌍 · 상충)
# - 설치 : pip install pyyaml (스키마 읽기)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시 (cli.py 가 부름)
# .venv/bin/python -m arag_app --db agentic_rag_onto onto build
# .venv/bin/python -m arag_app --db agentic_rag_onto onto build --force --doc 경조사
# .venv/bin/python -m arag_app --db agentic_rag_onto onto status
# .venv/bin/python -m arag_app --db agentic_rag_onto onto show 대표이사
# .venv/bin/python -m arag_app --db agentic_rag_onto onto export --out eval/kg/kg_v0.jsonl
#--------------------------------------------------------------------------------
import json
import math
import os
import re
import time
from datetime import date, timedelta

import yaml      # pip install PyYAML

from arag_adapters import BgeEmbedder, JevHttpDecider, MongoGraphStore, OpenAICompatLLM
from arag_extract import Extract, ExtractConfig, ExtractInput, ExtractSection
from arag_extract.block import PROMPT_VERSION as EXTRACT_PROMPT_VERSION   # 프롬프트 판 (바뀌면 다시 추출)

__all__ = ["load_schema", "run_build", "run_status", "run_show", "run_export",
           "resolve_regulation_refs", "link_versions", "find_amount_conflicts"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
SHARED_TYPES = ["Benefit", "Event", "EligibleGroup", "Role", "Document"]   # 문서를 넘어 합칠 수 있는 타입 (5.3-4)
MERGE_QUESTION = "두 이름은 회사 규정에서 같은 대상을 가리키는가?"
CONFLICT_QUESTION = "두 규정 조건은 서로 어긋나는가 (동시에 지킬 수 없는가)?"
MAX_CONDITION_PAIRS = 60       # 조건 상충 판정(Jev) 상한 — 쌍이 많아지면 앞에서부터만


#======================================================================
# 공통
#======================================================================

#----------------------------------------------------------------------
# 스키마 읽기 (YAML) — 경로는 설정 폴더 기준
# -in : config = 설정 dict
# -out: schema:dict
#----------------------------------------------------------------------
def load_schema(config:dict)->dict:
    schema_path = config["graph"]["build"]["schema"]
    if not os.path.isabs(schema_path):
        schema_path = os.path.join(config["_root"], schema_path)
    with open(schema_path, encoding="utf-8") as f:
        schema = yaml.safe_load(f)
    assert "classes" in schema and "relations" in schema, f'schema is wrong:{schema_path}'
    return schema


#----------------------------------------------------------------------
# 그래프 저장소 만들기
#----------------------------------------------------------------------
def make_store(config:dict)->MongoGraphStore:
    graph_config = config["graph"]
    return MongoGraphStore(uri=config["mongo"]["uri"], db=config["mongo"]["db"],
                           entities=graph_config["entities"], relations=graph_config["relations"])


#----------------------------------------------------------------------
# 추출용 LLM 만들기 => large = 27B (MTP 켠 서버는 json_schema 못 받음), small = 4B (json_schema 됨)
# -in : config, which = 'large' | 'small'
# -out: (llm, supports_json_schema:bool)
#----------------------------------------------------------------------
def make_llm(config:dict, which:str):
    assert which in ["large", "small"], f'llm is wrong:{which}'
    if which == "large":
        llm_config = config["llm"]
        name = "qwen_large"
    else:
        llm_config = config["llm_small"]
        name = "qwen_small"
    supports_json_schema = bool(llm_config.get("json_schema", False))
    llm = OpenAICompatLLM(url=llm_config["url"], model=llm_config["model"],
                          concurrency=llm_config.get("concurrency", 2), temperature=0.0,
                          supports_json_schema=supports_json_schema,
                          timeout_sec=llm_config.get("timeout_sec", 300), name=name)
    return llm, supports_json_schema


#----------------------------------------------------------------------
# 날짜 하루 전 ('2025-04-01' → '2025-03-31'), 형식이 틀리면 None
#----------------------------------------------------------------------
def day_before(date_text:str):
    try:
        year, month, day = [int(part) for part in date_text.split("-")]
        return (date(year, month, day) - timedelta(days=1)).isoformat()
    except (ValueError, AttributeError):
        return None


#----------------------------------------------------------------------
# 코사인 유사도
#----------------------------------------------------------------------
def cosine(vector_a:list, vector_b:list)->float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for value_a, value_b in zip(vector_a, vector_b):
        dot += value_a * value_b
        norm_a += value_a * value_a
        norm_b += value_b * value_b
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


#======================================================================
# build — 문서마다 추출
#======================================================================

#----------------------------------------------------------------------
# 그래프 구축
# -in : config, args (force · doc · limit · llm · no_post)
# -out: exit_code:int = 0=성공, 1=실패 문서 있음
#----------------------------------------------------------------------
async def run_build(config:dict, args)->int:
    print('=' * 80)
    start_time = time.time()
    build_config = config["graph"]["build"]
    schema = load_schema(config)
    extract_version = f'{build_config["extract_version"]}+{EXTRACT_PROMPT_VERSION}'   # 프롬프트가 바뀌면 다시 추출
    llm_which = args.llm or build_config.get("llm", "large")

    store = make_store(config)
    llm, supports_json_schema = make_llm(config=config, which=llm_which)
    extract_config = ExtractConfig(max_group_tokens=build_config.get("max_group_tokens", 1500),
                                   max_tokens=build_config.get("max_tokens", 2500),
                                   use_json_schema=supports_json_schema)
    block = Extract(llm=llm, cfg=extract_config)
    report:dict = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "db": config["mongo"]["db"],
                   "llm": llm.model_name, "extract_version": extract_version, "docs": [], "post": {}}
    failed = 0
    try:
        await store.ensure_schema()

        # 1) 대상 문서 · 증분
        docs = await store.list_source_documents(roots=build_config["roots"], formats=build_config["formats"])
        states = await store.doc_states()
        targets = select_targets(docs=docs, states=states, extract_version=extract_version, args=args)
        print(f'*DB:{config["mongo"]["db"]}  LLM:{llm.model_name}  판:{extract_version}')
        print(f'*대상 문서 {len(docs)}개 → 추출 {len(targets)}개 (나머지는 그대로)')

        # 2) 문서마다 추출
        for position, doc in enumerate(targets):
            doc_report = await extract_one(store=store, block=block, doc=doc, schema=schema,
                                           extract_version=extract_version)
            report["docs"].append(doc_report)
            if doc_report["status"] == "error":
                failed += 1
            elapsed_min = (time.time() - start_time) / 60
            print(f'\t[{position + 1}/{len(targets)}] {doc_report["status"]} 엔티티 {doc_report.get("entities", 0)} · '
                  f'관계 {doc_report.get("relations", 0)} · 버림 {doc_report.get("rejected", 0)} · '
                  f'{doc_report.get("ms", 0) / 1000:.0f}초 (경과 {elapsed_min:.1f}분)  {doc["path"]}', flush=True)

        # 3) 색인에서 빠진 문서의 그래프 지우기
        doc_ids = {doc["_id"] for doc in docs}
        for state_doc_id in states:
            if state_doc_id not in doc_ids:
                await store.remove_doc_graph(state_doc_id)
                print(f'\t그래프 지움 (색인에 없음): {state_doc_id}')

        # 4) 후처리
        if not args.no_post:
            report["post"] = await post_process(config=config, store=store)
        report["counts"] = await store.counts()
    finally:
        await llm.aclose()
        await store.aclose()

    # 5) 보고
    report["elapsed_s"] = round(time.time() - start_time, 1)
    report_path = save_report(config=config, report=report)
    print('-' * 80)
    print(f'*그래프:{report.get("counts")}')
    print(f'*후처리:{ {key: (len(value) if isinstance(value, list) else value) for key, value in report["post"].items()} }')
    print(f'*보고:{report_path}  전체 {report["elapsed_s"]}초')
    print('=' * 80)
    if failed > 0:
        return 1
    return 0


#----------------------------------------------------------------------
# 추출할 문서 고르기 => --doc 글자 포함, 증분(해시 · 판 같으면 건너뜀), --limit
# -in : docs, states, extract_version, args
# -out: targets:list
#----------------------------------------------------------------------
def select_targets(docs:list, states:dict, extract_version:str, args)->list:
    targets:list = []
    for doc in docs:
        if args.doc and args.doc not in doc["path"]:
            continue
        state = states.get(doc["_id"])
        is_same = (state is not None and state.get("doc_hash") == doc.get("content_hash")
                   and state.get("extract_version") == extract_version and state.get("status") != "error")
        if is_same and not args.force:
            continue
        targets.append(doc)
    if args.limit and args.limit > 0:
        targets = targets[:args.limit]
    return targets


#----------------------------------------------------------------------
# 문서 하나 추출 → 그래프 교체
# -in : store, block = Extract, doc = documents 행, schema, extract_version
# -out: doc_report:dict = {"doc_id", "path", "status", "regulation", "entities", "relations", "rejected", "reject_reasons", …}
#----------------------------------------------------------------------
async def extract_one(store:MongoGraphStore, block:Extract, doc:dict, schema:dict, extract_version:str)->dict:
    doc_report:dict = {"doc_id": doc["_id"], "path": doc["path"], "status": "ok"}
    sections = await store.load_doc_sections(doc["_id"])
    extract_input = ExtractInput(doc_id=doc["_id"], doc_title=doc.get("title", ""), doc_path=doc["path"],
                                 sections=[ExtractSection(**section) for section in sections], ontology=schema)
    try:
        output = await block.run(extract_input)
    except Exception as e:
        print(f'[error]extract_one=>{doc["path"]}:{e}')
        doc_report.update({"status": "error", "error": str(e)[:300]})
        return doc_report

    # 그래프 교체 (엔티티 dict 는 id 칸, 관계 dict 는 계약 모양 그대로)
    entities = [entity.model_dump() for entity in output.entities]
    relations = [relation.model_dump() for relation in output.relations]
    state = {"doc_hash": doc.get("content_hash"), "extract_version": extract_version, "status": output.status,
             "path": doc["path"], "regulation": output.regulation, "entities": len(entities),
             "relations": len(relations), "rejected": len(output.rejected)}
    await store.replace_doc_graph(doc_id=doc["_id"], entities=entities, relations=relations, state=state)
    await store.refresh_doc_only_entities(doc_id=doc["_id"], entities=entities)

    # 보고 — 버린 이유별 수 + 버린 항목 (검수용)
    reject_reasons:dict = {}
    for rejected_item in output.rejected:
        reason = rejected_item["reason"].split(":")[0]
        reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
    doc_report.update({"status": output.status, "degraded": output.degraded, "regulation": output.regulation,
                       "groups": output.groups, "entities": len(entities), "relations": len(relations),
                       "rejected": len(output.rejected), "reject_reasons": reject_reasons,
                       "rejected_items": output.rejected, "llm_calls": output.llm_calls,
                       "tokens_out": output.tokens_out, "ms": output.timings_ms.get("extract", 0)})
    return doc_report


#----------------------------------------------------------------------
# 보고 저장 => eval/kg/build_<시각>.json
# -out: path:str
#----------------------------------------------------------------------
def save_report(config:dict, report:dict)->str:
    kg_dir = os.path.join(os.path.dirname(config["eval"]["runs_dir"]), "kg")
    os.makedirs(kg_dir, exist_ok=True)
    path = os.path.join(kg_dir, f'build_{time.strftime("%Y%m%d_%H%M%S")}.json')
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    return path


#======================================================================
# 후처리 (문서를 가로지르는 일)
#======================================================================

#----------------------------------------------------------------------
# 후처리 a~e
# -in : config, store
# -out: post:dict = {"reg_refs": [...], "supersedes": [...], "merged": [...], "conflicts": [...], "pruned": n}
#----------------------------------------------------------------------
async def post_process(config:dict, store:MongoGraphStore)->dict:
    build_config = config["graph"]["build"]
    post:dict = {}

    # a) 다른 규정 언급 → 최신판
    regulations = await store.all_entities(types=["Regulation"])
    post["reg_refs"] = []
    for keep_id, drop_id in resolve_regulation_refs(regulations):
        await store.merge_entities(keep_id=keep_id, drop_id=drop_id)
        post["reg_refs"].append([drop_id, keep_id])

    # b) 버전 연결
    regulations = await store.all_entities(types=["Regulation"])
    articles = await store.all_entities(types=["Article"])
    derived, valid_to_by_reg = link_versions(regulations=regulations, articles=articles)
    for reg_id, valid_to in valid_to_by_reg.items():
        await store.set_entity_props(reg_id, {"valid_to": valid_to})
    rules = await store.all_entities(types=["BenefitRule"])
    for rule in rules:
        rule_valid_to = valid_to_by_reg.get(rule.get("props", {}).get("reg_id"))
        await store.set_entity_props(rule["id"], {"valid_to": rule_valid_to})
    post["supersedes"] = [[relation["s"], relation["o"]] for relation in derived if relation["p"] == "SUPERSEDES"]

    # c) 비슷한 엔티티 합치기 (임베딩 · Jev 가 있을 때)
    post["merged"] = []
    if build_config.get("merge", True):
        post["merged"] = await merge_similar(config=config, store=store)

    # d) 상충 찾기 — 값(규칙) + 조건 문장(Jev)
    entities = await store.all_entities()
    relations = await store.all_relations()
    amount_conflicts = find_amount_conflicts(entities=entities, relations=relations)
    condition_conflicts = await find_condition_conflicts(config=config, entities=entities, relations=relations)
    derived.extend(amount_conflicts)
    derived.extend(condition_conflicts)
    post["conflicts"] = [[relation["s"], relation["o"], relation.get("q", {})] for relation in amount_conflicts + condition_conflicts]
    await store.replace_derived(derived)

    # e) 고아 엔티티
    post["pruned"] = await store.prune_orphans()
    return post


#----------------------------------------------------------------------
# a) 다른 규정 언급(reg:이름) → 같은 이름의 최신판(reg:이름@날짜) 짝
# -in : regulations = Regulation 엔티티 목록
# -out: pairs:list = [(keep_id, drop_id), …]
#----------------------------------------------------------------------
def resolve_regulation_refs(regulations:list)->list:
    # 이름 → 판 목록 (시행일, id)
    versions_by_name:dict = {}
    for regulation in regulations:
        if "@" not in regulation["id"]:
            continue
        name_part, _, effective_date = regulation["id"][len("reg:"):].partition("@")
        # [bong][2026-12-02] 시행일을 모르는 판은 버전 사슬에 넣지 않는다
        #   => 'unknown' 이 날짜보다 뒤로 정렬되어 "모르는 판이 2020 판을 대체" 로 거꾸로 이어졌다 (취업규칙)
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", effective_date):
            continue
        versions_by_name.setdefault(name_part, []).append((effective_date, regulation["id"]))

    pairs:list = []
    for regulation in regulations:
        if "@" in regulation["id"]:
            continue
        name_part = regulation["id"][len("reg:"):]
        # 이름이 같거나, 한쪽이 다른 쪽을 품는 판 (예: '출장여비규정' ↔ '출장여비')
        candidates:list = []
        for version_name, versions in versions_by_name.items():
            is_match = version_name == name_part or version_name in name_part or name_part in version_name
            if is_match and len(name_part) >= 2:
                candidates.extend(versions)
        if len(candidates) == 0:
            continue
        latest_id = sorted(candidates)[-1][1]            # 시행일이 가장 늦은 판
        pairs.append((latest_id, regulation["id"]))
    return pairs


#----------------------------------------------------------------------
# b) 버전 연결 => 같은 규정 이름의 판들을 시행일 순으로 잇고, 앞 판의 valid_to = 다음 판 시행일 전날
# -in : regulations = Regulation 엔티티 목록, articles = Article 엔티티 목록
# -out: (derived:list = SUPERSEDES · CORRESPONDS_TO 관계 dict, valid_to_by_reg:dict = {reg_id: valid_to|None})
#----------------------------------------------------------------------
def link_versions(regulations:list, articles:list):
    versions_by_name:dict = {}
    for regulation in regulations:
        if "@" not in regulation["id"]:
            continue
        name_part, _, effective_date = regulation["id"][len("reg:"):].partition("@")
        # [bong][2026-12-02] 시행일을 모르는 판은 버전 사슬에 넣지 않는다
        #   => 'unknown' 이 날짜보다 뒤로 정렬되어 "모르는 판이 2020 판을 대체" 로 거꾸로 이어졌다 (취업규칙)
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", effective_date):
            continue
        versions_by_name.setdefault(name_part, []).append((effective_date, regulation["id"]))

    # 조항 — 규정 판 id → {제목: 조항 id}
    articles_by_reg:dict = {}
    for article in articles:
        reg_id, _, title_part = article["id"][len("art:"):].rpartition(":")
        articles_by_reg.setdefault(reg_id, {})[title_part] = article["id"]

    derived:list = []
    valid_to_by_reg:dict = {}
    for name_part, versions in versions_by_name.items():
        versions.sort()
        for position, (effective_date, reg_id) in enumerate(versions):
            is_latest = position == len(versions) - 1
            if is_latest:
                valid_to_by_reg[reg_id] = None
                continue
            next_date, next_id = versions[position + 1]
            valid_to_by_reg[reg_id] = day_before(next_date)
            derived.append({"s": next_id, "p": "SUPERSEDES", "o": reg_id, "q": {}, "source": "derived"})
            # 같은 조항 제목 → CORRESPONDS_TO (새 판 → 앞 판)
            old_articles = articles_by_reg.get(reg_id, {})
            new_articles = articles_by_reg.get(next_id, {})
            for title_part, new_article_id in new_articles.items():
                if title_part in old_articles:
                    derived.append({"s": new_article_id, "p": "CORRESPONDS_TO", "o": old_articles[title_part],
                                    "q": {}, "source": "derived"})
    return derived, valid_to_by_reg


#----------------------------------------------------------------------
# c) 비슷한 엔티티 합치기 (5.3-3) => 같은 타입 안에서 이름 임베딩 코사인 ≥ merge_cosine 인 쌍을 Jev 로 확인
# -in : config, store
# -out: merged:list = [[keep_id, drop_id, cosine, p], …]
#----------------------------------------------------------------------
async def merge_similar(config:dict, store:MongoGraphStore)->list:
    build_config = config["graph"]["build"]
    embed_config = config["embed"]
    embedder = BgeEmbedder(url=embed_config["url"], model=embed_config["model"], dim=embed_config["dim"],
                           batch=embed_config["batch"], timeout_sec=embed_config["timeout_sec"])
    decider = JevHttpDecider(url=config["jev"]["url"], model=config["jev"]["model"])
    merged:list = []
    try:
        entities = await store.all_entities(types=SHARED_TYPES)
        # 1) 이름 임베딩 (2단계 엔티티 연결에도 쓰므로 저장)
        texts = [entity_text(entity) for entity in entities]
        vectors = await embedder.embed(texts) if len(texts) > 0 else []
        await store.set_embeddings({entity["id"]: vector for entity, vector in zip(entities, vectors)})

        # 2) 후보 쌍 → Jev 확인 → 합치기 (합친 것은 다시 보지 않음)
        dropped:set = set()
        for index_a in range(len(entities)):
            for index_b in range(index_a + 1, len(entities)):
                entity_a = entities[index_a]
                entity_b = entities[index_b]
                is_candidate = (entity_a["type"] == entity_b["type"] and entity_a["id"] not in dropped
                                and entity_b["id"] not in dropped)
                if not is_candidate:
                    continue
                similarity = cosine(vectors[index_a], vectors[index_b])
                if similarity < build_config.get("merge_cosine", 0.92):
                    continue
                state = f'A: {entity_text(entity_a)}\nB: {entity_text(entity_b)}'
                decision = await decider.yesno(state=state, question=MERGE_QUESTION)
                if (decision.p_true or 0.0) < build_config.get("merge_jev", 0.7):
                    continue
                keep, drop = choose_keep(entity_a, entity_b)
                await store.merge_entities(keep_id=keep["id"], drop_id=drop["id"])
                dropped.add(drop["id"])
                merged.append([keep["id"], drop["id"], round(similarity, 3), round(decision.p_true, 3)])
    finally:
        await embedder.aclose()
        await decider.aclose()
    return merged


#----------------------------------------------------------------------
# 엔티티 → 임베딩 · 판단용 글 ('타입 이름 (별칭1, 별칭2)')
#----------------------------------------------------------------------
def entity_text(entity:dict)->str:
    other_names = [alias for alias in (entity.get("aliases") or []) if alias != entity.get("name")]
    text = f'{entity["type"]} {entity.get("name", "")}'
    if other_names:
        text += f' ({", ".join(other_names[:5])})'
    return text


#----------------------------------------------------------------------
# 합칠 때 남길 쪽 => 문서가 많은 쪽, 같으면 id 가 짧은 쪽
#----------------------------------------------------------------------
def choose_keep(entity_a:dict, entity_b:dict):
    docs_a = len(entity_a.get("doc_ids") or [])
    docs_b = len(entity_b.get("doc_ids") or [])
    if docs_a != docs_b:
        if docs_a > docs_b:
            return entity_a, entity_b
        return entity_b, entity_a
    if len(entity_a["id"]) <= len(entity_b["id"]):
        return entity_a, entity_b
    return entity_b, entity_a


#----------------------------------------------------------------------
# d-1) 값 상충 (규칙) => 같은 급부 · 같은 사유의 지급기준이 지금 유효한 서로 다른 규정에서 같은 단위 · 다른 값
# -in : entities = 엔티티 전부, relations = 관계 전부
# -out: conflicts:list = CONFLICTS_WITH 관계 dict 목록 (s · o = 지급기준 id)
#----------------------------------------------------------------------
def find_amount_conflicts(entities:list, relations:list)->list:
    entity_by_id = {entity["id"]: entity for entity in entities}
    rule_info = collect_rule_info(entity_by_id=entity_by_id, relations=relations)

    conflicts:list = []
    seen_pairs:set = set()
    rule_ids = sorted(rule_info.keys())
    for index_a in range(len(rule_ids)):
        for index_b in range(index_a + 1, len(rule_ids)):
            info_a = rule_info[rule_ids[index_a]]
            info_b = rule_info[rule_ids[index_b]]
            is_comparable = (info_a["current"] and info_b["current"] and info_a["reg_name"] != info_b["reg_name"]
                             and len(info_a["benefits"] & info_b["benefits"]) > 0
                             and len(info_a["events"] & info_b["events"]) > 0)
            if not is_comparable:
                continue
            for unit, value_a in info_a["amounts"].items():
                value_b = info_b["amounts"].get(unit)
                if value_b is None or value_a == value_b:
                    continue
                pair = (rule_ids[index_a], rule_ids[index_b], unit)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                conflicts.append({"s": rule_ids[index_a], "p": "CONFLICTS_WITH", "o": rule_ids[index_b],
                                  "q": {"kind": "amount", "unit": unit, "a": value_a, "b": value_b}, "source": "derived"})
    return conflicts


#----------------------------------------------------------------------
# 지급기준마다 비교 정보 모으기
# -out: rule_info:dict = {rule_id: {"reg_name", "current", "benefits": set, "events": set, "amounts": {unit: value}}}
#----------------------------------------------------------------------
def collect_rule_info(entity_by_id:dict, relations:list)->dict:
    rule_info:dict = {}
    for entity_id, entity in entity_by_id.items():
        if entity["type"] != "BenefitRule":
            continue
        props = entity.get("props") or {}
        reg_id = props.get("reg_id", "")
        reg_name = reg_id[len("reg:"):].split("@")[0]
        rule_info[entity_id] = {"reg_name": reg_name, "current": props.get("valid_to") is None,
                                "benefits": set(), "events": set(), "amounts": {}}

    for relation in relations:
        subject_id = relation["s"]
        object_id = relation["o"]
        #-------------------------------------------------------------------
        if relation["p"] == "HAS_RULE" and object_id in rule_info:
            rule_info[object_id]["benefits"].add(subject_id)
        #-------------------------------------------------------------------
        elif relation["p"] == "TRIGGERED_BY" and subject_id in rule_info:
            rule_info[subject_id]["events"].add(object_id)
        #-------------------------------------------------------------------
        elif relation["p"] == "HAS_AMOUNT" and subject_id in rule_info:
            amount = entity_by_id.get(object_id)
            if amount is not None:
                amount_props = amount.get("props") or {}
                rule_info[subject_id]["amounts"][amount_props.get("unit")] = amount_props.get("value")
    return rule_info


#----------------------------------------------------------------------
# d-2) 조건 문장 상충 (Jev J5) => 같은 급부에 걸린 조건 중 지금 유효한 서로 다른 규정의 쌍
# -in : config, entities, relations
# -out: conflicts:list = CONFLICTS_WITH 관계 dict 목록 (s · o = 조건 id)
#----------------------------------------------------------------------
async def find_condition_conflicts(config:dict, entities:list, relations:list)->list:
    entity_by_id = {entity["id"]: entity for entity in entities}
    rule_info = collect_rule_info(entity_by_id=entity_by_id, relations=relations)
    regulation_valid = {entity["id"]: (entity.get("props") or {}).get("valid_to") is None
                        for entity in entities if entity["type"] == "Regulation"}
    doc_reg = {(entity.get("props") or {}).get("doc_id"): entity["id"] for entity in entities if entity["type"] == "Regulation"}

    # 급부 → [(조건 id, 규정 id)]
    conditions_by_benefit:dict = {}
    for relation in relations:
        if relation["p"] not in ["HAS_CONDITION", "EXCLUDES"]:
            continue
        condition = entity_by_id.get(relation["o"])
        if condition is None:
            continue
        reg_id = doc_reg.get(relation.get("doc_id"), "")
        if not regulation_valid.get(reg_id, False):
            continue
        benefits:set = set()
        if relation["s"] in rule_info:
            benefits = rule_info[relation["s"]]["benefits"]
        elif entity_by_id.get(relation["s"], {}).get("type") == "Benefit":
            benefits = {relation["s"]}
        for benefit_id in benefits:
            conditions_by_benefit.setdefault(benefit_id, []).append((relation["o"], reg_id))

    # 서로 다른 규정의 조건 쌍
    pairs:list = []
    for benefit_id, items in conditions_by_benefit.items():
        for index_a in range(len(items)):
            for index_b in range(index_a + 1, len(items)):
                is_other_reg = items[index_a][1].split("@")[0] != items[index_b][1].split("@")[0]
                if is_other_reg and items[index_a][0] != items[index_b][0]:
                    pairs.append((benefit_id, items[index_a][0], items[index_b][0]))
    if len(pairs) == 0:
        return []

    threshold = config["jev"]["thresholds"].get("conflict", 0.6)
    decider = JevHttpDecider(url=config["jev"]["url"], model=config["jev"]["model"])
    conflicts:list = []
    try:
        for benefit_id, condition_a, condition_b in pairs[:MAX_CONDITION_PAIRS]:
            text_a = (entity_by_id[condition_a].get("props") or {}).get("text") or entity_by_id[condition_a]["name"]
            text_b = (entity_by_id[condition_b].get("props") or {}).get("text") or entity_by_id[condition_b]["name"]
            state = f'급부: {entity_by_id.get(benefit_id, {}).get("name", benefit_id)}\n조건 A: {text_a}\n조건 B: {text_b}'
            decision = await decider.yesno(state=state, question=CONFLICT_QUESTION)
            if (decision.p_true or 0.0) >= threshold:
                conflicts.append({"s": condition_a, "p": "CONFLICTS_WITH", "o": condition_b,
                                  "q": {"kind": "condition", "benefit": benefit_id, "p": round(decision.p_true, 3)},
                                  "source": "derived"})
    finally:
        await decider.aclose()
    return conflicts


#======================================================================
# status · show · export
#======================================================================

#----------------------------------------------------------------------
# 그래프 현황
#----------------------------------------------------------------------
async def run_status(config:dict)->int:
    store = make_store(config)
    try:
        counts = await store.counts()
        states = await store.doc_states()
    finally:
        await store.aclose()
    print('=' * 80)
    print(f'*DB:{config["mongo"]["db"]}  엔티티 {counts["entities"]} · 관계 {counts["relations"]} · 문서 {counts["docs"]}')
    print(f'*타입별:{counts["by_type"]}')
    print(f'*관계별:{counts["by_predicate"]}')
    for state in sorted(states.values(), key=lambda row: row.get("path", "")):
        regulation = state.get("regulation") or {}
        print(f'\t{state.get("status")} 엔티티 {state.get("entities")} · 관계 {state.get("relations")} · '
              f'버림 {state.get("rejected")}  {regulation.get("id", "")}  {state.get("path", "")}')
    print('=' * 80)
    return 0


#----------------------------------------------------------------------
# 엔티티 보기 (검수용) => id · 이름 · 별칭에 글자가 들어간 엔티티와 그 이웃
# -in : config, query = '대표이사'
#----------------------------------------------------------------------
async def run_show(config:dict, query:str)->int:
    assert query, f'query is empty'
    store = make_store(config)
    try:
        pattern = re.compile(re.escape(query))
        matched:list = []
        for entity in await store.all_entities():
            names = [entity["id"], entity.get("name", "")] + list(entity.get("aliases") or [])
            if any(pattern.search(name) for name in names):
                matched.append(entity)
        for entity in matched[:10]:
            print('=' * 80)
            print(f'{entity["id"]}  [{entity["type"]}]  {entity.get("name", "")}')
            print(f'\t속성:{entity.get("props")}  별칭:{entity.get("aliases")}  문서:{len(entity.get("doc_ids") or [])}')
            for relation in await store.neighbors([entity["id"]], limit=50):
                arrow = f'{relation["s"]} -{relation["p"]}{relation.get("q") or ""}-> {relation["o"]}'
                print(f'\t{arrow}\n\t\t"{relation.get("quote", "")}" ({relation.get("source")})')
        print(f'*찾은 엔티티 {len(matched)}개 (앞 10개만 보임)')
    finally:
        await store.aclose()
    return 0


#----------------------------------------------------------------------
# 내보내기 (검수 · 정답 그래프 만들기용) => jsonl 한 줄에 엔티티 또는 관계 하나
# -in : config, out_path = 'eval/kg/kg_v0.jsonl'
#----------------------------------------------------------------------
async def run_export(config:dict, out_path:str)->int:
    assert out_path, f'out_path is empty'
    store = make_store(config)
    try:
        entities = await store.all_entities()
        relations = await store.all_relations()
    finally:
        await store.aclose()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for entity in entities:
            entity.pop("_id", None)
            f.write(json.dumps({"kind": "entity", **entity}, ensure_ascii=False, default=str) + "\n")
        for relation in relations:
            f.write(json.dumps({"kind": "relation", **relation}, ensure_ascii=False, default=str) + "\n")
    print(f'*내보냄: 엔티티 {len(entities)} · 관계 {len(relations)} → {out_path}')
    return 0
