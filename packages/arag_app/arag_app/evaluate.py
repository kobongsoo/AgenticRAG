#----------------------------------------------------------------------
# 평가 (설계서 11장) — 2단계 기본선(simple 경로) 측정
# - run    : 평가셋을 돌려 문항마다 결과를 eval/runs/<이름>.jsonl 에 한 줄씩 (끊겨도 이어서)
# - report : 결과 파일 → 지표 (정답 문서@10 · MRR · 근거 포함률 · 거절 · 시간 · 호출 수)
# - search : 검색 방식 비교 (벡터 · 전문 · 혼합 1:1 · 2:1 × 리랭커 유무) — 생성 없이 (11.3-5-1)
# - packets / score : Answer Correctness — DecideRAG eval/ac.py 와 같은 방식
#     사실 F1 (Claude 판정, eval/ac/packets → verdicts) × 0.75 + 코사인(답, 정답) × 0.25
#     => DecideRAG 는 코사인에 e5-small-ko 를 썼다. 이 Mac 에는 없어 BGE-m3-ko 로 잰다 (차이는 결과 문서에 적음)
# - 평가셋 문항의 doc_paths("doc/…") 를 색인 documents.path("dataset/doc/…") 와 맞춰 정답 문서를 찾는다
# - 근거 포함률 = 정답 근거 인용문이 글 안에 들어 있는 비율 (DecideRAG evidence_ratio 와 같은 규칙)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시 (cli.py 가 부름)
# .venv/bin/python -m arag_app eval run --set v2 --name base
# .venv/bin/python -m arag_app eval report --name base
# .venv/bin/python -m arag_app eval search --set mismatch --name search_mismatch
#--------------------------------------------------------------------------------
import json
import math
import os
import random
import time

from pymongo import MongoClient     # pip install pymongo

from arag_adapters import BgeEmbedder
from arag_core.textutil import normalize_for_match

from .pipeline import Pipeline, make_query_text

__all__ = ["run_eval", "report", "run_search_compare", "make_packets", "score_ac", "SEARCH_VARIANTS"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
TYPES = ["single", "multi", "reasoning"]
W_FACT = 0.75           # Answer Correctness 사실 F1 비중 (RAGAS, DecideRAG 와 같음)
W_SIM = 0.25            # 코사인 비중

# 검색 비교 방식 (이름 → 덮어쓸 retrieve 설정)
SEARCH_VARIANTS = {
    "text":            {"mode": "text", "use_rerank": False},
    "vector":          {"mode": "vector", "use_rerank": False},
    "hybrid_1_1":      {"mode": "hybrid", "weights": {"vec": 1.0, "txt": 1.0}, "use_rerank": False},
    "hybrid_2_1":      {"mode": "hybrid", "weights": {"vec": 2.0, "txt": 1.0}, "use_rerank": False},
    "vector+rerank":   {"mode": "vector", "use_rerank": True},
    "hybrid_1_1+rerank": {"mode": "hybrid", "weights": {"vec": 1.0, "txt": 1.0}, "use_rerank": True},
    "hybrid_2_1+rerank": {"mode": "hybrid", "weights": {"vec": 2.0, "txt": 1.0}, "use_rerank": True},
}


#======================================================================
# 공통 — 평가셋 · 정답 문서 · 점수
#======================================================================

#----------------------------------------------------------------------
# jsonl 읽기
# -in : path
# -out: rows:list
#----------------------------------------------------------------------
def read_jsonl(path:str)->list:
    rows:list = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


#----------------------------------------------------------------------
# 평가셋 읽기 => mismatch 는 근거 · 답할 수 있음을 같은 id 의 v2 문항에서 가져온다
# -in : config, set_name = 'v2' | 'mismatch'
# -out: items:list
#----------------------------------------------------------------------
def load_items(config:dict, set_name:str)->list:
    v2_items = read_jsonl(config["eval"]["evalset_v2"])
    if set_name == "v2":
        return v2_items

    v2_by_id = {item["id"]: item for item in v2_items}          # id → v2 문항
    items:list = []
    for item in read_jsonl(config["eval"]["evalset_mismatch"]):
        source = v2_by_id.get(item["id"], {})
        merged = dict(item)
        merged["history"] = []                                   # 맥락은 질문 안에 녹아 있음
        merged["answerable"] = True
        merged["evidence"] = source.get("evidence", [])
        merged["reference"] = source.get("reference", "")
        items.append(merged)
    return items


#----------------------------------------------------------------------
# 색인 documents 의 doc_id → path (프로젝트 기준 상대경로)
# -in : config
# -out: path_by_doc_id:dict
#----------------------------------------------------------------------
def load_doc_paths(config:dict)->dict:
    client = MongoClient(config["mongo"]["uri"])
    path_by_doc_id:dict = {}
    for row in client[config["mongo"]["db"]].documents.find({}, {"path": 1}):
        path_by_doc_id[row["_id"]] = row.get("path", "")
    client.close()
    return path_by_doc_id


#----------------------------------------------------------------------
# 근거 포함률 => 인용문 중 글 목록 안에 들어 있는 비율 (문서에 없는 질문 · 근거 없음은 None)
# -in : item = 평가 문항, texts = ['근거 글', …]
# -out: ratio:float|None
#----------------------------------------------------------------------
def evidence_ratio(item:dict, texts:list):
    quotes = item.get("evidence") or []
    if not item.get("answerable", True) or len(quotes) == 0:
        return None
    normalized_texts = [normalize_for_match(text) for text in texts]     # 비교용으로 정리한 글
    found = 0
    for quote in quotes:
        normalized_quote = normalize_for_match(quote["quote"])
        for text in normalized_texts:
            if normalized_quote in text:
                found += 1
                break
    return found / len(quotes)


#----------------------------------------------------------------------
# 검색 결과 점수 => 정답 문서@10 · 역순위 · 근거 포함률@10 · 방해 문서 수
# -in : item, hits = [{"doc_id","text"}, …] (순위 순), path_by_doc_id, config
# -out: scores:dict
#----------------------------------------------------------------------
def score_hits(item:dict, hits:list, path_by_doc_id:dict, config:dict)->dict:
    doc_prefix = config["eval"]["doc_prefix"]
    distractor_prefix = config["eval"]["distractor_prefix"]
    gold_paths = {doc_prefix + path for path in item.get("doc_paths", [])}   # 정답 문서 경로들

    first_rank = None
    distractor_count = 0
    for position, hit in enumerate(hits):
        hit_path = path_by_doc_id.get(hit["doc_id"], "")
        if hit_path in gold_paths and first_rank is None:
            first_rank = position + 1
        if hit_path.startswith(distractor_prefix):
            distractor_count += 1

    scores = {"distractors": distractor_count}
    if len(gold_paths) == 0:
        return scores
    scores["doc_hit"] = 1 if first_rank is not None else 0
    scores["rr"] = 1.0 / first_rank if first_rank is not None else 0.0
    hit_texts = [hit["text"] for hit in hits]                   # 검색된 청크 글
    scores["evidence_hits"] = evidence_ratio(item, hit_texts)
    return scores


#----------------------------------------------------------------------
# 평균 (None 은 뺌)
#----------------------------------------------------------------------
def mean(values:list):
    clean = [value for value in values if value is not None]    # None 뺀 값
    if len(clean) == 0:
        return None
    return sum(clean) / len(clean)


#----------------------------------------------------------------------
# 분위수 (선형 보간)
# -in : values, p = 0.9
#----------------------------------------------------------------------
def quantile(values:list, p:float):
    clean = sorted(value for value in values if value is not None)
    if len(clean) == 0:
        return None
    position = (len(clean) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    return clean[lower] + (clean[upper] - clean[lower]) * (position - lower)


#----------------------------------------------------------------------
# 판정자에게 보낼 질문 => 멀티턴이면 "[이전 대화] … [현재 질문] …" (DecideRAG judge_question 과 같음)
# -in : item
# -out: text:str
#----------------------------------------------------------------------
def judge_question(item:dict)->str:
    history = item.get("history") or []
    if len(history) == 0:
        return item["question"]
    lines:list = []
    for turn in history:
        lines.append(f'사용자: {turn["q"]}\n도우미: {turn["a"]}')
    return "[이전 대화]\n" + "\n".join(lines) + f'\n[현재 질문] {item["question"]}'


#======================================================================
# run — 평가셋 돌리기
#======================================================================

#----------------------------------------------------------------------
# 평가 실행 (이어서 하기 — 이미 성공한 id 는 건너뜀)
# -in : config, set_name = 'v2' | 'mismatch', name = 결과 이름
# -option : limit = 문항 수 제한 (0=전부), generate = 답 생성까지, overrides = 설정 덮어쓰기, recorder
# -out: path:str = 결과 파일
#----------------------------------------------------------------------
async def run_eval(config:dict, set_name:str, name:str, limit:int=0, generate:bool=True,
                   overrides:dict|None=None, recorder=None, mode:str="simple")->str:
    runs_dir = config["eval"]["runs_dir"]
    os.makedirs(runs_dir, exist_ok=True)
    out_path = os.path.join(runs_dir, f'{name}.jsonl')

    # 1) 이미 한 문항 (오류 줄은 다시)
    done_rows = [row for row in read_jsonl(out_path) if "error" not in row]   # 성공한 줄만
    done_ids = {row["id"] for row in done_rows}
    with open(out_path, "w", encoding="utf-8") as f:
        for row in done_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    items = load_items(config=config, set_name=set_name)
    if limit > 0:
        items = items[:limit]
    path_by_doc_id = load_doc_paths(config)

    kwargs = {}
    if recorder is not None:
        kwargs["recorder"] = recorder
    pipeline = Pipeline.from_config(config, overrides=overrides, **kwargs)
    print(f'*평가:{set_name} {len(items)}문항 (이미 {len(done_ids)}) → {out_path}')

    start_time = time.time()
    try:
        for position, item in enumerate(items):
            if item["id"] in done_ids:
                continue
            row = await evaluate_item(pipeline=pipeline, item=item, set_name=set_name, name=name,
                                      generate=generate, path_by_doc_id=path_by_doc_id, config=config, mode=mode)
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

            # 진행 한 줄
            total_ms = row.get("timings_ms", {}).get("total", 0)
            elapsed_min = (time.time() - start_time) / 60
            print(f'\t[{position + 1}/{len(items)}] {item["id"]} {item.get("type", "")} '
                  f'doc@10={row.get("doc_hit")} 근거={row.get("evidence_final")} 거절={row.get("refused")} '
                  f'{total_ms / 1000:.1f}초 (경과 {elapsed_min:.1f}분){" 오류:" + row["error"] if "error" in row else ""}',
                  flush=True)
    finally:
        await pipeline.aclose()

    return out_path


#----------------------------------------------------------------------
# 문항 하나 평가
# -out: row:dict = 결과 한 줄
#----------------------------------------------------------------------
async def evaluate_item(pipeline:Pipeline, item:dict, set_name:str, name:str, generate:bool,
                        path_by_doc_id:dict, config:dict, mode:str="simple")->dict:
    row = {"id": item["id"], "set": set_name, "type": item.get("type", ""), "answerable": item.get("answerable", True)}
    try:
        result = await pipeline.ask(item["question"], history=item.get("history") or [], kind="eval", mode=mode,
                                    run_fields={"eval": {"name": name, "set": set_name, "id": item["id"]}, "keep": True},
                                    generate=generate)
    except Exception as e:
        row["error"] = f'{type(e).__name__}: {e}'[:500]
        return row

    if result.get("error"):
        row["error"] = result["error"]

    # 검색 점수 (리랭커 뒤 상위 10)
    row.update(score_hits(item=item, hits=result["hits"], path_by_doc_id=path_by_doc_id, config=config))

    # 최종 근거 점수 (Generate 에 들어간 글)
    evidence_texts = [evidence["text"] for evidence in result["evidence"]]   # 근거 글
    row["evidence_final"] = evidence_ratio(item, evidence_texts)
    row["evidence_docs"] = [path_by_doc_id.get(evidence["doc_id"], "") for evidence in result["evidence"]]

    row.update({
        "run_id": result["run_id"], "query": result["query"], "answer": result["answer"], "refused": result["refused"],
        "citations": [citation["eid"] for citation in result["citations"]],
        "hit_ids": [hit["chunk_id"] for hit in result["hits"]],
        "judged": result["judged"], "evidence_ids": [evidence["chunk_ids"] for evidence in result["evidence"]],
        "timings_ms": result["timings_ms"], "stage_timings_ms": result.get("stage_timings_ms", {}),   # [bong][2026-12-01] auto simple 경로엔 없음
        "counts": result["counts"], "degraded": result["degraded"],
        # [bong][2026-12-01] complex 경로 기록
        "mode": mode, "rounds": result.get("rounds", 1), "sufficient": result.get("sufficient"),
        "p_sufficient": result.get("p_sufficient"), "rounds_trace": result.get("rounds_trace"),
        "reasoning": result.get("reasoning"), "calc_warnings": result.get("calc_warnings", []),
        "conflicts": result.get("conflicts", []), "notes": result.get("notes"),
        # [bong][2026-12-01] auto 경로 기록
        "route": result.get("route"), "qtype": result.get("qtype"), "chitchat_p": result.get("chitchat_p"),
        "p_j4": result.get("p_j4"), "route_upgraded": result.get("route_upgraded", False),
        "upgrade_reason": result.get("upgrade_reason"), "verify": result.get("verify"),
        "refusal_retry": result.get("refusal_retry"),          # [bong][2026-12-01] 4회차
    })
    return row


#======================================================================
# report — 지표
#======================================================================

#----------------------------------------------------------------------
# 결과 파일 → 지표 dict
# -in : config, name
# -out: summary:dict
#----------------------------------------------------------------------
def report(config:dict, name:str)->dict:
    rows = [row for row in read_jsonl(os.path.join(config["eval"]["runs_dir"], f'{name}.jsonl'))
            if "error" not in row]
    answerable = [row for row in rows if row["answerable"]]          # 답이 있는 문항
    unanswerable = [row for row in rows if not row["answerable"]]    # 문서에 없는 문항

    summary = {"name": name, "count": len(rows), "errors": 0}
    summary["doc_hit@10"] = mean([row.get("doc_hit") for row in answerable])
    summary["mrr"] = mean([row.get("rr") for row in answerable])
    summary["evidence@10"] = mean([row.get("evidence_hits") for row in answerable])
    summary["evidence_final"] = mean([row.get("evidence_final") for row in answerable])
    summary["distractors@10"] = mean([row.get("distractors") for row in rows])

    refused_answerable = [row["refused"] for row in answerable if row.get("refused") is not None]
    refused_unanswerable = [row["refused"] for row in unanswerable if row.get("refused") is not None]
    summary["refused_answerable"] = mean([1.0 if value else 0.0 for value in refused_answerable])
    summary["refused_unanswerable"] = mean([1.0 if value else 0.0 for value in refused_unanswerable])

    # 유형별 근거 포함률
    for type_name in TYPES:
        typed = [row for row in answerable if row["type"] == type_name]
        summary[f'evidence_final.{type_name}'] = mean([row.get("evidence_final") for row in typed])

    # 시간 (초) · 호출
    for stage_name in ["total", "retrieve", "analyze", "summarize", "aggregate", "reason", "replan", "generate"]:
        values = [row["timings_ms"].get(stage_name) for row in rows]
        seconds = [value / 1000 for value in values if value is not None]
        summary[f'{stage_name}_mean_s'] = mean(seconds)
        summary[f'{stage_name}_p90_s'] = quantile(seconds, 0.9)
    summary["jev_calls_mean"] = mean([row["counts"]["jev"] for row in rows])
    summary["qwen_calls_mean"] = mean([row["counts"]["qwen_large"] for row in rows])
    # [bong][2026-12-01] complex 경로 지표
    summary["qwen_small_calls_mean"] = mean([row["counts"].get("qwen_small", 0) for row in rows])
    summary["rounds_mean"] = mean([row.get("rounds", 1) for row in rows])
    rounds_hist:dict = {}
    for row in rows:
        rounds_key = str(row.get("rounds", 1))
        rounds_hist[rounds_key] = rounds_hist.get(rounds_key, 0) + 1
    summary["rounds_hist"] = rounds_hist
    sufficient_values = [row.get("sufficient") for row in answerable if row.get("sufficient") is not None]
    summary["sufficient_answerable"] = mean([1.0 if value else 0.0 for value in sufficient_values])
    summary["calc_warnings"] = sum(len(row.get("calc_warnings") or []) for row in rows)
    summary["conflicts"] = sum(len(row.get("conflicts") or []) for row in rows)
    # [bong][2026-12-01] auto 경로 지표 — 경로 분포 · 올림 · 검증
    route_hist:dict = {}
    for row in rows:
        route_key = str(row.get("route"))
        route_hist[route_key] = route_hist.get(route_key, 0) + 1
    summary["route_hist"] = route_hist
    summary["route_upgraded"] = sum(1 for row in rows if row.get("route_upgraded"))
    verify_rows = [row["verify"] for row in rows if row.get("verify") and row["verify"].get("verdict") != "skipped"]
    summary["verify_fail"] = sum(1 for verify in verify_rows if verify.get("verdict") == "fail")
    summary["verify_checked"] = len(verify_rows)
    summary["evidence_tokens_mean"] = mean([row["counts"]["evidence_tokens"] for row in rows])
    summary["tokens_in_mean"] = mean([row["counts"]["tokens_in_large"] for row in rows
                                      if row["counts"]["qwen_large"] > 0])
    summary["tokens_out_mean"] = mean([row["counts"]["tokens_out_large"] for row in rows
                                       if row["counts"]["qwen_large"] > 0])
    summary["degraded"] = sum(1 for row in rows if row.get("degraded"))

    # Answer Correctness (score 를 돌렸으면)
    ac_path = os.path.join(config["eval"]["runs_dir"], f'{name}.ac.json')
    if os.path.isfile(ac_path):
        with open(ac_path, encoding="utf-8") as f:
            summary["ac"] = json.load(f)["summary"]
    return summary


#======================================================================
# search — 검색 방식 비교 (생성 없이)
#======================================================================

#----------------------------------------------------------------------
# 검색 방식 비교 => 방식마다 Retrieve 블록만 돌려 점수
# -in : config, set_name, name
# -option : variants = 방식 이름 목록 (default=SEARCH_VARIANTS 전부)
# -out: summary:dict = {방식: {"doc_hit@10", "mrr", "evidence@10", "distractors@10", "ms_mean"}}
#----------------------------------------------------------------------
async def run_search_compare(config:dict, set_name:str, name:str, variants:list|None=None)->dict:
    from arag_retrieve import RetrieveInput

    if variants is None:
        variants = list(SEARCH_VARIANTS.keys())
    items = load_items(config=config, set_name=set_name)
    answerable_items = [item for item in items if item.get("answerable", True)]   # 답 있는 문항만
    path_by_doc_id = load_doc_paths(config)
    history_count = config["retrieve"].get("history_queries", 2)

    summary:dict = {}
    for variant_name in variants:
        pipeline = Pipeline.from_config(config, overrides={"retrieve": SEARCH_VARIANTS[variant_name]})
        scores_list:list = []
        elapsed_list:list = []
        try:
            for item in answerable_items:
                query_text = make_query_text(item["question"], item.get("history") or [], history_count)
                start_time = time.perf_counter()
                output = await pipeline.retrieve.run(RetrieveInput(queries=[query_text], groups=["all"]))
                elapsed_list.append((time.perf_counter() - start_time) * 1000)
                hits = [{"doc_id": hit.doc_id, "text": hit.text} for hit in output.hits]   # 점수 계산용 모양
                scores_list.append(score_hits(item=item, hits=hits, path_by_doc_id=path_by_doc_id, config=config))
        finally:
            await pipeline.aclose()

        summary[variant_name] = {
            "doc_hit@10": mean([scores.get("doc_hit") for scores in scores_list]),
            "mrr": mean([scores.get("rr") for scores in scores_list]),
            "evidence@10": mean([scores.get("evidence_hits") for scores in scores_list]),
            "distractors@10": mean([scores.get("distractors") for scores in scores_list]),
            "ms_mean": mean(elapsed_list),
        }
        line = summary[variant_name]
        print(f'\t{variant_name:<18} doc@10 {line["doc_hit@10"]:.3f}  MRR {line["mrr"]:.3f}  '
              f'근거@10 {line["evidence@10"]:.3f}  방해@10 {line["distractors@10"]:.2f}  {line["ms_mean"]:.0f}ms',
              flush=True)

    # 저장
    os.makedirs(config["eval"]["runs_dir"], exist_ok=True)
    out_path = os.path.join(config["eval"]["runs_dir"], f'{name}.search.json')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"set": set_name, "count": len(answerable_items), "variants": summary}, f, ensure_ascii=False, indent=2)
    print(f'*저장:{out_path}')
    return summary


#======================================================================
# Answer Correctness — packets (판정 묶음) · score
#======================================================================

#----------------------------------------------------------------------
# 판정 묶음 만들기 => 답이 있는 문항만, 순서를 섞어 batches 개 파일로 (어느 시스템 답인지는 넣지 않음)
# -in : config, name, batches = 3
# -out: paths:list = eval/ac/packets_<name>_<NN>.jsonl
#----------------------------------------------------------------------
def make_packets(config:dict, name:str, batches:int=3)->list:
    items_by_id = {item["id"]: item for item in load_items(config, "v2")}     # id → v2 문항
    rows = [row for row in read_jsonl(os.path.join(config["eval"]["runs_dir"], f'{name}.jsonl'))
            if "error" not in row and row["answerable"]]

    packets:list = []
    for row in rows:
        item = items_by_id[row["id"]]
        packets.append({"pid": f'{name}-{row["id"]}', "question": judge_question(item),
                        "answer": row["answer"], "reference": item["reference"]})
    random.Random(7).shuffle(packets)       # 순서 섞기 (씨앗 고정 — 다시 만들어도 같게)

    ac_dir = os.path.join(os.path.dirname(config["eval"]["runs_dir"]), "ac")
    os.makedirs(ac_dir, exist_ok=True)
    per_batch = -(-len(packets) // batches)     # 올림 나눗셈
    paths:list = []
    for batch_no in range(batches):
        part = packets[batch_no * per_batch:(batch_no + 1) * per_batch]
        if len(part) == 0:
            continue
        path = os.path.join(ac_dir, f'packets_{name}_{batch_no + 1:02d}.jsonl')
        with open(path, "w", encoding="utf-8") as f:
            for packet in part:
                f.write(json.dumps(packet, ensure_ascii=False) + "\n")
        paths.append(path)
    print(f'*판정 묶음 {len(packets)}개 → {paths}')
    return paths


#----------------------------------------------------------------------
# 사실 F1 => TP / (TP + 0.5·(FP + FN))
#----------------------------------------------------------------------
def fact_f1(verdict:dict)->float:
    tp = len(verdict["tp"])
    fp = len(verdict["fp"])
    fn = len(verdict["fn"])
    denominator = tp + 0.5 * (fp + fn)
    if denominator == 0:
        return 0.0
    return tp / denominator


#----------------------------------------------------------------------
# AC 점수 => verdicts 파일을 읽고, 답 · 정답 코사인(BGE-m3-ko)을 재서 합친다
# -in : config, name
# -out: result:dict = {"summary": {...}, "items": {id: {...}}}
#----------------------------------------------------------------------
async def score_ac(config:dict, name:str)->dict:
    ac_dir = os.path.join(os.path.dirname(config["eval"]["runs_dir"]), "ac")
    items_by_id = {item["id"]: item for item in load_items(config, "v2")}
    rows_by_id = {row["id"]: row for row in read_jsonl(os.path.join(config["eval"]["runs_dir"], f'{name}.jsonl'))
                  if "error" not in row and row["answerable"]}

    # 1) 판정 모으기
    verdicts:dict = {}
    for file_name in sorted(os.listdir(ac_dir)):
        if file_name.startswith(f'verdicts_{name}_') and file_name.endswith(".jsonl"):
            for verdict in read_jsonl(os.path.join(ac_dir, file_name)):
                item_id = verdict["pid"][len(name) + 1:]          # '<name>-A001' → 'A001'
                verdicts[item_id] = verdict
    missing = [item_id for item_id in rows_by_id if item_id not in verdicts]
    assert len(missing) == 0, f'판정 없는 문항 {len(missing)}개: {missing[:5]}'

    # 2) 코사인 (답 · 정답 임베딩)
    embedder = BgeEmbedder(url=config["embed"]["url"], model=config["embed"]["model"], dim=config["embed"]["dim"])
    item_ids = sorted(rows_by_id.keys())
    answers = [rows_by_id[item_id]["answer"] for item_id in item_ids]            # 답 글
    references = [items_by_id[item_id]["reference"] for item_id in item_ids]     # 정답 글
    try:
        answer_vectors = await embedder.embed(answers)
        reference_vectors = await embedder.embed(references)
    finally:
        await embedder.aclose()

    # 3) 문항별 점수
    per_item:dict = {}
    for item_id, answer_vector, reference_vector in zip(item_ids, answer_vectors, reference_vectors):
        cosine = cosine_similarity(answer_vector, reference_vector)
        f1 = fact_f1(verdicts[item_id])
        per_item[item_id] = {"type": rows_by_id[item_id]["type"], "f1": f1, "cos": cosine,
                             "ac": W_FACT * f1 + W_SIM * cosine}

    # 4) 합계 (전체 · 유형별)
    summary = {"count": len(per_item),
               "ac": mean([value["ac"] for value in per_item.values()]),
               "f1": mean([value["f1"] for value in per_item.values()]),
               "cos": mean([value["cos"] for value in per_item.values()]),
               "cos_model": config["embed"]["model"]}
    for type_name in TYPES:
        typed = [value for value in per_item.values() if value["type"] == type_name]
        summary[f'ac.{type_name}'] = mean([value["ac"] for value in typed])

    result = {"summary": summary, "items": per_item}
    out_path = os.path.join(config["eval"]["runs_dir"], f'{name}.ac.json')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f'*AC 저장:{out_path}')
    return result


#----------------------------------------------------------------------
# 코사인 유사도
#----------------------------------------------------------------------
def cosine_similarity(vector_a:list, vector_b:list)->float:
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
