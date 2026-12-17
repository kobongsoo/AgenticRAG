#----------------------------------------------------------------------
# J2(Analyze 관련성 판단) 보정 자료 모으기 — 개발 5단계 (설계서 11장 · 14장)
# - 평가셋 v2 · 단어 불일치 문항마다 검색 상위 10 청크에 대해 아래를 모아 jsonl 로 저장한다
#     rank · 리랭커 점수 · J2 확률(지금 문구) · J2 확률(다른 문구들) · 정답 인용문이 들어 있는지(gold)
# - 모은 자료로 보정용 30% 문항에서 "어떤 청크를 남길지" 규칙을 고른다 (j2_select.py)
# - 실행 : cd AgenticRAG && .venv/bin/python tools/calibrate/j2_probe.py
# - 결과 : eval/runs/j2_probe.jsonl (평가셋 문장이 들어 있어 git 제외)
#----------------------------------------------------------------------
import asyncio
import json
import os
import sys

from arag_app.config import load_config
from arag_app.evaluate import load_items
from arag_app.pipeline import Pipeline, make_query_text
from arag_core.textutil import normalize_for_match
from arag_retrieve import RetrieveInput

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
AGENTIC_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_PATH = os.path.join(AGENTIC_ROOT, "eval", "runs", "j2_probe.jsonl")

# J2 문구 후보 — 지금 문구(설계서 4.4.3) + 바꿔 볼 문구 2개
J2_QUESTIONS = {
    "now": "이 문서 조각에 질문에 대한 답(또는 답의 일부)이 들어 있는가?",
    "related": "이 문서 조각이 질문과 관련된 규정이나 내용을 담고 있는가?",
    "useful": "질문에 답하는 데 이 문서 조각이 도움이 되는가?",
}
STATE_MAX_CHARS = 1200      # Analyze 와 같은 청크 글 상한


#----------------------------------------------------------------------
# 문항 하나 → 청크별 자료
# -in : pipeline, item, history_count
# -out: row:dict = {"id","set","answerable","query","chunks":[{chunk_id, rank, score, gold, p:{문구:확률}}]}
#----------------------------------------------------------------------
async def probe_item(pipeline:Pipeline, item:dict, set_name:str, history_count:int)->dict:
    query_text = make_query_text(item["question"], item.get("history") or [], history_count)
    retrieve_output = await pipeline.retrieve.run(RetrieveInput(queries=[query_text]))
    hits = retrieve_output.hits

    # 1) 정답 인용문이 든 청크인지
    quotes = [normalize_for_match(evidence["quote"]) for evidence in (item.get("evidence") or [])]   # 정리한 인용문
    chunks:list = []
    for hit in hits:
        normalized_text = normalize_for_match(hit.text)
        is_gold = False
        for quote in quotes:
            if quote and quote in normalized_text:
                is_gold = True
        chunks.append({"chunk_id": hit.chunk_id, "rank": hit.rank, "score": hit.score, "gold": is_gold, "p": {}})

    # 2) 문구마다 J2 묶음 판단 (같은 state, 질문만 다름)
    decider = pipeline.analyze.decider
    for key, question in J2_QUESTIONS.items():
        items = [(f'질문: {query_text}\n\n문서 조각:\n{hit.text[:STATE_MAX_CHARS]}', question) for hit in hits]
        if len(items) == 0:
            continue
        decisions = await decider.yesno_many(items)
        for chunk, decision in zip(chunks, decisions):
            chunk["p"][key] = decision.p_true

    return {"id": item["id"], "set": set_name, "type": item.get("type", ""),
            "answerable": item.get("answerable", True), "quotes": len(quotes), "chunks": chunks}


#----------------------------------------------------------------------
# 전체 실행 (v2 100 + 단어 불일치 75)
#----------------------------------------------------------------------
async def main():
    config = load_config(os.path.join(AGENTIC_ROOT, "config", "config.toml"))   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
    history_count = config["retrieve"].get("history_queries", 2)
    pipeline = Pipeline.from_config(config)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    try:
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            for set_name in ["v2", "mismatch"]:
                items = load_items(config=config, set_name=set_name)
                for position, item in enumerate(items):
                    row = await probe_item(pipeline=pipeline, item=item, set_name=set_name, history_count=history_count)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f'\t{set_name} [{position + 1}/{len(items)}] {item["id"]}', flush=True)
    finally:
        await pipeline.aclose()
    print(f'*저장:{OUT_PATH}')


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
