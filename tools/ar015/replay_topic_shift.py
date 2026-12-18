#----------------------------------------------------------------------
# 멀티턴 주제 바뀜 재현 — chat 과 같은 방식으로 history 를 쌓으며 묻고, 단계별 값을 찍는다
# - 실행 : cd AgenticRAG && .venv/bin/python <이 파일> A|B|C|D [절.키=값 ...]
# - [bong][2026-12-18] AR-015 켬 인자 — 예: B routing.history_free_retry=true retrieve.term_map=true
#   => 값은 true/false · 숫자 · 글자. 설정 파일은 안 바꾸고 이번 실행에만 덮어씀
#----------------------------------------------------------------------
import asyncio
import json
import sys

from arag_app.config import load_config
from arag_app.pipeline import Pipeline

SCENARIOS = {
    "A": ["혹시 대학생 입학시 지원금이 있나?", "유치원은 지원하나?", "할아버지 돌아기시면 유급휴가는 며칠"],
    "B": ["혹시 대학생 입학시 지원금이 있나?", "유치원은 지원하나?", "할아버지 돌아가시면 유급휴가는 며칠"],
    "C": ["할아버지 돌아기시면 유급휴가는 며칠"],
    "D": ["할아버지 돌아가시면 유급휴가는 며칠"],
}


#----------------------------------------------------------------------
# [bong][2026-12-18] AR-015 '절.키=값' 덮어쓰기를 설정 dict 에 넣음
# -in : config = load_config 결과, assignments = ['routing.history_free_retry=true']
#----------------------------------------------------------------------
def apply_assignments(config:dict, assignments:list):
    for assignment in assignments:
        key_path, raw_value = assignment.split("=", 1)
        section_name, key = key_path.split(".", 1)
        # 값 바꾸기 — true/false → bool, 숫자 → int/float, 그 밖은 글자
        if raw_value.lower() in ["true", "false"]:
            value = raw_value.lower() == "true"
        else:
            try:
                value = int(raw_value)
            except ValueError:
                try:
                    value = float(raw_value)
                except ValueError:
                    value = raw_value
        config.setdefault(section_name, {})[key] = value
        print(f'*덮어쓰기:{section_name}.{key}={value}')


async def main(name:str, assignments:list):
    config = load_config("config/config.toml")
    apply_assignments(config=config, assignments=assignments)
    pipeline = Pipeline.from_config(config)
    history:list = []
    try:
        for question in SCENARIOS[name]:
            result = await pipeline.ask(question, history=history, mode="auto")
            # 찍을 값만 골라냄
            summary = {
                "question": question,
                "query": result.get("query"),
                "follow_up_p": result.get("follow_up_p"),
                "history_used": result.get("history_used"),
                "route": result.get("route"), "upgrade": result.get("upgrade_reason"),
                "refused": result.get("refused"),
                "evidence": [(e["eid"], e["doc_title"][:12], e["rel"]) for e in result["evidence"]],
                "notes": len(result.get("notes") or []),
                "reasoning": (result.get("reasoning") or {}),
                "refusal_retry": result.get("refusal_retry"),
                "history_free_retry": result.get("history_free_retry"),   # [bong][2026-12-18] AR-015
                "term_queries": result.get("term_queries"),               # [bong][2026-12-18] AR-015
                "counts_qwen_large": result["counts"].get("qwen_large"),
                "answer": result["answer"][:120],
            }
            print(json.dumps(summary, ensure_ascii=False, default=str, indent=1))
            print("-" * 80)
            is_topic_start = len(history) == 0 or result.get("history_used") is False
            history.append({"q": question, "a": result["answer"], "topic_start": is_topic_start})
    finally:
        await pipeline.aclose()


asyncio.run(main(sys.argv[1], sys.argv[2:]))
