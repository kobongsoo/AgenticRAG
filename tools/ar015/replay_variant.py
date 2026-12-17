#----------------------------------------------------------------------
# 멀티턴 주제 바뀜 재현 — chat 과 같은 방식으로 history 를 쌓으며 묻고, 단계별 값을 찍는다
# - 실행 : cd AgenticRAG && .venv/bin/python <이 파일> A|B|C|D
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


async def main(name:str):
    config = load_config("config/config.toml")
    pipeline = Pipeline.from_config(config)
    # 시험 변형 — argv[2]: 새 주제면 앞 대화 뺌, argv[3]: 이전 거절 답 뺌, argv[4]: 다시 쓰기 모델
    pipeline.routing_config["drop_history_on_new_topic"] = sys.argv[2] == "T"
    pipeline.generate.cfg.history_skip_refusal = sys.argv[3] == "T"
    pipeline.routing_config["rewrite_llm"] = sys.argv[4]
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
                "counts_qwen_large": result["counts"].get("qwen_large"),
                "answer": result["answer"][:120],
            }
            print(json.dumps(summary, ensure_ascii=False, default=str, indent=1))
            print("-" * 80)
            is_topic_start = len(history) == 0 or result.get("history_used") is False
            history.append({"q": question, "a": result["answer"], "topic_start": is_topic_start})
    finally:
        await pipeline.aclose()


asyncio.run(main(sys.argv[1]))
