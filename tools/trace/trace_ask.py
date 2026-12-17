#----------------------------------------------------------------------
# 질문 하나를 실제로 돌리며 블록 · 포트 호출마다 입력 · 출력을 JSON 으로 남긴다
# - 쓰임 : report/질문흐름도_예시_20261201.md 의 예시를 모을 때 씀 (블록 사이에서 컨텍스트가 어떻게 바뀌는지 보기)
# - 실행 : cd AgenticRAG
#          .venv/bin/python tools/trace/trace_ask.py "1박2일 출장시 숙박비는?" auto logs/trace/trace_auto.json
#          (mode = simple | complex | auto)
#          [bong][2026-12-10] 넷째 인자로 색인 DB 를 바꿀 수 있음 (OKF 색인 비교용)
#          .venv/bin/python tools/trace/trace_ask.py "1박2일 출장시 숙박비는?" simple logs/trace/trace_okf.json agentic_rag_okf
# - 필요 : config.toml 의 서버가 모두 떠 있어야 함 (A30 임베딩 · 리랭커 · jev_server · 4B, Mac 27B, MongoDB)
# - 주의 : 실행 기록(obs)은 남기지 않는다 (NOOP recorder). 결과 파일에 문서 원문이 들어가므로 logs/ (git 제외) 에 둔다.
#----------------------------------------------------------------------
import asyncio
import json
import os
import sys
import time

AGENTIC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))   # AgenticRAG 폴더
sys.path.insert(0, AGENTIC_ROOT)

from arag_app.config import load_config
from arag_app.pipeline import Pipeline

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
TRACE:list = []          # 호출 기록 (호출이 끝난 순서대로 쌓임 → 안쪽 포트 호출이 바깥 블록 run 보다 먼저 나온다)

BLOCK_NAMES = ["query", "retrieve", "analyze", "summarize", "aggregate", "reason", "replan", "generate", "verify"]


#------------------------------------------------------------------
# 값 → JSON 으로 쓸 수 있는 값 (pydantic 계약은 model_dump)
# -in : value = 아무 값
# -out: plain = dict · list · str · 숫자 · None
#------------------------------------------------------------------
def to_plain(value):
    # pydantic 계약 (ChunkRef · Evidence · Note …)
    if hasattr(value, "model_dump"):
        return value.model_dump(by_alias=True)

    # 목록 · 튜플
    if isinstance(value, (list, tuple)):
        plain_list:list = []
        for item in value:
            plain_list.append(to_plain(item))
        return plain_list

    # dict
    if isinstance(value, dict):
        plain_dict:dict = {}
        for key, item in value.items():
            plain_dict[str(key)] = to_plain(item)
        return plain_dict

    # 기본 값
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


#------------------------------------------------------------------
# 비동기 메서드를 감싸서 호출 인자 · 결과 · 걸린 시간을 TRACE 에 남김
# -in : owner = 블록 또는 어댑터 객체, method_name = 'run', label = 'block.analyze.run'
#------------------------------------------------------------------
def wrap(owner, method_name:str, label:str):
    original = getattr(owner, method_name)

    async def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = await original(*args, **kwargs)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)
        TRACE.append({"label": label, "ms": elapsed_ms, "args": to_plain(list(args)),
                      "kwargs": to_plain(kwargs), "result": to_plain(result)})
        return result

    setattr(owner, method_name, wrapper)     # 이 객체에만 덮어씀 (클래스는 그대로)


#------------------------------------------------------------------
# 실행
# -in : sys.argv = [질문, mode, 결과 파일, (색인 DB)]
# [bong][2026-12-10] 색인 DB 인자 추가 — 없으면 config.toml [mongo].db
#------------------------------------------------------------------
async def main():
    assert len(sys.argv) in (4, 5), f'usage: trace_ask.py "질문" auto|simple|complex out.json [db]'
    question = sys.argv[1]
    mode = sys.argv[2]
    out_path = sys.argv[3]

    config = load_config(os.path.join(AGENTIC_ROOT, "config", "config.toml"))   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
    if len(sys.argv) == 5:
        config["mongo"]["db"] = sys.argv[4]          # [bong][2026-12-10] CLI --db 와 같은 방식 (예: agentic_rag_okf)
    pipeline = Pipeline.from_config(config)

    # 1) 블록 run 감싸기
    for block_name in BLOCK_NAMES:
        block = getattr(pipeline, block_name)
        wrap(owner=block, method_name="run", label=f'block.{block_name}.run')

    # 2) 포트(어댑터) 감싸기 — 블록 안에서 무엇을 부르는지
    #    => Jev 는 모든 블록이 같은 객체를 쓰고, 27B 는 Reason · Generate 가 같이 쓴다
    jev = pipeline.analyze.decider
    wrap(owner=jev, method_name="yesno", label="port.jev.yesno")
    wrap(owner=jev, method_name="choice", label="port.jev.choice")
    wrap(owner=jev, method_name="yesno_many", label="port.jev.yesno_many")
    wrap(owner=pipeline.summarize.llm, method_name="chat", label="port.qwen_small.chat")
    wrap(owner=pipeline.generate.llm, method_name="chat", label="port.qwen_large.chat")
    wrap(owner=pipeline.retrieve.embedder, method_name="embed", label="port.embed.embed")
    wrap(owner=pipeline.retrieve.search, method_name="search", label="port.search.search")
    wrap(owner=pipeline.retrieve.reranker, method_name="rerank", label="port.rerank.rerank")
    wrap(owner=pipeline.chunks, method_name="section_chunks", label="port.chunks.section_chunks")
    wrap(owner=pipeline.chunks, method_name="neighbor_chunks", label="port.chunks.neighbor_chunks")
    wrap(owner=pipeline.chunks, method_name="doc_cards", label="port.chunks.doc_cards")

    # 3) 질문 하나 돌리기
    result = await pipeline.ask(question, mode=mode)
    await pipeline.aclose()

    # 4) 저장
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"question": question, "mode": mode, "db": config["mongo"]["db"],   # [bong][2026-12-10] 어느 색인인지
                   "result": to_plain(result), "trace": TRACE}, f,
                  ensure_ascii=False, indent=1)

    # 5) 호출 순서 요약 출력
    print('=' * 80)
    for index, call in enumerate(TRACE):
        print(f'{index:3d} {call["label"]:32s} {call["ms"]:10.1f}ms')
    print('=' * 80)
    print(f'*route:{result.get("route")}')
    print(f'*answer:{result["answer"]}')


if __name__ == "__main__":
    asyncio.run(main())
