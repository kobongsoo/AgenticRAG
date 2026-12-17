#----------------------------------------------------------------------
# 질문 하나를 okf_nav(검색 없이 OKF 목차 · 링크 탐색)로 돌리며 qwen4 호출마다 입력 · 출력을 JSON 으로 남긴다
# - 쓰임 : report/질문흐름도_예시_20261201.md 6장(OKF 를 쓸 때)의 예시를 모을 때 씀 — trace_ask.py 의 okf_nav 판
# - 실행 : cd AgenticRAG
#          .venv/bin/python tools/trace/trace_nav.py "1박2일 출장시 숙박비는?" logs/trace/trace_nav.json
#          .venv/bin/python tools/trace/trace_nav.py "1박2일 출장시 숙박비는?" logs/trace/trace_nav.json /경로/번들폴더
#          (셋째 인자 = 번들 폴더, 없으면 config.toml [okf].bundles 첫 번들)
# - 필요 : qwen4 서버(config.toml [llm], 8085) 만 — 임베딩 · 리랭커 · Jev · MongoDB 를 쓰지 않는다
# - 주의 : 결과 파일에 문서 원문 · 목차 전문이 들어가므로 logs/ (git 제외) 에 둔다.
#          Rust 빌더(OKF-WikiBuilder)로 만든 번들은 host.extension_prefix = "x-arag-" 로 만들어야 탐색기가 원본 경로를 읽는다.
#          [bong][2026-12-10] build-okf 명령은 이 접두어를 기본으로 넣는다. 번들 읽기도 같은 DLL(okfb_read_bundle)로 한다 ([okf.dll])
#----------------------------------------------------------------------
import asyncio
import json
import os
import sys
import time

AGENTIC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))   # AgenticRAG 폴더
sys.path.insert(0, AGENTIC_ROOT)

from arag_app.config import load_config
from arag_app.evaluate import make_navigator

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
CALLS:list = []          # qwen4 호출 기록 (부른 순서 = 끝난 순서, 탐색은 한 번에 하나씩 부름)


#------------------------------------------------------------------
# qwen4 chat 을 감싸서 보낸 메시지 · 받은 글 · 토큰 · 걸린 시간을 CALLS 에 남김
# -in : llm = OpenAICompatLLM 객체 (탐색 · 답 쓰기가 같은 객체를 씀)
#------------------------------------------------------------------
def wrap_chat(llm):
    original = llm.chat

    async def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = await original(*args, **kwargs)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

        # 보낸 메시지 — 역할 · 글자 수 · 글 (목차 · 연 파일 본문이 다 들어 있음)
        messages = kwargs.get("messages")
        if messages is None and len(args) > 0:
            messages = args[0]
        sent:list = []
        for message in messages or []:
            sent.append({"role": message["role"], "chars": len(message["content"]), "content": message["content"]})

        CALLS.append({"ms": elapsed_ms, "tokens_in": result.tokens_in, "tokens_out": result.tokens_out,
                      "messages": sent, "reply": result.text})
        return result

    llm.chat = wrapper          # 이 객체에만 덮어씀 (클래스는 그대로)


#------------------------------------------------------------------
# 실행
# -in : sys.argv = [질문, 결과 파일, (번들 폴더)]
#------------------------------------------------------------------
async def main():
    assert len(sys.argv) in (3, 4), f'usage: trace_nav.py "질문" out.json [bundle_dir]'
    question = sys.argv[1]
    out_path = sys.argv[2]

    # 1) 설정 — 번들 폴더를 주면 [okf].bundles 첫 번들을 바꿈
    config = load_config(os.path.join(AGENTIC_ROOT, "config", "config.toml"))   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
    if len(sys.argv) == 4:
        config["okf"]["bundles"] = [os.path.abspath(sys.argv[3])]

    # 2) 탐색기 만들기 (eval nav 와 같은 함수) + qwen4 감싸기
    navigator, llm = make_navigator(config)
    wrap_chat(navigator.llm)
    print(f'*번들:{navigator.bundle.root} 보이는 개념 {len(navigator.visible)}개 · 목차 {len(navigator.catalog_text)}자')

    # 3) 질문 하나 돌리기
    try:
        result = await navigator.ask(question=question, history=[])
    finally:
        await llm.aclose()

    # 4) 저장
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"question": question, "bundle": navigator.bundle.root, "visible": len(navigator.visible),
                   "catalog_chars": len(navigator.catalog_text), "catalog": navigator.catalog_text,
                   "result": result, "calls": CALLS}, f, ensure_ascii=False, indent=1)

    # 5) 호출 순서 요약 출력
    print('=' * 80)
    for index, call in enumerate(CALLS):
        print(f'{index:3d} qwen4 {call["ms"]:9.1f}ms  입력 {call["tokens_in"]:6d}토큰  출력 {call["tokens_out"]:4d}토큰  '
              f'→ {call["reply"][:80]!r}')
    print('=' * 80)
    for step in result["nav"]["trace"]:
        print(f'*왕복:{json.dumps(step, ensure_ascii=False)}')
    print(f'*근거:{[item["concept_id"] for item in result["evidence"]]}')
    print(f'*시간:{result["timings_ms"]}')
    print(f'*answer:{result["answer"]}')


if __name__ == "__main__":
    asyncio.run(main())
