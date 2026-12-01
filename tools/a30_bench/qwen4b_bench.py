#----------------------------------------------------------------------
# A30 vLLM Qwen3.5-4B W4A16 측정 — Mac 에서 실행
# - 설치 : uv pip install --python .venv/bin/python pymongo httpx pyyaml  (이미 설치됨)
# - 실행 : cd /Volumes/데이터/project/AgenticRAG && .venv/bin/python tools/a30_bench/qwen4b_bench.py
# - 재는 것 (설계서 4.6.2 · 6.4)
#   1) /v1/models 응답
#   2) enable_thinking=false 동작 (답에 <think> 가 없는지)
#   3) response_format json_schema 로 근거 노트(6.4 프롬프트) 생성 — JSON 형식 · quote 원문 대조
#   4) 근거 노트 1건씩 2번: 첫 토큰 시간(TTFT) · 생성 속도(tok/s)
#   5) 근거 노트 6개 동시: 전체 시간
# - 결과 : 화면에 요약, 원본(생성 글)은 logs/a30_bench/ (git 제외 — 회사 문서 인용이 들어감)
#----------------------------------------------------------------------

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import httpx       # pip install httpx

from common import load_settings, save_jsonl, load_question_chunk_pairs, latency_summary

#----------------------------------------------------------------------
# 전역 변수들 선언 — 설계서 6.4 근거 노트 프롬프트와 출력 형식
#----------------------------------------------------------------------
NOTE_PROMPT_TEMPLATE:str = """너는 회사 문서에서 질문에 필요한 사실만 뽑는 도우미다.
[질문] {question}
[근거 {eid}] {doc_title} > {path} (p.{page_from}-{page_to})
{text}

아래 JSON 하나로만 답하라. 근거에 없는 내용은 쓰지 마라.
- facts: 질문과 관련된 사실. claim(한 문장), quote(근거 원문 그대로, 40자 이내), page
- conditions: 예외·적용 대상·기간·승인 조건 (원문 표현 유지)
- numbers: 금액·일수·비율 등 숫자는 단위까지 원문 그대로
- 관련 사실이 없으면 {{"facts": []}}"""

# vLLM 구조화 출력용 JSON 스키마 (facts 는 필수, conditions · numbers 는 선택)
NOTE_JSON_SCHEMA:dict = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "quote": {"type": "string"},
                    "page": {"type": ["integer", "null"]},
                },
                "required": ["claim", "quote"],
            },
        },
        "conditions": {"type": "array", "items": {"type": "string"}},
        "numbers": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["facts"],
}

MD_SYMBOL_PATTERN = re.compile(r"[|#>\-\s]")   # quote 대조 전에 지울 MD 기호와 공백 (설계서 6.4 검증 규칙)


#------------------------------------------------------------------
# MD 기호·공백 지우기 => quote 가 원문에 있는지 비교할 때 양쪽에 똑같이 쓴다
# -in : text = '| 경 사 | 본인 결혼 | 5 |'
# -out: plain:str = '경사본인결혼5'
#------------------------------------------------------------------
def strip_markdown(text:str)->str:
    return MD_SYMBOL_PATTERN.sub("", text)


#------------------------------------------------------------------
# 근거 노트 요청 본문 만들기
# -in : settings = load_settings() 결과
# -in : pair = {"question","doc_title","text","chunk_id"}
# -out: request_body:dict = /v1/chat/completions 요청 본문 (stream=True)
#------------------------------------------------------------------
def make_note_request(settings:dict, pair:dict)->dict:
    prompt = NOTE_PROMPT_TEMPLATE.format(question=pair["question"], eid="E1", doc_title=pair["doc_title"],
                                         path="", page_from="?", page_to="?",
                                         text=pair["text"][:settings["CHUNK_CHARS"]])
    request_body:dict = {}
    request_body["model"] = settings["QWEN4B_MODEL"]
    request_body["messages"] = [{"role": "user", "content": prompt}]
    request_body["temperature"] = 0                                    # 같은 입력 → 같은 출력
    request_body["max_tokens"] = settings["SUMMARIZE_MAX_TOKENS"]      # 설계서 4.5.2 Summarize 250
    request_body["chat_template_kwargs"] = {"enable_thinking": False}  # 생각 모드 끔
    request_body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "evidence_note", "schema": NOTE_JSON_SCHEMA}}
    request_body["stream"] = True                                      # 첫 토큰 시간을 재려고 스트리밍
    request_body["stream_options"] = {"include_usage": True}           # 마지막 조각에 토큰 수
    return request_body


#------------------------------------------------------------------
# 스트리밍 요청 1건 → 시간 재기
# -in : base_url = 'http://10.10.4.10:18011'
# -in : request_body = make_note_request 결과
# -in : timeout = 120
# -out: result:dict = {"content","ttft_ms","total_ms","completion_tokens","prompt_tokens","decode_tok_s","finish_reason"}
#------------------------------------------------------------------
def stream_chat(base_url:str, request_body:dict, timeout:int)->dict:
    content_parts:list = []
    first_token_time = None
    usage:dict = {}
    finish_reason = None

    start_time = time.perf_counter()
    with httpx.stream("POST", f"{base_url}/v1/chat/completions", json=request_body, timeout=timeout) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            # SSE 한 줄: 'data: {...}' 또는 'data: [DONE]'
            if not line.startswith("data: "):
                continue
            payload = line[len("data: "):]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)

            if chunk.get("usage"):
                usage = chunk["usage"]          # include_usage 로 마지막에 옴
            choices = chunk.get("choices") or []
            if len(choices) == 0:
                continue
            delta_text = choices[0].get("delta", {}).get("content") or ""
            if delta_text != "" and first_token_time is None:
                first_token_time = time.perf_counter()   # 첫 글자가 온 시각
            content_parts.append(delta_text)
            if choices[0].get("finish_reason"):
                finish_reason = choices[0]["finish_reason"]
    end_time = time.perf_counter()

    # 생성 속도 = (생성 토큰 - 1) / (마지막 - 첫 토큰) => 입력 처리(prefill) 시간을 뺀 순수 디코딩 속도
    completion_tokens = usage.get("completion_tokens", 0)
    decode_seconds = 0.0
    if first_token_time is not None:
        decode_seconds = end_time - first_token_time
    decode_tok_s = None
    if decode_seconds > 0 and completion_tokens > 1:
        decode_tok_s = round((completion_tokens - 1) / decode_seconds, 1)

    ttft_ms = None
    if first_token_time is not None:
        ttft_ms = round((first_token_time - start_time) * 1000.0, 1)

    result:dict = {}
    result["content"] = "".join(content_parts)
    result["ttft_ms"] = ttft_ms
    result["total_ms"] = round((end_time - start_time) * 1000.0, 1)
    result["completion_tokens"] = completion_tokens
    result["prompt_tokens"] = usage.get("prompt_tokens")
    result["decode_tok_s"] = decode_tok_s
    result["finish_reason"] = finish_reason
    return result


#------------------------------------------------------------------
# 근거 노트 결과 검사 => JSON 인지, quote 가 원문에 있는지 (설계서 6.4 검증 규칙)
# -in : content = 모델 출력 글
# -in : source_text = 근거 원문
# -out: check:dict = {"json_ok":True, "facts":3, "quote_ok":2}
#------------------------------------------------------------------
def check_note(content:str, source_text:str)->dict:
    check:dict = {"json_ok": False, "facts": 0, "quote_ok": 0}
    try:
        note = json.loads(content)
    except Exception:
        return check    # JSON 이 아님 (max_tokens 에서 잘린 경우 등)

    check["json_ok"] = True
    facts = note.get("facts") or []
    check["facts"] = len(facts)

    plain_source = strip_markdown(source_text)
    for fact in facts:
        plain_quote = strip_markdown(fact.get("quote", ""))
        if plain_quote != "" and plain_quote in plain_source:
            check["quote_ok"] += 1
    return check


#------------------------------------------------------------------
# 간단 응답 + thinking off 확인
# -out: result:dict = {"content","has_think","total_ms","completion_tokens"}
#------------------------------------------------------------------
def check_simple_chat(settings:dict)->dict:
    request_body:dict = {}
    request_body["model"] = settings["QWEN4B_MODEL"]
    request_body["messages"] = [{"role": "user", "content": "경조휴가가 무엇인지 한 문장으로 설명해 줘."}]
    request_body["temperature"] = 0
    request_body["max_tokens"] = 100
    request_body["chat_template_kwargs"] = {"enable_thinking": False}

    start_time = time.perf_counter()
    response = httpx.post(f"{settings['QWEN4B_URL']}/v1/chat/completions", json=request_body, timeout=settings["TIMEOUT_SECONDS"])
    total_ms = (time.perf_counter() - start_time) * 1000.0
    response.raise_for_status()
    response_json = response.json()

    message = response_json["choices"][0]["message"]
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""   # 생각 글이 따로 오는지

    result:dict = {}
    result["content"] = content
    result["has_think"] = ("<think>" in content) or (reasoning != "")
    result["total_ms"] = round(total_ms, 1)
    result["completion_tokens"] = response_json["usage"]["completion_tokens"]
    return result


#------------------------------------------------------------------
# 메인 => models → 간단 응답 → 근거 노트 1건씩 2번 → 6개 동시
#------------------------------------------------------------------
def main():
    settings = load_settings()
    base_url = settings["QWEN4B_URL"]
    results:dict = {}
    raw_rows:list = []

    print('=' * 80)

    # 1) 모델 목록
    models_json = httpx.get(f"{base_url}/v1/models", timeout=10).json()
    model_ids = [model["id"] for model in models_json["data"]]   # 올라간 모델 이름만 뽑음
    results["models"] = model_ids
    print(f'*models:{model_ids}')

    # 2) 간단 응답 + thinking off
    simple_result = check_simple_chat(settings=settings)
    results["simple_chat"] = {"has_think": simple_result["has_think"], "total_ms": simple_result["total_ms"],
                              "completion_tokens": simple_result["completion_tokens"]}
    print(f'*간단 응답:{simple_result}')

    # 3) 근거 노트 입력 준비 (평가셋 질문 + 근거 청크) — 처음 2건은 1건씩, 다음 6건은 동시
    parallel_count = settings["SUMMARIZE_PARALLEL"]
    pairs = load_question_chunk_pairs(settings=settings, limit=2 + parallel_count)
    assert len(pairs) >= 2 + parallel_count, f'pairs is too few'

    # 웜업 1건 (스키마 문법 컴파일·접두 캐시가 첫 측정에 들어가지 않게)
    stream_chat(base_url=base_url, request_body=make_note_request(settings=settings, pair=pairs[-1]), timeout=settings["TIMEOUT_SECONDS"])

    # 4) 1건씩 2번
    single_rows:list = []
    for pair in pairs[:2]:
        note_result = stream_chat(base_url=base_url, request_body=make_note_request(settings=settings, pair=pair),
                                  timeout=settings["TIMEOUT_SECONDS"])
        note_result.update(check_note(content=note_result["content"], source_text=pair["text"]))
        note_result["id"] = pair["id"]
        single_rows.append(note_result)
        print(f'*1건:{pair["id"]} ttft={note_result["ttft_ms"]}ms total={note_result["total_ms"]}ms '
              f'tok={note_result["completion_tokens"]} {note_result["decode_tok_s"]}tok/s '
              f'finish={note_result["finish_reason"]} json={note_result["json_ok"]} '
              f'facts={note_result["facts"]} quote_ok={note_result["quote_ok"]}')
    raw_rows.extend(single_rows)
    results["single"] = single_rows

    # 5) 6개 동시
    parallel_pairs = pairs[2:2 + parallel_count]
    parallel_requests:list = []
    for pair in parallel_pairs:
        parallel_requests.append(make_note_request(settings=settings, pair=pair))

    # 스레드마다 stream_chat 1건 => 이름 있는 함수로 감싸서 executor 에 넘긴다
    def run_one(request_body:dict)->dict:
        return stream_chat(base_url=base_url, request_body=request_body, timeout=settings["TIMEOUT_SECONDS"])

    start_time = time.perf_counter()
    with ThreadPoolExecutor(max_workers=parallel_count) as executor:
        parallel_results = list(executor.map(run_one, parallel_requests))
    wall_ms = (time.perf_counter() - start_time) * 1000.0

    parallel_rows:list = []
    total_completion_tokens = 0
    for pair, note_result in zip(parallel_pairs, parallel_results):
        note_result.update(check_note(content=note_result["content"], source_text=pair["text"]))
        note_result["id"] = pair["id"]
        parallel_rows.append(note_result)
        total_completion_tokens += note_result["completion_tokens"]
    raw_rows.extend(parallel_rows)

    # 동시 처리 요약
    each_total_ms = [row["total_ms"] for row in parallel_rows]                    # 요청별 걸린 시간
    each_tok_s = [row["decode_tok_s"] for row in parallel_rows if row["decode_tok_s"]]  # 요청별 디코딩 속도
    results["parallel"] = {
        "count": parallel_count,
        "wall_ms": round(wall_ms, 1),
        "each_total_ms": latency_summary(ms_list=each_total_ms),
        "each_decode_tok_s": latency_summary(ms_list=each_tok_s) if each_tok_s else None,
        "total_completion_tokens": total_completion_tokens,
        "aggregate_tok_s": round(total_completion_tokens / (wall_ms / 1000.0), 1),
        "json_ok": sum(row["json_ok"] for row in parallel_rows),
        "finish_length": sum(1 for row in parallel_rows if row["finish_reason"] == "length"),
        "facts": sum(row["facts"] for row in parallel_rows),
        "quote_ok": sum(row["quote_ok"] for row in parallel_rows),
    }
    print(f'*{parallel_count}개 동시:{json.dumps(results["parallel"], ensure_ascii=False)}')

    # 6) 저장 (원본은 생성 글 포함 → logs/)
    save_jsonl(path=os.path.join(settings["OUT_DIR"], "qwen4b_notes.jsonl"), rows=raw_rows)
    summary_results = dict(results)
    summary_results["single"] = [{k: v for k, v in row.items() if k != "content"} for row in single_rows]  # 요약에는 생성 글 뺌
    summary_path = os.path.join(settings["OUT_DIR"], "qwen4b_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, ensure_ascii=False, indent=2)
    print(f'*요약 저장:{summary_path}')
    print('=' * 80)


if __name__ == "__main__":
    main()
