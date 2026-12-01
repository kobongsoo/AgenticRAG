#----------------------------------------------------------------------
# Qwen3.8-27B 생성 속도 측정 (AgenticRAG 개발 0단계, 설계서 4.5 · 12.1)
# - AgenticRAG 의 실제 작업과 비슷한 4가지 경우로 잰다
#     decode    : 짧은 입력 · 긴 출력 (순수 생성 속도)
#     summarize : 근거 청크 4개 → 근거 노트 JSON (설계서 6.4 프롬프트)
#     generate  : 근거 청크 10개 → 답변 (설계서 6.7 simple 프롬프트)
#     reason    : 근거 청크 6개 → 추론 JSON, thinking 켬 (설계서 6.6)
# - 서버가 응답에 주는 timings(입력 처리 ms · 생성 tok/s · 캐시 토큰)를 그대로 모은다
# - 설치 : uv pip install pymongo httpx pyyaml   (AgenticRAG/.venv)
# - 실행 : cd AgenticRAG
#          .venv/bin/python tools/qwen_bench/qwen_bench.py --label mtp_on
#          .venv/bin/python tools/qwen_bench/qwen_bench.py --label mtp_off --url http://127.0.0.1:8082/v1/chat/completions
# - 출처 : mlx_vlm.server (OpenAI 호환 /v1/chat/completions, 응답 timings 필드)
# - 근거는 로컬 MongoDB(agentic_rag_check.chunks, tools/mongo_check 로 넣은 것)에서 한국어 전문 검색으로 가져온다
#----------------------------------------------------------------------
import argparse
import json
import os
import time

import httpx    # pip install httpx
import yaml     # pip install pyyaml
from pymongo import MongoClient   # pip install pymongo

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
AGENTIC_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # AgenticRAG 폴더
SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.yaml")
REQUEST_TIMEOUT_SEC = 600          # 요청 하나 최대 대기 (thinking 은 길다)

# 순수 생성 속도용 질문 (근거 없음, 길게 답하게)
DECODE_PROMPTS = [
    "회사에서 문서 중앙화 시스템을 도입할 때 고려해야 할 점을 자세히 설명해 줘.",
    "신입 사원 교육 프로그램을 설계하는 방법을 단계별로 자세히 설명해 줘.",
    "사내 보안 교육에서 다뤄야 할 주제들을 항목별로 자세히 설명해 줘.",
]

# 설계서 6.4 Summarize 프롬프트
SUMMARIZE_PROMPT = """너는 회사 문서에서 질문에 필요한 사실만 뽑는 도우미다.
[질문] {question}
{evidence}

아래 JSON 하나로만 답하라. 근거에 없는 내용은 쓰지 마라.
- facts: 질문과 관련된 사실. claim(한 문장), quote(근거 원문 그대로, 40자 이내), page
- conditions: 예외·적용 대상·기간·승인 조건 (원문 표현 유지)
- numbers: 금액·일수·비율 등 숫자는 단위까지 원문 그대로
- 관련 사실이 없으면 {{"facts": []}}"""

# 설계서 6.7 Generate (simple) 프롬프트
GENERATE_PROMPT = """너는 회사 문서 기반 질의응답 도우미다. 아래 [근거]만 사용해 [질문]에 한국어로 답하라.
- 질문과 관련 없는 근거는 무시하라.
- 근거에 있는 숫자·조건·기간·적용 대상을 정확히 옮기고, 문장 끝에 근거 번호를 [E1]처럼 붙여라.
- 근거끼리 내용이 다르면 둘 다 조건과 함께 밝혀라.
- 근거에 답이 없으면 추측하지 말고 정확히 "제공된 문서에서 해당 내용을 찾을 수 없습니다." 라고만 답하라.
- 5문장 이내, 필요하면 번호 목록.
[근거]
{evidence}
[질문] {question}"""

# 설계서 6.6 Reason 프롬프트
REASON_PROMPT = """[질문] {question}
[근거]
{evidence}

다음 JSON으로 답하라.
{{"answerable": true|false,
 "conclusions": [{{"claim": "…", "because": ["E1", "E3"], "calc": "계산식이 있으면 식"}}],
 "missing": ["확인되지 않은 항목"],
 "plan": "답변 구성 방향 한 줄",
 "conflict_policy": "상충이 있으면 어떻게 안내할지"}}"""


#----------------------------------------------------------------------
# 설정 파일 읽기 => 경로 값은 AgenticRAG 기준 절대경로로
# -in : path = 'tools/qwen_bench/settings.yaml'
# -out: settings:dict
#----------------------------------------------------------------------
def load_settings(path:str)->dict:
    assert os.path.isfile(path), f'settings not found:{path}'
    with open(path, encoding="utf-8") as f:
        settings:dict = yaml.safe_load(f)
    for key in ["EVALSET_V2", "RESULT_DIR"]:
        settings[key] = os.path.normpath(os.path.join(AGENTIC_ROOT, settings[key]))
    return settings


#----------------------------------------------------------------------
# 평가셋에서 질문 고르기 => 이전 대화 없는 답할 수 있는 문항만, 경우마다 겹치지 않게
# -in : path = 'dataset/eval/evalset_v2.jsonl'
# -out: normal_questions:list = 일반 질문 (single · multi 유형), reasoning_questions:list = 추론 유형 질문
#----------------------------------------------------------------------
def load_questions(path:str):
    normal_questions:list = []
    reasoning_questions:list = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            item = json.loads(line)
            is_answerable = len(item.get("doc_ids", [])) > 0      # 문서에 답이 있는 문항
            has_no_history = len(item.get("history", [])) == 0     # 이전 대화 없는 문항
            if not (is_answerable and has_no_history):
                continue
            if item.get("type") == "reasoning":
                reasoning_questions.append(item["question"])
            else:
                normal_questions.append(item["question"])
    return normal_questions, reasoning_questions


#----------------------------------------------------------------------
# 질문으로 근거 청크 가져오기 (한국어 전문 검색) => [E1] [E2] … 번호를 붙인 근거 글
# -in : collection = pymongo 컬렉션
# -in : question = '출장 숙박비 한도는?'
# -in : chunk_count = 4
# -in : index_name = 'chunks_text_ko'
# -out: evidence_text:str = "[E1] …\n\n[E2] …"
#----------------------------------------------------------------------
def fetch_evidence(collection, question:str, chunk_count:int, index_name:str)->str:
    pipeline = [
        {"$search": {"index": index_name, "text": {"query": question, "path": ["text", "doc_title"]}}},
        {"$limit": chunk_count},
        {"$project": {"text": 1}},
    ]
    hits = list(collection.aggregate(pipeline))

    parts:list = []
    for number, hit in enumerate(hits, start=1):
        parts.append(f'[E{number}] {hit["text"]}')
    evidence_text = "\n\n".join(parts)
    return evidence_text


#----------------------------------------------------------------------
# 생성 요청 한 번 보내고 서버 timings 모으기
# -in : client = httpx.Client
# -in : url = 'http://127.0.0.1:8080/v1/chat/completions'
# -in : model = 'mlx-community/Qwen3.8-27B-4bit'
# -in : prompt = 사용자 메시지
# -in : max_tokens = 400
# -option : thinking = True 이면 생각 모드 켬 (default=False)
# -option : json_mode = True 이면 JSON 객체로 답하게 함 (default=False)
# -out: record:dict = {prompt_tokens, cache_tokens, prompt_ms, prefill_tps, completion_tokens, decode_tps, wall_ms, peak_memory_gb, text}
#----------------------------------------------------------------------
def call_llm(client, url:str, model:str, prompt:str, max_tokens:int, thinking:bool=False, json_mode:bool=False)->dict:
    assert prompt, f'prompt is empty'

    # 요청 데이터 설정
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,                                       # 0 = 가장 확률 높은 토큰만 (재현성)
        "chat_template_kwargs": {"enable_thinking": thinking},  # thinking 켬/끔 (서버 기본은 켬이라 매번 명시)
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    # POST 요청 보내기 · 전체 시간 재기
    start_time = time.time()
    response = client.post(url, json=body, timeout=REQUEST_TIMEOUT_SEC)
    wall_ms = (time.time() - start_time) * 1000
    response.raise_for_status()
    data = response.json()

    # 응답의 timings · usage 정리
    timings = data.get("timings", {})
    usage = data.get("usage", {})
    message = data["choices"][0]["message"]
    record = {
        "prompt_tokens": usage.get("prompt_tokens"),
        "cache_tokens": timings.get("cache_n"),                 # 접두 캐시로 다시 계산하지 않은 입력 토큰
        "prompt_ms": timings.get("prompt_ms"),                  # 입력 처리(prefill) 시간
        "prefill_tps": timings.get("prompt_per_second"),        # 입력 처리 속도 (토큰/초)
        "completion_tokens": usage.get("completion_tokens"),
        "decode_ms": timings.get("predicted_ms"),               # 생성 시간
        "decode_tps": timings.get("predicted_per_second"),      # 생성 속도 (토큰/초)
        "wall_ms": wall_ms,                                     # 요청~응답 전체 (Mac 안 왕복 포함)
        "peak_memory_gb": timings.get("peak_memory"),
        "finish_reason": data["choices"][0].get("finish_reason"),
        "text": (message.get("content") or "")[:300],           # 결과 확인용 앞부분만
        "reasoning_chars": len(message.get("reasoning_content") or message.get("reasoning") or ""),
    }
    return record


#----------------------------------------------------------------------
# 측정 경우 목록 만들기 => (경우 이름, 프롬프트, max_tokens, thinking, json_mode)
# -in : collection = pymongo 컬렉션
# -in : settings = 설정 dict
# -out: cases:list
#----------------------------------------------------------------------
def build_cases(collection, settings:dict)->list:
    cases:list = []
    normal_questions, reasoning_questions = load_questions(path=settings["EVALSET_V2"])
    runs:int = settings["RUNS_PER_CASE"]
    index_name:str = settings["TEXT_INDEX_KO"]

    # 1) decode — 근거 없는 긴 답변
    for prompt in DECODE_PROMPTS[:runs]:
        cases.append(("decode", prompt, settings["MAX_TOKENS_DECODE"], False, False))

    # 2) summarize — 일반 질문 앞쪽부터 (경우끼리 질문이 겹치지 않게 구간을 나눔)
    for question in normal_questions[0:runs]:
        evidence = fetch_evidence(collection=collection, question=question, chunk_count=settings["SUMMARIZE_CHUNKS"], index_name=index_name)
        prompt = SUMMARIZE_PROMPT.format(question=question, evidence=evidence)
        # [bong][2026-12-01] json_mode 끔 — mlx_vlm 0.8.0 은 MTP(추측 디코딩)와 response_format 을 함께 못 쓴다
        # => 500 "Structured response_format is not supported with speculative decoding." (프롬프트로만 JSON 요구)
        cases.append(("summarize", prompt, settings["MAX_TOKENS_SUMMARIZE"], False, False))

    # 3) generate — 일반 질문 다음 구간
    for question in normal_questions[20:20 + runs]:
        evidence = fetch_evidence(collection=collection, question=question, chunk_count=settings["GENERATE_CHUNKS"], index_name=index_name)
        prompt = GENERATE_PROMPT.format(question=question, evidence=evidence)
        cases.append(("generate", prompt, settings["MAX_TOKENS_GENERATE"], False, False))

    # 4) reason — 추론 유형 질문, thinking 켬
    for question in reasoning_questions[0:settings["REASON_RUNS"]]:
        evidence = fetch_evidence(collection=collection, question=question, chunk_count=settings["REASON_CHUNKS"], index_name=index_name)
        prompt = REASON_PROMPT.format(question=question, evidence=evidence)
        cases.append(("reason", prompt, settings["MAX_TOKENS_REASON"], True, False))

    return cases


#----------------------------------------------------------------------
# 경우별 평균 표 출력 (마크다운)
# -in : label = 'mtp_on'
# -in : records = 측정 기록 목록
# -out: 없음 (print)
#----------------------------------------------------------------------
def print_summary(label:str, records:list):
    print(f'\n### {label}')
    print('| 경우 | 횟수 | 입력 토큰 | 캐시 토큰 | 입력 처리 ms | 입력 tok/s | 출력 토큰 | 생성 tok/s | 전체 ms |')
    print('|---|---|---|---|---|---|---|---|---|')

    # 경우 이름 → 기록 목록
    by_case:dict = {}
    for record in records:
        by_case.setdefault(record["case"], []).append(record)

    for case_name, case_records in by_case.items():
        count = len(case_records)

        # 평균 내기 (값이 None 이면 0 으로)
        def average(key:str)->float:
            total = 0.0
            for record in case_records:
                total += record.get(key) or 0
            return total / count

        print('| {} | {} | {:.0f} | {:.0f} | {:.0f} | {:.0f} | {:.0f} | {:.1f} | {:.0f} |'.format(
            case_name, count, average("prompt_tokens"), average("cache_tokens"), average("prompt_ms"),
            average("prefill_tps"), average("completion_tokens"), average("decode_tps"), average("wall_ms")))


#----------------------------------------------------------------------
# 시작점 => 경우 만들기 → 순서대로 요청 → 결과 저장 · 표 출력
#----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="결과 이름 (예: mtp_on, mtp_off)")
    parser.add_argument("--url", default=None, help="생성 서버 주소 (없으면 settings.yaml LLM_URL)")
    args = parser.parse_args()

    settings = load_settings(SETTINGS_PATH)
    url = args.url if args.url else settings["LLM_URL"]

    # 1) 근거를 가져올 MongoDB 연결 · 경우 만들기
    mongo = MongoClient(settings["MONGO_URI"])
    collection = mongo[settings["MONGO_DB"]][settings["MONGO_COLLECTION"]]
    cases = build_cases(collection=collection, settings=settings)
    print('=' * 80)
    print(f'*label:{args.label}  url:{url}  경우:{len(cases)}개')

    # 2) 순서대로 요청 (동시에 보내지 않는다 — 한 건씩 속도를 재기 위해)
    records:list = []
    with httpx.Client() as client:
        # 첫 요청은 모델 · 캐시 데우기용 (기록하지 않음)
        call_llm(client=client, url=url, model=settings["LLM_MODEL"], prompt="안녕하세요", max_tokens=8)

        for case_index, (case_name, prompt, max_tokens, thinking, json_mode) in enumerate(cases, start=1):
            record = call_llm(client=client, url=url, model=settings["LLM_MODEL"], prompt=prompt,
                              max_tokens=max_tokens, thinking=thinking, json_mode=json_mode)
            record["case"] = case_name
            records.append(record)
            print(f'\t[{case_index}/{len(cases)}] {case_name}: 입력 {record["prompt_tokens"]} · 출력 {record["completion_tokens"]} '
                  f'· 생성 {record["decode_tps"]:.1f} tok/s · 전체 {record["wall_ms"]/1000:.1f}초 ({record["finish_reason"]})', flush=True)

    # 3) 결과 저장 · 표 출력
    os.makedirs(settings["RESULT_DIR"], exist_ok=True)
    result_path = os.path.join(settings["RESULT_DIR"], f'{args.label}.json')
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump({"label": args.label, "url": url, "records": records}, f, ensure_ascii=False, indent=2)
    print(f'*저장:{result_path}')
    print_summary(label=args.label, records=records)
    print('=' * 80)


if __name__ == "__main__":
    main()
