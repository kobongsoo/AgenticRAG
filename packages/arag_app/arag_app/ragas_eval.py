#----------------------------------------------------------------------
# RAGAS 지표 채점 (AR-005 User Story 2) — 평가(eval run)가 끝난 뒤 따로 돌리는 단계
# - 읽기 : eval/runs/<이름>.jsonl 의 질문 · 답 · 근거 글(evidence_texts) + 평가셋 정답(reference)
#          => 검색 · 답변을 다시 하지 않는다 (FR-005b)
# - 지표 : context_precision(정답 기준) · context_recall · faithfulness (ragas.metrics.collections, plan 결정 6)
#     · 답 없음 문항   → precision · recall 빼고 셈 (정답이 '문서에 없음' 이라 근거 비교가 뜻이 없음)
#     · 거절한 문항    → faithfulness 빼고 셈 (답에 주장 문장이 없음)
#     · 근거 글 없는 줄 → 셋 다 뺌
#     · 채점 모델이 형식에 안 맞는 답을 내면 그 지표만 null (비운 수를 보고서에 적음)
# - 채점 LLM : [eval.ragas.judge] 의 OpenAI 호환 로컬 서버 (기본값 없음 — 꼭 적어야 함)
#     · 답변 모델([llm])과 주소 또는 모델이 같으면 거부 (자기 선호 편향, FR-005a). allow_self_judge = true 면 돌리되 표시
# - 임베딩 : [embed] 로컬 서버 (bge-m3-ko) — 라이브러리 기본값(OpenAI)을 찾지 않게 직접 연결 (FR-005c)
#     => ragas 0.4.4 의 위 세 지표는 임베딩을 쓰지 않는다. 그래도 래퍼를 끼워 두고 채점 전에 한 번 불러 연결을 확인한다
# - 폐쇄망 : 채점하는 동안 judge · embed 주소 밖으로 나가는 연결은 모두 막는다 (socket 단계, SC-004)
#            ragas 사용 통계(외부 주소)도 RAGAS_DO_NOT_TRACK=true 로 끄고, 혹시 나가도 위에서 막힘
# - 결과 : eval/runs/<이름>.ragas.<채점모델 짧은 이름>[.<꼬리표>].jsonl (문항별) · .json (평균)
# - 설치 : uv pip install ragas==0.4.4   (선택 설치 — 없으면 eval ragas 가 안내 후 종료 코드 2)
# - 출처 : https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시 (cli.py 가 부름)
# .venv/bin/python -m arag_app eval ragas --name r1                          # 설정의 [eval.ragas.judge] 로
# .venv/bin/python -m arag_app eval ragas --name r1 --judge-config config/config.ragas27b.toml --tag t2
# summary, exit_code = asyncio.run(run_ragas(config=config, name="r1"))
#--------------------------------------------------------------------------------
import asyncio
import json
import math
import os
import re
import socket
import time
import tomllib
from contextlib import contextmanager
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx     # pip install httpx

from .evaluate import items_for_rows, read_jsonl

# 설정을 config/ 폴더로 옮긴 판에만 있는 함수 (이름만 주면 config/ 안에서 찾음) — 없는 판에서도 돌게
try:
    from .config import resolve_config_path
except ImportError:
    resolve_config_path = None


__all__ = ["run_ragas", "resolve_judge", "check_self_judge", "build_samples", "allow_only_hosts",
           "BlockedHostError", "judge_short_name", "RAGAS_METRICS"]
#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
RAGAS_METRICS = ["context_precision", "context_recall", "faithfulness"]   # 계산하는 지표 (plan 결정 6)
DEFAULT_JUDGE_CONCURRENCY = 1      # 채점 동시 문항 수 — Mac 한 대 mlx 서버는 어차피 차례로 처리
DEFAULT_JUDGE_TIMEOUT_SEC = 300    # 채점 요청 하나 제한 시간(초)
DEFAULT_JUDGE_MAX_TOKENS = 2048    # 채점 응답 최대 토큰 (문장 목록 · 판정 JSON)
JUDGE_RETRIES = 2                  # JSON 형식이 틀리면 다시 묻는 횟수
SERVER_RETRIES = 1                 # 채점 서버 5xx · 시간초과면 다시 보내는 횟수 (메모리 부족 같은 일시 오류)
SERVER_RETRY_WAIT_SEC = 10         # 다시 보내기 전 기다리는 시간(초)
MAX_CONSECUTIVE_SERVER_FAILURES = 3   # 연달아 이만큼 문항이 서버 오류뿐이면 채점을 멈춤 (서버가 죽었는데 빈 값만 쌓이지 않게)
STABILITY_LIMIT = 0.03             # 같은 채점 모델로 두 번 돌린 평균 차이 상한 (SC-005) — 넘으면 경고
EXIT_OK = 0
EXIT_SERVER_FAILED = 1             # 채점 서버 오류로 중간에 멈춤
EXIT_REFUSED = 2                   # 설치 안 됨 · 설정 없음 · 자기 채점 · 근거 글 없음 (spec US2-2 · 3 · 4)

LOCAL_HOST_NAMES = {"localhost", "127.0.0.1", "::1"}   # 같은 컴퓨터를 뜻하는 이름 (서로 같은 것으로 봄)

# 채점 LLM 에 주는 시스템 지시 — 답을 JSON 하나로만 (mlx 서버는 response_format 을 못 받아 프롬프트로 요구)
JUDGE_SYSTEM_PROMPT = (
    "You are a strict evaluation assistant. Reply with exactly one JSON object that matches the JSON schema below. "
    "Do not add markdown fences or any explanation outside the JSON. Keep statements in the original language.\n"
    "JSON schema:\n{schema}"
)


#######################################################################################################
# 허용 목록 밖 연결을 막는 장치 (폐쇄망 확인 — FR-005c · SC-004)
#######################################################################################################
class BlockedHostError(ConnectionRefusedError):
    pass


#----------------------------------------------------------------------
# 주소 이름 맞추기 => localhost · 127.0.0.1 · ::1 은 같은 것으로, 나머지는 소문자로
# -in : host = 'LocalHost' | '10.10.4.10'
# -out: key:str
#----------------------------------------------------------------------
def _host_key(host)->str:
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    text = str(host).strip().lower().strip("[]")
    if text in LOCAL_HOST_NAMES:
        return "localhost"
    return text


#----------------------------------------------------------------------
# with 문 안에서 허용한 주소로만 연결되게 함 => 그 밖은 BlockedHostError, 시도는 blocked 목록에 남김
# => socket.getaddrinfo(이름 찾기)와 socket.socket.connect(연결)를 잠시 바꿔 끼운다
#    httpx · requests · urllib · asyncio 모두 이 둘을 거치므로 라이브러리 종류와 상관없이 막힌다
# -in : allowed_hosts = ['127.0.0.1', '10.10.4.10']
# -out: blocked:list = 막힌 시도 [{"host": "api.openai.com", "at": "getaddrinfo"}] (with 문이 끝난 뒤에도 읽을 수 있음)
#----------------------------------------------------------------------
@contextmanager
def allow_only_hosts(allowed_hosts:list):
    assert len(allowed_hosts) > 0, f'allowed_hosts is empty'

    # 1) 허용 이름 · IP 모으기 (이름은 미리 IP 로 풀어 둠 — connect 는 IP 로 들어오므로)
    original_getaddrinfo = socket.getaddrinfo
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    allowed_keys:set = set()
    for host in allowed_hosts:
        allowed_keys.add(_host_key(host))
        try:
            for info in original_getaddrinfo(host, None):
                allowed_keys.add(_host_key(info[4][0]))
        except OSError:
            pass                    # 못 풀어도 이름은 허용 목록에 있음

    blocked:list = []

    #------------------------------------------------------------------
    # 허용인지 보기 => 아니면 기록하고 예외
    #------------------------------------------------------------------
    def check_host(host, where:str):
        if host is None:
            return
        key = _host_key(host)
        if key in allowed_keys:
            return
        blocked.append({"host": key, "at": where})
        raise BlockedHostError(f'허용 목록 밖 주소로 나가는 연결을 막음:{key}')

    #------------------------------------------------------------------
    # 바꿔 끼울 함수들
    #------------------------------------------------------------------
    def guarded_getaddrinfo(host, *args, **kwargs):
        check_host(host, "getaddrinfo")
        return original_getaddrinfo(host, *args, **kwargs)

    def guarded_connect(sock, address):
        is_inet = isinstance(address, tuple) and len(address) >= 2     # AF_UNIX(문자열 경로)는 그대로 둠
        if is_inet:
            check_host(address[0], "connect")
        return original_connect(sock, address)

    def guarded_connect_ex(sock, address):
        is_inet = isinstance(address, tuple) and len(address) >= 2
        if is_inet:
            check_host(address[0], "connect_ex")
        return original_connect_ex(sock, address)

    socket.getaddrinfo = guarded_getaddrinfo
    socket.socket.connect = guarded_connect
    socket.socket.connect_ex = guarded_connect_ex
    try:
        yield blocked
    finally:
        # 반드시 되돌림 (다른 명령 · 시험에 영향 없게)
        socket.getaddrinfo = original_getaddrinfo
        socket.socket.connect = original_connect
        socket.socket.connect_ex = original_connect_ex


#######################################################################################################
# 채점 LLM 호출기 (OpenAI 호환 /v1/chat/completions) — ragas 와 상관없는 순수 HTTP 부분
#######################################################################################################
class JudgeClient:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : judge = {"url": "http://127.0.0.1:8090/v1/chat/completions", "model": "mlx-community/Qwen3.8-27B-4bit", …}
    #------------------------------------------------------------------
    def __init__(self, judge:dict):
        assert judge.get("url"), f'judge url is empty'
        assert judge.get("model"), f'judge model is empty'
        self.url = judge["url"]
        self.model = judge["model"]
        self.timeout_sec = judge.get("timeout_sec", DEFAULT_JUDGE_TIMEOUT_SEC)
        self.max_tokens = judge.get("max_tokens", DEFAULT_JUDGE_MAX_TOKENS)
        self.calls = 0                  # 채점 요청 수
        self.format_errors = 0          # JSON 형식이 틀려 다시 물은 수
        self.service_seconds = 0.0      # 채점 요청에 쓴 시간 합(초)

    #------------------------------------------------------------------
    # 구조화 응답 받기 => 스키마를 시스템 지시에 넣고, 응답에서 JSON 을 꺼내 pydantic 모델로
    # -in : prompt = ragas 가 만든 프롬프트 글, response_model = pydantic 모델 클래스
    # -out: response_model 객체 (형식이 끝내 틀리면 ValueError)
    #------------------------------------------------------------------
    async def agenerate(self, prompt:str, response_model):
        schema_text = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        system_text = JUDGE_SYSTEM_PROMPT.format(schema=schema_text)
        messages = [{"role": "system", "content": system_text}, {"role": "user", "content": prompt}]

        last_error = ""
        for attempt in range(JUDGE_RETRIES + 1):
            content = await self._chat(messages=messages)
            try:
                data = extract_json_object(content)
                return response_model.model_validate(data)
            except Exception as e:
                # 형식이 틀리면 틀린 점을 알려 주고 다시 (마지막이면 포기)
                self.format_errors += 1
                last_error = f'{type(e).__name__}: {e}'[:300]
                messages = messages[:2] + [
                    {"role": "assistant", "content": content[:2000]},
                    {"role": "user", "content": f'The reply was not valid for the schema ({last_error}). '
                                                f'Reply again with only the JSON object.'},
                ]
        raise ValueError(f'채점 응답 형식 오류:{last_error}')

    #------------------------------------------------------------------
    # 채팅 요청 한 번 => thinking 은 끔 (채점은 JSON 만 받으면 됨, 시간 절약)
    # -in : messages = [{"role": …, "content": …}]
    # -out: content:str
    #------------------------------------------------------------------
    async def _chat(self, messages:list)->str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,                                   # 0 = 늘 같은 판정 (재현성, SC-005)
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},  # Qwen 계열 thinking 끔 (llm.py 와 같은 방식)
        }
        start_time = time.time()
        body:dict = {}
        for attempt in range(SERVER_RETRIES + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_sec, trust_env=False) as client:   # trust_env=False : 프록시 환경변수 무시
                    response = await client.post(self.url, json=payload)
                    response.raise_for_status()
                    body = response.json()
                break
            except (httpx.HTTPStatusError, httpx.TimeoutException) as e:
                # [bong][2026-12-16] 5xx(서버 메모리 부족 등) · 시간초과는 잠깐 쉬고 한 번 더 — 4xx 는 요청이 잘못된 것이라 그대로
                is_server_error = isinstance(e, httpx.TimeoutException) or e.response.status_code >= 500
                if not is_server_error or attempt >= SERVER_RETRIES:
                    raise
                print(f'\t[warn]채점 서버 오류, {SERVER_RETRY_WAIT_SEC}초 뒤 다시:{type(e).__name__}')
                await asyncio.sleep(SERVER_RETRY_WAIT_SEC)
        self.calls += 1
        self.service_seconds += time.time() - start_time
        return body["choices"][0]["message"]["content"] or ""


#----------------------------------------------------------------------
# 모델 응답에서 JSON 객체 하나 꺼내기 => <think>…</think> · ```json 울타리 · 앞뒤 설명을 걷어냄
# -in : content = '```json\n{"statements": ["…"]}\n```'
# -out: data:dict
#----------------------------------------------------------------------
def extract_json_object(content:str)->dict:
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)   # thinking 블록 제거
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("JSON 객체 없음")
    return json.loads(text[start:end + 1])


#######################################################################################################
# 임베딩 호출기 ([embed] — OpenAI 호환 /v1/embeddings)
#######################################################################################################
class EmbedClient:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : embed = {"url": "http://10.10.4.10:18002/v1/embeddings", "model": "bge-m3-ko", "timeout_sec": 120}
    #------------------------------------------------------------------
    def __init__(self, embed:dict):
        assert embed.get("url"), f'embed url is empty'
        self.url = embed["url"]
        self.model = embed.get("model", "")
        self.timeout_sec = embed.get("timeout_sec", 120)
        self.calls = 0

    #------------------------------------------------------------------
    # 글 여러 개 임베딩
    # -in : texts = ['…', '…']
    # -out: vectors:list
    #------------------------------------------------------------------
    async def aembed_texts(self, texts:list)->list:
        payload = {"model": self.model, "input": list(texts)}
        async with httpx.AsyncClient(timeout=self.timeout_sec, trust_env=False) as client:
            response = await client.post(self.url, json=payload)
            response.raise_for_status()
            body = response.json()
        self.calls += 1
        vectors:list = []
        for row in body["data"]:
            vectors.append(row["embedding"])
        return vectors

    #------------------------------------------------------------------
    # 글 하나 임베딩 (동기) — ragas 동기 인터페이스용
    #------------------------------------------------------------------
    def embed_texts_sync(self, texts:list)->list:
        payload = {"model": self.model, "input": list(texts)}
        with httpx.Client(timeout=self.timeout_sec, trust_env=False) as client:
            response = client.post(self.url, json=payload)
            response.raise_for_status()
            body = response.json()
        self.calls += 1
        return [row["embedding"] for row in body["data"]]   # 응답에서 벡터만 뽑아 목록으로


#----------------------------------------------------------------------
# ragas 가 받는 모양으로 감싸기 => ragas 를 import 한 뒤에만 부른다 (선택 설치라 모듈 맨 위에서 import 하지 않음)
# -in : judge_client = JudgeClient, embed_client = EmbedClient
# -out: (ragas_llm, ragas_embeddings)
#----------------------------------------------------------------------
def make_ragas_wrappers(judge_client:JudgeClient, embed_client:EmbedClient):
    from ragas.embeddings.base import BaseRagasEmbedding    # pip install ragas==0.4.4
    from ragas.llms.base import InstructorBaseRagasLLM

    #------------------------------------------------------------------
    # 채점 LLM 래퍼 — ragas 지표는 InstructorBaseRagasLLM 만 받는다 (metrics/collections/base.py _validate_llm)
    #------------------------------------------------------------------
    class LocalJudgeLLM(InstructorBaseRagasLLM):
        def __init__(self, client:JudgeClient):
            self.client = client

        async def agenerate(self, prompt:str, response_model):
            return await self.client.agenerate(prompt=prompt, response_model=response_model)

        def generate(self, prompt:str, response_model):
            return asyncio.run(self.client.agenerate(prompt=prompt, response_model=response_model))

    #------------------------------------------------------------------
    # 임베딩 래퍼 — 라이브러리 기본값(OpenAI 임베딩) 대신 [embed] 로컬 서버
    #------------------------------------------------------------------
    class LocalEmbeddings(BaseRagasEmbedding):
        def __init__(self, client:EmbedClient):
            super().__init__(cache=None)
            self.client = client

        def embed_text(self, text:str, **kwargs):
            return self.client.embed_texts_sync([text])[0]

        async def aembed_text(self, text:str, **kwargs):
            vectors = await self.client.aembed_texts([text])
            return vectors[0]

    return LocalJudgeLLM(judge_client), LocalEmbeddings(embed_client)


#======================================================================
# 설정 · 검사
#======================================================================

#----------------------------------------------------------------------
# 채점 모델 설정 읽기 => --judge-config 파일의 [eval.ragas.judge] 가 있으면 그것, 없으면 지금 설정의 값
# -in : config = 지금 설정 dict
# -option : judge_config_path = 'config/config.ragas27b.toml' (default='')
# -out: judge:dict = {"url", "model", "allow_self_judge", "concurrency", "timeout_sec", "max_tokens"}
#----------------------------------------------------------------------
def resolve_judge(config:dict, judge_config_path:str="")->dict:
    judge_section = config.get("eval", {}).get("ragas", {}).get("judge", {})
    if judge_config_path:
        if resolve_config_path is not None:
            judge_config_path = resolve_config_path(judge_config_path)   # 이름만 주면 config/ 안에서 찾음 (--config 와 같은 규칙)
        with open(judge_config_path, "rb") as f:
            other_config = tomllib.load(f)
        judge_section = other_config.get("eval", {}).get("ragas", {}).get("judge", {})

    judge = {
        "url": judge_section.get("url", ""),                         # 기본값 없음 — 꼭 적어야 함 (FR-005)
        "model": judge_section.get("model", ""),
        "allow_self_judge": bool(judge_section.get("allow_self_judge", False)),
        "concurrency": int(judge_section.get("concurrency", DEFAULT_JUDGE_CONCURRENCY)),
        "timeout_sec": judge_section.get("timeout_sec", DEFAULT_JUDGE_TIMEOUT_SEC),
        "max_tokens": judge_section.get("max_tokens", DEFAULT_JUDGE_MAX_TOKENS),
    }
    return judge


#----------------------------------------------------------------------
# 주소 비교용으로 맞추기 => 'http://localhost:8085/v1/chat/completions/' → 'localhost:8085/v1/chat/completions'
# -in : url
# -out: key:str
#----------------------------------------------------------------------
def _url_key(url:str)->str:
    parsed = urlparse(url.strip())
    host = _host_key(parsed.hostname or "")
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    path = parsed.path.rstrip("/")
    return f'{host}:{port}{path}'


#----------------------------------------------------------------------
# 채점 모델이 답변 모델과 같은지 (자기 채점) => 주소가 같거나(같은 서버) 모델 이름이 같으면 같다고 봄
# -in : judge = {"url", "model"}, answer_llm = config["llm"] = {"url", "model"}
# -out: is_self:bool
#----------------------------------------------------------------------
def check_self_judge(judge:dict, answer_llm:dict)->bool:
    same_url = _url_key(judge.get("url", "")) == _url_key(answer_llm.get("url", ""))
    same_model = judge.get("model", "").strip() == answer_llm.get("model", "").strip()
    return same_url or same_model


#----------------------------------------------------------------------
# 채점 모델 짧은 이름 (결과 파일 이름용) => 'mlx-community/Qwen3.8-27B-4bit' → 'qwen3.8-27b-4bit'
# -in : model = 모델 이름 또는 경로
# -out: short:str
#----------------------------------------------------------------------
def judge_short_name(model:str)->str:
    base_name = model.rstrip("/").split("/")[-1].lower()
    short = re.sub(r"[^a-z0-9._-]+", "-", base_name).strip("-")
    if short == "":
        short = "judge"
    return short


#======================================================================
# 채점 표본 만들기
#======================================================================

#----------------------------------------------------------------------
# 결과 줄 + 평가 문항 → 채점 표본 목록 (지표마다 계산할지 · 뺄 이유)
# -in : rows = eval/runs/<이름>.jsonl 줄들, items_by_id = {id: 평가 문항}
# -out: samples:list = [{"id", "user_input", "response", "contexts", "reference", "skip": {지표: 이유}}]
#----------------------------------------------------------------------
def build_samples(rows:list, items_by_id:dict)->list:
    samples:list = []
    for row in rows:
        if "error" in row:
            continue                    # 평가 중 오류난 줄은 채점 대상이 아님
        item = items_by_id.get(row["id"], {})

        # 1) 질문 — 멀티턴이면 앞 질문을 함께 (판정 모델이 '그럼 …' 을 이해하게)
        question = item.get("question", row.get("query", ""))
        history = item.get("history") or []
        history_lines:list = []
        for turn in history:
            history_lines.append(f'이전 질문: {turn.get("q", "")}')
        if len(history_lines) > 0:
            user_input = "\n".join(history_lines) + f'\n질문: {question}'
        else:
            user_input = question

        contexts = row.get("evidence_texts")
        reference = item.get("reference", "")
        answerable = row.get("answerable", True)
        refused = bool(row.get("refused"))

        # 2) 지표마다 뺄 이유
        skip:dict = {}
        for metric_name in RAGAS_METRICS:
            reason = ""
            #-------------------------------------------------------------------
            if contexts is None:
                reason = "no_evidence_text"          # AR-005 전 결과 또는 save_evidence_text=false
            #-------------------------------------------------------------------
            elif len(contexts) == 0:
                reason = "no_context"                # 근거 없이 답함(direct · 거절)
            #-------------------------------------------------------------------
            elif metric_name in ["context_precision", "context_recall"] and not answerable:
                reason = "unanswerable"              # 정답이 '문서에 없음' — 근거 비교 뜻 없음
            #-------------------------------------------------------------------
            elif metric_name in ["context_precision", "context_recall"] and reference == "":
                reason = "no_reference"
            #-------------------------------------------------------------------
            elif metric_name == "faithfulness" and refused:
                reason = "refused"                   # 거절 답은 주장이 없음
            #-------------------------------------------------------------------
            elif metric_name == "faithfulness" and not row.get("answer"):
                reason = "no_answer"
            if reason:
                skip[metric_name] = reason

        samples.append({"id": row["id"], "type": row.get("type", ""), "user_input": user_input,
                        "response": row.get("answer", ""), "contexts": contexts or [], "reference": reference,
                        "answerable": answerable, "refused": refused, "skip": skip})
    return samples


#======================================================================
# 채점 실행
#======================================================================

#----------------------------------------------------------------------
# 표본 하나 채점 => 지표마다 ascore, 실패 · NaN 은 null
# -in : sample, metrics = {"context_precision": 지표 객체, …}
# -out: score_row:dict = {"id", "context_precision": 0.8 | None, …, "skipped": {…}, "failed": {…}}
#----------------------------------------------------------------------
async def score_sample(sample:dict, metrics:dict)->dict:
    score_row = {"id": sample["id"], "type": sample["type"], "skipped": dict(sample["skip"]), "failed": {}}
    start_time = time.time()

    for metric_name in RAGAS_METRICS:
        score_row[metric_name] = None
        if metric_name in sample["skip"]:
            continue

        metric = metrics[metric_name]
        try:
            #-------------------------------------------------------------------
            if metric_name == "faithfulness":
                result = await metric.ascore(user_input=sample["user_input"], response=sample["response"],
                                             retrieved_contexts=sample["contexts"])
            #-------------------------------------------------------------------
            else:   # context_precision · context_recall — 정답(reference) 기준
                result = await metric.ascore(user_input=sample["user_input"], reference=sample["reference"],
                                             retrieved_contexts=sample["contexts"])
            value = float(result.value)
            if math.isnan(value):
                score_row["failed"][metric_name] = "nan"      # 문장을 못 뽑음 등 — 비운 수에 셈
            else:
                score_row[metric_name] = round(value, 4)
        except Exception as e:
            # 형식 오류 등은 그 지표만 비우고 계속 (spec Edge Case)
            score_row["failed"][metric_name] = f'{type(e).__name__}: {e}'[:200]

    score_row["seconds"] = round(time.time() - start_time, 2)
    return score_row


#----------------------------------------------------------------------
# 문항별 점수 → 요약 (지표별 평균 · 계산 수 · 비운 수 · 뺀 수)
# -in : score_rows = score_sample 결과 목록
# -out: summary:dict
#----------------------------------------------------------------------
def summarize_scores(score_rows:list)->dict:
    summary:dict = {"item_count": len(score_rows)}
    null_count:int = 0
    for metric_name in RAGAS_METRICS:
        values:list = []
        failed:int = 0
        skipped:dict = {}
        for score_row in score_rows:
            if metric_name in score_row["skipped"]:
                reason = score_row["skipped"][metric_name]
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            if score_row.get(metric_name) is None:
                failed += 1
                continue
            values.append(score_row[metric_name])

        if len(values) > 0:
            summary[metric_name] = round(sum(values) / len(values), 4)
        else:
            summary[metric_name] = None
        summary[f'{metric_name}.n'] = len(values)              # 실제로 계산한 문항 수
        summary[f'{metric_name}.null'] = failed                # 채점 실패로 비운 수
        summary[f'{metric_name}.skipped'] = skipped            # 뺀 이유별 수
        null_count += failed
    summary["null_count"] = null_count
    return summary


#----------------------------------------------------------------------
# 같은 채점 모델로 돌린 다른 결과와 평균 차이 (SC-005) => 넘으면 경고
# -in : runs_dir, name, short = 채점 모델 짧은 이름, this_label = 이번 파일 꼬리 ('qwen3.8-27b-4bit.t2')
# -in : summary = 이번 요약
# -out: stability:dict = {"compared_with": [...], "max_diff": {지표: 차이}, "warning": bool}
#----------------------------------------------------------------------
def compare_stability(runs_dir:str, name:str, short:str, this_label:str, summary:dict)->dict:
    stability = {"compared_with": [], "max_diff": {}, "warning": False}
    prefix = f'{name}.ragas.'
    for file_name in sorted(os.listdir(runs_dir)):
        is_same_judge = file_name.startswith(f'{prefix}{short}') and file_name.endswith(".json")
        if not is_same_judge:
            continue
        label = file_name[len(prefix):-len(".json")]
        if label == this_label:
            continue
        is_same_or_tagged = label == short or label.startswith(f'{short}.')   # 다른 모델 이름이 앞이 같을 때 섞이지 않게
        if not is_same_or_tagged:
            continue

        with open(os.path.join(runs_dir, file_name), encoding="utf-8") as f:
            other_summary = json.load(f).get("summary", {})
        stability["compared_with"].append(label)
        for metric_name in RAGAS_METRICS:
            this_value = summary.get(metric_name)
            other_value = other_summary.get(metric_name)
            if this_value is None or other_value is None:
                continue
            diff = round(abs(this_value - other_value), 4)
            previous = stability["max_diff"].get(metric_name, 0.0)
            stability["max_diff"][metric_name] = max(previous, diff)
            if diff > STABILITY_LIMIT:
                stability["warning"] = True
    return stability


#----------------------------------------------------------------------
# eval ragas 본체 — 저장된 평가 결과를 RAGAS 로 채점해 파일에 씀
# -in : config, name = 평가 이름 ('r1')
# -option : judge_config_path = 채점 설정 파일 (default='' → 지금 설정의 [eval.ragas.judge])
# -option : tag = 결과 파일 꼬리표 (같은 채점 모델로 다시 돌릴 때 'r2' 등) (default='')
# -option : limit = 앞에서 N문항만 (0=전부)
# -option : judge_llm · embeddings = 시험용 가짜 (주면 서버 대신 씀, 차단 장치는 그대로)
# -out: (summary:dict, exit_code:int) — exit_code 0=성공, 1=채점 서버 오류로 중간에 멈춤, 2=거부(설치 · 설정 · 자기 채점 · 근거 글 없음)
#----------------------------------------------------------------------
async def run_ragas(config:dict, name:str, judge_config_path:str="", tag:str="", limit:int=0,
                    judge_llm=None, embeddings=None)->tuple:
    assert name, f'name is empty'
    runs_dir = config["eval"]["runs_dir"]

    # 1) 채점 모델 설정 — 없으면 거부 (기본값 없음, FR-005)
    judge = resolve_judge(config=config, judge_config_path=judge_config_path)
    if not judge["url"] or not judge["model"]:
        print('[error]eval ragas=>채점 모델이 없음 — 설정 [eval.ragas.judge] 에 url · model 을 적거나 --judge-config 를 주세요')
        return {"error": "no_judge"}, EXIT_REFUSED

    # 2) 자기 채점 검사 (FR-005a)
    answer_llm = config.get("llm", {})
    is_self = check_self_judge(judge=judge, answer_llm=answer_llm)
    if is_self and not judge["allow_self_judge"]:
        print(f'[error]eval ragas=>채점 모델이 답변 모델과 같음(자기 채점) — judge {judge["model"]} @ {judge["url"]} '
              f'/ 답변 [llm] {answer_llm.get("model", "")} @ {answer_llm.get("url", "")}')
        print('\t다른 모델을 [eval.ragas.judge] 에 적으세요 (꼭 같은 모델로 하려면 allow_self_judge = true — 보고서에 "자기 채점" 표시)')
        return {"error": "self_judge"}, EXIT_REFUSED
    if is_self:
        print('[warn]eval ragas=>자기 채점 — 참고만 (allow_self_judge = true)')

    # 3) 평가 결과 읽기 · 근거 글 확인 (FR-005b, spec US2-4)
    result_path = os.path.join(runs_dir, f'{name}.jsonl')
    rows = [row for row in read_jsonl(result_path) if "error" not in row]
    if len(rows) == 0:
        print(f'[error]eval ragas=>평가 결과가 없음:{result_path}')
        return {"error": "no_rows"}, EXIT_REFUSED
    rows_with_text = [row for row in rows if "evidence_texts" in row]     # 근거 글이 저장된 줄만
    if len(rows_with_text) == 0:
        print(f'[error]eval ragas=>근거 글 없음 — AR-005 전 결과입니다. eval run 을 다시 돌리세요 ({result_path})')
        return {"error": "no_evidence_text"}, EXIT_REFUSED
    if limit > 0:
        rows = rows[:limit]

    # 4) ragas 가져오기 (선택 설치, spec US2-2) — 사용 통계 끔
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    try:
        from ragas.metrics.collections import ContextPrecisionWithReference, ContextRecall, Faithfulness
    except ImportError as e:
        print(f'[error]eval ragas=>ragas 가 설치되지 않음 ({e.name}) — 평가 결과는 그대로입니다')
        print('\t설치 : uv pip install ragas==0.4.4')
        return {"error": "ragas_not_installed"}, EXIT_REFUSED

    items_by_id = items_for_rows(config=config, rows=rows)
    samples = build_samples(rows=rows, items_by_id=items_by_id)

    # 5) 채점 LLM · 임베딩 준비 (시험이면 가짜)
    embed_config = config.get("embed", {})
    judge_client = JudgeClient(judge=judge)
    embed_client = EmbedClient(embed=embed_config)
    if judge_llm is None or embeddings is None:
        real_llm, real_embeddings = make_ragas_wrappers(judge_client=judge_client, embed_client=embed_client)
        if judge_llm is None:
            judge_llm = real_llm
        if embeddings is None:
            embeddings = real_embeddings

    metrics = {
        "context_precision": ContextPrecisionWithReference(llm=judge_llm, name="context_precision"),
        "context_recall": ContextRecall(llm=judge_llm, name="context_recall"),
        "faithfulness": Faithfulness(llm=judge_llm, name="faithfulness"),
    }

    # 6) 허용 목록 = 채점 서버 + 임베딩 서버 (그 밖은 막음, FR-005c)
    allowed_hosts:list = []
    for url in [judge["url"], embed_config.get("url", "")]:
        host = urlparse(url).hostname
        if host:
            allowed_hosts.append(host)

    short = judge_short_name(judge["model"])
    label = short if tag == "" else f'{short}.{tag}'
    out_rows_path = os.path.join(runs_dir, f'{name}.ragas.{label}.jsonl')
    out_summary_path = os.path.join(runs_dir, f'{name}.ragas.{label}.json')
    print('=' * 80)
    print(f'*RAGAS 채점:{name} {len(samples)}문항 → {out_rows_path}')
    print(f'*채점 모델:{judge["model"]} @ {judge["url"]} (자기 채점 {is_self})')
    print(f'*임베딩:{embed_config.get("model", "")} @ {embed_config.get("url", "")}')
    print(f'*허용 주소:{allowed_hosts}')

    started_at = datetime.now(timezone.utc).isoformat()
    start_time = time.time()
    score_rows:list = []
    embed_check:dict = {}
    with allow_only_hosts(allowed_hosts) as blocked:
        # 6-1) 임베딩 연결 확인 — [embed] 로컬 서버로 한 번 (라이브러리 기본 OpenAI 를 찾지 않음을 확인)
        try:
            probe_vector = await embeddings.aembed_text(samples[0]["user_input"] if samples else "확인")
            embed_check = {"ok": True, "dim": len(probe_vector)}
        except Exception as e:
            embed_check = {"ok": False, "error": f'{type(e).__name__}: {e}'[:200]}
        print(f'*임베딩 연결 확인:{embed_check}')

        # 6-2) 문항 채점 — 동시 문항 수 제한
        semaphore = asyncio.Semaphore(max(1, judge["concurrency"]))
        done_count = 0
        server_state = {"consecutive_failures": 0, "aborted": False}   # 연달아 서버 오류뿐인 문항 수 · 멈춤 여부

        async def score_with_limit(sample:dict)->dict:
            nonlocal done_count
            async with semaphore:
                if server_state["aborted"]:
                    # 서버가 죽은 뒤의 문항은 부르지 않고 '멈춤' 으로 표시 (빈 값이 점수처럼 섞이지 않게)
                    score_row = {"id": sample["id"], "type": sample["type"], "skipped": {}, "failed": {},
                                 "aborted": True, "seconds": 0.0}
                    for metric_name in RAGAS_METRICS:
                        score_row[metric_name] = None
                        score_row["skipped"][metric_name] = sample["skip"].get(metric_name, "aborted")
                    done_count += 1
                    return score_row
                score_row = await score_sample(sample=sample, metrics=metrics)
                update_server_state(server_state=server_state, score_row=score_row)
            done_count += 1
            elapsed_min = (time.time() - start_time) / 60
            print(f'\t[{done_count}/{len(samples)}] {sample["id"]} '
                  f'P={score_row["context_precision"]} R={score_row["context_recall"]} F={score_row["faithfulness"]} '
                  f'{score_row["seconds"]:.1f}초 (경과 {elapsed_min:.1f}분)', flush=True)
            return score_row

        tasks = [score_with_limit(sample) for sample in samples]     # 표본마다 채점 작업 하나
        score_rows = await asyncio.gather(*tasks)

    if server_state["aborted"]:
        print(f'[error]eval ragas=>채점 서버 오류가 {MAX_CONSECUTIVE_SERVER_FAILURES}문항 연달아 나서 멈춤 — 서버 로그를 확인하세요 '
              f'(메모리 부족이면 다른 모델 서버와 함께 띄우지 마세요)')

    # 7) 저장 — 문항별 jsonl · 요약 json
    with open(out_rows_path, "w", encoding="utf-8") as f:
        for score_row in score_rows:
            score_row["judge_model"] = judge["model"]
            f.write(json.dumps(score_row, ensure_ascii=False) + "\n")

    summary = summarize_scores(score_rows=list(score_rows))
    summary["judge_model"] = judge["model"]
    summary["self_judge"] = is_self
    summary["blocked_requests"] = len(blocked)
    summary["aborted"] = server_state["aborted"]
    elapsed_sec = round(time.time() - start_time, 1)
    ragas_run = {
        "eval_name": name,
        "judge": {"url": judge["url"], "model": judge["model"]},
        "embed": {"url": embed_config.get("url", ""), "model": embed_config.get("model", ""), "check": embed_check},
        "self_judge": is_self,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed_sec,
        "item_count": len(score_rows),
        "null_count": summary["null_count"],
        "judge_calls": judge_client.calls,
        "judge_format_retries": judge_client.format_errors,
        "blocked": blocked,
        "allowed_hosts": allowed_hosts,
        "summary": summary,
    }
    stability = compare_stability(runs_dir=runs_dir, name=name, short=short, this_label=label, summary=summary)
    if len(stability["compared_with"]) > 0:
        ragas_run["stability"] = stability
        summary["stability_max_diff"] = stability["max_diff"]
        if stability["warning"]:
            print(f'[warn]eval ragas=>같은 채점 모델 결과와 평균 차이가 {STABILITY_LIMIT} 를 넘음:{stability["max_diff"]}')
    with open(out_summary_path, "w", encoding="utf-8") as f:
        json.dump(ragas_run, f, ensure_ascii=False, indent=2)

    print(f'*RAGAS 끝:{elapsed_sec}초, 채점 요청 {judge_client.calls}회, 막은 외부 연결 {len(blocked)}건 → {out_summary_path}')
    print('=' * 80)
    if server_state["aborted"]:
        return summary, EXIT_SERVER_FAILED
    return summary, EXIT_OK


#----------------------------------------------------------------------
# [bong][2026-12-16] 문항 하나 채점 뒤 서버 상태 갱신 => 계산하려던 지표가 모두 HTTP 오류 · 연결 오류면 '서버 오류 문항'
#   => 연달아 MAX_CONSECUTIVE_SERVER_FAILURES 개면 멈춤 (실측에서 27B 서버가 GPU 메모리 부족으로 죽은 뒤 남은 문항이 0.1초씩 빈 값으로 끝났음)
# -in : server_state = {"consecutive_failures": 0, "aborted": False}, score_row = score_sample 결과
#----------------------------------------------------------------------
SERVER_ERROR_MARKS = ["HTTPStatusError", "ConnectError", "ReadTimeout", "ConnectTimeout", "RemoteProtocolError"]


def update_server_state(server_state:dict, score_row:dict):
    tried_metrics = [name for name in RAGAS_METRICS if name not in score_row["skipped"]]   # 계산하려던 지표
    if len(tried_metrics) == 0:
        return

    all_server_errors = True
    for metric_name in tried_metrics:
        reason = score_row["failed"].get(metric_name, "")
        is_server_error = False
        for mark in SERVER_ERROR_MARKS:
            if reason.startswith(mark):
                is_server_error = True
                break
        if not is_server_error:
            all_server_errors = False
            break

    if all_server_errors:
        server_state["consecutive_failures"] += 1
    else:
        server_state["consecutive_failures"] = 0
    if server_state["consecutive_failures"] >= MAX_CONSECUTIVE_SERVER_FAILURES:
        server_state["aborted"] = True
