#----------------------------------------------------------------------
# OpenAI 호환 LLM 어댑터 — LLM 포트 구현 (설계서 4.5 · 4.6)
# - Qwen3.8-27B (Mac mlx_vlm.server :8080, MTP 켬) · Qwen3.5-4B (A30 vLLM :18011) 모두 이것으로
# - thinking 은 요청마다 chat_template_kwargs.enable_thinking 으로 명시한다 (27B 서버 기본이 켬 — 4.5.1)
# - json_schema : supports_json_schema=False (MTP 켠 27B) 면 보내지 않는다
#   => mlx_vlm 0.8.0 은 추측 디코딩과 response_format 을 함께 못 쓴다 (500 오류, 4.5.1)
# - 동시 요청 수는 세마포어로 제한하고, 줄 선 시간은 wait_ms 로 따로 남긴다 (15.2)
# - 설치 : pip install httpx
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# llm = OpenAICompatLLM(url="http://127.0.0.1:8080/v1/chat/completions", model="mlx-community/Qwen3.8-27B-4bit",
#                       concurrency=2, supports_json_schema=False)
# result = await llm.chat([{"role":"user","content":"안녕"}], max_tokens=100)
#--------------------------------------------------------------------------------
import asyncio
import time

import httpx    # pip install httpx

from arag_core.contracts import LLMResult
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER

__all__ = ["OpenAICompatLLM"]


#######################################################################################################
# OpenAI 호환 채팅 LLM
#######################################################################################################
class OpenAICompatLLM:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : url = 'http://127.0.0.1:8080/v1/chat/completions'
    # -in : model = 'mlx-community/Qwen3.8-27B-4bit'
    # -option : concurrency = 동시에 보낼 요청 수 (default=2)
    # -option : temperature = 0~2, 작을수록 정형화된 답 (default=0)
    # -option : supports_json_schema = 서버가 response_format json_schema 를 받는지 (default=True)
    # -option : timeout_sec = 요청 제한 시간 (default=300 — thinking 켜면 1분 넘음)
    # -option : retries = 실패 시 다시 (default=1)
    # -option : name = 기록용 짧은 이름 'qwen_large' | 'qwen_small'
    #------------------------------------------------------------------
    def __init__(self, url:str, model:str, concurrency:int=2, temperature:float=0.0,
                 supports_json_schema:bool=True, timeout_sec:float=300, retries:int=1, name:str="llm",
                 recorder=NOOP_RECORDER):
        assert url, f'url is empty'
        assert model, f'model is empty'
        assert concurrency > 0, f'concurrency is wrong'

        self.url = url
        self.model_name = model
        self.temperature = temperature
        self.supports_json_schema = supports_json_schema
        self.retries = retries
        self.name = name
        self.recorder = recorder
        self.semaphore = asyncio.Semaphore(concurrency)        # 동시 요청 상한
        self.client = httpx.AsyncClient(timeout=timeout_sec)

    #------------------------------------------------------------------
    # 요청 몸통 만들기
    # -in : messages, max_tokens, json_schema, thinking
    # -out: body:dict
    #------------------------------------------------------------------
    def _make_body(self, messages:list, max_tokens:int, json_schema:dict|None, thinking:bool)->dict:
        body = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": thinking},    # 서버 기본값에 맡기지 않고 매번 명시
        }
        # JSON 모양 강제 — 서버가 받을 때만
        if json_schema is not None and self.supports_json_schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "output", "schema": json_schema}}
        return body

    #------------------------------------------------------------------
    # 응답 JSON → LLMResult
    # -in : data = 응답 dict, service_ms = 요청~응답 시간
    # -out: LLMResult
    #------------------------------------------------------------------
    @staticmethod
    def _to_result(data:dict, service_ms:float)->LLMResult:
        choice = data["choices"][0]
        message = choice.get("message", {})
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}

        # thinking 글 — 서버마다 필드 이름이 다르다 (mlx_vlm: reasoning_content 또는 reasoning)
        thinking_text = message.get("reasoning_content") or message.get("reasoning") or ""

        # 접두 캐시 토큰 — MLX 는 timings.cache_n, vLLM 은 usage.prompt_tokens_details.cached_tokens
        cached_tokens = timings.get("cache_n")
        if cached_tokens is None:
            details = usage.get("prompt_tokens_details") or {}
            cached_tokens = details.get("cached_tokens") or 0

        # [bong][2026-12-07] 생성 속도 (TTFT · TPS) — 서버 timings 로 계산
        speed = OpenAICompatLLM._speed_from_timings(timings=timings, service_ms=service_ms,
                                                    tokens_out=usage.get("completion_tokens") or 0)

        return LLMResult(
            text=message.get("content") or "",
            thinking=thinking_text,
            finish_reason=choice.get("finish_reason") or "",
            tokens_in=usage.get("prompt_tokens") or 0,
            tokens_out=usage.get("completion_tokens") or 0,
            cached_tokens=int(cached_tokens or 0),
            service_ms=round(service_ms, 1),
            raw_timings=timings,
            ttft_ms=speed["ttft_ms"],
            tps=speed["tps"],
            prefill_ms=speed["prefill_ms"],
            decode_ms=speed["decode_ms"],
        )

    #------------------------------------------------------------------
    # [bong][2026-12-07] 서버 timings 로 생성 속도 계산 => MongoDB 에 TTFT · TPS 를 남기려고
    # => stream=False 라 첫 토큰 시각을 직접 못 잰다. 그래서 "요청~응답 − 서버 생성 시간" 을 TTFT 로 쓴다
    #    (네트워크 · 서버 안 줄 서기 · 입력 처리가 모두 들어간, 사용자가 실제로 기다린 시간)
    # => mlx_vlm 응답 예: timings = {"prompt_ms": 405.9, "predicted_ms": 298.5, "predicted_per_second": 43.5, …}
    # => vLLM 처럼 timings 가 없으면 모두 None (0 으로 두면 "엄청 빠름" 으로 잘못 읽힘)
    # -in : timings = 응답의 timings dict (없으면 {})
    # -in : service_ms = 요청~응답 시간(ms) = 1250.3
    # -in : tokens_out = 출력 토큰 수 = 13
    # -out: speed:dict = {"ttft_ms": 951.8, "tps": 43.5, "prefill_ms": 405.9, "decode_ms": 298.5}
    #------------------------------------------------------------------
    @staticmethod
    def _speed_from_timings(timings:dict, service_ms:float, tokens_out:int)->dict:
        speed:dict = {"ttft_ms": None, "tps": None, "prefill_ms": None, "decode_ms": None}

        # 1) 서버가 준 입력 처리 · 생성 시간
        prefill_ms = timings.get("prompt_ms")
        decode_ms = timings.get("predicted_ms")
        if prefill_ms is not None:
            speed["prefill_ms"] = round(float(prefill_ms), 1)
        if decode_ms is None:
            return speed                                    # 생성 시간을 모르면 TTFT · TPS 도 모름
        speed["decode_ms"] = round(float(decode_ms), 1)

        # 2) TTFT = 전체 − 생성 (음수면 시계 차이라 0 으로)
        ttft_ms = service_ms - float(decode_ms)
        if ttft_ms < 0:
            ttft_ms = 0.0
        speed["ttft_ms"] = round(ttft_ms, 1)

        # 3) TPS = 서버 값이 있으면 그대로, 없으면 출력 토큰 ÷ 생성 시간
        server_tps = timings.get("predicted_per_second")
        if server_tps is not None:
            speed["tps"] = round(float(server_tps), 2)
        elif float(decode_ms) > 0 and tokens_out > 0:
            speed["tps"] = round(tokens_out / (float(decode_ms) / 1000), 2)
        return speed

    #------------------------------------------------------------------
    # 채팅 한 번
    # -in : messages = [{"role":"user","content":"…"}]
    # -in : max_tokens = 600
    # -option : json_schema = 출력 JSON 모양 (서버가 못 받으면 무시)
    # -option : thinking = thinking 켬 (default=False)
    # -out: LLMResult (실패하면 PortError)
    #------------------------------------------------------------------
    async def chat(self, messages:list, *, max_tokens:int, json_schema:dict|None=None, thinking:bool=False)->LLMResult:
        assert len(messages) > 0, f'messages is empty'
        assert max_tokens > 0, f'max_tokens is wrong'
        body = self._make_body(messages=messages, max_tokens=max_tokens, json_schema=json_schema, thinking=thinking)
        last_error:str = ""

        with self.recorder.span(f'{self.name}.chat', kind="model") as span:
            # 세마포어 줄 서기 — 기다린 시간을 따로 잰다
            wait_start = time.perf_counter()
            async with self.semaphore:
                wait_ms = (time.perf_counter() - wait_start) * 1000

                for attempt in range(self.retries + 1):
                    start_time = time.perf_counter()
                    try:
                        response = await self.client.post(self.url, json=body)
                        response.raise_for_status()
                        service_ms = (time.perf_counter() - start_time) * 1000
                        result = self._to_result(data=response.json(), service_ms=service_ms)
                        span.set(wait_ms=round(wait_ms, 2), service_ms=result.service_ms,
                                 tokens_in=result.tokens_in, tokens_out=result.tokens_out,
                                 # [bong][2026-12-07] 생성 속도 (서버가 timings 를 줄 때만 값, 아니면 None)
                                 ttft_ms=result.ttft_ms, tps=result.tps,
                                 prefill_ms=result.prefill_ms, decode_ms=result.decode_ms,
                                 target={"service": self.name, "url": self.url, "model": self.model_name},
                                 output={"finish_reason": result.finish_reason, "cached_tokens": result.cached_tokens,
                                         "thinking": thinking})
                        return result
                    except Exception as e:
                        last_error = f'{type(e).__name__}: {e}'
                        # 서버가 준 오류 내용을 붙인다 (예: response_format 미지원 500)
                        if isinstance(e, httpx.HTTPStatusError):
                            last_error += f' {e.response.text[:300]}'
                        print(f'[error]OpenAICompatLLM.chat=>{self.name} {attempt + 1}번째 실패:{last_error}')
                        await asyncio.sleep(1.0 * (attempt + 1))
                        continue

            span.set(status="error", error=last_error, wait_ms=round(wait_ms, 2))

        raise PortError(self.name, last_error)

    #------------------------------------------------------------------
    # HTTP 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.client.aclose()
