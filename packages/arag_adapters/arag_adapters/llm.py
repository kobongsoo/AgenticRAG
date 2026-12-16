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
# [bong][2026-12-16] AR-010 스트리밍 — 조각마다 콜백, 결과 모양은 chat() 과 같음
# result = await llm.chat_stream([{"role":"user","content":"안녕"}], max_tokens=100, on_token=print_piece)
#--------------------------------------------------------------------------------
import asyncio
import json    # [bong][2026-12-16] AR-010 SSE 조각 읽기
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

    #==================================================================
    # [bong][2026-12-16] AR-010 스트리밍 호출 (spec FR-001, plan 2장)
    # => mlx_vlm.server 8085 확인(T001): 'data: {…}' 조각마다 choices[0].delta.content,
    #    마지막 조각(choices=[])에 usage · timings(prompt_ms · predicted_ms · predicted_per_second · cache_n),
    #    끝은 'data: [DONE]'. stream_options.include_usage 를 받는다. 연결을 끊으면 생성이 멈춘다(끊은 직후 짧은 요청 0.22초)
    #==================================================================

    #------------------------------------------------------------------
    # SSE 한 줄 → 조각 dict => 'data: {…}' 가 아니면 None, '[DONE]' 이면 {"done": True}
    # -in : line = 'data: {"choices":[{"delta":{"content":"안"}}]}'
    # -out: chunk:dict|None
    #------------------------------------------------------------------
    @staticmethod
    def _parse_sse_line(line:str):
        line = line.strip()
        if not line.startswith("data:"):
            return None                                     # 빈 줄 · 주석(':') · event: 줄은 건너뜀
        payload = line[len("data:"):].strip()
        if payload == "[DONE]":
            return {"done": True}
        return json.loads(payload)

    #------------------------------------------------------------------
    # 채팅 한 번을 스트리밍으로 => 조각이 올 때마다 on_token(조각) 을 부르고, 끝나면 chat() 과 같은 LLMResult
    # => TTFT 는 요청 보낸 시각 → 첫 content 조각 도착 시각으로 직접 잰다 (ttft_mode="stream")
    # => 첫 조각 전에 실패하면 chat() 으로 다시(한 번에 받기). 조각을 이미 보냈으면 on_fallback() 을 먼저 부른 뒤 다시
    #    => 어느 쪽이든 result.stream_fallback=True, result.streamed=False (부른 쪽이 그 답을 통째로 화면에 보냄)
    # => 호출자가 작업을 취소하면(Ctrl+C) async with 가 응답 스트림을 닫아 서버 생성도 멈춘다 (취소는 다시 올려 보냄)
    # -in : messages = [{"role":"user","content":"…"}]
    # -in : max_tokens = 600
    # -in : on_token = async def on_token(text:str)
    # -option : thinking = thinking 켬 (default=False)
    # -option : on_fallback = async def on_fallback() — 조각을 보낸 뒤 실패해 다시 받을 때 (default=None)
    # -out: LLMResult (streamed=True, ttft_mode='stream') — 대체했으면 chat() 결과 + stream_fallback=True
    #------------------------------------------------------------------
    async def chat_stream(self, messages:list, *, max_tokens:int, on_token, thinking:bool=False,
                          on_fallback=None)->LLMResult:
        assert len(messages) > 0, f'messages is empty'
        assert max_tokens > 0, f'max_tokens is wrong'
        assert on_token is not None, f'on_token is empty'

        # 1) 요청 몸통 — stream 켬 + 마지막 조각에 usage 를 달라고 (json_schema 는 답 생성에 안 씀)
        body = self._make_body(messages=messages, max_tokens=max_tokens, json_schema=None, thinking=thinking)
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}

        # 받는 동안 모을 값들
        text_parts:list = []            # content 조각들
        thinking_parts:list = []        # reasoning 조각들 (thinking 켤 때)
        finish_reason:str = ""
        usage:dict = {}
        timings:dict = {}
        chunk_count:int = 0             # content 조각 수 (usage 가 없을 때 출력 토큰 수 어림)
        first_token_time = None         # 첫 content 조각 도착 시각
        last_token_time = None          # 마지막 content 조각 도착 시각
        error_text:str = ""
        wait_ms:float = 0.0

        with self.recorder.span(f'{self.name}.chat_stream', kind="model") as span:
            # 2) 세마포어 줄 서기 — chat() 과 같은 상한
            wait_start = time.perf_counter()
            async with self.semaphore:
                wait_ms = (time.perf_counter() - wait_start) * 1000
                start_time = time.perf_counter()
                try:
                    # 3) SSE 받기 — 줄마다 조각
                    async with self.client.stream("POST", self.url, json=body) as response:
                        if response.status_code >= 400:
                            error_body = await response.aread()
                            raise httpx.HTTPStatusError(f'{response.status_code} {error_body[:300]!r}',
                                                        request=response.request, response=response)
                        async for line in response.aiter_lines():
                            chunk = self._parse_sse_line(line)
                            if chunk is None:
                                continue
                            if chunk.get("done"):
                                break
                            # 마지막 조각(choices=[])에 usage · timings 가 온다 — 값이 있을 때만 바꿈
                            if chunk.get("usage"):
                                usage = chunk["usage"]
                            chunk_timings = chunk.get("timings") or {}
                            if chunk_timings.get("predicted_ms") is not None:
                                timings = chunk_timings
                            choices = chunk.get("choices") or []
                            if len(choices) == 0:
                                continue
                            choice = choices[0]
                            if choice.get("finish_reason"):
                                finish_reason = choice["finish_reason"]
                            delta = choice.get("delta") or {}
                            reasoning_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                            if reasoning_piece:
                                thinking_parts.append(reasoning_piece)
                            content_piece = delta.get("content") or ""
                            if content_piece == "":
                                continue
                            # 첫 content 조각 = TTFT
                            now = time.perf_counter()
                            if first_token_time is None:
                                first_token_time = now
                            last_token_time = now
                            chunk_count += 1
                            text_parts.append(content_piece)
                            await on_token(content_piece)
                except Exception as e:
                    error_text = f'{type(e).__name__}: {e}'
                    print(f'[error]OpenAICompatLLM.chat_stream=>{self.name} 스트리밍 실패, 한 번에 받기로 다시:{error_text}')
            service_ms = (time.perf_counter() - start_time) * 1000

            #==============================================================
            # 4) 실패 → chat() 으로 다시 (세마포어를 놓은 뒤라 chat() 이 다시 줄 선다)
            #==============================================================
            if error_text:
                span.set(status="error", error=error_text, wait_ms=round(wait_ms, 2), streamed=False,
                         target={"service": self.name, "url": self.url, "model": self.model_name})
                already_sent = len(text_parts) > 0                # 화면에 조각이 이미 나갔는지
                if already_sent and on_fallback is not None:
                    await on_fallback()
                result = await self.chat(messages, max_tokens=max_tokens, thinking=thinking)
                result.stream_fallback = True
                return result
            #==============================================================

            # 5) 결과 만들기 — chat() 의 _to_result 와 같은 필드
            text = "".join(text_parts)
            tokens_out = usage.get("completion_tokens") or 0
            tokens_out_estimated = False
            if tokens_out == 0 and chunk_count > 0:
                tokens_out = chunk_count                         # usage 가 없으면 조각 수로 어림 (조각 ≈ 토큰)
                tokens_out_estimated = True
            cached_tokens = timings.get("cache_n")
            if cached_tokens is None:
                details = usage.get("prompt_tokens_details") or {}
                cached_tokens = details.get("cached_tokens") or 0

            # TTFT · TPS — 첫 조각 시각으로 직접, TPS 는 서버 값이 있으면 그대로 아니면 토큰 ÷ (마지막 − 첫 조각)
            ttft_ms = None
            tps = None
            if first_token_time is not None:
                ttft_ms = round((first_token_time - start_time) * 1000, 1)
                server_tps = timings.get("predicted_per_second")
                decode_seconds = last_token_time - first_token_time
                if server_tps is not None:
                    tps = round(float(server_tps), 2)
                elif decode_seconds > 0 and tokens_out > 1:
                    tps = round((tokens_out - 1) / decode_seconds, 2)    # 첫 토큰 뒤로 만든 토큰 ÷ 걸린 시간
            prefill_ms = timings.get("prompt_ms")
            decode_ms = timings.get("predicted_ms")

            result = LLMResult(
                text=text,
                thinking="".join(thinking_parts),
                finish_reason=finish_reason,
                tokens_in=usage.get("prompt_tokens") or 0,
                tokens_out=tokens_out,
                cached_tokens=int(cached_tokens or 0),
                service_ms=round(service_ms, 1),
                raw_timings=timings,
                ttft_ms=ttft_ms,
                tps=tps,
                prefill_ms=round(float(prefill_ms), 1) if prefill_ms is not None else None,
                decode_ms=round(float(decode_ms), 1) if decode_ms is not None else None,
                streamed=True,
                ttft_mode="stream",
                tokens_out_estimated=tokens_out_estimated,
            )
            span.set(wait_ms=round(wait_ms, 2), service_ms=result.service_ms,
                     tokens_in=result.tokens_in, tokens_out=result.tokens_out,
                     ttft_ms=result.ttft_ms, tps=result.tps, prefill_ms=result.prefill_ms, decode_ms=result.decode_ms,
                     streamed=True, ttft_mode="stream",
                     target={"service": self.name, "url": self.url, "model": self.model_name},
                     output={"finish_reason": result.finish_reason, "cached_tokens": result.cached_tokens,
                             "thinking": thinking, "chunks": chunk_count,
                             "tokens_out_estimated": tokens_out_estimated})
        return result

    #------------------------------------------------------------------
    # HTTP 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.client.aclose()
