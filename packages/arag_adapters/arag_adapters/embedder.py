#----------------------------------------------------------------------
# BGE-m3-ko 임베딩 어댑터 — Embedder 포트 구현 (설계서 4.2.2)
# - 서버 : A30 vLLM (OpenAI 호환 /v1/embeddings), 포트 18002
# - 설치 : pip install httpx
# - 출처 : https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# embedder = BgeEmbedder(url="http://10.10.4.10:18002/v1/embeddings", model="bge-m3-ko", dim=1024)
# vectors = await embedder.embed(["청크 글1", "청크 글2"])
# await embedder.aclose()
#--------------------------------------------------------------------------------
import asyncio
import time

import httpx    # pip install httpx

from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER


__all__ = ["BgeEmbedder"]   # from arag_adapters import * 로 내보낼 이름

#######################################################################################################
# BGE-m3-ko 임베딩 (OpenAI 호환 서버)
#######################################################################################################
class BgeEmbedder:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : url = 'http://10.10.4.10:18002/v1/embeddings'
    # -in : model = 'bge-m3-ko' (서버에 띄운 모델 이름 = 임베딩 캐시 키 앞부분)
    # -in : dim = 1024
    # -option : batch = 한 요청에 보낼 글 수 (default=32)
    # -option : timeout_sec = 요청 하나의 제한 시간 (default=120)
    # -option : retries = 실패 시 다시 보낼 횟수 (default=3)
    # -option : recorder = 기록기 (default=아무것도 안 함)
    #------------------------------------------------------------------
    def __init__(self, url:str, model:str, dim:int, batch:int=32, timeout_sec:float=120,
                 retries:int=3, recorder=NOOP_RECORDER):
        assert url, f'url is empty'
        assert model, f'model is empty'
        assert dim > 0, f'dim is wrong'
        assert batch > 0, f'batch is wrong'

        self.url = url                      # 임베딩 서버 주소
        self.model_name = model             # 모델 이름 (포트 계약의 model_name)
        self.dim = dim                      # 벡터 차원
        self.batch = batch                  # 한 요청에 보낼 글 수
        self.retries = retries              # 실패 시 다시 보낼 횟수
        self.recorder = recorder            # 기록기
        self.client = httpx.AsyncClient(timeout=timeout_sec)   # 연결을 재사용하는 비동기 HTTP 클라이언트

    #------------------------------------------------------------------
    # 글 목록 → 벡터 목록 (배치로 나눠 차례로 보냄)
    # -in : texts = ['청크 글1', '청크 글2']
    # -out: vectors:list = [[float × 1024], …] (texts 와 같은 순서)
    # => 실패하면 PortError('embed', …)
    #------------------------------------------------------------------
    async def embed(self, texts:list[str])->list[list[float]]:
        vectors:list = []
        if len(texts) == 0:
            return vectors

        # 배치 크기만큼 끊어서 보낸다
        for start in range(0, len(texts), self.batch):
            batch_texts = texts[start:start + self.batch]
            batch_vectors = await self._embed_batch(batch_texts=batch_texts)
            vectors.extend(batch_vectors)

        return vectors

    #------------------------------------------------------------------
    # 배치 하나 보내기 (재시도 포함)
    # -in : batch_texts = ['글1', … 최대 32개]
    # -out: vectors:list
    # => 요청 {"model":"bge-m3-ko","input":[...]} → 응답 {"data":[{"index":0,"embedding":[...]}, ...]}
    #------------------------------------------------------------------
    async def _embed_batch(self, batch_texts:list[str])->list[list[float]]:
        body = {"model": self.model_name, "input": batch_texts}
        last_error:str = ""

        with self.recorder.span("embed.batch", stage="index", kind="model") as span:
            for attempt in range(self.retries):
                start_time = time.perf_counter()
                try:
                    # POST 요청 보내기
                    response = await self.client.post(self.url, json=body)
                    response.raise_for_status()

                    # 응답 순서가 바뀔 수 있으므로 index 로 다시 줄 세운다
                    items = response.json()["data"]
                    items_sorted = sorted(items, key=lambda item: item["index"])
                    vectors:list = []
                    for item in items_sorted:
                        vectors.append(item["embedding"])

                    # 개수 · 차원 확인 => 서버에 다른 모델이 떠 있으면 여기서 잡힌다
                    if len(vectors) != len(batch_texts):
                        raise ValueError(f'개수가 다름: 보냄 {len(batch_texts)}, 받음 {len(vectors)}')
                    if len(vectors[0]) != self.dim:
                        raise ValueError(f'차원이 다름: 설정 {self.dim}, 받음 {len(vectors[0])}')

                    service_ms = (time.perf_counter() - start_time) * 1000
                    span.set(target={"service": "embed", "url": self.url, "model": self.model_name},
                             input={"count": len(batch_texts)}, service_ms=service_ms, retries=attempt)
                    return vectors

                except Exception as e:
                    last_error = f'{type(e).__name__}: {e}'
                    print(f'[error]BgeEmbedder._embed_batch=>{attempt + 1}번째 실패:{last_error}')
                    await asyncio.sleep(1.0 * (attempt + 1))     # 점점 길게 기다렸다가 다시
                    continue

            span.set(status="error", error=last_error, retries=self.retries)

        raise PortError("embed", last_error)

    #------------------------------------------------------------------
    # HTTP 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.client.aclose()
