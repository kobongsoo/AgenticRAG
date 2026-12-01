#----------------------------------------------------------------------
# 리랭커 어댑터 — Reranker 포트 구현 (설계서 4.2.3)
# - 서버 : A30 vLLM bge-reranker-v2-m3-ko, 포트 18003, POST /v1/rerank
#     요청 {"model","query","documents":[…]} → 응답 {"results":[{"index":0,"relevance_score":0.93}, …]}
# - 설치 : pip install httpx
# - 출처 : https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html (Re-rank API)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# reranker = VllmReranker(url="http://10.10.4.10:18003/v1/rerank", model="bge-reranker-v2-m3-ko")
# scores = await reranker.rerank("숙박비 한도", ["후보1", "후보2"])
#--------------------------------------------------------------------------------
import asyncio
import time

import httpx    # pip install httpx

from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER

__all__ = ["VllmReranker"]


#######################################################################################################
# vLLM 리랭커
#######################################################################################################
class VllmReranker:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : url = 'http://10.10.4.10:18003/v1/rerank'
    # -in : model = 'bge-reranker-v2-m3-ko'
    # -option : timeout_sec (default=30), retries (default=2), recorder
    #------------------------------------------------------------------
    def __init__(self, url:str, model:str, timeout_sec:float=30, retries:int=2, recorder=NOOP_RECORDER):
        assert url, f'url is empty'
        assert model, f'model is empty'
        self.url = url
        self.model_name = model
        self.retries = retries
        self.recorder = recorder
        self.client = httpx.AsyncClient(timeout=timeout_sec)

    #------------------------------------------------------------------
    # 후보 글마다 관련 점수
    # -in : query = '숙박비 한도', texts = ['후보1', …]
    # -out: scores:list[float] (texts 와 같은 순서)
    #------------------------------------------------------------------
    async def rerank(self, query:str, texts:list)->list:
        if len(texts) == 0:
            return []
        body = {"model": self.model_name, "query": query, "documents": texts}
        last_error:str = ""

        with self.recorder.span("rerank", stage="retrieve", kind="model") as span:
            for attempt in range(self.retries + 1):
                start_time = time.perf_counter()
                try:
                    response = await self.client.post(self.url, json=body)
                    response.raise_for_status()
                    results = response.json()["results"]

                    # index 자리에 점수 넣기 (응답은 점수 순으로 올 수 있음)
                    scores:list = [0.0] * len(texts)
                    for result in results:
                        scores[result["index"]] = float(result["relevance_score"])

                    span.set(service_ms=(time.perf_counter() - start_time) * 1000, input={"count": len(texts)},
                             target={"service": "rerank", "url": self.url, "model": self.model_name})
                    return scores
                except Exception as e:
                    last_error = f'{type(e).__name__}: {e}'
                    print(f'[error]VllmReranker.rerank=>{attempt + 1}번째 실패:{last_error}')
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
            span.set(status="error", error=last_error)

        raise PortError("rerank", last_error)

    #------------------------------------------------------------------
    # HTTP 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.client.aclose()
