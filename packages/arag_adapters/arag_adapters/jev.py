#----------------------------------------------------------------------
# Jev 판단 어댑터 — Decider 포트 구현 (설계서 4.4)
# - 서버 : A30 jev_server (FastAPI) 포트 18012
#     POST /v1/decide        {"state","question","options"} → {"probabilities":{"true","false"}|{보기:확률}, "input_tokens", "ms"}
#     POST /v1/decide/batch  {"items":[…]}                 → {"results":[…], "count", "ms"}
# - Mac → A30 왕복이 27ms 라 여러 건은 반드시 batch 로 보낸다 (doc/A30_컨테이너_측정_20261201.md)
# - 설치 : pip install httpx
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# jev = JevHttpDecider(url="http://10.10.4.10:18012")
# decision = await jev.yesno(state="질문: …\n\n문서 조각:\n…", question="이 문서 조각에 …?")
# decisions = await jev.yesno_many([(state1, q), (state2, q)])
#--------------------------------------------------------------------------------
import asyncio
import time

import httpx    # pip install httpx

from arag_core.contracts import Decision
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER

__all__ = ["JevHttpDecider"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
MAX_BATCH_ITEMS = 64        # 한 묶음 건수 (서버 상한 256 보다 작게 — 한 묶음이 너무 오래 줄을 막지 않게)


#######################################################################################################
# Jev HTTP 판단기
#######################################################################################################
class JevHttpDecider:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : url = 'http://10.10.4.10:18012'  (뒤에 /v1/decide 를 붙여 부름)
    # -option : model = 기록용 모델 이름 (default='jev-v4-q4_k_m')
    # -option : timeout_sec = 요청 제한 시간 (default=30 — batch 40건이 약 2.6초)
    # -option : retries = 실패 시 다시 보낼 횟수 (default=2)
    # -option : recorder = 기록기
    #------------------------------------------------------------------
    def __init__(self, url:str, model:str="jev-v4-q4_k_m", timeout_sec:float=30, retries:int=2,
                 recorder=NOOP_RECORDER):
        assert url, f'url is empty'
        self.base_url = url.rstrip("/")
        self.model_name = model
        self.retries = retries
        self.recorder = recorder
        self.client = httpx.AsyncClient(timeout=timeout_sec)

    #------------------------------------------------------------------
    # POST 보내기 (재시도 포함)
    # -in : path = '/v1/decide/batch', body = {…}
    # -out: data:dict = 응답 JSON
    #------------------------------------------------------------------
    async def _post(self, path:str, body:dict)->dict:
        last_error:str = ""
        for attempt in range(self.retries + 1):
            try:
                response = await self.client.post(self.base_url + path, json=body)
                response.raise_for_status()
                return response.json()
            except Exception as e:
                last_error = f'{type(e).__name__}: {e}'
                print(f'[error]JevHttpDecider._post=>{path} {attempt + 1}번째 실패:{last_error}')
                await asyncio.sleep(0.5 * (attempt + 1))
                continue
        raise PortError("jev", last_error)

    #------------------------------------------------------------------
    # 서버 응답 하나 → Decision
    # -in : result = {"probabilities": {"true":0.9,"false":0.1}, "ms": 31}
    # -option : yesno = True 면 p_true 를 채움
    # -out: Decision
    #------------------------------------------------------------------
    @staticmethod
    def _to_decision(result:dict, yesno:bool)->Decision:
        # 묶음 안 한 건이 실패하면 {"error": …} 로 온다
        if "error" in result:
            return Decision(p_true=None, probs={}, service_ms=0.0)

        probabilities = result.get("probabilities", {})
        service_ms = float(result.get("ms") or 0.0)
        if yesno:
            return Decision(p_true=float(probabilities.get("true", 0.0)), probs=probabilities, service_ms=service_ms)
        return Decision(p_true=None, probs=probabilities, service_ms=service_ms)

    #------------------------------------------------------------------
    # yes/no 판단 한 건
    # -in : state = '질문: …\n\n문서 조각:\n…', question = '…?'
    # -out: Decision(p_true=…)
    #------------------------------------------------------------------
    async def yesno(self, state:str, question:str)->Decision:
        with self.recorder.span("jev.yesno", kind="model") as span:
            start_time = time.perf_counter()
            result = await self._post("/v1/decide", {"state": state, "question": question, "options": None})
            decision = self._to_decision(result=result, yesno=True)
            span.set(service_ms=(time.perf_counter() - start_time) * 1000,
                     target={"service": "jev", "url": self.base_url, "model": self.model_name},
                     output={"p_true": decision.p_true})
        return decision

    #------------------------------------------------------------------
    # 다중선택 판단 한 건
    # -in : options = {"a": "단일사실", "b": "비교"}
    # -out: Decision(probs={…})
    #------------------------------------------------------------------
    async def choice(self, state:str, question:str, options:dict)->Decision:
        assert len(options) >= 2, f'options is wrong'
        with self.recorder.span("jev.choice", kind="model") as span:
            start_time = time.perf_counter()
            result = await self._post("/v1/decide", {"state": state, "question": question, "options": options})
            decision = self._to_decision(result=result, yesno=False)
            span.set(service_ms=(time.perf_counter() - start_time) * 1000,
                     target={"service": "jev", "url": self.base_url, "model": self.model_name},
                     output={"probs": decision.probs})
        return decision

    #------------------------------------------------------------------
    # yes/no 판단 여러 건 => MAX_BATCH_ITEMS 씩 끊어 /batch 로 (서버는 한 줄로 차례 계산)
    # -in : items = [(state, question), …]
    # -out: decisions:list[Decision] (같은 순서)
    #------------------------------------------------------------------
    async def yesno_many(self, items:list)->list:
        decisions:list = []
        if len(items) == 0:
            return decisions

        for start in range(0, len(items), MAX_BATCH_ITEMS):
            part = items[start:start + MAX_BATCH_ITEMS]

            # 요청 몸통
            body_items:list = []
            for state, question in part:
                body_items.append({"state": state, "question": question, "options": None})

            with self.recorder.span("jev.batch", kind="model") as span:
                start_time = time.perf_counter()
                data = await self._post("/v1/decide/batch", {"items": body_items})
                round_trip_ms = (time.perf_counter() - start_time) * 1000
                server_ms = float(data.get("ms") or 0.0)
                # wait_ms 자리에 "왕복 − 서버 계산" (네트워크 + 서버 큐 대기)를 남긴다 (15.2)
                span.set(service_ms=server_ms, wait_ms=round(round_trip_ms - server_ms, 2),
                         input={"count": len(part)},
                         target={"service": "jev", "url": self.base_url, "model": self.model_name})

            for result in data.get("results", []):
                decisions.append(self._to_decision(result=result, yesno=True))

        return decisions

    #------------------------------------------------------------------
    # HTTP 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.client.aclose()
