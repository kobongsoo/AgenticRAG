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
# [bong][2026-12-16] AR-008 보정표 적용 (판정별 온도 스케일링 · Platt — calibration.json)
# table, warning = load_calibration_table(path="config/jev_calibration/jev-v4-q4_k_m.json", model="jev-v4-q4_k_m")
# jev = JevHttpDecider(url=…, calibration=table, judge_questions={"J9": "이 문장은 근거로 뒷받침되는가?", …})
#--------------------------------------------------------------------------------
import asyncio
import hashlib
import json
import math
import os
import time

import httpx    # pip install httpx

from arag_core.contracts import Decision
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER

__all__ = ["JevHttpDecider", "question_fingerprint", "load_calibration_table", "apply_calibration_map"]   # [bong][2026-12-16] AR-008

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
MAX_BATCH_ITEMS = 64        # 한 묶음 건수 (서버 상한 256 보다 작게 — 한 묶음이 너무 오래 줄을 막지 않게)
# [bong][2026-12-16] AR-008 보정
PROB_EPS = 1e-6             # logit 계산 때 0 · 1 을 피하려고 이만큼 안쪽으로 자름
FINGERPRINT_CHARS = 12      # 질문 문구 지문 길이 (sha256 앞 12자 — plan 결정 5)
CALIBRATION_METHODS = ("temperature", "platt", "none")   # 보정 방식


#==============================================================
# [bong][2026-12-16] AR-008 보정표 도우미 — 평가 계층(arag_app/calibrate.py)도 같은 함수를 씀
#==============================================================
#----------------------------------------------------------------------
# 판정 질문 문구 지문 => 문구가 바뀌면(예: [analyze].j2_question) 그 판정의 보정표가 자동으로 안 맞게 됨
# -in : question = '이 문장은 근거로 뒷받침되는가?'
# -out: fingerprint:str = 'a1b2c3d4e5f6' (sha256 앞 12자)
#----------------------------------------------------------------------
def question_fingerprint(question:str)->str:
    digest = hashlib.sha256(question.strip().encode("utf-8")).hexdigest()
    return digest[:FINGERPRINT_CHARS]


#----------------------------------------------------------------------
# 확률 하나에 보정 적용 => 온도 스케일링 sigmoid(logit(p)/T) | Platt sigmoid(a·logit(p)+b) | none 은 그대로
#   => 둘 다 단조 증가 변환이라 확률의 순서(AUROC)는 바뀌지 않는다
# -in : method = 'temperature', params = {"T": 1.6} | {"a": 0.8, "b": -0.3}, prob = 0.73
# -out: prob_cal:float
#----------------------------------------------------------------------
def apply_calibration_map(method:str, params:dict, prob:float)->float:
    if method == "none" or prob is None:
        return prob

    # 1) logit — 0 · 1 은 PROB_EPS 만큼 안쪽으로
    clipped = min(max(float(prob), PROB_EPS), 1.0 - PROB_EPS)
    logit = math.log(clipped / (1.0 - clipped))

    # 2) 방식별 변환
    if method == "temperature":
        scaled = logit / float(params["T"])
    elif method == "platt":
        scaled = float(params["a"]) * logit + float(params["b"])
    else:
        raise ValueError(f'모르는 보정 방식:{method}')

    # 3) 다시 확률로 (exp 넘침 방지 — 큰 음수는 0 쪽)
    if scaled >= 0:
        return 1.0 / (1.0 + math.exp(-scaled))
    exp_value = math.exp(scaled)
    return exp_value / (1.0 + exp_value)


#----------------------------------------------------------------------
# 보정표 파일 읽기 + 모델 이름 대조 (spec US2-2)
# -in : path = 'config/jev_calibration/jev-v4-q4_k_m.json', model = '[jev].model' 값
# -out: table:dict|None = 보정표 (파일 없음 · 모델 다름이면 None — 원래 확률을 씀)
# -out: warning:str = 쓰지 못한 이유 (쓰면 '')
#----------------------------------------------------------------------
def load_calibration_table(path:str, model:str):
    if not path or not os.path.isfile(path):
        return None, f'보정표 파일 없음:{path}'
    with open(path, encoding="utf-8") as f:
        table = json.load(f)
    table_model = table.get("model", "")
    if table_model != model:
        return None, f'보정표 모델({table_model})이 [jev].model({model})과 다름 → 보정 없이 원래 확률 사용'
    return table, ""
#==============================================================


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
    # -option : calibration = 보정표 dict (load_calibration_table 결과, None 이면 보정 안 함) [bong][2026-12-16] AR-008
    # -option : judge_questions = {"J2": "이 문서 조각이 …?", "J9": …} — 질문 글로 판정 id 를 찾음 (보정 · 기록용)
    #   => 블록 호출 모양(yesno_many(items))을 바꾸지 않으려고 질문 글로 판정을 알아낸다 (모르는 질문은 보정 안 함)
    #------------------------------------------------------------------
    def __init__(self, url:str, model:str="jev-v4-q4_k_m", timeout_sec:float=30, retries:int=2,
                 recorder=NOOP_RECORDER, calibration:dict|None=None, judge_questions:dict|None=None):
        assert url, f'url is empty'
        self.base_url = url.rstrip("/")
        self.model_name = model
        self.retries = retries
        self.recorder = recorder
        self.client = httpx.AsyncClient(timeout=timeout_sec)

        #==============================================================
        # [bong][2026-12-16] AR-008 보정표 · 판정 찾기 표
        #==============================================================
        self.calibration = calibration                  # 보정표 (None = 보정 안 함)
        self.judge_by_question:dict = {}                # 질문 글 → 판정 id
        if judge_questions:
            for judge_id, question_text in judge_questions.items():
                self.judge_by_question[question_text.strip()] = judge_id
        self.warned:set = set()                         # 이미 낸 경고 (같은 경고를 호출마다 내지 않게)
        #==============================================================

    #------------------------------------------------------------------
    # [bong][2026-12-16] AR-008 경고 한 번만 출력
    # -in : key = 경고 종류 키, message = 출력할 글
    #------------------------------------------------------------------
    def _warn_once(self, key:str, message:str):
        if key in self.warned:
            return
        self.warned.add(key)
        print(f'[warn]JevHttpDecider=>{message}')

    #------------------------------------------------------------------
    # [bong][2026-12-16] AR-008 질문 글 → 판정 id
    # -in : question = '이 문장은 근거로 뒷받침되는가?'
    # -option : judge = 호출하는 쪽이 직접 준 판정 id (있으면 그것을 씀)
    # -out: judge_id:str = 'J9' (모르면 '')
    #------------------------------------------------------------------
    def _judge_of(self, question:str, judge:str="")->str:
        if judge:
            return judge
        return self.judge_by_question.get(question.strip(), "")

    #------------------------------------------------------------------
    # [bong][2026-12-16] AR-008 yes 확률 하나 보정
    #   => 보정표 없음 · 판정 모름 · 그 판정 보정표 없음(method none) · 질문 지문 다름(경고) 이면 원래 확률 그대로
    # -in : question = 판정 질문 글, prob_raw = 0.42, judge_id = 'J9'
    # -out: prob_cal:float, applied:bool = 실제로 보정했는지
    #------------------------------------------------------------------
    def _calibrate(self, question:str, prob_raw, judge_id:str):
        not_applied = (prob_raw, False)
        if self.calibration is None or prob_raw is None or not judge_id:
            return not_applied

        # 1) 그 판정의 보정표
        entry = self.calibration.get("judges", {}).get(judge_id)
        if entry is None or entry.get("method", "none") == "none":
            return not_applied

        # 2) 질문 문구 지문 대조 (spec US2-3 — 다르면 그 판정만 보정하지 않고 경고)
        current_fp = question_fingerprint(question)
        if entry.get("question_fp") and entry["question_fp"] != current_fp:
            self._warn_once(key=f'fp:{judge_id}',
                            message=f'{judge_id} 질문 문구가 보정 때와 다름(지문 {entry["question_fp"]} → {current_fp}) → 이 판정은 보정 안 함')
            return not_applied

        # 3) 보정 적용
        prob_cal = apply_calibration_map(method=entry["method"], params=entry.get("params", {}), prob=prob_raw)
        return prob_cal, True

    #------------------------------------------------------------------
    # [bong][2026-12-16] AR-008 판단 결과들에 보정을 적용하고 기록용 묶음을 만든다
    #   => obs 에 원래 확률과 보정 확률을 함께 남긴다 (다음 보정 · 분포 감시 때 원래 확률이 필요 — spec US2-5)
    # -in : questions = 판단마다 질문 글, decisions = Decision 목록 (같은 순서, p_true 를 고쳐 씀)
    # -option : judge = 호출하는 쪽이 준 판정 id (모든 건에 같음)
    # -out: judge_records:dict = {"J2": {"p_raw": [...], "p_cal": [...]}} (판정 모르는 건은 뺌, p_cal 은 보정했을 때만)
    #------------------------------------------------------------------
    def _apply_calibration(self, questions:list, decisions:list, judge:str="")->dict:
        judge_records:dict = {}
        for question, decision in zip(questions, decisions):
            judge_id = self._judge_of(question=question, judge=judge)
            if not judge_id or decision.p_true is None:
                continue

            prob_raw = decision.p_true
            prob_cal, applied = self._calibrate(question=question, prob_raw=prob_raw, judge_id=judge_id)

            # 판정별 기록 묶음
            record = judge_records.setdefault(judge_id, {"p_raw": []})
            record["p_raw"].append(prob_raw)
            if applied:
                decision.p_raw = prob_raw            # 원래 확률은 따로 남기고
                decision.p_true = prob_cal           # 블록에는 보정된 확률을 넘김
                record.setdefault("p_cal", []).append(prob_cal)
        return judge_records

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
    # -option : judge = 판정 id (default='' — 질문 글로 찾음) [bong][2026-12-16] AR-008
    # -out: Decision(p_true=…) — 보정표가 있으면 보정된 확률, p_raw 에 원래 확률
    #------------------------------------------------------------------
    async def yesno(self, state:str, question:str, judge:str="")->Decision:
        with self.recorder.span("jev.yesno", kind="model") as span:
            start_time = time.perf_counter()
            result = await self._post("/v1/decide", {"state": state, "question": question, "options": None})
            decision = self._to_decision(result=result, yesno=True)
            judge_records = self._apply_calibration(questions=[question], decisions=[decision], judge=judge)   # [bong][2026-12-16] AR-008
            span_output:dict = {"p_true": decision.p_true}
            if len(judge_records) > 0:
                span_output["judges"] = judge_records          # [bong][2026-12-16] AR-008 원래 · 보정 확률
            span.set(service_ms=(time.perf_counter() - start_time) * 1000,
                     target={"service": "jev", "url": self.base_url, "model": self.model_name},
                     output=span_output)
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
    # -option : judge = 판정 id (default='' — 질문 글로 찾음) [bong][2026-12-16] AR-008
    # -out: decisions:list[Decision] (같은 순서) — 보정표가 있으면 보정된 확률
    #------------------------------------------------------------------
    async def yesno_many(self, items:list, judge:str="")->list:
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

                # 응답 → Decision
                part_decisions:list = []
                for result in data.get("results", []):
                    part_decisions.append(self._to_decision(result=result, yesno=True))

                # [bong][2026-12-16] AR-008 보정 적용 + 원래 · 보정 확률 기록
                part_questions = [question for _state, question in part]     # 이 묶음의 질문 글들
                judge_records = self._apply_calibration(questions=part_questions, decisions=part_decisions, judge=judge)

                # wait_ms 자리에 "왕복 − 서버 계산" (네트워크 + 서버 큐 대기)를 남긴다 (15.2)
                span.set(service_ms=server_ms, wait_ms=round(round_trip_ms - server_ms, 2),
                         input={"count": len(part)},
                         target={"service": "jev", "url": self.base_url, "model": self.model_name})
                if len(judge_records) > 0:
                    span.set(output={"judges": judge_records})     # 판정을 알 때만 (모르면 예전 기록 모양 그대로)

            decisions.extend(part_decisions)

        return decisions

    #------------------------------------------------------------------
    # HTTP 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.client.aclose()
