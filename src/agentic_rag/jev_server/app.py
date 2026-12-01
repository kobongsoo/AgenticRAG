#----------------------------------------------------------------------
# Jev-Style 2B v4 (GGUF Q4_K_M) 판단 모델 HTTP 서버 — jev_server
# - 설계서 : Plan/AgenticRAG_설계서_20261130.md 4.4.2 (서빙·API) · 4.4.3 (판단 목록)
# - 설치 : pip install fastapi uvicorn   (운영 이미지 agentic-jev:cu124 에는 이미 들어 있음)
# - 실행 : uvicorn app:app --app-dir /app --host 0.0.0.0 --port 18012 --workers 1
#          (A30 서버 컨테이너 안에서 실행. 자세한 명령은 doc/A30_컨테이너_실행_20261201.md)
# - 환경변수
#   JEV_SCORE_V2_BIN = /bench/build/jev-score-v2          (llama.cpp 로 빌드한 스코어러 바이너리)
#   JEV_MODEL_DIR    = /bench/models/jev-v4-2b-gguf       (jev_style_decision_gguf.py · tokenizer/ · *.gguf 가 있는 폴더)
#   JEV_QUANT        = Q4_K_M                         (F16 / Q8_0 / Q4_K_M)
#   JEV_MAX_LEN      = 0                              (입력 토큰 상한, 0 = 모델 기본값 32,768)
# - 출처 : https://huggingface.co/chaoliangUNSW/Jev-Style-2B-Decision-v4-GGUF
#          Decide/bench/run_bench.py 의 JevGGUF 클래스와 같은 방식으로 모델을 부른다.
# - 주의 : 워커는 반드시 1개. 모델 한 벌(jev-score-v2 프로세스 1개)을 모든 요청이 나눠 쓰므로
#          요청은 서버 안의 큐(asyncio.Lock, 먼저 온 순서)로 한 건씩 처리한다.
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시 (Mac 에서)
# curl -s 10.10.4.10:18012/health
# curl -s 10.10.4.10:18012/v1/decide -H 'Content-Type: application/json' \
#   -d '{"state":"질문: 결혼 휴가는 며칠?\n\n문서 조각:\n본인 결혼 5일","question":"이 문서 조각에 질문에 대한 답이 들어 있는가?","options":null}'
# => 출력 {"probabilities":{"true":0.93,"false":0.07},"input_tokens":61,"ms":27.5}
# curl -s 10.10.4.10:18012/v1/decide/batch -H 'Content-Type: application/json' \
#   -d '{"items":[{"state":"...","question":"...","options":null},{"state":"...","question":"...","options":{"A":"..","B":".."}}]}'
# => 출력 {"results":[{...},{...}],"count":2,"ms":55.1}
#--------------------------------------------------------------------------------

import asyncio
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException                # pip install fastapi
from fastapi.concurrency import run_in_threadpool         # 동기 함수(모델 호출)를 스레드에서 돌려 이벤트 루프를 막지 않게 함
from pydantic import BaseModel                            # fastapi 설치 시 같이 설치됨

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
JEV_SCORE_V2_BIN:str = os.environ.get("JEV_SCORE_V2_BIN", "/bench/build/jev-score-v2")   # 스코어러 바이너리 경로
JEV_MODEL_DIR:str = os.environ.get("JEV_MODEL_DIR", "/bench/models/jev-v4-2b-gguf")       # 모델 폴더
JEV_QUANT:str = os.environ.get("JEV_QUANT", "Q4_K_M")                               # 양자화 종류
JEV_MAX_LEN:int = int(os.environ.get("JEV_MAX_LEN", "0"))                            # 입력 토큰 상한 (0 = 모델 기본값)

MAX_BATCH_ITEMS:int = 256       # /v1/decide/batch 한 번에 받을 최대 건수 (질문당 판단 20~40회라 넉넉히)

g_JEV_MODEL = None              # JevStyleDecisionGGUF 객체 (서버 시작 때 1번만 만든다)
g_MODEL_LOCK:asyncio.Lock = None  # 요청을 한 건씩 순서대로 처리하는 큐 역할 (asyncio.Lock 은 먼저 기다린 순서대로 깨운다)
g_WAITING_COUNT:int = 0         # 지금 큐에서 기다리거나 처리 중인 요청 수 (/health 에서 보여줌)
g_LOAD_SECONDS:float = 0.0      # 모델 로드에 걸린 시간(초)
g_DECIDE_COUNT:int = 0          # 시작 후 처리한 판단 건수 (/health 에서 보여줌)


#######################################################################################################
# 요청/응답 모양 (pydantic)
#######################################################################################################

#------------------------------------------------------------------
# 판단 1건 요청
# -in : state = "질문: …\n\n문서 조각:\n…"   (판단 대상 글. 질문 → 문서 조각 순서를 지켜야 접두 캐시가 맞는다)
# -in : question = "이 문서 조각에 질문에 대한 답이 들어 있는가?"
# -option : options = None 이면 yes/no 판단 → probabilities {"true","false"}
#                     {"A":"…","B":"…"} 이면 다중선택 → probabilities {"A","B",…}
#------------------------------------------------------------------
class DecideRequest(BaseModel):
    state:str
    question:str
    options:Optional[dict] = None


#------------------------------------------------------------------
# 판단 여러 건 요청 => 서버 안에서는 건별로 계산하고 HTTP 왕복만 줄인다 (설계서 4.4.3)
# -in : items = [DecideRequest, …]  (최대 MAX_BATCH_ITEMS 건)
#------------------------------------------------------------------
class DecideBatchRequest(BaseModel):
    items:list[DecideRequest]


#######################################################################################################
# 모델 로드 / 판단 함수
#######################################################################################################

#------------------------------------------------------------------
# Jev 모델 로드 => 모델 폴더의 jev_style_decision_gguf.py 를 import 해서 객체 생성
# => 객체를 만들면 jev-score-v2 프로세스가 하나 뜨고 GGUF 를 GPU 에 올린다.
# -in : model_dir = '/models/jev-v4-2b-gguf'
# -in : quant = 'Q4_K_M'
# -in : binary = '/build/jev-score-v2'
# -option : max_len = 0 이면 모델 기본 상한(32,768토큰), 그 외는 그 값으로 제한
# -out: model = JevStyleDecisionGGUF 객체
#------------------------------------------------------------------
def load_jev_model(model_dir:str, quant:str, binary:str, max_len:int=0):
    assert model_dir, f'model_dir is empty'
    assert os.path.isdir(model_dir), f'model_dir not found:{model_dir}'
    assert os.path.isfile(binary), f'jev-score-v2 binary not found:{binary}'

    # 1) 모델 폴더를 import 경로에 넣는다 (jev_style_decision_gguf.py 가 모델 폴더 안에 있음)
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)

    # 2) 모델 클래스 import => 모델 폴더를 sys.path 에 넣은 뒤에만 import 할 수 있어서 함수 안에서 import 한다.
    from jev_style_decision_gguf import JevStyleDecisionGGUF

    # 3) 생성 인자 준비 (Decide 벤치는 quant 만 줬다. 여기서는 폴더·바이너리를 명시해서 cwd 에 의존하지 않게 한다)
    model_kwargs:dict = {}
    model_kwargs["model_dir"] = model_dir    # tokenizer/ · readout_config.json · *.gguf 를 찾을 폴더
    model_kwargs["quant"] = quant            # F16 / Q8_0 / Q4_K_M
    model_kwargs["binary"] = binary          # jev-score-v2 경로 (JEV_SCORE_V2_BIN 과 같은 값)
    if max_len > 0:
        model_kwargs["max_len"] = max_len    # 넘으면 InputBudgetError (잘라내지 않음)

    # 4) 객체 생성 => 이 시점에 jev-score-v2 가 뜨고 준비 신호를 확인한다
    model = JevStyleDecisionGGUF(**model_kwargs)
    return model


#------------------------------------------------------------------
# 판단 1건 계산 (동기 함수, 스레드에서 실행됨)
# -in : state, question, options = DecideRequest 와 같음
# -out: result:dict = {"probabilities": {...}, "input_tokens": 812, "ms": 31.2}
#       => 입력이 잘못되면(보기 형식, 토큰 상한 초과) ValueError 가 그대로 올라간다.
#------------------------------------------------------------------
def decide_one(state:str, question:str, options:Optional[dict]=None)->dict:
    global g_DECIDE_COUNT
    assert question, f'question is empty'

    # 시간 재기 시작 (모델 계산 시간만 잰다. 큐 대기 시간은 들어가지 않음)
    start_time = time.perf_counter()

    # 모델 호출 => yes/no 는 options=None, 다중선택은 보기 dict
    if options is None:
        model_result = g_JEV_MODEL.decide(state, question)
    else:
        model_result = g_JEV_MODEL.decide(state, question, options=dict(options))

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    g_DECIDE_COUNT += 1

    # 응답 모양 만들기 (설계서 4.4.2 의 API 모양)
    result:dict = {}
    result["probabilities"] = model_result["probabilities"]           # {"true","false"} 또는 {보기키: 확률}
    result["input_tokens"] = model_result.get("input_tokens")         # 렌더링된 전체 입력 토큰 수
    result["ms"] = round(elapsed_ms, 2)                               # 이 건의 모델 계산 시간(ms)
    return result


#------------------------------------------------------------------
# 판단 여러 건 계산 (동기 함수, 스레드에서 실행됨) => 건마다 decide_one 을 차례로 부른다
# => 한 건이 실패해도 나머지는 계속 계산하고, 실패한 건은 {"error": "..."} 로 돌려준다.
# -in : items = [DecideRequest, …]
# -out: results:list = [{"probabilities":…,"input_tokens":…,"ms":…} 또는 {"error":"…"}, …] (입력 순서 그대로)
#------------------------------------------------------------------
def decide_many(items:list)->list:
    results:list = []
    for item in items:
        try:
            one_result = decide_one(state=item.state, question=item.question, options=item.options)
        except Exception as e:
            print(f'[error][decide_many]=>{e}')
            one_result = {"error": str(e)[:500]}
        results.append(one_result)
    return results


#######################################################################################################
# FastAPI 앱
#######################################################################################################

#------------------------------------------------------------------
# 서버 시작/종료 처리 => 시작할 때 모델을 1번 올리고, 끝날 때 jev-score-v2 프로세스를 닫는다
#------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app:FastAPI):
    global g_JEV_MODEL, g_MODEL_LOCK, g_LOAD_SECONDS

    print('=' * 80)
    print(f'*JEV_MODEL_DIR:{JEV_MODEL_DIR}')
    print(f'*JEV_QUANT:{JEV_QUANT}')
    print(f'*JEV_SCORE_V2_BIN:{JEV_SCORE_V2_BIN}')
    print(f'*JEV_MAX_LEN:{JEV_MAX_LEN}')

    # 모델 로드 (실패하면 예외가 나서 uvicorn 이 멈춘다 → docker logs 로 원인 확인)
    start_time = time.time()
    g_JEV_MODEL = load_jev_model(model_dir=JEV_MODEL_DIR, quant=JEV_QUANT, binary=JEV_SCORE_V2_BIN, max_len=JEV_MAX_LEN)
    g_LOAD_SECONDS = time.time() - start_time
    print(f'*모델 로드 완료:{g_LOAD_SECONDS:.1f}초')

    # 큐(잠금) 생성 => 이벤트 루프 안에서 만들어야 해서 여기서 만든다
    g_MODEL_LOCK = asyncio.Lock()

    # 웜업 1건 (첫 요청이 느려지지 않게)
    try:
        decide_one(state="질문: 테스트\n\n문서 조각:\n테스트 문장입니다.", question="이 문서 조각에 질문에 대한 답이 들어 있는가?")
        print('*웜업 완료')
    except Exception as e:
        print(f'[error][lifespan] 웜업 실패=>{e}')
    print('=' * 80)

    yield

    # 종료 처리 => jev-score-v2 프로세스 닫기
    if g_JEV_MODEL is not None:
        g_JEV_MODEL.close()
        print('*jev-score-v2 종료')


app = FastAPI(title="jev_server", lifespan=lifespan)


#------------------------------------------------------------------
# 상태 확인
# -out: {"status":"ok","model":…,"quant":"Q4_K_M","load_s":3.2,"queue":0,"decided":120}
#------------------------------------------------------------------
@app.get("/health")
async def health():
    is_ready = g_JEV_MODEL is not None
    if not is_ready:
        raise HTTPException(status_code=503, detail="model not loaded")

    response:dict = {}
    response["status"] = "ok"
    response["model_dir"] = JEV_MODEL_DIR
    response["quant"] = JEV_QUANT
    response["load_s"] = round(g_LOAD_SECONDS, 1)
    response["queue"] = g_WAITING_COUNT        # 지금 기다리거나 처리 중인 요청 수
    response["decided"] = g_DECIDE_COUNT       # 시작 후 처리한 판단 건수
    return response


#------------------------------------------------------------------
# 판단 1건
# -in : DecideRequest
# -out: {"probabilities": {...}, "input_tokens": 812, "ms": 31.2}
#       => 입력이 잘못되면 400 (detail 에 이유)
#------------------------------------------------------------------
@app.post("/v1/decide")
async def decide(request:DecideRequest):
    global g_WAITING_COUNT
    g_WAITING_COUNT += 1
    try:
        # 큐에 줄 서기 → 차례가 오면 스레드에서 모델 계산
        async with g_MODEL_LOCK:
            result = await run_in_threadpool(decide_one, request.state, request.question, request.options)
        return result
    except (ValueError, AssertionError) as e:
        # 입력 문제 (보기 형식 오류, 토큰 상한 초과 InputBudgetError 등은 ValueError 계열)
        print(f'[error][decide] 입력 오류=>{e}')
        raise HTTPException(status_code=400, detail=str(e)[:500])
    except Exception as e:
        print(f'[error][decide]=>{e}')
        raise HTTPException(status_code=500, detail=str(e)[:500])
    finally:
        g_WAITING_COUNT -= 1


#------------------------------------------------------------------
# 판단 여러 건 => 한 번 줄 서서 모든 건을 차례로 계산 (중간에 다른 요청이 끼어들지 않음)
# -in : DecideBatchRequest
# -out: {"results": [...], "count": 3, "ms": 85.0}
#       => ms 는 이 묶음 전체의 서버 계산 시간(큐 대기 제외)
#------------------------------------------------------------------
@app.post("/v1/decide/batch")
async def decide_batch(request:DecideBatchRequest):
    global g_WAITING_COUNT

    # 건수 확인
    item_count = len(request.items)
    if item_count == 0:
        raise HTTPException(status_code=400, detail="items is empty")
    if item_count > MAX_BATCH_ITEMS:
        raise HTTPException(status_code=400, detail=f"too many items:{item_count} > {MAX_BATCH_ITEMS}")

    g_WAITING_COUNT += 1
    try:
        async with g_MODEL_LOCK:
            start_time = time.perf_counter()
            results = await run_in_threadpool(decide_many, request.items)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        response:dict = {}
        response["results"] = results
        response["count"] = item_count
        response["ms"] = round(elapsed_ms, 2)
        return response
    except Exception as e:
        print(f'[error][decide_batch]=>{e}')
        raise HTTPException(status_code=500, detail=str(e)[:500])
    finally:
        g_WAITING_COUNT -= 1
