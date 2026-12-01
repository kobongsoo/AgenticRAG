#----------------------------------------------------------------------
# jev_server 운영 이미지 — agentic-jev:cu124
# - 바탕 : nvidia/cuda:12.4.1-runtime-ubuntu22.04
#          => jev-score-v2 · libllama.so 는 이미 /data12/decide-bench 에 빌드되어 있어서(볼륨으로 붙임)
#             이미지에는 CUDA 12.4 런타임(libcudart · libcublas)과 파이썬 패키지만 있으면 된다.
#          => decide-llama:cu124 (Decide/bench/docker/Dockerfile.llama) 와 같은 ubuntu22.04 · CUDA 12.4 라
#             그 안에서 빌드한 바이너리가 그대로 돈다.
# - 넣는 것 : python3 · tokenizers · numpy (jev_style_decision_gguf.py 가 씀), fastapi · uvicorn (서버)
#             libgomp1 (ggml CPU 백엔드가 OpenMP 를 쓴다. runtime 이미지에는 없음)
# - 빌드 : (A30 서버) cd /data12/agentic-rag/jev_server && docker build -t agentic-jev:cu124 .
# - 실행 : doc/A30_컨테이너_실행_20261201.md 참고
#          /data12/decide-bench 를 /bench 에 통째로(읽기 전용) 붙이고, 코드(/app)도 볼륨으로 덮어써서
#          코드만 고쳤을 때는 이미지를 다시 빌드하지 않고 컨테이너만 다시 띄운다.
# - 주의 : jev-score-v2 는 벤치 컨테이너 안에서 빌드돼 libllama.so 경로(rpath)가 /bench/llama-jev/build/bin 으로
#          박혀 있다 => 반드시 같은 /bench 경로로 붙여야 라이브러리를 찾는다 (/build 로만 붙이면 실행 실패).
#----------------------------------------------------------------------
# [bong][2026-12-01] 서버에 decide-llama:cu124 이미지가 없어서 CUDA 런타임 이미지 위에 직접 쌓도록 바꿈.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

# OS 패키지 (python3 3.10 · pip · OpenMP 런타임)
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip libgomp1 ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

# 파이썬 패키지
# => tokenizers · numpy 버전은 Decide 벤치 이미지(Dockerfile.llama)와 같게 (numpy 2.3 이상은 python 3.10 미지원)
RUN pip3 install --no-cache-dir "tokenizers>=0.22" "numpy<2.3" "fastapi>=0.110" "uvicorn>=0.29"

# 코드 복사 (볼륨을 붙이지 않아도 돌도록 이미지 안에도 넣어 둔다)
WORKDIR /app
COPY app.py /app/app.py

# 기본 환경변수 (docker run -e 로 바꿀 수 있다)
ENV JEV_SCORE_V2_BIN=/bench/build/jev-score-v2 \
    JEV_MODEL_DIR=/bench/models/jev-v4-2b-gguf \
    JEV_QUANT=Q4_K_M \
    JEV_MAX_LEN=0 \
    PYTHONUNBUFFERED=1

EXPOSE 18012

# 워커는 1개 (모델 한 벌). 요청은 app.py 안의 큐로 순서대로 처리한다.
CMD ["uvicorn", "app:app", "--app-dir", "/app", "--host", "0.0.0.0", "--port", "18012", "--workers", "1"]
