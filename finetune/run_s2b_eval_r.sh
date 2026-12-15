#!/bin/bash
#----------------------------------------------------------------------
# 소형 RAG SFT 시범 — "답 쓰기만 소형 모델" 변형 평가 (Reason 은 qwen4)
# - 하는 일 : 2B 학습본 · 원본을 8086 에 띄우고, config.<이름표>r.toml 로 v2 100 · gov 38 운영 평가
#   => [reason] llm = "small" 이라 계산 · 비교 따지기는 8085 qwen4 가 맡음 (pipeline.py [bong][2026-12-13])
# - 실행 : cd AgenticRAG; bash finetune/run_s2b_eval_r.sh >> logs/s2b_eval.log 2>&1
# - 전제 : 8085 qwen4 가 떠 있어야 함 (run_s2b_eval.sh 가 띄워 둔 것 그대로 씀)
# - 함수 wait_ready · run_eval_set 은 run_s2b_eval.sh 와 같음
#----------------------------------------------------------------------

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
cd /Volumes/데이터/project/AgenticRAG || exit 1
PY_ARAG=.venv/bin/python                            # AgenticRAG 평가용 파이썬
MODEL_2=/Volumes/데이터/model/qwen3.5-2b             # 2B 원본
SFT_2=/Volumes/데이터/project/AgenticRAG/finetune/models/qwen35-2b-rag-s2b/best     # 2B 학습본
SERVER_LOG_DIR=logs                                 # 서버 로그 폴더

#----------------------------------------------------------------------
# 포트가 열리고 채팅 요청에 답할 때까지 기다림
# -in : port = 8086
# -in : model = 서버에 보낼 model 문자열 (config 의 model 과 같은 값)
# -out: 0 = 준비됨, 1 = 15분 안에 준비 안 됨
#----------------------------------------------------------------------
wait_ready() {
  local port=$1
  local model=$2
  local try_count=0
  local max_try=90                                   # 10초 × 90 = 15분까지 기다림
  while [ $try_count -lt $max_try ]; do
    # 짧은 채팅 요청을 보내 HTTP 200 이 오면 준비 완료로 봄
    local http_code
    http_code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 120 \
      -H "Content-Type: application/json" \
      -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"안녕\"}],\"max_tokens\":8}" \
      http://127.0.0.1:$port/v1/chat/completions)
    if [ "$http_code" = "200" ]; then
      echo "[info] $port 준비됨 ($(date +%H:%M:%S))"
      return 0
    fi
    sleep 10
    try_count=$((try_count + 1))
  done
  echo "[error]wait_ready=>$port 가 15분 안에 준비되지 않음"
  return 1
}

#----------------------------------------------------------------------
# 운영 평가 한 세트 (v2 또는 gov) 돌리기 => 줄 수가 모자라면 한 번 다시 돌림
# -in : config = config.s2b_sft2.toml
# -in : db = agentic_rag_sdp07 (v2) / agentic_rag_gov07 (gov)
# -in : set_name = v2 / gov
# -in : run_name = s2b_sft2_v2
# -in : expected = 기대 줄 수 (v2=100, gov=38)
#----------------------------------------------------------------------
run_eval_set() {
  local config=$1; local db=$2; local set_name=$3; local run_name=$4; local expected=$5
  local attempt
  for attempt in 1 2; do
    echo "=== eval run $run_name (시도 $attempt) $(date +%H:%M:%S)"
    rm -f eval/runs/$run_name.jsonl                  # 몽고 · VPN 오류로 남은 반쪽 결과는 지우고 다시 돌림
    $PY_ARAG -u -m arag_app --config $config --db $db eval run --set $set_name --mode auto --name $run_name
    local line_count
    line_count=$(wc -l < eval/runs/$run_name.jsonl 2>/dev/null | tr -d ' ')
    if [ "$line_count" = "$expected" ]; then
      echo "[info] $run_name 끝: $line_count 줄 ($(date +%H:%M:%S))"
      return 0
    fi
    echo "[error]run_eval_set=>$run_name 줄 수 ${line_count:-0} (기대 $expected)"
  done
  return 1
}

#==============================================================
# 1) 8085 qwen4 가 살아 있는지 확인 (없으면 띄움)
#==============================================================
if ! wait_ready 8085 /Volumes/데이터/model/qwen4-35b-a3b-reap25-ssd; then
  nohup bash /Volumes/데이터/model/start-server-qwen4.sh > $SERVER_LOG_DIR/server_8085_qwen4.log 2>&1 &
  wait_ready 8085 /Volumes/데이터/model/qwen4-35b-a3b-reap25-ssd || exit 1
fi

#==============================================================
# 2) 2B 학습본 · 원본 차례로 8086 에 띄우고 v2 · gov 평가 (config.<이름표>.toml)
#==============================================================
for pair in "s2b_sft2r:$SFT_2" "s2b_base2r:$MODEL_2"; do
  label=${pair%%:*}                                  # 이름표 (예: s2b_sft2r)
  model_path=${pair#*:}                              # 모델 경로
  echo "=== R) $label 8086 띄우기 $(date)"
  nohup $HOME/mlx/.venv/bin/mlx_vlm.server --model "$model_path" --host 127.0.0.1 --port 8086 \
    > $SERVER_LOG_DIR/server_8086_$label.log 2>&1 &
  server_pid=$!
  if ! wait_ready 8086 "$model_path"; then
    kill $server_pid 2>/dev/null
    continue                                         # 이 모델은 건너뛰고 다음 모델로
  fi
  run_eval_set config.$label.toml agentic_rag_sdp07 v2  ${label}_v2  100
  run_eval_set config.$label.toml agentic_rag_gov07 gov ${label}_gov 38
  $PY_ARAG -m arag_app --config config.$label.toml --db agentic_rag_sdp07 eval packets --set v2  --name ${label}_v2  --batches 6
  $PY_ARAG -m arag_app --config config.$label.toml --db agentic_rag_gov07 eval packets --set gov --name ${label}_gov --batches 2
  kill $server_pid 2>/dev/null
  wait $server_pid 2>/dev/null
  sleep 5
done

echo "=== 변형 평가 모두 끝 $(date)"
