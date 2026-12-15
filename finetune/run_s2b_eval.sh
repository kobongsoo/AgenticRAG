#!/bin/bash
#----------------------------------------------------------------------
# 소형 RAG SFT 시범 (Qwen3.5 0.8B · 2B) 평가 연쇄 실행
# - 하는 일 :
#   1) 2B 원본 · 학습본 test 41문항 답 생성 + 자동 채점 (finetune/eval_s2b2)
#   2) 8085 에 운영 qwen4 (reap25-ssd) 를 띄움 => [llm_small] (요약 · 종합) 용
#   3) 소형 모델 4개를 차례로 8086 에 띄우고 v2 100 · gov 38 운영 평가 (eval run)
#      => 순서: 2B 학습본 → 2B 원본 → 0.8B 학습본 → 0.8B 원본 (중요한 것부터)
#   4) 판정 묶음(packets) 만들기 — 판정 · 점수는 Claude 가 이어서 함
# - 실행 : cd AgenticRAG; bash finetune/run_s2b_eval.sh >> logs/s2b_eval.log 2>&1
# - 설계서 : /Volumes/데이터/project/SFT/plan/Qwen3.5-2B_RAG_SFT_시범계획_20261212.md 5장
# - 주의 : 몽고(127.0.0.1:27017) · A30(VPN, 임베딩 · 리랭크) 가 살아 있어야 함
#          8085 는 평가 끝나도 내리지 않음 (운영 서버라서 그대로 둠)
#----------------------------------------------------------------------

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
cd /Volumes/데이터/project/AgenticRAG || exit 1
PY_MLX=~/mlx/.venv/bin/python                       # 학습 · test 평가용 파이썬 (mlx-vlm 0.8.3)
PY_ARAG=.venv/bin/python                            # AgenticRAG 평가용 파이썬
MODEL_08=/Volumes/데이터/model/qwen3.5-0.8b          # 0.8B 원본
MODEL_2=/Volumes/데이터/model/qwen3.5-2b             # 2B 원본
SFT_08=/Volumes/데이터/project/AgenticRAG/finetune/models/qwen35-08b-rag-s2b/best   # 0.8B 학습본 (config 의 model 과 글자까지 같아야 함)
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
# 1) 2B test 41문항 (원본 · 학습본) — 8086 · 8085 를 띄우기 전에 GPU 를 혼자 쓸 때 돌림
#==============================================================
echo "=== 1) 2B test41 $(date)"
$PY_MLX -I -u finetune/eval_rag_lora.py run --label s2b_base2 --model $MODEL_2 --out finetune/eval_s2b2
$PY_MLX -I -u finetune/eval_rag_lora.py run --label s2b_sft2 --model finetune/models/qwen35-2b-rag-s2b/best --out finetune/eval_s2b2
$PY_MLX -I finetune/eval_rag_lora.py score --labels s2b_base2 s2b_sft2 --out finetune/eval_s2b2

#==============================================================
# 2) 8085 운영 qwen4 (reap25-ssd) 띄우기 => [llm_small] 이 씀
#==============================================================
echo "=== 2) 8085 qwen4 띄우기 $(date)"
nohup bash /Volumes/데이터/model/start-server-qwen4.sh > $SERVER_LOG_DIR/server_8085_qwen4.log 2>&1 &
wait_ready 8085 /Volumes/데이터/model/qwen4-35b-a3b-reap25-ssd || exit 1

#==============================================================
# 3) 소형 모델 4개 차례로 8086 에 띄우고 v2 · gov 평가
#==============================================================
# 이름표:모델경로 (config.<이름표>.toml 의 [llm] model 과 같은 경로)
for pair in "s2b_sft2:$SFT_2" "s2b_base2:$MODEL_2" "s2b_sft08:$SFT_08" "s2b_base08:$MODEL_08"; do
  label=${pair%%:*}                                  # 이름표 (예: s2b_sft2)
  model_path=${pair#*:}                              # 모델 경로
  echo "=== 3) $label 8086 띄우기 $(date)"

  # 8086 에 소형 모델 띄우기 (thinking 은 기본 꺼짐 — 학습 데이터와 같은 조건)
  nohup $HOME/mlx/.venv/bin/mlx_vlm.server --model "$model_path" --host 127.0.0.1 --port 8086 \
    > $SERVER_LOG_DIR/server_8086_$label.log 2>&1 &
  server_pid=$!
  if ! wait_ready 8086 "$model_path"; then
    kill $server_pid 2>/dev/null
    continue                                         # 이 모델은 건너뛰고 다음 모델로
  fi

  # v2 100 · gov 38 운영 평가
  run_eval_set config.$label.toml agentic_rag_sdp07 v2  ${label}_v2  100
  run_eval_set config.$label.toml agentic_rag_gov07 gov ${label}_gov 38

  # 판정 묶음 만들기 (v2 6묶음, gov 2묶음 — 기존 평가와 같은 나눔)
  $PY_ARAG -m arag_app --config config.$label.toml --db agentic_rag_sdp07 eval packets --set v2  --name ${label}_v2  --batches 6
  $PY_ARAG -m arag_app --config config.$label.toml --db agentic_rag_gov07 eval packets --set gov --name ${label}_gov --batches 2

  # 8086 내리기 (다음 모델을 띄우려고)
  kill $server_pid 2>/dev/null
  wait $server_pid 2>/dev/null
  sleep 5
done

echo "=== 평가 연쇄 모두 끝 $(date)"
