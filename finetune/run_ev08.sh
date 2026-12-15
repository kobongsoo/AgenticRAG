#!/bin/bash
#----------------------------------------------------------------------
# 소형 RAG SFT 3차 — "근거 먼저 고르고 답하기" 형식으로 0.8B 재학습 · 평가 연쇄 실행
# - 하는 일 :
#   1) 8085 qwen4 내리기 (학습 메모리 · 속도 확보)
#   2) 0.8B 전체 미세조정 2바퀴 → finetune/models/qwen35-08b-rag-ev  (데이터 finetune/out-s2b-ev, 3,550)
#   3) test 41문항 — 1차 학습본과 블라인드 짝 (finetune/eval_ev08), 근거 고르기 정확도 포함
#   4) 몽고 · A30 이 열릴 때까지 기다림 → 8085 다시 띄우고 8086 에 학습본을 띄워 v2 · gov
#      => config.s2b_ev08.toml (Reason 도 0.8B, 1차와 같은 조건) · config.s2b_ev08r.toml (Reason qwen4)
#   5) 판정 묶음 만들기 — 판정 · 점수는 Claude 가 이어서 함
# - 실행 : cd AgenticRAG; nohup bash finetune/run_ev08.sh >> logs/s2b_ev08.log 2>&1 &
# - 데이터 : python3 finetune/make_evidence_first_sft.py (미리 만들어 둠)
#----------------------------------------------------------------------

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
cd /Volumes/데이터/project/AgenticRAG || exit 1
PY_MLX=~/mlx/.venv/bin/python                       # 학습 · test 평가용 파이썬 (mlx-vlm 0.8.3)
PY_ARAG=.venv/bin/python                            # AgenticRAG 평가용 파이썬
MODEL_08=/Volumes/데이터/model/qwen3.5-0.8b          # 0.8B 원본
OUT_DIR=finetune/models/qwen35-08b-rag-ev           # 재학습 저장 폴더
SFT_EV=/Volumes/데이터/project/AgenticRAG/$OUT_DIR/best   # config 의 [llm] model 과 글자까지 같아야 함
DATA_DIR=finetune/out-s2b-ev                        # 근거 먼저 형식 데이터
SERVER_LOG_DIR=logs

#----------------------------------------------------------------------
# 포트가 열리고 채팅 요청에 답할 때까지 기다림 (run_s2b_eval.sh 와 같음)
# -in : port = 8086, model = 서버에 보낼 model 문자열
# -out: 0 = 준비됨, 1 = 15분 안에 준비 안 됨
#----------------------------------------------------------------------
wait_ready() {
  local port=$1
  local model=$2
  local try_count=0
  local max_try=90                                   # 10초 × 90 = 15분까지 기다림
  while [ $try_count -lt $max_try ]; do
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
# 운영 평가 한 세트 (v2 또는 gov) => 줄 수가 모자라면 한 번 다시 돌림 (run_s2b_eval.sh 와 같음)
# -in : config, db, set_name, run_name, expected (v2=100, gov=38)
#----------------------------------------------------------------------
run_eval_set() {
  local config=$1; local db=$2; local set_name=$3; local run_name=$4; local expected=$5
  local attempt
  for attempt in 1 2; do
    echo "=== eval run $run_name (시도 $attempt) $(date +%H:%M:%S)"
    rm -f eval/runs/$run_name.jsonl                  # 반쪽 결과는 지우고 다시 돌림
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

#----------------------------------------------------------------------
# 몽고(27017) · A30(jev 18012 · 임베딩 18002) 이 열릴 때까지 기다림 => 운영 평가에 꼭 필요
#----------------------------------------------------------------------
wait_services() {
  until nc -z -w 3 127.0.0.1 27017 && nc -z -w 3 10.10.4.10 18012 && nc -z -w 3 10.10.4.10 18002; do
    echo "[info] 몽고 · A30 기다리는 중 ($(date +%H:%M:%S))"
    sleep 300
  done
  echo "[info] 몽고 · A30 열림 ($(date +%H:%M:%S))"
}

#==============================================================
# 1) 8085 qwen4 내리기 (내가 띄운 mlx_vlm.server --port 8085 만)
#==============================================================
echo "=== 1) 8085 내리기 $(date)"
pkill -f "mlx_vlm.server --model .*qwen4-35b-a3b-reap25-ssd.*--port 8085"
sleep 20

#==============================================================
# 2) 0.8B 재학습 — 2바퀴
#==============================================================
echo "=== 2) 0.8B 재학습 (근거 먼저) $(date)"
PYTHONUNBUFFERED=1 $PY_MLX -I finetune/train_rag_full.py --model $MODEL_08 --data $DATA_DIR --out $OUT_DIR --epochs 2
if [ ! -f $OUT_DIR/best/model.safetensors ]; then
  echo "[error]학습 결과 best 가 없음 — 멈춤"
  exit 1
fi

#==============================================================
# 3) test 41문항 — 1차 학습본 답을 옆에 두고 블라인드 짝 판정 (근거 먼저 형식 test 로)
#==============================================================
echo "=== 3) test41 $(date)"
mkdir -p finetune/eval_ev08
cp -R finetune/eval_s2b/s2b_sft08 finetune/eval_ev08/
$PY_MLX -I -u finetune/eval_rag_lora.py run --label s2b_ev08 --model $OUT_DIR/best --data $DATA_DIR --out finetune/eval_ev08
$PY_MLX -I finetune/eval_rag_lora.py score --labels s2b_sft08 s2b_ev08 --data $DATA_DIR --out finetune/eval_ev08

#==============================================================
# 4) 몽고 · A30 확인 → 8085 · 8086 띄우고 v2 · gov
#==============================================================
wait_services
echo "=== 4) 8085 qwen4 띄우기 $(date)"
nohup bash /Volumes/데이터/model/start-server-qwen4.sh > $SERVER_LOG_DIR/server_8085_qwen4.log 2>&1 &
wait_ready 8085 /Volumes/데이터/model/qwen4-35b-a3b-reap25-ssd || exit 1

nohup $HOME/mlx/.venv/bin/mlx_vlm.server --model "$SFT_EV" --host 127.0.0.1 --port 8086 \
  > $SERVER_LOG_DIR/server_8086_s2b_ev08.log 2>&1 &
server_pid=$!
wait_ready 8086 "$SFT_EV" || { kill $server_pid; exit 1; }

for label in s2b_ev08 s2b_ev08r; do
  run_eval_set config.$label.toml agentic_rag_sdp07 v2  ${label}_v2  100
  run_eval_set config.$label.toml agentic_rag_gov07 gov ${label}_gov 38
  $PY_ARAG -m arag_app --config config.$label.toml --db agentic_rag_sdp07 eval packets --set v2  --name ${label}_v2  --batches 6
  $PY_ARAG -m arag_app --config config.$label.toml --db agentic_rag_gov07 eval packets --set gov --name ${label}_gov --batches 2
done

# 8086 내리기 (8085 는 운영 서버라 그대로 둠)
kill $server_pid 2>/dev/null
echo "=== 모두 끝 $(date)"
