#----------------------------------------------------------------------
# RAG 답변 생성 전체 미세조정(full fine-tuning) SFT (Qwen3.5-2B bf16, mlx-vlm)
# - 데이터 : rag_sft.py build · merge 결과 (finetune/out-s2b/train.jsonl · valid.jsonl) — {"messages":[system,user,assistant]}
#            => 정답(assistant)은 Claude Code(선생 모델)가 쓴 모범 답안 = 시퀀스 수준 지식 증류
# - 설치 : ~/mlx/.venv 에 mlx 0.32+, mlx-vlm 0.8.x 가 이미 있음 (추가 설치 없음)
# - 모델 : /Volumes/데이터/model/qwen3.5-2b (Hugging Face Qwen/Qwen3.5-2B 원본 bf16)
#          => 4bit 양자화 판(mlx-community/…-4bit)은 가중치를 직접 고칠 수 없어서 쓰지 않는다
# - 실행 : (AgenticRAG 폴더에서)
#     시험(20업데이트) : ~/mlx/.venv/bin/python -I finetune/train_rag_full.py --data finetune/out-s2b --max-updates 20 --out finetune/models/trial-2b
#     학습             : ~/mlx/.venv/bin/python -I finetune/train_rag_full.py --data finetune/out-s2b --out finetune/models/qwen35-2b-rag-s2b
#     이어 하기        : 같은 명령 뒤에 --resume  (out/checkpoint 에서 · Ctrl+C · kill 로 멈추면 그 시점이 저장됨)
# - 서빙 : mlx_vlm.server --model finetune/models/qwen35-2b-rag-s2b/best --port 8086
#          => best/ 는 mlx_vlm.load 로 바로 불러올 수 있는 모델 폴더 (가중치 + config · 토크나이저 파일)
# - 출처 : finetune/train_rag_lora.py (35B LoRA 학습) 의 학습 반복 · 이어 하기 구조를 그대로 가져옴
#          mlx_vlm.utils.save_weights (mlx_vlm.convert 와 같은 저장 형식)
#
# 학습 방식 (train_rag_lora.py 와 같은 것)
#   1) 프롬프트 = 운영 Generate 와 같은 system · user, 채팅 템플릿 enable_thinking=False (빈 <think> 블록)
#   2) 손실은 정답(assistant) 토큰에만 — 근거 · 질문을 외우게 하지 않으려고
#   3) 정답이 맨 끝이라 logits_to_keep = 정답 길이 로 끝부분만 lm_head(어휘 24.8만)를 거친다
#   4) 배치 1 + 기울기 누적, max_seq_length 를 넘는 샘플은 자르지 않고 건너뜀
#
# 학습 방식 (LoRA 와 다른 것)
#   5) 언어모델 24층 전체 + 마지막 norm 을 학습한다 (LoRA 어댑터 없음)
#   6) 임베딩(= lm_head 와 공유, 24.8만 × 2048 ≈ 5억 개)과 비전 부분은 얼린다
#      => 메모리(AdamW 상태)를 줄이고, 어휘 표현이 흐트러져 일반 능력이 망가지는 것을 막으려고
#   7) 기울기 크기 자르기(clip_grad_norm) — 전체 미세조정은 한 번 크게 튀면 모델이 망가질 수 있어서
#
# 주의
#   - Qwen3.5 선형 어텐션(gated delta)은 model.train() 일 때만 역전파 가능한 연산 경로를 쓴다 → 학습 전 model.train()
#   - 저장은 mlx 이름(language_model.model.layers.…)으로 한다. 다시 불러올 때 sanitize 가 같은 이름을 그대로 둔다
#     (conv1d 축은 이미 바뀌어 있고 mtp 가중치가 없어서 norm 이동도 일어나지 않음 = mlx-community 변환판과 같은 조건)
#----------------------------------------------------------------------
import argparse
import json
import os
import random
import shutil          # 체크포인트 폴더 바꿔 끼우기 · 설정 파일 복사
import signal          # 종료 신호(SIGTERM)도 Ctrl+C 처럼 저장하고 끝내려고
import time

import mlx.core as mx                 # ~/mlx/.venv 에 설치됨
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from mlx_vlm import load              # pip install mlx-vlm
from mlx_vlm.utils import save_weights
# [bong][2026-12-12] 기울기 체크포인팅 — 20업데이트 시험에서 최대 메모리 44.8GB (48GB 장비 한계)라서 추가
# => 층마다 순전파 중간값을 저장하지 않고 역전파 때 다시 계산 → 메모리 ↓, 계산 약 30% ↑
from mlx_vlm.trainer.common.utils import enable_gradient_checkpointing


#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))            # AgenticRAG/finetune
DEFAULT_MODEL = "/Volumes/데이터/model/qwen3.5-2b"            # Qwen/Qwen3.5-2B 원본 (bf16)
CHECKPOINT_DIR_NAME = "checkpoint"                           # 이어 하기용 폴더 이름
BEST_DIR_NAME = "best"                                       # 검증 손실이 가장 낮을 때의 모델 폴더
LAST_DIR_NAME = "last"                                       # 마지막 상태 모델 폴더
WEIGHT_FILE_SUFFIXES = (".safetensors",)                     # 모델 폴더 복사 때 빼는 파일 (가중치는 새로 저장)
WEIGHT_INDEX_FILE = "model.safetensors.index.json"           # 가중치 목록 파일 (새로 저장하므로 복사 안 함)
# 이어 할 때 같아야 하는 설정 — 다르면 데이터 순서나 학습률 일정이 어긋나므로 이어 하지 않는다
RESUME_KEYS = ["model", "data", "lr", "min_lr_ratio", "weight_decay", "warmup", "grad_accum", "epochs",
               "max_seq_length", "max_updates", "train_limit", "clip_norm", "seed"]


#----------------------------------------------------------------------
# jsonl 읽기
# -in : path = 'finetune/out-s2b/train.jsonl', limit = 0 이면 전부
# -out: rows:list[dict]
#----------------------------------------------------------------------
def read_jsonl(path:str, limit:int=0)->list:
    rows:list = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


#----------------------------------------------------------------------
# 샘플 하나 → 토큰 번호 + 정답 시작 위치
# => 프롬프트(system+user, 생성 시작 표시 + 빈 think 까지)를 먼저 만들고, 전체 글이 그 프롬프트로 시작하는지 확인
# -in : tokenizer, messages = [system, user, assistant]
# -out: token_ids:list, prompt_len:int (이 위치부터가 정답 토큰). 모양이 어긋나면 ([], 0)
#----------------------------------------------------------------------
def encode_sample(tokenizer, messages:list):
    # 1) 프롬프트 글 = 운영 요청과 같은 모양 (thinking 끔 → 빈 <think></think>)
    prompt_text = tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
    # 2) 전체 글 = 프롬프트 + 정답 + 끝 표시
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    if not full_text.startswith(prompt_text):
        print(f'[error]encode_sample=>템플릿 모양이 다름 (프롬프트가 전체 글의 앞부분이 아님)')
        return [], 0

    # 3) 토큰화 — 프롬프트 토큰 수 = 정답 시작 위치
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    answer_ids = tokenizer.encode(full_text[len(prompt_text):], add_special_tokens=False)   # 정답 + <|im_end|>\n
    token_ids = prompt_ids + answer_ids
    return token_ids, len(prompt_ids)


#----------------------------------------------------------------------
# 샘플 하나의 손실 => 정답 토큰마다 '다음 토큰 맞히기' 교차엔트로피 평균
# -in : model = mlx_vlm 모델, token_ids, prompt_len
# -out: loss:mx.array (스칼라), token_count:mx.array (정답 토큰 수)
#----------------------------------------------------------------------
def sample_loss(model, token_ids:list, prompt_len:int):
    language_model = model.language_model

    # 1) 앞 샘플의 rope 위치 캐시 지우기 (qwen3_5 LanguageModel 이 self._position_ids 에 캐시함)
    language_model._position_ids = None
    language_model._rope_deltas = None

    # 2) 순전파 — 입력은 마지막 토큰을 뺀 것, 정답 자리 logits 만 계산
    #    위치 i 의 logits 가 토큰 i+1 을 맞힌다 → 정답 토큰(prompt_len ~ 끝)을 맞히는 위치는 prompt_len-1 ~ 끝-1
    answer_count = len(token_ids) - prompt_len               # 맞힐 정답 토큰 수
    input_ids = mx.array(token_ids[:-1])[None]               # (1, 길이-1)
    output = language_model(input_ids, logits_to_keep=answer_count)
    logits = output.logits[0].astype(mx.float32)             # (answer_count, 어휘수) 안정성을 위해 float32
    targets = mx.array(token_ids[prompt_len:])               # (answer_count,)

    # 3) 교차엔트로피 평균 (정답 토큰마다)
    losses = nn.losses.cross_entropy(logits, targets)
    loss = losses.mean()
    return loss, mx.array(answer_count)


#----------------------------------------------------------------------
# 검증 손실 => 검증 샘플 전체의 정답 토큰 평균 손실 (학습 모드 끔)
# -in : model, examples = [(token_ids, prompt_len), ...]
# -out: mean_loss:float
#----------------------------------------------------------------------
def evaluate(model, examples:list)->float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for token_ids, prompt_len in examples:
        loss, token_count = sample_loss(model, token_ids, prompt_len)
        mx.eval(loss)
        count = token_count.item()
        total_loss += loss.item() * count                   # 토큰 수로 가중
        total_tokens += count
    model.train()
    if total_tokens == 0:
        return float("nan")
    return total_loss / total_tokens


#----------------------------------------------------------------------
# 학습률 일정 => 처음 warmup 동안 0 → lr 로 올리고, 그 뒤 cosine 으로 lr × min_lr_ratio 까지 내림
# -in : learning_rate = 1e-5, warmup_updates = 30, total_updates = 940, min_lr_ratio = 0.1
# -out: schedule (업데이트 번호 → 학습률 함수)
#----------------------------------------------------------------------
def make_schedule(learning_rate:float, warmup_updates:int, total_updates:int, min_lr_ratio:float):
    warmup_updates = max(1, min(warmup_updates, total_updates - 1))
    warmup = optim.linear_schedule(0.0, learning_rate, warmup_updates)
    decay_steps = max(1, total_updates - warmup_updates)
    decay = optim.cosine_decay(learning_rate, decay_steps, learning_rate * min_lr_ratio)
    return optim.join_schedules([warmup, decay], [warmup_updates])


#----------------------------------------------------------------------
# 학습할 부분만 풀기 => 전부 얼린 뒤 언어모델 층(24개)과 마지막 norm 만 풀어 줌
# => 임베딩(lm_head 와 공유) · 비전 부분은 얼린 채로 둔다
# -in : model = mlx_vlm 모델
# -out: trainable_count:int = 학습 파라미터 수, frozen_count:int = 얼린 파라미터 수
#----------------------------------------------------------------------
def select_trainable(model):
    # 1) 전부 얼림
    model.freeze()

    # 2) 언어모델 층 · 마지막 norm 풀기
    text_model = model.language_model.model
    for layer in text_model.layers:
        layer.unfreeze()
    text_model.norm.unfreeze()

    # 3) 개수 세기 (출력용)
    trainable_count = 0
    for name, value in tree_flatten(model.trainable_parameters()):
        trainable_count += value.size
    total_count = 0
    for name, value in tree_flatten(model.parameters()):
        total_count += value.size
    frozen_count = total_count - trainable_count
    return trainable_count, frozen_count


#----------------------------------------------------------------------
# 샘플들을 토큰으로 바꾸고 너무 긴 것은 빼기
# -in : tokenizer, rows = jsonl 행들, max_seq_length = 4096
# -out: examples:list[(token_ids, prompt_len)], skipped:int
#----------------------------------------------------------------------
def prepare_examples(tokenizer, rows:list, max_seq_length:int):
    examples:list = []
    skipped = 0
    for row in rows:
        token_ids, prompt_len = encode_sample(tokenizer, row["messages"])
        is_bad = len(token_ids) == 0
        is_too_long = len(token_ids) > max_seq_length
        if is_bad or is_too_long:
            skipped += 1
            continue
        examples.append((token_ids, prompt_len))
    return examples, skipped


#----------------------------------------------------------------------
# 모델 폴더 저장 => mlx_vlm.load 로 바로 불러올 수 있게 가중치 + 원본 폴더의 설정 · 토크나이저 파일
# => 임시 폴더에 다 쓴 뒤 이름을 바꿔서, 저장 도중 끊겨도 앞 모델이 망가지지 않게
# -in : model, save_dir = 'finetune/models/qwen35-2b-rag-s2b/best', source_dir = 원본 모델 폴더
#----------------------------------------------------------------------
def save_model_dir(model, save_dir:str, source_dir:str):
    temp_dir = save_dir + ".tmp"
    old_dir = save_dir + ".old"

    # 1) 임시 폴더에 가중치 쓰기 (mlx 이름, mlx_vlm.convert 와 같은 형식)
    if os.path.isdir(temp_dir):
        shutil.rmtree(temp_dir)
    save_weights(temp_dir, model)

    # 2) 원본 폴더의 설정 · 토크나이저 · 채팅 템플릿 파일 복사 (원본 가중치 · 가중치 목록은 빼고)
    for file_name in os.listdir(source_dir):
        source_path = os.path.join(source_dir, file_name)
        if not os.path.isfile(source_path):
            continue
        is_weight_file = file_name.endswith(WEIGHT_FILE_SUFFIXES) or file_name == WEIGHT_INDEX_FILE
        if is_weight_file:
            continue
        shutil.copy2(source_path, os.path.join(temp_dir, file_name))

    # 3) 바꿔 끼우기 (앞 모델 → .old → 지움)
    if os.path.isdir(save_dir):
        if os.path.isdir(old_dir):
            shutil.rmtree(old_dir)
        os.rename(save_dir, old_dir)
    os.rename(temp_dir, save_dir)
    if os.path.isdir(old_dir):
        shutil.rmtree(old_dir)


#----------------------------------------------------------------------
# 이어 할 때 같아야 하는 설정 모음 (설정 지문)
# -in : args, train_count = 학습 샘플 수
# -out: fingerprint:dict
#----------------------------------------------------------------------
def make_fingerprint(args, train_count:int)->dict:
    fingerprint:dict = {"train_count": train_count}
    for key in RESUME_KEYS:
        fingerprint[key] = getattr(args, key)
    return fingerprint


#----------------------------------------------------------------------
# 체크포인트 저장 => 학습하는 가중치만 + AdamW 상태 + 진행 정보
# => 저장 폴더: out/checkpoint/
#      trainable.safetensors — 학습 중인 가중치 (얼린 임베딩은 원본 그대로라 저장 안 함)
#      optimizer.safetensors — AdamW 상태 (이동 평균 m · v, step) → 학습률 일정도 step 으로 이어짐
#      state.json            — 업데이트 번호 · 다음에 볼 데이터 위치(바퀴, 순서 안 위치) · 최고 검증 손실 · 설정 지문
# -in : out_dir, model, optimizer, state = {"update_count", "epoch", "position", "best_loss", "fingerprint"}
#----------------------------------------------------------------------
def save_checkpoint(out_dir:str, model, optimizer, state:dict):
    final_dir = os.path.join(out_dir, CHECKPOINT_DIR_NAME)
    temp_dir = final_dir + ".tmp"
    old_dir = final_dir + ".old"

    # 1) 임시 폴더에 쓰기
    if os.path.isdir(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir)
    trainable_arrays = dict(tree_flatten(model.trainable_parameters()))   # {'language_model.model.layers.0.…': ...}
    mx.save_safetensors(os.path.join(temp_dir, "trainable.safetensors"), trainable_arrays)
    optimizer_arrays = dict(tree_flatten(optimizer.state))                 # {'step': ..., '….m': ..., '….v': ...}
    mx.save_safetensors(os.path.join(temp_dir, "optimizer.safetensors"), optimizer_arrays)
    with open(os.path.join(temp_dir, "state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    # 2) 바꿔 끼우기 (앞 체크포인트 → .old → 지움)
    if os.path.isdir(final_dir):
        if os.path.isdir(old_dir):
            shutil.rmtree(old_dir)
        os.rename(final_dir, old_dir)
    os.rename(temp_dir, final_dir)
    if os.path.isdir(old_dir):
        shutil.rmtree(old_dir)


#----------------------------------------------------------------------
# 체크포인트 읽기 → 모델 · 최적화기에 되돌려 넣기
# -in : out_dir, model (select_trainable 뒤), optimizer, fingerprint = 지금 설정 지문
# -out: state:dict (없으면 assert)
#----------------------------------------------------------------------
def load_checkpoint(out_dir:str, model, optimizer, fingerprint:dict)->dict:
    checkpoint_dir = os.path.join(out_dir, CHECKPOINT_DIR_NAME)
    state_path = os.path.join(checkpoint_dir, "state.json")
    assert os.path.isfile(state_path), f'checkpoint not found:{checkpoint_dir}'

    with open(state_path, "r", encoding="utf-8") as f:
        state = json.load(f)

    # 1) 설정이 같은지 — 다르면 이어 하지 않음
    saved_fingerprint = state["fingerprint"]
    for key, value in fingerprint.items():
        assert saved_fingerprint.get(key) == value, f'설정이 체크포인트와 다름: {key} = {value} (체크포인트 {saved_fingerprint.get(key)})'

    # 2) 학습 가중치 덮어쓰기 (얼린 임베딩 · 비전은 원본 그대로)
    trainable_arrays = mx.load(os.path.join(checkpoint_dir, "trainable.safetensors"))
    model.load_weights(list(trainable_arrays.items()), strict=False)

    # 3) 최적화기 상태 — 먼저 같은 모양으로 초기화한 뒤 저장 값으로 바꿈
    optimizer.init(model.trainable_parameters())
    optimizer_arrays = mx.load(os.path.join(checkpoint_dir, "optimizer.safetensors"))
    optimizer.state = tree_unflatten(list(optimizer_arrays.items()))
    mx.eval(model.parameters(), optimizer.state)
    return state


#----------------------------------------------------------------------
# 바퀴마다 데이터 순서 — 시드로 처음에 전부 만들어 두므로 이어 해도 같은 순서
# -in : example_count = 5000, epochs = 3, seed
# -out: orders:list[list[int]]
#----------------------------------------------------------------------
def make_orders(example_count:int, epochs:int, seed:int)->list:
    rng = random.Random(seed)
    orders:list = []
    for epoch in range(epochs):
        order = list(range(example_count))
        rng.shuffle(order)
        orders.append(order)
    return orders


#----------------------------------------------------------------------
# 진행 상황 한 줄 출력 + 기록 파일에 남기기
# -in : log_file, info = {"update", "total", "epoch", "loss", "lr", "sec_per_update", "tokens_per_sec", "peak_gb", "elapsed_s", "remain_s"}
#----------------------------------------------------------------------
def report_progress(log_file, info:dict):
    print(f'[info] 업데이트 {info["update"]}/{info["total"]} (바퀴 {info["epoch"]})  손실 {info["loss"]:.4f}  '
          f'lr {info["lr"]:.2e}  {info["sec_per_update"]:.1f}초/업데이트  {info["tokens_per_sec"]:.0f}토큰/초  '
          f'최대메모리 {info["peak_gb"]:.1f}GB  경과 {info["elapsed_s"] / 60:.1f}분  남은 {info["remain_s"] / 60:.1f}분', flush=True)
    record = {"update": info["update"], "epoch": info["epoch"], "loss": round(info["loss"], 5), "lr": info["lr"],
              "sec_per_update": round(info["sec_per_update"], 2), "tokens_per_sec": round(info["tokens_per_sec"], 1),
              "peak_gb": round(info["peak_gb"], 2), "elapsed_s": round(info["elapsed_s"], 1)}
    log_file.write(json.dumps(record) + "\n")
    log_file.flush()


#----------------------------------------------------------------------
# 학습 본체
# -in : model, train_examples, valid_examples, args
# -out: best_loss:float = 가장 낮은 검증 손실
#   저장물: out/best/        ← 검증 손실 가장 낮을 때 모델 (mlx_vlm 으로 바로 서빙)
#           out/last/        ← 마지막 상태 모델
#           out/checkpoint/  ← 이어 하기용
#           out/train_log.jsonl ← 손실 · 메모리 · 속도 기록
#----------------------------------------------------------------------
def train(model, train_examples:list, valid_examples:list, args)->float:
    # 1) 업데이트 수
    total_updates = (len(train_examples) * args.epochs) // args.grad_accum
    if args.max_updates > 0:
        total_updates = min(total_updates, args.max_updates)
    assert total_updates > 0, f'total_updates is wrong (데이터가 grad_accum 보다 적음)'
    print(f'*학습 샘플 {len(train_examples)} x {args.epochs}바퀴 / 누적 {args.grad_accum} = 업데이트 {total_updates}회')

    # 2) 최적화기 — 전체 미세조정이라 weight decay 를 조금 준다 (LoRA 때는 0)
    schedule = make_schedule(learning_rate=args.lr, warmup_updates=args.warmup, total_updates=total_updates,
                             min_lr_ratio=args.min_lr_ratio)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=args.weight_decay)
    loss_and_grad = nn.value_and_grad(model, sample_loss)     # 풀어 준(학습하는) 파라미터 기울기만 계산됨
    fingerprint = make_fingerprint(args=args, train_count=len(train_examples))
    orders = make_orders(example_count=len(train_examples), epochs=args.epochs, seed=args.seed)

    #==============================================================
    # 2-1) 이어 하기 — 체크포인트의 업데이트 번호 · 데이터 위치부터
    #==============================================================
    update_count = 0
    best_loss = float("inf")
    start_epoch = 0
    start_position = 0
    log_mode = "w"                      # 새로 시작이면 기록 파일을 새로 씀
    if args.resume:
        state = load_checkpoint(out_dir=args.out, model=model, optimizer=optimizer, fingerprint=fingerprint)
        update_count = state["update_count"]
        best_loss = state["best_loss"]
        start_epoch = state["epoch"]
        start_position = state["position"]
        log_mode = "a"                  # 이어 하기면 기록 파일 뒤에 덧붙임
        print(f'*이어 하기: 업데이트 {update_count}/{total_updates} 다음부터 (바퀴 {start_epoch + 1}, '
              f'{start_position}번째 샘플), 최고 검증 손실 {best_loss:.4f}, 학습률 {float(schedule(update_count)):.2e}')
    #==============================================================

    os.makedirs(args.out, exist_ok=True)
    log_file = open(os.path.join(args.out, "train_log.jsonl"), log_mode, encoding="utf-8")

    session_start_updates = update_count    # 이번 실행에서 시작한 업데이트 번호 (남은 시간 계산용)
    grad_sum = None                     # 누적 중인 기울기
    accum_count = 0
    resume_epoch = start_epoch          # 지금 누적 중인 묶음의 첫 샘플 위치 = 끊기면 여기서 이어 함
    resume_position = start_position
    in_update = False                   # 가중치를 바꾸는 중인지 (이때 끊기면 저장하지 않음)
    window_loss = 0.0                   # 출력 주기 동안 손실 합
    window_samples = 0
    window_tokens = 0                   # 출력 주기 동안 처리한 입력 토큰 수 (속도 계산용)
    window_start = time.time()
    start_time = time.time()
    is_done = update_count >= total_updates
    mx.reset_peak_memory()

    model.train()   # gated delta 를 역전파 가능한 경로로

    #==============================================================
    # 3) 학습 반복 (바퀴 → 샘플)
    # Ctrl+C · 종료 신호(SIGTERM)면 마지막으로 끝난 업데이트 시점으로 체크포인트 저장
    #==============================================================
    try:
        for epoch in range(start_epoch, args.epochs):
            if is_done:
                break
            order = orders[epoch]
            first_position = 0
            if epoch == start_epoch:
                first_position = start_position

            for position in range(first_position, len(order)):
                # 누적 묶음의 첫 샘플이면 그 위치를 기억 (끊기면 여기부터 다시)
                if accum_count == 0:
                    resume_epoch = epoch
                    resume_position = position

                token_ids, prompt_len = train_examples[order[position]]

                # 3-1) 손실 · 기울기
                (loss, token_count), grads = loss_and_grad(model, token_ids, prompt_len)

                # 3-2) 기울기 누적
                if grad_sum is None:
                    grad_sum = grads
                else:
                    grad_sum = tree_map(mx.add, grad_sum, grads)
                mx.eval(grad_sum, loss)        # 계산 그래프가 쌓이지 않게 매 샘플 실제 계산
                accum_count += 1
                window_loss += loss.item()
                window_samples += 1
                window_tokens += len(token_ids)

                if accum_count < args.grad_accum:
                    continue

                #------------------------------------------------------------------
                # 3-3) 업데이트 — 평균 기울기 → 크기 자르기 → 가중치 갱신
                #------------------------------------------------------------------
                in_update = True
                count_for_mean = accum_count
                mean_grads = tree_map(lambda grad: grad / count_for_mean, grad_sum)
                clipped_grads, grad_norm = optim.clip_grad_norm(mean_grads, max_norm=args.clip_norm)  # 기울기 전체 크기가 clip_norm 을 넘으면 비율대로 줄임
                optimizer.update(model, clipped_grads)
                mx.eval(model.trainable_parameters(), optimizer.state)
                grad_sum = None
                accum_count = 0
                update_count += 1
                # 업데이트가 끝났으니 다음 이어 할 위치 = 바로 다음 샘플
                resume_epoch = epoch
                resume_position = position + 1
                if resume_position >= len(order):
                    resume_epoch = epoch + 1
                    resume_position = 0
                in_update = False

                #------------------------------------------------------------------
                # 3-4) 진행 상황 출력 (손실 · 속도 · 최대 메모리)
                #------------------------------------------------------------------
                is_report_time = update_count % args.report_every == 0 or update_count == total_updates
                if is_report_time:
                    elapsed = time.time() - start_time
                    window_elapsed = time.time() - window_start
                    session_updates = max(1, update_count - session_start_updates)   # 이번 실행에서 한 업데이트 수
                    info = {"update": update_count, "total": total_updates, "epoch": epoch + 1,
                            "loss": window_loss / max(1, window_samples),
                            "lr": float(schedule(update_count)),
                            "sec_per_update": window_elapsed / max(1, args.report_every),
                            "tokens_per_sec": window_tokens / max(1e-6, window_elapsed),
                            "peak_gb": mx.get_peak_memory() / 1e9,
                            "elapsed_s": elapsed,
                            "remain_s": elapsed / session_updates * (total_updates - update_count)}
                    report_progress(log_file=log_file, info=info)
                    print(f'\t기울기 크기 {grad_norm.item():.3f}', flush=True)
                    window_loss = 0.0
                    window_samples = 0
                    window_tokens = 0
                    window_start = time.time()

                #------------------------------------------------------------------
                # 3-5) 검증 → 손실이 가장 낮으면 best/ 모델 저장
                #------------------------------------------------------------------
                is_eval_time = update_count % args.eval_every == 0 or update_count == total_updates
                if is_eval_time and len(valid_examples) > 0:
                    eval_start = time.time()
                    valid_loss = evaluate(model, valid_examples)
                    eval_seconds = time.time() - eval_start
                    print(f'\t검증 손실 {valid_loss:.4f} ({len(valid_examples)}개, {eval_seconds:.0f}초)', flush=True)
                    log_file.write(json.dumps({"update": update_count, "valid_loss": round(valid_loss, 5)}) + "\n")
                    log_file.flush()
                    if valid_loss <= best_loss:
                        best_loss = valid_loss
                        save_model_dir(model=model, save_dir=os.path.join(args.out, BEST_DIR_NAME), source_dir=args.model)
                        print(f'\t최고 검증 갱신 → best/ 저장 (업데이트 {update_count})', flush=True)

                #------------------------------------------------------------------
                # 3-6) 체크포인트 — save_every 마다 (검증 뒤라 best_loss 도 최신)
                #------------------------------------------------------------------
                is_save_time = update_count % args.save_every == 0 or update_count == total_updates
                if is_save_time:
                    save_checkpoint(out_dir=args.out, model=model, optimizer=optimizer,
                                    state={"update_count": update_count, "total_updates": total_updates,
                                           "epoch": resume_epoch, "position": resume_position,
                                           "best_loss": best_loss, "fingerprint": fingerprint})
                    print(f'\t체크포인트 저장 (업데이트 {update_count})', flush=True)

                if update_count >= total_updates:
                    is_done = True
                    break

    #==============================================================
    # 끊김 — 마지막으로 끝난 업데이트 시점 저장 (누적 중이던 샘플은 이어 할 때 다시 봄)
    #==============================================================
    except KeyboardInterrupt:
        print('\n[info] 중단 신호 받음', flush=True)
        if in_update:
            # 가중치를 바꾸는 도중이면 값이 반쯤 바뀌었을 수 있어 저장하지 않음 → 앞 체크포인트에서 이어 함
            print('[info] 업데이트 도중이라 저장하지 않음 — 앞 체크포인트에서 이어 하세요', flush=True)
        elif update_count > session_start_updates:
            save_checkpoint(out_dir=args.out, model=model, optimizer=optimizer,
                            state={"update_count": update_count, "total_updates": total_updates,
                                   "epoch": resume_epoch, "position": resume_position,
                                   "best_loss": best_loss, "fingerprint": fingerprint})
            print(f'[info] 체크포인트 저장 (업데이트 {update_count}) — --resume 으로 이어 하세요', flush=True)
        else:
            print('[info] 이번 실행에서 끝난 업데이트가 없어 저장하지 않음', flush=True)
        log_file.close()
        return best_loss
    #==============================================================

    # 4) 마지막 상태도 저장
    save_model_dir(model=model, save_dir=os.path.join(args.out, LAST_DIR_NAME), source_dir=args.model)
    log_file.close()
    elapsed_time = "{:.2f}".format((time.time() - start_time) / 60)
    print(f'*학습 끝: {elapsed_time}분, 최고 검증 손실 {best_loss:.4f}, 최대메모리 {mx.get_peak_memory() / 1e9:.1f}GB')
    return best_loss


#######################################################################################################
# 실행
#######################################################################################################
def main():
    parser = argparse.ArgumentParser(description="RAG 답변 생성 전체 미세조정 SFT (mlx-vlm)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="원본 bf16 모델 폴더")
    parser.add_argument("--data", default=os.path.join(HERE, "out-s2b"), help="train.jsonl · valid.jsonl 폴더")
    parser.add_argument("--out", default=os.path.join(HERE, "models", "qwen35-2b-rag-s2b"), help="모델 저장 폴더")
    parser.add_argument("--lr", type=float, default=1e-5, help="최고 학습률 (소형 모델 전체 미세조정 보통 5e-6 ~ 2e-5)")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="마지막 학습률 = lr × 이 값")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW 가중치 감쇠 (0~0.1)")
    parser.add_argument("--warmup", type=int, default=30, help="처음 몇 업데이트 동안 학습률을 0 에서 올림")
    parser.add_argument("--grad-accum", type=int, default=16, help="샘플 몇 개 기울기를 모아 한 번 업데이트 (= 배치 효과)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--clip-norm", type=float, default=1.0, help="기울기 전체 크기 상한 (튀는 업데이트 막기)")
    parser.add_argument("--max-seq-length", type=int, default=4096, help="이보다 긴 샘플은 건너뜀 (자르지 않음)")
    parser.add_argument("--max-updates", type=int, default=0, help="이 횟수만 업데이트하고 멈춤 (시험용)")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--valid-limit", type=int, default=0, help="검증에 쓸 샘플 수 (0=전부)")
    parser.add_argument("--eval-every", type=int, default=50, help="업데이트 몇 번마다 검증")
    parser.add_argument("--report-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=50, help="업데이트 몇 번마다 체크포인트 저장 (out/checkpoint)")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--resume", action="store_true", help="out/checkpoint 에서 이어 하기 (설정이 같아야 함)")
    # [bong][2026-12-12] 기울기 체크포인팅 (1=켬 · 0=끔). 켜면 메모리 ↓ 속도 약간 ↓
    parser.add_argument("--grad-checkpoint", type=int, default=1, help="1=층마다 기울기 체크포인팅 켬 (메모리 절약), 0=끔")
    args = parser.parse_args()

    # 종료 신호(kill · 창 닫기)도 Ctrl+C 와 똑같이 처리 → 체크포인트 저장 후 끝냄
    def handle_terminate(signal_number, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, handle_terminate)

    print('=' * 80)
    mx.random.seed(args.seed)
    random.seed(args.seed)

    # 1) 모델 불러오기
    start_time = time.time()
    model, processor = load(args.model)
    tokenizer = processor
    if hasattr(processor, "tokenizer"):
        tokenizer = processor.tokenizer      # VLM processor 는 tokenizer 를 안에 들고 있음
    print(f'*모델 {args.model} 로드 {time.time() - start_time:.1f}초, 메모리 {mx.get_active_memory() / 1e9:.1f}GB')

    # 2) 데이터 → 토큰
    train_rows = read_jsonl(os.path.join(args.data, "train.jsonl"), limit=args.train_limit)
    valid_rows = read_jsonl(os.path.join(args.data, "valid.jsonl"), limit=args.valid_limit)
    train_examples, train_skipped = prepare_examples(tokenizer, train_rows, args.max_seq_length)
    valid_examples, valid_skipped = prepare_examples(tokenizer, valid_rows, args.max_seq_length)
    print(f'*학습 {len(train_examples)} (긴 것 건너뜀 {train_skipped}) · 검증 {len(valid_examples)} (건너뜀 {valid_skipped})')

    # 3) 학습할 부분만 풀기
    trainable_count, frozen_count = select_trainable(model)
    print(f'*학습 파라미터 {trainable_count / 1e6:.1f}M · 얼린 파라미터 {frozen_count / 1e6:.1f}M')

    #==============================================================
    # [bong][2026-12-12] 3-1) 기울기 체크포인팅 (--grad-checkpoint 1 일 때)
    # => Qwen3_5DecoderLayer 클래스 전체의 __call__ 을 체크포인트 판으로 바꿈 (24층 모두 적용)
    #==============================================================
    if args.grad_checkpoint == 1:
        enable_gradient_checkpointing(model.language_model.model.layers)
        print(f'*기울기 체크포인팅 켬 (층 {len(model.language_model.model.layers)}개)')
    #==============================================================

    # 4) 설정 남기기 (이어 하기면 첫 실행 설정 파일을 그대로 둠)
    os.makedirs(args.out, exist_ok=True)
    settings_name = "train_settings.json"
    if args.resume:
        settings_name = "train_settings_resume.json"
    with open(os.path.join(args.out, settings_name), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "train_count": len(train_examples), "valid_count": len(valid_examples),
                   "trainable_params": trainable_count, "frozen_params": frozen_count}, f, ensure_ascii=False, indent=2)

    # 5) 학습
    train(model, train_examples, valid_examples, args)
    print('=' * 80)


if __name__ == "__main__":
    main()
