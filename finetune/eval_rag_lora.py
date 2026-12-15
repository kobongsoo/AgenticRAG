#----------------------------------------------------------------------
# RAG LoRA 평가 — 원본 모델과 학습한 모델(어댑터)을 같은 문제로 비교
# - 설치 : ~/mlx/.venv (mlx-vlm 0.8.0) 그대로 씀
# - 실행 : (AgenticRAG 폴더에서)
#     원본 : ~/mlx/.venv/bin/python -I -u finetune/eval_rag_lora.py run --label base
#     학습 : ~/mlx/.venv/bin/python -I -u finetune/eval_rag_lora.py run --label rag-l8 --adapter finetune/adapters/rag-l8
#     채점 : ~/mlx/.venv/bin/python -I finetune/eval_rag_lora.py score --labels base rag-l8
# - 결과 : finetune/eval/<label>/loss.json · answers.jsonl, finetune/eval/report.json · judge_input.jsonl
#
# 하는 일
#   run   1) 검증 손실 — 학습 때와 같은 valid 앞 40개, 같은 계산(train_rag_lora.evaluate)
#         2) test 답 생성 — 운영처럼 thinking 끔, 탐욕 생성(temperature 0)
#   score 자동 채점 — 거절 정확도, [E#] 인용(형식 · 정답 근거 맞힘 · 방해 근거 인용), 문장별 인용, 참고 답과 글자 겹침
#         + 정답 여부를 사람/Claude 가 판정할 수 있게 judge_input.jsonl (A/B 를 섞어서 어느 모델인지 감춤)
#
# 주의
#   - 어댑터는 학습 때와 똑같이 get_peft_model 로 LoRA 층을 붙이고 값을 읽는다 (adapter_config.json 의 keys · rank · scale)
#   - 학습 데이터(finetune/out)는 공개 저장소에 올리지 않으므로 결과 폴더(finetune/eval)도 .gitignore 에 넣는다
#----------------------------------------------------------------------
import argparse
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))            # AgenticRAG/finetune
sys.path.insert(0, HERE)                                      # -I 로 실행해도 train_rag_lora 를 불러오려고


#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
DEFAULT_MODEL = "mlx-community/Qwen3.6-35B-A3B-4bit"
REFUSAL_TEXT = "제공된 문서에서 해당 내용을 찾을 수 없습니다."   # 운영 g2 프롬프트의 거절 문장 (arag_generate)
MAX_ANSWER_TOKENS = 800                                       # 답 최대 길이 (학습 정답은 대부분 300 토큰 아래)
CITATION_PATTERN = re.compile(r"\[E(\d+)\]")                  # [E1] · [E12] 같은 인용
REFUSE_KINDS = ["refuse_dropped", "refuse_unanswerable"]      # 거절이 정답인 샘플 종류
JUDGE_SEED = 20261204                                         # A/B 섞는 순서 고정용


#----------------------------------------------------------------------
# jsonl 읽기 / 쓰기
# -in : path = 'finetune/out/test.jsonl'
# -out: rows:list[dict]
#----------------------------------------------------------------------
def read_jsonl(path:str)->list:
    rows:list = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path:str, rows:list):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


#----------------------------------------------------------------------
# 모델에 학습한 LoRA 어댑터 붙이기 => 학습 때와 같은 층 · rank · 배율로 LoRA 층을 만들고 값을 읽는다
# -in : model = mlx_vlm 모델, adapter_dir = 'finetune/adapters/rag-l8'
# -out: 없음 (model 이 바뀜)
#----------------------------------------------------------------------
def attach_adapter(model, adapter_dir:str):
    from mlx_vlm.trainer.peft import get_peft_model     # 학습 스크립트와 같은 함수

    assert os.path.isdir(adapter_dir), f'adapter_dir is wrong'

    # 1) 어댑터 설정 읽기
    with open(os.path.join(adapter_dir, "adapter_config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    lora = config["lora_parameters"]
    rank = lora["rank"]
    alpha = lora["scale"] * rank                        # 저장된 scale = alpha / rank → alpha 로 되돌림

    # 2) LoRA 층 붙이기 (dropout 0 — 평가라 끔)
    get_peft_model(model, linear_layers=lora["keys"], rank=rank, alpha=alpha, dropout=0.0)

    # 3) 학습한 값 읽기 (LoRA 값만 들어 있으니 strict=False)
    model.load_weights(os.path.join(adapter_dir, "adapters.safetensors"), strict=False)
    print(f'*어댑터 {adapter_dir}: LoRA 층 {len(lora["keys"])}개, rank {rank}, alpha {alpha}')


#----------------------------------------------------------------------
# 답 하나 생성 => 운영과 같은 프롬프트(system+user, thinking 끔) 뒤를 탐욕 생성
# -in : model, processor, tokenizer, messages = [system, user, (assistant)]
# -out: answer:str, token_count:int, seconds:float
#----------------------------------------------------------------------
def generate_answer(model, processor, tokenizer, messages:list):
    from mlx_vlm import generate

    # 1) 프롬프트 글 (학습 때 encode_sample 과 같은 모양)
    prompt_text = tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)

    # 2) 앞 샘플의 rope 위치 캐시 지우기 (손실 계산 때 남은 값이 있을 수 있음)
    model.language_model._position_ids = None
    model.language_model._rope_deltas = None

    # 3) 생성 (temperature 0 = 늘 가장 확률 높은 토큰 → 다시 돌려도 같은 답)
    start_time = time.time()
    result = generate(model, processor, prompt_text, max_tokens=MAX_ANSWER_TOKENS, temperature=0.0, verbose=False)
    seconds = time.time() - start_time

    # 4) 혹시 남은 think 표시 · 끝 표시 지우기
    answer = result.text
    answer = answer.replace("<think>", "").replace("</think>", "").replace("<|im_end|>", "")
    answer = answer.strip()
    token_count = getattr(result, "generation_tokens", 0)
    return answer, token_count, seconds


#----------------------------------------------------------------------
# run => 한 모델(원본 또는 어댑터)의 검증 손실 + test 답 생성
# -in : args.label = 'base', args.adapter = '' 이면 원본
#----------------------------------------------------------------------
def run(args):
    import mlx.core as mx
    from mlx_vlm import load
    import train_rag_lora as trainer                    # 학습 스크립트의 손실 계산 그대로 씀

    out_dir = os.path.join(args.out, args.label)
    os.makedirs(out_dir, exist_ok=True)
    print('=' * 80)

    # 1) 모델 불러오기 (+ 어댑터)
    start_time = time.time()
    model, processor = load(args.model)
    tokenizer = processor
    if hasattr(processor, "tokenizer"):
        tokenizer = processor.tokenizer
    if args.adapter != "":
        attach_adapter(model, args.adapter)
    model.eval()
    print(f'*모델 로드 {time.time() - start_time:.1f}초, 메모리 {mx.get_active_memory() / 1e9:.1f}GB')

    # 2) 검증 손실 — 학습 때와 같은 40개 · 같은 길이 제한
    valid_rows = trainer.read_jsonl(os.path.join(args.data, "valid.jsonl"), limit=args.valid_limit)
    valid_examples, valid_skipped = trainer.prepare_examples(tokenizer, valid_rows, args.max_seq_length)
    start_time = time.time()
    valid_loss = trainer.evaluate(model, valid_examples)
    model.eval()                                        # evaluate 가 끝에 train() 으로 돌려놓아서 다시 끔
    print(f'*검증 손실 {valid_loss:.4f} ({len(valid_examples)}개, {time.time() - start_time:.0f}초)')
    with open(os.path.join(out_dir, "loss.json"), "w", encoding="utf-8") as f:
        json.dump({"label": args.label, "adapter": args.adapter, "valid_loss": valid_loss,
                   "valid_count": len(valid_examples), "valid_skipped": valid_skipped}, f, ensure_ascii=False, indent=2)
    if args.loss_only:
        return

    # 3) test 답 생성
    test_rows = read_jsonl(os.path.join(args.data, "test.jsonl"))
    meta_rows = read_jsonl(os.path.join(args.data, "meta_test.jsonl"))
    assert len(test_rows) == len(meta_rows), f'test/meta count is wrong'
    if args.test_limit > 0:
        test_rows = test_rows[:args.test_limit]
        meta_rows = meta_rows[:args.test_limit]

    answers:list = []
    start_time = time.time()
    for index, row in enumerate(test_rows):
        meta = meta_rows[index]
        answer, token_count, seconds = generate_answer(model, processor, tokenizer, row["messages"])
        answers.append({"qid": meta["qid"], "kind": meta["kind"], "answer": answer,
                        "tokens": token_count, "seconds": round(seconds, 1)})
        print(f'[info] {index + 1}/{len(test_rows)} {meta["qid"]} ({meta["kind"]}) {token_count}토큰 {seconds:.1f}초',
              flush=True)
    write_jsonl(os.path.join(out_dir, "answers.jsonl"), answers)
    print(f'*답 생성 끝: {len(answers)}개, {(time.time() - start_time) / 60:.1f}분')
    print('=' * 80)


#----------------------------------------------------------------------
# 답 글을 문장으로 나누기 => 마침표 · 물음표 · 느낌표 · 줄바꿈 기준 (목록 줄도 한 문장으로 봄)
# -in : text = '... 합니다 [E1]. 또 ... [E2].'
# -out: sentences:list[str] (인용만 있는 조각 · 빈 조각은 뺌)
#----------------------------------------------------------------------
def split_sentences(text:str)->list:
    sentences:list = []
    pieces = re.split(r"(?<=[.!?。])\s+|\n+", text)
    for piece in pieces:
        piece = piece.strip()
        without_citation = CITATION_PATTERN.sub("", piece).strip(" .,-*·")
        if len(without_citation) < 2:
            # 바로 앞 문장 뒤에 떨어져 나온 인용 조각이면 앞 문장에 붙임
            if len(sentences) > 0 and CITATION_PATTERN.search(piece):
                sentences[-1] = sentences[-1] + " " + piece
            continue
        sentences.append(piece)
    return sentences


#----------------------------------------------------------------------
# 글자 bigram F1 => 참고 답과 얼마나 같은 내용을 썼는지 대략 (인용 · 공백 빼고)
# -in : prediction = 모델 답, reference = 참고 정답
# -out: f1:float (0~1)
#----------------------------------------------------------------------
def char_bigram_f1(prediction:str, reference:str)->float:
    # 1) 인용 · 공백 지우기
    prediction = re.sub(r"\s+", "", CITATION_PATTERN.sub("", prediction))
    reference = re.sub(r"\s+", "", CITATION_PATTERN.sub("", reference))

    # 2) 글자 2개씩 묶음 세기
    prediction_counts:dict = {}
    for index in range(len(prediction) - 1):
        bigram = prediction[index:index + 2]
        prediction_counts[bigram] = prediction_counts.get(bigram, 0) + 1
    reference_counts:dict = {}
    for index in range(len(reference) - 1):
        bigram = reference[index:index + 2]
        reference_counts[bigram] = reference_counts.get(bigram, 0) + 1

    # 3) 겹치는 수 → 정밀도 · 재현율 · F1
    overlap = 0
    for bigram, count in prediction_counts.items():
        overlap += min(count, reference_counts.get(bigram, 0))
    prediction_total = max(1, len(prediction) - 1)
    reference_total = max(1, len(reference) - 1)
    if overlap == 0:
        return 0.0
    precision = overlap / prediction_total
    recall = overlap / reference_total
    return 2 * precision * recall / (precision + recall)


#----------------------------------------------------------------------
# [bong][2026-12-14] 답 첫 줄 '근거: E2, E4' 떼기 => "근거 먼저 고르기" 학습본 채점용 (SFT 3차)
#   => arag_core.textutil.split_evidence_line 과 같은 규칙 (이 스크립트는 ~/mlx/.venv 로 돌아 arag_core 를 못 불러옴)
# -in : text = '근거: E2\n휴가는 … [E2].'
# -out: selected:list|None ('근거: 없음' 이면 [], 근거 줄이 없으면 None), body:str
#----------------------------------------------------------------------
EVIDENCE_LINE_PATTERN = re.compile(r"^\s*근거\s*[:：]\s*(.*)$")


def split_evidence_line(text:str):
    first_line, separator, rest = (text or "").partition("\n")
    match = EVIDENCE_LINE_PATTERN.match(first_line)
    if match is None:
        return None, text
    selected:list = []
    for eid in re.findall(r"E\d+", match.group(1)):
        if eid not in selected:
            selected.append(eid)
    return selected, rest.strip()


#----------------------------------------------------------------------
# 답 하나 자동 채점
# -in : answer = 모델 답, meta = meta_test 행, reference = 참고 정답
# -out: result:dict (is_refusal · refusal_ok · cited · gold_hit · wrong_cites · uncited_sentences · f1 ...)
#----------------------------------------------------------------------
def score_one(answer:str, meta:dict, reference:str)->dict:
    # [bong][2026-12-14] 0) 근거 먼저 고르기 줄이 있으면 떼고, 고른 번호가 맞는지 따로 셈 (참고 답도 같은 줄을 뗌)
    selected, answer = split_evidence_line(answer)
    _, reference = split_evidence_line(reference)
    selection_exact = None                                    # 근거 줄이 없는 모델은 None
    if selected is not None:
        expected:list = []                                     # 거절 문제는 '없음' 이 정답
        if meta["kind"] not in REFUSE_KINDS:
            expected = list(meta["gold_eids"])
        selection_exact = sorted(selected) == sorted(expected)

    # 1) 거절했는지 (공백 차이는 무시하고 거절 문장이 들어 있으면 거절로 봄)
    compact_answer = re.sub(r"\s+", "", answer)
    compact_refusal = re.sub(r"\s+", "", REFUSAL_TEXT)
    is_refusal = compact_refusal.rstrip(".") in compact_answer
    should_refuse = meta["kind"] in REFUSE_KINDS
    refusal_ok = is_refusal == should_refuse

    # 2) 인용 번호 모으기
    cited:list = []
    for match in CITATION_PATTERN.finditer(answer):
        eid = "E" + match.group(1)
        if eid not in cited:
            cited.append(eid)
    evidence_eids = list(meta["evidence_units"].values())      # 이 문제에 실제로 준 근거 번호들
    gold_eids = meta["gold_eids"]

    # 3) 인용 검사 — 없는 번호 · 방해 근거(정답 근거가 아닌 것) 인용 · 정답 근거 맞힘
    invalid_cites:list = []            # 준 근거에 없는 번호 (지어낸 인용)
    wrong_cites:list = []              # 준 근거지만 정답 근거가 아닌 것 (방해 근거)
    for eid in cited:
        if eid not in evidence_eids:
            invalid_cites.append(eid)
        elif eid not in gold_eids:
            wrong_cites.append(eid)
    gold_hit = False
    for eid in cited:
        if eid in gold_eids:
            gold_hit = True
            break

    # 4) 문장마다 인용이 있는지 (거절 답은 검사 안 함)
    sentences = split_sentences(answer)
    uncited_sentences = 0
    if not is_refusal:
        for sentence in sentences:
            if not CITATION_PATTERN.search(sentence):
                uncited_sentences += 1

    # 5) 참고 답과 겹침 (답해야 하는 문제만 의미 있음)
    f1 = char_bigram_f1(answer, reference)

    return {"qid": meta["qid"], "kind": meta["kind"], "should_refuse": should_refuse, "is_refusal": is_refusal,
            "refusal_ok": refusal_ok, "cited": cited, "gold_eids": gold_eids, "gold_hit": gold_hit,
            "invalid_cites": invalid_cites, "wrong_cites": wrong_cites, "sentence_count": len(sentences),
            "uncited_sentences": uncited_sentences, "f1": round(f1, 3), "answer_chars": len(answer),
            "selected": selected, "selection_exact": selection_exact}       # [bong][2026-12-14]


#----------------------------------------------------------------------
# 한 모델의 채점 결과 묶어서 요약
# -in : results = score_one 결과들
# -out: summary:dict
#----------------------------------------------------------------------
def summarize(results:list)->dict:
    answer_items:list = []      # 답해야 하는 문제
    refuse_items:list = []      # 거절해야 하는 문제
    for result in results:
        if result["should_refuse"]:
            refuse_items.append(result)
        else:
            answer_items.append(result)

    # 1) 거절 — 해야 할 때 했는지 / 하지 말아야 할 때 안 했는지
    refused_correctly = 0
    for result in refuse_items:
        if result["is_refusal"]:
            refused_correctly += 1
    refused_wrongly = 0
    for result in answer_items:
        if result["is_refusal"]:
            refused_wrongly += 1

    # 2) 답한 문제의 인용 (거절해 버린 것은 빼고)
    answered:list = []
    for result in answer_items:
        if not result["is_refusal"]:
            answered.append(result)
    gold_hit = 0; with_wrong = 0; with_invalid = 0; no_cite = 0
    total_sentences = 0; uncited_sentences = 0; f1_sum = 0.0
    for result in answered:
        if result["gold_hit"]:
            gold_hit += 1
        if len(result["wrong_cites"]) > 0:
            with_wrong += 1
        if len(result["invalid_cites"]) > 0:
            with_invalid += 1
        if len(result["cited"]) == 0:
            no_cite += 1
        total_sentences += result["sentence_count"]
        uncited_sentences += result["uncited_sentences"]
        f1_sum += result["f1"]

    answered_count = max(1, len(answered))

    # [bong][2026-12-14] 근거 먼저 고르기 — 첫 줄 번호가 정답 근거와 똑같은 비율 (근거 줄을 쓴 답만)
    line_total = 0; line_exact = 0
    for result in results:
        if result["selection_exact"] is not None:
            line_total += 1
            if result["selection_exact"]:
                line_exact += 1

    return {
        "evidence_line_total": line_total, "evidence_line_exact": line_exact,
        "refuse_total": len(refuse_items), "refused_correctly": refused_correctly,
        "answer_total": len(answer_items), "refused_wrongly": refused_wrongly,
        "answered": len(answered), "gold_hit": gold_hit, "with_wrong_cites": with_wrong,
        "with_invalid_cites": with_invalid, "no_cite": no_cite,
        "sentence_total": total_sentences, "uncited_sentences": uncited_sentences,
        "mean_f1": round(f1_sum / answered_count, 3),
    }


#----------------------------------------------------------------------
# score => 여러 모델 답을 자동 채점하고, 정답 판정용 묶음(judge_input.jsonl) 만들기
# -in : args.labels = ['base', 'rag-l8']
#----------------------------------------------------------------------
def score(args):
    # 1) 문제 · 참고 답 · 메타 읽기
    test_rows = read_jsonl(os.path.join(args.data, "test.jsonl"))
    meta_rows = read_jsonl(os.path.join(args.data, "meta_test.jsonl"))
    reference_by_qid:dict = {}
    question_by_qid:dict = {}
    meta_by_qid:dict = {}
    for index, row in enumerate(test_rows):
        # 같은 질문이 "답하기"와 "정답 근거 빼고 거절하기"로 두 번 들어 있어서 qid + 종류를 키로 씀
        qid = meta_rows[index]["qid"] + "|" + meta_rows[index]["kind"]
        reference_by_qid[qid] = split_evidence_line(row["messages"][2]["content"])[1]   # [bong][2026-12-14] 참고 답의 근거 줄도 뗌
        question_by_qid[qid] = row["messages"][1]["content"]     # 근거 + 질문 (운영 user 글)
        meta_by_qid[qid] = meta_rows[index]

    # 2) 모델마다 자동 채점
    report:dict = {}
    answers_by_label:dict = {}
    for label in args.labels:
        answers = read_jsonl(os.path.join(args.out, label, "answers.jsonl"))
        loss_path = os.path.join(args.out, label, "loss.json")
        results:list = []
        answer_by_qid:dict = {}
        for item in answers:
            qid = item["qid"] + "|" + item["kind"]        # 위와 같은 키 (qid + 종류)
            answer_by_qid[qid] = split_evidence_line(item["answer"])[1]   # [bong][2026-12-14] 판정자에게는 근거 줄 뗀 답
            results.append(score_one(item["answer"], meta_by_qid[qid], reference_by_qid[qid]))
        answers_by_label[label] = answer_by_qid
        summary = summarize(results)
        if os.path.exists(loss_path):
            with open(loss_path, "r", encoding="utf-8") as f:
                summary["valid_loss"] = json.load(f)["valid_loss"]
        report[label] = {"summary": summary, "items": results}
        print(f'*{label}: {json.dumps(summary, ensure_ascii=False)}')

    # 3) 판정 결과(judge.jsonl)가 있으면 모델별 정답 수 합치기
    judge_path = os.path.join(args.out, "judge.jsonl")
    key_path = os.path.join(args.out, "judge_key.jsonl")
    if os.path.exists(judge_path) and os.path.exists(key_path):
        merge_judge(report, judge_path, key_path)

    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 4) 판정용 묶음 — 답해야 하는 문제만, 두 모델 답을 A/B 로 섞어서 (어느 모델인지 감춤)
    if len(args.labels) == 2 and not os.path.exists(key_path):
        make_judge_input(args, answers_by_label, question_by_qid, reference_by_qid, meta_by_qid)


#----------------------------------------------------------------------
# 판정용 묶음 만들기 => judge_input.jsonl (판정자가 봄) + judge_key.jsonl (A/B 가 어느 모델인지, 판정자는 안 봄)
#----------------------------------------------------------------------
def make_judge_input(args, answers_by_label:dict, question_by_qid:dict, reference_by_qid:dict, meta_by_qid:dict):
    shuffler = random.Random(JUDGE_SEED)
    first_label = args.labels[0]
    second_label = args.labels[1]
    judge_rows:list = []
    key_rows:list = []
    for qid, meta in meta_by_qid.items():
        if meta["kind"] in REFUSE_KINDS:
            continue                                     # 거절 문제는 자동 채점으로 충분
        if qid not in answers_by_label[first_label] or qid not in answers_by_label[second_label]:
            continue
        # 동전 던지기로 A/B 자리 정하기
        if shuffler.random() < 0.5:
            label_a = first_label
            label_b = second_label
        else:
            label_a = second_label
            label_b = first_label
        judge_rows.append({"qid": qid, "user_content": question_by_qid[qid], "reference": reference_by_qid[qid],
                           "answer_a": answers_by_label[label_a][qid], "answer_b": answers_by_label[label_b][qid]})
        key_rows.append({"qid": qid, "a": label_a, "b": label_b})
    write_jsonl(os.path.join(args.out, "judge_input.jsonl"), judge_rows)
    write_jsonl(os.path.join(args.out, "judge_key.jsonl"), key_rows)
    print(f'*판정용 묶음 {len(judge_rows)}개 → {os.path.join(args.out, "judge_input.jsonl")}')


#----------------------------------------------------------------------
# 판정 결과 합치기 => judge.jsonl 한 줄 = {"qid":..,"a":"correct|partial|wrong","b":..,"note":..}
#----------------------------------------------------------------------
def merge_judge(report:dict, judge_path:str, key_path:str):
    key_by_qid:dict = {}
    for row in read_jsonl(key_path):
        key_by_qid[row["qid"]] = row
    counts:dict = {}
    for label in report:
        counts[label] = {"correct": 0, "partial": 0, "wrong": 0}
    for row in read_jsonl(judge_path):
        key = key_by_qid.get(row["qid"])
        if key is None:
            continue
        for side in ["a", "b"]:
            label = key[side]
            verdict = row.get(side, "")
            if label in counts and verdict in counts[label]:
                counts[label][verdict] += 1
    for label in counts:
        report[label]["summary"]["judge"] = counts[label]
        print(f'*{label} 정답 판정: {counts[label]}')


#----------------------------------------------------------------------
# 시작
#----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="RAG LoRA 평가 (원본 vs 어댑터)")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="검증 손실 + test 답 생성")
    run_parser.add_argument("--label", required=True, help="결과 폴더 이름 (예: base, rag-l8)")
    run_parser.add_argument("--adapter", default="", help="어댑터 폴더 (비우면 원본 모델)")
    run_parser.add_argument("--model", default=DEFAULT_MODEL)
    run_parser.add_argument("--valid-limit", type=int, default=40, help="학습 때 검증과 같은 수")
    run_parser.add_argument("--max-seq-length", type=int, default=3100)
    run_parser.add_argument("--test-limit", type=int, default=0, help="test 앞 몇 개만 (0=전부)")
    run_parser.add_argument("--loss-only", action="store_true", help="검증 손실만 재고 끝냄")

    score_parser = sub.add_parser("score", help="자동 채점 + 판정용 묶음")
    score_parser.add_argument("--labels", nargs="+", required=True)

    for each_parser in [run_parser, score_parser]:
        each_parser.add_argument("--data", default=os.path.join(HERE, "out"))
        each_parser.add_argument("--out", default=os.path.join(HERE, "eval"))

    args = parser.parse_args()
    if args.command == "run":
        run(args)
    elif args.command == "score":
        score(args)


if __name__ == "__main__":
    main()
