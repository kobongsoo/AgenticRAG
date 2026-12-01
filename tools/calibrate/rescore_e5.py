#----------------------------------------------------------------------
# AC 코사인을 e5-small-ko 로 다시 재기 — DecideRAG 와 같은 잣대로 비교하려고 (정답률 개선 7회차)
# - 사실 F1 은 이미 판정한 값(eval/runs/<이름>.ac.json)을 그대로 쓰고, 코사인만 e5 로 바꾼다
# - e5 계산 방식은 DecideRAG eval/ac.py 와 같다
#     => 답 · 정답 둘 다 "query: " 접두 (대칭 비교), 패딩 뺀 평균 → 길이 1 정규화 → 내적 = 코사인
# - 설치 : uv venv e5env && uv pip install --python e5env/bin/python onnxruntime tokenizers numpy
#          (AgenticRAG .venv 에는 넣지 않음 — 평가 전용)
# - 실행 : cd AgenticRAG && <e5env>/bin/python tools/calibrate/rescore_e5.py r5base r7 r8
# - 결과 : eval/runs/<이름>.ac_e5.json · 화면에 실행별 AC(BGE) · AC(e5) 와 짝지은 차이
#----------------------------------------------------------------------
import json
import os
import random
import sys

import numpy as np                 # pip install numpy
import onnxruntime as ort          # pip install onnxruntime
from tokenizers import Tokenizer   # pip install tokenizers

AGENTIC_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
E5_DIR = os.path.join(AGENTIC_ROOT, "models", "e5-small-ko")            # 사용자가 복사해 둔 e5 ONNX
RUNS_DIR = os.path.join(AGENTIC_ROOT, "eval", "runs")
EVALSET_PATH = os.path.join(AGENTIC_ROOT, "dataset", "eval", "evalset_v2.jsonl")
SPLIT_PATH = os.path.join(RUNS_DIR, "split.json")                       # 보정용 30% · 측정용 70% 나눔

QUERY_PREFIX = "query: "    # e5 규약 접두 (DecideRAG 와 같게 둘 다 query)
MAX_LEN = 512               # e5 최대 토큰 수
W_FACT = 0.75               # AC 사실 F1 비중 (evaluate.py 와 같음)
W_SIM = 0.25                # AC 코사인 비중
BOOT_ROUNDS = 5000          # 부트스트랩 반복 수


#######################################################################################################
# e5 ONNX 임베더
#######################################################################################################
class E5Embedder:
    #------------------------------------------------------------------
    # 모델 · 토크나이저 불러오기
    # -in : model_dir = 'AgenticRAG/models/e5-small-ko' (model.onnx · tokenizer.json 이 있는 폴더)
    #------------------------------------------------------------------
    def __init__(self, model_dir:str):
        assert os.path.isfile(os.path.join(model_dir, "model.onnx")), f'model_dir is wrong:{model_dir}'
        self.tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))   # 토크나이저
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(os.path.join(model_dir, "model.onnx"), sess_options=session_options,
                                            providers=["CPUExecutionProvider"])          # 맥북 CPU
        self.input_names = set()                                                        # 모델이 받는 입력 이름
        for model_input in self.session.get_inputs():
            self.input_names.add(model_input.name)

    #------------------------------------------------------------------
    # 문장 목록 → 길이 1 벡터 (배치 안 최장 길이로 패딩 → 추론 → 패딩 뺀 평균 → 정규화)
    # -in : texts = ['답 글', ...]
    # -option : batch = 한 번에 넣을 문장 수 (default=16)
    # -out: vectors:np.ndarray = (문장 수, 384)
    #------------------------------------------------------------------
    def embed(self, texts:list, batch:int=16)->np.ndarray:
        assert len(texts) > 0, f'texts is empty'
        outputs:list = []
        for start in range(0, len(texts), batch):
            # 1) 토큰화 (접두 붙이고, 최대 길이에서 자름)
            encodings = []
            for text in texts[start:start + batch]:
                encodings.append(self.tokenizer.encode(QUERY_PREFIX + text, add_special_tokens=True))
            lengths = []
            for encoding in encodings:
                lengths.append(min(len(encoding.ids), MAX_LEN))
            width = max(lengths)

            # 2) 패딩한 입력 만들기
            input_ids = np.zeros((len(encodings), width), dtype=np.int64)
            attention_mask = np.zeros((len(encodings), width), dtype=np.int64)
            for row_no, encoding in enumerate(encodings):
                input_ids[row_no, :lengths[row_no]] = encoding.ids[:lengths[row_no]]
                attention_mask[row_no, :lengths[row_no]] = encoding.attention_mask[:lengths[row_no]]
            feeds_all = {"input_ids": input_ids, "attention_mask": attention_mask,
                         "token_type_ids": np.zeros_like(input_ids)}
            feeds = {}
            for name, value in feeds_all.items():            # 모델이 받는 입력만 넘김
                if name in self.input_names:
                    feeds[name] = value

            # 3) 추론 → 패딩 뺀 평균 → 길이 1 로
            hidden = self.session.run(None, feeds)[0]          # (배치, 길이, 384)
            mask = attention_mask.astype(np.float32)[:, :, None]
            mean_vectors = (hidden * mask).sum(1) / np.clip(mask.sum(1), 1e-9, None)
            norms = np.clip(np.linalg.norm(mean_vectors, axis=1, keepdims=True), 1e-9, None)
            outputs.append(mean_vectors / norms)
        return np.vstack(outputs).astype(np.float32)


#----------------------------------------------------------------------
# jsonl 읽기
# -in : path = 파일 경로
# -out: rows:list = 줄마다 dict
#----------------------------------------------------------------------
def read_jsonl(path:str)->list:
    rows:list = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


#----------------------------------------------------------------------
# 한 실행의 AC 를 e5 코사인으로 다시 계산
# -in : name = 'r8', embedder = E5Embedder, references = {id: 정답 글}
# -out: per_item:dict = {id: {type, f1, cos_bge, cos_e5, ac_bge, ac_e5}}
#----------------------------------------------------------------------
def rescore(name:str, embedder:E5Embedder, references:dict)->dict:
    # 1) 판정 결과(F1 · BGE 코사인)와 답 글
    with open(os.path.join(RUNS_DIR, f'{name}.ac.json'), encoding="utf-8") as file:
        scored_items = json.load(file)["items"]
    answers:dict = {}
    for row in read_jsonl(os.path.join(RUNS_DIR, f'{name}.jsonl')):
        answers[row["id"]] = row["answer"]

    # 2) 답 · 정답 임베딩 → 코사인(내적)
    item_ids = sorted(scored_items.keys())
    answer_texts = [answers[item_id] for item_id in item_ids]            # 답 글 목록
    reference_texts = [references[item_id] for item_id in item_ids]      # 정답 글 목록
    answer_vectors = embedder.embed(answer_texts)
    reference_vectors = embedder.embed(reference_texts)
    cosines = (answer_vectors * reference_vectors).sum(1).tolist()

    # 3) 문항별 AC (F1 은 그대로)
    per_item:dict = {}
    for item_id, cosine in zip(item_ids, cosines):
        scored = scored_items[item_id]
        per_item[item_id] = {"type": scored["type"], "f1": scored["f1"],
                             "cos_bge": scored["cos"], "cos_e5": cosine,
                             "ac_bge": scored["ac"], "ac_e5": W_FACT * scored["f1"] + W_SIM * cosine}
    return per_item


#----------------------------------------------------------------------
# 평균
#----------------------------------------------------------------------
def mean(values:list)->float:
    assert len(values) > 0, f'values is empty'
    return sum(values) / len(values)


#----------------------------------------------------------------------
# 짝지은 부트스트랩 95% 구간 (after − before)
# -in : before · after = {id: 점수}, item_ids = 대상 문항 id
# -out: text:str = '+0.012 [-0.010, +0.035]'
#----------------------------------------------------------------------
def paired_bootstrap(before:dict, after:dict, item_ids:list)->str:
    differences:list = []
    for item_id in item_ids:
        if item_id in before and item_id in after:
            differences.append(after[item_id] - before[item_id])
    generator = random.Random(0)
    boot_means:list = []
    for _ in range(BOOT_ROUNDS):
        sample = []
        for _ in differences:
            sample.append(generator.choice(differences))
        boot_means.append(mean(sample))
    boot_means.sort()
    low = boot_means[int(BOOT_ROUNDS * 0.025)]
    high = boot_means[int(BOOT_ROUNDS * 0.975)]
    return f'{mean(differences):+.3f} [{low:+.3f}, {high:+.3f}]'


#----------------------------------------------------------------------
# 실행
#----------------------------------------------------------------------
def main():
    names = sys.argv[1:]
    assert len(names) > 0, f'names is empty (예: r5base r7 r8)'

    # 1) 정답 글 · 나눔 · 모델
    references:dict = {}
    for item in read_jsonl(EVALSET_PATH):
        references[item["id"]] = item.get("reference", "")
    with open(SPLIT_PATH, encoding="utf-8") as file:
        split = json.load(file)
    embedder = E5Embedder(E5_DIR)

    # 2) 실행별 다시 계산 · 저장 · 요약
    print('=' * 80)
    results:dict = {}
    for name in names:
        per_item = rescore(name=name, embedder=embedder, references=references)
        results[name] = per_item
        with open(os.path.join(RUNS_DIR, f'{name}.ac_e5.json'), "w", encoding="utf-8") as file:
            json.dump({"cos_model": "e5-small-ko", "items": per_item}, file, ensure_ascii=False, indent=1)
        ac_bge = mean([item["ac_bge"] for item in per_item.values()])     # 지금 잣대
        ac_e5 = mean([item["ac_e5"] for item in per_item.values()])       # DecideRAG 잣대
        cos_e5 = mean([item["cos_e5"] for item in per_item.values()])
        type_text = ""
        for type_name in ["single", "multi", "reasoning"]:
            type_scores = []
            for item in per_item.values():
                if item["type"] == type_name:
                    type_scores.append(item["ac_e5"])
            type_text += f' {type_name}:{mean(type_scores):.3f}'
        print(f'*{name}: AC(BGE) {ac_bge:.3f} · AC(e5) {ac_e5:.3f} · 코사인(e5) {cos_e5:.3f} ·{type_text}')

    # 3) 첫 실행 대비 짝지은 차이 (e5 잣대)
    base_name = names[0]
    base_scores = {item_id: item["ac_e5"] for item_id, item in results[base_name].items()}   # id → e5 AC
    for name in names[1:]:
        scores = {item_id: item["ac_e5"] for item_id, item in results[name].items()}         # id → e5 AC
        for part_name, part_ids in [("보정", split["calib"]), ("측정", split["test"]), ("전체", list(scores))]:
            print(f'\t{name} − {base_name} [{part_name}] {paired_bootstrap(base_scores, scores, part_ids)}')
    print('=' * 80)


if __name__ == "__main__":
    main()
