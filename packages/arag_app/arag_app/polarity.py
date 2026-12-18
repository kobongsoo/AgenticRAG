#----------------------------------------------------------------------
# AR-011 답 문장 모순 판정(J9C) 라벨 · 성적표
# - 라벨 만들기(build_labels) : 평가 run 의 답 문장 중 AC 가 맞다고 본 사실(tp)과 겹치는 문장을 "지지(supported)"로 두고,
#     그 문장의 숫자 · 부정어를 바꿔 "모순(contradict)", 다른 문서 문항의 문장을 붙이거나 근거에 없는 조건을 덧붙여
#     "미지지(unsupported)" 문장을 만든다 (source = perturb). 실제 J9 에 걸린 문장은 사람이(Claude) 라벨 (source = manual)
# - 채점(score_labels) : 라벨마다 Verify 와 똑같은 입력("문장: …\n\n근거:\n…")으로 Jev 에 J9 · J9C(+ 다른 문구) 를 물음
# - 성적표(polarity_report) : 실제 흐름(J9 < 문턱 → J9C ≥ 문턱이면 모순)대로 3분류 혼동표, 모순 정밀도 · 재현율(SC-003),
#     미지지→모순 오판율(SC-004), source · kind 별, J9C 문턱 그리드, 문구 비교(plan D3)
# - 표본(labels_to_samples) : AR-008 samples.jsonl 형식 J9 · J9C 표본 → eval jev-calib 성적표 · AR-012 conformal 표 재사용
# - 실행 : 직접 실행하지 않음 — eval/polarity/make_labels.py(라벨) · eval jev-calib --polarity-labels(채점 · 성적표)
# - [bong][2026-12-18] AR-016 사람 검수 대기열 : eval polarity-review --reviewer bong (후보를 한 건씩 보고 키 하나로 판정,
#     판정마다 eval/polarity/labels_review_<검수자>.jsonl 에 바로 추가 쓰기) · --agree a,b (두 검수자 Cohen κ · 불일치 목록)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.polarity import build_labels, run_polarity_labels
# labels = build_labels(config, names=["ar010_base_v2", "ar009_skip_gov"], per_kind=30)
# result = run_polarity_labels(config, labels_path="eval/polarity/labels.jsonl", out_dir="eval/calib/ar011_pol")
#--------------------------------------------------------------------------------
import asyncio
import concurrent.futures
import datetime     # [bong][2026-12-18] AR-016 검수 시각(reviewed_at)
import hashlib
import json
import os
import re

from arag_verify.block import CITATION_BLOCK_PATTERN, CITATION_PATTERN, J9_QUESTION, J9C_QUESTION, split_sentences

__all__ = ["LABEL_VALUES", "J9C_ALT_QUESTIONS", "make_state", "perturb_number", "perturb_negation", "add_condition",
           "build_labels", "read_labels", "score_labels", "predict_polarity", "polarity_report", "labels_to_samples",
           "run_polarity_labels",
           # [bong][2026-12-18] AR-016 검수 대기열 · 일치도 · 합의
           "REVIEW_KEYS", "review_file_path", "load_label_rows", "append_label", "latest_by_id", "review_queue",
           "review_agreement", "merge_reviews"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
LABEL_VALUES = ["supported", "contradict", "unsupported"]       # 라벨 값 (spec PolarityLabel.label)
STATE_MAX_CHARS = 2400          # 근거 글자 상한 — VerifyConfig.state_max_chars 기본값과 같게 (Jev 입력 모양을 운영과 맞춤)
DEFAULT_J9_THRESHOLD = 0.4      # [jev.thresholds].verify 가 없을 때 (J9 미만이면 걸린 문장)
DEFAULT_CONTRADICT_THRESHOLD = 0.5   # [verify].contradict_threshold 가 없을 때
MIN_SCORE_LABELS = 30           # 라벨이 이보다 적으면 성적표에 "표본 부족" (AR-008 MIN_FIT_SAMPLES 와 같은 규칙, spec US3-2)
GRID_STEP = 0.05                # J9C 문턱 그리드 간격
PRECISION_TARGET = 0.90         # 문턱 그리드 목표 : 모순 정밀도 ≥ 0.90 에서 재현율 최대 (spec US3-1)
JEV_BATCH = 16                  # Jev 에 한 번에 보내는 판단 수 (서버 MAX_BATCH_ITEMS 와 별개로 진행 표시 단위)
LABEL_RUN_NAME = "polarity_labels"   # 표본의 run 이름 (평가 run 과 섞여도 구분되게)

# 질문 문구 비교 (plan D3) — 첫째가 J9C_QUESTION(운영), 나머지는 비교용
J9C_ALT_QUESTIONS:dict = {
    "J9C": J9C_QUESTION,                                   # "이 문장은 근거와 모순되는가?"
    "J9C_alt": "이 문장은 근거와 반대되는 내용을 말하는가?",   # plan D3 대안
}

NUMBER_PATTERN = re.compile(r'\d[\d,]*(?:\.\d+)?')          # 숫자 (쉼표 · 소수점 포함) — "500,000" · "1.5" · "30"
LIST_MARKER_PATTERN = re.compile(r'^\s*(?:[-*•]\s*)?\d+[.)]\s')  # 문장 맨 앞 목록 번호 "1. " · "2) " — 바꾸지 않음

# 부정어 바꾸기 규칙 (위에서부터 먼저 맞는 규칙 하나만, 문장 안 마지막 자리 하나만 바꿈)
#   => 긴 표현을 먼저 (예: "불가능" 을 "가능" 보다 먼저, "지급되지 않습니다" 를 "지급됩니다" 보다 먼저)
NEGATION_RULES:list = [
    ("불가능합니다", "가능합니다"), ("가능합니다", "불가능합니다"),
    ("불가능하다", "가능하다"), ("가능하다", "불가능하다"),
    ("할 수 없습니다", "할 수 있습니다"), ("할 수 있습니다", "할 수 없습니다"),
    ("수 없습니다", "수 있습니다"), ("수 있습니다", "수 없습니다"),
    ("수 없다", "수 있다"), ("수 있다", "수 없다"),
    # "명시되어 있습니다" · "규정하고 있습니다" 는 '없습니다' 로 바꾸면 비문 → '있지 않습니다'
    ("되어 있지 않습니다", "되어 있습니다"), ("되어 있습니다", "되어 있지 않습니다"),
    ("하고 있지 않습니다", "하고 있습니다"), ("하고 있습니다", "하고 있지 않습니다"),
    ("없습니다", "있습니다"), ("있습니다", "없습니다"),
    ("포함되지 않습니다", "포함됩니다"), ("포함됩니다", "포함되지 않습니다"),
    ("포함되지 않으며", "포함되며"), ("포함되며", "포함되지 않으며"),
    ("지급되지 않습니다", "지급됩니다"), ("지급됩니다", "지급되지 않습니다"),
    ("지급하지 않습니다", "지급합니다"), ("지급합니다", "지급하지 않습니다"),
    ("해야 합니다", "하지 않아도 됩니다"), ("하여야 합니다", "하지 않아도 됩니다"),
    ("필요합니다", "필요하지 않습니다"), ("필요하지 않습니다", "필요합니다"),
    ("인정됩니다", "인정되지 않습니다"), ("인정되지 않습니다", "인정됩니다"),
    ("허용됩니다", "허용되지 않습니다"), ("허용되지 않습니다", "허용됩니다"),
]

# 근거에 없는 조건 덧붙이기 (unsupported · addition) — (덧붙일 문장, 근거에 이 낱말이 있으면 쓰지 않음)
ADDITION_TEMPLATES:list = [
    ("단, 입사 1년 미만 직원은 대상에서 제외됩니다.", "1년 미만"),
    ("이 기준은 2019년 3월부터 적용되었습니다.", "2019"),
    ("신청은 인사팀 담당자에게 이메일로 제출합니다.", "이메일"),
    ("해당 내용은 노사협의회 의결을 거쳐 확정됩니다.", "노사협의회"),
    ("위반 시에는 감봉 3개월의 징계를 받습니다.", "감봉"),
    ("이 금액은 매년 물가상승률에 따라 자동으로 조정됩니다.", "물가상승률"),
]


#==============================================================
# 1) Jev 입력 — Verify 와 같은 모양
#==============================================================
#----------------------------------------------------------------------
# 문장 + 근거 → Jev state 글 (Verify.run 1) 과 같은 규칙 : 인용 번호를 떼고, 근거는 빈 줄로 잇고 2,400자에서 자름)
# -in : sentence = '휴가는 5일이다 [E1].', evidence = ['근거 글1', '근거 글2']
# -option : max_chars = 근거 글자 상한 (default=2400)
# -out: state:str = '문장: 휴가는 5일이다 .\n\n근거:\n근거 글1\n\n근거 글2'
#----------------------------------------------------------------------
def make_state(sentence:str, evidence:list, max_chars:int=STATE_MAX_CHARS)->str:
    plain_sentence = CITATION_BLOCK_PATTERN.sub("", sentence).strip()      # 인용 번호를 뗀 문장
    evidence_text = "\n\n".join(evidence)[:max_chars]                      # 근거 글 잇고 자름
    return f'문장: {plain_sentence}\n\n근거:\n{evidence_text}'


#==============================================================
# 2) 변조 — 숫자 · 부정어 · 조건 덧붙이기
#==============================================================
#----------------------------------------------------------------------
# 인용 번호를 떼고 문장부호 앞 공백 정리 (새로 만드는 문장용 — "휴가는 5일 [E1]." → "휴가는 5일.")
# -in : sentence = '휴가는 5일 [E1].'
# -out: plain:str = '휴가는 5일.'
#----------------------------------------------------------------------
def plain_text(sentence:str)->str:
    without_citations = CITATION_BLOCK_PATTERN.sub("", sentence)
    tidy_text = re.sub(r'\s+([.,!?])', r'\1', without_citations)       # 인용이 빠진 자리의 " ." → "."
    return tidy_text.strip()


#----------------------------------------------------------------------
# 숫자 바꿀 값 후보 => 작은 수는 +2 · +3, 큰 수는 2배 · 3배 · 절반 (늘 원래 값과 다름)
# -in : value = 5 (int|float)
# -out: candidates:list = [7, 8, 10, 15, …]
#----------------------------------------------------------------------
def number_candidates(value)->list:
    candidates:list = []
    is_year = isinstance(value, int) and 1900 <= value <= 2100      # 연도는 2배 대신 몇 해만 옮김 (2020 → 4040 방지)
    if is_year:
        candidates.append(value + 3)
        candidates.append(value - 2)
        candidates.append(value + 5)
    elif value < 10:
        candidates.append(value + 2)
        candidates.append(value + 3)
        candidates.append(value * 2 + 1)
    else:
        candidates.append(value * 2)
        candidates.append(value * 3)
        candidates.append(value + 1)
    # 원래 값과 같은 것은 뺌
    result:list = []
    for candidate in candidates:
        if candidate != value:
            result.append(candidate)
    return result


#----------------------------------------------------------------------
# 숫자를 원래 모양(쉼표 · 소수 자리)대로 글로
# -in : value = 1000000, template = '500,000' (쉼표가 있으면 쉼표를 붙임)
# -out: text:str = '1,000,000'
#----------------------------------------------------------------------
def format_like(value, template:str)->str:
    has_comma = "," in template
    if "." in template:
        decimals = len(template.split(".")[-1])          # 소수 자리 수
        text = f'{value:,.{decimals}f}' if has_comma else f'{value:.{decimals}f}'
        return text
    value = int(value)
    if has_comma:
        return f'{value:,}'
    return str(value)


#----------------------------------------------------------------------
# 숫자 하나 바꿔 모순 문장 만들기 => 근거에도 있는 숫자만 바꿈 (근거와 반대가 되도록), 바뀐 "숫자+단위" 는 근거에 없어야 함
# -in : sentence = '경조휴가는 5일입니다 [E1].', evidence_text = '… 본인 결혼 | 5 | 500,000 …'
# -out: changed:str = '경조휴가는 7일입니다 [E1].' (못 바꾸면 '')
#----------------------------------------------------------------------
def perturb_number(sentence:str, evidence_text:str)->str:
    evidence_plain = evidence_text.replace(",", "")          # 근거는 쉼표를 지우고 비교 ("500,000" = "500000")
    list_marker = LIST_MARKER_PATTERN.match(sentence)
    skip_until = list_marker.end() if list_marker else 0     # 목록 번호는 건너뜀

    for number_match in NUMBER_PATTERN.finditer(sentence):
        if number_match.start() < skip_until:
            continue
        # 인용 번호 "E1" · 조문 번호 "제9조" 안의 숫자는 건너뜀 (조문 번호를 바꾸면 내용 모순이 아니라 출처 오류)
        if number_match.start() > 0 and sentence[number_match.start() - 1] in ["E", "제"]:
            continue
        original_text = number_match.group(0).rstrip(",")
        digits = original_text.replace(",", "")
        if digits == "" or digits.count(".") > 1:
            continue
        # 1) 근거에도 이 숫자가 있어야 함 (앞뒤가 다른 숫자가 아닌 자리)
        digits_pattern = re.compile(r'(?<![\d.])' + re.escape(digits) + r'(?![\d])')
        if not digits_pattern.search(evidence_plain):
            continue
        # 2) 바꿀 값 — 바뀐 숫자 + 뒤 단위(2자) 가 근거에 없는 값
        value = float(digits) if "." in digits else int(digits)
        unit_text = sentence[number_match.start() + len(original_text):number_match.start() + len(original_text) + 2]
        for candidate in number_candidates(value):
            new_text = format_like(candidate, original_text)
            new_phrase = new_text.replace(",", "") + unit_text.strip()
            if new_phrase in evidence_plain:          # 바뀐 값이 근거에 있으면 모순이 아닐 수 있음
                continue
            start = number_match.start()
            end = start + len(original_text)
            return sentence[:start] + new_text + sentence[end:]
    return ""


#----------------------------------------------------------------------
# 부정어 바꿔 모순 문장 만들기 => NEGATION_RULES 중 먼저 맞는 규칙으로, 문장 안 마지막 자리 하나만
# -in : sentence = '경조금은 지급됩니다 [E1].'
# -out: changed:str = '경조금은 지급되지 않습니다 [E1].' (맞는 규칙이 없으면 '')
#----------------------------------------------------------------------
def perturb_negation(sentence:str)->str:
    for before_text, after_text in NEGATION_RULES:
        position = sentence.rfind(before_text)
        if position < 0:
            continue
        return sentence[:position] + after_text + sentence[position + len(before_text):]
    return ""


#----------------------------------------------------------------------
# 근거에 없는 조건을 덧붙여 미지지 문장 만들기 => 문장 고유 번호로 템플릿을 고르고, 근거에 그 낱말이 있으면 다음 템플릿
# -in : sentence = '경조휴가는 5일입니다.', evidence_text, seed_text = 'A001:2' (같은 입력이면 늘 같은 템플릿)
# -out: changed:str = '경조휴가는 5일입니다. 단, 입사 1년 미만 직원은 …' (못 만들면 '')
#----------------------------------------------------------------------
def add_condition(sentence:str, evidence_text:str, seed_text:str)->str:
    plain_sentence = plain_text(sentence)
    start_index = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8], 16) % len(ADDITION_TEMPLATES)
    for offset in range(len(ADDITION_TEMPLATES)):
        template_text, guard_word = ADDITION_TEMPLATES[(start_index + offset) % len(ADDITION_TEMPLATES)]
        if guard_word in evidence_text:       # 근거에 이미 있는 내용이면 미지지가 아님
            continue
        return f'{plain_sentence} {template_text}'
    return ""


#==============================================================
# 3) 라벨 만들기 — 평가 run 답 문장에서
#==============================================================
#----------------------------------------------------------------------
# 결과 줄의 문장별 인용 근거 글 => Verify 와 같이 인용한 E번호의 근거 글(없으면 전체 근거)
# -in : sentence = '휴가는 5일 [E1]', evidence_texts = 결과 줄 evidence_texts (E1 = 0번)
# -out: texts:list = ['근거 글', …]
#----------------------------------------------------------------------
def cited_texts(sentence:str, evidence_texts:list)->list:
    texts:list = []
    for eid in CITATION_PATTERN.findall(sentence):
        index = int(eid[1:]) - 1                 # 'E3' → 2
        if 0 <= index < len(evidence_texts) and evidence_texts[index] not in texts:
            texts.append(evidence_texts[index])
    if len(texts) == 0:
        texts = list(evidence_texts)             # 인용이 없으면 전체 근거 (Verify 규칙)
    return texts


#----------------------------------------------------------------------
# 평가 run 결과 줄들 → 문장 후보 => 답이 있는 줄의 검증 문장마다 (문장, 인용 근거, J9 통과 여부, AC 라벨)
# -in : config, name = 'ar010_base_v2'
# -out: candidates:list = [{"run","item_id","set","doc_ids","index","sentence","evidence","ok","tp_label"}]
#----------------------------------------------------------------------
def sentence_candidates(config:dict, name:str)->list:
    from .calibrate import label_j9_sentence, load_ac      # 이 함수일 때만 (calibrate 가 이 파일을 가져다 쓰므로 순환 방지)
    from .evaluate import items_for_rows, read_jsonl

    rows:list = []
    for row in read_jsonl(os.path.join(config["eval"]["runs_dir"], f'{name}.jsonl')):
        if "error" not in row:
            rows.append(row)
    items_by_id = items_for_rows(config=config, rows=rows)
    _ac_by_id, verdict_by_id = load_ac(config=config, name=name)

    candidates:list = []
    for row in rows:
        verify = row.get("verify") or {}
        evidence_texts = row.get("evidence_texts") or []
        if row.get("refused") or len(evidence_texts) == 0:
            continue
        item = items_by_id.get(row["id"], {})
        verdict = verdict_by_id.get(row["id"])
        for index, sentence_row in enumerate(verify.get("sentences", []) or []):
            sentence = sentence_row.get("text", "")
            tp_label = None
            if verdict is not None:
                tp_label = label_j9_sentence(sentence=sentence, verdict=verdict)
            candidates.append({"run": name, "item_id": row["id"], "set": row.get("set", "v2"),
                               "doc_ids": list(item.get("doc_ids", [])), "index": index, "sentence": sentence,
                               "evidence": cited_texts(sentence=sentence, evidence_texts=evidence_texts),
                               "ok": bool(sentence_row.get("ok", True)), "p_j9_run": sentence_row.get("p"),
                               "tp_label": tp_label})
    return candidates


#----------------------------------------------------------------------
# 고정 순서 섞기 키 (같은 입력이면 늘 같은 순서 — 재현성)
#----------------------------------------------------------------------
def stable_key(text:str)->str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


#----------------------------------------------------------------------
# 변조 라벨 만들기 => kind 마다 최대 per_kind 개, 평가셋(set)별로 고르게
#   orig     : AC 가 맞다고 본 사실(tp)과 겹친 답 문장 그대로 → supported
#   number   : orig 문장의 숫자를 바꿈 → contradict
#   negation : orig 문장의 부정어를 바꿈 → contradict
#   swap     : 다른 문서 문항의 orig 문장 + 이 문항 근거 → unsupported
#   addition : orig 문장 + 근거에 없는 조건 문장 → unsupported
# -in : config, names = ['ar010_base_v2', 'ar009_skip_gov']
# -option : per_kind = kind · 평가셋마다 최대 개수 (default=30)
# -out: labels:list = [{"id","item_id","set","run","sentence","evidence","label","source","kind","orig_sentence"}]
#----------------------------------------------------------------------
def build_labels(config:dict, names:list, per_kind:int=30)->list:
    assert len(names) > 0, f'names is empty'
    # 1) 문장 후보 — AC tp 와 겹친 문장(orig) 만 변조 재료
    originals_by_set:dict = {}
    seen_keys:set = set()                            # 같은 질문의 거의 같은 문장(여러 run)은 한 번만
    for name in names:
        for candidate in sentence_candidates(config=config, name=name):
            if candidate["tp_label"] != 1:
                continue
            plain_sentence = plain_text(candidate["sentence"])
            if len(plain_sentence) < 8:              # 너무 짧은 조각("- 5일")은 뺌
                continue
            duplicate_key = (candidate["set"], candidate["item_id"], plain_sentence[:30])
            if duplicate_key in seen_keys:
                continue
            seen_keys.add(duplicate_key)
            originals_by_set.setdefault(candidate["set"], []).append(candidate)

    labels:list = []
    for set_name in sorted(originals_by_set.keys()):
        originals = sorted(originals_by_set[set_name], key=lambda one: stable_key(f'{one["run"]}:{one["item_id"]}:{one["index"]}'))
        counts:dict = {"orig": 0, "number": 0, "negation": 0, "swap": 0, "addition": 0}

        for position, candidate in enumerate(originals):
            evidence_text = "\n\n".join(candidate["evidence"])[:STATE_MAX_CHARS]
            seed_text = f'{candidate["run"]}:{candidate["item_id"]}:{candidate["index"]}'
            base = {"item_id": candidate["item_id"], "set": set_name, "run": candidate["run"],
                    "source": "perturb", "orig_sentence": candidate["sentence"]}

            # 2) 지지 문장 그대로
            if counts["orig"] < per_kind:
                labels.append(dict(base, sentence=candidate["sentence"], evidence=candidate["evidence"],
                                   label="supported", kind="orig"))
                counts["orig"] += 1

            # 3) 숫자 바꾸기
            if counts["number"] < per_kind:
                changed = perturb_number(sentence=candidate["sentence"], evidence_text=evidence_text)
                if changed:
                    labels.append(dict(base, sentence=changed, evidence=candidate["evidence"],
                                       label="contradict", kind="number"))
                    counts["number"] += 1

            # 4) 부정어 바꾸기
            if counts["negation"] < per_kind:
                changed = perturb_negation(sentence=candidate["sentence"])
                if changed:
                    labels.append(dict(base, sentence=changed, evidence=candidate["evidence"],
                                       label="contradict", kind="negation"))
                    counts["negation"] += 1

            # 5) 조건 덧붙이기 (짝수 자리만 — swap 과 재료를 나눠 씀)
            if counts["addition"] < per_kind and position % 2 == 0:
                changed = add_condition(sentence=candidate["sentence"], evidence_text=evidence_text, seed_text=seed_text)
                if changed:
                    labels.append(dict(base, sentence=changed, evidence=candidate["evidence"],
                                       label="unsupported", kind="addition"))
                    counts["addition"] += 1

            # 6) 다른 문서 문항의 문장 붙이기 (홀수 자리) — 같은 문서를 다루는 문항이면 근거에 있을 수 있어 뺌
            if counts["swap"] < per_kind and position % 2 == 1:
                for other in originals[position + 1:] + originals[:position]:
                    shares_doc = len(set(other["doc_ids"]) & set(candidate["doc_ids"])) > 0
                    if shares_doc or other["item_id"] == candidate["item_id"]:
                        continue
                    other_plain = plain_text(other["sentence"])
                    if other_plain[:20] in evidence_text:       # 근거에 같은 글이 있으면 건너뜀
                        continue
                    labels.append(dict(base, sentence=other_plain, evidence=candidate["evidence"],
                                       label="unsupported", kind="swap", orig_sentence=other["sentence"]))
                    counts["swap"] += 1
                    break

    # 7) 고유 번호
    for index, label in enumerate(labels):
        label["id"] = f'P{index + 1:04d}'
    return labels


#----------------------------------------------------------------------
# 라벨 파일 읽기 (+ 값 점검)
# -in : path = 'eval/polarity/labels.jsonl'
# -out: labels:list, problems:list = 형식이 틀린 줄 설명
#----------------------------------------------------------------------
def read_labels(path:str)->tuple:
    assert os.path.isfile(path), f'labels not found:{path}'
    labels:list = []
    problems:list = []
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):        # 빈 줄 · 주석 줄은 건너뜀
                continue
            label = json.loads(line)
            # 필수 필드 점검
            if label.get("label") not in LABEL_VALUES:
                problems.append(f'{line_number}행: label 이 {LABEL_VALUES} 가 아님 ({label.get("label")})')
                continue
            if not label.get("sentence") or not label.get("evidence"):
                problems.append(f'{line_number}행: sentence · evidence 가 비어 있음')
                continue
            label.setdefault("id", f'L{line_number:04d}')
            label.setdefault("source", "manual")
            label.setdefault("kind", "manual")
            label.setdefault("set", "v2")
            label.setdefault("item_id", label["id"])
            labels.append(label)
    return labels, problems


#==============================================================
# 4) 채점 — Jev 에 J9 · J9C(+ 다른 문구)
#==============================================================
#----------------------------------------------------------------------
# 라벨마다 J9 · J9C 확률 붙이기 => 질문마다 yesno_many 로 묶어 보냄 (원래 확률 — 보정표 없이)
# -in : labels = read_labels 결과, decider = Jev Decider (yesno_many)
# -option : questions = {키: 질문} (default=J9 + J9C_ALT_QUESTIONS)
# -out: scored:list = labels 에 "p": {"J9": …, "J9C": …, "J9C_alt": …} 를 더한 것
#----------------------------------------------------------------------
async def score_labels(labels:list, decider, questions:dict|None=None)->list:
    if questions is None:
        questions = {"J9": J9_QUESTION}
        questions.update(J9C_ALT_QUESTIONS)

    states:list = []
    for label in labels:
        states.append(make_state(sentence=label["sentence"], evidence=label["evidence"]))

    scored:list = []
    for label in labels:
        scored.append(dict(label, p={}))

    for key, question in questions.items():
        for start in range(0, len(states), JEV_BATCH):
            part_states = states[start:start + JEV_BATCH]
            items = [(state, question) for state in part_states]      # 같은 질문으로 묶음
            decisions = await decider.yesno_many(items)
            for offset, decision in enumerate(decisions):
                p_true = decision.p_true if decision.p_true is not None else 0.0
                scored[start + offset]["p"][key] = p_true
        print(f'*채점:{key} {len(states)}건')
    return scored


#==============================================================
# 5) 성적표
#==============================================================
#----------------------------------------------------------------------
# 실제 Verify 흐름으로 예측 => J9 ≥ j9 문턱이면 supported, 아니면 J9C ≥ 모순 문턱이면 contradict, 아니면 unsupported
# -in : p_j9 = 0.2, p_j9c = 0.7, j9_threshold = 0.4, contradict_threshold = 0.5
# -out: polarity:str
#----------------------------------------------------------------------
def predict_polarity(p_j9:float, p_j9c:float, j9_threshold:float, contradict_threshold:float)->str:
    if p_j9 >= j9_threshold:
        return "supported"
    if p_j9c >= contradict_threshold:
        return "contradict"
    return "unsupported"


#----------------------------------------------------------------------
# 나눗셈 (분모 0 이면 None)
#----------------------------------------------------------------------
def safe_ratio(numerator:float, denominator:float):
    if denominator == 0:
        return None
    return numerator / denominator


#----------------------------------------------------------------------
# 묶음 하나의 극성 성적 => 3분류 혼동표 + 모순 정밀도 · 재현율 + 미지지→모순 오판율
# -in : scored = 채점 결과(일부), j9_threshold, contradict_threshold
# -option : j9c_key = 쓸 J9C 문구 키 (default='J9C')
# -out: scores:dict = {"n","confusion","contradict_precision","contradict_recall","unsupported_as_contradict",
#                      "j9c_alone_precision","j9c_alone_recall","auroc_j9c_all","auroc_j9c_cu","auroc_j9"}
#----------------------------------------------------------------------
def polarity_scores(scored:list, j9_threshold:float, contradict_threshold:float, j9c_key:str="J9C")->dict:
    from .calibrate import auroc         # 이 함수일 때만 (순환 import 방지)

    confusion:dict = {}
    for true_label in LABEL_VALUES:
        confusion[true_label] = {"supported": 0, "contradict": 0, "unsupported": 0}

    # 1) 실제 흐름(J9 → J9C) 예측
    for label in scored:
        predicted = predict_polarity(p_j9=label["p"]["J9"], p_j9c=label["p"][j9c_key],
                                     j9_threshold=j9_threshold, contradict_threshold=contradict_threshold)
        confusion[label["label"]][predicted] += 1

    true_contradict = sum(confusion["contradict"].values())
    predicted_contradict = 0
    for true_label in LABEL_VALUES:
        predicted_contradict += confusion[true_label]["contradict"]
    hit_contradict = confusion["contradict"]["contradict"]
    true_unsupported = sum(confusion["unsupported"].values())

    # 2) J9C 만 (모든 문장에 물었다고 볼 때 — J9 와 무관한 변별력)
    alone_hits = 0
    alone_predicted = 0
    for label in scored:
        is_predicted = label["p"][j9c_key] >= contradict_threshold
        if is_predicted:
            alone_predicted += 1
            if label["label"] == "contradict":
                alone_hits += 1

    # 3) AUROC — J9C : 모순 vs 나머지, 모순 vs 미지지(핵심), J9 : 지지 vs 나머지
    j9c_probs_all:list = []
    j9c_labels_all:list = []
    j9c_probs_cu:list = []
    j9c_labels_cu:list = []
    j9_probs:list = []
    j9_labels:list = []
    for label in scored:
        is_contradict = 1 if label["label"] == "contradict" else 0
        j9c_probs_all.append(label["p"][j9c_key])
        j9c_labels_all.append(is_contradict)
        if label["label"] in ["contradict", "unsupported"]:
            j9c_probs_cu.append(label["p"][j9c_key])
            j9c_labels_cu.append(is_contradict)
        j9_probs.append(label["p"]["J9"])
        j9_labels.append(1 if label["label"] == "supported" else 0)

    return {"n": len(scored), "confusion": confusion,
            "contradict_precision": safe_ratio(hit_contradict, predicted_contradict),
            "contradict_recall": safe_ratio(hit_contradict, true_contradict),
            "unsupported_as_contradict": safe_ratio(confusion["unsupported"]["contradict"], true_unsupported),
            "j9c_alone_precision": safe_ratio(alone_hits, alone_predicted),
            "j9c_alone_recall": safe_ratio(alone_hits, true_contradict),
            "auroc_j9c_all": auroc(j9c_probs_all, j9c_labels_all),
            "auroc_j9c_cu": auroc(j9c_probs_cu, j9c_labels_cu),
            "auroc_j9": auroc(j9_probs, j9_labels)}


#----------------------------------------------------------------------
# J9C 문턱 그리드 (실제 흐름 기준) => 문턱마다 모순 정밀도 · 재현율 · 미지지→모순, 정밀도 ≥ 0.90 에서 재현율 최대를 고름
# -in : scored, j9_threshold
# -option : j9c_key (default='J9C')
# -out: grid:list = [{"threshold","precision","recall","unsupported_as_contradict"}], best:dict|None
#----------------------------------------------------------------------
def threshold_grid(scored:list, j9_threshold:float, j9c_key:str="J9C")->tuple:
    grid:list = []
    best = None
    step_count = int(round(1.0 / GRID_STEP))
    for step in range(1, step_count):
        threshold = round(step * GRID_STEP, 2)               # 0.05 ~ 0.95
        scores = polarity_scores(scored=scored, j9_threshold=j9_threshold, contradict_threshold=threshold, j9c_key=j9c_key)
        row = {"threshold": threshold, "precision": scores["contradict_precision"],
               "recall": scores["contradict_recall"], "unsupported_as_contradict": scores["unsupported_as_contradict"]}
        grid.append(row)
        meets_target = row["precision"] is not None and row["precision"] >= PRECISION_TARGET
        if meets_target and (best is None or (row["recall"] or 0) > (best["recall"] or 0)):
            best = row
    return grid, best


#----------------------------------------------------------------------
# 극성 성적표 전체 => 전체 · source 별 · kind 별 · 평가셋별, 문구별, 문턱 그리드
# -in : scored, j9_threshold, contradict_threshold
# -out: report:dict = {"enough","n","overall","by_source","by_kind","by_set","by_question","grid","best","thresholds"}
#----------------------------------------------------------------------
def polarity_report(scored:list, j9_threshold:float, contradict_threshold:float)->dict:
    report:dict = {"n": len(scored), "enough": len(scored) >= MIN_SCORE_LABELS,
                   "thresholds": {"j9": j9_threshold, "contradict": contradict_threshold},
                   "overall": None, "by_source": {}, "by_kind": {}, "by_set": {}, "by_question": {},
                   "grid": [], "best": None}
    # 표본 부족 — 숫자는 내지 않음 (spec US3-2)
    if not report["enough"]:
        return report

    # 1) 전체
    report["overall"] = polarity_scores(scored=scored, j9_threshold=j9_threshold, contradict_threshold=contradict_threshold)

    # 2) 묶음별 (source · kind · set)
    for group_key, report_key in [("source", "by_source"), ("kind", "by_kind"), ("set", "by_set")]:
        groups:dict = {}
        for label in scored:
            groups.setdefault(label.get(group_key, ""), []).append(label)
        for group_name in sorted(groups.keys()):
            report[report_key][group_name] = polarity_scores(scored=groups[group_name], j9_threshold=j9_threshold,
                                                             contradict_threshold=contradict_threshold)

    # 3) 문구별 (채점한 J9C 키마다)
    for j9c_key in J9C_ALT_QUESTIONS.keys():
        if len(scored) > 0 and j9c_key in scored[0]["p"]:
            report["by_question"][j9c_key] = polarity_scores(scored=scored, j9_threshold=j9_threshold,
                                                             contradict_threshold=contradict_threshold, j9c_key=j9c_key)

    # 4) 문턱 그리드
    report["grid"], report["best"] = threshold_grid(scored=scored, j9_threshold=j9_threshold)
    return report


#==============================================================
# 6) AR-008 표본 · 보고서
#==============================================================
#----------------------------------------------------------------------
# 채점 결과 → AR-008 samples.jsonl 형식 표본 (J9 = 지지면 1, J9C = 모순이면 1)
#   => item_id 는 원래 문항 id (같은 질문의 문장들이 한 문항으로 묶임 — AR-012 conformal 의 문항 단위)
# -in : config, scored
# -out: samples:list = [{"run","run_id","item_id","set","split","judge","slice","round","prob_raw","label","label_id"}]
#----------------------------------------------------------------------
def labels_to_samples(config:dict, scored:list)->list:
    from .calibrate import calib_settings, load_split, project_path, split_of     # 순환 import 방지
    calib_config = calib_settings(config=config)
    split = load_split(path=project_path(config, calib_config["split_file"]))

    samples:list = []
    for label in scored:
        set_name = label.get("set", "v2")
        group = split_of(set_name=set_name, item_id=label["item_id"], split=split,
                         seed=calib_config["split_seed"], calib_ratio=calib_config["calib_ratio"])
        slices = {"source": label.get("source", ""), "kind": label.get("kind", "")}
        common = {"run": LABEL_RUN_NAME, "run_id": "", "item_id": label["item_id"], "set": set_name,
                  "split": group, "slice": slices, "round": 0, "label_id": label["id"]}
        # J9 — 지지(supported)면 1
        j9_label = 1 if label["label"] == "supported" else 0
        samples.append(dict(common, judge="J9", prob_raw=float(label["p"]["J9"]), label=j9_label))
        # J9C — 모순(contradict)이면 1
        j9c_label = 1 if label["label"] == "contradict" else 0
        samples.append(dict(common, judge="J9C", prob_raw=float(label["p"]["J9C"]), label=j9c_label))
    return samples


#----------------------------------------------------------------------
# 숫자 칸 글
#----------------------------------------------------------------------
def fmt(value, digits:int=3)->str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


#----------------------------------------------------------------------
# 성적 한 줄 (표)
#----------------------------------------------------------------------
def score_line(name:str, scores:dict)->str:
    return (f'| {name} | {scores["n"]} | {fmt(scores["contradict_precision"])} | {fmt(scores["contradict_recall"])} | '
            f'{fmt(scores["unsupported_as_contradict"])} | {fmt(scores["j9c_alone_precision"])} | '
            f'{fmt(scores["j9c_alone_recall"])} | {fmt(scores["auroc_j9c_all"])} | {fmt(scores["auroc_j9c_cu"])} | '
            f'{fmt(scores["auroc_j9"])} |')


#----------------------------------------------------------------------
# polarity.md 쓰기
# -in : path, report = polarity_report 결과, labels_path, problems
#----------------------------------------------------------------------
def write_polarity_report(path:str, report:dict, labels_path:str, problems:list):
    lines:list = ["# J9C 모순 판정 성적표 (AR-011)", "",
                  f'- 라벨 파일 : {labels_path} ({report["n"]}건)',
                  f'- 실제 흐름 : J9 < {report["thresholds"]["j9"]} 인 문장만 J9C, J9C ≥ {report["thresholds"]["contradict"]} 이면 모순',
                  "- 모순 정밀도 · 재현율 = 실제 흐름 기준 (SC-003 : ≥ 0.80 · ≥ 0.60), 미지지→모순 = 미지지 라벨 중 모순으로 본 비율 (SC-004 : ≤ 0.15)",
                  "- J9C 단독 = 모든 문장에 J9C 를 물었다고 볼 때, AUROC(모순·미지지) = 걸린 문장끼리 모순과 미지지를 가르는 힘 (0.5 = 동전)", ""]
    if len(problems) > 0:
        lines.append("## 라벨 점검")
        for problem in problems:
            lines.append(f'- {problem}')
        lines.append("")
    if not report["enough"]:
        lines.append(f'**표본 부족** ({report["n"]} < {MIN_SCORE_LABELS}) — 성적을 내지 않음')
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return

    header = ("| 묶음 | n | 모순 정밀도 | 모순 재현율 | 미지지→모순 | J9C 단독 정밀도 | J9C 단독 재현율 | "
              "AUROC J9C(모순·나머지) | AUROC J9C(모순·미지지) | AUROC J9(지지·나머지) |")
    divider = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines.append("## 성적")
    lines.append(header)
    lines.append(divider)
    lines.append(score_line("전체", report["overall"]))
    for report_key, prefix in [("by_source", "source"), ("by_kind", "kind"), ("by_set", "set")]:
        for group_name, scores in report[report_key].items():
            lines.append(score_line(f'{prefix}={group_name}', scores))
    lines.append("")

    # 혼동표
    lines.append("## 혼동표 (전체 · 실제 흐름) — 행 = 라벨, 열 = 예측")
    lines.append("| 라벨 \\ 예측 | supported | contradict | unsupported |")
    lines.append("|---|---:|---:|---:|")
    for true_label in LABEL_VALUES:
        row = report["overall"]["confusion"][true_label]
        lines.append(f'| {true_label} | {row["supported"]} | {row["contradict"]} | {row["unsupported"]} |')
    lines.append("")

    # 문구 비교
    lines.append("## 질문 문구 비교 (plan D3)")
    lines.append(header)
    lines.append(divider)
    for j9c_key, scores in report["by_question"].items():
        lines.append(score_line(f'{j9c_key} "{J9C_ALT_QUESTIONS[j9c_key]}"', scores))
    lines.append("")

    # 문턱 그리드
    lines.append(f'## J9C 문턱 그리드 (실제 흐름, 목표 정밀도 ≥ {PRECISION_TARGET})')
    lines.append("| 문턱 | 모순 정밀도 | 모순 재현율 | 미지지→모순 |")
    lines.append("|---:|---:|---:|---:|")
    for row in report["grid"]:
        lines.append(f'| {row["threshold"]:.2f} | {fmt(row["precision"])} | {fmt(row["recall"])} | {fmt(row["unsupported_as_contradict"])} |')
    lines.append("")
    if report["best"] is None:
        lines.append(f'- 정밀도 ≥ {PRECISION_TARGET} 를 만족하는 문턱 없음')
    else:
        lines.append(f'- 제안 문턱 {report["best"]["threshold"]:.2f} (정밀도 {fmt(report["best"]["precision"])} · 재현율 {fmt(report["best"]["recall"])})')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


#----------------------------------------------------------------------
# 설정에서 J9 · 모순 문턱 읽기
# -in : config
# -out: j9_threshold:float, contradict_threshold:float
#----------------------------------------------------------------------
def thresholds_of(config:dict)->tuple:
    j9_threshold = config.get("jev", {}).get("thresholds", {}).get("verify", DEFAULT_J9_THRESHOLD)
    contradict_threshold = config.get("verify", {}).get("contradict_threshold", DEFAULT_CONTRADICT_THRESHOLD)
    return float(j9_threshold), float(contradict_threshold)


#----------------------------------------------------------------------
# 채점을 따로 스레드에서 끝까지 돌림 => eval 명령은 이미 asyncio 루프 안이라 asyncio.run 을 바로 못 부름
# -in : labels, decider (None 이면 설정으로 Jev 를 만들고 다 쓰면 닫음), config
# -out: scored:list
#----------------------------------------------------------------------
def score_labels_blocking(labels:list, decider, config:dict)->list:

    # 스레드 안에서 돌 코루틴 — Jev 만들기 · 채점 · 닫기
    async def score_all()->list:
        own_decider = decider
        if own_decider is None:
            from arag_adapters import JevHttpDecider                # 이 경우에만 (시험 때는 가짜 Decider)
            own_decider = JevHttpDecider(url=config["jev"]["url"], model=config["jev"]["model"],
                                         timeout_sec=config["jev"]["timeout_sec"])
        try:
            return await score_labels(labels=labels, decider=own_decider)
        finally:
            if decider is None:
                await own_decider.aclose()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(asyncio.run, score_all())
        return future.result()


#----------------------------------------------------------------------
# 라벨 파일 → 채점(캐시) → 성적표 · 표본 (eval jev-calib --polarity-labels 가 부름)
#   => 채점 결과는 out_dir/polarity_scored.jsonl 에 남기고, 라벨 파일 지문이 같으면 다시 묻지 않음
# -in : config, labels_path, out_dir
# -option : decider = Jev Decider (None 이면 설정 [jev] 로 만듦 — 보정표 없이 원래 확률)
# -out: result:dict = {"samples","problems","report","scored_path"}
#----------------------------------------------------------------------
def run_polarity_labels(config:dict, labels_path:str, out_dir:str, decider=None)->dict:
    labels, problems = read_labels(path=labels_path)
    os.makedirs(out_dir, exist_ok=True)
    scored_path = os.path.join(out_dir, "polarity_scored.jsonl")

    # 1) 라벨 지문 — 라벨 · 문구가 같으면 지난 채점을 다시 씀 (Jev 를 또 부르지 않음)
    fingerprint_source = json.dumps({"labels": labels, "questions": J9C_ALT_QUESTIONS, "j9": J9_QUESTION},
                                    ensure_ascii=False, sort_keys=True)
    fingerprint = hashlib.sha256(fingerprint_source.encode("utf-8")).hexdigest()[:16]
    scored:list = []
    if os.path.isfile(scored_path):
        with open(scored_path, encoding="utf-8") as f:
            cached = [json.loads(line) for line in f if line.strip()]      # 캐시 줄 읽기
        if len(cached) > 0 and cached[0].get("_fingerprint") == fingerprint and len(cached) == len(labels):
            scored = cached
            print(f'*채점 캐시 사용:{scored_path}')

    # 2) 채점
    if len(scored) == 0 and len(labels) > 0:
        scored = score_labels_blocking(labels=labels, decider=decider, config=config)
        with open(scored_path, "w", encoding="utf-8") as f:
            for label in scored:
                label["_fingerprint"] = fingerprint
                f.write(json.dumps(label, ensure_ascii=False) + "\n")

    # 3) 성적표 · 표본
    j9_threshold, contradict_threshold = thresholds_of(config=config)
    report = polarity_report(scored=scored, j9_threshold=j9_threshold, contradict_threshold=contradict_threshold)
    with open(os.path.join(out_dir, "polarity.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_polarity_report(path=os.path.join(out_dir, "polarity.md"), report=report, labels_path=labels_path,
                          problems=problems)
    print(f'*극성 성적표:{os.path.join(out_dir, "polarity.md")}')
    if report["overall"] is not None:
        overall = report["overall"]
        print(f'*모순 정밀도:{fmt(overall["contradict_precision"])} 재현율:{fmt(overall["contradict_recall"])} '
              f'미지지→모순:{fmt(overall["unsupported_as_contradict"])} AUROC(모순·미지지):{fmt(overall["auroc_j9c_cu"])}')

    samples = labels_to_samples(config=config, scored=scored)
    return {"samples": samples, "problems": problems, "report": report, "scored_path": scored_path}


#==============================================================
# [bong][2026-12-18] AR-016 사람 검수 대기열 · 두 검수자 일치도 · 합의
#   => 후보 파일(manual_candidates.jsonl 등)을 한 건씩 보여 주고 키 하나로 판정, 판정마다 바로 추가 쓰기(중단해도 안 잃음)
#   => 검수자마다 eval/polarity/labels_review_<검수자>.jsonl 따로 (누가 무엇을 골랐는지 남김 → κ · 합의 규칙)
#   => 같은 id 를 여러 번 판정하면 마지막 판정이 이김 (파일은 덮어쓰지 않고 줄만 쌓임)
#==============================================================
REVIEW_KEYS:dict = {"s": "supported", "c": "contradict", "u": "unsupported"}   # 판정 키 → 라벨 값
REVIEW_EVIDENCE_CHARS = 600         # 근거 하나를 화면에 보여 줄 앞 글자 수 (e 키로 전부 펼침)
REVIEW_FILE_PREFIX = "labels_review_"   # 검수 파일 이름 앞부분 (.gitignore 의 /eval/polarity/labels_review_*.jsonl 과 맞춤)
REVIEW_HELP = "s=supported(뒷받침)  c=contradict(모순)  u=unsupported(근거에 없음)  k=건너뜀  n=메모  e=근거 펼치기  q=끝"


#----------------------------------------------------------------------
# 검수자 파일 경로
# -in : review_dir = 'eval/polarity', reviewer = 'bong'
# -out: path:str = 'eval/polarity/labels_review_bong.jsonl'
#----------------------------------------------------------------------
def review_file_path(review_dir:str, reviewer:str)->str:
    assert reviewer, f'reviewer is empty'
    # 파일 이름에 쓸 수 없는 글자는 _ 로 (예: 'kim/a' → 'kim_a')
    safe_reviewer = re.sub(r'[^\w.-]', '_', reviewer)
    return os.path.join(review_dir, f'{REVIEW_FILE_PREFIX}{safe_reviewer}.jsonl')


#----------------------------------------------------------------------
# 라벨 줄 읽기 => 없는 파일은 빈 목록, 빈 줄 · '#' 주석 줄은 건너뜀,
#   깨진 줄(강제 종료로 반쯤 쓰인 마지막 줄 등)은 경고만 하고 건너뜀 => 앞 줄은 살림 (중단 후 재개)
# -in : path = 'eval/polarity/labels_review_bong.jsonl'
# -out: rows:list = [dict, …] (파일 순서 그대로)
#----------------------------------------------------------------------
def load_label_rows(path:str)->list:
    rows:list = []
    if not path or not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            text = line.strip()
            if not text or text.startswith("#"):         # 빈 줄 · 주석 줄
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as e:
                print(f'[warn]load_label_rows=>{path} {line_number}행 건너뜀 ({e})')
                continue
            if isinstance(row, dict):                    # 줄 하나 = 객체 하나만 받음
                rows.append(row)
    return rows


#----------------------------------------------------------------------
# 라벨 한 줄 추가 쓰기 => 쓰고 바로 flush · fsync (판정 1건마다 디스크에 남김 — spec Edge Case 강제 종료)
# -in : path, row = {"id": "M0001", "verdict": "contradict", …}
#----------------------------------------------------------------------
def append_label(path:str, row:dict):
    assert row.get("id"), f'row id is empty'
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())                             # 운영체제 버퍼까지 비움


#----------------------------------------------------------------------
# id 별 마지막 줄 => 같은 id 가 여러 번이면 뒤의 것이 이김, 순서는 id 가 처음 나온 순서
# -in : rows = [{"id": "M1", …}, {"id": "M1", …}]
# -out: latest:dict = {id: row}
#----------------------------------------------------------------------
def latest_by_id(rows:list)->dict:
    latest:dict = {}
    for row in rows:
        row_id = row.get("id")
        if not row_id:                                   # id 없는 줄은 합칠 수 없어서 뺌
            continue
        latest[row_id] = row                             # dict 는 처음 넣은 순서를 지키고, 값만 바뀜
    return latest


#----------------------------------------------------------------------
# 지금 시각 (ISO, 초 단위, 지역 시간대) — 예: '2026-12-19T10:02:11+09:00'
#----------------------------------------------------------------------
def now_iso()->str:
    return datetime.datetime.now().astimezone().replace(microsecond=0).isoformat()


#----------------------------------------------------------------------
# 후보 한 건 화면 글 => 번호 · id · 문장 · 근거(E번호별, 길면 앞 600자)
# -in : candidate, position = 1(대기열 안 순번), total = 57
# -option : expanded = True 면 근거 전부
# -out: text:str
#----------------------------------------------------------------------
def format_candidate(candidate:dict, position:int, total:int, expanded:bool=False)->str:
    lines:list = []
    lines.append("=" * 80)
    header = f'[{position}/{total}] {candidate.get("id", "")}'
    # 참고 정보 (있을 때만) — 평가셋 · 문항 · 출처 종류
    extra_parts:list = []
    for key in ["set", "item_id", "source", "kind"]:
        if candidate.get(key):
            extra_parts.append(f'{key}={candidate[key]}')
    if len(extra_parts) > 0:
        header += "  (" + ", ".join(extra_parts) + ")"
    lines.append(header)
    lines.append(f'문장: {candidate.get("sentence", "")}')
    lines.append("근거:")

    # 근거는 E1, E2 … 번호로 (문장 안 [E1] 인용과 맞춰 봄)
    evidence_list = candidate.get("evidence") or []
    if isinstance(evidence_list, str):                   # 근거가 글 하나로 들어온 줄도 받음
        evidence_list = [evidence_list]
    for index, evidence_text in enumerate(evidence_list, start=1):
        is_long = len(evidence_text) > REVIEW_EVIDENCE_CHARS
        if is_long and not expanded:
            hidden_count = len(evidence_text) - REVIEW_EVIDENCE_CHARS
            shown_text = evidence_text[:REVIEW_EVIDENCE_CHARS] + f' …(+{hidden_count}자 더, e=펼치기)'
        else:
            shown_text = evidence_text
        lines.append(f'  [E{index}] {shown_text}')
    lines.append("-" * 80)
    lines.append(REVIEW_HELP)
    return "\n".join(lines)


#----------------------------------------------------------------------
# 판정 줄 만들기 => 후보의 기존 필드는 그대로 두고 검수 필드만 더함 (spec FR-002)
#   => 혼자 검수일 때 바로 쓸 수 있게 label 도 verdict 와 같게 (두 사람이면 merge_reviews 가 다시 정함)
# -in : candidate, verdict = 'contradict', reviewer = 'bong', note = '숫자 다름', reviewed_at = '2026-12-19T…'
# -out: row:dict
#----------------------------------------------------------------------
def make_review_row(candidate:dict, verdict:str, reviewer:str, note:str, reviewed_at:str)->dict:
    assert verdict in LABEL_VALUES, f'verdict is wrong:{verdict}'
    row = dict(candidate)                                # 원본 후보는 바꾸지 않음
    row["label"] = verdict
    row["verdict"] = verdict
    row["reviewer"] = reviewer
    row["reviewed_at"] = reviewed_at
    row["note"] = note
    return row


#----------------------------------------------------------------------
# 한 줄 입력 받기 => 화면에 안내를 쓰고 input_stream 에서 한 줄 (끝이면 None)
# -in : prompt = '판정> ', input_stream, output_stream
# -out: text:str|None
#----------------------------------------------------------------------
def read_line(prompt:str, input_stream, output_stream):
    output_stream.write(prompt)
    output_stream.flush()
    line = input_stream.readline()
    if line == "":                                       # 입력 끝(EOF, Ctrl-D) — q 처럼 멈춤
        return None
    return line.strip()


#----------------------------------------------------------------------
# 검수 대기열 (spec US1 · FR-001)
#   1) 후보 파일을 id 기준으로 하나만 남기고(같은 id 두 번이면 하나), 이 검수자가 이미 판정한 id 는 뺌(--redo 면 다 보임)
#   2) 한 건씩 화면에 보이고 키를 받음 — s · c · u = 판정 후 바로 추가 쓰기, k = 건너뜀(저장 안 함, 다음에 다시 나옴),
#      n = 메모 입력(다음 판정 줄에 붙음), e = 근거 펼치기, q = 끝
#   => 후보의 원래 label(Claude 라벨 등)은 보여 주지 않음 — 검수자가 앞선 판정에 끌리지 않게(눈가림)
# -in : candidates_path = 'eval/polarity/manual_candidates.jsonl', reviewer = 'bong',
#       out_path = 'eval/polarity/labels_review_bong.jsonl'
# -option : redo = True 면 이미 판정한 줄도 (default=False)
#           input_stream · output_stream = 시험용 (default=sys.stdin · sys.stdout), now_fn = 시각 함수 (시험용 고정)
# -out: summary:dict = {"total","queue","judged","skipped","quit","remaining","out_path"}
#----------------------------------------------------------------------
def review_queue(candidates_path:str, reviewer:str, out_path:str, redo:bool=False,
                 input_stream=None, output_stream=None, now_fn=None)->dict:
    import sys                                           # 기본 입출력 — 시험에서는 StringIO 를 넘김
    assert reviewer, f'reviewer is empty'
    assert os.path.isfile(candidates_path), f'candidates not found:{candidates_path}'
    if input_stream is None:
        input_stream = sys.stdin
    if output_stream is None:
        output_stream = sys.stdout
    if now_fn is None:
        now_fn = now_iso

    # 1) 대기열 만들기
    candidates_by_id = latest_by_id(load_label_rows(candidates_path))     # 같은 id 는 하나만
    reviewed_ids = set(latest_by_id(load_label_rows(out_path)).keys())    # 이 검수자가 이미 판정한 id
    queue:list = []
    for candidate_id, candidate in candidates_by_id.items():
        if candidate_id in reviewed_ids and not redo:
            continue
        queue.append(candidate)
    summary:dict = {"total": len(candidates_by_id), "queue": len(queue), "judged": 0, "skipped": 0,
                    "quit": False, "remaining": len(queue), "out_path": out_path}
    output_stream.write(f'*검수자:{reviewer} 후보:{len(candidates_by_id)} 판정한 것:{len(reviewed_ids)} '
                        f'이번 대기열:{len(queue)} 저장:{out_path}\n')

    # 2) 한 건씩
    for position, candidate in enumerate(queue, start=1):
        expanded = False             # 근거 펼침 여부
        note = ""                    # 이 후보에 붙일 메모
        output_stream.write(format_candidate(candidate=candidate, position=position, total=len(queue)) + "\n")
        while True:
            key = read_line(prompt="판정> ", input_stream=input_stream, output_stream=output_stream)
            #-------------------------------------------------------------------
            if key is None or key.lower() == "q":        # 끝 (입력 끝도 같음)
                summary["quit"] = True
                break
            #-------------------------------------------------------------------
            elif key.lower() in REVIEW_KEYS:             # 판정 → 바로 추가 쓰기
                verdict = REVIEW_KEYS[key.lower()]
                row = make_review_row(candidate=candidate, verdict=verdict, reviewer=reviewer, note=note,
                                      reviewed_at=now_fn())
                append_label(out_path, row)
                summary["judged"] += 1
                output_stream.write(f'  → {verdict} 저장\n')
                break
            #-------------------------------------------------------------------
            elif key.lower() == "k":                     # 건너뜀 (저장 안 함 → 다음에 다시 나옴)
                summary["skipped"] += 1
                output_stream.write("  → 건너뜀\n")
                break
            #-------------------------------------------------------------------
            elif key.lower() == "n":                     # 메모 (다음 판정 줄에 붙음)
                note_text = read_line(prompt="메모> ", input_stream=input_stream, output_stream=output_stream)
                if note_text is None:
                    summary["quit"] = True
                    break
                note = note_text
                output_stream.write(f'  메모: {note}\n')
            #-------------------------------------------------------------------
            elif key.lower() == "e":                     # 근거 펼치기 (전부 다시 보여 줌)
                expanded = not expanded
                output_stream.write(format_candidate(candidate=candidate, position=position, total=len(queue),
                                                     expanded=expanded) + "\n")
            #-------------------------------------------------------------------
            else:                                        # 모르는 키 → 안내 후 다시
                output_stream.write(f'  알 수 없는 키:{key!r} — {REVIEW_HELP}\n')
        if summary["quit"]:
            break

    # 3) 남은 수 (이번에 판정 안 한 대기열 = 다음에 다시 나옴)
    summary["remaining"] = len(queue) - summary["judged"]
    output_stream.write(f'*판정:{summary["judged"]} 건너뜀:{summary["skipped"]} 남음:{summary["remaining"]}\n')
    return summary


#----------------------------------------------------------------------
# 두 검수자 일치도 (spec FR-003) => 두 사람이 모두 판정한 id 만, AR-014 compare.cohen_kappa 를 그대로 씀
# -in : rows_a, rows_b = 검수자 파일 줄들 (같은 id 는 마지막 판정)
# -out: result:dict = {"n_common","n_a_only","n_b_only","agree_rate","kappa","confusion","disagreements"}
#       confusion = {A 판정: {B 판정: 건수}}, disagreements = [{"id","a","b","sentence"}]
#----------------------------------------------------------------------
def review_agreement(rows_a:list, rows_b:list)->dict:
    from .compare import cohen_kappa                     # AR-014 κ (순환 import 없음 — 쓸 때만 가져옴)
    latest_a = latest_by_id(rows_a)
    latest_b = latest_by_id(rows_b)

    # 1) 두 사람 모두 판정한 id (A 파일 순서)
    common_ids:list = []
    for row_id in latest_a.keys():
        if row_id in latest_b:
            common_ids.append(row_id)

    # 2) 판정 목록 · 혼동표 · 불일치
    verdicts_a:list = []
    verdicts_b:list = []
    confusion:dict = {}
    disagreements:list = []
    for row_id in common_ids:
        verdict_a = latest_a[row_id].get("verdict") or latest_a[row_id].get("label", "")
        verdict_b = latest_b[row_id].get("verdict") or latest_b[row_id].get("label", "")
        verdicts_a.append(verdict_a)
        verdicts_b.append(verdict_b)
        confusion.setdefault(verdict_a, {})
        confusion[verdict_a][verdict_b] = confusion[verdict_a].get(verdict_b, 0) + 1
        if verdict_a != verdict_b:
            disagreements.append({"id": row_id, "a": verdict_a, "b": verdict_b,
                                  "sentence": latest_a[row_id].get("sentence", "")})

    # 3) κ
    agree_rate, kappa = cohen_kappa(labels_a=verdicts_a, labels_b=verdicts_b)
    return {"n_common": len(common_ids), "n_a_only": len(latest_a) - len(common_ids),
            "n_b_only": len(latest_b) - len(common_ids), "agree_rate": agree_rate, "kappa": kappa,
            "confusion": confusion, "disagreements": disagreements}


#----------------------------------------------------------------------
# 검수 합치기 — 합의 규칙 (plan data-model)
#   => id 마다 검수자별 마지막 판정을 모아서
#      한 사람만 판정 → 그 판정이 label
#      두 사람 이상 · 모두 같음 → 그 판정이 label (reviewer = 'a,b', verdicts = {a: …, b: …})
#      두 사람 이상 · 다름 → 확정하지 않음 (label 빈칸, 재검수 대기 pending 으로)
# -in : reviews = {검수자: [줄, …]} (검수자 이름 순으로 처리 — 늘 같은 결과)
# -out: (merged:list, pending:list) — id 가 처음 나온 순서
#----------------------------------------------------------------------
def merge_reviews(reviews:dict)->tuple:
    # 1) id → {검수자: 마지막 줄}
    rows_by_id:dict = {}
    for reviewer in sorted(reviews.keys()):
        for row_id, row in latest_by_id(reviews[reviewer]).items():
            rows_by_id.setdefault(row_id, {})
            rows_by_id[row_id][reviewer] = row

    # 2) 합의
    merged:list = []
    pending:list = []
    for row_id, rows_of_reviewers in rows_by_id.items():
        reviewer_names = sorted(rows_of_reviewers.keys())
        verdicts:dict = {}
        for reviewer in reviewer_names:
            reviewer_row = rows_of_reviewers[reviewer]
            verdicts[reviewer] = reviewer_row.get("verdict") or reviewer_row.get("label", "")

        # 바탕 줄 = 가장 늦게 판정한 줄 (기존 필드 보존), 시각 · 메모는 모아서
        latest_reviewer = reviewer_names[0]
        for reviewer in reviewer_names:
            if str(rows_of_reviewers[reviewer].get("reviewed_at", "")) >= str(rows_of_reviewers[latest_reviewer].get("reviewed_at", "")):
                latest_reviewer = reviewer
        row = dict(rows_of_reviewers[latest_reviewer])
        notes:list = []
        for reviewer in reviewer_names:
            reviewer_note = rows_of_reviewers[reviewer].get("note", "")
            if reviewer_note:
                notes.append(f'{reviewer}: {reviewer_note}')
        row["reviewer"] = ",".join(reviewer_names)
        row["note"] = " / ".join(notes)
        if len(reviewer_names) > 1:
            row["verdicts"] = verdicts                   # 두 사람 이상일 때만 각자 판정을 남김

        distinct_verdicts = set(verdicts.values())
        is_agreed = len(distinct_verdicts) == 1 and list(distinct_verdicts)[0] in LABEL_VALUES
        if is_agreed:
            row["label"] = list(distinct_verdicts)[0]
            row["verdict"] = row["label"]
            merged.append(row)
        else:                                            # 불일치 (또는 값이 틀림) → 재검수 대기
            row["label"] = ""
            row["verdict"] = ""
            pending.append(row)
    return merged, pending
