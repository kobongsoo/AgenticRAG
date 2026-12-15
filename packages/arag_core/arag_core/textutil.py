#----------------------------------------------------------------------
# 여러 블록 · 색인기가 함께 쓰는 글 도우미 (표준 라이브러리만)
# - 블록은 arag_core 밖을 import 하지 않으므로(16.5) 공용 글 처리는 여기에 둔다
#----------------------------------------------------------------------
import json
import re
import unicodedata

__all__ = ["strip_prefix_line", "normalize_for_match", "has_cjk_ideograph", "find_foreign_chars", "find_foreign_spans", "extract_json", "extract_numbers", "is_refusal_text",
           "is_refusal_first_sentence"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# 인용문 비교에 방해되는 기호 · 공백 (MD 표 칸 '|' · 제목 '#' · 목록 '-' 포함)
MATCH_NOISE_PATTERN = re.compile(r"[\s|#>*`·\-–—_:;,.()\[\]【】「」『』\"'“”‘’]")
# 한자(중국어) — 답에 섞이면 다시 생성 (DecideRAG [측정] 실패 유형, 설계서 6.7)
CJK_IDEOGRAPH_PATTERN = re.compile(r"[一-鿿]")
# [bong][2026-12-07] 답에 섞이면 안 되는 외국 글자 — 한자(확장 A · 호환 한자 포함) + 일본 가나
#   => 3040-30FF 히라가나 · 가타카나 | 31F0-31FF 가타카나 확장 | 3400-4DBF 한자 확장 A | 4E00-9FFF 한자 | F900-FAFF 호환 한자
FOREIGN_SCRIPT_PATTERN = re.compile(r"[぀-ヿㇰ-ㇿ㐀-䶿一-鿿豈-﫿]")
FOREIGN_SPAN_PATTERN = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")   # 이어 붙은 덩어리 (고쳐 쓰기 때 짚어 줌)
# [bong][2026-12-01] 숫자 (쉼표 · 소수점 포함) — '500,000' · '1.5' · '30'
NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")


#----------------------------------------------------------------------
# 청크 글 맨 앞의 접두 줄 '[문서 > 절]' 떼기 => 부모 절을 이을 때 맨 앞 한 줄만 남기려고 (4.2.4)
# -in : text = '[인사규정 > 제9조]\n③ …'
# -out: 접두 줄을 뗀 글 = '③ …'  (접두 줄이 없으면 그대로)
#----------------------------------------------------------------------
def strip_prefix_line(text:str)->str:
    first_line, separator, rest = text.partition("\n")
    is_prefix_line = first_line.startswith("[") and first_line.endswith("]")
    if is_prefix_line and separator:
        return rest.lstrip("\n")
    return text


#----------------------------------------------------------------------
# 비교용 글 정리 => 공백 · MD 기호 · 문장부호를 지워 인용문이 근거 안에 있는지 비교할 수 있게
# -in : text = '| 경 사 | 본인 결혼 | 5 |'
# -out: '경사본인결혼5'
#----------------------------------------------------------------------
def normalize_for_match(text:str)->str:
    nfc_text = unicodedata.normalize("NFC", text)
    return MATCH_NOISE_PATTERN.sub("", nfc_text)


#----------------------------------------------------------------------
# 한자가 들어 있는지
# -in : text = '경조휴가는 5日'
# -out: True/False
#----------------------------------------------------------------------
def has_cjk_ideograph(text:str)->bool:
    return CJK_IDEOGRAPH_PATTERN.search(text) is not None


#----------------------------------------------------------------------
# [bong][2026-12-07] 답에 섞인 외국 글자(한자 · 일본 가나) 중 근거에 없는 것 찾기
# => qwen4 가 "如下" · "当事者間解決" · "方式进行" 처럼 중국어 · 일본어를 섞는다 (v2 q4p2 4문항)
# => 근거에 원래 있는 표기(甲 · 乙 · 丙 같은 법령 예시)는 그대로 써도 되므로 빼고 센다
# -in : text = '갑(甲)이 如下 처리'
# -in : allowed_text = 근거 글 전체 = '… 甲 이 乙 에게 …'
# -out: foreign_chars:list = ['如', '下']  (처음 나온 순서, 겹치지 않게 · 없으면 [])
#----------------------------------------------------------------------
def find_foreign_chars(text:str, allowed_text:str="")->list:
    foreign_chars:list = []
    for found_char in FOREIGN_SCRIPT_PATTERN.findall(text or ""):
        is_in_evidence = found_char in (allowed_text or "")     # 근거에 있는 글자면 괜찮음
        is_already_listed = found_char in foreign_chars         # 같은 글자는 한 번만
        if is_in_evidence or is_already_listed:
            continue
        foreign_chars.append(found_char)
    return foreign_chars


#----------------------------------------------------------------------
# [bong][2026-12-07] 답에 섞인 외국 글자 덩어리(이어 붙은 한자 · 가나) 중 근거에 없는 글자가 낀 것 찾기
# => 고쳐 쓰기를 부탁할 때 "「方式进行」 를 바꿔라" 처럼 덩어리째 짚어 주려고
# -in : text = '처리方式进行합니다. 甲이 如下'
# -in : allowed_text = '甲'
# -out: foreign_spans:list = ['方式进行', '如下']  (처음 나온 순서, 겹치지 않게)
#----------------------------------------------------------------------
def find_foreign_spans(text:str, allowed_text:str="")->list:
    foreign_spans:list = []
    for found_span in FOREIGN_SPAN_PATTERN.findall(text or ""):
        # 덩어리 안에 근거에 없는 글자가 하나라도 있으면 고칠 대상
        has_new_char = False
        for span_char in found_span:
            if span_char not in (allowed_text or ""):
                has_new_char = True
                break
        if has_new_char and found_span not in foreign_spans:
            foreign_spans.append(found_span)
    return foreign_spans


#----------------------------------------------------------------------
# [bong][2026-12-01] LLM 답에서 JSON 객체 하나 꺼내기
# => 27B(MTP 켬)는 JSON 형식 강제를 못 쓰므로(4.5.1) 프롬프트로 요구하고 여기서 꺼낸다
#    ```json … ``` 울타리 · 앞뒤 설명 글이 있어도 첫 { 부터 짝이 맞는 } 까지를 읽는다
# -in : text = '결과:\n```json\n{"a": 1}\n```'
# -out: obj:dict 또는 None (못 꺼냄)
#----------------------------------------------------------------------
def extract_json(text:str):
    if not text:
        return None
    start = text.find("{")
    while start >= 0:
        depth = 0
        in_string = False
        escaped = False
        for position in range(start, len(text)):
            char = text[position]
            #-------------------------------------------------------------------
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            #-------------------------------------------------------------------
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:position + 1]
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)       # 이 { 로는 안 되면 다음 { 부터
    return None


#----------------------------------------------------------------------
# [bong][2026-12-01] 글 속 숫자 목록 (쉼표 뺀 모양)
# -in : text = '경조금 500,000원, 휴가 5일'
# -out: ['500000', '5']
#----------------------------------------------------------------------
def extract_numbers(text:str)->list:
    numbers:list = []
    for match in NUMBER_PATTERN.finditer(text or ""):
        numbers.append(match.group(0).replace(",", ""))
    return numbers


#----------------------------------------------------------------------
# [bong][2026-12-01] 거절 답인지 — 거절 문장 말고 다른 내용이 거의 없을 때만 거절
# => "…25만원입니다 [E1]. 제공된 문서에서 … 찾을 수 없습니다." 처럼 답한 뒤 일부만 못 찾았다고 덧붙인 것은 거절이 아니다
#    (정답률 개선 2회차: A009 가 이 경우인데 거절로 세져 거절률 · 거절 재시도가 틀어졌다)
# -in : answer = 답 글
# -option : min_other_chars = 거절 문장 · 인용 번호를 뺀 나머지가 이 글자 수보다 적으면 거절 (default=8 — 진짜 거절은 거의 0자)
# -out: True/False
#----------------------------------------------------------------------
FIRST_SENTENCE_PATTERN = re.compile(r"[^.!?\n]*[.!?]?")     # [bong][2026-12-07] 첫 문장 (마침표 · 물음표 · 줄바꿈까지)


#----------------------------------------------------------------------
# [bong][2026-12-07] 첫 문장이 거절 문장인지
# -in : answer = '제공된 문서에서 해당 내용을 찾을 수 없습니다. 문서에는 …'
# -out: True/False
#----------------------------------------------------------------------
def is_refusal_first_sentence(answer:str)->bool:
    stripped_answer = (answer or "").strip()
    first_match = FIRST_SENTENCE_PATTERN.match(stripped_answer)
    if first_match is None:
        return False
    first_sentence = first_match.group(0)
    return "찾을 수 없습니다" in first_sentence


REFUSAL_SENTENCE_PATTERN = re.compile(r"[^.!?\n]*찾을 수 없습니다[^.!?\n]*[.!?]?")
CITATION_MARK_PATTERN = re.compile(r"\[E[^\]]*\]")


def is_refusal_text(answer:str, min_other_chars:int=8)->bool:
    if "찾을 수 없습니다" not in (answer or ""):
        return False
    #==============================================================
    # [bong][2026-12-07] 첫 문장이 거절이면 뒤에 설명이 붙어도 거절
    #   => qwen4 는 "제공된 문서에서 해당 내용을 찾을 수 없습니다. 문서에는 ~만 있고 ~는 없습니다" 처럼 덧붙여
    #      문서에 없는 질문 6개가 거절로 안 세져 "누출" 로 잘못 잡혔다 (doc/생성모델비교_..._20261207.md)
    #   => 답을 먼저 하고 끝에 일부만 못 찾았다고 한 것(A009 모양)은 여전히 거절이 아니다
    #==============================================================
    if is_refusal_first_sentence(answer):
        return True
    without_refusal = REFUSAL_SENTENCE_PATTERN.sub("", answer)       # 거절 문장 지움
    without_citations = CITATION_MARK_PATTERN.sub("", without_refusal)  # 인용 번호 지움
    other_text = re.sub(r"\s", "", without_citations)                 # 공백 지움
    return len(other_text) < min_other_chars


#----------------------------------------------------------------------
# [bong][2026-12-14] 답 첫 줄의 '근거: E2, E4' 떼기 => "근거 먼저 고르기" 로 학습한 소형 모델용 (SFT 3차)
#   => 모델이 먼저 고른 근거 번호는 따로 돌려주고, 사용자에게는 다음 줄부터의 답만 보인다
# -in : text = '근거: E2, E4\n자녀가 결혼하면 … [E2].'
# -out: selected:list|None = ['E2', 'E4'] ('근거: 없음' 이면 [], 근거 줄이 없으면 None)
# -out: body:str = 근거 줄을 뗀 답 (근거 줄이 없으면 text 그대로)
#----------------------------------------------------------------------
EVIDENCE_LINE_PATTERN = re.compile(r"^\s*근거\s*[:：]\s*(.*)$")
EVIDENCE_ID_PATTERN = re.compile(r"E\d+")


def split_evidence_line(text:str):
    first_line, separator, rest = (text or "").partition("\n")
    match = EVIDENCE_LINE_PATTERN.match(first_line)
    if match is None:
        return None, text                                      # 근거 줄이 없음 → 그대로
    selected:list = []
    for eid in EVIDENCE_ID_PATTERN.findall(match.group(1)):   # 'E2, E4' → ['E2', 'E4'] ('없음' 이면 빈 목록)
        if eid not in selected:
            selected.append(eid)
    return selected, rest.strip()
