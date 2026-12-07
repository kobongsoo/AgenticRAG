#----------------------------------------------------------------------
# 여러 블록 · 색인기가 함께 쓰는 글 도우미 (표준 라이브러리만)
# - 블록은 arag_core 밖을 import 하지 않으므로(16.5) 공용 글 처리는 여기에 둔다
#----------------------------------------------------------------------
import json
import re
import unicodedata

__all__ = ["strip_prefix_line", "normalize_for_match", "has_cjk_ideograph", "extract_json", "extract_numbers", "is_refusal_text",
           "is_refusal_first_sentence"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# 인용문 비교에 방해되는 기호 · 공백 (MD 표 칸 '|' · 제목 '#' · 목록 '-' 포함)
MATCH_NOISE_PATTERN = re.compile(r"[\s|#>*`·\-–—_:;,.()\[\]【】「」『』\"'“”‘’]")
# 한자(중국어) — 답에 섞이면 다시 생성 (DecideRAG [측정] 실패 유형, 설계서 6.7)
CJK_IDEOGRAPH_PATTERN = re.compile(r"[一-鿿]")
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
