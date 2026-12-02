#----------------------------------------------------------------------
# 온톨로지 추출 — 이름 정규화 · 엔티티 id 만들기 · 금액 읽기 (온톨로지통합 설계서 5.2 · 5.3)
# - 표준 라이브러리만 쓴다 (블록은 arag_core 밖을 import 하지 않는다 — 설계서 16.5)
# - id 규칙 : "<클래스 접두사>:<정규화된 이름>" — Plan/ontology/regulation_schema.yaml classes.*.prefix
#     · Regulation  : reg:<규정이름>@<시행일>       (이 문서 규정) / reg:<규정이름> (다른 규정 언급 — 조립기가 최신판으로 바꿈)
#     · BenefitRule : rule:<doc_id>:<요약>           (지급기준은 문서마다 다르다)
#     · Condition   : cond:<doc_id>:<조건 앞 40자>
#     · Article     : art:<규정 id>:<조항 제목>       (조항 번호는 판마다 바뀌므로 쓰지 않는다)
#     · Amount      : amt:<값><단위>:<기간>[:<기준>]  (같은 값이면 어느 규정이든 같은 노드)
#     · 그 밖       : <접두사>:<이름>                (Benefit · Event · EligibleGroup · Role · Document 는 문서를 넘어 공유)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_extract.normalize import norm_name, make_entity_id, quote_values
# norm_name("본인 결혼")        # => '본인결혼'
# quote_values("50만원, 5일")   # => {500000.0, 50.0, 5.0}
#--------------------------------------------------------------------------------
import re
import unicodedata

__all__ = ["norm_name", "make_entity_id", "quote_values", "format_value", "parse_title_meta", "build_alias_lookup"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# 이름에서 지울 것 — 공백 · 문장부호 (한글 · 영문 · 숫자 · % · @ 만 남긴다)
NAME_NOISE_PATTERN = re.compile(r"[^0-9A-Za-z가-힣%@]")
# 금액 · 수 — '500,000' · '50만' · '2백만' · '1.5' (뒤에 한국어 단위가 붙으면 곱한다)
VALUE_PATTERN = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(억|천만|백만|만|천|백)?")
KOREAN_UNITS = {"억": 100000000, "천만": 10000000, "백만": 1000000, "만": 10000, "천": 1000, "백": 100}
# 파일 이름의 날짜 — '03.경조사지원규정_12.01.01' · '27.프로젝트 교통비 지원_25.07.01'
TITLE_DATE_PATTERN = re.compile(r"[_(](\d{2})\.(\d{2})\.(\d{2})")
TITLE_DATE_COMPACT = re.compile(r"\((\d{2})(\d{2})(\d{2})\)")   # [bong][2026-12-02] '(101102)' 처럼 점 없는 날짜 (취업규칙 2010판)
# 파일 이름 앞 번호 — '03.' · '38_'
TITLE_NUMBER_PATTERN = re.compile(r"^\d+[._]\s*")
CONDITION_ID_CHARS = 40        # 조건 id 에 쓸 앞글자 수 (긴 조건 문장을 id 로 다 쓰지 않으려고)


#----------------------------------------------------------------------
# 이름 정규화 => NFC, 공백 · 문장부호 제거, 영문 소문자
# -in : name = '본인 결혼(배우자)'
# -out: normalized:str = '본인결혼배우자'
#----------------------------------------------------------------------
def norm_name(name:str)->str:
    nfc_name = unicodedata.normalize("NFC", str(name or ""))
    compact_name = NAME_NOISE_PATTERN.sub("", nfc_name)
    return compact_name.lower()


#----------------------------------------------------------------------
# 값 글자로 => 정수면 소수점 없이 ('500000'), 아니면 그대로 ('0.5')
# -in : value = 500000.0
# -out: text:str
#----------------------------------------------------------------------
def format_value(value:float)->str:
    if float(value).is_integer():
        return str(int(value))
    return str(value)


#----------------------------------------------------------------------
# 엔티티 id 만들기
# -in : type_name = 'BenefitRule', name = '본인 결혼 → 휴가 5일', props = {...}
# -in : prefix = 스키마의 클래스 접두사 ('rule'), doc_id = 'd_4ff5…', reg_id = 'reg:경조사지원규정@2012-01-01'
# -out: entity_id:str = 'rule:d_4ff5…:본인결혼휴가5일'  (만들 수 없으면 '')
#----------------------------------------------------------------------
def make_entity_id(type_name:str, name:str, props:dict, prefix:str, doc_id:str, reg_id:str)->str:
    normalized = norm_name(name)

    #-------------------------------------------------------------------
    if type_name == "Amount":
        # 금액은 이름이 아니라 값 · 단위 · 기간 · 기준으로 — 같은 50만원이면 같은 노드
        value = props.get("value")
        unit = props.get("unit")
        if value is None or not unit:
            return ""
        period = props.get("period") or "na"
        entity_id = f'{prefix}:{format_value(value)}{unit}:{period}'
        basis = norm_name(props.get("basis") or "")
        if basis:
            entity_id += f':{basis}'
        return entity_id
    #-------------------------------------------------------------------
    if normalized == "":
        return ""
    #-------------------------------------------------------------------
    if type_name == "Regulation":
        return f'{prefix}:{normalized}'                  # 다른 규정 언급 (시행일 모름) — 이 문서 규정은 블록이 따로 만든다
    #-------------------------------------------------------------------
    if type_name == "BenefitRule":
        return f'{prefix}:{doc_id}:{normalized}'
    #-------------------------------------------------------------------
    if type_name == "Condition":
        return f'{prefix}:{doc_id}:{normalized[:CONDITION_ID_CHARS]}'
    #-------------------------------------------------------------------
    if type_name == "Article":
        return f'{prefix}:{reg_id}:{normalized}'
    #-------------------------------------------------------------------
    return f'{prefix}:{normalized}'


#----------------------------------------------------------------------
# 인용문에 나오는 값 모음 => 한국어 단위를 곱한 값과 숫자 그대로를 모두 넣는다
#   '50만원' → {500000, 50},  '500,000' → {500000},  '2백만원' → {2000000, 2},  '50%' → {50}
# -in : quote = '본인 결혼 5일 500,000'
# -out: values:set = {5.0, 500000.0}
#----------------------------------------------------------------------
def quote_values(quote:str)->set:
    values:set = set()
    for match in VALUE_PATTERN.finditer(quote or ""):
        number = float(match.group(1).replace(",", ""))
        values.add(number)
        unit = match.group(2)
        if unit:
            values.add(number * KOREAN_UNITS[unit])
    return values


#----------------------------------------------------------------------
# 파일 이름에서 규정 이름 · 날짜 추정 (LLM 메타 추출이 실패했을 때 쓰는 예비값)
# -in : title = '03.경조사지원규정_12.01.01'
# -out: (name:str, date:str|None) = ('경조사지원규정', '2012-01-01')
#----------------------------------------------------------------------
def parse_title_meta(title:str):
    date = None
    match = TITLE_DATE_PATTERN.search(title or "")
    if match is None:
        # [bong][2026-12-02] 점 없는 날짜 — 못 읽으면 시행일이 'unknown' 이 되어 버전 순서가 거꾸로 이어졌다
        match = TITLE_DATE_COMPACT.search(title or "")
    if match:
        date = f'20{match.group(1)}-{match.group(2)}-{match.group(3)}'

    name = TITLE_NUMBER_PATTERN.sub("", title or "")
    name = TITLE_DATE_PATTERN.split(name)[0]             # 날짜 앞까지
    name = name.split("(")[0].strip(" _")                # '(모코엠시스)' 같은 꼬리 떼기
    return name, date


#----------------------------------------------------------------------
# 별칭 사전 → 찾기표 => {(접두사, 정규화 이름): 대표 id}
#   스키마 aliases = {"role:대표이사": ["대표이사", "사장"], …}
# -in : aliases = 스키마의 aliases dict
# -out: lookup:dict = {("role", "사장"): "role:대표이사", …}
#----------------------------------------------------------------------
def build_alias_lookup(aliases:dict)->dict:
    lookup:dict = {}
    for canonical_id, names in (aliases or {}).items():
        prefix = canonical_id.split(":", 1)[0]
        for alias_name in names:
            lookup[(prefix, norm_name(alias_name))] = canonical_id
    return lookup
