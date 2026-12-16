#----------------------------------------------------------------------
# AR-009 전문(BM25) 분석기 변형 — 인덱스 정의 · 질의 모양 · 색인 필드 만들기
# - 변형 (설정 [mongo].text_variant, 기본 'nori')
#     nori        : 지금 그대로 — text · doc_title 을 lucene.korean(Nori 형태소)으로 (인덱스 chunks_text)
#     nori+bigram : 같은 text 를 Nori 와 한글 2글자 조각(ko_bigram) 두 분석기로 함께 색인(multi),
#                   검색 때 compound.should 로 둘 다 묻고 바이그램 점수에 낮은 가중치 (인덱스 chunks_text_multi)
#     bigram      : 한글 2글자 조각만 (참고용 — 단독 성능 확인, 인덱스 chunks_text_bigram)
#     kiwi        : 색인 때 Kiwi 형태소(명사 · 어간 · 외국어 · 숫자)를 text_morph 필드에 공백으로 이어 저장,
#                   lucene.whitespace 로 검색 (인덱스 chunks_text_morph) — 질의도 같은 처리
# - ko_bigram 분석기 : 한글 구간만 뽑아(regexCaptureGroup) 2글자 조각(nGram 2~2) — 영문 · 숫자 · 한 글자는 만들지 않음
#   => 한 글자 질의어("법", "팀")는 바이그램이 못 찾으므로 nori+bigram 에서 Nori 갈래가 맡는다
# - 2안(mongot 가 사용자 정의 분석기를 못 쓸 때) : hangul_bigrams() 로 text_bigram 필드를 직접 만들어 lucene.whitespace
#   => 2026-12-16 mongodb-atlas-local 에서 1안이 동작해(T001) 측정은 1안으로 했다. 2안은 필드 생성만 남겨 둔다
# - 설치 : kiwi 변형만 uv pip install kiwipiepy==0.26.0 kiwipiepy-model==0.26.0 (다른 변형은 설치 불필요)
# - 출처 : https://www.mongodb.com/docs/atlas/atlas-search/analyzers/custom/
#          https://www.mongodb.com/docs/atlas/atlas-search/analyzers/multi/
#          https://github.com/bab2min/kiwipiepy
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_adapters.text_variants import hangul_bigrams, variant_text_definition, text_variant_operator
# hangul_bigrams("문서중앙화시스템의 MPower")        # → '문서 서중 중앙 앙화 화시 시스 스템 템의'
# name, definition = variant_text_definition("nori+bigram", base_definition)   # 인덱스 이름 · 정의
# compound = text_variant_operator("nori+bigram", "연차휴가 일수", {"nori": 1.0, "bigram": 0.3})
#--------------------------------------------------------------------------------
import copy
import re

__all__ = ["TEXT_VARIANTS", "VARIANT_INDEX_NAMES", "EXTRA_TEXT_FIELDS", "KO_BIGRAM_ANALYZER", "DEFAULT_TEXT_WEIGHTS",
           "hangul_bigrams", "KiwiMorph", "variant_text_definition", "text_variant_operator", "make_extra_text_fields",
           "variant_index_name"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
TEXT_VARIANTS = ["nori", "nori+bigram", "bigram", "kiwi"]       # 고를 수 있는 분석기 변형 (첫째가 기본)

# 변형 → 전문 인덱스 이름 (nori 는 [mongo].text_index 를 그대로 쓰므로 None)
VARIANT_INDEX_NAMES = {
    "nori": None,
    "nori+bigram": "chunks_text_multi",
    "bigram": "chunks_text_bigram",
    "kiwi": "chunks_text_morph",
}

EXTRA_TEXT_FIELDS = ["text_morph", "text_bigram"]   # 색인 때 더 만들 수 있는 필드 ([index].extra_text_fields)
DEFAULT_TEXT_WEIGHTS = {"nori": 1.0, "bigram": 0.3}  # nori+bigram 때 갈래 점수에 곱할 값 (score.boost)
BIGRAM_MULTI_NAME = "bigram"                         # multi 분석기 이름 (경로 {"value": "text", "multi": "bigram"})

# 한글 구간만 뽑아 2글자 조각 — 영문 · 숫자 · 한 글자 구간은 조각을 만들지 않음(omit)
KO_BIGRAM_ANALYZER = {
    "name": "ko_bigram",
    "charFilters": [],
    "tokenizer": {"type": "regexCaptureGroup", "pattern": "([가-힣]+)", "group": 1},   # 한글 음절이 이어진 구간 하나 = 토큰 하나
    "tokenFilters": [{"type": "nGram", "minGram": 2, "maxGram": 2, "termNotInBounds": "omit"}],   # 2글자 조각, 한 글자 토큰은 버림
}

HANGUL_RUN = re.compile(r"[가-힣]+")      # 한글 음절이 이어진 구간

# Kiwi 품사 중 남길 것 — 명사 · 수사 · 어근 · 동사 · 형용사 어간 · 외국어 · 숫자 · 한자 (조사 · 어미 · 기호는 버림)
KIWI_KEEP_TAGS = {"NNG", "NNP", "NNB", "NR", "NP", "XR", "VV", "VA", "SL", "SN", "SH"}


#----------------------------------------------------------------------
# 한글 2글자 조각 만들기 (2안 text_bigram 필드용 · 시험용) => ko_bigram 분석기와 같은 규칙
# -in : text = '문서중앙화시스템의 MPower 3.0'
# -out: bigrams:str = '문서 서중 중앙 앙화 화시 시스 스템 템의' (공백으로 이음, 영문 · 숫자 · 한 글자는 없음)
#----------------------------------------------------------------------
def hangul_bigrams(text:str)->str:
    bigrams:list = []
    if not text:
        return ""
    for run_match in HANGUL_RUN.finditer(text):
        run = run_match.group(0)                    # 한글 구간 하나 ('문서중앙화시스템의')
        if len(run) < 2:
            continue                                # 한 글자 구간은 조각이 없음 (Nori 갈래가 맡음)
        for position in range(len(run) - 1):
            bigrams.append(run[position:position + 2])
    return " ".join(bigrams)


#######################################################################################################
# Kiwi 형태소 — 처음 쓸 때 한 번만 불러옴 (kiwipiepy 는 kiwi 변형에서만 필요)
#######################################################################################################
class KiwiMorph:
    _kiwi = None            # 클래스 공유 Kiwi 객체 (모델을 한 번만 읽으려고 — 약 1초)

    #------------------------------------------------------------------
    # Kiwi 객체 얻기 => 설치 안 돼 있으면 설치 안내가 든 ImportError
    #------------------------------------------------------------------
    @classmethod
    def kiwi(cls):
        if cls._kiwi is None:
            try:
                from kiwipiepy import Kiwi          # pip install kiwipiepy==0.26.0 kiwipiepy-model==0.26.0
            except ImportError as e:
                raise ImportError('kiwi 변형에는 kiwipiepy 가 필요함 => uv pip install kiwipiepy==0.26.0 '
                                  f'kiwipiepy-model==0.26.0 ({e})')
            cls._kiwi = Kiwi()
        return cls._kiwi

    #------------------------------------------------------------------
    # 글 → 남길 형태소만 공백으로 이은 글
    # -in : text = '문서중앙화시스템의 연차휴가 신청은 MPower에서'
    # -out: morph_text:str = '문서 중앙 시스템 연차 휴가 신청 mpower' (영문은 소문자)
    #------------------------------------------------------------------
    @classmethod
    def morph_text(cls, text:str)->str:
        if not text or not text.strip():
            return ""
        tokens = cls.kiwi().tokenize(text)
        forms:list = []
        for token in tokens:
            if token.tag not in KIWI_KEEP_TAGS:
                continue                            # 조사 · 어미 · 기호 등은 버림
            forms.append(token.form.lower())        # 영문 약어는 소문자로 (whitespace 분석기는 대소문자를 구분하므로)
        return " ".join(forms)


#----------------------------------------------------------------------
# 변형 → 전문 인덱스 이름
# -in : variant = 'nori+bigram', base_index = 'chunks_text' (nori 일 때 쓰는 [mongo].text_index)
# -option : index_names = 변형별 이름 바꾸기 {"kiwi": "my_morph"} (default=None → VARIANT_INDEX_NAMES)
# -out: index_name:str
#----------------------------------------------------------------------
def variant_index_name(variant:str, base_index:str, index_names:dict|None=None)->str:
    assert variant in TEXT_VARIANTS, f'variant is wrong:{variant}'
    if index_names and index_names.get(variant):
        return index_names[variant]
    if variant == "nori":
        return base_index
    return VARIANT_INDEX_NAMES[variant]


#----------------------------------------------------------------------
# 변형 인덱스 정의 => 지금 Nori 인덱스 정의(필터 필드 포함)를 복사해 글 필드만 바꾼다
#   => acl_groups · doc_id · (판 필터 valid_from …) 같은 거르기 필드는 그대로라 검색 필터가 똑같이 동작
# -in : variant = 'nori+bigram', base_definition = chunks_text 정의 {"mappings": {"fields": {...}}}
# -out: definition:dict
#----------------------------------------------------------------------
def variant_text_definition(variant:str, base_definition:dict)->dict:
    assert variant in TEXT_VARIANTS, f'variant is wrong:{variant}'
    assert "mappings" in base_definition, f'base_definition is wrong'
    definition = copy.deepcopy(base_definition)
    fields:dict = definition["mappings"].setdefault("fields", {})
    nori_field = {"type": "string", "analyzer": "lucene.korean"}       # 기준 Nori 필드

    #-------------------------------------------------------------------
    if variant == "nori":
        return definition
    #-------------------------------------------------------------------
    elif variant == "nori+bigram":
        # text · doc_title 을 Nori 로, 같은 글을 multi 'bigram' 이름으로 ko_bigram 에도
        multi_field = dict(nori_field)
        multi_field["multi"] = {BIGRAM_MULTI_NAME: {"type": "string", "analyzer": KO_BIGRAM_ANALYZER["name"]}}
        fields["text"] = multi_field
        fields["doc_title"] = copy.deepcopy(multi_field)
        definition["analyzers"] = [copy.deepcopy(KO_BIGRAM_ANALYZER)]
    #-------------------------------------------------------------------
    elif variant == "bigram":
        bigram_field = {"type": "string", "analyzer": KO_BIGRAM_ANALYZER["name"]}
        fields["text"] = bigram_field
        fields["doc_title"] = dict(bigram_field)
        definition["analyzers"] = [copy.deepcopy(KO_BIGRAM_ANALYZER)]
    #-------------------------------------------------------------------
    else:   # kiwi
        # 글 필드는 색인에서 빼고 text_morph(공백으로 이은 형태소)만 whitespace 로 — 제목은 청크 머리말 줄에 이미 들어 있음
        fields.pop("text", None)
        fields.pop("doc_title", None)
        fields["text_morph"] = {"type": "string", "analyzer": "lucene.whitespace"}
    return definition


#----------------------------------------------------------------------
# 변형별 $search 질의 연산자 (compound 의 must / should 부분) — filter 는 부르는 쪽이 붙인다
# -in : variant = 'nori+bigram', query_text = '연차휴가 일수'
# -option : weights = {"nori": 1.0, "bigram": 0.3} (nori+bigram 때만, default=DEFAULT_TEXT_WEIGHTS)
# -out: compound:dict = {"must": [...]} 또는 {"should": [...], "minimumShouldMatch": 1}
#----------------------------------------------------------------------
def text_variant_operator(variant:str, query_text:str, weights:dict|None=None)->dict:
    assert variant in TEXT_VARIANTS, f'variant is wrong:{variant}'
    if weights is None:
        weights = DEFAULT_TEXT_WEIGHTS
    text_paths = ["text", "doc_title"]                                    # Nori · 바이그램 인덱스의 글 필드
    bigram_paths = [{"value": "text", "multi": BIGRAM_MULTI_NAME},        # multi 인덱스 안 바이그램 쪽
                    {"value": "doc_title", "multi": BIGRAM_MULTI_NAME}]

    #-------------------------------------------------------------------
    if variant == "nori" or variant == "bigram":
        # 둘 다 경로는 text · doc_title — 분석기는 인덱스가 정함 (chunks_text = Nori, chunks_text_bigram = ko_bigram)
        return {"must": [{"text": {"query": query_text, "path": text_paths}}]}
    #-------------------------------------------------------------------
    elif variant == "nori+bigram":
        nori_weight = float(weights.get("nori", 1.0))
        bigram_weight = float(weights.get("bigram", 0.3))
        nori_clause = {"text": {"query": query_text, "path": text_paths,
                                "score": {"boost": {"value": nori_weight}}}}
        bigram_clause = {"text": {"query": query_text, "path": bigram_paths,
                                  "score": {"boost": {"value": bigram_weight}}}}
        # 둘 중 하나만 맞아도 후보 (바이그램만 맞는 띄어쓰기 변형 · 사전에 없는 말을 살리려고)
        return {"should": [nori_clause, bigram_clause], "minimumShouldMatch": 1}
    #-------------------------------------------------------------------
    else:   # kiwi
        morph_query = KiwiMorph.morph_text(query_text)
        if morph_query == "":
            morph_query = query_text            # 형태소가 하나도 안 남으면(기호만 등) 질의 그대로 — 빈 질의는 $search 오류
        return {"must": [{"text": {"query": morph_query, "path": "text_morph"}}]}


#----------------------------------------------------------------------
# 색인 때 더 만들 필드 => 청크 행마다 text_morph · text_bigram (설정 [index].extra_text_fields)
# -in : chunk_rows = [{"text": …}, …] (제자리에서 필드를 더함), field_names = ['text_morph']
# -out: count:int = 필드를 더한 청크 수
#----------------------------------------------------------------------
def make_extra_text_fields(chunk_rows:list, field_names:list)->int:
    count:int = 0
    if not field_names:
        return count
    for field_name in field_names:
        assert field_name in EXTRA_TEXT_FIELDS, f'field_name is wrong:{field_name}'
    for row in chunk_rows:
        text = row.get("text") or ""
        if "text_morph" in field_names:
            row["text_morph"] = KiwiMorph.morph_text(text)
        if "text_bigram" in field_names:
            row["text_bigram"] = hangul_bigrams(text)
        count += 1
    return count
