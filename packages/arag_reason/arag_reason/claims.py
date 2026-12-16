#----------------------------------------------------------------------
# AR-001 클레임 만들기 — 사실(Fact) · 질문 열거 항목 → 클레임 목록 (specs/AR-001-claim-sufficiency-replan)
# - 클레임 출처 1) Summarize · Aggregate 가 만든 사실 Fact.claim (새 분해기를 만들지 않음 — 검토 반영)
#              2) 질문에 열거된 요구 항목("A와 B, C" · "A·B" · "A 및 B") 중 대응하는 사실이 없는 것 (US3)
# - LLM 은 쓰지 않는다 (규칙만) → 빠르고 결과가 늘 같다
# - 판정(Jev)은 block.py 의 Reason._judge_claims 가 한다. 여기서는 목록만 만든다
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_reason.claims import build_claims, extract_question_items
# extract_question_items("출장비 한도와 승인권자, 정산 기한을 알려줘")   # => ["출장비 한도", "승인권자", "정산 기한"]
# claims = build_claims(facts=facts, question="…", max_claims=6, merge_overlap=0.3)
# [claim.text for claim in claims]
#--------------------------------------------------------------------------------
import re

from arag_core.contracts import Claim, Fact

__all__ = ["item_stems", "select_evidence_for_item", "is_absence_fact", "claim_words", "word_overlap", "question_overlap", "extract_question_items", "item_covered", "build_claims"]


#======================================================================
# 질문 열거 항목 규칙에 쓰는 상수
#======================================================================
# 질문 끝의 요청 · 물음 표현 — 이것부터 뒤는 잘라 낸다 ("정산 기한을 알려줘" → "정산 기한을")
QUESTION_TAIL_PATTERN = re.compile(
    r"\s*(알려\s*줘|알려\s*주세요|알려\s*주십시오|알려\s*줄래|가르쳐\s*줘|말해\s*줘|정리해\s*줘|"
    r"무엇인가요|무엇인가|무엇입니까|뭐야|뭔가요|뭐예요|어떻게\s*되나요|어떻게\s*돼|어떻게\s*됩니까|"
    r"얼마인가요|얼마야|얼마입니까|궁금합니다|궁금해|있나요|인가요|입니까)\s*[?？.!]*\s*$")

# 항목을 나누는 구분자 — 쉼표 · 가운뎃점 · '및' · '그리고' · '와/과 '(낱말 끝 조사)
# => '와/과' 앞 글자는 한글 또는 자리표시(\u0000 — 보호한 '결과' 같은 낱말의 끝)여야 한다
SPLIT_PATTERN = re.compile(r"\s*[,，、·ㆍ/]\s*|\s+및\s+|\s+그리고\s+|(?<=[가-힣\u0000])(?:와|과)\s+")

# '과' · '와' 로 끝나지만 조사가 아닌 낱말 — 이 낱말 뒤에서는 나누지 않는다 (결과 보고 → 결 / 보고 로 잘리지 않게)
NOT_PARTICLE_WORDS = ["결과", "효과", "성과", "사과", "부과", "통과", "초과", "경과", "학과", "교과",
                      "일과", "인과", "기와", "전과", "이과", "문과", "외과", "내과"]

# 항목이 이 글자로 끝나면 명사 항목이 아니라 서술(동사 · 형용사)로 보고 버린다 ("상의해야 하나요" · "필요한지")
# [bong][2026-12-16] v2 실측: 구어체 질문의 절("…회사에서 얼마 받아" · "…조사는 누가 하고")이 항목으로 잡혀 헛 재검색
# => 반말 어미(아 · 어 · 해 · 돼 · 면 · 서 · 고 · 야)도 서술로 본다. '고' 로 끝나는 명사는 NOUNS_ENDING_GO 로 살린다
VERB_ENDINGS = ("요", "다", "까", "나", "지", "니", "죠", "아", "어", "해", "돼", "면", "서", "고", "야", "데")
NOUNS_ENDING_GO = ("보고", "공고", "광고", "경고", "재고", "사고", "신고", "원고", "최고", "금고", "창고")

# [bong][2026-12-16] 물음 낱말 — 항목 안에 있으면 명사구가 아니라 물음 절 ("호텔비 하루 한도 얼마고")
QUESTION_WORDS = ("누가", "누구", "얼마", "얼마나", "어디", "어디서", "언제", "어떻게", "무엇", "뭐", "왜", "몇")

# [bong][2026-12-16] 항목 중간 낱말이 이 조사로 끝나면 절로 본다 ("우리 매장에서 공무원" · "조사는 누가 하고")
MIDDLE_PARTICLES = ("에서", "에게", "으로", "로", "은", "는", "이", "가", "을", "를", "에", "랑", "와", "과", "도")

# 항목 끝에 붙은 조사 — 떼어 낸다 ("정산 기한을" → "정산 기한")
# => 을 · 를 · 은 · 는 만 뗀다. '이 · 가 · 도 · 의' 는 낱말 끝 글자와 겹쳐 잘못 뗀다 ("한도" → "한", "휴가" → "휴")
TRAILING_PARTICLE_PATTERN = re.compile(r"(을|를|은|는)$")

# [bong][2026-12-16] '없음'을 말하는 사실 — Summarize 가 "…규정은 근거에 명시되어 있지 않음" 같은 사실을 만든다 (실측)
# => 주장이 아니라 빠진 항목 표시이므로 클레임으로 판정하지 않고, 질문 항목 대응 검사에서도 뺀다
# => 추측("…것으로 보인다")도 문서가 말한 사실이 아니므로 같이 뺀다
#    (그대로 두면 긴 문장 전체가 재검색 질의가 되고, 그 항목이 '대응 사실 있음'으로 가려진다)
ABSENCE_PATTERN = re.compile(r"(명시되어\s*있지\s*않|명시되지\s*않|포함되어\s*있지\s*않|포함되지\s*않|확인되지\s*않|"
                             r"확인할\s*수\s*없|찾을\s*수\s*없|나와\s*있지\s*않|규정이\s*없|언급(이|되어)?\s*(없|있지\s*않)|"
                             # [bong][2026-12-16] v2 2회차 실측 추가 — B011 "…규정은 근거 문서에 존재하지 않는다"
                             r"존재하지\s*않|기재되(어\s*있)?지\s*않|언급되지\s*않|"
                             # [bong][2026-12-16] 추측 사실 — D014 "…차단하지 않는 것으로 보인다" 하나로 J6 0.88 문항이 1 → 3 라운드
                             r"것으로\s*보인|것\s*같|추정(된|됨|할)|로\s*보임)")

MIN_ITEM_CHARS = 2          # 항목 최소 글자 수 (이보다 짧으면 버림 — "A" · "등" 같은 조각)
MAX_ITEM_CHARS = 20         # [bong][2026-12-16] 30 → 20 : 항목 최대 글자 수 (이보다 길면 열거 항목이 아니라 문장으로 봄)
MAX_ITEM_WORDS = 4          # [bong][2026-12-16] 낱말이 이보다 많으면 절(문장 조각) — 항목은 "국내 출장 일비" 같은 짧은 명사구
# [bong][2026-12-16] 0.5 → 1.0 : 실측에서 "출장 정산 기한" 이 "숙박비는 실비 정산한다" 에 2/3 겹쳐 '대응 있음'으로 가려졌다
# => 항목 낱말이 모두 들어 있어야 대응으로 본다. 엄격해서 잘못 넣은 질문 클레임은 J7 이 '확인됨'으로 걸러 준다 (비용 Jev 1회)
ITEM_COVER_RATIO = 1.0      # 항목 낱말 중 이 비율 이상이 사실 글에 있으면 "대응하는 사실이 있다"


#----------------------------------------------------------------------
# [bong][2026-12-16] '없음'을 말하는 사실인지 => "정산 기한 규정은 근거에 포함되지 않는다" 같은 것
# -in : fact = Fact(claim='출장 정산 기한에 대한 규정은 근거에 명시되어 있지 않음')
# -out: True = 없음 사실 (클레임 · 항목 대응에서 뺌)
#----------------------------------------------------------------------
def is_absence_fact(fact:Fact)->bool:
    found = ABSENCE_PATTERN.search(fact.claim)
    return found is not None


#----------------------------------------------------------------------
# 글 → 낱말 집합 => 숫자 · 기호를 지우고 2글자 이상 낱말만 (arag_aggregate.claim_overlap 과 같은 규칙)
# -in : text = '출장비 한도는 1일 10만원'
# -out: words:set = {'출장비', '한도는', '만원'}
#----------------------------------------------------------------------
def claim_words(text:str)->set:
    words:set = set()
    for raw_word in text.split():
        # 글자(한글 · 영문)만 남김 — 숫자 · 기호는 지움
        letters:list = []
        for char in raw_word:
            if char.isalpha():
                letters.append(char)
        word = "".join(letters)
        if len(word) >= 2:
            words.add(word)
    return words


#----------------------------------------------------------------------
# 두 글의 낱말 겹침 (Jaccard) => 중복 클레임 합치기에 씀
# -in : text_a = '본인 결혼 휴가 5일', text_b = '본인 결혼 휴가 7일'
# -out: overlap:float = 0~1 (위 예는 1.0)
#----------------------------------------------------------------------
def word_overlap(text_a:str, text_b:str)->float:
    words_a = claim_words(text_a)
    words_b = claim_words(text_b)
    if len(words_a) == 0 or len(words_b) == 0:
        return 0.0
    common_words = words_a & words_b        # 둘 다 있는 낱말
    all_words = words_a | words_b           # 어느 한쪽이라도 있는 낱말
    return len(common_words) / len(all_words)


#----------------------------------------------------------------------
# 클레임 글이 질문과 얼마나 겹치는지 => max_claims 보다 많을 때 자르는 순서 (많이 겹치는 것부터 남김)
# => 낱말이 조사까지 붙어 있어 정확히 같지 않으므로, 클레임 낱말이 질문 글 안에 '들어 있으면' 겹친 것으로 센다
# -in : text = '출장비 한도는 1일 10만원', question = '출장비 한도와 승인권자는?'
# -out: score:float = 0~1 (클레임 낱말 중 질문에 들어 있는 비율)
#----------------------------------------------------------------------
def question_overlap(text:str, question:str)->float:
    words = claim_words(text)
    if len(words) == 0:
        return 0.0
    hit_count = 0
    for word in words:
        # 조사를 뗀 앞 2글자 이상이 질문에 있으면 겹친 것으로 ("한도는" → "한도")
        stem = TRAILING_PARTICLE_PATTERN.sub("", word)
        if len(stem) < 2:
            stem = word
        if stem in question:
            hit_count += 1
    return hit_count / len(words)


#----------------------------------------------------------------------
# 항목 하나 다듬기 => 앞뒤 공백 · 끝 조사 · 물음표를 떼고, 너무 짧거나 길면 빈 글
# -in : item = '정산 기한을'
# -out: cleaned:str = '정산 기한' (버릴 항목이면 '')
#----------------------------------------------------------------------
def clean_item(item:str)->str:
    cleaned = item.strip().strip("?？.!\"'“”‘’()[]")
    cleaned = cleaned.strip()
    # 끝 조사 떼기 — 떼고 나서 너무 짧아지면 떼지 않음 ("나이" → "나" 방지)
    without_particle = TRAILING_PARTICLE_PATTERN.sub("", cleaned).strip()
    if len(without_particle) >= MIN_ITEM_CHARS:
        cleaned = without_particle
    is_too_short = len(cleaned) < MIN_ITEM_CHARS
    is_too_long = len(cleaned) > MAX_ITEM_CHARS
    is_predicate = cleaned.endswith(VERB_ENDINGS) and not cleaned.endswith(NOUNS_ENDING_GO)   # 서술로 끝나면 항목이 아님
    if is_too_short or is_too_long or is_predicate:
        return ""
    if is_clause_like(cleaned):            # [bong][2026-12-16] 물음 절 · 조사가 낀 절이면 항목이 아님
        return ""
    return cleaned


#----------------------------------------------------------------------
# [bong][2026-12-16] 항목이 명사구가 아니라 절인지 => 낱말 수 · 물음 낱말 · 중간 조사로 판단 (v2 실측 대응)
# -in : item = '우리 매장에서 공무원'
# -out: True = 절 (항목으로 쓰지 않음)
#----------------------------------------------------------------------
def is_clause_like(item:str)->bool:
    words = item.split()
    if len(words) > MAX_ITEM_WORDS:                # 낱말이 많으면 절
        return True
    for word in words:
        if word in QUESTION_WORDS:                 # 물음 낱말이 있으면 물음 절
            return True
    # 마지막 낱말 앞의 낱말이 조사로 끝나면 절 ("국내 출장 일비" 는 통과, "매장에서 공무원" 은 절)
    for word in words[:-1]:
        is_long_enough = len(word) >= 2            # "수" 같은 한 글자 낱말은 조사 검사 안 함
        is_protected = word in NOT_PARTICLE_WORDS  # '결과 · 효과' 의 '과' 는 조사가 아님
        if is_long_enough and not is_protected and word.endswith(MIDDLE_PARTICLES):
            return True
    return False



#----------------------------------------------------------------------
# 질문에서 열거된 요구 항목 뽑기 (규칙만, LLM 없음 — plan.md 결정 3)
# => 'A와 B, C' · 'A·B' · 'A 및 B' 처럼 둘 이상 나열된 경우만 항목으로 본다 (하나뿐이면 빈 목록)
#   1) 질문 끝의 요청 · 물음 표현을 잘라 낸다 ("…을 알려줘")
#   2) '과/와' 로 끝나는 보통 낱말(결과 · 효과 …)은 잠시 다른 글로 바꿔 나누지 않게 한다
#   3) 구분자로 나누고 항목마다 다듬는다
# -in : question = '출장비 한도와 승인권자, 정산 기한을 알려줘'
# -out: items:list = ['출장비 한도', '승인권자', '정산 기한']
#----------------------------------------------------------------------
def extract_question_items(question:str)->list:
    assert question is not None, f'question is None'
    items:list = []

    # 1) 질문 끝 요청 표현 자르기 (여러 줄이면 첫 줄만 — 대화 기록이 붙은 질문 대비)
    first_line = question.strip().split("\n")[0]
    body = QUESTION_TAIL_PATTERN.sub("", first_line).strip()
    body = body.rstrip("?？.!").strip()
    if body == "":
        return items

    # 2) 조사가 아닌 '과/와' 낱말 보호 — '결과 보고' 의 '과 ' 에서 나누지 않게 자리표시로 바꿈
    protected_body = body
    placeholders:dict = {}
    for index, word in enumerate(NOT_PARTICLE_WORDS):
        if word in protected_body:
            placeholder = f'\u0000{index}\u0000'        # 글에 나올 수 없는 글자로 감쌈
            placeholders[placeholder] = word
            protected_body = protected_body.replace(word, placeholder)

    # 3) 구분자로 나누고, 자리표시를 되돌린 뒤 다듬기
    raw_parts = SPLIT_PATTERN.split(protected_body)
    for raw_part in raw_parts:
        if raw_part is None:
            continue
        part = raw_part
        for placeholder, word in placeholders.items():
            part = part.replace(placeholder, word)
        cleaned = clean_item(part)
        if cleaned == "":
            continue
        if cleaned not in items:            # 같은 항목 두 번 넣지 않음
            items.append(cleaned)

    # 둘 이상 나열된 경우만 열거로 본다 — 하나면 질문 전체이므로 J6 가 이미 본다
    if len(items) < 2:
        return []
    return items


#----------------------------------------------------------------------
# 질문 항목에 대응하는 사실이 있는지 => 항목 낱말(조사 뗀 것)이 모두 한 사실 글 안에 들어 있으면 있음 (ITEM_COVER_RATIO)
# -in : item = '정산 기한', facts = [Fact(claim='출장비 한도는 1일 10만원'), …]
# -out: covered:bool = True(대응 사실 있음) | False(없음 → 질문 클레임으로 추가)
#----------------------------------------------------------------------
def item_covered(item:str, facts:list)->bool:
    item_words = claim_words(item)
    if len(item_words) == 0:
        return True                         # 낱말이 없으면 판단할 수 없음 → 있는 것으로 (클레임을 늘리지 않음)

    # 낱말마다 조사 뗀 줄기 — '승인권자는' → '승인권자'
    stems:list = []
    for word in item_words:
        stem = TRAILING_PARTICLE_PATTERN.sub("", word)
        if len(stem) < 2:
            stem = word
        stems.append(stem)

    for fact in facts:
        if is_absence_fact(fact):                       # [bong][2026-12-16] '없음' 사실은 대응으로 치지 않음
            continue
        fact_text = fact.claim + " " + fact.quote       # 사실 글 + 원문 인용 모두에서 찾음
        hit_count = 0
        for stem in stems:
            if stem in fact_text:
                hit_count += 1
        cover_ratio = hit_count / len(stems)
        if cover_ratio >= ITEM_COVER_RATIO:
            return True
    return False


#----------------------------------------------------------------------
# [bong][2026-12-16] 항목 낱말의 줄기 목록 => 조사(을 · 를 · 은 · 는)를 뗀 2글자 이상 낱말
# -in : item = '서울 숙박비 상한액은'
# -out: stems:list = ['서울', '숙박비', '상한액']
#----------------------------------------------------------------------
def item_stems(item:str)->list:
    stems:list = []
    for word in claim_words(item):
        stem = TRAILING_PARTICLE_PATTERN.sub("", word)
        if len(stem) < 2:
            stem = word
        if stem not in stems:
            stems.append(stem)
    return stems


#----------------------------------------------------------------------
# [bong][2026-12-16] 질문 항목 J7 용 근거 고르기 — 항목 낱말이 든 근거만, 많이 든 것부터
# => multi 평가셋 실측: 근거 전체를 이어 붙여 앞 2,400자만 J7 에 주니 뒤쪽 근거(별표 등)의 답을 못 봐
#    부족 12개 중 11개가 오판 (M12 "서울 숙박비 상한액" 0.26). 사실 클레임(J6C)처럼 관련 근거만 보여 준다
#   1) 근거마다 항목 낱말 줄기가 몇 개 들어 있는지 센다 (근거 제목 · 절 경로 포함)
#   2) 하나 이상 든 근거만 남겨, 많이 든 순 → 같으면 원래 순서
# -in : item = '서울 숙박비 상한액', evidence = [Evidence, …] (text · doc_title · path 사용)
# -out: selected:list[Evidence] (없으면 빈 목록 → 호출한 쪽이 근거 전체로 되돌아감)
#----------------------------------------------------------------------
def select_evidence_for_item(item:str, evidence:list)->list:
    stems = item_stems(item)
    if len(stems) == 0:
        return []

    scored:list = []
    for index, evidence_item in enumerate(evidence):
        # 제목 · 절 경로 · 본문을 한 글로 (별표 이름이 경로에만 있는 경우가 있음)
        title_text = " ".join([evidence_item.doc_title] + list(evidence_item.path))
        full_text = title_text + "\n" + evidence_item.text
        hit_count = 0
        for stem in stems:
            if stem in full_text:
                hit_count += 1
        if hit_count > 0:
            scored.append((hit_count, index, evidence_item))

    scored = sorted(scored, key=lambda triple: (-triple[0], triple[1]))      # 많이 든 순, 같으면 원래 순서
    selected:list = []
    for hit_count, index, evidence_item in scored:
        selected.append(evidence_item)
    return selected


#----------------------------------------------------------------------
# 사실 클레임 중복 합치기 => 낱말 겹침이 merge_overlap 이상이면 앞 클레임에 근거 번호만 더함
# -in : facts = [Fact, …], merge_overlap = 0.3
# -out: claims:list[Claim] (source="fact", 사실 순서 유지)
#----------------------------------------------------------------------
def merge_fact_claims(facts:list, merge_overlap:float)->list:
    claims:list = []
    for fact in facts:
        text = fact.claim.strip()
        if text == "":
            continue
        if is_absence_fact(fact):           # [bong][2026-12-16] '없음' 사실은 판정할 주장이 아님 → 질문 항목 클레임이 대신 맡음
            continue
        # 이미 있는 클레임 중 같은 항목 이야기인지 찾기
        same_claim = None
        for claim in claims:
            if word_overlap(claim.text, text) >= merge_overlap:
                same_claim = claim
                break
        #-------------------------------------------------------------------
        if same_claim is None:              # 새 항목 → 클레임 추가
            claims.append(Claim(text=text, source="fact", eids=list(fact.eids)))
        #-------------------------------------------------------------------
        else:                               # 같은 항목 → 근거 번호만 더함
            for eid in fact.eids:
                if eid not in same_claim.eids:
                    same_claim.eids.append(eid)
    return claims


#----------------------------------------------------------------------
# 클레임 목록 만들기 (FR-001)
#   1) 질문 열거 항목 중 대응하는 사실이 없는 것 → source="question" 클레임 (빠진 항목이라 가장 먼저 남김)
#   2) 사실 클레임 — 중복 합치기
#   3) 합이 max_claims 보다 많으면 사실 클레임을 질문과 많이 겹치는 순으로 남김 (사실 원래 순서는 유지)
# -in : facts = Aggregate 출력 사실 목록, question = '출장비 한도와 승인권자, 정산 기한을 알려줘'
# -option : max_claims = 클레임 상한 (default=6), merge_overlap = 중복 합치기 낱말 겹침 문턱 (default=0.3)
# -option : use_question_items = False 면 질문 항목 보강(US3)을 하지 않음 (default=True)
# -out: claims:list[Claim] (판정 전 — p · sufficient 는 None, judged=False)
#----------------------------------------------------------------------
def build_claims(facts:list, question:str, max_claims:int=6, merge_overlap:float=0.3,
                 use_question_items:bool=True)->list:
    assert question, f'question is empty'
    assert max_claims > 0, f'max_claims is wrong'

    # 1) 질문 항목 중 대응 사실이 없는 것
    question_claims:list = []
    if use_question_items:
        items = extract_question_items(question)
        for item in items:
            if not item_covered(item=item, facts=facts):
                question_claims.append(Claim(text=item, source="question"))
    question_claims = question_claims[:max_claims]          # 질문 항목만으로 넘치면 앞에서부터

    # 2) 사실 클레임 (중복 합침)
    fact_claims = merge_fact_claims(facts=facts, merge_overlap=merge_overlap)

    # 3) 남은 자리만큼 사실 클레임 고르기 — 질문과 많이 겹치는 것부터, 같으면 앞 사실부터
    remaining_slots = max_claims - len(question_claims)
    if len(fact_claims) > remaining_slots:
        scored:list = []
        for index, claim in enumerate(fact_claims):
            score = question_overlap(text=claim.text, question=question)
            scored.append((score, index))
        scored = sorted(scored, key=lambda pair: (-pair[0], pair[1]))       # 점수 높은 순, 같으면 원래 순서
        keep_indexes:set = set()
        for score, index in scored[:remaining_slots]:
            keep_indexes.add(index)
        kept_claims:list = []
        for index, claim in enumerate(fact_claims):        # 원래 순서대로 다시 모음 (읽기 쉽게)
            if index in keep_indexes:
                kept_claims.append(claim)
        fact_claims = kept_claims

    return question_claims + fact_claims
