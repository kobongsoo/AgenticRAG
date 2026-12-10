#----------------------------------------------------------------------
# [bong][2026-12-10] OKF 번들 모델 — DLL(okfb_read_bundle)이 준 JSON 을 Concept · Bundle 객체로
# - 예전 Python OKF 패키지(okf.io · okf.model · okf_gen.concepts)에서 쓰던 것만 같은 이름 · 같은 뜻으로 둔다
#   => 앞머리 해석 · 판 이름 바꾸기 · 링크 경로 풀기는 DLL 이 하고, 여기서는 결과를 담기만 한다
# - 남는 작은 도우미(nfc · 개념 id · 파일 쓰기 · JSON 꺼내기)는 DLL 을 부를 필요가 없는 글자 처리라 Python 으로 둔다
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_okf.model import load_bundle
# bundle = load_bundle(root="../OKF-WikiBuilder/bundles/company")
# concept = bundle.concepts["regulations/경조사지원규정@2012-01-01"]
# concept.title, concept.status(), concept.trust_tier(), concept.resolve_link("<경조@2012/지원기준.md>")
#--------------------------------------------------------------------------------

import json
import os
import re
import unicodedata

from . import okfdll

__all__ = ["Concept", "Bundle", "load_bundle", "TRUST_ORDER", "MARKDOWN_LINK_PATTERN", "link_target_of",
           "nfc", "concept_id_from_path", "read_text", "write_text", "parse_json_content"]

#----------------------------------------------------------------------
# 전역 상수
#----------------------------------------------------------------------
TRUST_ORDER = {"unverified": 0, "machine-confirmed": 1, "human-reviewed": 2}   # 신뢰 등급 순서 (낮음 → 높음)

# 마크다운 링크 [글](<대상>) · [글](대상 "제목") — DLL(okfb-core model.rs MARKDOWN_LINK)과 같은 식
# => 1번 묶음 = 꺾쇠 꼴 대상, 2번 묶음 = 맨 꼴 대상. 찾은 대상 글을 DLL 이 준 links 표로 풀어 쓴다
MARKDOWN_LINK_PATTERN = re.compile(
    r"\[(?:[^\[\]]|\\\[|\\\])*\]\(\s*"
    r"(?:<([^>\n]+)>|((?:[^()\s]|\([^()\s]*\))+))"
    r'(?:\s+"[^"]*")?\s*\)')


#------------------------------------------------------------------
# 유니코드 NFC 정규화
#=> macOS 파일 이름은 한글 자모가 풀린(NFD) 꼴이라, 비교 전에 늘 NFC 로 맞춘다.
#
# -in: text = 아무 글
#
# -out: text = NFC 로 맞춘 글
# -out: error = 예외 없음 (None 은 '' 로)
#------------------------------------------------------------------
def nfc(text)->str:
    return unicodedata.normalize("NFC", str(text or ""))


#------------------------------------------------------------------
# 번들 안 경로 → 개념 id
#=> OKF 규칙: 개념 id 는 번들 안 경로에서 '.md' 를 뺀 것. 역슬래시는 '/' 로 맞춘다.
#
# -in: rel_path = 'regulations/x@2012-01-01.md'
#
# -out: concept_id = 'regulations/x@2012-01-01'
# -out: error = 예외 없음
#------------------------------------------------------------------
def concept_id_from_path(rel_path:str)->str:
    normalized = nfc(str(rel_path).replace("\\", "/"))
    # 끝의 .md 만 뗀다 (중간의 .md 는 그대로)
    return normalized[:-3] if normalized.endswith(".md") else normalized


#------------------------------------------------------------------
# 링크 매치에서 대상 글 꺼내기
#=> MARKDOWN_LINK_PATTERN 의 매치에서 꺾쇠 꼴이면 1번 묶음, 아니면 2번 묶음.
#
# -in: match = MARKDOWN_LINK_PATTERN 매치
#
# -out: target = 링크 대상 글 (DLL links 표의 키와 같은 글)
# -out: error = 예외 없음
#------------------------------------------------------------------
def link_target_of(match)->str:
    return match.group(1) if match.group(1) is not None else (match.group(2) or "")


#------------------------------------------------------------------
# 파일 읽기 (UTF-8)
#
# -in: path = 파일 경로
#
# -out: text = 파일 내용
# -out: error = 파일이 없으면 OSError
#------------------------------------------------------------------
def read_text(path:str)->str:
    with open(path, "r", encoding="utf-8") as file:
        return file.read()


#------------------------------------------------------------------
# 파일 쓰기 — 내용이 같으면 쓰지 않음
#=> 펼친 파일의 수정 시각이 안 바뀌어야 증분 색인이 "그대로" 로 본다.
#    1) 이미 같은 내용이면 False
#    2) 폴더를 만들고 씀
#
# -in: path = 파일 경로
# -in: text = 쓸 내용
#
# -out: written = True 면 실제로 씀
# -out: error = 쓸 수 없으면 OSError
#------------------------------------------------------------------
def write_text(path:str, text:str)->bool:
    if os.path.isfile(path):
        try:
            if read_text(path) == text:
                return False
        except (OSError, UnicodeDecodeError):
            pass    # 읽을 수 없으면 덮어쓴다
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # newline="" — Windows 에서도 '\n' 그대로 (내용 비교 · 지문이 OS 마다 같게)
    with open(path, "w", encoding="utf-8", newline="") as file:
        file.write(text)
    return True


#------------------------------------------------------------------
# LLM 답에서 JSON 객체 하나 꺼내기
#=> LLM 은 ```json 울타리, 앞뒤 설명, 굽은 따옴표를 섞어 쓰기도 하므로 너그럽게 읽는다.
#    1) ``` 울타리 벗기기
#    2) 처음 '{' 부터 마지막 '}' 까지 잘라 json.loads
#    3) 실패하면 굽은 따옴표 · 끝 쉼표를 고쳐 한 번 더
#
# -in: text = LLM 답 글
#
# -out: (data, error) = (dict, '') 또는 (None, '오류 설명')
# -out: error = 예외 없음 (실패는 튜플 두 번째 값으로)
#------------------------------------------------------------------
def parse_json_content(text:str)->tuple:
    raw = str(text or "").strip()
    # 생각 모드 모델이 남긴 <think> 블록은 JSON 이 아니므로 뺀다
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.S)
    if fence:
        raw = fence.group(1).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None, "JSON 객체가 없음"
    candidate = raw[start:end + 1]

    last_error = ""
    for attempt in (candidate, _repair_json(candidate)):
        try:
            data = json.loads(attempt)
        except json.JSONDecodeError as e:
            last_error = f'{e.msg} (위치 {e.pos})'
            continue
        # 탐색 답은 객체여야 하므로 목록 · 글은 실패로 본다
        if isinstance(data, dict):
            return data, ""
        last_error = "JSON 이 객체가 아님"
    return None, last_error


#------------------------------------------------------------------
# 흔한 JSON 실수 고치기 (굽은 따옴표 · 닫는 괄호 앞 쉼표)
#
# -in: text = JSON 후보 글
#
# -out: text = 고친 글
# -out: error = 예외 없음
#------------------------------------------------------------------
def _repair_json(text:str)->str:
    repaired = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    # [1, 2,] · {"a": 1,} 처럼 닫기 직전 쉼표는 JSON 에서 오류라 지운다
    return re.sub(r",\s*([\]}])", r"\1", repaired)


#######################################################################################################
# 개념 하나
#######################################################################################################
#------------------------------------------------------------------
# OKF 개념 (번들 안 .md 파일 하나)
#=> DLL 이 읽은 개념 한 개를 담는다. 예전 okf.model.Concept 와 같은 속성 · 메서드 이름을 쓴다.
#
# -필드: concept_id  = 'regulations/x@2012-01-01' (경로에서 .md 뺀 것)
# -필드: rel_path    = 'regulations/x@2012-01-01.md'
# -필드: type        = 'Regulation' · 'Article' · 'Benefit' …
# -필드: title       = 제목 (없으면 파일 이름)
# -필드: description = 한 줄 설명
# -필드: meta        = 앞머리 dict (내부 이름 — x-arag-* 확장 키 포함)
# -필드: body        = 본문 마크다운
# -필드: tags        = 태그 목록
# -필드: links       = {본문 링크 대상 글: 번들 안 경로 | None} — DLL 이 이 파일 위치 기준으로 푼 것
#------------------------------------------------------------------
class Concept:

    #------------------------------------------------------------------
    # DLL JSON 한 항목으로 만들기
    #
    # -in: data = okfb_read_bundle 결과의 concepts[i]
    #
    # -out: 없음
    # -out: error = 필수 키(rel_path)가 없으면 KeyError
    #------------------------------------------------------------------
    def __init__(self, data:dict):
        self.rel_path:str = nfc(data["rel_path"])
        self.concept_id:str = nfc(data.get("concept_id") or concept_id_from_path(self.rel_path))
        self.type:str = str(data.get("type") or "")
        self.title:str = str(data.get("title") or "")
        self.description:str = str(data.get("description") or "")
        self.meta:dict = dict(data.get("meta") or {})
        self.body:str = str(data.get("body") or "")
        self.tags:list = list(data.get("tags") or [])
        self.links:dict = {nfc(key): value for key, value in (data.get("links") or {}).items()}
        self._status:str = str(data.get("status") or "stable")
        self._trust:str = str(data.get("trust") or "unverified")

    #------------------------------------------------------------------
    # 상태 (draft · stable · deprecated …, 없으면 판의 기본값 — DLL 이 채움)
    #
    # -in: 없음
    #
    # -out: status = 상태 글
    # -out: error = 예외 없음
    #------------------------------------------------------------------
    def status(self)->str:
        return self._status

    #------------------------------------------------------------------
    # 신뢰 등급 (unverified · machine-confirmed · human-reviewed — DLL 이 verified[].by 로 정함)
    #
    # -in: 없음
    #
    # -out: tier = 신뢰 등급 글
    # -out: error = 예외 없음
    #------------------------------------------------------------------
    def trust_tier(self)->str:
        return self._trust

    #------------------------------------------------------------------
    # 본문 링크 대상 → 번들 안 경로
    #=> DLL 이 미리 풀어 둔 표에서 찾는다. 외부 링크 · 번들 밖 · 표에 없는 대상은 None.
    #
    # -in: raw_target = 링크 대상 글 (link_target_of 결과)
    #
    # -out: rel_path = 'regulations/x/y.md' 또는 None
    # -out: error = 예외 없음
    #------------------------------------------------------------------
    def resolve_link(self, raw_target:str):
        return self.links.get(nfc(raw_target))

    #------------------------------------------------------------------
    # 디버깅용 표시
    #------------------------------------------------------------------
    def __repr__(self)->str:
        return f'Concept({self.concept_id!r}, type={self.type!r})'


#######################################################################################################
# 번들 하나
#######################################################################################################
#------------------------------------------------------------------
# OKF 번들 (개념 파일 묶음 폴더)
#=> DLL 이 읽은 번들 전체. 예전 okf.model.Bundle 와 같은 이름 · 뜻을 쓴다.
#
# -필드: root        = 번들 루트 폴더 (절대경로)
# -필드: okf_version = '0.3'
# -필드: metadata    = 루트 index.md 앞머리
# -필드: concepts    = {개념 id: Concept} (폴더 훑은 순서)
# -필드: parse_errors = [{"path", "error"}] — 앞머리가 깨져 읽지 못한 파일
#------------------------------------------------------------------
class Bundle:

    #------------------------------------------------------------------
    # DLL JSON 으로 만들기
    #
    # -in: data = okfb_read_bundle 결과 dict
    # -in: root = 번들 루트 폴더 (기본 data["root"])
    #
    # -out: 없음
    # -out: error = 예외 없음
    #------------------------------------------------------------------
    def __init__(self, data:dict, root:str=""):
        self.root:str = root or str(data.get("root") or "")
        self.okf_version:str = str(data.get("okf_version") or "")
        self.metadata:dict = dict(data.get("metadata") or {})
        self.parse_errors:list = list(data.get("parse_errors") or [])
        self.concepts:dict = {}
        self._by_path:dict = {}
        for item in data.get("concepts") or []:
            concept = Concept(item)
            self.concepts[concept.concept_id] = concept
            self._by_path[concept.rel_path] = concept

    #------------------------------------------------------------------
    # 경로로 개념 찾기
    #=> 앞머리 경로 값('/regulations/x.md')을 그대로 넘겨도 되게 앞 '/' 를 떼고, '.md' 가 없으면 붙여 본다.
    #
    # -in: rel_path = 'regulations/x.md' 또는 'regulations/x'
    #
    # -out: concept = Concept 또는 None
    # -out: error = 예외 없음
    #------------------------------------------------------------------
    def concept_at(self, rel_path:str):
        path = nfc(str(rel_path or "").replace("\\", "/")).lstrip("/")
        if not path:
            return None
        concept = self._by_path.get(path)
        if concept is None:
            concept = self.concepts.get(concept_id_from_path(path))
        return concept


#------------------------------------------------------------------
# 번들 읽기 (DLL)
#=> 예전 okf.model.load_bundle(root=…) 자리. 파일을 직접 파싱하지 않고 DLL 의 okfb_read_bundle 로 읽는다.
#
# -in: root = 번들 루트 폴더
#
# -out: bundle = Bundle
# -out: error = 폴더가 없으면 AssertionError, DLL 이 없거나 실패하면 OkfbError / ImportError
#------------------------------------------------------------------
def load_bundle(root:str)->Bundle:
    assert os.path.isdir(root), f'bundle root not found:{root}'
    data = okfdll.read_bundle(root)
    return Bundle(data=data, root=os.path.abspath(root))
