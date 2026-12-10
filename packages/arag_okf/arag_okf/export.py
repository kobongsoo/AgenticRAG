#----------------------------------------------------------------------
# OKF 번들 → 색인용 마크다운 펼치기 (OKF 설계서 5.2)
# - 개념 하나 = 색인 문서 하나. 개념 본문을 sdp 가 그대로 청킹하도록 평범한 .md 로 펼쳐 둔다
#   => 앞머리 · 각주 표시 · 링크 꺾쇠를 지우고, 맨 위에 '# 제목' + description 한 줄을 붙인다
# - 펼친 파일 위치 : AgenticRAG/dataset/_okf_stage/<번들>/<개념 id>.md (내용이 같으면 쓰지 않음 → 증분 색인)
# - 고르는 규칙 (config.toml [okf])
#   types              : 색인할 type (Reference 는 기본 제외 — 파일 정보뿐)
#   min_trust          : 이보다 낮은 신뢰 등급은 빼기 (unverified < machine-confirmed < human-reviewed)
#   include_deprecated : 옛 판 개념도 넣을지
#   src_prefixes       : 원본 경로가 이 앞부분으로 시작하는 개념만 (평가 조건을 파일 색인과 맞추려고)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_okf.export import export_bundle
# staged = export_bundle(bundle_root="../OKF/bundles/company", bundle_name="company",
#                        stage_root="dataset/_okf_stage", options=okf_config)
# staged['dataset/_okf_stage/company/benefits/경조금.md'] = {"doc_id": "k_company:benefits/경조금", ...}
#--------------------------------------------------------------------------------

import os
import re

# [bong][2026-12-10] Python OKF 패키지(okf.io · okf.model) → OKF-WikiBuilder DLL 로 읽는 arag_okf.model
from .model import TRUST_ORDER, concept_id_from_path, load_bundle, nfc, write_text

#----------------------------------------------------------------------
# 전역 상수
#----------------------------------------------------------------------
DEFAULT_TYPES = ["Regulation", "Article", "Manual", "Section", "Benefit", "Term", "Procedure", "Role"]
LLM_TYPES = ["Benefit", "Term", "Procedure", "Role"]      # qwen4 가 만든 type (hybrid 모드에서 이것만)
FOOTNOTE_DEFINITION_LINE = re.compile(r"^\[\^[^\]\s]+\]:.*$", re.M)     # 각주 정의 줄
FOOTNOTE_REFERENCE = re.compile(r"\[\^[^\]\s]+\]")                       # 본문 각주 표시 [^a1]
LINK_ANGLE = re.compile(r"(!?)\[([^\]]*)\]\(<[^>]*>\)")                  # [글](<대상>)
LINK_PLAIN = re.compile(r"(!?)\[([^\]]*)\]\((?:[^()\s]|\([^()\s]*\))+\)")  # [글](대상)


#------------------------------------------------------------------
# 개념 본문을 색인용 글로 => 각주 · 링크 대상 지우기 (링크 글은 남김)
# -in : body = '- 본인 결혼 시 500,000원[^a1]\n\n[^a1]: 경조사지원규정 …'
# -out: str = '- 본인 결혼 시 500,000원'
#------------------------------------------------------------------
def clean_body(body:str)->str:
    text = FOOTNOTE_DEFINITION_LINE.sub("", body)
    text = FOOTNOTE_REFERENCE.sub("", text)
    text = LINK_ANGLE.sub(r"\2", text)
    text = LINK_PLAIN.sub(r"\2", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


#------------------------------------------------------------------
# 개념의 표시 제목 (청크 머리 줄 · 답변 인용에 보임)
# => 조항 · 절은 '경조사지원규정(2012-01-01) 2 경조사 지원기준' 처럼 규정 이름을 앞에 붙인다
# -in : concept = okf Concept, bundle = okf Bundle
# -out: str
#------------------------------------------------------------------
def display_title(concept, bundle)->str:
    meta = concept.meta
    concept_type = concept.type

    #-------------------------------------------------------------------
    if concept_type in ("Article", "Section"):
        regulation_path = str(meta.get("x-arag-regulation") or "").lstrip("/")
        regulation = bundle.concept_at(regulation_path) if regulation_path else None
        prefix = ""
        if regulation is not None:
            prefix = regulation.title
            date = regulation.meta.get("x-arag-effective-date")
            if date:
                prefix += f'({date})'
        number = str(meta.get("x-arag-number") or "")
        label = f'{number} {concept.title}'.strip() if number else concept.title
        return f'{prefix} {label}'.strip()
    #-------------------------------------------------------------------
    if concept_type in ("Regulation", "Manual"):
        date = meta.get("x-arag-effective-date")
        return f'{concept.title}({date})' if date else concept.title
    #-------------------------------------------------------------------
    return f'{concept.title} ({concept_type})'


#------------------------------------------------------------------
# 개념의 원본 경로 (평가 · 인용을 원본 문서 단위로 맞추려고 — OKF 설계서 6.2)
# => 구조 개념은 x-arag-src.path, LLM 개념은 첫 기여 규정의 원본
# -out: str = '회사문서/03.경조사지원규정_12.01.01.doc' (모르면 '')
#------------------------------------------------------------------
def source_path_of(concept, bundle)->str:
    src = concept.meta.get("x-arag-src")
    if isinstance(src, dict) and src.get("path"):
        return nfc(str(src["path"]))
    regulations = concept.meta.get("x-arag-regulations")
    if isinstance(regulations, list):
        for regulation_link in regulations:
            regulation = bundle.concept_at(str(regulation_link).lstrip("/"))
            if regulation is None:
                continue
            regulation_src = regulation.meta.get("x-arag-src")
            if isinstance(regulation_src, dict) and regulation_src.get("path"):
                return nfc(str(regulation_src["path"]))
    return ""


#------------------------------------------------------------------
# [bong][2026-12-09] 개념이 원본 범위(src_prefixes) 안인지
# -in : concept, bundle, src_prefixes = ['회사문서/'] (비어 있으면 전부 범위 안)
# -out: bool
#------------------------------------------------------------------
def concept_in_scope(concept, bundle, src_prefixes:list)->bool:
    if len(src_prefixes) == 0:
        return True
    source_path = source_path_of(concept=concept, bundle=bundle)
    for prefix in src_prefixes:
        if source_path.startswith(prefix):
            return True
    return False


#------------------------------------------------------------------
# [bong][2026-12-09] 범위 안에서 본 상태 => 새 판이 범위 밖이면 옛 판이 아니라 현재 판
# => 평가는 새판 폴더를 빼고 색인하므로, '옛 판' 만 보이고 새 판은 없는 일이 생김 (동호회 2011 · 교통비 2022)
# => 새 판 찾기 : superseded_by (판 · 조항) → 없으면 x-arag-regulation (조항의 규정) → x-arag-regulations (qwen4 개념의 근거 규정들)
# -in : concept, bundle, src_prefixes
# -out: status:str = 'deprecated' | 'stable' (범위 밖 새 판 때문에 바뀐 것) | 그대로
# -out: superseded_id:str = 범위 안 새 판 개념 id (없으면 '')
#------------------------------------------------------------------
def status_in_scope(concept, bundle, src_prefixes:list):
    status = concept.status()
    if status != "deprecated":
        return status, ""

    # 1) 새 판을 바로 가리키면 그 개념이 범위 안인지
    superseded_by = concept.meta.get("superseded_by")
    if superseded_by:
        newer_id = concept_id_from_path(str(superseded_by).lstrip("/"))
        newer = bundle.concepts.get(newer_id)
        if newer is not None and concept_in_scope(concept=newer, bundle=bundle, src_prefixes=src_prefixes):
            return "deprecated", newer_id
        return "stable", ""

    # 2) 새 판 조항이 없는 옛 조항 → 자기 규정의 판으로 판단
    regulation_path = concept.meta.get("x-arag-regulation")
    if regulation_path:
        regulation = bundle.concepts.get(concept_id_from_path(str(regulation_path).lstrip("/")))
        if regulation is not None and regulation is not concept:
            regulation_status, _ = status_in_scope(concept=regulation, bundle=bundle, src_prefixes=src_prefixes)
            return regulation_status, ""

    # 3) qwen4 개념 → 근거 규정 목록 중 하나라도 범위 안 현재 판이면 현재
    regulation_paths = concept.meta.get("x-arag-regulations") or []
    for path in regulation_paths:
        regulation = bundle.concepts.get(concept_id_from_path(str(path).lstrip("/")))
        if regulation is None or regulation is concept:
            continue
        regulation_status, _ = status_in_scope(concept=regulation, bundle=bundle, src_prefixes=src_prefixes)
        if regulation_status != "deprecated":
            return regulation_status, ""
    return "deprecated", ""


#------------------------------------------------------------------
# 번들 하나 펼치기
# -in : bundle_root = '/…/OKF/bundles/company'
# -in : bundle_name = 'company'
# -in : stage_root = '/…/AgenticRAG/dataset/_okf_stage' (절대경로)
# -in : options = {"types", "min_trust", "include_deprecated", "src_prefixes", "project_root"}
# -out: staged:dict = {펼친 파일 절대경로: {"doc_id", "title", "path"(원본, dataset/…), "okf": {...}}}
#------------------------------------------------------------------
def export_bundle(bundle_root:str, bundle_name:str, stage_root:str, options:dict)->dict:
    assert os.path.isdir(bundle_root), f'bundle_root not found:{bundle_root}'
    bundle = load_bundle(root=bundle_root)
    staged:dict = {}

    types = options.get("types") or DEFAULT_TYPES
    min_trust_order = TRUST_ORDER.get(options.get("min_trust", "unverified"), 0)
    include_deprecated = bool(options.get("include_deprecated", True))
    src_prefixes = [nfc(prefix) for prefix in (options.get("src_prefixes") or [])]
    bundle_stage_root = os.path.join(stage_root, bundle_name)

    for concept in bundle.concepts.values():
        # 1) 고르기
        if concept.type not in types:
            continue
        tier = concept.trust_tier()
        if TRUST_ORDER.get(tier, 0) < min_trust_order:
            continue
        if concept.status() not in ("draft", "stable", "deprecated"):
            continue                                       # 모르는 상태는 현재 지식이 아님 (SPEC §5.4)
        if not concept_in_scope(concept=concept, bundle=bundle, src_prefixes=src_prefixes):
            continue
        # [bong][2026-12-09] 새 판이 범위 밖이면 현재 판으로 봄
        status, superseded_id = status_in_scope(concept=concept, bundle=bundle, src_prefixes=src_prefixes)
        if status == "deprecated" and not include_deprecated:
            continue
        source_path = source_path_of(concept=concept, bundle=bundle)

        # 2) 펼친 글 = (LLM 개념 · 규정이면 description) + 본문
        # => 제목은 색인기가 청크 머리 줄 '[제목 > 절]' 로 붙이므로 본문에 다시 쓰지 않음
        # => 조항 · 절의 description 은 본문 앞부분 조각이라 겹치므로 뺌
        title = display_title(concept=concept, bundle=bundle)
        text_parts:list = []
        if concept.description and concept.type not in ("Article", "Section"):
            text_parts.append(concept.description)
        text_parts.append(clean_body(concept.body))
        staged_text = "\n\n".join(text_parts) + "\n"

        stage_path = os.path.join(bundle_stage_root, concept.concept_id + ".md")
        write_text(stage_path, staged_text)

        # 3) 색인기가 쓸 정보
        dataset_path = f'dataset/{source_path}' if source_path else ""
        staged[os.path.abspath(stage_path)] = {
            "doc_id": f'k_{bundle_name}:{concept.concept_id}',
            "title": title,
            "path": dataset_path,
            "okf": {
                "bundle": bundle_name,
                "concept_id": concept.concept_id,
                "type": concept.type,
                "status": status,
                "trust": tier,
                "superseded_by": superseded_id or None,          # [bong][2026-12-09] 범위 안 새 판만
                "effective_date": concept.meta.get("x-arag-effective-date"),
                "regulation": concept.meta.get("x-arag-regulation"),
                "regulations": concept.meta.get("x-arag-regulations"),
                "tags": concept.tags,
            },
        }

    # 4) 번들에서 사라진(또는 이번에 고르지 않은) 펼친 파일 지우기 → 색인기 prune 이 문서를 지운다
    remove_unlisted(stage_dir=bundle_stage_root, keep_paths=set(staged.keys()))
    return staged


#------------------------------------------------------------------
# 펼친 폴더에서 목록에 없는 .md 지우기
# -in : stage_dir = '/…/_okf_stage/company', keep_paths = 남길 절대경로들
#------------------------------------------------------------------
def remove_unlisted(stage_dir:str, keep_paths:set):
    if not os.path.isdir(stage_dir):
        return
    for folder, sub_folders, file_names in os.walk(stage_dir, topdown=False):
        for file_name in file_names:
            file_path = os.path.abspath(os.path.join(folder, file_name))
            if file_name.endswith(".md") and file_path not in keep_paths:
                os.remove(file_path)
        if folder != stage_dir and len(os.listdir(folder)) == 0:
            os.rmdir(folder)
