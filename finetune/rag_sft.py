#----------------------------------------------------------------------
# RAG 답변 생성 LoRA 학습 데이터 만들기 (RAFT 방식)
# - 목적 : 검색된 근거만 써서 답하고 · 출처 [E1] 를 달고 · 답이 없으면 거절하는 습관을 가르친다
#          => 문서 내용을 외우게 하려는 것이 아니다 (지식은 검색이 공급)
# - 흐름 : 1) units  : 문서 파싱 → 근거 단위(부모 절 창, ≤ parent_max_tokens) + Claude 용 작업 묶음(packets)
#          2) (사람/Claude) packets 를 읽고 qa/<doc_id>.jsonl 에 질문 · 정답 작성 (형식은 qa_guide.md)
#          3) build  : 질문마다 정답 근거 + 비슷한 방해 근거를 섞고 번호(E1..) 를 매겨 학습 파일로
#                      일부는 정답 근거를 빼고 거절 답으로 (RAFT) — 같은 질문의 답함/거절 짝이 생김
# - 실행 : (AgenticRAG 폴더에서)
#     .venv/bin/python -I finetune/rag_sft.py units --docs <학습용 문서 폴더> --work finetune/work
#     .venv/bin/python -I finetune/rag_sft.py build --work finetune/work --out finetune/out
#     [bong][2026-12-05] 계산 문항 추가 (LH규정, 모두 train, 값 있는 단위만) → 기존 결과와 합치기
#     .venv/bin/python -I finetune/rag_sft.py units --docs dataset/LH규정 --work finetune/work_lh --id-prefix L \
#         --all-train --numeric-only --max-units-per-doc 4 --guide qa_guide_calc.md
#     .venv/bin/python -I finetune/rag_sft.py build --work finetune/work_lh --out finetune/out-lh --drop-gold-ratio 0.03
#     .venv/bin/python -I finetune/rag_sft.py merge --base finetune/out-r10 --add finetune/out-lh --out finetune/out-calc
# - 출력 : out/train.jsonl · valid.jsonl · test.jsonl  — mlx-lm chat 형식 {"messages":[system,user,assistant]}
#          out/meta_<split>.jsonl (문항 정보) · out/stats.json (통계)
# - 프롬프트 · 근거 모양은 운영 코드(arag_generate · arag_core)를 그대로 불러 써서 학습과 운영이 어긋나지 않게 한다
#   => 프롬프트 판은 config.toml [generate].prompt (지금 g2)
# - 주의 : 평가셋(dataset/doc · doc1 · doc2 · doc3) 문서로 만들면 평가 점수가 부풀려진다 → 학습 전용 문서를 쓴다
# - 설치 : 추가 설치 없음 (AgenticRAG .venv 의 arag_* 패키지 · httpx 사용, numpy 없이 순수 파이썬)
#----------------------------------------------------------------------
import argparse
import hashlib
import json
import operator
import os
import random
import re
import sys
import time

import httpx    # AgenticRAG .venv 에 있음

# AgenticRAG 운영 패키지 (같은 .venv 에 편집 설치되어 있음)
from arag_app.config import load_config
from arag_core.contracts import Evidence
from arag_core.textutil import strip_prefix_line
from arag_generate.block import PROMPTS, REFUSAL_TEXT, Generate, GenerateConfig, GenerateInput
from arag_parse.docparse import DocParserWrapper


#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))           # .../AgenticRAG/finetune
CONFIG_PATH = os.path.join(os.path.dirname(SCRIPT_DIR), "config", "config.toml")   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
DOC_EXTENSIONS = {".pdf", ".hwp", ".hwpx", ".doc", ".docx", ".txt", ".md"}   # 파싱할 파일 확장자
UNIT_MIN_TOKENS = 40            # 이보다 짧은 근거 단위는 질문 만들기 대상에서 뺌 (머리말 · 쪽 번호 조각)
# [bong][2026-12-04] 평가 문서 폴더 — 여기 있는 파일과 내용이 같은 학습 문서는 뺀다 (평가 점수 부풀림 방지)
# [bong][2026-12-12] 2026-12-05 폴더 이름 변경을 반영 (doc→회사문서, doc1→회사문서_방해문서, doc2→회사문서_새판, doc3→정부문서)
# => 옛 이름만 있으면 폴더가 없어서 평가 문서 걸러 내기가 조용히 꺼진다
# => 회사규정개정변경 · _ODL변환사본 은 평가 문서의 다른 판 · 변환 사본이라 같이 뺀다
EVAL_DOC_DIRS = ["dataset/회사문서", "dataset/회사문서_방해문서", "dataset/회사문서_새판", "dataset/정부문서",
                 "dataset/회사규정개정변경", "dataset/_ODL변환사본"]
PACKET_UNITS = 20               # Claude 작업 묶음 하나에 넣을 근거 단위 수 (한 번에 읽기 좋은 양)
U_CITE_PATTERN = re.compile(r"\[(U:[^\[\]]+)\]")       # 정답 초안의 인용 [U:T01:005] 또는 [U:T01:005, U:T01:006]
VALID_TYPES = {"single", "procedure", "list", "calc", "compare", "multi"}   # 질문 유형
# [bong][2026-12-05] 계산 문항용 — 금액 · 일수 · 비율처럼 '단위가 붙은 숫자' (조항 번호 1.2.3 같은 것은 안 잡힘)
#   예: '500,000원', '50만원', '5일', '30%', '3개월', '2명', '1박'
VALUE_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:만\s*원|천\s*원|억\s*원|원|%|퍼센트|일|박|시간|개월|월|년|명|인|회|배|달러|km|㎡)")
NUMERIC_UNIT_MIN_VALUES = 3     # 이 개수 이상 값이 있어야 '계산할 거리가 있는 단위' 로 봄


#----------------------------------------------------------------------
# jsonl 읽기 / 쓰기
# -in : path = 'finetune/work/units.jsonl'
# -out: rows:list[dict]
#----------------------------------------------------------------------
def read_jsonl(path:str)->list:
    rows:list = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if line == "":
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                print(f'[error]read_jsonl=>{path}:{line_no}:{e}')
    return rows


def write_jsonl(path:str, rows:list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


#######################################################################################################
# 1단계 — units : 문서 파싱 → 근거 단위 + 작업 묶음
#######################################################################################################

#----------------------------------------------------------------------
# 청크들을 근거 단위로 묶기 => 운영 Analyze 의 '부모 절 창' 과 같은 크기 (같은 절 · parent_max_tokens 이하)
# => 운영은 검색된 청크를 가운데 두고 절 형제를 붙이지만, 학습 데이터에선 절을 앞에서부터 겹치지 않게 자른다
#    (근거 단위끼리 겹치면 '정답이 방해 근거에도 들어 있는' 샘플이 생겨서)
# -in : chunks = 파서 결과 chunks (no 순서) — {"no","section_id","path","page_from","page_to","tokens","text"}
# -in : max_tokens = 1200
# -out: groups:list[list[chunk]]
#----------------------------------------------------------------------
def group_chunks(chunks:list, max_tokens:int)->list:
    assert max_tokens > 0, f'max_tokens is wrong'
    groups:list = []
    current:list = []
    current_tokens = 0
    current_section = "__start__"       # 처음엔 어떤 절과도 다르게

    for chunk in chunks:
        chunk_tokens = chunk.get("tokens") or 0
        section_id = chunk.get("section_id")

        # 새 단위를 시작할지 — 절이 바뀌었거나 토큰 상한을 넘을 때
        is_new_section = section_id != current_section
        is_over_limit = current_tokens + chunk_tokens > max_tokens
        if len(current) > 0 and (is_new_section or is_over_limit):
            groups.append(current)
            current = []
            current_tokens = 0

        current.append(chunk)
        current_tokens += chunk_tokens
        current_section = section_id

    if len(current) > 0:
        groups.append(current)
    return groups


#----------------------------------------------------------------------
# 청크 묶음 하나 → 근거 단위 행 (운영 Analyze._make_evidence 와 같은 글 모양 — 접두 줄은 맨 앞 한 번만)
# -in : unit_id = 'T01:005', doc_id = 'T01', doc_title = '출장여비규정', group = 청크 목록
# -out: unit:dict
#----------------------------------------------------------------------
def make_unit(unit_id:str, doc_id:str, doc_title:str, group:list)->dict:
    # 글 = 첫 청크는 접두 줄째로, 나머지는 접두 줄을 떼고
    text_parts:list = [group[0]["text"]]
    for chunk in group[1:]:
        text_parts.append(strip_prefix_line(chunk["text"]))
    text = "\n\n".join(text_parts)

    # 토큰 합 · 쪽 범위
    token_sum = 0
    pages:list = []
    for chunk in group:
        token_sum += chunk.get("tokens") or 0
        if chunk.get("page_from") is not None:
            pages.append(chunk["page_from"])
        if chunk.get("page_to") is not None:
            pages.append(chunk["page_to"])

    page_from = None
    page_to = None
    if len(pages) > 0:
        page_from = min(pages)
        page_to = max(pages)

    unit = {
        "unit_id": unit_id,
        "doc_id": doc_id,
        "doc_title": doc_title,
        "section_id": group[0].get("section_id"),
        "path": group[0].get("path") or [],       # 절 경로 (근거 머리줄 '문서 > 절' 에 쓰임)
        "page_from": page_from,
        "page_to": page_to,
        "tokens": token_sum,
        "chunk_nos": [chunk["no"] for chunk in group],    # 이 단위를 이루는 청크 번호들
        "text": text,
    }
    return unit


#----------------------------------------------------------------------
# 문서 폴더의 파일 목록 (이름 순 — doc_id 를 늘 같게 매기려고)
# -in : docs_dir = '/Volumes/데이터/data/학습문서'
# -out: paths:list[str] (절대경로)
#----------------------------------------------------------------------
def list_doc_files(docs_dir:str)->list:
    assert os.path.isdir(docs_dir), f'docs_dir not found:{docs_dir}'
    paths:list = []
    for root, dir_names, file_names in os.walk(docs_dir):
        dir_names.sort()
        for file_name in sorted(file_names):
            extension = os.path.splitext(file_name)[1].lower()
            if extension in DOC_EXTENSIONS and not file_name.startswith("."):
                paths.append(os.path.join(root, file_name))
    return paths


#----------------------------------------------------------------------
# [bong][2026-12-04] 학습 문서 거르기 => 평가 문서와 내용이 같은 파일 · 폴더 안 중복 파일을 뺀다
# => 파일 이름이 달라도 내용(sha256)이 같으면 같은 문서로 본다 (doc4 의 '… 2.pdf' 사본, 평가 doc1 · doc3 과 같은 보고서)
# -in : paths = list_doc_files 결과, exclude_dirs = ['/…/dataset/doc', ...]
# -out: kept:list[(path, sha256)], skipped:list[{"path","reason"}]
#----------------------------------------------------------------------
def filter_doc_files(paths:list, exclude_dirs:list):
    # 1) 평가 문서 지문 모음
    eval_hashes:set = set()
    for exclude_dir in exclude_dirs:
        if not os.path.isdir(exclude_dir):
            continue
        for root, dir_names, file_names in os.walk(exclude_dir):
            for file_name in file_names:
                eval_hashes.add(file_sha256(os.path.join(root, file_name)))

    # 2) 하나씩 확인
    kept:list = []
    skipped:list = []
    first_path_by_hash:dict = {}        # 지문 → 처음 본 파일 (중복 판정용)
    for path in paths:
        content_hash = file_sha256(path)
        #-------------------------------------------------------------------
        if content_hash in eval_hashes:
            skipped.append({"path": path, "reason": "평가 문서와 같은 파일"})
        #-------------------------------------------------------------------
        elif content_hash in first_path_by_hash:
            skipped.append({"path": path, "reason": f'중복 ({os.path.basename(first_path_by_hash[content_hash])})'})
        #-------------------------------------------------------------------
        else:
            first_path_by_hash[content_hash] = path
            kept.append((path, content_hash))
    return kept, skipped


#----------------------------------------------------------------------
# 파일 내용 지문 (sha256)
# -in : path = 파일 경로
# -out: hex:str
#----------------------------------------------------------------------
def file_sha256(path:str)->str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(1024 * 1024)     # 1MB 씩 (큰 PDF 도 메모리 안 씀)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


#----------------------------------------------------------------------
# 문서를 학습 · 검증 · 시험으로 나누기 => 문서 단위로 나눠야 시험 문서 내용이 학습에 새지 않는다
# -in : doc_ids = ['T01', 'T02', ...], seed = 42
# -option : valid_ratio = 0.1, test_ratio = 0.1 (문서가 5개 이상이면 검증 · 시험에 최소 1개씩)
# -out: split_by_doc:dict = {'T01':'train', ...}
#----------------------------------------------------------------------
def split_docs(doc_ids:list, seed:int, valid_ratio:float=0.1, test_ratio:float=0.1)->dict:
    shuffled = list(doc_ids)
    random.Random(seed).shuffle(shuffled)

    valid_count = int(round(len(shuffled) * valid_ratio))
    test_count = int(round(len(shuffled) * test_ratio))
    if len(shuffled) >= 5:
        valid_count = max(1, valid_count)
        test_count = max(1, test_count)

    split_by_doc:dict = {}
    for position, doc_id in enumerate(shuffled):
        #-------------------------------------------------------------------
        if position < test_count:
            split_by_doc[doc_id] = "test"
        #-------------------------------------------------------------------
        elif position < test_count + valid_count:
            split_by_doc[doc_id] = "valid"
        #-------------------------------------------------------------------
        else:
            split_by_doc[doc_id] = "train"
    return split_by_doc


#----------------------------------------------------------------------
# 질문 만들기 대상 근거 단위 고르기 => 문서 하나가 데이터를 독차지하지 않게 고르게 띄엄띄엄
# -in : doc_units = 한 문서의 근거 단위 목록, max_units = 60
# -option : numeric_only = True 면 금액 · 일수 · 비율 값이 NUMERIC_UNIT_MIN_VALUES 개 이상인 단위만 ([bong][2026-12-05] 계산 문항용)
# -out: chosen:list (원래 순서)
#----------------------------------------------------------------------
def pick_units_for_qa(doc_units:list, max_units:int, numeric_only:bool=False)->list:
    # 1) 너무 짧은 단위는 뺌 (+ 계산 문항용이면 값이 적은 단위도 뺌)
    usable:list = []
    for unit in doc_units:
        if unit["tokens"] < UNIT_MIN_TOKENS:
            continue
        if numeric_only:
            value_count = len(VALUE_PATTERN.findall(unit["text"]))   # 단위 붙은 숫자 개수
            if value_count < NUMERIC_UNIT_MIN_VALUES:
                continue
        usable.append(unit)

    # 2) 상한 이하면 그대로
    if len(usable) <= max_units:
        return usable

    # 3) 넘으면 같은 간격으로 골라 문서 전체를 고르게 덮음
    chosen:list = []
    step = len(usable) / max_units
    for index in range(max_units):
        chosen.append(usable[int(index * step)])
    return chosen


#----------------------------------------------------------------------
# Claude 작업 묶음(markdown) 쓰기 => 근거 단위 원문과 id 를 보여 주고 질문 · 정답을 쓰게 한다
# -in : path = 'work/packets/T01_p1.md', doc = 문서 정보, units = 이 묶음의 단위들
# -option : guide_name = 묶음에 적을 지침 파일 이름 (default='qa_guide.md') — [bong][2026-12-05] 계산 문항은 qa_guide_calc.md
#----------------------------------------------------------------------
def write_packet(path:str, doc:dict, units:list, part_no:int, part_total:int, guide_name:str="qa_guide.md"):
    lines:list = []
    lines.append(f'# 작업 묶음 {doc["doc_id"]} ({part_no}/{part_total}) — {doc["title"]}')
    lines.append("")
    lines.append(f'- 결과 파일: qa/{doc["doc_id"]}.jsonl 에 이어 쓴다 (형식 · 규칙은 {guide_name})')
    lines.append(f'- 근거 단위 수: {len(units)}')
    lines.append("")
    for unit in units:
        page_text = ""
        if unit["page_from"] is not None:
            page_text = f', p.{unit["page_from"]}-{unit["page_to"]}'
        lines.append(f'## [U:{unit["unit_id"]}] ({unit["tokens"]} 토큰{page_text})')
        lines.append("")
        lines.append(unit["text"])
        lines.append("")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


#----------------------------------------------------------------------
# units 명령 — 문서 폴더 → work/units.jsonl · docs.json · packets/*.md
# -in : docs_dir, work_dir
# -option : max_units_per_doc = 문서마다 질문 만들기 대상 단위 상한 (default=60), seed (default=42)
# -option : [bong][2026-12-05] 계산 문항용 추가 문서(LH규정)를 따로 만들려고
#           id_prefix = 문서 id 앞글자 (default='T', LH 는 'L' → L01) — 다른 work 와 합칠 때 id 가 겹치지 않게
#           all_train = True 면 모든 문서를 train 으로 (검증 · 시험은 기존 doc4 것을 그대로 쓰려고)
#           numeric_only = True 면 금액 · 일수 · 비율 값이 있는 단위만 작업 묶음에 넣음
#           guide_name = 작업 묶음에 적을 지침 파일 (default='qa_guide.md')
# -out: error:int = 0 성공, 1001 = 파싱된 문서 없음
#----------------------------------------------------------------------
def cmd_units(docs_dir:str, work_dir:str, max_units_per_doc:int=60, seed:int=42, exclude_dirs:list|None=None,
              id_prefix:str="T", all_train:bool=False, numeric_only:bool=False, guide_name:str="qa_guide.md")->int:
    print('=' * 80)
    print(f'*docs_dir:{docs_dir}')
    print(f'*work_dir:{work_dir}')
    start_time = time.time()

    # 1) 설정 읽기 · 파서 열기 (운영 색인과 같은 청킹 옵션)
    config = load_config(CONFIG_PATH)
    parser_config = config["parser"]
    parent_max_tokens = config["analyze"]["parent_max_tokens"]     # 근거 하나 토큰 상한 (1200)
    parser = DocParserWrapper(lib_path=parser_config["lib_path"], binding_dir=parser_config["binding_dir"],
                              min_version=parser_config["min_version"], chunk_options=parser_config["chunk"],
                              ocr_options={"enabled": True, "mode": parser_config.get("ocr_mode", "inline")})
    print(f'*parser:{parser.parser_name}  parent_max_tokens:{parent_max_tokens}')

    # 2) 문서마다 파싱 → 근거 단위
    # [bong][2026-12-04] 평가 문서와 같은 파일 · 중복 파일은 빼고
    if exclude_dirs is None:
        exclude_dirs = [os.path.join(config["_root"], folder) for folder in EVAL_DOC_DIRS]
    kept_files, skipped_files = filter_doc_files(paths=list_doc_files(docs_dir), exclude_dirs=exclude_dirs)
    print(f'*문서 수:{len(kept_files)}  (뺀 파일 {len(skipped_files)})')
    for item in skipped_files:
        print(f'\t[뺌] {os.path.basename(item["path"])}: {item["reason"]}')
    doc_paths = [path for path, content_hash in kept_files]      # 쓸 파일 경로만
    docs:list = []
    all_units:list = []
    for doc_index, doc_path in enumerate(doc_paths, start=1):
        doc_id = f'{id_prefix}{doc_index:02d}'                      # 학습 문서 id (평가 D01 과 구분되게 T · L)
        title = os.path.splitext(os.path.basename(doc_path))[0]     # 파일 이름 = 문서 제목 (운영 색인과 같게)
        outcome = parser.parse(file_path=doc_path, title=title)
        if not outcome.ok:
            print(f'\t[error]{doc_id} 파싱 실패 rc={outcome.rc}: {title}')
            continue

        chunks = sorted(outcome.result.get("chunks") or [], key=lambda chunk: chunk["no"])
        groups = group_chunks(chunks=chunks, max_tokens=parent_max_tokens)
        doc_units:list = []
        for group_index, group in enumerate(groups):
            unit = make_unit(unit_id=f'{doc_id}:{group_index:03d}', doc_id=doc_id, doc_title=title, group=group)
            doc_units.append(unit)
        all_units.extend(doc_units)

        docs.append({"doc_id": doc_id, "title": title, "path": doc_path,
                     "sha256": file_sha256(doc_path),
                     "chunks": len(chunks), "units": len(doc_units)})
        print(f'\t{doc_id} 청크 {len(chunks):4d} · 근거 단위 {len(doc_units):4d} · {outcome.parse_ms / 1000:.1f}초 · {title}')

    parser.close()
    if len(docs) == 0:
        print('[error]cmd_units=>파싱된 문서가 없음')
        return 1001

    # 3) 문서 단위로 학습 · 검증 · 시험 나누기
    split_by_doc = split_docs(doc_ids=[doc["doc_id"] for doc in docs], seed=seed)
    for doc in docs:
        doc["split"] = split_by_doc[doc["doc_id"]]
        if all_train:
            doc["split"] = "train"                                  # [bong][2026-12-05] 모두 학습용

    # 4) 작업 묶음 쓰기 (문서마다 대상 단위를 고르고 PACKET_UNITS 개씩 나눔)
    packet_count = 0
    for doc in docs:
        doc_units:list = []
        for unit in all_units:
            if unit["doc_id"] == doc["doc_id"]:
                doc_units.append(unit)
        chosen = pick_units_for_qa(doc_units=doc_units, max_units=max_units_per_doc, numeric_only=numeric_only)
        doc["qa_units"] = len(chosen)

        part_total = (len(chosen) + PACKET_UNITS - 1) // PACKET_UNITS
        for part_index in range(part_total):
            part_units = chosen[part_index * PACKET_UNITS:(part_index + 1) * PACKET_UNITS]
            packet_path = os.path.join(work_dir, "packets", f'{doc["doc_id"]}_p{part_index + 1}.md')
            write_packet(path=packet_path, doc=doc, units=part_units, part_no=part_index + 1, part_total=part_total,
                         guide_name=guide_name)
            packet_count += 1

    # 5) 저장
    write_jsonl(os.path.join(work_dir, "units.jsonl"), all_units)
    with open(os.path.join(work_dir, "docs.json"), "w", encoding="utf-8") as f:
        json.dump({"docs_dir": os.path.abspath(docs_dir), "seed": seed, "parent_max_tokens": parent_max_tokens,
                   "skipped_files": skipped_files,
                   "docs": docs}, f, ensure_ascii=False, indent=2)
    os.makedirs(os.path.join(work_dir, "qa"), exist_ok=True)

    elapsed_time = "{:.2f}".format(time.time() - start_time)
    split_counts:dict = {}
    for doc in docs:
        split_counts[doc["split"]] = split_counts.get(doc["split"], 0) + 1
    print(f'*근거 단위:{len(all_units)}  작업 묶음:{packet_count}  문서 나눔:{split_counts}  시간:{elapsed_time}초')
    return 0


#######################################################################################################
# 2단계 — 임베딩 (방해 근거를 '질문과 비슷한 것' 으로 고르려고)
#######################################################################################################

#----------------------------------------------------------------------
# 글 목록 임베딩 => A30 vLLM bge-m3-ko (config [embed]) — 캐시 파일에 글 지문별로 저장해 다시 안 부름
# -in : texts = ['…', ...], cache_path = 'work/emb_cache.jsonl', embed_config = config["embed"]
# -out: vectors:list[list[float]] (길이 1로 정규화 — 내적 = 코사인)
#----------------------------------------------------------------------
def embed_texts(texts:list, cache_path:str, embed_config:dict)->list:
    # 1) 캐시 읽기
    cache:dict = {}
    if os.path.isfile(cache_path):
        for row in read_jsonl(cache_path):
            cache[row["key"]] = row["vec"]

    # 2) 캐시에 없는 글만 모으기
    keys = [hashlib.sha256(text.encode("utf-8")).hexdigest()[:24] for text in texts]   # 글 → 지문
    missing:list = []
    for key, text in zip(keys, texts):
        if key not in cache:
            missing.append((key, text))

    # 3) 배치로 요청 (실패하면 3번까지 다시)
    batch_size = embed_config.get("batch", 32)
    new_rows:list = []
    with httpx.Client(timeout=embed_config.get("timeout_sec", 120)) as client:
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            body = {"model": embed_config["model"], "input": [text for key, text in batch]}
            data = None
            for attempt in range(3):
                try:
                    response = client.post(embed_config["url"], json=body)
                    response.raise_for_status()
                    data = response.json()["data"]
                    break
                except Exception as e:
                    print(f'[error]embed_texts=>{attempt + 1}회 실패:{e}')
                    time.sleep(2)
            assert data is not None, f'embedding failed'

            # 응답 순서는 index 로 맞춤
            for item in data:
                key = batch[item["index"]][0]
                vector = normalize(item["embedding"])
                cache[key] = vector
                new_rows.append({"key": key, "vec": vector})
            print(f'\t임베딩 {min(start + batch_size, len(missing))}/{len(missing)}')

    # 4) 새 것만 캐시에 덧붙이기
    if len(new_rows) > 0:
        with open(cache_path, "a", encoding="utf-8") as f:
            for row in new_rows:
                f.write(json.dumps(row) + "\n")

    vectors = [cache[key] for key in keys]      # 입력 순서대로 벡터
    return vectors


#----------------------------------------------------------------------
# 벡터를 길이 1로 / 내적
# => numpy 없이 순수 파이썬: sum(map(operator.mul, a, b)) 는 for 루프보다 몇 배 빠르다 (1024차원 ≈ 20µs)
#----------------------------------------------------------------------
def normalize(vector:list)->list:
    length = sum(value * value for value in vector) ** 0.5
    if length == 0:
        return list(vector)
    return [value / length for value in vector]


def dot(vector_a:list, vector_b:list)->float:
    return sum(map(operator.mul, vector_a, vector_b))


#######################################################################################################
# 3단계 — build : 질문 · 정답 → 학습 샘플
#######################################################################################################

#----------------------------------------------------------------------
# 질문 · 정답 초안 하나 검사 => 잘못된 것은 이유와 함께 버린다
# -in : qa = {"qid","type","question","answer","gold_units","answerable",...}, unit_by_id = {unit_id: unit}
# -out: problem:str = '' (문제 없음) 또는 이유
#----------------------------------------------------------------------
def check_qa(qa:dict, unit_by_id:dict)->str:
    if not qa.get("qid"):
        return "qid 없음"
    if not qa.get("question"):
        return "question 없음"
    if qa.get("type") not in VALID_TYPES:
        return f'type 잘못:{qa.get("type")}'

    answerable = qa.get("answerable", True)
    #-------------------------------------------------------------------
    if answerable:
        gold_units = qa.get("gold_units") or []
        if len(gold_units) == 0:
            return "gold_units 없음"
        for unit_id in gold_units:
            if unit_id not in unit_by_id:
                return f'없는 근거 단위:{unit_id}'

        # 인용이 하나 이상 있고, 모두 gold_units 안에 있어야
        cited = cited_unit_ids(qa.get("answer", ""))
        if len(cited) == 0:
            return "답에 인용 [U:…] 없음"
        for unit_id in cited:
            if unit_id not in gold_units:
                return f'gold_units 에 없는 인용:{unit_id}'
    #-------------------------------------------------------------------
    else:
        for unit_id in qa.get("near_units") or []:
            if unit_id not in unit_by_id:
                return f'없는 근거 단위(near):{unit_id}'

    # 이전 대화 모양
    for turn in qa.get("history") or []:
        if not isinstance(turn, dict) or "q" not in turn or "a" not in turn:
            return "history 모양 잘못"
    return ""


#----------------------------------------------------------------------
# 답에 나온 인용 단위 id 목록 (처음 나온 순서, 중복 없이)
# -in : answer = '… 5일이다 [U:T01:005]. … [U:T01:005, U:T01:006]'
# -out: unit_ids:list = ['T01:005', 'T01:006']
#----------------------------------------------------------------------
def cited_unit_ids(answer:str)->list:
    unit_ids:list = []
    for match in U_CITE_PATTERN.finditer(answer):
        for part in match.group(1).split(","):
            unit_id = part.strip()
            if unit_id.startswith("U:"):
                unit_id = unit_id[2:]
            if unit_id not in unit_ids:
                unit_ids.append(unit_id)
    return unit_ids


#----------------------------------------------------------------------
# 답의 [U:…] 인용을 [E번호] 로 바꾸기 (운영 인용 모양 [E1] · [E1, E2])
# -in : answer, eid_by_unit = {'T01:005':'E2', ...}
# -out: converted:str
#----------------------------------------------------------------------
def convert_citations(answer:str, eid_by_unit:dict)->str:
    def replace_group(match):
        eids:list = []
        for part in match.group(1).split(","):
            unit_id = part.strip()
            if unit_id.startswith("U:"):
                unit_id = unit_id[2:]
            eid = eid_by_unit[unit_id]
            if eid not in eids:
                eids.append(eid)
        eids_sorted = sorted(eids, key=lambda eid: int(eid[1:]))   # [E3, E1] → [E1, E3]
        return "[" + ", ".join(eids_sorted) + "]"

    return U_CITE_PATTERN.sub(replace_group, answer)


#----------------------------------------------------------------------
# 이전 대화 답에서 인용 표시 지우기 => 운영에선 이전 답의 근거 번호가 이번 근거와 다르므로 헷갈리지 않게
# -in : text = '경조휴가는 5일입니다 [U:T01:005].'
# -out: '경조휴가는 5일입니다.'
#----------------------------------------------------------------------
def strip_citations(text:str)->str:
    without = U_CITE_PATTERN.sub("", text)
    without = re.sub(r"\[E\d+(?:\s*,\s*E\d+)*\]", "", without)
    without = re.sub(r"\s+([.,])", r"\1", without)      # 지운 자리 앞 공백 정리
    return without.strip()


#----------------------------------------------------------------------
# 근거 글의 '내용 줄' 모음 => 정답 문장이 방해 근거에도 그대로 들어 있는지 볼 때 쓴다
# => 접두 줄('[문서 > 절]')과 짧은 줄(제목 · '① 자기소개서 1통' 같은 항목)은 빼고, 공백을 지워 비교
# -in : text = 근거 단위 글
# -out: lines:set = {'회사에입사를지원하는자는다음각호의서류를…', ...}
#----------------------------------------------------------------------
LINE_MIN_CHARS = 15     # 이 길이 이상인 줄만 비교 (짧은 줄은 다른 문서에도 흔해서)

def content_lines(text:str)->set:
    lines:set = set()
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("[") or stripped.startswith("#"):
            continue                                    # 접두 줄 · 제목 줄
        compact = re.sub(r"\s+", "", stripped)          # 공백 차이(판마다 띄어쓰기가 다름)는 무시
        if len(compact) >= LINE_MIN_CHARS:
            lines.add(compact)
    return lines


#----------------------------------------------------------------------
# 방해 근거 고르기 => 질문과 비슷한 순으로 후보를 세우고, 어려운 것 1~2개 + 나머지는 상위 후보 중 무작위
# -in : question_vec, pool = 같은 split 의 근거 단위들, unit_vec_by_id, exclude_ids = 쓰면 안 되는 단위 id
# -in : count = 필요한 수, rng = random.Random
# -option : avoid_vecs = 이 벡터들과 너무 비슷한 단위는 뺌 (정답 근거와 내용이 겹칠 수 있어서)
# -option : avoid_sim = 0.80 (default) — 위 '너무 비슷' 기준 코사인
#   => 같은 규정 다른 판의 같은 조항이 0.87 정도, 관계없는 근거 쌍은 95% 가 0.62 이하 (sample4 측정)
# -option : avoid_lines = 정답 근거의 내용 줄 모음 — 한 줄이라도 같으면 뺌
#   => [bong][2026-12-04] 임베딩만으론 못 거름: 다른 판의 '제5조 채용서류' 는 정답 단위(제4조+제5조)와 0.8 미만인데
#      정답 문장을 그대로 담고 있었다 (sample4 T05:002 ↔ T06:003)
# -out: chosen:list[unit]
#----------------------------------------------------------------------
def pick_negatives(question_vec:list, pool:list, unit_vec_by_id:dict, exclude_ids:set, count:int,
                   rng:random.Random, avoid_vecs:list|None=None, avoid_sim:float=0.80,
                   avoid_lines:set|None=None, top_k:int=12)->list:
    if count <= 0:
        return []

    # 1) 후보 점수 (질문과 코사인)
    scored:list = []
    for unit in pool:
        if unit["unit_id"] in exclude_ids:
            continue
        unit_vec = unit_vec_by_id[unit["unit_id"]]

        # 정답 근거와 거의 같은 내용(다른 판 문서 · 반복 조항)이면 뺌
        too_similar = False
        for avoid_vec in avoid_vecs or []:
            if dot(unit_vec, avoid_vec) >= avoid_sim:
                too_similar = True
                break
        if too_similar:
            continue

        # 정답 문장과 같은 줄이 있으면 뺌
        if avoid_lines:
            shared_lines = content_lines(unit["text"]) & avoid_lines     # 두 근거에 같이 있는 줄
            if len(shared_lines) > 0:
                continue

        scored.append((dot(question_vec, unit_vec), unit))

    # 2) 비슷한 순 상위 top_k
    scored_sorted = sorted(scored, key=lambda pair: pair[0], reverse=True)
    top_candidates = [unit for score, unit in scored_sorted[:top_k]]

    # 3) 가장 어려운(가장 비슷한) 것 1개는 늘 넣고, 나머지는 상위 후보에서 무작위
    chosen:list = []
    if len(top_candidates) > 0:
        chosen.append(top_candidates[0])
    rest = top_candidates[1:]
    rng.shuffle(rest)
    for unit in rest:
        if len(chosen) >= count:
            break
        chosen.append(unit)
    return chosen


#----------------------------------------------------------------------
# 근거 단위 → 운영 Evidence 계약 (format_evidence 로 '[E1] 문서 > 절 (p.3)\n본문' 이 됨)
# -in : eid = 'E1', unit = 근거 단위
# -out: Evidence
#----------------------------------------------------------------------
def unit_to_evidence(eid:str, unit:dict)->Evidence:
    return Evidence(eid=eid, doc_id=unit["doc_id"], doc_title=unit["doc_title"], section_id=unit["section_id"],
                    path=unit["path"], page_from=unit["page_from"], page_to=unit["page_to"],
                    chunk_ids=[f'{unit["doc_id"]}:{no}' for no in unit["chunk_nos"]],
                    text=unit["text"], tokens=unit["tokens"])


#----------------------------------------------------------------------
# 샘플 하나 만들기 => 근거 단위들을 섞어 번호를 매기고 운영 프롬프트로 messages 를 만든다
# -in : qa, gold_units = 정답 근거 단위들 (거절이면 []), negatives = 방해 근거 단위들
# -in : answer_text = 학습 정답 ([U:…] 인용 그대로, 거절이면 REFUSAL_TEXT)
# -in : generator = 운영 Generate (사용자 메시지 만들기용), system_prompt, rng
# -out: sample:dict = {"messages":[...]}, eids:dict = {unit_id: eid}
#----------------------------------------------------------------------
def make_sample(qa:dict, gold_units:list, negatives:list, answer_text:str, generator:Generate,
                system_prompt:str, rng:random.Random):
    # 1) 근거 순서 섞기 — 정답 근거가 늘 첫째면 '첫 근거만 보는' 버릇이 생김
    units = list(gold_units) + list(negatives)
    rng.shuffle(units)

    # 2) 번호 매기기
    evidence:list = []
    eid_by_unit:dict = {}
    for position, unit in enumerate(units, start=1):
        eid = f'E{position}'
        eid_by_unit[unit["unit_id"]] = eid
        evidence.append(unit_to_evidence(eid=eid, unit=unit))

    # 3) 이전 대화 — 인용 표시는 지움
    history:list = []
    for turn in qa.get("history") or []:
        history.append({"q": turn["q"], "a": strip_citations(turn["a"])})

    # 4) 사용자 메시지 — 운영 Generate 의 함수 그대로 ([이전 대화] [근거] [질문])
    generate_input = GenerateInput(question=qa["question"], history=history, evidence=evidence)
    user_content = generator._make_user_content(generate_input)

    # 5) 정답 — [U:…] → [E번호]
    assistant_content = convert_citations(answer=answer_text, eid_by_unit=eid_by_unit)

    sample = {"messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content},
    ]}
    return sample, eid_by_unit


#----------------------------------------------------------------------
# 방해 근거를 몇 개 넣을지 => 운영처럼 근거 합 3~4개, 토큰 합 total_max_tokens 이하가 되게
# -in : used_units = 이미 넣을 단위들, candidates = 방해 후보(순서대로), max_evidence = 4, total_max_tokens = 3000
# -in : target_total = 이번 샘플 근거 수 목표 (3 또는 4)
# -out: fitted:list = candidates 중 실제로 넣을 것
#----------------------------------------------------------------------
def fit_negatives(used_units:list, candidates:list, target_total:int, total_max_tokens:int)->list:
    used_tokens = 0
    for unit in used_units:
        used_tokens += unit["tokens"]

    fitted:list = []
    for unit in candidates:
        if len(used_units) + len(fitted) >= target_total:
            break
        if used_tokens + unit["tokens"] > total_max_tokens:
            continue                # 안 들어가면 다음 후보 (더 짧은 것이 있을 수 있음)
        fitted.append(unit)
        used_tokens += unit["tokens"]
    return fitted


#----------------------------------------------------------------------
# build 명령 — qa/*.jsonl + units.jsonl → out/train · valid · test .jsonl
# -in : work_dir, out_dir
# -option : drop_gold_ratio = 답할 수 있는 문항 중 정답 근거를 뺀 거절 짝을 더 만들 비율 (default=0.2)
# -option : seed = 42
# -out: error:int = 0 성공, 1001 = 쓸 수 있는 문항 없음
#----------------------------------------------------------------------
def cmd_build(work_dir:str, out_dir:str, drop_gold_ratio:float=0.2, seed:int=42)->int:
    print('=' * 80)
    print(f'*work_dir:{work_dir}')
    print(f'*out_dir:{out_dir}')
    start_time = time.time()
    rng = random.Random(seed)

    # 1) 설정 · 운영 프롬프트
    config = load_config(CONFIG_PATH)
    prompt_version = config["generate"]["prompt"]                   # 'g2'
    system_prompt = PROMPTS[prompt_version][0]                      # simple 경로 지시문
    max_evidence = config["analyze"]["max_evidence"]                # 4
    total_max_tokens = config["analyze"]["total_max_tokens"]        # 3000
    history_turns = config["generate"]["history_turns"]             # 2
    # 운영 Generate 는 LLM 이 있어야 만들어지지만, 여기선 사용자 메시지 만들기만 쓰므로 빈 객체를 넘긴다
    generator = Generate(llm=object(), cfg=GenerateConfig(prompt=prompt_version, history_turns=history_turns))
    print(f'*prompt:{prompt_version}  max_evidence:{max_evidence}  total_max_tokens:{total_max_tokens}')

    # 2) 근거 단위 · 문서 나눔 · 질문 초안 읽기
    units = read_jsonl(os.path.join(work_dir, "units.jsonl"))
    unit_by_id = {unit["unit_id"]: unit for unit in units}          # unit_id → 단위
    with open(os.path.join(work_dir, "docs.json"), "r", encoding="utf-8") as f:
        docs_info = json.load(f)
    split_by_doc = {doc["doc_id"]: doc["split"] for doc in docs_info["docs"]}   # doc_id → split

    qa_dir = os.path.join(work_dir, "qa")
    raw_qas:list = []
    for file_name in sorted(os.listdir(qa_dir)):
        if file_name.endswith(".jsonl"):
            raw_qas.extend(read_jsonl(os.path.join(qa_dir, file_name)))

    # 3) 검사 — 문제 있는 문항은 이유와 함께 빼고 qid 중복도 뺌
    qas:list = []
    seen_qids:set = set()
    rejected:list = []
    for qa in raw_qas:
        problem = check_qa(qa=qa, unit_by_id=unit_by_id)
        if problem == "" and qa["qid"] in seen_qids:
            problem = "qid 중복"
        if problem != "":
            rejected.append({"qid": qa.get("qid"), "problem": problem})
            continue
        seen_qids.add(qa["qid"])
        qas.append(qa)
    print(f'*문항: 읽음 {len(raw_qas)} · 통과 {len(qas)} · 버림 {len(rejected)}')
    for item in rejected[:20]:
        print(f'\t[버림] {item["qid"]}: {item["problem"]}')
    if len(qas) == 0:
        print('[error]cmd_build=>쓸 수 있는 문항이 없음')
        return 1001

    # 4) 임베딩 — 근거 단위 전체 + 질문 (캐시)
    cache_path = os.path.join(work_dir, "emb_cache.jsonl")
    unit_vectors = embed_texts(texts=[unit["text"] for unit in units], cache_path=cache_path, embed_config=config["embed"])
    unit_vec_by_id:dict = {}
    for unit, vector in zip(units, unit_vectors):
        unit_vec_by_id[unit["unit_id"]] = vector
    question_vectors = embed_texts(texts=[qa["question"] for qa in qas], cache_path=cache_path, embed_config=config["embed"])

    # 5) split 마다 방해 근거 후보 모음 — 다른 split 문서는 쓰지 않음 (시험 문서 내용이 학습에 새지 않게)
    pool_by_split:dict = {"train": [], "valid": [], "test": []}
    for unit in units:
        if unit["tokens"] >= UNIT_MIN_TOKENS:
            pool_by_split[split_by_doc[unit["doc_id"]]].append(unit)

    # 6) 문항마다 샘플 만들기
    samples_by_split:dict = {"train": [], "valid": [], "test": []}
    metas_by_split:dict = {"train": [], "valid": [], "test": []}
    kind_counts:dict = {}
    for qa, question_vec in zip(qas, question_vectors):
        doc_id = qa["qid"].split("-")[0]                            # 'T01-003' → 'T01'
        split = split_by_doc.get(doc_id, "train")
        pool = pool_by_split[split]
        target_total = rng.choice([max_evidence - 1, max_evidence])  # 근거 3개 또는 4개

        made:list = []      # (kind, sample, eid_by_unit, gold_ids)
        #==============================================================
        # (가) 답할 수 있는 문항 — 정답 근거 + 방해 근거
        #==============================================================
        if qa.get("answerable", True):
            gold_units = [unit_by_id[unit_id] for unit_id in qa["gold_units"]]
            gold_ids = set(qa["gold_units"])
            gold_vecs = [unit_vec_by_id[unit_id] for unit_id in qa["gold_units"]]
            # [bong][2026-12-04] 정답 근거의 내용 줄 모음 — 같은 문장을 담은 방해 근거를 빼려고
            gold_lines:set = set()
            for unit in gold_units:
                gold_lines = gold_lines | content_lines(unit["text"])

            candidates = pick_negatives(question_vec=question_vec, pool=pool, unit_vec_by_id=unit_vec_by_id,
                                        exclude_ids=gold_ids, count=max_evidence, rng=rng, avoid_vecs=gold_vecs,
                                        avoid_lines=gold_lines)
            negatives = fit_negatives(used_units=gold_units, candidates=candidates, target_total=target_total,
                                      total_max_tokens=total_max_tokens)
            sample, eid_by_unit = make_sample(qa=qa, gold_units=gold_units, negatives=negatives, answer_text=qa["answer"],
                                              generator=generator, system_prompt=system_prompt, rng=rng)
            made.append(("answer", sample, eid_by_unit, list(qa["gold_units"])))

            # (가-2) 일부는 정답 근거를 뺀 거절 짝 — 정답이 숨어 있으면 안 되므로 더 엄격하게 (0.75)
            if rng.random() < drop_gold_ratio:
                candidates = pick_negatives(question_vec=question_vec, pool=pool, unit_vec_by_id=unit_vec_by_id,
                                            exclude_ids=gold_ids, count=max_evidence, rng=rng,
                                            avoid_vecs=gold_vecs, avoid_sim=0.75,
                                            avoid_lines=gold_lines)
                negatives = fit_negatives(used_units=[], candidates=candidates, target_total=target_total,
                                          total_max_tokens=total_max_tokens)
                if len(negatives) > 0:
                    sample, eid_by_unit = make_sample(qa=qa, gold_units=[], negatives=negatives, answer_text=REFUSAL_TEXT,
                                                      generator=generator, system_prompt=system_prompt, rng=rng)
                    made.append(("refuse_dropped", sample, eid_by_unit, []))
        #==============================================================
        # (나) 문서에 답이 없는 문항 — 비슷해 보이는 근거(near_units) + 방해 근거 → 거절
        #==============================================================
        else:
            near_units = [unit_by_id[unit_id] for unit_id in qa.get("near_units") or []]
            near_ids = set(qa.get("near_units") or [])
            candidates = pick_negatives(question_vec=question_vec, pool=pool, unit_vec_by_id=unit_vec_by_id,
                                        exclude_ids=near_ids, count=max_evidence, rng=rng)
            negatives = fit_negatives(used_units=near_units, candidates=candidates, target_total=target_total,
                                      total_max_tokens=total_max_tokens)
            sample, eid_by_unit = make_sample(qa=qa, gold_units=near_units, negatives=negatives, answer_text=REFUSAL_TEXT,
                                              generator=generator, system_prompt=system_prompt, rng=rng)
            made.append(("refuse_unanswerable", sample, eid_by_unit, []))
        #==============================================================

        for kind, sample, eid_by_unit, gold_ids in made:
            samples_by_split[split].append(sample)
            gold_eids = [eid_by_unit[unit_id] for unit_id in gold_ids]     # 정답 근거 번호 (평가용)
            evidence_tokens = 0
            for unit_id in eid_by_unit:
                evidence_tokens += unit_by_id[unit_id]["tokens"]
            metas_by_split[split].append({"qid": qa["qid"], "kind": kind, "type": qa["type"],
                                          "multi_turn": len(qa.get("history") or []) > 0,
                                          "gold_eids": gold_eids, "evidence_units": eid_by_unit,
                                          "evidence_tokens": evidence_tokens})
            kind_counts[kind] = kind_counts.get(kind, 0) + 1

    # 7) 저장 — 학습 파일은 섞어서 (같은 문서 문항이 몰리지 않게), meta 도 같은 순서로
    stats:dict = {"prompt": prompt_version, "seed": seed, "drop_gold_ratio": drop_gold_ratio,
                  "qa_read": len(raw_qas), "qa_used": len(qas), "qa_rejected": rejected, "kinds": kind_counts, "splits": {}}
    for split in ["train", "valid", "test"]:
        order = list(range(len(samples_by_split[split])))
        rng.shuffle(order)
        samples = [samples_by_split[split][index] for index in order]   # 섞은 순서대로 샘플
        metas = [metas_by_split[split][index] for index in order]       # 같은 순서로 meta
        write_jsonl(os.path.join(out_dir, f'{split}.jsonl'), samples)
        write_jsonl(os.path.join(out_dir, f'meta_{split}.jsonl'), metas)

        refuse_count = 0
        token_list:list = []
        for meta in metas:
            if meta["kind"] != "answer":
                refuse_count += 1
            token_list.append(meta["evidence_tokens"])
        token_list.sort()
        stats["splits"][split] = {
            "samples": len(samples),
            "refuse": refuse_count,
            "evidence_tokens_p50": token_list[len(token_list) // 2] if len(token_list) > 0 else 0,
            "evidence_tokens_max": token_list[-1] if len(token_list) > 0 else 0,
        }

    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    elapsed_time = "{:.2f}".format(time.time() - start_time)
    print(f'*종류별:{kind_counts}')
    for split, split_stats in stats["splits"].items():
        print(f'\t{split}: {split_stats}')
    print(f'*시간:{elapsed_time}초')
    return 0


#----------------------------------------------------------------------
# [bong][2026-12-05] merge 명령 — 기본 build 결과에 다른 build 결과의 train 을 더한다
# => valid · test 는 기본 것 그대로 (이전 학습 · 평가와 비교가 어긋나지 않게)
# => train 은 합친 뒤 섞는다 (추가 데이터가 한쪽에 몰려 학습 순서가 치우치지 않게). meta 도 같은 순서로
# -in : base_dir = 'finetune/out-r10', add_dirs = ['finetune/out-lh'], out_dir = 'finetune/out-calc'
# -out: error:int = 0 성공
#----------------------------------------------------------------------
def cmd_merge(base_dir:str, add_dirs:list, out_dir:str, seed:int=42)->int:
    print('=' * 80)
    os.makedirs(out_dir, exist_ok=True)

    # 1) train 모으기 (샘플 · meta 짝 유지)
    pairs:list = []
    for source_dir in [base_dir] + add_dirs:
        samples = read_jsonl(os.path.join(source_dir, "train.jsonl"))
        metas = read_jsonl(os.path.join(source_dir, "meta_train.jsonl"))
        assert len(samples) == len(metas), f'train/meta count is wrong:{source_dir}'
        for sample, meta in zip(samples, metas):
            pairs.append((sample, meta))
        print(f'*{source_dir}: train {len(samples)}')

    # 2) 섞어서 저장
    random.Random(seed).shuffle(pairs)
    samples = [pair[0] for pair in pairs]       # 섞은 순서의 샘플
    metas = [pair[1] for pair in pairs]         # 같은 순서의 meta
    write_jsonl(os.path.join(out_dir, "train.jsonl"), samples)
    write_jsonl(os.path.join(out_dir, "meta_train.jsonl"), metas)

    # 3) valid · test 는 기본 것 복사
    for file_name in ["valid.jsonl", "test.jsonl", "meta_valid.jsonl", "meta_test.jsonl"]:
        rows = read_jsonl(os.path.join(base_dir, file_name))
        write_jsonl(os.path.join(out_dir, file_name), rows)

    # 4) 종류 · 유형 통계
    kind_counts:dict = {}
    type_counts:dict = {}
    for meta in metas:
        kind_counts[meta["kind"]] = kind_counts.get(meta["kind"], 0) + 1
        type_counts[meta["type"]] = type_counts.get(meta["type"], 0) + 1
    stats = {"base": base_dir, "add": add_dirs, "seed": seed, "train": len(samples),
             "kinds": kind_counts, "types": type_counts}
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f'*합친 train:{len(samples)}  종류:{kind_counts}  유형:{type_counts}')
    return 0


#----------------------------------------------------------------------
# 명령줄
#----------------------------------------------------------------------
def main()->int:
    arg_parser = argparse.ArgumentParser(description="RAG 답변 생성 LoRA 학습 데이터 만들기")
    sub_parsers = arg_parser.add_subparsers(dest="command", required=True)

    units_parser = sub_parsers.add_parser("units", help="문서 파싱 → 근거 단위 · 작업 묶음")
    units_parser.add_argument("--docs", required=True, help="학습 전용 문서 폴더 (평가 문서 금지)")
    units_parser.add_argument("--work", default=os.path.join(SCRIPT_DIR, "work"))
    units_parser.add_argument("--max-units-per-doc", type=int, default=60, help="문서마다 질문 만들기 대상 근거 단위 상한")
    units_parser.add_argument("--seed", type=int, default=42)
    # [bong][2026-12-05] 계산 문항용 추가 문서
    units_parser.add_argument("--id-prefix", default="T", help="문서 id 앞글자 (다른 work 와 겹치지 않게, 예: L)")
    units_parser.add_argument("--all-train", action="store_true", help="모든 문서를 train 으로")
    units_parser.add_argument("--numeric-only", action="store_true", help="금액 · 일수 · 비율 값이 있는 단위만 작업 묶음에")
    units_parser.add_argument("--guide", default="qa_guide.md", help="작업 묶음에 적을 지침 파일 이름")

    # [bong][2026-12-05] 학습 파일 합치기 — 기본 out 에 추가 out 의 train 을 더해 섞음 (valid · test 는 기본 것)
    merge_parser = sub_parsers.add_parser("merge", help="여러 build 결과의 train 합치기")
    merge_parser.add_argument("--base", required=True, help="valid · test 를 가져올 build 결과 폴더")
    merge_parser.add_argument("--add", required=True, action="append", help="train 을 더할 build 결과 폴더 (여러 번 가능)")
    merge_parser.add_argument("--out", required=True)
    merge_parser.add_argument("--seed", type=int, default=42)

    build_parser = sub_parsers.add_parser("build", help="질문 · 정답 → 학습 파일")
    build_parser.add_argument("--work", default=os.path.join(SCRIPT_DIR, "work"))
    build_parser.add_argument("--out", default=os.path.join(SCRIPT_DIR, "out"))
    build_parser.add_argument("--drop-gold-ratio", type=float, default=0.2, help="정답 근거를 뺀 거절 짝 비율 (0~1)")
    build_parser.add_argument("--seed", type=int, default=42)

    args = arg_parser.parse_args()
    #-------------------------------------------------------------------
    if args.command == "units":
        return cmd_units(docs_dir=args.docs, work_dir=args.work, max_units_per_doc=args.max_units_per_doc, seed=args.seed,
                         id_prefix=args.id_prefix, all_train=args.all_train, numeric_only=args.numeric_only,
                         guide_name=args.guide)
    #-------------------------------------------------------------------
    elif args.command == "merge":
        return cmd_merge(base_dir=args.base, add_dirs=args.add, out_dir=args.out, seed=args.seed)
    #-------------------------------------------------------------------
    else:
        return cmd_build(work_dir=args.work, out_dir=args.out, drop_gold_ratio=args.drop_gold_ratio, seed=args.seed)


if __name__ == "__main__":
    sys.exit(main())
