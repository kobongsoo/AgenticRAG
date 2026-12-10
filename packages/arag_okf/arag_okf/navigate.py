#----------------------------------------------------------------------
# okf_nav — 검색 없이 OKF 번들의 목차 · 링크를 따라 답하기 (OKF/plan/OKF_nav_설계서_20261209.md)
# - 흐름 : [0] 목차(루트 + 폴더 index 를 이어 붙인 것)를 보고 열 파일 고르기
#          [1~3] 고른 파일 본문을 보여 주고, 본문 링크를 따라 더 열지 · 답할 수 있는지 묻기
#          [답] 연 파일들을 [E1]… 근거로 기준과 같은 답 프롬프트(q2)로 답 쓰기
# - 벡터 · BM25 · 리랭커 · MongoDB 를 쓰지 않는다. 근거 고르기는 전부 qwen4 가 한다
# - 보이는 범위는 okf 색인 조건과 같다 (원본이 src_prefixes 아래인 개념, Reference 는 목차에서 뺌)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_okf.navigate import NavConfig, OkfNavigator
# navigator = OkfNavigator(bundle_root="../OKF/bundles/company", bundle_name="company", llm=qwen_large,
#                          answer_system_prompt=system_prompt, nav_config=NavConfig(src_prefixes=["회사문서/"]))
# result = await navigator.ask(question="본인 결혼하면 경조금 얼마야?", history=[])
# result["answer"], result["evidence"], result["nav"]
#--------------------------------------------------------------------------------

import os
import re
import time
from dataclasses import dataclass, field

from arag_core.textutil import is_refusal_text
# [bong][2026-12-10] Python OKF 패키지(okf · okf_gen) → OKF-WikiBuilder DLL 로 읽는 arag_okf.model
#   => 번들 읽기 · 링크 경로 풀기는 DLL(okfb_read_bundle)이 하고, JSON 꺼내기는 model.parse_json_content
from .model import MARKDOWN_LINK_PATTERN, concept_id_from_path, link_target_of, load_bundle, nfc, parse_json_content, read_text
from .export import FOOTNOTE_DEFINITION_LINE, FOOTNOTE_REFERENCE, LINK_PLAIN, concept_in_scope, source_path_of, status_in_scope

__all__ = ["NavConfig", "OkfNavigator", "NAV_SYSTEM_PROMPT"]

#----------------------------------------------------------------------
# 전역 상수
#----------------------------------------------------------------------
REFUSAL_TEXT = "제공된 문서에서 해당 내용을 찾을 수 없습니다."     # arag_generate.REFUSAL_TEXT 와 같은 글
CATALOG_HIDDEN_TYPES = ("Article", "Section", "Reference", "Chapter")   # 목차에 넣지 않는 type (조항 · 절은 규정 파일 링크로, [bong][2026-12-09] 장 목록은 매뉴얼 링크로 닿음)
# [bong][2026-12-10] OKF-WikiBuilder(Rust) 위키의 하위 단위 — 사례(Case)는 사례집(CaseBook) 링크로, 쪽(Slide)은 발표 자료(Deck) 링크로 닿음
# => 빼지 않으면 사례 401개가 목차에 들어가 목차가 약 10만 자가 됨 (옛 Python 번들에는 이 type 이 없어 영향 없음)
CATALOG_HIDDEN_TYPES = CATALOG_HIDDEN_TYPES + ("Case", "Slide")
FOLDER_ORDER = ["regulations", "manuals", "benefits", "procedures", "terms", "roles"]   # 목차에 보일 폴더 순서
NAV_MAX_TOKENS = 300            # 탐색 답(JSON) 최대 토큰 — id 몇 개라 짧다

# 탐색 지시 (설계서 4.3)
NAV_SYSTEM_PROMPT = (
    "너는 사내 규정 지식 번들(OKF)을 탐색해 질문의 근거 파일을 찾는 도우미다.\n"
    "- [목차]와 이미 연 파일 본문의 링크 [글](id) 에 있는 id 만 고른다. id 를 지어내지 않는다.\n"
    "- 질문이 가리키는 규정·제도·용어의 파일을 고른다. 금액·기간·조건 같은 세부 내용은 조항 파일에 있으므로, "
    "규정 파일을 열었으면 그 안에서 질문과 관련된 조항 링크까지 연다.\n"
    "- 지원 제도(benefits)·절차(procedures)·용어(terms)·역할(roles) 파일은 여러 조항을 모아 기계가 정리한 것이라 "
    "틀리거나 다른 판이 섞였을 수 있다. 숫자·금액·기간·조건은 원문 조항에서 확인해야 하므로, 정리 파일만 열었으면 "
    "그 '# 근거' 의 조항 링크를 연 뒤에 ready 를 true 로 한다.\n"
    "- 옛 판(deprecated)은 질문이 그 시점이나 예전 기준을 물을 때만 연다.\n"
    "- 긴 파일은 쪽으로 나뉘어 있다. '(이어짐 — 다음 쪽은 id#p2 …)' 가 보이고 답이 아직 없으면 그 쪽 id 를 연다.\n"
    "- 한 번에 많아야 {max_open}개를 고른다. 관련 없는 파일은 고르지 않는다.\n"
    '- 출력은 JSON 하나만: {{"open": ["id", ...], "ready": true 또는 false}}\n'
    "  ready 는 '지금까지 연 파일만으로 질문에 답할 수 있다' 는 뜻이다. ready 가 true 이면 open 은 비워도 된다."
)


#######################################################################################################
# 탐색 설정 (config.toml [okf.nav])
#######################################################################################################
@dataclass
class NavConfig:
    max_rounds:int = 3              # 파일을 보여 주는 왕복 수 상한 (탐색 호출은 이것과 같음 — 마지막 왕복 뒤엔 묻지 않음)
    max_open_per_round:int = 5      # 한 번에 고를 수 있는 파일 수
    max_files:int = 12              # 근거로 열 수 있는 파일 수 합계
    file_chars:int = 4000           # 한 쪽 최대 글자 — 넘는 파일은 쪽으로 나눠 'id#p2' 로 이어 연다 ([bong][2026-12-09] 자르기 → 쪽)
    round_chars:int = 16000         # 한 왕복에 보여 줄 글자 합계 (넘는 파일은 다음 왕복으로)
    history_turns:int = 2           # 탐색 · 답 프롬프트에 넣을 이전 대화 턴 수
    answer_max_tokens:int = 600     # 답 최대 토큰 ([generate].max_tokens 와 같게)
    src_prefixes:list = field(default_factory=lambda: ["회사문서/"])   # 원본이 이 폴더인 개념만 보임 (okf 조건과 같음)
    include_deprecated:bool = True  # 옛 판 개념도 보임


#######################################################################################################
# 번들 탐색기
#######################################################################################################
class OkfNavigator:

    #------------------------------------------------------------------
    # 클래스 초기화 => 번들 읽기 · 보일 개념 고르기 · 목차 만들기
    # -in : bundle_root = '/…/OKF/bundles/company', bundle_name = 'company'
    # -in : llm = OpenAICompatLLM (qwen4, 8085)
    # -in : answer_system_prompt = 답 쓰기 지시 (config [generate].system_prompt 를 거절 문장으로 채운 글)
    # -option : nav_config = NavConfig
    #------------------------------------------------------------------
    def __init__(self, bundle_root:str, bundle_name:str, llm, answer_system_prompt:str, nav_config:NavConfig|None=None):
        assert bundle_root, f'bundle_root is empty'
        assert answer_system_prompt, f'answer_system_prompt is empty'
        if nav_config is None:
            nav_config = NavConfig()

        self.bundle = load_bundle(root=bundle_root)    # 번들 전체
        self.bundle_name = bundle_name                 # 'company'
        self.llm = llm                                 # qwen4
        self.answer_system_prompt = answer_system_prompt
        self.cfg = nav_config
        self.page_cache:dict = {}                      # [bong][2026-12-09] (개념 id, 링크 유지) → 쪽 목록

        # 보일 개념 {개념 id: Concept} 과 원본 경로 {개념 id: 'dataset/회사문서/….doc'}
        self.visible:dict = {}
        self.source_paths:dict = {}
        self.status_by_id:dict = {}         # [bong][2026-12-09] 개념 id → (범위 안 상태, 범위 안 새 판 id)
        self.select_visible()

        self.folder_notes = self.read_folder_notes()   # 루트 index.md 의 폴더 설명
        self.catalog_text = self.build_catalog()       # [목차] 글

    #------------------------------------------------------------------
    # 보일 개념 고르기 (okf 색인 조건과 같음 — 설계서 3장)
    #------------------------------------------------------------------
    def select_visible(self):
        prefixes = [nfc(prefix) for prefix in self.cfg.src_prefixes]
        for concept_id, concept in self.bundle.concepts.items():
            if concept.status() not in ("draft", "stable", "deprecated"):
                continue                                   # 모르는 상태 = 현재 지식이 아님
            if not concept_in_scope(concept=concept, bundle=self.bundle, src_prefixes=prefixes):
                continue                                   # 원본 폴더로 거르기 (비어 있으면 전부)

            # [bong][2026-12-09] 새 판이 범위 밖이면 현재 판으로 봄 (목차 '옛 판' · 머리 줄 '새 판' 에 씀)
            status, superseded_id = status_in_scope(concept=concept, bundle=self.bundle, src_prefixes=prefixes)
            if status == "deprecated" and not self.cfg.include_deprecated:
                continue
            self.status_by_id[concept_id] = (status, superseded_id)
            source_path = source_path_of(concept=concept, bundle=self.bundle)

            self.visible[concept_id] = concept
            if source_path:
                self.source_paths[concept_id] = f'dataset/{source_path}'
            else:
                self.source_paths[concept_id] = ""

    #------------------------------------------------------------------
    # 루트 index.md 에서 폴더 설명 읽기 => '* [benefits](<benefits/index.md>) - 회사가 주는 …'
    # -out: notes:dict = {'benefits': '회사가 주는 지원 제도 · 급부 …'}
    #------------------------------------------------------------------
    def read_folder_notes(self)->dict:
        notes:dict = {}
        root_index_path = os.path.join(self.bundle.root, "index.md")
        if not os.path.isfile(root_index_path):
            return notes
        for line in read_text(root_index_path).splitlines():
            match = re.match(r"^\s*[*-]\s*\[([^\]]+)\]\([^)]*\)\s*-\s*(.+)$", line)
            if match:
                notes[match.group(1).strip()] = match.group(2).strip()
        return notes

    #------------------------------------------------------------------
    # 목차 만들기 (설계서 4.1) — 루트와 폴더 index 를 이어 붙인 꼴, 조항 · 절 · Reference 는 뺌
    # -out: str = '## benefits — 회사가 주는 …\n- benefits/경조금 | Benefit | 경조금 — …'
    #------------------------------------------------------------------
    def build_catalog(self)->str:
        lines_by_folder:dict = {}
        for concept_id, concept in sorted(self.visible.items()):
            if concept.type in CATALOG_HIDDEN_TYPES:
                continue
            folder = concept_id.split("/", 1)[0]
            label = concept.title

            # 규정 · 매뉴얼은 시행일 · 옛 판 표시
            marks:list = []
            effective_date = concept.meta.get("x-arag-effective-date")
            if effective_date:
                marks.append(str(effective_date))
            if self.status_by_id[concept_id][0] == "deprecated":       # [bong][2026-12-09] 범위 안에서 본 상태
                marks.append("옛 판")
            if len(marks) > 0:
                label = f'{label}({", ".join(marks)})'

            line = f'- {concept_id} | {concept.type} | {label}'
            if concept.description:
                line += f' — {concept.description}'
            lines_by_folder.setdefault(folder, []).append(line)

        # 폴더 순서대로 (모르는 폴더는 뒤에)
        folders = [name for name in FOLDER_ORDER if name in lines_by_folder]
        for name in sorted(lines_by_folder):
            if name not in folders:
                folders.append(name)

        parts:list = []
        for folder in folders:
            header = f'## {folder}'
            if folder in self.folder_notes:
                header += f' — {self.folder_notes[folder]}'
            parts.append(header + "\n" + "\n".join(lines_by_folder[folder]))
        return "\n\n".join(parts)

    #------------------------------------------------------------------
    # 본문 링크 바꾸기
    #=> 탐색 LLM 이 링크를 따라 열 수 있게, 보이는 개념을 가리키는 링크는 [글](개념 id) 로 바꾸고
    #    나머지(안 보이는 개념 · 원본 파일 · 외부 링크)는 글만 남긴다.
    #    1) 각주 표시 · 정의 줄 지우기
    #    2) 링크마다 대상 → 번들 안 경로 ([bong][2026-12-10] DLL 이 미리 푼 표 concept.resolve_link 로)
    #    3) 보이는 개념이면 id 링크, 아니면 글만
    #
    # -in: concept    = 본문을 가진 Concept
    # -in: keep_links = False 면 늘 글만 남김 (답 근거용, 기본 True)
    #
    # -out: text = 바꾼 본문
    # -out: error = 예외 없음
    #------------------------------------------------------------------
    def rewrite_links(self, concept, keep_links:bool=True)->str:
        text = FOOTNOTE_DEFINITION_LINE.sub("", concept.body)
        text = FOOTNOTE_REFERENCE.sub("", text)

        pieces:list = []
        last_end = 0
        for match in MARKDOWN_LINK_PATTERN.finditer(text):
            pieces.append(text[last_end:match.start()])
            last_end = match.end()

            # 링크 글 = '[' 와 '](' 사이
            whole = match.group(0)
            label = whole[1:whole.index("](")] if "](" in whole else whole
            if not keep_links:
                pieces.append(label)
                continue

            # 대상 → 개념 id (이 파일 폴더 기준 해석 — DLL 이 읽을 때 풀어 둔 값)
            resolved = concept.resolve_link(link_target_of(match))
            target_id = concept_id_from_path(resolved) if resolved else ""
            is_navigable = target_id in self.visible and self.visible[target_id].type != "Reference"   # 원본 파일 정보는 열 필요 없음
            if is_navigable:
                pieces.append(f'[{label}]({target_id})')
            else:
                pieces.append(label)                    # 안 보이는 개념 · 원본 파일 · 외부 링크는 글만
        pieces.append(text[last_end:])

        cleaned = "".join(pieces)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    #==============================================================
    # [bong][2026-12-09] 긴 파일은 쪽으로 나눔 — 'id#p2' 로 다음 쪽을 연다 (설계서 4.2 수정)
    # => 4,000자에서 자르면 김영란법 사례집 15문항의 정답 인용 28개가 잘려 나가 구조상 못 맞힘 (측정)
    #==============================================================

    #------------------------------------------------------------------
    # 파일 id 나누기 => 'manuals/x/절#p2' → ('manuals/x/절', 2), 쪽 표시가 없으면 1쪽
    #------------------------------------------------------------------
    def split_file_id(self, file_id:str)->tuple:
        match = re.match(r"^(.*)#p(\d+)$", file_id)
        if match is None:
            return file_id, 1
        return match.group(1), int(match.group(2))

    #------------------------------------------------------------------
    # 본문을 쪽으로 나누기 (쪽마다 file_chars 글자 안, 줄바꿈에서 끊음)
    # -in : concept_id, keep_links = True(탐색용) | False(답 근거용)
    # -out: pages:list[str] (짧은 파일은 1쪽)
    #------------------------------------------------------------------
    def pages_of(self, concept_id:str, keep_links:bool)->list:
        cache_key = (concept_id, keep_links)
        if cache_key in self.page_cache:
            return self.page_cache[cache_key]

        body = self.rewrite_links(concept=self.visible[concept_id], keep_links=keep_links)
        pages:list = []
        while len(body) > self.cfg.file_chars:
            cut = body.rfind("\n", self.cfg.file_chars // 2, self.cfg.file_chars)   # 뒤쪽 절반 안의 마지막 줄바꿈
            if cut < 0:
                cut = self.cfg.file_chars                                         # 줄바꿈이 없으면 글자 수로
            pages.append(body[:cut].strip())
            body = body[cut:]
        pages.append(body.strip())
        self.page_cache[cache_key] = pages
        return pages

    #------------------------------------------------------------------
    # 쪽 수 (탐색용 기준 — 고른 id 의 쪽 번호가 맞는지 볼 때)
    #------------------------------------------------------------------
    def page_count(self, concept_id:str)->int:
        return len(self.pages_of(concept_id=concept_id, keep_links=True))

    #------------------------------------------------------------------
    # 파일(쪽) 하나를 탐색용으로 보여 주는 글 (설계서 4.2)
    # -in : file_id = 'regulations/경조사지원규정@2012-01-01' | 'manuals/x/절#p2'
    # -out: str
    #------------------------------------------------------------------
    def render_for_nav(self, file_id:str)->str:
        concept_id, page_no = self.split_file_id(file_id)
        concept = self.visible[concept_id]
        status, superseded_id = self.status_by_id[concept_id]          # [bong][2026-12-09] 범위 안에서 본 상태 · 새 판
        info = [f'type: {concept.type}', f'상태: {status}']
        effective_date = concept.meta.get("x-arag-effective-date")
        if effective_date:
            info.append(f'시행일: {effective_date}')
        if superseded_id:
            info.append(f'새 판: {superseded_id}')

        pages = self.pages_of(concept_id=concept_id, keep_links=True)
        if len(pages) > 1:
            info.append(f'쪽: {page_no}/{len(pages)}')

        lines = [f'=== {file_id} ===', " | ".join(info), f'제목: {concept.title}']
        if concept.description and page_no == 1:
            lines.append(f'설명: {concept.description}')
        lines.append(pages[page_no - 1])
        if page_no < len(pages):
            lines.append(f'(이어짐 — 다음 쪽은 {concept_id}#p{page_no + 1} 를 열면 보인다. 모두 {len(pages)}쪽)')
        return "\n".join(lines)

    #------------------------------------------------------------------
    # 파일(쪽) 하나를 답 근거로 쓸 글 (링크 문법 없이) — 머리 줄은 기준 근거 '[E1] 문서 > 절' 과 같은 꼴
    # -in : eid = 'E1', file_id
    # -out: str
    #------------------------------------------------------------------
    def render_for_answer(self, eid:str, file_id:str)->str:
        concept_id, page_no = self.split_file_id(file_id)
        concept = self.visible[concept_id]
        header = concept.title
        regulation_path = str(concept.meta.get("x-arag-regulation") or "").lstrip("/")
        regulation = self.bundle.concept_at(regulation_path) if regulation_path else None
        if regulation is not None:
            header = f'{regulation.title} > {concept.title}'      # 조항이면 '규정 > 조항'
        effective_date = concept.meta.get("x-arag-effective-date")
        if regulation is not None and regulation.meta.get("x-arag-effective-date"):
            effective_date = regulation.meta.get("x-arag-effective-date")
        if effective_date:
            header += f' ({effective_date})'

        # 탐색 때 본 쪽과 같은 글이 되도록 탐색용 쪽에서 링크 문법만 지운다 ('[글](id)' → '글')
        pages = self.pages_of(concept_id=concept_id, keep_links=True)
        page_index = min(page_no, len(pages)) - 1
        if len(pages) > 1:
            header += f' (쪽 {page_index + 1}/{len(pages)})'
        page_text = LINK_PLAIN.sub(r"\2", pages[page_index])
        parts = [f'[{eid}] {header}']
        if concept.description and concept.type not in ("Article", "Section") and page_index == 0:
            parts.append(concept.description)
        parts.append(page_text)
        return "\n".join(parts)
    #==============================================================

    #------------------------------------------------------------------
    # 이전 대화 글 (최근 N 턴)
    # -in : history = [{"q": "…", "a": "…"}]
    # -out: str ('' 이면 없음)
    #------------------------------------------------------------------
    def history_text(self, history:list)->str:
        if self.cfg.history_turns <= 0 or not history:
            return ""
        recent_turns = history[-self.cfg.history_turns:]
        lines:list = ["[이전 대화]"]
        for turn in recent_turns:
            lines.append(f'사용자: {turn.get("q", "")}')
            lines.append(f'도우미: {turn.get("a", "")}')
        return "\n".join(lines)

    #------------------------------------------------------------------
    # 고른 id 정리 => '.md' · 앞 '/' 떼기, 보이는 개념만, 이미 연 것 · 줄 선 것 빼기, 개수 상한
    # -in : raw_ids = qwen4 가 준 목록, taken = 이미 연 id + 줄 선 id
    # -in : room = 더 받을 수 있는 수
    # -out: (accepted:list, rejected:list)
    #------------------------------------------------------------------
    def clean_ids(self, raw_ids, taken:set, room:int)->tuple:
        accepted:list = []
        rejected:list = []
        if not isinstance(raw_ids, list):
            return accepted, rejected
        for raw_id in raw_ids:
            file_id = nfc(str(raw_id).strip()).lstrip("/")
            base_id, page_no = self.split_file_id(file_id)       # [bong][2026-12-09] 'id#p2' 쪽 표시
            if base_id.endswith(".md"):
                base_id = base_id[:-3]
            if base_id not in self.visible or page_no < 1 or page_no > self.page_count(base_id):
                rejected.append(str(raw_id))           # 없는 id · 없는 쪽 (지어냈거나 숨긴 개념)
                continue
            concept_id = base_id if page_no == 1 else f'{base_id}#p{page_no}'
            if concept_id in taken or concept_id in accepted:
                continue
            if len(accepted) >= min(room, self.cfg.max_open_per_round):
                break
            accepted.append(concept_id)
        return accepted, rejected

    #------------------------------------------------------------------
    # 탐색 한 번 묻기 => JSON {"open":[…], "ready":bool}
    # -in : messages = 지금까지 대화
    # -out: (data:dict|None, llm_result, error:str)
    #------------------------------------------------------------------
    async def ask_nav(self, messages:list)->tuple:
        llm_result = await self.llm.chat(messages=messages, max_tokens=NAV_MAX_TOKENS)
        data, parse_error = parse_json_content(llm_result.text)
        if data is not None:
            return data, llm_result, ""

        # JSON 이 깨지면 한 번 더 — 앞 답과 오류를 보여 주고 다시 (OKF 생성기와 같은 방식)
        retry_messages = messages + [
            {"role": "assistant", "content": llm_result.text},
            {"role": "user", "content": f'JSON 문법 오류({parse_error}). {{"open": [...], "ready": true|false}} 꼴 JSON 하나로만 다시 답하라.'}]
        retry_result = await self.llm.chat(messages=retry_messages, max_tokens=NAV_MAX_TOKENS)
        data, parse_error = parse_json_content(retry_result.text)
        if data is None:
            return None, retry_result, f'json:{parse_error}'
        return data, retry_result, ""

    #------------------------------------------------------------------
    # 탐색 (설계서 4장 [0] ~ [3])
    # -in : question, history
    # -out: (opened:list[개념 id], trace:list[dict], stats:dict)
    #------------------------------------------------------------------
    async def navigate(self, question:str, history:list)->tuple:
        system_prompt = NAV_SYSTEM_PROMPT.format(max_open=self.cfg.max_open_per_round)
        opened:list = []             # 근거로 연 파일 (연 순서)
        pending:list = []            # 골랐지만 아직 안 보여 준 파일
        trace:list = []              # 왕복 기록
        stats = {"nav_calls": 0, "tokens_in": 0, "tokens_out": 0, "rejected_ids": 0}

        # [0] 목차 보고 고르기
        first_parts:list = []
        history_part = self.history_text(history)
        if history_part:
            first_parts.append(history_part)
        first_parts.append(f'[질문] {question}')
        first_parts.append("[목차]\n" + self.catalog_text)
        first_parts.append("질문의 근거가 있을 파일을 [목차]에서 골라 JSON 으로 답하라.")
        messages:list = [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": "\n\n".join(first_parts)}]

        start_time = time.perf_counter()
        data, llm_result, error = await self.ask_nav(messages)
        self.add_usage(stats=stats, llm_result=llm_result)
        messages.append({"role": "assistant", "content": llm_result.text})
        selected, rejected = self.clean_ids(raw_ids=(data or {}).get("open"), taken=set(), room=self.cfg.max_files)
        pending.extend(selected)
        stats["rejected_ids"] += len(rejected)
        trace.append({"round": 0, "open": selected, "rejected": rejected, "ready": bool((data or {}).get("ready")),
                      "error": error, "ms": round((time.perf_counter() - start_time) * 1000, 1)})

        # [1 ~ max_rounds] 파일 보여 주기 → 더 열기 · 답할 수 있음
        for round_no in range(1, self.cfg.max_rounds + 1):
            if len(pending) == 0:
                break

            # 1) 이번에 보여 줄 파일 (글자 상한 안에서, 넘는 것은 다음 왕복)
            shown_texts:list = []
            shown_ids:list = []
            shown_chars = 0
            while len(pending) > 0 and len(opened) < self.cfg.max_files:
                concept_id = pending[0]
                rendered = self.render_for_nav(concept_id)
                is_over = shown_chars + len(rendered) > self.cfg.round_chars and len(shown_ids) > 0
                if is_over:
                    break
                pending.pop(0)
                shown_texts.append(rendered)
                shown_ids.append(concept_id)
                opened.append(concept_id)
                shown_chars += len(rendered)

            # 2) 마지막 왕복이거나 파일 상한이면 더 묻지 않음
            is_last_round = round_no == self.cfg.max_rounds
            is_full = len(opened) >= self.cfg.max_files
            if is_last_round or is_full:
                trace.append({"round": round_no, "shown": shown_ids, "asked": False})
                break

            # 3) 묻기
            user_parts = ["[연 파일]\n" + "\n\n".join(shown_texts),
                          "[이미 연 id] " + ", ".join(opened)]
            if len(pending) > 0:
                user_parts.append("[다음에 보여 줄 id] " + ", ".join(pending))
            user_parts.append(f'[질문] {question}\n'
                              "더 열 파일이 있으면 open 에, 지금까지 연 파일로 답할 수 있으면 ready 를 true 로 JSON 답하라.")
            messages.append({"role": "user", "content": "\n\n".join(user_parts)})

            start_time = time.perf_counter()
            data, llm_result, error = await self.ask_nav(messages)
            self.add_usage(stats=stats, llm_result=llm_result)
            messages.append({"role": "assistant", "content": llm_result.text})
            is_ready = bool((data or {}).get("ready"))
            room = self.cfg.max_files - len(opened) - len(pending)
            selected, rejected = self.clean_ids(raw_ids=(data or {}).get("open"), taken=set(opened) | set(pending),
                                                room=max(room, 0))
            stats["rejected_ids"] += len(rejected)
            trace.append({"round": round_no, "shown": shown_ids, "open": selected, "rejected": rejected,
                          "ready": is_ready, "error": error, "ms": round((time.perf_counter() - start_time) * 1000, 1)})

            if is_ready:
                break                                     # 답할 수 있음 (줄 선 파일은 버림)
            if data is None:
                break                                     # JSON 실패 — 지금까지 연 파일로 답
            pending.extend(selected)
            if len(selected) == 0 and len(pending) == 0:
                break                                     # 더 열 것이 없음

        return opened, trace, stats

    #------------------------------------------------------------------
    # LLM 사용량 더하기
    #------------------------------------------------------------------
    def add_usage(self, stats:dict, llm_result):
        stats["nav_calls"] += 1
        stats["tokens_in"] += llm_result.tokens_in
        stats["tokens_out"] += llm_result.tokens_out

    #------------------------------------------------------------------
    # 질문 하나 답하기 (탐색 + 답 쓰기)
    # -in : question = '나 다음달 결혼하는데 …', history = [{"q","a"}]
    # -out: result:dict = {"answer", "refused", "evidence":[{"eid","concept_id","path","text"}],
    #                      "nav":{trace, opened, …}, "timings_ms", "counts"}
    #------------------------------------------------------------------
    async def ask(self, question:str, history:list|None=None)->dict:
        assert question, f'question is empty'
        if history is None:
            history = []
        total_start = time.perf_counter()

        # 1) 탐색
        nav_start = time.perf_counter()
        opened, trace, stats = await self.navigate(question=question, history=history)
        nav_ms = (time.perf_counter() - nav_start) * 1000

        # 2) 근거
        evidence:list = []
        for position, concept_id in enumerate(opened):
            eid = f'E{position + 1}'
            base_id, _ = self.split_file_id(concept_id)           # [bong][2026-12-09] 쪽 id → 개념 id
            evidence.append({"eid": eid, "concept_id": concept_id, "path": self.source_paths.get(base_id, ""),
                             "text": self.render_for_answer(eid=eid, file_id=concept_id)})

        # 3) 답 쓰기 (근거가 없으면 부르지 않고 거절)
        generate_start = time.perf_counter()
        answer = REFUSAL_TEXT
        answer_tokens_in = 0
        answer_tokens_out = 0
        answer_calls = 0
        if len(evidence) > 0:
            user_parts:list = []
            history_part = self.history_text(history)
            if history_part:
                user_parts.append(history_part)
            evidence_texts = [item["text"] for item in evidence]       # '[E1] 머리\n본문' 목록
            user_parts.append("[근거]\n" + "\n\n".join(evidence_texts))
            user_parts.append(f'[질문] {question}')
            messages = [{"role": "system", "content": self.answer_system_prompt},
                        {"role": "user", "content": "\n\n".join(user_parts)}]
            llm_result = await self.llm.chat(messages=messages, max_tokens=self.cfg.answer_max_tokens)
            answer = llm_result.text.strip()
            answer_tokens_in = llm_result.tokens_in
            answer_tokens_out = llm_result.tokens_out
            answer_calls = 1
        generate_ms = (time.perf_counter() - generate_start) * 1000

        total_ms = (time.perf_counter() - total_start) * 1000
        return {
            "answer": answer,
            "refused": is_refusal_text(answer),
            "evidence": evidence,
            "nav": {"trace": trace, "opened": opened, "rounds": len([step for step in trace if step["round"] > 0]),
                    "rejected_ids": stats["rejected_ids"]},
            "timings_ms": {"navigate": round(nav_ms, 1), "generate": round(generate_ms, 1), "total": round(total_ms, 1)},
            "counts": {"jev": 0, "qwen_small": 0, "embed": 0, "rerank": 0, "mongo": 0,
                       "qwen_large": stats["nav_calls"] + answer_calls, "nav_calls": stats["nav_calls"],
                       "tokens_in_large": stats["tokens_in"] + answer_tokens_in,
                       "tokens_out_large": stats["tokens_out"] + answer_tokens_out,
                       "evidence_tokens": answer_tokens_in},
        }
