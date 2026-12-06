#----------------------------------------------------------------------
# Extract 블록 (온톨로지통합 설계서 5.2) — 규정 문서 하나 → 엔티티 · 관계 (스키마를 지킨 것만)
# - 흐름
#   1) 문서 메타 : 규정 이름 · 최초 시행일 · 이 판의 시행일 (LLM 1회, 실패하면 파일 이름에서 추정)
#   2) 절 묶음   : 이어진 절을 max_group_tokens 까지 묶는다 (짧은 절마다 부르면 호출이 너무 많다)
#   3) 추출      : 묶음마다 LLM 1회 — 스키마 클래스 · 관계만 쓰게 하고 JSON 으로 받는다 (동시에 보냄)
#   4) 검증(규칙): 클래스 · 관계 · from/to 타입이 스키마에 있는지, quote 가 원문에 있는지,
#                  금액 값이 quote 의 숫자와 맞는지 → 어긋나면 버리고 rejected 에 이유를 남긴다
#   5) 정규화    : 엔티티 id 만들기(normalize.make_entity_id) · 별칭 사전으로 이름 합치기
# - 필요한 포트 : LLM (필수). 스키마는 입력으로 받는다 (YAML 읽기는 조립기가 한다 — 블록은 pyyaml 을 모른다)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = Extract(llm=qwen_large, cfg=ExtractConfig(use_json_schema=False))
# output = await block.run(ExtractInput(doc_id="d_…", doc_title="03.경조사지원규정_12.01.01",
#                                       sections=[ExtractSection(section_id=0, text="…", chunks=[…])],
#                                       ontology=schema_dict))
# output.entities   # [KgEntity, …]
# output.relations  # [KgRelation, …]
#--------------------------------------------------------------------------------
import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import Contract, KgEntity, KgRelation
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER
from arag_core.textutil import extract_json, extract_numbers, normalize_for_match

from .normalize import build_alias_lookup, make_entity_id, norm_name, parse_title_meta, quote_values

__all__ = ["ExtractConfig", "ExtractSection", "ExtractInput", "ExtractOutput", "Extract", "describe_schema"]

BLOCK_VERSION = "0.1.0"
PROMPT_VERSION = "x7"          # [bong][2026-12-02] x1 → x2 : 표 지급기준을 따로 뽑음, null 금지 · x3 : 사실 한 줄 형식 + 잘린 출력 살리기
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
REG_KEY = "REG"                 # 프롬프트에서 "이 문서 규정" 을 가리키는 키

SYSTEM_PROMPT = "너는 회사 규정 문서에서 정해진 스키마에 맞는 사실만 뽑아 JSON 으로 답하는 도우미다."

# 1) 문서 메타 지시
META_INSTRUCTION = (
    "위 문서의 규정 이름과 시행일을 아래 JSON 하나로만 답하라. 문서에 없으면 null.\n"
    '{"name": "규정 이름", "first_effective_date": "YYYY-MM-DD (최초 시행·제정일)", '
    '"effective_date": "YYYY-MM-DD (이 판의 시행일 = 가장 늦은 개정 시행일)"}'
)

# 3) 추출 지시 (스키마 설명은 describe_schema 가 만들어 앞에 붙인다)
# [bong][2026-12-02] x3 : 엔티티 목록 + 관계 목록 → "사실 한 줄" 목록 (주어 · 관계 · 목적어 · 인용문을 한 객체에)
#   => 엔티티 목록을 먼저 쓰게 하면 출력 상한(2,500)에서 잘릴 때 관계가 통째로 사라졌다
#      (의료비 · 주택자금 · 교통비 2022 → 관계 0, 취업규칙 2020 → 30쪽에서 관계 16)
#   => 사실 한 줄 형식이면 잘려도 앞의 완성된 사실은 건진다 (_salvage_facts)
EXTRACT_INSTRUCTION = (
    "위 [본문]에서 스키마에 맞는 사실(관계)을 뽑아 아래 JSON 하나로만 답하라. 들여쓰기 · 줄바꿈 없이 한 줄로 쓴다.\n"
    '{"facts": [{"s": {"type": "클래스", "name": "이름", "props": {}}, "p": "관계", '
    '"o": {"type": "클래스", "name": "이름", "props": {}}, "quote": "본문 원문 그대로"}]}\n'
    "규칙:\n"
    "- 스키마에 있는 클래스·관계·속성만 쓴다. 본문에 없는 내용은 쓰지 않는다.\n"
    f'- 이 문서 규정은 s 또는 o 자리에 문자열 "{REG_KEY}" 로 쓴다 (예: "s": "{REG_KEY}", "p": "PROVIDES").\n'
    "- 다른 규정을 언급하면 {\"type\": \"Regulation\", \"name\": \"규정 이름\"} 으로 REFERS_TO.\n"
    # [bong][2026-12-02] 표 행은 따로 뽑는다 (TABLE_INSTRUCTION) — 한 번에 시키면 27B 가 표 행을 통째로 건너뜀 (경조사 표 16행 → 0)
    "- 표(| 로 시작하는 줄)의 행별 지급기준은 따로 뽑으니 여기서는 만들지 않는다. 표 밖 문장에 나오는 지급기준만 BenefitRule 로.\n"
    "- props 에는 값이 있는 속성만 쓴다 (null 금지). 같은 대상은 사실마다 같은 type · name 으로 쓴다.\n"
    "- Amount 의 props: value 는 숫자 하나(원은 원 단위 정수 50만원 → 500000, 일수·비율은 적힌 수 그대로), unit 필수. name 은 비워도 된다.\n"
    "- Condition 은 name 에 조건 문장(원문에 가깝게)을 쓴다.\n"
    "- quote 는 꼭 쓴다: 본문에서 그대로 복사한 이어진 구간, 60자 이내, 숫자가 있으면 숫자 포함.\n"
    # [bong][2026-12-02] x5 · x6 에서 더했던 본문 지시(급부 없는 규정도 뽑기 · 방향 예시 · 근태 규칙)는 뺐다
    #   => 정답 4문서에서 x4 정밀도 0.648 · 재현율 0.362 → x6 0.601 · 0.338 (이사회 0 → 24 는 얻었지만 의료비 관계가 0.93 → 0.21)
    #   => 다시 시도할 때는 한 줄씩 넣고 정답 4문서로 재야 한다 (doc/온톨로지_1단계_구축_20261202.md 6장)
    # [bong][2026-12-02] 한정자 칸 이름 q → approval (27B 가 짧은 q 칸에 인용문을 적어 quote 가 비었다 — 의료비 44건)
    "- APPROVED_BY 사실에만 \"approval\": \"전결|합의|사전승인|결정|허가\" 를 더한다.\n"
    '- 뽑을 것이 없으면 {"facts": []}'
)

# [bong][2026-12-02] 표 지급기준 지시 — 행마다 짧은 형식으로 받고, 엔티티 · 관계는 코드가 만든다 (_rules_to_raw)
#   => 엔티티 4~6개 + 관계를 JSON 으로 다 쓰게 하면 출력이 길어 27B 가 표를 건너뛴다
TABLE_INSTRUCTION = (
    "위 [표]의 각 행에서 지급기준을 뽑아 아래 JSON 하나로만 답하라. 값이 없는 칸('-', 빈칸)은 items 에 넣지 않는다.\n"
    '{"rules": [{"row": "행 원문 그대로 복사 (| 포함)", "event": "지급 사유 — 표에 적힌 글 그대로, 괄호 포함 (예: 자녀 출산(배우자))","subject": "본인|배우자|자녀|부모|배우자 부모|형제자매|조부모 중 하나 또는 생략",\n'
    '  "group": "적용 대상이 행마다 다르면 (예: 부장, 전무 이상 임원), 아니면 생략",\n'
    '  "summary": "사유 → 급부 값 한 줄 (예: 본인 결혼 → 경조휴가 5일, 경조금 500,000원)",\n'
    '  "items": [{"benefit": "급부 이름 (열 제목에서, 예: 경조휴가 · 경조금 · 숙박비)", "category": "money|leave|loan|goods|allowance|expense",\n'
    '             "value": 숫자, "unit": "KRW|USD|day|percent|km|count", "period": "once|per_day|per_night|per_month|per_year|per_case|total",\n'
    '             "kind": "fixed|cap|actual_cost|formula", "basis": "단위 기준이 있으면 (예: 1인당)"}],\n'
    '  "conditions": ["행의 비고 · 기타 칸 문장 (예: 화환 지급)"]}]}\n'
    # [bong][2026-12-02] '원은 원 단위 정수' 지시가 달러 표에서 ×1000 을 부름 → 표에 적힌 숫자 그대로 + [단위] 줄을 따름
    "규칙: value 는 표에 적힌 숫자 그대로(쉼표만 뺌, 500,000 → 500000). 단위는 [단위] 줄을 따른다 "
    "(미 달러화 → USD, 원 → KRW, [단위] 줄이 없고 금액 열이면 KRW, 일수는 day). 숫자를 곱하거나 바꾸지 않는다. "
    "지급기준 표가 아니면 {\"rules\": []}\n"
    # [bong][2026-12-02] 열 제목('휴가(일)' · '금액(원)')을 그대로 급부 이름으로 써서 같은 급부가 둘로 갈림 → 본문에서 찾은 이름을 알려 준다
    "급부 이름은 [이 규정의 급부]에 있으면 그 이름을 쓴다 (열 제목 '휴가(일)' → 경조휴가 처럼). 없을 때만 새 이름."
)


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class ExtractConfig:
    max_group_tokens:int = 700          # 한 번에 보낼 절 묶음 크기 (토큰, 절 tokens 합) — [bong][2026-12-02] 1500 → 700 (400 은 의료비 관계 재현율 0.93 → 0.57 이라 되돌림)
    max_tokens:int = 4000               # 추출 출력 상한 — [bong][2026-12-02] 2500 → 4000 (의료비 · 취업규칙에서 2500 에 걸림)
    meta_max_tokens:int = 200           # 메타 출력 상한
    meta_head_chars:int = 1200          # 메타 추출에 넣을 문서 앞부분 글자 수
    meta_tail_chars:int = 1500          # 메타 추출에 넣을 문서 뒷부분 글자 수 (부칙 · 시행일)
    max_quote_chars:int = 120           # quote 가 이보다 길면 버림 (통째로 복사하는 것 방지)
    use_json_schema:bool = False        # 27B(MTP 켬)는 json_schema 를 못 받는다 (4.5.1) — 4B 는 True 가능
    # [bong][2026-12-02] 표 지급기준을 따로 뽑기 (TABLE_INSTRUCTION)
    table_rules:bool = True             # 표를 행 단위로 따로 뽑을지
    table_rows_per_call:int = 20        # 한 번에 보낼 표 행 수 (머리글은 매번 붙임) — [bong][2026-12-02] 20 → 8 시험했다가 되돌림 (출장여비 금액 49 → 12)
    table_max_tokens:int = 3000         # 표 추출 출력 상한
    max_row_quote_chars:int = 300       # 표 행 인용문 상한 (행 전체를 인용하므로 문장 인용(120)보다 길다)


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class ExtractSection(Contract):
    schema_: Literal["arag.extract_section/0"] = Field("arag.extract_section/0", alias="schema")
    section_id: int | None = None
    path: list[str] = []
    text: str                               # 절 글 (청크를 이은 것)
    tokens: int = 0
    chunks: list[dict] = []                 # [{"chunk_id": "d_…:3", "text": "…"}] — quote 가 어느 청크에 있는지 찾는다


class ExtractInput(Contract):
    schema_: Literal["arag.extract_in/0"] = Field("arag.extract_in/0", alias="schema")
    doc_id: str
    doc_title: str = ""
    doc_path: str = ""
    sections: list[ExtractSection]
    ontology: dict                          # 스키마 (regulation_schema.yaml 을 읽은 dict)


class ExtractOutput(Contract):
    schema_: Literal["arag.extract_out/0"] = Field("arag.extract_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    error: str | None = None
    degraded: list[str] = []
    regulation: dict = {}                   # {"id", "name", "first_effective_date", "effective_date", "meta_source"}
    entities: list[KgEntity] = []
    relations: list[KgRelation] = []
    rejected: list[dict] = []               # [{"kind": "entity"|"relation"|"group", "item": …, "reason": "…"}]
    groups: int = 0
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    timings_ms: dict[str, float] = {}


#----------------------------------------------------------------------
# 스키마 → 프롬프트용 설명 글
# -in : ontology = 스키마 dict
# -out: text:str = "[클래스]\n- Benefit(ben): 지원 제도 … 속성: name, category(money|leave|…)\n[관계]\n- HAS_AMOUNT: BenefitRule → Amount"
#----------------------------------------------------------------------
def describe_schema(ontology:dict)->str:
    lines:list = ["[클래스]"]
    for class_name, class_def in ontology["classes"].items():
        if class_name == "Regulation":
            note = " (이 문서 규정은 REG — 다른 규정 언급에만 씀)"
        else:
            note = ""
        property_parts:list = []
        for prop_name, prop_def in (class_def.get("properties") or {}).items():
            if prop_def.get("type") == "enum":
                property_parts.append(f'{prop_name}({"|".join(prop_def["values"])})')
            else:
                property_parts.append(prop_name)
        lines.append(f'- {class_name}: {class_def.get("description", "")}{note}. 속성: {", ".join(property_parts)}')

    lines.append("[관계]")
    for relation_name, relation_def in ontology["relations"].items():
        from_types = relation_def["from"] if isinstance(relation_def["from"], list) else [relation_def["from"]]
        to_types = relation_def["to"] if isinstance(relation_def["to"], list) else [relation_def["to"]]
        lines.append(f'- {relation_name}: {"|".join(from_types)} → {"|".join(to_types)}')
    return "\n".join(lines)


#######################################################################################################
# Extract 블록
#######################################################################################################
class Extract:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : llm = LLM 포트 (27B 또는 4B)
    # -option : cfg, recorder
    #------------------------------------------------------------------
    def __init__(self, llm, cfg:ExtractConfig|None=None, recorder=NOOP_RECORDER):
        assert llm is not None, f'llm is empty'
        if cfg is None:
            cfg = ExtractConfig()
        self.llm = llm
        self.cfg = cfg
        self.recorder = recorder

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "extract", "version": BLOCK_VERSION, "prompt": PROMPT_VERSION,
                "input": "arag.extract_in/0", "output": "arag.extract_out/0",
                "ports": {"required": ["LLM"], "optional": ["Recorder"]}}

    #------------------------------------------------------------------
    # 실행
    # -in : inp = ExtractInput
    # -out: ExtractOutput
    #------------------------------------------------------------------
    async def run(self, inp:ExtractInput)->ExtractOutput:
        assert inp.doc_id, f'doc_id is empty'
        assert "classes" in inp.ontology and "relations" in inp.ontology, f'ontology is wrong'
        output = ExtractOutput()
        if len(inp.sections) == 0:
            return output

        start_time = time.perf_counter()
        with self.recorder.span("extract", stage="extract", kind="stage") as span:
            # 1) 문서 메타 → 이 문서 규정 엔티티
            regulation = await self._doc_meta(inp=inp, output=output)
            output.regulation = regulation

            # 2) 절 묶음
            groups = self._make_groups(inp.sections)
            output.groups = len(groups)

            # 3) 묶음마다 추출 (동시에 — LLM 어댑터의 세마포어가 동시 수를 막는다)
            tasks:list = []
            for group in groups:
                tasks.append(self._extract_group(inp=inp, group=group, regulation=regulation, output=output))
            group_results = await asyncio.gather(*tasks)

            # 4) 묶음 결과 합치기 (같은 id 엔티티는 하나로, 같은 s·p·o 관계는 처음 것만)
            self._merge_results(group_results=group_results, regulation=regulation, inp=inp, output=output)

            if len(output.degraded) > 0:
                output.status = "degraded"
            output.timings_ms["extract"] = round((time.perf_counter() - start_time) * 1000, 1)
            span.set(output={"regulation": regulation, "entities": len(output.entities),
                             "relations": len(output.relations), "rejected": len(output.rejected)},
                     tokens_in=output.tokens_in, tokens_out=output.tokens_out)
        return output

    #==================================================================
    # 1) 문서 메타
    #==================================================================

    #------------------------------------------------------------------
    # 규정 이름 · 시행일 => LLM 이 준 날짜는 연도가 원문에 있어야 믿는다. 아니면 파일 이름에서 추정
    # -in : inp, output = 호출 수 · 토큰을 더할 곳
    # -out: regulation:dict = {"id", "name", "first_effective_date", "effective_date", "meta_source"}
    #------------------------------------------------------------------
    async def _doc_meta(self, inp:ExtractInput, output:ExtractOutput)->dict:
        title_name, title_date = parse_title_meta(inp.doc_title)
        full_text = "\n".join(section.text for section in inp.sections)
        regulation = {"name": title_name, "first_effective_date": None, "effective_date": title_date,
                      "meta_source": "title"}

        # LLM 에 줄 글 — 앞부분(제목 · 목적) + 뒷부분(부칙 · 시행일)
        head_text = full_text[:self.cfg.meta_head_chars]
        tail_text = ""
        if len(full_text) > self.cfg.meta_head_chars:
            tail_text = full_text[-self.cfg.meta_tail_chars:]
        user_content = f'[파일 이름] {inp.doc_title}\n[문서 앞부분]\n{head_text}\n[문서 뒷부분]\n{tail_text}\n\n{META_INSTRUCTION}'
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}]

        data = None
        try:
            result = await self.llm.chat(messages, max_tokens=self.cfg.meta_max_tokens, json_schema=None, thinking=False)
            output.llm_calls += 1
            output.tokens_in += result.tokens_in
            output.tokens_out += result.tokens_out
            data = extract_json(result.text)
        except PortError as e:
            print(f'[error]Extract._doc_meta=>{inp.doc_id}:{e}')
            output.degraded.append("meta_llm_failed")

        if data is not None:
            source_numbers = set(extract_numbers(full_text + " " + inp.doc_title))     # 원문에 나오는 숫자
            llm_name = str(data.get("name") or "").strip()
            if llm_name:
                regulation["name"] = llm_name
            for key in ["first_effective_date", "effective_date"]:
                date_text = str(data.get(key) or "")
                is_date = DATE_PATTERN.match(date_text) is not None
                year_in_source = is_date and (date_text[:4] in source_numbers or date_text[2:4] in source_numbers)
                if is_date and year_in_source:
                    regulation[key] = date_text
            regulation["meta_source"] = "llm"

        # 이 판의 시행일이 없으면 최초 시행일 → 그래도 없으면 'unknown'
        if not regulation["effective_date"]:
            regulation["effective_date"] = regulation["first_effective_date"] or "unknown"
        regulation["id"] = f'reg:{norm_name(regulation["name"])}@{regulation["effective_date"]}'
        return regulation

    #==================================================================
    # 2) 절 묶음
    #==================================================================

    #------------------------------------------------------------------
    # 이어진 절을 max_group_tokens 까지 묶기 (절 하나가 상한보다 크면 그 절 혼자)
    # -in : sections = ExtractSection 목록
    # -out: groups:list = [[ExtractSection, …], …]
    #------------------------------------------------------------------
    def _make_groups(self, sections:list)->list:
        groups:list = []
        current:list = []
        current_tokens = 0
        for section in sections:
            section_tokens = section.tokens if section.tokens > 0 else len(section.text) // 2   # 토큰 수가 없으면 글자 수로 어림
            would_overflow = current_tokens + section_tokens > self.cfg.max_group_tokens
            if len(current) > 0 and would_overflow:
                groups.append(current)
                current = []
                current_tokens = 0
            current.append(section)
            current_tokens += section_tokens
        if len(current) > 0:
            groups.append(current)
        return groups

    #==================================================================
    # 3) 묶음 하나 추출 · 검증
    #==================================================================

    #------------------------------------------------------------------
    # 묶음 하나 → (엔티티 dict, 관계 목록)
    # -in : inp, group = ExtractSection 목록, regulation = 이 문서 규정, output
    # -out: (entities_by_id:dict, relations:list)
    #------------------------------------------------------------------
    async def _extract_group(self, inp:ExtractInput, group:list, regulation:dict, output:ExtractOutput):
        group_text = "\n\n".join(section.text for section in group)
        user_content = (f'{describe_schema(inp.ontology)}\n\n'
                        f'[문서] {inp.doc_title} — 이 문서 규정({REG_KEY}): {regulation["name"]} '
                        f'(시행 {regulation["effective_date"]})\n[본문]\n{group_text}\n\n{EXTRACT_INSTRUCTION}')
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}]
        json_schema = None
        if self.cfg.use_json_schema:
            # [bong][2026-12-02] x3 부터 사실 한 줄 형식 — 4B(vLLM)는 이 모양을 강제한다
            node_schema = {"anyOf": [{"type": "string"},
                                     {"type": "object", "properties": {"type": {"type": "string"}, "name": {"type": "string"},
                                                                       "props": {"type": "object"}},
                                      "required": ["type", "name"]}]}
            json_schema = {"type": "object", "properties": {"facts": {"type": "array", "items": {
                "type": "object",
                "properties": {"s": node_schema, "p": {"type": "string"}, "o": node_schema,
                               "approval": {"type": "string"}, "quote": {"type": "string"}},
                "required": ["s", "p", "o", "quote"]}}},
                "required": ["facts"]}

        try:
            result = await self.llm.chat(messages, max_tokens=self.cfg.max_tokens, json_schema=json_schema, thinking=False)
        except PortError as e:
            print(f'[error]Extract._extract_group=>{inp.doc_id}:{e}')
            if "llm_failed" not in output.degraded:
                output.degraded.append("llm_failed")
            output.rejected.append({"kind": "group", "item": group[0].path, "reason": f'LLM 실패: {e}'})
            return {}, []

        output.llm_calls += 1
        output.tokens_in += result.tokens_in
        output.tokens_out += result.tokens_out

        #==============================================================
        # [bong][2026-12-02] x3 : 사실 한 줄 목록 → 잘렸어도 완성된 사실은 건져 엔티티 · 관계 모양으로 바꾼다
        #   => 예전에는 잘린 JSON 에서 extract_json 이 안쪽 엔티티 { } 하나를 돌려줘 아무 경고 없이 0개가 됐다
        #==============================================================
        facts = self._salvage_facts(result.text)
        was_truncated = result.finish_reason == "length"
        if was_truncated:
            output.rejected.append({"kind": "group", "item": group[0].path,
                                    "reason": f'출력 잘림 (건진 사실 {len(facts)}개)'})
            if "truncated" not in output.degraded:
                output.degraded.append("truncated")
        raw_data = self._facts_to_raw(facts)
        if len(facts) == 0:
            # 예전 모양({"entities", "relations"})으로 답했으면 그대로 받는다 (x2 이전 답 · 시험용 가짜 LLM)
            old_data = extract_json(result.text)
            has_old_shape = isinstance(old_data, dict) and ("entities" in old_data or "relations" in old_data)
            if has_old_shape:
                raw_data = old_data
            elif not was_truncated and old_data is None:
                output.rejected.append({"kind": "group", "item": group[0].path,
                                        "reason": f'JSON 아님({result.finish_reason})'})
                if "bad_json" not in output.degraded:
                    output.degraded.append("bad_json")
        entities_by_id, relations = self._verify_group(inp=inp, group=group, data=raw_data, regulation=regulation,
                                                       output=output)
        #==============================================================

        #==============================================================
        # [bong][2026-12-02] 표 지급기준을 따로 뽑아 더한다 (같은 id 엔티티는 앞 것을 지킨다)
        #==============================================================
        if self.cfg.table_rules:
            benefit_names:list = []                 # 본문 추출에서 찾은 급부 이름 (표의 열 제목을 이 이름으로 맞추게)
            for entity in entities_by_id.values():
                if entity.type == "Benefit":
                    benefit_names.append(entity.name)
            table_entities, table_relations = await self._extract_tables(inp=inp, group=group, regulation=regulation,
                                                                         output=output, benefit_names=benefit_names)
            for entity_id, entity in table_entities.items():
                if entity_id not in entities_by_id:
                    entities_by_id[entity_id] = entity
            relations = relations + table_relations
        #==============================================================
        return entities_by_id, relations

    #------------------------------------------------------------------
    # [bong][2026-12-02] 잘렸을 수도 있는 답에서 "facts" 배열의 완성된 객체만 꺼내기
    #   => 괄호 깊이를 세며 배열 안 최상위 { … } 가 닫힐 때마다 json.loads — 마지막 반쪽 객체는 버린다
    # -in : text = '{"facts": [{…}, {…}, {"s": {"ty'   (잘림)
    # -out: facts:list = [dict, dict]
    #------------------------------------------------------------------
    @staticmethod
    def _salvage_facts(text:str)->list:
        facts:list = []
        if not text:
            return facts
        key_position = text.find('"facts"')
        if key_position < 0:
            return facts
        array_start = text.find("[", key_position)
        if array_start < 0:
            return facts

        depth = 0                   # 배열 안에서의 { } 깊이
        in_string = False
        escaped = False
        object_start = -1
        for position in range(array_start + 1, len(text)):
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
                if depth == 0:
                    object_start = position
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0 and object_start >= 0:
                    try:
                        fact = json.loads(text[object_start:position + 1])
                        if isinstance(fact, dict):
                            facts.append(fact)
                    except json.JSONDecodeError:
                        pass
                    object_start = -1
            elif char == "]" and depth == 0:
                break               # 배열 끝
        return facts

    #------------------------------------------------------------------
    # [bong][2026-12-02] 사실 목록 → 일반 검증(_verify_group)이 받는 {"entities", "relations"} 모양
    #   => 같은 (type, name) 은 한 엔티티로 (Amount 는 값 · 단위 · 기간까지 같아야 같은 것), props 는 합친다
    # -in : facts = [{"s": {...}|"REG", "p": "관계", "o": {...}|"REG", "q": {}, "quote": "…"}, …]
    # -out: data:dict = {"entities": [...], "relations": [...]}
    #------------------------------------------------------------------
    @staticmethod
    def _facts_to_raw(facts:list)->dict:
        entities:list = []
        relations:list = []
        key_by_identity:dict = {}                   # (type, name, 금액 표시) → key

        def entity_key(node)->str:
            # 이 문서 규정
            if isinstance(node, str):
                if node.strip() == REG_KEY:
                    return REG_KEY
                return ""
            if not isinstance(node, dict):
                return ""
            type_name = str(node.get("type") or "")
            name = str(node.get("name") or "").strip()
            props = node.get("props") or {}
            if not isinstance(props, dict):
                props = {}
            if type_name == "Regulation" and name in ["", REG_KEY]:
                return REG_KEY
            amount_mark = ""
            if type_name == "Amount":
                amount_mark = f'{props.get("value")}|{props.get("unit")}|{props.get("period")}|{props.get("basis")}'
            identity = (type_name, name, amount_mark)
            if identity in key_by_identity:
                existing = entities[int(key_by_identity[identity][1:])]
                for prop_name, prop_value in props.items():
                    if prop_name not in existing["props"]:
                        existing["props"][prop_name] = prop_value
                return key_by_identity[identity]
            new_key = f'f{len(entities)}'
            key_by_identity[identity] = new_key
            new_props = dict(props)
            if type_name == "Condition" and "text" not in new_props:
                new_props["text"] = name             # 조건 문장은 name 에 받는다 (스키마 필수 속성 text)
            entities.append({"key": new_key, "type": type_name, "name": name, "props": new_props})
            return new_key

        for fact in facts:
            if not isinstance(fact, dict):
                continue
            subject_key = entity_key(fact.get("s"))
            object_key = entity_key(fact.get("o"))
            if subject_key == "" or object_key == "":
                continue
            # 인용문 · 한정자 — q 칸에 글이 오면 인용문으로 본다 (x3 첫 판에서 27B 가 quote 대신 q 에 적음)
            quote = str(fact.get("quote") or "")
            qualifier:dict = {}
            raw_qualifier = fact.get("q")
            if isinstance(raw_qualifier, str) and quote == "":
                quote = raw_qualifier
            elif isinstance(raw_qualifier, dict):
                qualifier = raw_qualifier
            if fact.get("approval"):
                qualifier = {"type": str(fact["approval"])}
            relations.append({"s": subject_key, "p": fact.get("p"), "o": object_key, "q": qualifier, "quote": quote})
        return {"entities": entities, "relations": relations}

    #==================================================================
    # [bong][2026-12-02] 3-1) 표 지급기준
    #==================================================================

    #------------------------------------------------------------------
    # 묶음 글에서 마크다운 표 찾기 => '|' 로 시작하는 줄이 이어진 덩어리 하나 = 표 하나
    # -in : group = ExtractSection 목록
    # -out: tables:list = [{"header": ["| 구 분 | …|", "|---|…"], "rows": ["| 경 사 | 본인 결혼 | 5 | …", …]}]
    #------------------------------------------------------------------
    @staticmethod
    def _find_tables(group:list)->list:
        tables:list = []
        for section in group:
            current_lines:list = []
            recent_text:list = []                                # [bong][2026-12-02] 표 바로 위 글 줄들 (단위 줄 찾기)
            unit_note = ""
            for line in section.text.split("\n") + [""]:        # 끝에 빈 줄을 더해 마지막 표도 닫히게
                stripped = line.strip()
                if stripped.startswith("|"):
                    if len(current_lines) == 0:
                        # 표가 시작될 때 위 3줄 안의 '단위' 줄을 기억한다 — "(단위 : 미 달러화)"
                        #   => 이 줄이 빠지면 27B 가 달러 금액을 원으로 짐작해 1,000 을 곱했다 (출장여비 별표2)
                        unit_note = ""
                        for recent_line in recent_text[-3:]:
                            if "단위" in recent_line:
                                unit_note = recent_line
                    current_lines.append(stripped)
                    continue
                if stripped:
                    recent_text.append(stripped)
                if len(current_lines) >= 3:                     # 머리글 + 구분줄 + 행 1개 이상
                    is_divider = set(current_lines[1].replace("|", "").strip()) <= set("-: ")
                    if is_divider:
                        tables.append({"header": current_lines[:2], "rows": current_lines[2:], "unit": unit_note})
                    else:
                        tables.append({"header": current_lines[:1], "rows": current_lines[1:], "unit": unit_note})
                current_lines = []
        return tables

    #------------------------------------------------------------------
    # 묶음의 표들 → (엔티티 dict, 관계 목록) => 표를 행 table_rows_per_call 개씩 잘라 LLM 에 보내고 합친다
    # -in : inp, group, regulation, output
    # -out: (entities_by_id:dict, relations:list)
    #------------------------------------------------------------------
    async def _extract_tables(self, inp:ExtractInput, group:list, regulation:dict, output:ExtractOutput,
                              benefit_names:list|None=None):       # 본문에서 찾은 급부 이름 (없으면 빈 목록)
        # 1) 표 조각 만들기 (머리글은 조각마다 붙인다 — 열 이름을 알아야 급부를 안다)
        #   [bong][2026-12-02] 모델에게는 앞쪽 빈 칸을 위 행 값으로 채운 행(병합 셀 풀기)을 보내고, 인용문은 원문 행을 쓴다
        #   => 8행씩 자르니 뒤 조각에 구분 칸("임원" · "부장")이 빈 행만 남아 27B 가 "지급기준 표가 아님" 으로 답했다
        #      (출장여비 지급기준 24 → 7)
        pieces:list = []
        for table in self._find_tables(group):
            rows = table["rows"]
            filled_rows = self._fill_down(rows)
            for start in range(0, len(rows), self.cfg.table_rows_per_call):
                end = start + self.cfg.table_rows_per_call
                unit_line:list = []
                if table.get("unit"):
                    unit_line = [f'[단위] {table["unit"]}']
                pieces.append({"prompt": "\n".join(unit_line + table["header"] + filled_rows[start:end]),
                               "orig": rows[start:end], "filled": filled_rows[start:end]})
        if len(pieces) == 0:
            return {}, []

        # 2) 조각마다 LLM (동시에)
        tasks:list = []
        for piece in pieces:
            tasks.append(self._extract_table_piece(inp=inp, group=group, piece=piece, regulation=regulation,
                                                   output=output, benefit_names=benefit_names or []))
        piece_results = await asyncio.gather(*tasks)

        # 3) 합치기
        entities_by_id:dict = {}
        relations:list = []
        for piece_entities, piece_relations in piece_results:
            for entity_id, entity in piece_entities.items():
                if entity_id not in entities_by_id:
                    entities_by_id[entity_id] = entity
            relations.extend(piece_relations)
        return entities_by_id, relations

    #------------------------------------------------------------------
    # [bong][2026-12-02] 병합 셀 풀기 => 행의 앞쪽 빈 칸을 바로 위 행의 같은 칸 값으로 채운다 (첫 값 있는 칸 앞까지만)
    # -in : rows = ["| 임원 | 가 | 300 |", "|  | 나 | 250 |"]
    # -out: filled:list = ["| 임원 | 가 | 300 |", "| 임원 | 나 | 250 |"]
    #------------------------------------------------------------------
    @staticmethod
    def _fill_down(rows:list)->list:
        filled:list = []
        previous_cells:list = []
        for row in rows:
            cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
            for cell_no in range(len(cells)):
                if cells[cell_no] != "":
                    break                                   # 앞쪽 빈 칸만 채운다
                if cell_no < len(previous_cells) and previous_cells[cell_no] != "":
                    cells[cell_no] = previous_cells[cell_no]
            previous_cells = cells
            filled.append("| " + " | ".join(cells) + " |")
        return filled

    #------------------------------------------------------------------
    # 표 조각 하나 → (엔티티 dict, 관계 목록) => LLM 행 목록을 엔티티 · 관계 JSON 으로 바꿔 일반 검증(_verify_group)에 넣는다
    # -in : inp, group, piece = 표 조각 글 (머리글 + 행), regulation, output
    # -out: (entities_by_id:dict, relations:list)
    #------------------------------------------------------------------
    async def _extract_table_piece(self, inp:ExtractInput, group:list, piece:dict, regulation:dict, output:ExtractOutput,
                                   benefit_names:list):     # [bong][2026-12-02] piece = {"prompt", "orig", "filled"}
        section_path = " > ".join(group[0].path)
        benefit_text = "없음"
        if len(benefit_names) > 0:
            benefit_text = ", ".join(benefit_names)
        user_content = (f'[문서] {inp.doc_title} — 규정: {regulation["name"]} (시행 {regulation["effective_date"]})\n'
                        f'[이 규정의 급부] {benefit_text}\n'
                        f'[위치] {section_path}\n[표]\n{piece["prompt"]}\n\n{TABLE_INSTRUCTION}')
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}]
        try:
            # [bong][2026-12-02] 4B(vLLM)는 표 행 모양도 강제한다 (27B 는 None — MTP 서버가 못 받음)
            table_schema = None
            if self.cfg.use_json_schema:
                item_schema = {"type": "object", "properties": {"benefit": {"type": "string"}, "category": {"type": "string"},
                                                                "value": {"type": "number"}, "unit": {"type": "string"},
                                                                "period": {"type": "string"}, "kind": {"type": "string"},
                                                                "basis": {"type": "string"}},
                               "required": ["benefit", "value", "unit"]}
                rule_schema = {"type": "object", "properties": {"row": {"type": "string"}, "event": {"type": "string"},
                                                                "subject": {"type": "string"}, "group": {"type": "string"},
                                                                "summary": {"type": "string"},
                                                                "items": {"type": "array", "items": item_schema},
                                                                "conditions": {"type": "array", "items": {"type": "string"}}},
                               "required": ["row", "event", "summary", "items"]}
                table_schema = {"type": "object", "properties": {"rules": {"type": "array", "items": rule_schema}},
                                "required": ["rules"]}
            result = await self.llm.chat(messages, max_tokens=self.cfg.table_max_tokens, json_schema=table_schema, thinking=False)
        except PortError as e:
            print(f'[error]Extract._extract_table_piece=>{inp.doc_id}:{e}')
            if "llm_failed" not in output.degraded:
                output.degraded.append("llm_failed")
            return {}, []
        output.llm_calls += 1
        output.tokens_in += result.tokens_in
        output.tokens_out += result.tokens_out

        data = extract_json(result.text)
        if not isinstance(data, dict):
            output.rejected.append({"kind": "table", "item": piece["prompt"][:80], "reason": f'JSON 아님({result.finish_reason})'})
            return {}, []
        raw_data = self._rules_to_raw(rules=data.get("rules") or [], orig_rows=piece["orig"], filled_rows=piece["filled"])
        return self._verify_group(inp=inp, group=group, data=raw_data, regulation=regulation, output=output,
                                  max_quote_chars=self.cfg.max_row_quote_chars)

    #------------------------------------------------------------------
    # 표 행 목록 → 일반 추출과 같은 모양의 {"entities", "relations"} (quote 는 행 원문)
    #   행 하나 = BenefitRule 1 + Event 1 + 급부 값마다 Benefit · Amount + (대상 EligibleGroup) + (비고 Condition)
    # -in : rules = [{"row", "event", "subject", "group", "summary", "items": [...], "conditions": [...]}, …]
    # -out: data:dict = {"entities": [...], "relations": [...]}
    #------------------------------------------------------------------
    @staticmethod
    def _rules_to_raw(rules:list, orig_rows:list|None=None, filled_rows:list|None=None)->dict:
        # [bong][2026-12-02] orig_rows = 표 조각의 원문 행 (인용문용), filled_rows = 같은 행을 병합 셀 풀어 채운 것 (모델이 본 것)
        entities:list = []
        relations:list = []
        benefit_keys:dict = {}                  # 급부 이름 → key (행 사이에서 같은 급부는 하나로)

        for rule_no, rule in enumerate(rules):
            if not isinstance(rule, dict):
                continue
            row_text = str(rule.get("row") or "").strip()
            event_name = str(rule.get("event") or "").strip()
            summary = str(rule.get("summary") or "").strip()
            #==============================================================
            # [bong][2026-12-02] 행 인용문을 실제 표 행으로 고르기
            #   => 4B 가 row 자리에 표 머리글 전체를 복사해 37행이 "원문에 없음" 으로 버려졌다 (경조사)
            #   => 모델이 준 row 가 표의 한 줄이 아니면, 사유 글이 들어 있는 행(머리글 · 구분줄 제외)을 쓴다
            #==============================================================
            if orig_rows:
                if filled_rows is None:
                    filled_rows = orig_rows
                normalized_row = normalize_for_match(row_text)
                picked = None
                # 1) 모델이 준 행이 원문 행 또는 채운 행과 같으면 → 같은 자리의 원문 행
                for row_no in range(len(orig_rows)):
                    same_as_orig = normalized_row == normalize_for_match(orig_rows[row_no])
                    same_as_filled = normalized_row == normalize_for_match(filled_rows[row_no])
                    if same_as_orig or same_as_filled:
                        picked = orig_rows[row_no].strip()
                        break
                # 2) 아니면 사유 글이 들어 있는 행 (채운 행에서 찾고 원문 행을 쓴다)
                if picked is None and event_name:
                    for row_no in range(len(orig_rows)):
                        if normalize_for_match(event_name) in normalize_for_match(filled_rows[row_no]):
                            picked = orig_rows[row_no].strip()
                            break
                if picked is not None:
                    row_text = picked
            if row_text == "" or summary == "":
                continue
            rule_key = f'r{rule_no}'
            entities.append({"key": rule_key, "type": "BenefitRule", "name": summary, "props": {"summary": summary}})

            # 사유
            if event_name:
                event_props:dict = {}
                if rule.get("subject"):
                    event_props["subject"] = str(rule["subject"])
                entities.append({"key": f'{rule_key}e', "type": "Event", "name": event_name, "props": event_props})
                relations.append({"s": rule_key, "p": "TRIGGERED_BY", "o": f'{rule_key}e', "quote": row_text})

            # 대상 (행마다 다를 때만)
            if rule.get("group"):
                entities.append({"key": f'{rule_key}g', "type": "EligibleGroup", "name": str(rule["group"]), "props": {}})
                relations.append({"s": rule_key, "p": "APPLIES_TO", "o": f'{rule_key}g', "quote": row_text})

            # 급부 값
            for item_no, item in enumerate(rule.get("items") or []):
                if not isinstance(item, dict) or not item.get("benefit"):
                    continue
                benefit_name = str(item["benefit"]).strip()
                if benefit_name not in benefit_keys:
                    benefit_key = f'b{len(benefit_keys)}'
                    benefit_keys[benefit_name] = benefit_key
                    benefit_props:dict = {}
                    if item.get("category"):
                        benefit_props["category"] = item["category"]
                    entities.append({"key": benefit_key, "type": "Benefit", "name": benefit_name, "props": benefit_props})
                    relations.append({"s": REG_KEY, "p": "PROVIDES", "o": benefit_key, "quote": row_text})
                benefit_key = benefit_keys[benefit_name]
                relations.append({"s": benefit_key, "p": "HAS_RULE", "o": rule_key, "quote": row_text})

                amount_key = f'{rule_key}a{item_no}'
                amount_props:dict = {}
                for prop_name in ["value", "unit", "period", "kind", "basis"]:
                    if item.get(prop_name) not in [None, ""]:
                        amount_props[prop_name] = item[prop_name]
                entities.append({"key": amount_key, "type": "Amount", "name": "", "props": amount_props})
                relations.append({"s": rule_key, "p": "HAS_AMOUNT", "o": amount_key, "quote": row_text})

            # 비고 · 기타 칸
            for condition_no, condition_text in enumerate(rule.get("conditions") or []):
                condition_text = str(condition_text).strip()
                if condition_text == "":
                    continue
                condition_key = f'{rule_key}c{condition_no}'
                entities.append({"key": condition_key, "type": "Condition", "name": condition_text,
                                 "props": {"text": condition_text, "kind": "eligibility"}})
                relations.append({"s": rule_key, "p": "HAS_CONDITION", "o": condition_key, "quote": row_text})
        return {"entities": entities, "relations": relations}

    #------------------------------------------------------------------
    # 묶음 검증 => 엔티티 먼저(스키마 · 속성), 그다음 관계(관계 이름 · 타입 · quote · 금액)
    # -in : inp, group, data = LLM JSON, regulation, output (rejected 를 더함)
    # -out: (entities_by_id:dict = {id: KgEntity}, relations:list = [KgRelation])
    #------------------------------------------------------------------
    def _verify_group(self, inp:ExtractInput, group:list, data:dict, regulation:dict, output:ExtractOutput,
                      max_quote_chars:int|None=None):      # [bong][2026-12-02] 표 행 인용은 더 길게 허용
        classes = inp.ontology["classes"]
        alias_lookup = build_alias_lookup(inp.ontology.get("aliases") or {})

        # 1) 엔티티 — key → KgEntity
        entity_by_key:dict = {}
        for raw_entity in data.get("entities") or []:
            entity = self._make_entity(raw_entity=raw_entity, classes=classes, alias_lookup=alias_lookup,
                                       inp=inp, regulation=regulation, output=output)
            if entity is not None:
                entity_by_key[str(raw_entity.get("key"))] = entity

        # 이 문서 규정 (REG)
        regulation_entity = KgEntity(id=regulation["id"], type="Regulation", name=regulation["name"], doc_ids=[inp.doc_id])
        entity_by_key[REG_KEY] = regulation_entity

        # 2) 관계
        group_source = normalize_for_match("\n".join(section.text for section in group))   # quote 대조용 원문
        relations:list = []
        used_keys:set = {REG_KEY}
        for raw_relation in data.get("relations") or []:
            relation = self._make_relation(raw_relation=raw_relation, entity_by_key=entity_by_key, group=group,
                                           group_source=group_source, inp=inp, output=output,
                                           max_quote_chars=max_quote_chars)
            if relation is not None:
                relations.append(relation)
                used_keys.add(str(raw_relation.get("s")))
                used_keys.add(str(raw_relation.get("o")))

        # 3) 관계에 한 번도 안 쓰인 엔티티는 버린다 (근거 없는 노드를 남기지 않으려고)
        entities_by_id:dict = {}
        for key, entity in entity_by_key.items():
            if key not in used_keys:
                output.rejected.append({"kind": "entity", "item": entity.id, "reason": "관계 없음"})
                continue
            entities_by_id[entity.id] = entity
        return entities_by_id, relations

    #------------------------------------------------------------------
    # 엔티티 하나 만들기 => 클래스 · 속성(enum · 날짜 · 숫자) 검사 → id 만들기 → 별칭 사전
    # -in : raw_entity = LLM 이 준 dict, classes = 스키마 클래스, alias_lookup, inp, regulation, output
    # -out: KgEntity 또는 None (버림)
    #------------------------------------------------------------------
    def _make_entity(self, raw_entity, classes:dict, alias_lookup:dict, inp:ExtractInput, regulation:dict,
                     output:ExtractOutput):
        if not isinstance(raw_entity, dict):
            return None
        type_name = str(raw_entity.get("type") or "")
        name = str(raw_entity.get("name") or "").strip()

        # 1) 클래스가 스키마에 있는지
        if type_name not in classes:
            output.rejected.append({"kind": "entity", "item": raw_entity, "reason": f'스키마에 없는 클래스:{type_name}'})
            return None
        class_def = classes[type_name]

        # 2) 속성 — 스키마에 있는 것만, enum · 날짜 · 숫자 형식 확인 (틀린 속성만 빼고 엔티티는 살린다)
        props = self._clean_props(raw_props=raw_entity.get("props") or {}, class_def=class_def)
        if type_name == "BenefitRule":
            # 지급기준은 이 판의 기간을 물려받는다 (valid_to 는 버전 연결 때 조립기가 채움)
            props["valid_from"] = regulation["effective_date"]
            props["reg_id"] = regulation["id"]
            if not props.get("summary"):
                props["summary"] = name
            if name == "":
                name = props["summary"]
        if type_name == "Condition" and name == "":
            name = str(props.get("text") or "")

        # 3) 필수 속성 확인 (Amount 는 value · unit 이 없으면 id 를 못 만든다)
        missing:list = []
        for prop_name, prop_def in (class_def.get("properties") or {}).items():
            is_required = prop_def.get("required", False)
            if is_required and prop_name not in props and prop_name != "name":
                missing.append(prop_name)
        if type_name == "Amount" and len(missing) > 0:
            output.rejected.append({"kind": "entity", "item": raw_entity, "reason": f'필수 속성 없음:{missing}'})
            return None

        # 4) id
        prefix = class_def.get("prefix", type_name.lower())
        entity_id = make_entity_id(type_name=type_name, name=name, props=props, prefix=prefix,
                                   doc_id=inp.doc_id, reg_id=regulation["id"])
        if entity_id == "":
            output.rejected.append({"kind": "entity", "item": raw_entity, "reason": "id 를 만들 수 없음(이름 없음)"})
            return None

        # 5) 별칭 사전 — 문서를 넘어 공유되는 클래스만 (규칙 · 조건 · 조항 · 금액은 문서 · 값에 묶임)
        aliases:list = []
        for alias_name in raw_entity.get("aliases") or []:
            aliases.append(str(alias_name))
        canonical_id = alias_lookup.get((prefix, norm_name(name)))
        if canonical_id and canonical_id != entity_id:
            aliases.append(name)
            entity_id = canonical_id
            name = canonical_id.split(":", 1)[1]
        if name not in aliases and type_name not in ["BenefitRule", "Condition", "Amount"]:
            aliases.append(name)

        if type_name == "Amount" and name == "":
            name = entity_id.split(":", 1)[1]
        return KgEntity(id=entity_id, type=type_name, name=name, props=props, aliases=aliases, doc_ids=[inp.doc_id])

    #------------------------------------------------------------------
    # 속성 정리 => 스키마에 없는 키 · 형식이 틀린 값은 뺀다
    # -in : raw_props = {"value": "500000", "unit": "KRW", "foo": 1}, class_def = 스키마 클래스 정의
    # -out: props:dict = {"value": 500000.0, "unit": "KRW"}
    #------------------------------------------------------------------
    @staticmethod
    def _clean_props(raw_props, class_def:dict)->dict:
        props:dict = {}
        if not isinstance(raw_props, dict):
            return props
        prop_defs = class_def.get("properties") or {}
        for prop_name, raw_value in raw_props.items():
            if prop_name not in prop_defs or raw_value is None or raw_value == "":
                continue
            prop_type = prop_defs[prop_name].get("type")
            #-------------------------------------------------------------------
            if prop_type == "enum":
                if raw_value in prop_defs[prop_name].get("values", []):
                    props[prop_name] = raw_value
            #-------------------------------------------------------------------
            elif prop_type == "date":
                if DATE_PATTERN.match(str(raw_value)):
                    props[prop_name] = str(raw_value)
            #-------------------------------------------------------------------
            elif prop_type in ["number", "int"]:
                try:
                    number = float(str(raw_value).replace(",", ""))
                except ValueError:
                    continue
                if prop_type == "int":
                    props[prop_name] = int(number)
                else:
                    props[prop_name] = number
            #-------------------------------------------------------------------
            elif prop_type == "bool":
                props[prop_name] = bool(raw_value)
            #-------------------------------------------------------------------
            elif prop_type == "list":
                if isinstance(raw_value, list):
                    props[prop_name] = [str(item) for item in raw_value]
            #-------------------------------------------------------------------
            else:
                props[prop_name] = str(raw_value)
        return props

    #------------------------------------------------------------------
    # 관계 하나 만들기 => 관계 이름 · 양 끝 엔티티 · from/to 타입 · quote · 금액 검사
    # -in : raw_relation = LLM dict, entity_by_key, group, group_source = 정리한 원문, inp, output
    # -out: KgRelation 또는 None (버림)
    #------------------------------------------------------------------
    def _make_relation(self, raw_relation, entity_by_key:dict, group:list, group_source:str, inp:ExtractInput,
                       output:ExtractOutput, max_quote_chars:int|None=None):   # [bong][2026-12-02] 없으면 cfg 값
        if not isinstance(raw_relation, dict):
            return None
        relations_def = inp.ontology["relations"]
        predicate = str(raw_relation.get("p") or "")
        subject_key = str(raw_relation.get("s"))
        object_key = str(raw_relation.get("o"))
        quote = str(raw_relation.get("quote") or "").strip()

        # 1) 관계 이름
        if predicate not in relations_def:
            output.rejected.append({"kind": "relation", "item": raw_relation, "reason": f'스키마에 없는 관계:{predicate}'})
            return None
        # 2) 양 끝 엔티티가 있는지 (버린 엔티티를 가리키면 함께 버린다)
        subject = entity_by_key.get(subject_key)
        target = entity_by_key.get(object_key)
        if subject is None or target is None:
            output.rejected.append({"kind": "relation", "item": raw_relation, "reason": "양 끝 엔티티 없음"})
            return None
        # 3) from / to 타입
        relation_def = relations_def[predicate]
        from_types = relation_def["from"] if isinstance(relation_def["from"], list) else [relation_def["from"]]
        to_types = relation_def["to"] if isinstance(relation_def["to"], list) else [relation_def["to"]]
        if subject.type not in from_types or target.type not in to_types:
            output.rejected.append({"kind": "relation", "item": raw_relation,
                                    "reason": f'타입 어긋남:{subject.type}-{predicate}->{target.type}'})
            return None
        # 4) quote 원문 대조
        normalized_quote = normalize_for_match(quote)
        quote_limit = self.cfg.max_quote_chars
        if max_quote_chars is not None:
            quote_limit = max_quote_chars
        is_too_long = len(quote) > quote_limit
        if normalized_quote == "" or is_too_long or normalized_quote not in group_source:
            output.rejected.append({"kind": "relation", "item": raw_relation, "reason": "quote 가 원문에 없음"})
            return None
        # 5) 금액 — 값이 quote 의 숫자와 맞는지 ('50만원' = 500000)
        if target.type == "Amount":
            value = target.props.get("value")
            if value is None or float(value) not in quote_values(quote):
                output.rejected.append({"kind": "relation", "item": raw_relation, "reason": f'금액 {value} 가 quote 에 없음'})
                return None
        # 6) 한정자 — APPROVED_BY 의 type 만
        qualifier:dict = {}
        raw_qualifier = raw_relation.get("q") or {}
        if predicate == "APPROVED_BY" and isinstance(raw_qualifier, dict):
            approval_type = raw_qualifier.get("type")
            if approval_type in ["전결", "합의", "사전승인", "결정", "허가"]:
                qualifier["type"] = approval_type

        chunk_id, section_id = self._find_chunk(group=group, normalized_quote=normalized_quote)
        return KgRelation(s=subject.id, p=predicate, o=target.id, q=qualifier, doc_id=inp.doc_id,
                          chunk_id=chunk_id, section_id=section_id, quote=quote, source="llm")

    #------------------------------------------------------------------
    # quote 가 들어 있는 청크 찾기 => 없으면(청크 경계에 걸침) 그 묶음 첫 절의 첫 청크
    # -in : group, normalized_quote
    # -out: (chunk_id:str, section_id:int|None)
    #------------------------------------------------------------------
    @staticmethod
    def _find_chunk(group:list, normalized_quote:str):
        for section in group:
            for chunk in section.chunks:
                if normalized_quote in normalize_for_match(chunk.get("text", "")):
                    return chunk.get("chunk_id", ""), section.section_id
        for section in group:
            if len(section.chunks) > 0:
                return section.chunks[0].get("chunk_id", ""), section.section_id
        return "", group[0].section_id

    #==================================================================
    # 4) 묶음 결과 합치기
    #==================================================================

    #------------------------------------------------------------------
    # 묶음 결과 합치기 => 같은 id 엔티티는 별칭 · 속성을 합치고, 같은 (s, p, o) 관계는 처음 것만 남긴다
    # -in : group_results = [(entities_by_id, relations), …], regulation, inp, output (entities · relations 를 채움)
    #------------------------------------------------------------------
    @staticmethod
    def _merge_results(group_results:list, regulation:dict, inp:ExtractInput, output:ExtractOutput):
        merged_entities:dict = {}
        seen_triples:set = set()
        merged_relations:list = []

        for entities_by_id, relations in group_results:
            for entity_id, entity in entities_by_id.items():
                if entity_id not in merged_entities:
                    merged_entities[entity_id] = entity
                    continue
                existing = merged_entities[entity_id]
                for alias_name in entity.aliases:
                    if alias_name not in existing.aliases:
                        existing.aliases.append(alias_name)
                for prop_name, prop_value in entity.props.items():
                    if prop_name not in existing.props:          # 처음 나온 값을 지킨다
                        existing.props[prop_name] = prop_value
            for relation in relations:
                triple = (relation.s, relation.p, relation.o)
                if triple in seen_triples:
                    continue
                seen_triples.add(triple)
                merged_relations.append(relation)

        #==============================================================
        # [bong][2026-12-02] 한 문서 안의 짧은 급부 이름 합치기 — '휴가' 가 '경조휴가' 의 끝과 같고 후보가 하나뿐이면 합친다
        #   => 본문 문장("휴 가: 휴가원 1부")에서 만든 '휴가' 와 표에서 만든 '경조휴가' 가 같은 급부인데 둘로 갈렸다
        #   => 후보가 둘 이상(연차휴가 · 경조휴가)이면 어느 쪽인지 모르므로 그대로 둔다
        #==============================================================
        Extract._merge_short_benefits(merged_entities=merged_entities, merged_relations=merged_relations)

        # 이 문서 규정 엔티티의 속성 (묶음마다 만든 것은 속성이 비어 있다)
        if regulation["id"] in merged_entities:
            regulation_entity = merged_entities[regulation["id"]]
        else:
            regulation_entity = KgEntity(id=regulation["id"], type="Regulation", name=regulation["name"],
                                         doc_ids=[inp.doc_id])
            merged_entities[regulation["id"]] = regulation_entity
        regulation_entity.props.update({"effective_date": regulation["effective_date"], "doc_id": inp.doc_id,
                                        "doc_path": inp.doc_path})
        if regulation.get("first_effective_date"):
            regulation_entity.props["first_effective_date"] = regulation["first_effective_date"]
        if regulation["name"] not in regulation_entity.aliases:
            regulation_entity.aliases.append(regulation["name"])

        output.entities = list(merged_entities.values())
        output.relations = merged_relations

    #------------------------------------------------------------------
    # [bong][2026-12-02] 짧은 급부 이름을 긴 이름으로 합치기 (한 문서 안에서만)
    # -in : merged_entities = {id: KgEntity} (고침), merged_relations = [KgRelation] (고침 — s · o 를 바꾸고 겹치면 뺌)
    #------------------------------------------------------------------
    @staticmethod
    def _merge_short_benefits(merged_entities:dict, merged_relations:list):
        # 1) 합칠 쌍 찾기 : 짧은 이름 → 긴 이름 엔티티 id
        benefits:list = []
        for entity in merged_entities.values():
            if entity.type == "Benefit":
                benefits.append(entity)
        rename:dict = {}
        for short in benefits:
            candidates:list = []
            for long in benefits:
                is_longer_suffix = len(long.name) > len(short.name) and long.name.endswith(short.name)
                if is_longer_suffix:
                    candidates.append(long)
            if len(candidates) == 1:
                rename[short.id] = candidates[0].id
        if len(rename) == 0:
            return

        # 2) 별칭 옮기고 짧은 엔티티 지우기
        for short_id, long_id in rename.items():
            long_entity = merged_entities[long_id]
            for alias_name in merged_entities[short_id].aliases:
                if alias_name not in long_entity.aliases:
                    long_entity.aliases.append(alias_name)
            del merged_entities[short_id]

        # 3) 관계의 끝 바꾸기 (바꾼 뒤 같은 s · p · o 가 되면 하나만)
        seen_triples:set = set()
        kept_relations:list = []
        for relation in merged_relations:
            relation.s = rename.get(relation.s, relation.s)
            relation.o = rename.get(relation.o, relation.o)
            triple = (relation.s, relation.p, relation.o)
            if triple in seen_triples:
                continue
            seen_triples.add(triple)
            kept_relations.append(relation)
        merged_relations[:] = kept_relations

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:ExtractInput)->ExtractOutput:
        return asyncio.run(self.run(inp))
