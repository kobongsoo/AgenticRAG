#----------------------------------------------------------------------
# GraphExpand 블록 (온톨로지통합 설계서 6장) — 질문 · 검색 근거 → 그래프 사실 + 더할 출처 청크
# - 흐름
#   1) 기준일 풀기 (규칙) : '2024년' · '2025년 5월' · '작년' · '올해' → as_of, '바뀌었' · '예전' · '개정' → want_history
#   2) 입구 엔티티 (6.2)  : ① 질문 글에 이름 · 별칭이 나오는 엔티티 ② 검색 근거 청크에서 추출된 관계의 엔티티
#   3) 지급기준 모으기     : 입구가 급부면 HAS_RULE, 사유면 TRIGGERED_BY(역), 대상 · 결재자 · 서류면 그 반대쪽 1홉
#                           열거 낱말('모두' · '전부' · '어떤')이 있으면 입구에서 닿는 기준을 모두 (enum 틀)
#   4) 주변 화살표          : 금액 · 한도 · 조건 · 제외 · 승인 · 대상 · 근거 조항 · 상충
#   5) 판 상태 (version)   : 기준일에 유효(current) · 대체됨(superseded) · 아직 아님(future)
#                           want_history 가 아니면 current 만 (current 가 없을 때만 다른 판을 남김)
#   6) 사실 글 · 출처 청크 : 규정(시행일 · 상태) + 지급기준 요약 + 금액 · 조건 · 승인 … / 사실의 근거 청크 중 검색 근거에 없는 것
# - 필요한 포트 : GraphStore (필수). LLM 은 쓰지 않는다 (설계서 1.2 — 그래프 조회는 정해진 틀로만)
# - 블록은 "무엇이 필요한지" 까지만 — 청크 글 읽기 · Evidence 번호 매기기 · 토큰 상한은 조립기(pipeline)가 한다
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = GraphExpand(store=mongo_graph_store, cfg=GraphExpandConfig())
# output = await block.run(GraphExpandInput(question="배우자 출산하면 휴가 며칠?", qtype="single",
#                                           chunk_ids=["d_…:1"], today="2026-12-02"))
# output.facts          # [GraphFact(text="경조사지원규정(2012-01-01 시행 · 현행) 자녀 출산(배우자) → 경조휴가 10일 …"), …]
# output.extra_chunks   # [{"doc_id": "d_…", "chunk_id": "d_…:6"}]  — 근거로 더할 출처 청크
#--------------------------------------------------------------------------------
import re
import time
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import Contract, GraphFact
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER

__all__ = ["GraphExpandConfig", "GraphExpandInput", "GraphExpandOutput", "GraphExpand", "resolve_as_of",
           "format_amount", "graph_gate"]

BLOCK_VERSION = "0.1.0"

# 질문 글에서 찾을 입구 타입 (설계서 6.2-①)
ENTRY_TYPES = ["Event", "Role", "EligibleGroup", "Benefit", "Document", "Regulation"]
# 지급기준 주변에서 따라갈 화살표 (밖으로)
RULE_OUT_PREDICATES = ["HAS_AMOUNT", "HAS_LIMIT", "HAS_CONDITION", "EXCLUDES", "APPROVED_BY", "TRIGGERED_BY",
                       "APPLIES_TO", "DEFINED_IN"]
# 급부 자체에 붙은 화살표 (서류 · 제출처 · 주관 · 한도 · 조건)
BENEFIT_OUT_PREDICATES = ["HAS_LIMIT", "HAS_CONDITION", "EXCLUDES", "REQUIRES_DOCUMENT", "APPROVED_BY", "SUBMIT_TO",
                          "MANAGED_BY"]
ENUM_WORDS = ["모두", "전부", "다 알려", "어떤 것", "어떤것", "목록", "종류", "뭐뭐", "무엇무엇"]     # 열거 신호 (설계서 6.3)
HISTORY_WORDS = ["바뀌", "바뀐", "예전", "이전", "개정", "변경", "달라졌", "달라진", "옛날"]         # 판 비교 신호 (6.1)

# 금액 표시
UNIT_SUFFIX = {"KRW": "원", "USD": "달러", "day": "일", "percent": "%", "km": "km", "count": "회"}
PERIOD_PREFIX = {"per_day": "1일당 ", "per_night": "1박당 ", "per_month": "월 ", "per_year": "연 ", "per_case": "건당 ",
                 "total": "총 ", "once": "", "na": ""}
STATUS_LABEL = {"current": "현행", "superseded": "대체된 이전 판", "future": "기준일 이후 시행", "unknown": "시행일 미상"}


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class GraphExpandConfig:
    link_limit:int = 10                 # 질문 글에서 찾을 입구 엔티티 수 (설계서 6.6 link_limit)
    max_facts:int = 30                  # 사실 상한
    max_sections:int = 4                # 그래프로 새로 더할 출처 청크 수
    enum_limit:int = 30                 # 열거 틀에서 모을 지급기준 수
    time_filter:bool = True             # 기준일로 판 거르기 (ablation 용)
    conflict_edges:bool = True          # 상충 관계 쓰기 (ablation 용)


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class GraphExpandInput(Contract):
    schema_: Literal["arag.graph_expand_in/0"] = Field("arag.graph_expand_in/0", alias="schema")
    question: str
    qtype: str | None = None                # J1 유형 (single · multi_doc · calc · procedure …)
    chunk_ids: list[str] = []               # 검색 근거(Analyze 출력)의 청크 id 들
    today: str = ""                         # 'YYYY-MM-DD' — 비우면 오늘


class GraphExpandOutput(Contract):
    schema_: Literal["arag.graph_expand_out/0"] = Field("arag.graph_expand_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    error: str | None = None
    degraded: list[str] = []
    facts: list[GraphFact] = []
    extra_chunks: list[dict] = []           # [{"doc_id", "chunk_id"}] — 근거로 더할 출처 청크 (검색 근거에 없는 것)
    as_of: str = ""
    want_history: bool = False
    template: str = "rule"                  # rule | enum
    entry_ids: list[str] = []               # 입구 엔티티 (질문 글 · 근거 청크)
    signals: dict = {}                      # {"docs": 규정 수, "versions": 이전 판 사실 수, "conflicts": 상충 수}
    timings_ms: dict = {}


#----------------------------------------------------------------------
# 기준일 풀기 (설계서 6.1) — 평가셋의 as_of 는 채점용이라 쓰지 않고 질문 글만 본다
# -in : question = '2024년에 동호회 지원금 얼마였어?', today = '2026-12-02'
# -out: (as_of:str, want_history:bool) = ('2024-12-31', False)
#----------------------------------------------------------------------
def resolve_as_of(question:str, today:str)->tuple:
    as_of = today
    text = question or ""

    # 1) 'YYYY년 M월' → 그 달 말일 쯤 (15일로 둔다 — 그 달에 바뀐 판이면 애매하므로 중간)
    month_match = re.search(r"(20\d{2})\s*년\s*(\d{1,2})\s*월", text)
    year_match = re.search(r"(20\d{2})\s*년", text)
    #-------------------------------------------------------------------
    if month_match:
        as_of = f'{month_match.group(1)}-{int(month_match.group(2)):02d}-15'
    #-------------------------------------------------------------------
    elif year_match:
        as_of = f'{year_match.group(1)}-12-31'
    #-------------------------------------------------------------------
    # [bong][2026-12-16] '재작년' 을 '작년' 보다 먼저 봄
    #   => '재작년' 안에 '작년' 글자가 들어 있어서, 작년을 먼저 보면 재작년 질문이 1년 전으로 잡혔음
    elif "재작년" in text:
        as_of = f'{int(today[:4]) - 2}-12-31'
    #-------------------------------------------------------------------
    elif "작년" in text or "지난해" in text:
        as_of = f'{int(today[:4]) - 1}-12-31'

    # 2) 판 비교 신호
    want_history = False
    for word in HISTORY_WORDS:
        if word in text:
            want_history = True
            break
    return as_of, want_history


#----------------------------------------------------------------------
# [bong][2026-12-02] 그래프 근거를 붙일지 (3단계 다음 회차 — 신호가 있을 때만)
#   => 3단계에서 v2(단순 · 계산 질문 위주)는 그래프를 붙이면 −0.017 — 묻지 않은 사실이 덧붙음 (B017: 사실 30개)
#      온톨로지 세트의 이득은 다중 홉 · 상충 · 버전에 몰려 있다 → 그런 신호가 있을 때만 붙인다
#   => J1 유형은 온톨로지 문항과 잘 안 맞아(다중 홉 질문이 single · procedure 로 나옴) 유형만으로 거르지 않고
#      그래프 자체의 신호(사실이 규정 2개 이상) · 질문 글(연도 · 판 비교 · 열거 낱말)을 함께 본다
# -in : question, qtype = J1 유형, signals = GraphExpandOutput.signals
# -option : qtypes = 그래프를 늘 붙일 J1 유형 (default=multi_doc · compare)
# -out: reason:str|None = 붙일 이유 ('docs' · 'time' · 'enum' · 'qtype' · 'conflict'), 붙이지 않으면 None
#----------------------------------------------------------------------
def graph_gate(question:str, qtype, signals:dict, qtypes:list|None=None)->str|None:
    if qtypes is None:
        qtypes = ["multi_doc", "compare"]
    text = question or ""
    if (signals or {}).get("conflicts", 0) > 0:
        return "conflict"
    if (signals or {}).get("docs", 0) >= 2:
        return "docs"
    has_year = re.search(r"20\d{2}\s*년", text) is not None
    has_history_word = False
    for word in HISTORY_WORDS:
        if word in text:
            has_history_word = True
            break
    if has_year or has_history_word:
        return "time"
    for word in ENUM_WORDS:
        if word in text:
            return "enum"
    if qtype in qtypes:
        return "qtype"
    return None


#----------------------------------------------------------------------
# 금액 엔티티 → 사람이 읽는 글
# -in : props = {"value": 500000, "unit": "KRW", "period": "once", "kind": "fixed"}
# -out: '500,000원' · '1박당 상한 282달러' · '(본인부담-50만원)*50%'
#----------------------------------------------------------------------
def format_amount(props:dict)->str:
    if props.get("kind") == "formula" and props.get("formula"):
        return str(props["formula"])
    value = props.get("value")
    if value is None:
        return ""
    unit = props.get("unit", "")
    #-------------------------------------------------------------------
    if unit == "KRW":
        number_text = f'{int(round(float(value))):,}'
    #-------------------------------------------------------------------
    else:
        number_text = f'{float(value):g}'
    period_text = PERIOD_PREFIX.get(props.get("period") or "na", "")
    cap_text = ""
    if props.get("kind") == "cap":
        cap_text = "상한 "
    basis_text = ""
    if props.get("basis"):
        basis_text = f' ({props["basis"]})'
    return f'{period_text}{cap_text}{number_text}{UNIT_SUFFIX.get(unit, unit)}{basis_text}'


#######################################################################################################
# GraphExpand 블록
#######################################################################################################
class GraphExpand:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : store = GraphStore 포트
    # -option : cfg, recorder
    #------------------------------------------------------------------
    def __init__(self, store, cfg:GraphExpandConfig|None=None, recorder=NOOP_RECORDER):
        assert store is not None, f'store is empty'
        if cfg is None:
            cfg = GraphExpandConfig()
        self.store = store
        self.cfg = cfg
        self.recorder = recorder

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "graph_expand", "version": BLOCK_VERSION,
                "input": "arag.graph_expand_in/0", "output": "arag.graph_expand_out/0",
                "ports": {"required": ["GraphStore"], "optional": ["Recorder"]}}

    #------------------------------------------------------------------
    # 실행 — 그래프 저장소가 실패하면 사실 없이 degraded (검색 근거만으로 답이 이어진다)
    # -in : inp = GraphExpandInput
    # -out: GraphExpandOutput
    #------------------------------------------------------------------
    async def run(self, inp:GraphExpandInput)->GraphExpandOutput:
        assert inp.question, f'question is empty'
        start_time = time.perf_counter()
        output = GraphExpandOutput()
        today = inp.today or date.today().isoformat()

        with self.recorder.span("graph_expand", stage="graph", kind="stage") as span:
            try:
                await self._expand(inp=inp, today=today, output=output)
            except PortError as e:
                print(f'[error]GraphExpand.run=>{e}')
                output.status = "degraded"
                output.degraded.append("graph_store")
                output.facts = []
                output.extra_chunks = []
            output.timings_ms["graph"] = round((time.perf_counter() - start_time) * 1000, 1)
            span.set(output={"facts": len(output.facts), "extra_chunks": len(output.extra_chunks),
                             "as_of": output.as_of, "template": output.template, "signals": output.signals})
        return output

    #------------------------------------------------------------------
    # 본체 (1) ~ (6)
    # -in : inp, today, output (채움)
    #------------------------------------------------------------------
    async def _expand(self, inp:GraphExpandInput, today:str, output:GraphExpandOutput):
        # 1) 기준일
        as_of, want_history = resolve_as_of(question=inp.question, today=today)
        output.as_of = as_of
        output.want_history = want_history
        is_enum = False
        for word in ENUM_WORDS:
            if word in inp.question:
                is_enum = True
                break
        if is_enum:
            output.template = "enum"

        # 2) 입구 — ① 질문 글 ② 근거 청크
        text_entities = await self.store.find_entities_in_text(inp.question, types=ENTRY_TYPES, limit=self.cfg.link_limit)
        chunk_relations = await self.store.relations_by_chunks(inp.chunk_ids)
        text_ids = [entity["id"] for entity in text_entities]              # 질문에 이름이 나온 엔티티
        output.entry_ids = list(text_ids)
        for relation in chunk_relations:
            for entity_id in [relation["s"], relation["o"]]:
                if entity_id not in output.entry_ids:
                    output.entry_ids.append(entity_id)

        # 3) 지급기준 모으기 (점수 = 질문 입구와 닿은 수 · 근거 청크에서 나왔는지)
        rule_scores:dict = {}
        benefit_ids:list = []
        for entity in text_entities:
            if entity.get("type") == "Benefit":
                benefit_ids.append(entity["id"])
        linked_rules = await self._rules_from_entries(text_entities=text_entities)
        for rule_id in linked_rules:
            rule_scores[rule_id] = rule_scores.get(rule_id, 0) + 2           # 질문에 이름이 나온 대상에 닿음
        for relation in chunk_relations:
            for entity_id in [relation["s"], relation["o"]]:
                if entity_id.startswith("rule:"):
                    rule_scores[entity_id] = rule_scores.get(entity_id, 0) + 1   # 검색 근거 청크에서 나옴
        # 열거가 아니면 질문 입구에 닿은 기준을 먼저, 상한까지
        limit = self.cfg.max_facts
        if is_enum:
            limit = self.cfg.enum_limit
        rule_ids = sorted(rule_scores.keys(), key=lambda rule_id: -rule_scores[rule_id])[:limit]

        # 3-1) [bong][2026-12-02] 같은 급부 · 같은 규정의 다른 판 지급기준도 가져온다 (판 고르기는 ⑤ 에서)
        #   => "2024년에 동호회 지원금 얼마였어?" 에서 2025 판(2만원)만 찾고 2011 판(1만원)을 못 찾아
        #      2024년 기준을 2만원으로 답했다 (O012). 판 거르기가 고를 후보가 없었던 것
        rule_ids = await self._add_version_siblings(rule_ids=rule_ids)

        # 4) 주변 화살표 · 엔티티
        rule_relations:list = []
        if len(rule_ids) > 0:
            rule_relations = await self.store.neighbors(rule_ids, predicates=RULE_OUT_PREDICATES + ["CONFLICTS_WITH"],
                                                        direction="both", limit=1000)
            rule_relations += await self.store.neighbors(rule_ids, predicates=["HAS_RULE"], direction="in", limit=500)
        benefit_relations:list = []
        if len(benefit_ids) > 0:
            benefit_relations = await self.store.neighbors(benefit_ids, predicates=BENEFIT_OUT_PREDICATES,
                                                           direction="out", limit=300)

        # 상충 — 상대 지급기준도 가져온다
        conflict_pairs:list = []
        if self.cfg.conflict_edges:
            for relation in rule_relations:
                if relation["p"] == "CONFLICTS_WITH":
                    conflict_pairs.append((relation["s"], relation["o"]))
                    for entity_id in [relation["s"], relation["o"]]:
                        if entity_id not in rule_ids:
                            rule_ids.append(entity_id)
            if len(conflict_pairs) > 0:
                rule_relations += await self.store.neighbors(rule_ids, predicates=RULE_OUT_PREDICATES, direction="out",
                                                             limit=1000)

        entity_ids:set = set(rule_ids) | set(benefit_ids)
        for relation in rule_relations + benefit_relations:
            entity_ids.add(relation["s"])
            entity_ids.add(relation["o"])
        entity_by_id:dict = {}
        for entity in await self.store.entities(list(entity_ids)):
            entity_by_id[entity["id"]] = entity
        # 지급기준이 속한 규정 판
        reg_ids:set = set()
        for rule_id in rule_ids:
            reg_id = ((entity_by_id.get(rule_id) or {}).get("props") or {}).get("reg_id")
            if reg_id:
                reg_ids.add(reg_id)
        for regulation in await self.store.entities([reg_id for reg_id in reg_ids if reg_id not in entity_by_id]):
            entity_by_id[regulation["id"]] = regulation

        # 5) · 6) 사실 만들기
        facts:list = []
        for rule_id in rule_ids:
            fact = self._rule_fact(rule_id=rule_id, relations=rule_relations, entity_by_id=entity_by_id, as_of=as_of)
            if fact is not None:
                facts.append(fact)
        facts = self._filter_versions(facts=facts, want_history=want_history)
        for benefit_id in benefit_ids:
            fact = self._benefit_fact(benefit_id=benefit_id, relations=benefit_relations, entity_by_id=entity_by_id)
            if fact is not None:
                facts.append(fact)
        for subject_id, object_id in conflict_pairs:
            facts.append(self._conflict_fact(subject_id=subject_id, object_id=object_id, entity_by_id=entity_by_id))
        output.facts = facts[:limit + len(benefit_ids) + len(conflict_pairs)]       # 지급기준 상한 + 급부 · 상충 사실

        # 출처 청크 (검색 근거에 없는 것만, 사실 순서대로)
        seen_chunks:set = set(inp.chunk_ids)
        for fact in output.facts:
            if fact.chunk_id and fact.chunk_id not in seen_chunks and len(output.extra_chunks) < self.cfg.max_sections:
                output.extra_chunks.append({"doc_id": fact.doc_id, "chunk_id": fact.chunk_id})
                seen_chunks.add(fact.chunk_id)

        # 신호 (설계서 6.5 — 경로 고르기)
        fact_regs:set = set()
        superseded_count = 0
        for fact in output.facts:
            if fact.reg_id:
                fact_regs.add(fact.reg_id)
            if fact.status == "superseded":
                superseded_count += 1
        output.signals = {"docs": len(fact_regs), "versions": superseded_count, "conflicts": len(conflict_pairs)}

    #------------------------------------------------------------------
    # 입구 엔티티 → 닿는 지급기준 id 들 (1홉)
    #   급부 -HAS_RULE-> 기준 · 기준 -TRIGGERED_BY-> 사유 · 기준 -APPLIES_TO-> 대상 · 기준 -APPROVED_BY-> 결재자
    # -in : text_entities = 질문 글에서 찾은 엔티티
    # -out: rule_ids:list
    #------------------------------------------------------------------
    async def _rules_from_entries(self, text_entities:list)->list:
        rule_ids:list = []
        out_ids:list = []           # 급부 — 기준이 화살표 끝(o)
        in_ids:list = []            # 사유 · 대상 · 결재자 · 규정 — 기준이 화살표 시작(s)
        for entity in text_entities:
            if entity.get("type") == "Benefit":
                out_ids.append(entity["id"])
            elif entity.get("type") in ["Event", "EligibleGroup", "Role"]:
                in_ids.append(entity["id"])
        if len(out_ids) > 0:
            for relation in await self.store.neighbors(out_ids, predicates=["HAS_RULE"], direction="out", limit=300):
                if relation["o"] not in rule_ids:
                    rule_ids.append(relation["o"])
        if len(in_ids) > 0:
            relations = await self.store.neighbors(in_ids, predicates=["TRIGGERED_BY", "APPLIES_TO", "APPROVED_BY"],
                                                   direction="in", limit=300)
            for relation in relations:
                if relation["s"].startswith("rule:") and relation["s"] not in rule_ids:
                    rule_ids.append(relation["s"])
        return rule_ids

    #------------------------------------------------------------------
    # [bong][2026-12-02] 다른 판 지급기준 더하기
    #   찾은 지급기준의 급부(HAS_RULE 역방향) → 그 급부의 모든 지급기준 중에서
    #   규정 이름은 같고 판(시행일)이 다른 것만 더한다 (같은 판의 다른 기준은 더하지 않음 — 사실이 불어나지 않게)
    # -in : rule_ids = 지금까지 고른 지급기준 id
    # -out: rule_ids:list = 다른 판 지급기준을 뒤에 더한 것
    #------------------------------------------------------------------
    async def _add_version_siblings(self, rule_ids:list)->list:
        if len(rule_ids) == 0:
            return rule_ids

        # 1) 고른 기준의 규정 판 → 규정 이름별 판 집합
        chosen_entities = await self.store.entities(rule_ids)
        versions_by_name:dict = {}                  # 규정 이름 → {판 id, …}
        for entity in chosen_entities:
            reg_id = (entity.get("props") or {}).get("reg_id", "")
            if "@" in reg_id:
                reg_name = reg_id.split("@")[0]
                versions_by_name.setdefault(reg_name, set()).add(reg_id)
        if len(versions_by_name) == 0:
            return rule_ids

        # 2) 급부 → 그 급부의 모든 지급기준
        benefit_relations = await self.store.neighbors(rule_ids, predicates=["HAS_RULE"], direction="in", limit=200)
        benefit_ids:list = []
        for relation in benefit_relations:
            if relation["s"] not in benefit_ids:
                benefit_ids.append(relation["s"])
        if len(benefit_ids) == 0:
            return rule_ids
        sibling_relations = await self.store.neighbors(benefit_ids, predicates=["HAS_RULE"], direction="out", limit=500)
        candidate_ids:list = []
        for relation in sibling_relations:
            if relation["o"] not in rule_ids and relation["o"] not in candidate_ids:
                candidate_ids.append(relation["o"])
        if len(candidate_ids) == 0:
            return rule_ids

        # 3) 규정 이름은 같고 판이 다른 것만
        added:list = []
        for entity in await self.store.entities(candidate_ids):
            reg_id = (entity.get("props") or {}).get("reg_id", "")
            if "@" not in reg_id:
                continue
            reg_name = reg_id.split("@")[0]
            is_same_regulation = reg_name in versions_by_name
            is_other_version = is_same_regulation and reg_id not in versions_by_name[reg_name]
            if is_other_version:
                added.append(entity["id"])
        return rule_ids + added[:self.cfg.max_facts]

    #------------------------------------------------------------------
    # 지급기준 하나 → 사실 (규정 판 · 상태 · 요약 · 금액 · 조건 · 승인 …)
    # -in : rule_id, relations = 주변 화살표, entity_by_id, as_of
    # -out: GraphFact 또는 None (엔티티가 없으면)
    #------------------------------------------------------------------
    def _rule_fact(self, rule_id:str, relations:list, entity_by_id:dict, as_of:str):
        rule = entity_by_id.get(rule_id)
        if rule is None:
            return None
        props = rule.get("props") or {}
        summary = props.get("summary") or rule.get("name", "")

        # 1) 규정 판 · 상태
        reg_id = props.get("reg_id", "")
        regulation = entity_by_id.get(reg_id) or {}
        reg_props = regulation.get("props") or {}
        reg_name = regulation.get("name") or reg_id.split(":", 1)[-1].split("@")[0]
        valid_from = props.get("valid_from") or reg_props.get("effective_date")
        valid_to = props.get("valid_to") or reg_props.get("valid_to")
        status = self._status(valid_from=valid_from, valid_to=valid_to, as_of=as_of)

        # 2) 주변 값 — 화살표 종류별로 이름을 모은다
        parts:dict = {"금액": [], "한도": [], "조건": [], "제외": [], "승인": [], "대상": [], "급부": [], "근거 조항": []}
        best_relation = None                    # 출처로 쓸 화살표 (금액 → 그 밖 순)
        for relation in relations:
            #-------------------------------------------------------------------
            if relation["s"] == rule_id:
                target = entity_by_id.get(relation["o"]) or {}
                target_name = target.get("name") or relation["o"].split(":")[-1]
                label = {"HAS_AMOUNT": "금액", "HAS_LIMIT": "한도", "HAS_CONDITION": "조건", "EXCLUDES": "제외",
                         "APPROVED_BY": "승인", "APPLIES_TO": "대상", "DEFINED_IN": "근거 조항"}.get(relation["p"])
                if label is None:
                    continue
                if label in ["금액", "한도"]:
                    target_name = format_amount(target.get("props") or {}) or target_name
                if label == "승인" and (relation.get("q") or {}).get("type"):
                    target_name = f'{target_name}({relation["q"]["type"]})'
                if target_name not in parts[label]:
                    parts[label].append(target_name)
                if best_relation is None or (relation["p"] == "HAS_AMOUNT" and best_relation["p"] != "HAS_AMOUNT"):
                    if relation.get("chunk_id"):
                        best_relation = relation
            #-------------------------------------------------------------------
            elif relation["o"] == rule_id and relation["p"] == "HAS_RULE":
                benefit_name = (entity_by_id.get(relation["s"]) or {}).get("name") or relation["s"].split(":")[-1]
                if benefit_name not in parts["급부"]:
                    parts["급부"].append(benefit_name)

        # 3) 글
        valid_text = f'{valid_from or "?"} 시행 · {STATUS_LABEL[status]}'
        detail_parts:list = []
        for label in ["급부", "금액", "한도", "대상", "조건", "제외", "승인", "근거 조항"]:
            if len(parts[label]) > 0:
                detail_parts.append(f'{label}: {", ".join(parts[label][:4])}')
        text = f'{reg_name}({valid_text}) {summary}'
        if len(detail_parts) > 0:
            text += " — " + " · ".join(detail_parts)

        chunk_id = ""
        doc_id = ""
        quote = ""
        if best_relation is not None:
            chunk_id = best_relation.get("chunk_id", "")
            doc_id = best_relation.get("doc_id", "")
            quote = best_relation.get("quote", "")
        return GraphFact(text=text, entity_ids=[rule_id], doc_id=doc_id, chunk_id=chunk_id, quote=quote, reg_id=reg_id,
                         valid_from=valid_from, valid_to=valid_to, status=status, kind="fact")

    #------------------------------------------------------------------
    # 급부 자체에 붙은 사실 (서류 · 제출처 · 주관 · 한도 · 조건 · 승인)
    # -in : benefit_id, relations, entity_by_id
    # -out: GraphFact 또는 None (붙은 것이 없으면)
    #------------------------------------------------------------------
    @staticmethod
    def _benefit_fact(benefit_id:str, relations:list, entity_by_id:dict):
        benefit = entity_by_id.get(benefit_id) or {}
        benefit_name = benefit.get("name") or benefit_id.split(":")[-1]
        labels = {"REQUIRES_DOCUMENT": "서류", "SUBMIT_TO": "제출처", "MANAGED_BY": "주관", "HAS_LIMIT": "한도",
                  "HAS_CONDITION": "조건", "EXCLUDES": "제외", "APPROVED_BY": "승인"}
        parts:dict = {}
        first_relation = None
        for relation in relations:
            if relation["s"] != benefit_id or relation["p"] not in labels:
                continue
            target = entity_by_id.get(relation["o"]) or {}
            target_name = target.get("name") or relation["o"].split(":")[-1]
            if relation["p"] == "HAS_LIMIT":
                target_name = format_amount(target.get("props") or {}) or target_name
            label = labels[relation["p"]]
            parts.setdefault(label, [])
            if target_name not in parts[label]:
                parts[label].append(target_name)
            if first_relation is None and relation.get("chunk_id"):
                first_relation = relation
        if len(parts) == 0:
            return None
        detail_text = " · ".join(f'{label}: {", ".join(names[:5])}' for label, names in parts.items())
        chunk_id = ""
        doc_id = ""
        if first_relation is not None:
            chunk_id = first_relation.get("chunk_id", "")
            doc_id = first_relation.get("doc_id", "")
        return GraphFact(text=f'{benefit_name} — {detail_text}', entity_ids=[benefit_id], doc_id=doc_id,
                         chunk_id=chunk_id, status="unknown", kind="fact")

    #------------------------------------------------------------------
    # 상충 사실 — 두 지급기준의 요약을 나란히
    #------------------------------------------------------------------
    @staticmethod
    def _conflict_fact(subject_id:str, object_id:str, entity_by_id:dict)->GraphFact:
        subject_text = ((entity_by_id.get(subject_id) or {}).get("props") or {}).get("summary") or subject_id
        object_text = ((entity_by_id.get(object_id) or {}).get("props") or {}).get("summary") or object_id
        return GraphFact(text=f'상충: "{subject_text}" ↔ "{object_text}" — 두 규정을 모두 밝히고 확인이 필요하다고 안내',
                         entity_ids=[subject_id, object_id], kind="conflict")

    #------------------------------------------------------------------
    # 판 상태 (기준일 기준)
    # -in : valid_from = '2025-04-01', valid_to = None, as_of = '2024-12-31'
    # -out: 'current' | 'superseded' | 'future' | 'unknown'
    #------------------------------------------------------------------
    @staticmethod
    def _status(valid_from, valid_to, as_of:str)->str:
        is_date = valid_from is not None and re.match(r"^\d{4}-\d{2}-\d{2}$", str(valid_from)) is not None
        if not is_date:
            return "unknown"
        if as_of < valid_from:
            return "future"
        if valid_to and as_of > valid_to:
            return "superseded"
        return "current"

    #------------------------------------------------------------------
    # 판 거르기 (설계서 6.3 version 틀)
    #   want_history 면 모두 (상태 표시로 구분), 아니면 current · unknown 만 — 남는 것이 없으면 그대로
    # -in : facts, want_history
    # -out: facts:list
    #------------------------------------------------------------------
    def _filter_versions(self, facts:list, want_history:bool)->list:
        if want_history or not self.cfg.time_filter:
            return facts
        kept:list = []
        for fact in facts:
            if fact.status in ["current", "unknown"]:
                kept.append(fact)
        if len(kept) == 0:
            return facts
        return kept
