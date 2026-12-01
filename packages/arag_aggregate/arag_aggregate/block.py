#----------------------------------------------------------------------
# Aggregate 블록 (설계서 6.5 · 4.6.3) — complex 경로만
#   1) 규칙: quote 또는 claim 이 같은 사실을 합친다 (출처 eid 는 모두 남김) → F1, F2 … 번호
#   2) 주제 묶기: 사실이 few_facts 개 이하면 LLM 없이 근거별로 둔다.
#      많으면 LLM(4B) 1회 — **주제 이름 + 사실 번호 목록만** 받는다 (글은 코드가 노트에서 옮김 → 왜곡 없음)
#      검증: 모든 사실이 정확히 한 주제에, 없는 번호는 버리고 빠진 사실은 '기타'
#   3) 상충: 같은 주제 안에서 숫자가 다른 사실 쌍에만 J5 → p ≥ conflict_threshold 이면 conflicts 에 남김
# - 필요한 포트 : Decider (상충 판정 — 없으면 생략), LLM (없으면 규칙 묶기만)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# block = Aggregate(decider=jev, llm=qwen_small)
# output = await block.run(AggregateInput(question="…", notes=summarize_output.notes))
# output.facts, output.topics, output.conflicts
#--------------------------------------------------------------------------------
import asyncio
import itertools
import time
from dataclasses import dataclass
from typing import Literal

from pydantic import Field   # pip install pydantic

from arag_core.contracts import Conflict, Contract, Fact, Note, Topic
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER
from arag_core.textutil import extract_json, extract_numbers, normalize_for_match

__all__ = ["AggregateConfig", "AggregateInput", "AggregateOutput", "Aggregate", "claim_overlap"]

BLOCK_VERSION = "0.1.0"
PROMPT_VERSION = "a1"

J5_QUESTION = "두 근거가 같은 항목에 대해 서로 다른 값·조건을 말하는가?"
OTHER_TOPIC = "기타"
DEFAULT_TOPIC = "근거"          # [bong][2026-12-01] LLM 없이 묶을 때 주제 이름

TOPIC_JSON_SCHEMA:dict = {
    "type": "object",
    "properties": {"topics": {"type": "array", "items": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "facts": {"type": "array", "items": {"type": "string"}}},
        "required": ["name", "facts"]}}},
    "required": ["topics"],
}


#######################################################################################################
# 블록 설정
#######################################################################################################
@dataclass
class AggregateConfig:
    few_facts:int = 6                   # 이 이하면 LLM 없이 한 주제 (근거 순서)
    conflict_threshold:float = 0.6      # J5 이 값 이상이면 상충
    max_conflict_pairs:int = 6          # J5 상한 (4.4.3)
    max_tokens:int = 400                # 주제 묶기 출력 상한 (9장 [llm_small.max_tokens] aggregate)
    min_claim_overlap:float = 0.3       # [bong][2026-12-01] J5 후보: 숫자를 뺀 낱말이 이만큼 겹치는 쌍만 (같은 항목 이야기인지)


#######################################################################################################
# 입력 · 출력 계약
#######################################################################################################
class AggregateInput(Contract):
    schema_: Literal["arag.aggregate_in/0"] = Field("arag.aggregate_in/0", alias="schema")
    question: str
    notes: list[Note]


class AggregateOutput(Contract):
    schema_: Literal["arag.aggregate_out/0"] = Field("arag.aggregate_out/0", alias="schema")
    status: Literal["ok", "degraded", "error"] = "ok"
    error: str | None = None
    degraded: list[str] = []
    facts: list[Fact] = []                  # 합친 사실 (fid = F1 …)
    topics: list[Topic] = []
    conflicts: list[Conflict] = []
    jev_calls: int = 0
    llm_calls: int = 0
    timings_ms: dict[str, float] = {}


#----------------------------------------------------------------------
# [bong][2026-12-01] 두 사실 글의 낱말 겹침 (Jaccard) — 숫자 · 기호는 빼고 2글자 이상 낱말만
# -in : claim_a = '본인 결혼 휴가 5일', claim_b = '본인 결혼 휴가 7일'
# -out: overlap:float = 0~1 (위 예는 1.0)
#----------------------------------------------------------------------
def claim_overlap(claim_a:str, claim_b:str)->float:
    def words_of(text:str)->set:
        words:set = set()
        for raw_word in text.split():
            word = "".join(char for char in raw_word if char.isalpha())     # 숫자 · 기호 지움
            if len(word) >= 2:
                words.add(word)
        return words

    words_a = words_of(claim_a)
    words_b = words_of(claim_b)
    if len(words_a) == 0 or len(words_b) == 0:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


#######################################################################################################
# Aggregate 블록
#######################################################################################################
class Aggregate:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -option : decider = Decider 포트 (J5), llm = LLM 포트 (4B 주제 묶기), cfg, recorder
    #------------------------------------------------------------------
    def __init__(self, decider=None, llm=None, cfg:AggregateConfig|None=None, recorder=NOOP_RECORDER):
        if cfg is None:
            cfg = AggregateConfig()
        self.decider = decider
        self.llm = llm
        self.cfg = cfg
        self.recorder = recorder

    #------------------------------------------------------------------
    # 블록 정보
    #------------------------------------------------------------------
    @staticmethod
    def info()->dict:
        return {"block": "aggregate", "version": BLOCK_VERSION, "prompt": PROMPT_VERSION,
                "input": "arag.aggregate_in/0", "output": "arag.aggregate_out/0",
                "ports": {"required": [], "optional": ["Decider", "LLM", "Recorder"]}}

    #------------------------------------------------------------------
    # 실행
    # -in : inp = AggregateInput
    # -out: AggregateOutput
    #------------------------------------------------------------------
    async def run(self, inp:AggregateInput)->AggregateOutput:
        output = AggregateOutput()
        start_time = time.perf_counter()

        with self.recorder.span("aggregate", stage="aggregate", kind="stage") as span:
            # 1) 규칙 합치기 → F 번호
            output.facts = self._merge_facts(notes=inp.notes)

            # 2) 주제 묶기
            output.topics = await self._group_topics(question=inp.question, facts=output.facts, notes=inp.notes,
                                                     output=output)

            # 3) 상충 판정
            output.conflicts = await self._find_conflicts(question=inp.question, facts=output.facts,
                                                          topics=output.topics, output=output)

            if len(output.degraded) > 0:
                output.status = "degraded"
            output.timings_ms["aggregate"] = round((time.perf_counter() - start_time) * 1000, 1)
            span.set(output={"facts": len(output.facts),
                             "topics": [topic.model_dump(by_alias=True) for topic in output.topics],
                             "conflicts": [conflict.model_dump(by_alias=True) for conflict in output.conflicts],
                             "degraded": output.degraded},
                     jev_calls=output.jev_calls)
        return output

    #------------------------------------------------------------------
    # quote 또는 claim 이 같은 사실 합치기 (출처 eid 는 모두)
    # -in : notes
    # -out: facts:list[Fact] (fid = F1 …, 처음 나온 순서)
    #------------------------------------------------------------------
    @staticmethod
    def _merge_facts(notes:list)->list:
        merged:list = []
        index_by_key:dict = {}          # 정규화한 quote · claim → merged 위치
        for note in notes:
            for fact in note.facts:
                quote_key = "q:" + normalize_for_match(fact.quote)
                claim_key = "c:" + normalize_for_match(fact.claim)
                existing_index = index_by_key.get(quote_key)
                if existing_index is None:
                    existing_index = index_by_key.get(claim_key)

                #-------------------------------------------------------------------
                if existing_index is not None:
                    # 같은 사실 — 출처만 더한다
                    existing = merged[existing_index]
                    for eid in fact.eids:
                        if eid not in existing.eids:
                            existing.eids.append(eid)
                #-------------------------------------------------------------------
                else:
                    new_fact = fact.model_copy(deep=True)
                    new_fact.fid = f'F{len(merged) + 1}'
                    merged.append(new_fact)
                    index_by_key[quote_key] = len(merged) - 1
                    index_by_key[claim_key] = len(merged) - 1
        return merged

    #------------------------------------------------------------------
    # 주제 묶기 => 적으면 근거별, 많으면 LLM (번호만 받음) + 검증
    # -out: topics:list[Topic]
    #------------------------------------------------------------------
    async def _group_topics(self, question:str, facts:list, notes:list, output:AggregateOutput)->list:
        if len(facts) == 0:
            return []

        # 적으면 근거별 (LLM 없이)
        if len(facts) <= self.cfg.few_facts or self.llm is None:
            return self._topics_by_evidence(facts=facts)

        fact_lines:list = []
        for fact in facts:
            fact_lines.append(f'{fact.fid}: {fact.claim}')
        user_content = (
            f'[질문] {question}\n[근거 노트]\n' + "\n".join(fact_lines) + "\n\n"
            '주제별로 묶어 JSON으로 답하라: {"topics":[{"name":"…","facts":["F1","F3"]}]}\n'
            "- 서로 다른 값·조건은 같은 주제에 두되 합치지 마라.\n"
            "- 모든 사실 번호를 정확히 한 번씩 넣어라. 없는 번호를 만들지 마라."
        )
        try:
            result = await self.llm.chat([{"role": "user", "content": user_content}], max_tokens=self.cfg.max_tokens,
                                         json_schema=TOPIC_JSON_SCHEMA, thinking=False)
            output.llm_calls += 1
        except PortError as e:
            print(f'[error]Aggregate._group_topics=>{e}')
            output.degraded.append("no_aggregator")
            return self._topics_by_evidence(facts=facts)

        data = extract_json(result.text)
        if data is None:
            output.degraded.append("aggregate_json")
            return self._topics_by_evidence(facts=facts)
        return self._validate_topics(data=data, facts=facts)

    #------------------------------------------------------------------
    # LLM 없이 주제 하나 => 모든 사실을 근거 순서대로 한 주제에 (6.5 "근거 순서대로 둔다")
    # [bong][2026-12-01] 근거별로 주제를 나누면 다른 근거 사이의 상충(J5)을 볼 수 없어 하나로 바꿈
    #------------------------------------------------------------------
    @staticmethod
    def _topics_by_evidence(facts:list)->list:
        fact_ids = [fact.fid for fact in facts]                 # 처음 나온 순서 = 근거 순서
        return [Topic(name=DEFAULT_TOPIC, fact_ids=fact_ids)]

    #------------------------------------------------------------------
    # LLM 주제 검증 => 없는 번호 버림, 두 번 나온 번호는 처음 것만, 빠진 사실은 '기타'
    #------------------------------------------------------------------
    @staticmethod
    def _validate_topics(data:dict, facts:list)->list:
        valid_ids = [fact.fid for fact in facts]                # 있는 사실 번호
        placed:set = set()
        topics:list = []
        for raw_topic in data.get("topics") or []:
            if not isinstance(raw_topic, dict):
                continue
            name = str(raw_topic.get("name") or OTHER_TOPIC).strip()
            fact_ids:list = []
            for fact_id in raw_topic.get("facts") or []:
                fact_id = str(fact_id).strip()
                if fact_id in valid_ids and fact_id not in placed:
                    fact_ids.append(fact_id)
                    placed.add(fact_id)
            if len(fact_ids) > 0:
                topics.append(Topic(name=name, fact_ids=fact_ids))

        missing_ids = [fact_id for fact_id in valid_ids if fact_id not in placed]   # 주제에 안 들어간 사실
        if len(missing_ids) > 0:
            topics.append(Topic(name=OTHER_TOPIC, fact_ids=missing_ids))
        return topics

    #------------------------------------------------------------------
    # 상충 판정 => 같은 주제 안, 숫자가 둘 다 있고 서로 다른 쌍만 J5 (상한 max_conflict_pairs)
    # -out: conflicts:list[Conflict]
    #------------------------------------------------------------------
    async def _find_conflicts(self, question:str, facts:list, topics:list, output:AggregateOutput)->list:
        if self.decider is None:
            return []
        fact_by_id = {fact.fid: fact for fact in facts}

        # 1) 후보 쌍
        pairs:list = []
        for topic in topics:
            for id_a, id_b in itertools.combinations(topic.fact_ids, 2):
                fact_a = fact_by_id[id_a]
                fact_b = fact_by_id[id_b]
                numbers_a = set(extract_numbers(fact_a.claim))
                numbers_b = set(extract_numbers(fact_b.claim))
                is_number_pair = len(numbers_a) > 0 and len(numbers_b) > 0 and numbers_a != numbers_b
                is_other_source = set(fact_a.eids) != set(fact_b.eids)    # 같은 근거 안의 표 칸끼리는 상충이 아님
                # [bong][2026-12-01] 같은 항목을 말하는지 — 숫자를 뺀 낱말 겹침 (경조금 ↔ 청탁금지법 한도 같은 엉뚱한 쌍을 거름)
                is_same_item = claim_overlap(fact_a.claim, fact_b.claim) >= self.cfg.min_claim_overlap
                if is_number_pair and is_other_source and is_same_item:
                    pairs.append((topic.name, fact_a, fact_b))
        pairs = pairs[:self.cfg.max_conflict_pairs]
        if len(pairs) == 0:
            return []

        # 2) J5 묶음 판단
        items:list = []
        for topic_name, fact_a, fact_b in pairs:
            state = f'질문: {question}\n\n근거 A: {fact_a.claim} (원문: {fact_a.quote})\n근거 B: {fact_b.claim} (원문: {fact_b.quote})'
            items.append((state, J5_QUESTION))
        try:
            decisions = await self.decider.yesno_many(items)
            output.jev_calls += len(items)
        except PortError as e:
            print(f'[error]Aggregate._find_conflicts=>{e}')
            output.degraded.append("jev")
            return []

        conflicts:list = []
        for (topic_name, fact_a, fact_b), decision in zip(pairs, decisions):
            p_true = decision.p_true or 0.0
            if p_true >= self.cfg.conflict_threshold:
                conflicts.append(Conflict(topic=topic_name, a=fact_a.fid, b=fact_b.fid, p=p_true,
                                          note=f'{fact_a.claim} ↔ {fact_b.claim}'))
        return conflicts

    #------------------------------------------------------------------
    # asyncio 를 안 쓰는 쪽을 위해
    #------------------------------------------------------------------
    def run_sync(self, inp:AggregateInput)->AggregateOutput:
        return asyncio.run(self.run(inp))
