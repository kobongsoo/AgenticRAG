#----------------------------------------------------------------------
# 블록 단위 시험 (설계서 16.7) — 가짜 포트로 블록만 돌린다 (모델 서버 · DB 없이)
# - Retrieve : 후보 합치기 · 리랭커 순서 · body_hash 중복 합치기 · 리랭커 실패 시 degraded
# - Analyze  : J2 버리기 · J3 감점 · 부모 절 넓히기 · 같은 절 한 번 · Jev 실패 시 degraded
# - Generate : 근거 없으면 LLM 없이 거절 · 없는 인용 번호 지움 · 한자 섞이면 1회 재생성
#----------------------------------------------------------------------
import asyncio

from arag_analyze import Analyze, AnalyzeConfig, AnalyzeInput
from arag_core import ChunkRef, Decision, Evidence, LLMResult, PortError
from arag_generate import REFUSAL_TEXT, Generate, GenerateInput
from arag_retrieve import Retrieve, RetrieveConfig, RetrieveInput


#----------------------------------------------------------------------
# 시험용 청크 만들기
#----------------------------------------------------------------------
def make_chunk(no:int, section_id=1, body_hash:str="", tokens:int=100, doc_id:str="d_a")->ChunkRef:
    return ChunkRef(chunk_id=f'{doc_id}:{no}', doc_id=doc_id, doc_title="규정", no=no, section_id=section_id,
                    path=["제1조"], tokens=tokens, hash=f'h{no}', body_hash=body_hash or f'b{no}',
                    text=f'[규정 > 제1조]\n본문{no}')


#######################################################################################################
# 가짜 포트들
#######################################################################################################
class FakeEmbedder:
    model_name = "fake"
    dim = 2

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FakeSearch:
    def __init__(self, hits):
        self.hits = hits

    async def search(self, query_text, query_vector, groups, *, doc_ids=None, limit=30, mode=None):
        return [hit.model_copy() for hit in self.hits[:limit]]


class FakeReranker:
    model_name = "fake"

    def __init__(self, fail:bool=False):
        self.fail = fail

    async def rerank(self, query, texts):
        if self.fail:
            raise PortError("rerank", "down")
        # 글 끝 번호가 클수록 높은 점수 → 순서가 뒤집힌다
        return [float(text[-1]) for text in texts]


class FakeDecider:
    model_name = "fake"

    def __init__(self, p_by_text:dict, j3:float=0.9, fail:bool=False):
        self.p_by_text = p_by_text      # 청크 글 끝 번호 → J2 확률
        self.j3 = j3
        self.fail = fail
        self.calls = 0

    async def yesno_many(self, items):
        if self.fail:
            raise PortError("jev", "down")
        self.calls += 1
        decisions = []
        for state, question in items:
            if "같은 대상" in question:
                decisions.append(Decision(p_true=self.j3))
            else:
                decisions.append(Decision(p_true=self.p_by_text[state[-1]]))
        return decisions


class FakeChunkStore:
    def __init__(self, chunks):
        self.chunks = chunks

    async def section_chunks(self, doc_id, section_id):
        return [chunk for chunk in self.chunks if chunk.section_id == section_id]

    async def neighbor_chunks(self, doc_id, no, before, after):
        return [chunk for chunk in self.chunks if no - before <= chunk.no <= no + after]


class FakeLLM:
    model_name = "fake"

    def __init__(self, texts):
        self.texts = list(texts)        # 차례로 돌려줄 답
        self.calls = 0

    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        self.calls += 1
        return LLMResult(text=self.texts.pop(0), tokens_in=10, tokens_out=5)


#======================================================================
# Retrieve
#======================================================================

# 리랭커가 순서를 정하고, 같은 본문은 하나만 남는다
def test_retrieve_rerank_and_dedupe():
    hits = [make_chunk(1), make_chunk(2, body_hash="same"), make_chunk(3, body_hash="same")]
    block = Retrieve(embedder=FakeEmbedder(), search=FakeSearch(hits), reranker=FakeReranker(),
                     cfg=RetrieveConfig(top_k=10))
    output = asyncio.run(block.run(RetrieveInput(queries=["q"])))
    assert output.status == "ok"
    assert [hit.chunk_id for hit in output.hits] == ["d_a:3", "d_a:1"]     # 3(점수 3) → 2 는 3과 같은 본문 → 1
    assert output.duplicates == [{"chunk_id": "d_a:2", "same_as": "d_a:3"}]
    assert output.hits[0].rank == 1


# 리랭커가 죽으면 검색 순서로, degraded 표시
def test_retrieve_rerank_failure_degrades():
    hits = [make_chunk(1), make_chunk(2)]
    block = Retrieve(embedder=FakeEmbedder(), search=FakeSearch(hits), reranker=FakeReranker(fail=True))
    output = asyncio.run(block.run(RetrieveInput(queries=["q"])))
    assert output.status == "degraded" and output.degraded == ["rerank"]
    assert [hit.chunk_id for hit in output.hits] == ["d_a:1", "d_a:2"]


#======================================================================
# Analyze
#======================================================================

# J2 낮은 청크는 버리고, 남은 것을 절로 넓히되 같은 절은 한 번만
def test_analyze_drop_and_expand():
    section_chunks = [make_chunk(1), make_chunk(2), make_chunk(3)]
    other = make_chunk(9, section_id=2)
    hits = [section_chunks[1], other, section_chunks[0]]
    decider = FakeDecider(p_by_text={"2": 0.9, "9": 0.1, "1": 0.6})
    block = Analyze(decider=decider, chunks=FakeChunkStore(section_chunks + [other]),
                    cfg=AnalyzeConfig(parent_max_tokens=1000))
    output = asyncio.run(block.run(AnalyzeInput(question="q", hits=hits)))

    kept = {row["chunk_id"]: row["keep"] for row in output.judged}
    assert kept == {"d_a:2": True, "d_a:9": False, "d_a:1": True}
    assert len(output.evidence) == 1                                    # 청크 1 · 2 는 같은 절 → 근거 하나
    assert output.evidence[0].chunk_ids == ["d_a:1", "d_a:2", "d_a:3"]
    assert output.evidence[0].text.count("[규정 > 제1조]") == 1          # 접두 줄 한 번
    assert output.evidence_tokens == 300
    assert decider.calls == 2                                           # J2 묶음 1번 + J3 묶음 1번


# J3 이 낮으면 rel 이 반으로
def test_analyze_target_penalty():
    hits = [make_chunk(1, section_id=None)]
    block = Analyze(decider=FakeDecider(p_by_text={"1": 0.8}, j3=0.1), chunks=None)
    output = asyncio.run(block.run(AnalyzeInput(question="q", hits=hits)))
    assert abs(output.judged[0]["rel"] - 0.4) < 1e-9
    assert output.evidence[0].chunk_ids == ["d_a:1"]                    # ChunkStore 없으면 청크 그대로


# Jev 가 죽으면 판단 없이 검색 순서로
def test_analyze_decider_failure_degrades():
    hits = [make_chunk(1, section_id=None), make_chunk(2, section_id=None)]
    block = Analyze(decider=FakeDecider(p_by_text={}, fail=True), chunks=None, cfg=AnalyzeConfig(max_evidence=3))
    output = asyncio.run(block.run(AnalyzeInput(question="q", hits=hits)))
    assert output.status == "degraded" and output.degraded == ["jev"]
    assert [item.chunk_ids[0] for item in output.evidence] == ["d_a:1", "d_a:2"]


#======================================================================
# Generate
#======================================================================

def make_evidence(eid:str)->Evidence:
    return Evidence(eid=eid, doc_id="d_a", doc_title="규정", chunk_ids=["d_a:1"], text="본문")


# 근거가 없으면 LLM 을 부르지 않고 거절
def test_generate_no_evidence_refuses_without_llm():
    llm = FakeLLM([])
    output = asyncio.run(Generate(llm=llm).run(GenerateInput(question="q", evidence=[])))
    assert output.answer == REFUSAL_TEXT and output.refused and llm.calls == 0


# 없는 인용 번호는 지우고, 있는 것만 citations 로
def test_generate_cleans_citations():
    llm = FakeLLM(["휴가는 5일이다 [E1][E7]. 경조금은 50만원이다 [E1, E9]."])
    output = asyncio.run(Generate(llm=llm).run(GenerateInput(question="q", evidence=[make_evidence("E1")])))
    assert output.answer == "휴가는 5일이다 [E1]. 경조금은 50만원이다 [E1]."
    assert output.removed_citations == ["E7", "E9"]
    assert [citation["eid"] for citation in output.citations] == ["E1"]


# 한자가 섞이면 한 번 다시 생성
def test_generate_retries_on_cjk():
    llm = FakeLLM(["休假는 5일 [E1]", "휴가는 5일 [E1]"])
    output = asyncio.run(Generate(llm=llm).run(GenerateInput(question="q", evidence=[make_evidence("E1")])))
    assert output.retried and llm.calls == 2 and output.answer == "휴가는 5일 [E1]"


# [bong][2026-12-07] 받은 메시지를 기록하는 가짜 LLM (고쳐 쓰기 요청 모양 확인용)
class RecordingFakeLLM(FakeLLM):
    def __init__(self, texts):
        super().__init__(texts)
        self.messages_seen:list = []       # 부를 때마다 받은 messages

    async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
        self.messages_seen.append(list(messages))
        return await super().chat(messages, max_tokens=max_tokens, json_schema=json_schema, thinking=thinking)


# [bong][2026-12-07] 고쳐 쓰기는 처음 대화에 잇지 않고 짧은 교정 요청 하나 — 섞인 덩어리를 「」로 짚고 처음 답을 담는다
#   => 이어 보내면 qwen4 가 앞 답을 그대로 베꼈다 (D008)
def test_generate_rewrite_sends_short_fix_request():
    llm = RecordingFakeLLM(["다음과 같이 如下 처리한다 [E1]", "다음과 같이 처리한다 [E1]"])
    output = asyncio.run(Generate(llm=llm).run(GenerateInput(question="q", evidence=[make_evidence("E1")])))
    rewrite_messages = llm.messages_seen[1]
    assert output.answer == "다음과 같이 처리한다 [E1]"
    assert len(rewrite_messages) == 1 and rewrite_messages[0]["role"] == "user"   # 근거 · system 없이 하나
    assert "「如下」" in rewrite_messages[0]["content"]
    assert "다음과 같이 如下 처리한다 [E1]" in rewrite_messages[0]["content"]


# [bong][2026-12-07] 고친 글에서 근거 번호가 바뀌면 처음 답을 둔다
def test_generate_rewrite_rejected_if_citations_change():
    llm = FakeLLM(["다음과 같이 如下 처리한다 [E1]", "다음과 같이 처리한다"])
    output = asyncio.run(Generate(llm=llm).run(GenerateInput(question="q", evidence=[make_evidence("E1")])))
    assert output.retried and output.answer == "다음과 같이 如下 처리한다 [E1]"


# [bong][2026-12-07] 근거에 원래 있는 한자(甲 · 乙)는 고쳐 쓰게 하지 않는다
def test_generate_keeps_hanja_in_evidence():
    evidence = Evidence(eid="E1", doc_id="d_a", doc_title="사례", chunk_ids=["d_a:1"], text="팀장 甲이 직원 乙에게 전달")
    llm = FakeLLM(["甲의 행위는 제재 대상이다 [E1]"])
    output = asyncio.run(Generate(llm=llm).run(GenerateInput(question="q", evidence=[evidence])))
    assert not output.retried and llm.calls == 1


# [bong][2026-12-07] 일본 가나도 잡고, 고쳐 쓴 답이 더 나쁘면 처음 답을 둔다
def test_generate_rewrite_kept_only_if_better():
    llm = FakeLLM(["당사자 해결 です [E1]", "当事者 해결 です [E1]"])
    output = asyncio.run(Generate(llm=llm).run(GenerateInput(question="q", evidence=[make_evidence("E1")])))
    assert output.retried and llm.calls == 2
    assert output.answer == "당사자 해결 です [E1]"


# [bong][2026-12-07] 외국 글자 찾기 — 근거에 있는 글자 빼고, 겹치지 않게, 나온 순서대로
def test_find_foreign_chars():
    from arag_core.textutil import find_foreign_chars
    assert find_foreign_chars("방식으로 方式进行 方式", allowed_text="") == ["方", "式", "进", "行"]
    assert find_foreign_chars("甲과 乙", allowed_text="甲 乙") == []
    assert find_foreign_chars("な처리", allowed_text="") == ["な"]
    assert find_foreign_chars("한국어만", allowed_text="") == []
    from arag_core.textutil import find_foreign_spans
    assert find_foreign_spans("처리方式进行합니다. 甲이 如下", allowed_text="甲") == ["方式进行", "如下"]


# [bong][2026-12-01] 부분 답은 거절이 아니다 (정답률 개선 2회차 A009)
def test_is_refusal_only_when_refusal_alone():
    from arag_generate import is_refusal
    assert is_refusal("제공된 문서에서 해당 내용을 찾을 수 없습니다.")
    assert is_refusal("제공된 문서에서 해당 내용을 찾을 수 없습니다. [E1]")
    assert not is_refusal("침구류 구매 한도는 25만원입니다. [E1]\n제공된 문서에서 숙소 비품의 다른 항목은 찾을 수 없습니다.")
    assert not is_refusal("휴가는 5일입니다.")
    # [bong][2026-12-07] 첫 문장이 거절이면 뒤 설명이 있어도 거절 (qwen4 모양)
    assert is_refusal("제공된 문서에서 해당 내용을 찾을 수 없습니다.  문서에는 출장비 기준만 있고 VPN 은 없습니다[E1].")
    assert is_refusal("제공된 문서에서 해당 내용을 찾을 수 없습니다.\n참고로 제공된 문서는 경조사지원규정입니다.")


# [bong][2026-12-01] 토큰 상한에 걸려도 포기하지 않고 남은 자리에 맞게 부모 절을 줄여 넣는다 (C003)
def test_analyze_shrinks_window_to_remaining_budget():
    big_a = [make_chunk(no, section_id=1, tokens=450, doc_id="d_a") for no in [1, 2]]         # 절 1: 900토큰
    gold_section = [make_chunk(no, section_id=2, tokens=300, doc_id="d_b") for no in [5, 6, 7]]  # 절 2: 900토큰
    hits = [big_a[0], gold_section[1]]
    decider = FakeDecider(p_by_text={"1": 0.9, "6": 0.5})
    block = Analyze(decider=decider, chunks=FakeChunkStore(big_a + gold_section),
                    cfg=AnalyzeConfig(parent_max_tokens=1200, total_max_tokens=1300, use_target_check=False))
    output = asyncio.run(block.run(AnalyzeInput(question="q", hits=hits)))
    assert len(output.evidence) == 2                                     # 예전에는 상한에 걸려 1개로 끝났다
    assert "d_b:6" in output.evidence[1].chunk_ids                       # 검색된 정답 청크는 들어감
    assert output.evidence_tokens <= 1300


# [bong][2026-12-01] order="rank" 면 J2 대신 리랭커 순위대로 근거를 고른다 (거절 재시도 — C003)
def test_analyze_rank_order():
    hits = [make_chunk(1, section_id=1, doc_id="d_a"), make_chunk(2, section_id=2, doc_id="d_b")]
    for position, hit in enumerate(hits):
        hit.rank = position + 1
    decider = FakeDecider(p_by_text={"1": 0.3, "2": 0.9})                    # J2 는 2번이 높음
    block = Analyze(decider=decider, chunks=None, cfg=AnalyzeConfig(use_target_check=False))
    by_rel = asyncio.run(block.run(AnalyzeInput(question="q", hits=hits)))
    by_rank = asyncio.run(block.run(AnalyzeInput(question="q", hits=[h.model_copy() for h in hits], order="rank")))
    assert by_rel.evidence[0].chunk_ids == ["d_b:2"] and by_rank.evidence[0].chunk_ids == ["d_a:1"]



#----------------------------------------------------------------------
# [bong][2026-12-07] config.toml 에 직접 쓴 프롬프트 글 — {REFUSAL_TEXT} 바꾸기 · complex 기본값 · 이번만 요청한 판 우선
#----------------------------------------------------------------------
def test_config_prompt_text():
    from arag_generate import PROMPTS, REFUSAL_TEXT, Generate, GenerateConfig

    cfg = GenerateConfig(system_prompt="\n짧게 답하라. 없으면 \"{REFUSAL_TEXT}\" 라고만.\n")
    block = Generate(llm=object(), cfg=cfg)                                        # llm 은 안 부름
    prompt_version, system_prompt, complex_instruction = block._pick_prompt(None)
    assert prompt_version == "config"
    assert system_prompt == f'짧게 답하라. 없으면 "{REFUSAL_TEXT}" 라고만.'       # 앞뒤 빈 줄 지움 · 거절 문장 넣음
    assert complex_instruction == PROMPTS["g2"][1]                                  # complex 를 비우면 g2 것
    assert block._pick_prompt("g4") == ("g4",) + PROMPTS["g4"]                                # 이번만 요청한 판(계산 유형 등)은 코드 판

    plain_block = Generate(llm=object(), cfg=GenerateConfig(prompt="g2"))           # 설정 글이 없으면 코드 판
    assert plain_block._pick_prompt(None) == ("g2",) + PROMPTS["g2"]


# config.toml 의 지금 글(g2)은 코드의 g2 와 글자까지 같다 — 27B 기준선 동작이 그대로인지
def test_config_toml_prompt_equals_g2():
    # [bong][2026-12-07] 기본 config.toml 이 qwen4 + q1 로 바뀌어 27B 판(config.qwen38.toml)으로 g2 를 확인
    import os
    import tomllib
    from arag_generate import PROMPTS, Generate, GenerateConfig

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(project_root, "config", "config.qwen38.toml")   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
    with open(config_path, "rb") as f:
        generate_config = tomllib.load(f)["generate"]                               # config.local.toml 은 빼고 원본만
    block = Generate(llm=object(), cfg=GenerateConfig(system_prompt=generate_config["system_prompt"],
                                                      complex_prompt=generate_config["complex_prompt"]))
    assert block._pick_prompt(None)[1:] == PROMPTS["g2"]


# [bong][2026-12-07] 기본 config.toml 은 qwen4 + q2 — q2 는 q1(덧붙이기 금지) + 다른 문서 섞기 · 언어 섞기 막기, complex 는 g2 와 같다
def test_config_toml_prompt_is_q2():
    import os
    import tomllib
    from arag_generate import PROMPTS, Generate, GenerateConfig

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(project_root, "config", "config.toml"), "rb") as f:   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
        config = tomllib.load(f)
    generate_config = config["generate"]
    block = Generate(llm=object(), cfg=GenerateConfig(system_prompt=generate_config["system_prompt"],
                                                      complex_prompt=generate_config["complex_prompt"]))
    prompt_name, system_text, complex_text = block._pick_prompt(None)

    assert prompt_name == "config"                                     # 코드 판이 아니라 설정 글을 씀
    assert "가장 앞 번호 근거의 문서를 따르라" in system_text           # q2 에만 있는 줄
    assert "{REFUSAL_TEXT}" not in system_text                         # 거절 문장 자리가 채워짐
    assert complex_text == PROMPTS["g2"][1]                            # complex 는 g2 그대로
    assert "8085" in config["llm"]["url"]                              # 기본 모델 = qwen4 서버


# 설정 글이 실제 LLM 메시지의 system 으로 들어간다
def test_config_prompt_used_in_messages():
    from arag_core import Evidence, LLMResult
    from arag_generate import Generate, GenerateConfig, GenerateInput

    class RecordingLLM:
        model_name = "fake"
        def __init__(self):
            self.messages_seen = []
        async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
            self.messages_seen.append(messages)
            return LLMResult(text="5일입니다 [E1]")

    llm = RecordingLLM()
    block = Generate(llm=llm, cfg=GenerateConfig(system_prompt="설정 프롬프트"))
    evidence = [Evidence(eid="E1", doc_id="d", doc_title="t", chunk_ids=["d:1"], text="휴가 5일", tokens=3)]
    asyncio.run(block.run(GenerateInput(question="휴가는?", evidence=evidence)))
    assert llm.messages_seen[0][0] == {"role": "system", "content": "설정 프롬프트"}


#======================================================================
# [bong][2026-12-07] 생성 속도 (TTFT · TPS) — 서버 timings 로 계산해 기록
#======================================================================

# mlx_vlm 처럼 timings 가 오면 TTFT = 요청~응답 − 생성 시간, TPS = 서버 값
def test_llm_speed_from_mlx_timings():
    from arag_adapters.llm import OpenAICompatLLM
    data = {"choices": [{"message": {"content": "안녕"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 13},
            "timings": {"prompt_ms": 405.9, "predicted_ms": 298.5, "predicted_per_second": 43.55, "cache_n": 0}}
    result = OpenAICompatLLM._to_result(data=data, service_ms=1250.3)
    assert result.ttft_ms == 951.8                 # 1250.3 − 298.5
    assert result.tps == 43.55
    assert result.prefill_ms == 405.9 and result.decode_ms == 298.5


# vLLM 처럼 timings 가 없으면 모르는 값은 None (0 으로 두지 않음)
def test_llm_speed_none_without_timings():
    from arag_adapters.llm import OpenAICompatLLM
    data = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    result = OpenAICompatLLM._to_result(data=data, service_ms=500.0)
    assert result.ttft_ms is None and result.tps is None and result.decode_ms is None


# 서버 TPS 가 없으면 출력 토큰 ÷ 생성 시간
def test_llm_speed_tps_fallback():
    from arag_adapters.llm import OpenAICompatLLM
    speed = OpenAICompatLLM._speed_from_timings(timings={"predicted_ms": 500.0}, service_ms=800.0, tokens_out=20)
    assert speed["tps"] == 40.0 and speed["ttft_ms"] == 300.0


# 생성 블록은 본 답(첫 호출)의 TTFT · TPS 를 남긴다 — 고쳐 쓰기 호출 값으로 덮지 않음
def test_generate_keeps_first_call_speed():
    class SpeedLLM:
        model_name = "fake"
        def __init__(self):
            self.calls = 0
        async def chat(self, messages, *, max_tokens, json_schema=None, thinking=False):
            self.calls += 1
            if self.calls == 1:
                return LLMResult(text="다음과 같이 如下 처리한다 [E1]", tokens_out=20, ttft_ms=900.0, tps=40.0)
            return LLMResult(text="다음과 같이 처리한다 [E1]", tokens_out=10, ttft_ms=100.0, tps=60.0)
    output = asyncio.run(Generate(llm=SpeedLLM()).run(GenerateInput(question="q", evidence=[make_evidence("E1")])))
    assert output.retried
    assert output.ttft_ms == 900.0 and output.tps == 40.0


#======================================================================
# [bong][2026-12-11] nav 예약 — 리랭커 상위에 없어도 남기고, 근거 상한 밖에 하나 더 얹음
#======================================================================

def make_nav_chunk(no:int, tokens:int=100)->ChunkRef:
    return ChunkRef(chunk_id=f'k_nav:f{no}:0', doc_id=f'k_nav:f{no}', doc_title="위키", no=0, section_id=None,
                    tokens=tokens, hash=f'n{no}', body_hash=f'nav{no}', text=f'[위키 > 파일]\n' + "가" * 400 + f'{no}')   # 끝 글자 = 번호 (FakeDecider 가 읽음)


# 리랭커가 nav 1위(점수 낮음)를 상위 밖으로 밀어도 끝에 붙고, pinned 에 적힘
def test_retrieve_pins_first_nav_hit():
    hits = [make_nav_chunk(1), make_chunk(5), make_nav_chunk(2), make_chunk(7), make_chunk(8)]
    block = Retrieve(embedder=FakeEmbedder(), search=FakeSearch(hits), reranker=FakeReranker(),
                     cfg=RetrieveConfig(top_k=2, pin_prefix="k_nav:", pin_count=1))
    output = asyncio.run(block.run(RetrieveInput(queries=["q"])))
    assert [hit.chunk_id for hit in output.hits] == ["d_a:8", "d_a:7", "k_nav:f1:0"]   # 상위 2 + 예약 1
    assert output.pinned == ["k_nav:f1:0"]                                              # 검색 순서 첫 nav = nav 1위
    assert output.hits[2].rank == 3

    # 예약을 안 쓰면 그대로
    plain = Retrieve(embedder=FakeEmbedder(), search=FakeSearch(hits), reranker=FakeReranker(), cfg=RetrieveConfig(top_k=2))
    plain_output = asyncio.run(plain.run(RetrieveInput(queries=["q"])))
    assert plain_output.pinned == [] and len(plain_output.hits) == 2


# 예약 근거는 근거 수 상한 밖에 얹고, parent_max_tokens 로 자르고, J2 문턱 아래면 버림
def test_analyze_pinned_on_top_of_limit():
    hits = [make_chunk(1, section_id=None), make_chunk(2, section_id=None, doc_id="d_b"), make_nav_chunk(3, tokens=3000)]
    decider = FakeDecider(p_by_text={"1": 0.9, "2": 0.8, "3": 0.5})
    block = Analyze(decider=decider, chunks=None, cfg=AnalyzeConfig(max_evidence=2, parent_max_tokens=1200))
    output = asyncio.run(block.run(AnalyzeInput(question="q", hits=hits, pinned_chunk_ids=["k_nav:f3:0"])))
    assert [item.chunk_ids for item in output.evidence] == [["d_a:1"], ["d_b:2"], ["k_nav:f3:0"]]   # 상한 2 + 예약 1
    assert output.evidence[2].eid == "E3"
    assert output.evidence[2].tokens == 1200                                           # 3000 → 1200 으로 자름
    assert len(output.evidence[2].text) < len(hits[2].text) / 2

    # 예약이 없으면 nav 는 보통 청크 — 상한 2 안에서만
    plain = asyncio.run(block.run(AnalyzeInput(question="q", hits=hits)))
    assert len(plain.evidence) == 2

    # J2 문턱(0.2) 아래면 예약이어도 버림
    low = Analyze(decider=FakeDecider(p_by_text={"1": 0.9, "2": 0.8, "3": 0.1}), chunks=None,
                  cfg=AnalyzeConfig(max_evidence=2))
    low_output = asyncio.run(low.run(AnalyzeInput(question="q", hits=hits, pinned_chunk_ids=["k_nav:f3:0"])))
    assert len(low_output.evidence) == 2

    # 앞 라운드에 이미 쓴 예약 청크는 다시 넣지 않음
    again = asyncio.run(block.run(AnalyzeInput(question="q", hits=hits, pinned_chunk_ids=["k_nav:f3:0"],
                                               used_chunk_ids=["k_nav:f3:0"])))
    assert len(again.evidence) == 2
