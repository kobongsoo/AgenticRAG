#----------------------------------------------------------------------
# AR-009 리랭커 생략 규칙 시험 — 규칙 4종 판정(합성 갈래 정보), 블록의 생략 동작 · span 기록,
#   후보 내보내기(keep_branches), 모의 실험(rerank_sim) 점수 계산
# - 실행 : .venv/bin/python -m pytest tests/test_rerank_skip.py -q
#----------------------------------------------------------------------
import asyncio
from contextlib import contextmanager

from arag_core import ChunkRef
from arag_retrieve import Retrieve, RetrieveConfig, RetrieveInput, rerank_skip_decision


#----------------------------------------------------------------------
# 시험용 갈래 정보 만들기
# -in : vec = [(chunk_id, score)], txt = [(chunk_id, score)], rrf = [(chunk_id, score)]
#----------------------------------------------------------------------
def make_branches(vec:list, txt:list, rrf:list)->dict:
    branches:dict = {"vec": [], "txt": [], "rrf": []}
    for position, (chunk_id, score) in enumerate(vec):
        branches["vec"].append({"chunk_id": chunk_id, "rank": position + 1, "score": score})
    for position, (chunk_id, score) in enumerate(txt):
        branches["txt"].append({"chunk_id": chunk_id, "rank": position + 1, "score": score})
    for chunk_id, score in rrf:
        branches["rrf"].append({"chunk_id": chunk_id, "score": score})
    return branches


AGREE = make_branches(vec=[("a", 0.80), ("b", 0.74), ("c", 0.73)],
                      txt=[("a", 9.0), ("b", 7.0), ("d", 5.0)],
                      rrf=[("a", 2 / 61), ("b", 2 / 62), ("c", 1 / 63)])
DISAGREE = make_branches(vec=[("a", 0.70), ("b", 0.695), ("c", 0.69)],
                         txt=[("x", 9.0), ("y", 7.0), ("z", 5.0)],
                         rrf=[("a", 1 / 61), ("x", 1 / 61), ("b", 1 / 62)])


def test_rrf_gap_relative():
    # 두 갈래 모두 1 · 2위 → (2/61 − 2/62)/(2/61) ≈ 0.016 → 0.15 문턱이면 생략 안 함
    skip, reason = rerank_skip_decision(AGREE, rule="rrf_gap", threshold=0.15)
    assert skip is False
    assert abs(reason["value"] - (1 - 61 / 62)) < 1e-9
    # 1위 · 2위 점수가 같으면 차이 0
    skip, reason = rerank_skip_decision(DISAGREE, rule="rrf_gap", threshold=0.0)
    assert skip is True and reason["value"] == 0.0


def test_vec_gap():
    skip, reason = rerank_skip_decision(AGREE, rule="vec_gap", threshold=0.05)
    assert skip is True and abs(reason["value"] - 0.06) < 1e-9
    skip, _ = rerank_skip_decision(DISAGREE, rule="vec_gap", threshold=0.05)
    assert skip is False


def test_branch_agree():
    skip, reason = rerank_skip_decision(AGREE, rule="branch_agree", threshold=0.0, agree_k=3, agree_m=2)
    assert skip is True and reason["overlap"] == 2
    skip, _ = rerank_skip_decision(AGREE, rule="branch_agree", threshold=0.0, agree_k=3, agree_m=3)
    assert skip is False
    skip, reason = rerank_skip_decision(DISAGREE, rule="branch_agree", threshold=0.0, agree_k=3, agree_m=1)
    assert skip is False and reason["overlap"] == 0


def test_vec_gap_and_agree_needs_both():
    skip, _ = rerank_skip_decision(AGREE, rule="vec_gap_and_agree", threshold=0.05, agree_k=3, agree_m=2)
    assert skip is True
    skip, _ = rerank_skip_decision(AGREE, rule="vec_gap_and_agree", threshold=0.10, agree_k=3, agree_m=2)
    assert skip is False                        # 차이 0.06 < 0.10
    skip, _ = rerank_skip_decision(DISAGREE, rule="vec_gap_and_agree", threshold=0.0, agree_k=3, agree_m=1)
    assert skip is False                        # 갈래 불일치


def test_missing_branches_never_skip():
    skip, reason = rerank_skip_decision(None, rule="vec_gap", threshold=0.0)
    assert skip is False and "note" in reason
    skip, _ = rerank_skip_decision({"vec": [{"chunk_id": "a", "rank": 1, "score": 0.9}], "txt": [], "rrf": []},
                                   rule="vec_gap", threshold=0.0)
    assert skip is False                        # 벡터 후보 1개뿐


#======================================================================
# 블록 동작
#======================================================================
def make_chunk(no:int, body_hash:str="")->ChunkRef:
    return ChunkRef(chunk_id=f'd_a:{no}', doc_id="d_a", doc_title="규정", no=no, section_id=1, path=[],
                    tokens=10, hash=f'h{no}', body_hash=body_hash or f'b{no}', text=f'본문{no}')


class FakeEmbedder:
    model_name = "fake"
    dim = 2

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class DetailedSearch:
    # search_detailed 가 있는 검색 저장소 (MongoSearchStore 흉내)
    def __init__(self, hits:list, branches:dict):
        self.hits = hits
        self.branches = branches
        self.detailed_calls = 0
        self.plain_calls = 0

    async def search(self, query_text, query_vector, groups, *, doc_ids=None, limit=30, mode=None):
        self.plain_calls += 1
        return [hit.model_copy() for hit in self.hits[:limit]]

    async def search_detailed(self, query_text, query_vector, groups, *, doc_ids=None, limit=30, mode=None):
        self.detailed_calls += 1
        return [hit.model_copy() for hit in self.hits[:limit]], self.branches


class CountingReranker:
    model_name = "fake"

    def __init__(self):
        self.calls = 0

    async def rerank(self, query, texts):
        self.calls += 1
        return [float(text[-1]) for text in texts]      # 끝 번호가 클수록 높음 → 순서 뒤집힘


class SpanRecorder:
    # recorder.span(...) 이 넘기는 span.set(...) 값을 모아 둠
    def __init__(self):
        self.outputs:list = []

    @contextmanager
    def span(self, name, **kwargs):
        recorder = self

        class Span:
            def set(self, **fields):
                if "output" in fields:
                    recorder.outputs.append(fields["output"])
        yield Span()


def test_block_skips_rerank_when_rule_matches():
    hits = [make_chunk(1), make_chunk(2), make_chunk(3)]
    search = DetailedSearch(hits=hits, branches=AGREE)
    reranker = CountingReranker()
    recorder = SpanRecorder()
    cfg = RetrieveConfig(top_k=2, adaptive_rerank=True, skip_rule="vec_gap", skip_threshold=0.05)
    block = Retrieve(embedder=FakeEmbedder(), search=search, reranker=reranker, cfg=cfg, recorder=recorder)
    output = asyncio.run(block.run(RetrieveInput(queries=["q"])))

    assert output.rerank_skipped is True
    assert reranker.calls == 0                                       # 리랭커를 부르지 않음
    assert [hit.chunk_id for hit in output.hits] == ["d_a:1", "d_a:2"]   # 검색(RRF) 순서 그대로
    assert output.skip_reason["rule"] == "vec_gap"
    assert recorder.outputs[-1]["rerank_skipped"] is True              # span 에 생략 · 사유
    assert recorder.outputs[-1]["skip_reason"]["value"] is not None
    assert "rerank" in recorder.outputs[-1]["timings_ms"]
    assert output.branches is None                                     # keep_branches 꺼져 있으면 안 담음


def test_block_reranks_when_rule_fails():
    hits = [make_chunk(1), make_chunk(2), make_chunk(3)]
    reranker = CountingReranker()
    cfg = RetrieveConfig(top_k=2, adaptive_rerank=True, skip_rule="vec_gap", skip_threshold=0.05)
    block = Retrieve(embedder=FakeEmbedder(), search=DetailedSearch(hits=hits, branches=DISAGREE),
                     reranker=reranker, cfg=cfg)
    output = asyncio.run(block.run(RetrieveInput(queries=["q"])))
    assert output.rerank_skipped is False
    assert reranker.calls == 1
    assert [hit.chunk_id for hit in output.hits] == ["d_a:3", "d_a:2"]   # 리랭커 순서


def test_default_config_unchanged():
    # 기본(생략 끔)은 search_detailed 를 부르지 않고, 출력에 갈래 정보도 없다 (SC-005)
    hits = [make_chunk(1), make_chunk(2), make_chunk(3)]
    search = DetailedSearch(hits=hits, branches=AGREE)
    reranker = CountingReranker()
    recorder = SpanRecorder()
    block = Retrieve(embedder=FakeEmbedder(), search=search, reranker=reranker,
                     cfg=RetrieveConfig(top_k=2), recorder=recorder)
    output = asyncio.run(block.run(RetrieveInput(queries=["q", "q2"])))
    assert search.detailed_calls == 0 and search.plain_calls == 2
    assert reranker.calls == 1 and output.rerank_skipped is False and output.skip_reason is None
    assert output.branches is None and output.candidate_rows == []
    assert "rerank_skipped" not in recorder.outputs[-1]


def test_keep_branches_dumps_candidates_with_rerank_scores():
    hits = [make_chunk(1), make_chunk(2), make_chunk(3, body_hash="b1")]
    search = DetailedSearch(hits=hits, branches=AGREE)
    cfg = RetrieveConfig(top_k=10, keep_branches=True)
    block = Retrieve(embedder=FakeEmbedder(), search=search, reranker=CountingReranker(), cfg=cfg)
    output = asyncio.run(block.run(RetrieveInput(queries=["q", "q2"])))
    assert search.detailed_calls == 1 and search.plain_calls == 1   # 주 질의만 상세
    assert output.branches == AGREE
    ids = [row["chunk_id"] for row in output.candidate_rows]
    assert ids == ["d_a:1", "d_a:2", "d_a:3"]                         # 검색 순서
    scores = [row["rerank_score"] for row in output.candidate_rows]
    assert scores == [1.0, 2.0, 3.0]
    # 같은 본문(b1) 은 리랭커 1위(d_a:3) 하나만
    assert [hit.chunk_id for hit in output.hits] == ["d_a:3", "d_a:2"]


#======================================================================
# 모의 실험 (rerank_sim)
#======================================================================
def test_ranked_lists_and_simulate():
    from arag_app.rerank_sim import ranked_lists, simulate_rows

    config = {"eval": {"doc_prefix": "dataset/", "distractor_prefix": "dataset/방해/"}}
    item = {"id": "A1", "doc_paths": ["doc/정답.doc"], "evidence": [{"quote": "정답근거"}]}
    candidates = [
        {"chunk_id": "x:1", "doc_id": "x", "path": "dataset/방해/잡음.doc", "body_hash": "b1", "text": "잡음",
         "rerank_score": 0.1},
        {"chunk_id": "g:1", "doc_id": "g", "path": "dataset/doc/정답.doc", "body_hash": "b2", "text": "정답근거 있음",
         "rerank_score": 0.9},
    ]
    row = {"id": "A1", "set": "v2", "top_k": 1, "candidates": candidates, "timings_ms": {"rerank": 300.0},
           "vec": [{"chunk_id": "x:1", "rank": 1, "score": 0.9}, {"chunk_id": "g:1", "rank": 2, "score": 0.5}],
           "txt": [{"chunk_id": "g:1", "rank": 1, "score": 5.0}], "rrf": [{"chunk_id": "x:1", "score": 0.02}]}

    reranked, search_order = ranked_lists(row)
    assert [entry["chunk_id"] for entry in reranked] == ["g:1"]
    assert [entry["chunk_id"] for entry in search_order] == ["x:1"]

    grid = [("vec_gap", 0.1, 3, 2), ("vec_gap", 0.5, 3, 2)]
    results = simulate_rows(rows=[row], items_by_id={"A1": item}, config=config, grid=grid)
    skipped, kept = results
    assert skipped["skip_rate"] == 1.0                    # 차이 0.4 ≥ 0.1 → 생략
    assert skipped["evidence_loss"] == -1.0               # 정답 근거를 잃음
    assert skipped["saved_ms"] == 300.0
    assert kept["skip_rate"] == 0.0 and kept["evidence_loss"] == 0.0
