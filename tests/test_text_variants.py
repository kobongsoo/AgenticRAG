#----------------------------------------------------------------------
# AR-009 BM25 분석기 변형 시험 — 바이그램 생성(한글만 · 한 글자 · 영문 · 숫자), Kiwi 형태소 필드,
#   변형별 인덱스 정의, _text_stage 질의 모양(nori 는 예전과 같음 · compound.should + boost), 평가 변형 이름
# - 실행 : .venv/bin/python -m pytest tests/test_text_variants.py -q
#----------------------------------------------------------------------
import importlib.util

import pytest

from arag_adapters import MongoSearchStore
from arag_adapters.text_variants import (KO_BIGRAM_ANALYZER, hangul_bigrams, make_extra_text_fields,
                                         text_variant_operator, variant_index_name, variant_text_definition)

BASE_DEFINITION = {"mappings": {"dynamic": False, "fields": {
    "text": {"type": "string", "analyzer": "lucene.korean"},
    "doc_title": {"type": "string", "analyzer": "lucene.korean"},
    "acl_groups": {"type": "token"}, "doc_id": {"type": "token"}}}}
HAS_KIWI = importlib.util.find_spec("kiwipiepy") is not None


def test_hangul_bigrams_only_hangul():
    assert hangul_bigrams("문서중앙화시스템의") == "문서 서중 중앙 앙화 화시 시스 스템 템의"
    # 영문 · 숫자 · 기호는 조각을 만들지 않고, 한 글자 한글 구간도 버림
    assert hangul_bigrams("MPower 3.0 법 연차휴가") == "연차 차휴 휴가"
    assert hangul_bigrams("") == ""
    # 띄어쓰기 변형도 같은 조각을 만듦 (연차 휴가 ⊂ 연차휴가)
    spaced = set(hangul_bigrams("연차 휴가").split())
    joined = set(hangul_bigrams("연차휴가").split())
    assert spaced <= joined


def test_bigram_analyzer_definition():
    assert KO_BIGRAM_ANALYZER["tokenizer"]["type"] == "regexCaptureGroup"
    token_filter = KO_BIGRAM_ANALYZER["tokenFilters"][0]
    assert token_filter["type"] == "nGram" and token_filter["minGram"] == 2 and token_filter["maxGram"] == 2
    assert token_filter["termNotInBounds"] == "omit"


def test_variant_definitions_keep_filter_fields():
    multi = variant_text_definition("nori+bigram", BASE_DEFINITION)
    fields = multi["mappings"]["fields"]
    assert fields["text"]["analyzer"] == "lucene.korean"
    assert fields["text"]["multi"]["bigram"]["analyzer"] == "ko_bigram"
    assert multi["analyzers"][0]["name"] == "ko_bigram"
    assert fields["acl_groups"] == {"type": "token"} and fields["doc_id"] == {"type": "token"}

    bigram = variant_text_definition("bigram", BASE_DEFINITION)
    assert bigram["mappings"]["fields"]["text"]["analyzer"] == "ko_bigram"

    kiwi = variant_text_definition("kiwi", BASE_DEFINITION)
    kiwi_fields = kiwi["mappings"]["fields"]
    assert "text" not in kiwi_fields and kiwi_fields["text_morph"]["analyzer"] == "lucene.whitespace"
    assert "acl_groups" in kiwi_fields

    # 원본 정의는 건드리지 않음
    assert BASE_DEFINITION["mappings"]["fields"]["text"] == {"type": "string", "analyzer": "lucene.korean"}
    assert variant_text_definition("nori", BASE_DEFINITION) == BASE_DEFINITION


def test_variant_index_names():
    assert variant_index_name("nori", "chunks_text") == "chunks_text"
    assert variant_index_name("nori+bigram", "chunks_text") == "chunks_text_multi"
    assert variant_index_name("kiwi", "chunks_text", {"kiwi": "my_morph"}) == "my_morph"
    with pytest.raises(AssertionError):
        variant_index_name("okt", "chunks_text")


def test_operator_shapes():
    nori = text_variant_operator("nori", "연차휴가")
    assert nori == {"must": [{"text": {"query": "연차휴가", "path": ["text", "doc_title"]}}]}
    mixed = text_variant_operator("nori+bigram", "연차휴가", {"nori": 1.0, "bigram": 0.5})
    assert mixed["minimumShouldMatch"] == 1
    nori_clause, bigram_clause = mixed["should"]
    assert nori_clause["text"]["score"]["boost"]["value"] == 1.0
    assert bigram_clause["text"]["score"]["boost"]["value"] == 0.5
    assert bigram_clause["text"]["path"][0] == {"value": "text", "multi": "bigram"}


def test_text_stage_nori_is_unchanged():
    # 기본(nori) $search 단계는 AR-009 전과 같은 모양이어야 함 (SC-005)
    store = MongoSearchStore(uri="mongodb://127.0.0.1:1/?serverSelectionTimeoutMS=10", db="x")
    stage = store._text_stage("숙박비 한도", ["all"], ["d_1"])
    assert stage == {"$search": {"index": "chunks_text", "compound": {
        "must": [{"text": {"query": "숙박비 한도", "path": ["text", "doc_title"]}}],
        "filter": [{"in": {"path": "acl_groups", "value": ["all"]}}, {"in": {"path": "doc_id", "value": ["d_1"]}}]}}}


def test_text_stage_variant_uses_variant_index():
    store = MongoSearchStore(uri="mongodb://127.0.0.1:1/?serverSelectionTimeoutMS=10", db="x",
                             text_variant="nori+bigram", text_weights={"nori": 1.0, "bigram": 0.3})
    stage = store._text_stage("연차휴가", ["all"], None)
    assert stage["$search"]["index"] == "chunks_text_multi"
    assert len(stage["$search"]["compound"]["should"]) == 2
    assert stage["$search"]["compound"]["filter"] == [{"in": {"path": "acl_groups", "value": ["all"]}}]


@pytest.mark.skipif(not HAS_KIWI, reason="kiwipiepy 미설치")
def test_kiwi_morph_fields_and_query():
    rows = [{"text": "문서중앙화시스템의 연차휴가 신청은 MPower에서"}, {"text": ""}]
    count = make_extra_text_fields(rows, ["text_morph", "text_bigram"])
    assert count == 2
    morphs = rows[0]["text_morph"].split()
    assert "연차" in morphs and "휴가" in morphs and "mpower" in morphs
    assert "의" not in morphs and "은" not in morphs           # 조사는 버림
    assert rows[1]["text_morph"] == "" and rows[1]["text_bigram"] == ""
    kiwi = text_variant_operator("kiwi", "연차휴가를 신청하려면")
    assert kiwi["must"][0]["text"]["path"] == "text_morph"
    assert "휴가" in kiwi["must"][0]["text"]["query"].split()


def test_eval_variant_overrides():
    from arag_app.evaluate import variant_overrides

    assert variant_overrides("hybrid_1_1+rerank") == {"mode": "hybrid", "weights": {"vec": 1.0, "txt": 1.0},
                                                      "use_rerank": True}
    mixed = variant_overrides("text@nori+bigram_0.5")
    assert mixed["text_variant"] == "nori+bigram" and mixed["text_weights"] == {"nori": 1.0, "bigram": 0.5}
    assert variant_overrides("hybrid_1_1@kiwi")["text_variant"] == "kiwi"
    with pytest.raises(AssertionError):
        variant_overrides("hybrid_1_1@okt")


def test_adaptive_rerank_config_defaults_off():
    from arag_app.pipeline import adaptive_rerank_config

    assert adaptive_rerank_config({})["enabled"] is False
    merged = adaptive_rerank_config({"retrieve": {"adaptive_rerank": {"rule": "vec_gap"}}},
                                    overrides={"retrieve": {"adaptive_rerank": {"enabled": True, "threshold": 0.01}}})
    assert merged == {"enabled": True, "rule": "vec_gap", "threshold": 0.01, "agree_k": 3, "agree_m": 2}


def test_search_detailed_skips_na_rank():
    # $rankFusion scoreDetails 는 한 갈래에만 나온 청크의 다른 갈래를 rank 'NA' 로 준다 → 그 갈래 목록에서 빼야 함
    import asyncio

    rows = [
        {"_id": "d:1", "doc_id": "d", "score": 0.0328, "text": "a",
         "score_details": {"details": [{"inputPipelineName": "txt", "rank": 1, "value": 8.7},
                                       {"inputPipelineName": "vec", "rank": 2, "value": 0.68}]}},
        {"_id": "d:2", "doc_id": "d", "score": 0.0164, "text": "b",
         "score_details": {"details": [{"inputPipelineName": "txt", "rank": "NA"},
                                       {"inputPipelineName": "vec", "rank": 1, "value": 0.69}]}},
    ]

    class FakeCursor:
        async def to_list(self):
            return [dict(row) for row in rows]

    class FakeCollection:
        async def aggregate(self, pipeline):
            assert pipeline[0]["$rankFusion"]["scoreDetails"] is True
            return FakeCursor()

    store = MongoSearchStore(uri="mongodb://127.0.0.1:1/?serverSelectionTimeoutMS=10", db="x")
    store.collection = FakeCollection()
    hits, branches = asyncio.run(store.search_detailed("q", [0.1], ["all"], limit=1))
    assert [hit.chunk_id for hit in hits] == ["d:1"]                 # RRF 순서 앞 limit 개
    assert [entry["chunk_id"] for entry in branches["vec"]] == ["d:2", "d:1"]   # 벡터 순위 순
    assert [entry["chunk_id"] for entry in branches["txt"]] == ["d:1"]          # 'NA' 는 빠짐
    assert len(branches["rrf"]) == 2
