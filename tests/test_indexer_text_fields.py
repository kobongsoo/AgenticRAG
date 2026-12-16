#----------------------------------------------------------------------
# AR-009 색인 때 검색용 추가 필드 시험 — Indexer(text_field_maker=…) 로 색인하면 청크에 text_morph · text_bigram 이 들어감
# - 실제 파서 DLL · 로컬 MongoDB 가 있어야 함 (없으면 건너뜀), 임베딩은 가짜
# - 시험 DB : agentic_rag_test_ar009 (시험 앞뒤로 지움)
# - 실행 : .venv/bin/python -m pytest tests/test_indexer_text_fields.py -q
#----------------------------------------------------------------------
import asyncio
import hashlib
import importlib.util
import os
import shutil

import pytest
from pymongo import MongoClient

from arag_adapters import MongoIndexStore
from arag_adapters.text_variants import make_extra_text_fields
from arag_app.config import load_config
from arag_parse import DocParserWrapper, Indexer, IndexerConfig

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_DB = "agentic_rag_test_ar009"
MONGO_URI = "mongodb://127.0.0.1:27017/?directConnection=true"
SAMPLE_FILE = "dataset/회사문서/14.유형자산관리지침_19.03.29.doc"
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config.toml")


class FakeEmbedder:
    model_name = "fake-embed"
    dim = 1024

    # 글 → 결정적 벡터 (같은 글 = 같은 벡터)
    async def embed(self, texts:list)->list:
        vectors:list = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([(digest[index % len(digest)] - 128) / 128.0 for index in range(self.dim)])
        return vectors


#----------------------------------------------------------------------
# 시험 환경 확인 => 빈 글이면 준비됨, 아니면 건너뛸 이유
#----------------------------------------------------------------------
def environment_ready()->str:
    if importlib.util.find_spec("kiwipiepy") is None:
        return "kiwipiepy 미설치"
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        client.close()
    except Exception:
        return "MongoDB 없음"
    if not os.path.isfile(CONFIG_PATH):
        return "config/config.toml 없음"
    config = load_config(CONFIG_PATH)
    if not os.path.isfile(config["parser"]["lib_path"]):
        return "파서 라이브러리 없음"
    if not os.path.isfile(os.path.join(PROJECT_ROOT, SAMPLE_FILE)):
        return f"시험 문서 없음:{SAMPLE_FILE}"
    return ""


SKIP_REASON = environment_ready()
pytestmark = pytest.mark.skipif(SKIP_REASON != "", reason=SKIP_REASON)


def test_indexer_writes_extra_text_fields(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    shutil.copy(os.path.join(PROJECT_ROOT, SAMPLE_FILE), docs_dir)
    client = MongoClient(MONGO_URI)
    client.drop_database(TEST_DB)

    # [index].extra_text_fields = ['text_morph', 'text_bigram'] 일 때 cli 가 넘기는 함수와 같은 모양
    def text_field_maker(chunk_rows:list):
        make_extra_text_fields(chunk_rows=chunk_rows, field_names=["text_morph", "text_bigram"])

    async def run_once():
        config = load_config(CONFIG_PATH)
        parser = DocParserWrapper(lib_path=config["parser"]["lib_path"], binding_dir=config["parser"]["binding_dir"],
                                  min_version=config["parser"]["min_version"], chunk_options=config["parser"]["chunk"])
        store = MongoIndexStore(uri=MONGO_URI, db=TEST_DB)
        try:
            await store.ensure_schema(embed_dim=1024, wait=False)
            indexer = Indexer(parser=parser, embedder=FakeEmbedder(), store=store,
                              config=IndexerConfig(project_root=str(tmp_path), roots=["docs"]),
                              text_field_maker=text_field_maker)
            return await indexer.run()
        finally:
            parser.close()
            await store.aclose()

    try:
        summary = asyncio.run(run_once())
        assert summary["ok"] == 1
        chunks = list(client[TEST_DB].chunks.find({}, {"text": 1, "text_morph": 1, "text_bigram": 1}))
        assert len(chunks) > 0
        for chunk in chunks:
            assert "text_morph" in chunk and "text_bigram" in chunk
        joined_morph = " ".join(chunk["text_morph"] for chunk in chunks).split()
        assert "자산" in joined_morph                       # 유형자산관리지침 본문의 명사
    finally:
        client.drop_database(TEST_DB)
        client.close()
