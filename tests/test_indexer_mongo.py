#----------------------------------------------------------------------
# 증분 색인 통합 시험 — 실제 파서 + 실제 MongoDB + 가짜 임베딩 (A30 없이 돈다)
# - 확인 : 1) 처음 색인 → 모두 새로 임베딩
#          2) 다시 색인 → 모두 건너뜀, 임베딩 0
#          3) --force → 다시 자르지만 임베딩은 0건 (캐시) ← 1단계 완료 기준 (설계서 14장)
#          4) 파일 내용이 바뀌면 그 문서만 다시, 사라지면 지움
#          5) 실행 기록(index_jobs · index_events · spans)이 기록 DB 에 남음
# - 필요 : MongoDB(colima, 127.0.0.1:27017) · 파서 라이브러리 · 평가 문서(dataset/) — 없으면 건너뜀
# - 시험 DB : agentic_rag_test · agentic_rag_obs_test (끝나면 지움)
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests -q
#----------------------------------------------------------------------
import asyncio
import hashlib
import os
import shutil

import pytest
from pymongo import MongoClient

from arag_adapters import MongoIndexStore, MongoRecorder, ObsWriter, ensure_obs_schema
from arag_app.config import load_config
from arag_parse import DocParserWrapper, Indexer, IndexerConfig

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_DB = "agentic_rag_test"
TEST_OBS_DB = "agentic_rag_obs_test"
MONGO_URI = "mongodb://127.0.0.1:27017/?directConnection=true"

# 형식이 다른 작은 문서 3개 (doc · hwp(평문 폴백) · pdf)
SAMPLE_FILES = [
    "dataset/회사문서/14.유형자산관리지침_19.03.29.doc",          # [bong][2026-12-05] 폴더 이름 doc → 회사문서
    "dataset/회사문서_방해문서/110930(개인정보보호과)개인정보보호법_전면시행.hwp",   # [bong][2026-12-05] doc1 → 회사문서_방해문서
    "dataset/회사문서_방해문서/SPRI_AI_Brief_2023년12월호_F.pdf",
]


#######################################################################################################
# 가짜 임베딩 — 글 지문으로 정해지는 1024차원 벡터, 몇 개를 임베딩했는지 센다
#######################################################################################################
class FakeEmbedder:
    model_name = "fake-embed"
    dim = 1024

    def __init__(self):
        self.calls = 0          # embed 호출 수
        self.texts = 0          # 임베딩한 글 수

    #------------------------------------------------------------------
    # 글 → 결정적 벡터 (같은 글 = 같은 벡터)
    # -in : texts = ['글1', …]
    # -out: vectors:list
    #------------------------------------------------------------------
    async def embed(self, texts:list)->list:
        self.calls += 1
        self.texts += len(texts)
        vectors:list = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vector:list = []
            for index in range(self.dim):
                vector.append((digest[index % len(digest)] - 128) / 128.0)
            vectors.append(vector)
        return vectors


#----------------------------------------------------------------------
# MongoDB · 파서 · 문서가 있는지 => 없으면 이 파일 시험 전체를 건너뜀
#----------------------------------------------------------------------
def environment_ready()->str:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        client.close()
    except Exception:
        return "MongoDB 없음"
    config = load_config(os.path.join(PROJECT_ROOT, "config", "config.toml"))   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
    if not os.path.isfile(config["parser"]["lib_path"]):
        return "파서 라이브러리 없음"
    for rel_path in SAMPLE_FILES:
        if not os.path.isfile(os.path.join(PROJECT_ROOT, rel_path)):
            return f"시험 문서 없음:{rel_path}"
    return ""


SKIP_REASON = environment_ready()
pytestmark = pytest.mark.skipif(SKIP_REASON != "", reason=SKIP_REASON)


#----------------------------------------------------------------------
# 시험 폴더 · DB 준비 => tmp/docs 에 시험 문서 3개를 복사, 시험 DB 를 비움
#----------------------------------------------------------------------
@pytest.fixture
def workspace(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    for rel_path in SAMPLE_FILES:
        shutil.copy(os.path.join(PROJECT_ROOT, rel_path), docs_dir)

    client = MongoClient(MONGO_URI)
    client.drop_database(TEST_DB)
    client.drop_database(TEST_OBS_DB)
    yield tmp_path
    client.drop_database(TEST_DB)
    client.drop_database(TEST_OBS_DB)
    client.close()


#----------------------------------------------------------------------
# 색인 한 번 돌리기 (부품을 매번 새로 만들어 실제 CLI 와 같게)
# -in : project_root = 시험 폴더, embedder = FakeEmbedder, force = True/False
# -out: summary:dict
#----------------------------------------------------------------------
async def run_once(project_root, embedder, force:bool=False)->dict:
    config = load_config(os.path.join(PROJECT_ROOT, "config", "config.toml"))   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
    parser = DocParserWrapper(lib_path=config["parser"]["lib_path"], binding_dir=config["parser"]["binding_dir"],
                              min_version=config["parser"]["min_version"], chunk_options=config["parser"]["chunk"])
    store = MongoIndexStore(uri=MONGO_URI, db=TEST_DB)
    writer = ObsWriter(uri=MONGO_URI, db=TEST_OBS_DB, spool_dir=str(project_root / "logs"))
    ensure_obs_schema(writer.db)
    recorder = MongoRecorder(writer=writer, level="summary")

    try:
        await store.ensure_schema(embed_dim=embedder.dim, wait=False)
        indexer = Indexer(parser=parser, embedder=embedder, store=store, recorder=recorder,
                          config=IndexerConfig(project_root=str(project_root), roots=["docs"], force=force))
        summary = await indexer.run()
    finally:
        parser.close()
        await store.aclose()
        recorder.close()
    return summary


# 1단계 완료 기준: 다시 색인할 때 임베딩 0건
def test_incremental_index(workspace):
    embedder = FakeEmbedder()

    # 1) 처음 — 3개 모두 색인, 청크 수 + 카드 3개만큼 새로 임베딩
    first = asyncio.run(run_once(workspace, embedder))
    assert first["ok"] == 3 and first["failed"] == 0
    assert first["embed_new"] > 0
    assert first["embed_cache_hits"] <= first["chunks"]     # 문서 안에 같은 글 청크가 있으면 캐시 적중이 조금 생김
    first_texts = embedder.texts

    client = MongoClient(MONGO_URI)
    db = client[TEST_DB]
    assert db.documents.count_documents({}) == 3
    assert db.chunks.count_documents({}) == first["chunks"]
    assert db.chunks.count_documents({"embedding": {"$exists": False}}) == 0
    hwp_doc = db.documents.find_one({"format": "legacy"})
    assert hwp_doc is not None and hwp_doc["counts"]["sections"] == 0      # 평문 폴백은 절이 없다

    # 2) 다시 — 모두 건너뜀, 임베딩 호출 없음
    second = asyncio.run(run_once(workspace, embedder))
    assert second["skipped"] == 3 and second["ok"] == 0
    assert embedder.texts == first_texts

    # 3) force — 다시 자르지만 임베딩은 모두 캐시
    third = asyncio.run(run_once(workspace, embedder, force=True))
    assert third["ok"] == 3
    assert third["embed_new"] == 0
    assert third["embed_cache_hits"] == third["chunks"]
    assert embedder.texts == first_texts

    # 4) 한 문서를 바꾸고(뒤에 바이트 추가 → 지문만 바뀜) 한 문서를 지움
    docs_dir = workspace / "docs"
    pdf_path = docs_dir / os.path.basename(SAMPLE_FILES[2])
    with open(pdf_path, "ab") as f:
        f.write(b"\n%changed\n")
    os.remove(docs_dir / os.path.basename(SAMPLE_FILES[1]))
    fourth = asyncio.run(run_once(workspace, embedder))
    assert fourth["ok"] == 1 and fourth["skipped"] == 1 and fourth["removed"] == 1
    assert fourth["embed_new"] == 0                         # 글은 그대로라 캐시
    assert db.documents.count_documents({}) == 2
    assert db.chunks.count_documents({"format": "legacy"}) == 0

    # 5) 실행 기록
    obs_db = client[TEST_OBS_DB]
    assert obs_db.index_jobs.count_documents({}) == 4
    assert obs_db.index_events.count_documents({"status": "removed"}) == 1
    assert obs_db.spans.count_documents({"name": "parse"}) == 3 + 3 + 1
    client.close()
