#----------------------------------------------------------------------
# AgenticRAG 명령줄 (CLI) — 1단계: 색인 · 색인 현황 · 기록 예비 파일 다시 넣기
# - 실행 : cd AgenticRAG
#          .venv/bin/python -m arag_app index                 # 증분 색인 (config.toml [index].roots)
#          .venv/bin/python -m arag_app index --force         # 모두 다시 (임베딩은 캐시로)
#          .venv/bin/python -m arag_app index --root dataset/doc --no-prune
#          .venv/bin/python -m arag_app --db agentic_rag_okf index-okf --mode okf     # [bong][2026-12-09] OKF 번들 색인
#          .venv/bin/python -m arag_app build-okf [--no-llm]                          # [bong][2026-12-10] OKF 번들 만들기 (DLL)
#          .venv/bin/python -m arag_app status                # 문서 · 청크 수, 실패 문서
#          .venv/bin/python -m arag_app obs replay-spool      # MongoDB 장애 때 쌓인 logs/obs-*.jsonl 넣기
#          [bong][2026-12-01] 2단계
#          .venv/bin/python -m arag_app ask "부장 출장 숙박비 한도는?"
#          [bong][2026-12-07] 대화형 — 앞 대화를 이어 가며 계속 묻기 (/new 새 대화, /detail 자세히, /quit 끝)
#          .venv/bin/python -m arag_app chat --mode auto --no-obs
#          .venv/bin/python -m arag_app eval run --set v2 --name base        # 평가셋 돌리기 (이어서 가능)
#          .venv/bin/python -m arag_app eval report --name base
#          .venv/bin/python -m arag_app eval search --set mismatch --name s_mm # 검색 방식 비교
#          .venv/bin/python -m arag_app eval packets --name base              # AC 판정 묶음
#          .venv/bin/python -m arag_app eval score --name base                # AC 점수
#          [bong][2026-12-02] 온톨로지 1단계 (온톨로지통합 설계서 5.5)
#          .venv/bin/python -m arag_app --db agentic_rag_onto onto build [--force] [--doc 경조사] [--llm small]
#          .venv/bin/python -m arag_app --db agentic_rag_onto onto status | show 대표이사 | export --out eval/kg/kg.jsonl
# - 공통 옵션 : --config 경로 (default=./config.toml), --db 서비스 DB 이름 바꾸기
#----------------------------------------------------------------------
import argparse
import asyncio
import json
import os
import sys
import time

# [bong][2026-12-07] chat 명령에서 input() 에 방향키 · 지난 질문 불러오기(↑)를 쓰려고 — 가져오기만 해도 켜짐 (Windows 에는 없을 수 있음)
try:
    import readline     # noqa: F401
except ImportError:
    pass

from pymongo import MongoClient     # pip install pymongo

from arag_adapters import BgeEmbedder, MongoIndexStore, MongoRecorder, ObsWriter, ensure_obs_schema, replay_spool
from arag_core.recorder import NOOP_RECORDER
from arag_parse import DocParserWrapper, Indexer, IndexerConfig

from .config import DEFAULT_CONFIG_NAME, load_config
from .evaluate import make_packets, report, run_eval, run_search_compare, score_ac   # [bong][2026-12-01] 2단계 평가
from .evaluate import run_eval_nav     # [bong][2026-12-09] OKF 목차 · 링크 탐색 평가 (okf_nav)
from .evaluate import SET_NAMES     # [bong][2026-12-01] 평가셋 이름 (온톨로지 평가셋 onto 추가)
from .kgbuild import run_build, run_export, run_show, run_status as run_onto_status   # [bong][2026-12-02] 온톨로지 구축
from .pipeline import Pipeline


#----------------------------------------------------------------------
# 기록기 만들기 => [obs].level 이 off 여도 runs(index_jobs) 는 남긴다. --no-obs 면 아예 안 남김
# -in : config = 설정 dict
# -in : enabled = False 면 NoopRecorder
# -out: recorder
#----------------------------------------------------------------------
def make_recorder(config:dict, enabled:bool):
    if not enabled:
        return NOOP_RECORDER

    obs_config = config["obs"]
    writer = ObsWriter(uri=obs_config["uri"], db=obs_config["db"], spool_dir=obs_config["spool_dir"],
                       flush_sec=obs_config["flush_sec"], flush_batch=obs_config["flush_batch"],
                       queue_max=obs_config["queue_max"])
    try:
        ensure_obs_schema(writer.db, retention_days=obs_config["retention_days"],
                          metrics_retention_days=obs_config["metrics_retention_days"])
    except Exception as e:
        # 기록 DB 가 안 돼도 색인은 한다 (기록은 예비 파일로 감)
        print(f'[error]make_recorder=>기록 DB 준비 실패, 예비 파일로 씀:{type(e).__name__}')

    return MongoRecorder(writer=writer, level=obs_config["level"])


#----------------------------------------------------------------------
# index 명령 => 파서 · 임베딩 · 저장소 · 기록기를 만들어 색인기에 넣고 돌린다 (조립)
# -in : config = 설정 dict, args = 명령줄 인자
# -out: exit_code:int = 0=성공, 1=실패 문서 있음
#----------------------------------------------------------------------
async def run_index(config:dict, args, roots_override:list|None=None, make_indexer=None)->int:
    # [bong][2026-12-09] roots_override · make_indexer : OKF 색인(index-okf)이 폴더 목록과 색인기만 바꿔 같은 조립을 쓴다
    print('=' * 80)
    start_time = time.time()

    # 1) 설정에서 색인 대상 · 옵션
    index_config = config["index"]
    roots = index_config["roots"]
    if getattr(args, "root", None):
        roots = args.root                       # 명령줄로 준 폴더만
    if roots_override is not None:
        roots = roots_override                  # [bong][2026-12-09] OKF 펼친 폴더 + 함께 넣을 폴더
    indexer_config = IndexerConfig(
        project_root=config["_root"],
        roots=roots,
        acl_rules=index_config.get("acl", {}),
        default_groups=index_config.get("default_groups", ["all"]),
        card_chars=index_config.get("card_chars", 300),
        prune=index_config.get("prune", True) and not args.no_prune,
        force=args.force,
    )

    # 2) 부품 만들기 (포트 구현)
    recorder = make_recorder(config=config, enabled=not args.no_obs)
    parser = DocParserWrapper(
        lib_path=config["parser"]["lib_path"],
        binding_dir=config["parser"]["binding_dir"],
        min_version=config["parser"]["min_version"],
        chunk_options=config["parser"]["chunk"],
        ocr_options={"enabled": True, "mode": config["parser"].get("ocr_mode", "inline")},
    )
    embed_config = config["embed"]
    embedder = BgeEmbedder(url=embed_config["url"], model=embed_config["model"], dim=embed_config["dim"],
                           batch=embed_config["batch"], timeout_sec=embed_config["timeout_sec"], recorder=recorder)
    mongo_config = config["mongo"]
    store = MongoIndexStore(uri=mongo_config["uri"], db=mongo_config["db"],
                            vector_index=mongo_config["vector_index"], text_index=mongo_config["text_index"],
                            text_analyzer=mongo_config["text_analyzer"])

    print(f'*파서:{parser.version_text}')
    print(f'*청킹 옵션 지문:{parser.options_hash}  임베딩:{embedder.model_name}  DB:{mongo_config["db"]}')
    print(f'*폴더:{roots}  force:{args.force}  prune:{indexer_config.prune}')

    summary = None
    try:
        # 3) 컬렉션 · 인덱스 준비 → 색인
        await store.ensure_schema(embed_dim=embedder.dim, wait=False)
        if make_indexer is None:
            indexer = Indexer(parser=parser, embedder=embedder, store=store, config=indexer_config, recorder=recorder)
        else:
            # [bong][2026-12-09] OKF 색인기 (arag_okf.OkfIndexer) — 문서 id · 제목 · 추가 필드만 다름
            indexer = make_indexer(parser=parser, embedder=embedder, store=store, config=indexer_config, recorder=recorder)
        summary = await indexer.run()

        # 4) 검색 인덱스가 새 청크를 따라올 때까지 (mongot 는 비동기로 따라온다)
        await store.wait_search_ready()
        counts = await store.counts()
    finally:
        parser.close()
        await embedder.aclose()
        await store.aclose()
        recorder.close()

    # 5) 결과 출력
    elapsed_time = "{:.1f}".format(time.time() - start_time)
    print('-' * 80)
    print(f'*job:{summary["job_id"]}')
    print(f'*파일 {summary["files"]}개 → 색인 {summary["ok"]} · 건너뜀 {summary["skipped"]} · 실패 {summary["failed"]}'
          f' · 지움 {summary["removed"]}')
    print(f'*새 청크 {summary["chunks"]}개 · 임베딩 새로 {summary["embed_new"]} · 캐시 {summary["embed_cache_hits"]}')
    print(f'*단계 합(ms):{summary["timings_ms"]}')
    print(f'*DB:{counts}')
    print(f'*전체 {elapsed_time}초')
    # [bong][2026-12-01] 임베딩 서버 문제로 중간에 멈췄으면 알린다
    if summary.get("aborted"):
        print(f'[error]색인 중단:{summary["aborted"]} — 서버를 확인하고 다시 실행하면 이어서 한다(된 문서는 건너뜀)')
    print('=' * 80)

    if summary.get("aborted"):
        return 2
    if summary["failed"] > 0:
        return 1
    return 0


#----------------------------------------------------------------------
# [bong][2026-12-09] index-okf 명령 => OKF 번들을 펼쳐서 색인 (OKF 설계서 5장)
# - okf    : 번들 개념(조항 · 지원 제도 · 용어 …) + [okf].extra_roots (방해 문서)
# - hybrid : 원본 파일 청크([index].roots) + 번들의 LLM 개념(Benefit · Term · Procedure · Role)만
# -in : config = 설정 dict, args = 명령줄 인자 (mode · force · no_prune · no_obs)
# -out: exit_code:int
#----------------------------------------------------------------------
#------------------------------------------------------------------
# OKF 번들 색인 (index-okf)
#=> OKF 번들의 개념을 평범한 .md 로 펼친 뒤, 기존 증분 색인기로 MongoDB 에 넣는다.
#    [bong][2026-12-10] 번들 읽기는 OKF-WikiBuilder DLL(okfb_read_bundle)로, --build 면 먼저 DLL 로 번들을 만든다.
#    1) (--build) build-okf 와 같은 빌드
#    2) 번들마다 펼치기 (export_bundle)
#    3) 색인 폴더 정하기 → run_index
#
# -in: config = 설정 dict
# -in: args   = 명령줄 인자 (mode · build · no_llm · force · no_prune · no_obs)
#
# -out: exit_code = 0 성공, 1 실패 문서 있음, 2 색인 중단 또는 빌드 실패
# -out: error = DLL 을 못 찾으면 OkfbError / ImportError 전파
#------------------------------------------------------------------
async def run_index_okf(config:dict, args)->int:
    from arag_okf.export import DEFAULT_TYPES, LLM_TYPES, export_bundle
    from arag_okf.indexer import OkfIndexer
    from arag_okf.okfdll import configure_from_config, dll_version

    # [bong][2026-12-10] DLL 위치를 [okf.dll] 로 맞추고, 원하면 번들부터 다시 만든다
    configure_from_config(config)
    if getattr(args, "build", False):
        build_code = run_build_okf(config=config, args=args)
        if build_code != 0:
            return 2
    print(f'*OKF DLL:{dll_version()}')

    okf_config = config.get("okf", {})
    mode = args.mode or okf_config.get("mode", "okf")
    assert mode in ("okf", "hybrid"), f'mode is wrong:{mode}'
    project_root = config["_root"]
    stage_root_rel = okf_config.get("stage_root", "dataset/_okf_stage")
    stage_root = os.path.join(project_root, stage_root_rel)

    # 1) 번들 펼치기
    options = dict(okf_config)
    options["types"] = LLM_TYPES if mode == "hybrid" else okf_config.get("types", DEFAULT_TYPES)
    staged:dict = {}
    bundle_names:list = []
    for bundle_path in okf_config.get("bundles", []):
        bundle_root = os.path.normpath(os.path.join(project_root, bundle_path))
        bundle_name = os.path.basename(bundle_root)
        bundle_staged = export_bundle(bundle_root=bundle_root, bundle_name=bundle_name, stage_root=stage_root,
                                      options=options)
        staged.update(bundle_staged)
        bundle_names.append(bundle_name)
        print(f'*번들:{bundle_name} → 개념 {len(bundle_staged)}개 펼침 ({stage_root_rel}/{bundle_name}, 모드 {mode})')

    # 2) 색인 폴더 = 펼친 폴더 + (okf: extra_roots | hybrid: [index].roots)
    roots = [f'{stage_root_rel}/{name}' for name in bundle_names]
    if mode == "hybrid":
        roots += list(config["index"]["roots"])
    else:
        roots += list(okf_config.get("extra_roots", []))

    def make_indexer(parser, embedder, store, config, recorder):
        return OkfIndexer(parser=parser, embedder=embedder, store=store, config=config, staged=staged,
                          bundle_names=bundle_names, recorder=recorder)

    return await run_index(config=config, args=args, roots_override=roots, make_indexer=make_indexer)


#------------------------------------------------------------------
# [bong][2026-12-10] OKF 번들 빌드 옵션 만들기
#=> config [okf.build] 와 다른 절의 값을 모아 DLL 열기 옵션(dict)으로 만든다.
#    1) [okf.build.options] 를 그대로 바탕으로 씀 (DLL 옵션 키 그대로)
#    2) sdp.lib 이 없으면 [parser].lib_path (같은 struct_docparse DLL)
#    3) llm 이 없으면 [llm] url · model (qwen4)
#    4) --no-llm 이면 규칙 모드 · 요약 끔 (LLM 서버 없이 원문 구조만)
#
# -in: config = 설정 dict
# -in: no_llm = True 면 LLM 을 부르지 않음 (기본 False)
#
# -out: options = DLL 열기 옵션 dict
# -out: error = 예외 없음
#------------------------------------------------------------------
def okf_build_options(config:dict, no_llm:bool=False)->dict:
    import copy

    build_config = config.get("okf", {}).get("build", {})
    options = copy.deepcopy(build_config.get("options", {}))

    # 파서는 색인과 같은 struct_docparse 를 쓴다 (판이 다르면 원문 블록이 달라질 수 있어서)
    sdp_options = options.setdefault("sdp", {})
    if not sdp_options.get("lib") and config.get("parser", {}).get("lib_path"):
        sdp_options["lib"] = os.path.normpath(os.path.join(config["_root"], config["parser"]["lib_path"]))

    # LLM 은 답 생성과 같은 qwen4 서버를 기본으로
    llm_options = options.setdefault("llm", {})
    if not llm_options.get("url") and config.get("llm", {}).get("url"):
        llm_options["url"] = config["llm"]["url"]
        llm_options.setdefault("model", config["llm"].get("model", ""))

    # LLM 이 연결되지 않은 환경에서는 규칙 판정기만으로 만든다 (요약 개념은 생기지 않음)
    if no_llm:
        options["plan"] = dict(options.get("plan", {}), mode="rule")
        options["summary"] = dict(options.get("summary", {}), enabled=False)
    return options


#------------------------------------------------------------------
# [bong][2026-12-10] build-okf 명령 — 원본 문서 폴더 → OKF 번들 (OKF-WikiBuilder DLL okfb_build)
#=> 예전에는 Python OKF 생성기(../OKF 의 okf_gen)로 만들던 번들을 DLL 로 만든다.
#    같은 번들 폴더로 다시 부르면 바뀐 원본만 처리한다(증분 · LLM 캐시 · okf.lock.json).
#    1) DLL 위치 · 빌드 옵션 정하기
#    2) 원본 폴더 · 번들 폴더 · source_root 정하기
#    3) okfb_build → 결과 요약 출력
#
# -in: config = 설정 dict
# -in: args   = 명령줄 인자 (no_llm · files · dry_run 이 있으면 씀)
#
# -out: exit_code = 0 성공, 1 문서 실패 · 형식 검사 실패, 2 DLL 오류
# -out: error = 바인딩을 못 찾으면 ImportError 전파 (DLL 오류는 코드 2 로 바꿈)
#------------------------------------------------------------------
def run_build_okf(config:dict, args)->int:
    from arag_okf.okfdll import build_bundle, configure_from_config

    configure_from_config(config)
    project_root = config["_root"]
    okf_config = config.get("okf", {})
    build_config = okf_config.get("build", {})

    # 번들 폴더 = [okf.build].bundle, 없으면 [okf].bundles 첫 번들 (색인 · 탐색이 읽는 곳과 같게)
    bundle_rel = build_config.get("bundle") or (okf_config.get("bundles") or [""])[0]
    assert bundle_rel, f'[okf.build].bundle 과 [okf].bundles 가 모두 비어 있음'
    bundle_dir = os.path.normpath(os.path.join(project_root, bundle_rel))
    src_dirs = [os.path.normpath(os.path.join(project_root, path)) for path in build_config.get("sources", [])]
    assert len(src_dirs) > 0, f'[okf.build].sources 가 비어 있음'

    # 원본 경로 기준 — 'dataset' 이면 x-arag-src.path 가 '회사문서/…' 가 되어 src_prefixes · 평가 경로와 맞는다
    call:dict = {"source_root": os.path.normpath(os.path.join(project_root, build_config.get("source_root", "dataset")))}
    if getattr(args, "files", None):
        call["files"] = list(args.files)
    if getattr(args, "dry_run", False):
        call["dry_run"] = True

    options = okf_build_options(config=config, no_llm=getattr(args, "no_llm", False))
    print('=' * 80)
    print(f'*OKF 빌드:{src_dirs} → {bundle_dir}')
    print(f'*계획:{options.get("plan", {}).get("mode", "llm")}  요약:{options.get("summary", {}).get("enabled", True)}'
          f'  LLM:{options.get("llm", {}).get("url", "")}')

    # 진행은 같은 줄을 덮어 쓰며 보인다 (문서 수가 많아도 화면이 넘치지 않게)
    def on_progress(stage:str, done:int, total:int, item:str):
        print(f'\r\t[{stage}] {done + 1}/{total} {item[:60]:<60}', end="", flush=True)
        return True

    start_time = time.time()
    try:
        result = build_bundle(src_dirs=src_dirs, bundle_dir=bundle_dir, options=options, call=call, progress=on_progress)
    except Exception as e:
        # 형식 검사 실패(EINVALID)는 번들은 썼으므로 결과를 보여 주고 1 로 끝낸다
        result = getattr(e, "result", None)
        print()
        print(f'[error]run_build_okf=>{e}')
        if not result or "counts" not in result:
            return 2
    print()

    counts = result.get("counts", {})
    print(f'*문서 {counts.get("documents", 0)}개 · 실패 {counts.get("failed", 0)} · 구조 개념 {counts.get("structure_concepts", 0)}'
          f' · 요약 개념 {counts.get("summary_concepts", 0)}')
    print(f'*파일 추가 {counts.get("added", 0)} · 바뀜 {counts.get("updated", 0)} · 지움 {counts.get("removed", 0)}'
          f' · 그대로 {counts.get("unchanged", 0)}')
    for failed in result.get("failed", []):
        print(f'\t[실패] {failed.get("source")} {failed.get("error")}')
    print(f'*OKF 형식 검사:{"통과" if result.get("conformant") else "실패"}  전체 {time.time() - start_time:.1f}초')
    print('=' * 80)

    if counts.get("failed", 0) > 0 or not result.get("conformant", False):
        return 1
    return 0


#----------------------------------------------------------------------
# status 명령 => 색인 현황 (문서 형식별 수 · 실패 문서 · 최근 색인 기록)
# -in : config = 설정 dict
# -out: exit_code:int = 0
#----------------------------------------------------------------------
def run_status(config:dict)->int:
    client = MongoClient(config["mongo"]["uri"], tz_aware=True)
    db = client[config["mongo"]["db"]]
    obs_db = client[config["obs"]["db"]]

    print('=' * 80)
    print(f'*DB:{config["mongo"]["db"]}')
    for name in ["documents", "chunks", "sections", "embedding_cache"]:
        print(f'\t{name}: {db[name].count_documents({})}')

    # 형식 · 상태별 문서 수
    pipeline = [{"$group": {"_id": {"format": "$format", "status": "$status"}, "docs": {"$sum": 1},
                            "chunks": {"$sum": "$counts.chunks"}}},
                {"$sort": {"_id.format": 1}}]
    print('*형식별:')
    for row in db.documents.aggregate(pipeline):
        print(f'\t{row["_id"].get("format")} {row["_id"].get("status")}: 문서 {row["docs"]} · 청크 {row["chunks"]}')

    # 실패 문서
    failed_docs = list(db.documents.find({"status": "failed"}, {"path": 1, "error": 1, "sdp_rc": 1}))
    print(f'*실패 문서:{len(failed_docs)}')
    for doc in failed_docs:
        print(f'\t{doc.get("path")} rc={doc.get("sdp_rc")} {doc.get("error")}')

    # 최근 색인 기록 5건
    print('*최근 색인:')
    recent_jobs = obs_db.index_jobs.find({}, {"created_at": 1, "status": 1, "ok": 1, "skipped": 1, "failed": 1,
                                              "removed": 1, "embed_new": 1, "embed_cache_hits": 1,
                                              "timings_ms.total": 1}).sort("created_at", -1).limit(5)
    for job in recent_jobs:
        total_sec = job.get("timings_ms", {}).get("total", 0) / 1000
        print(f'\t{job["_id"]} {job.get("status")} 색인 {job.get("ok")} 건너뜀 {job.get("skipped")}'
              f' 실패 {job.get("failed")} 지움 {job.get("removed")} 임베딩 새로 {job.get("embed_new")}'
              f'/캐시 {job.get("embed_cache_hits")} {total_sec:.1f}초')
    print('=' * 80)
    client.close()
    return 0


#----------------------------------------------------------------------
# obs replay-spool 명령 => logs/obs-*.jsonl 을 기록 DB 에 넣기
# -in : config = 설정 dict
# -out: exit_code:int = 0
#----------------------------------------------------------------------
def run_replay_spool(config:dict)->int:
    client = MongoClient(config["obs"]["uri"], tz_aware=True)
    count = replay_spool(db=client[config["obs"]["db"]], spool_dir=config["obs"]["spool_dir"])
    print(f'*다시 넣음:{count}건')
    client.close()
    return 0


#----------------------------------------------------------------------
# [bong][2026-12-07] 답 결과 출력 => ask · chat 이 같이 쓰려고 run_ask 에서 떼어 냄 (출력 모양은 예전과 같음)
# -in : question = '경조사 휴가는 며칠이야?'
# -in : result = pipeline.ask(...) 의 결과 dict
# -option : detail = True 면 시간 · 호출 · 경로 · 라운드까지 모두, False 면 답과 근거만 (default=True)
#----------------------------------------------------------------------
def print_result(question:str, result:dict, detail:bool=True):
    print('=' * 80)
    print(f'*질문:{question}')
    print(f'*답:{result["answer"]}')
    print('*근거:')
    for evidence in result["evidence"]:
        rel = evidence["rel"]
        rel_text = f'{rel:.2f}' if rel is not None else '-'
        print(f'\t[{evidence["eid"]}] {evidence["doc_title"]} rel={rel_text} 청크 {evidence["chunk_ids"]}')

    #==============================================================
    # [bong][2026-12-07] 간단히 보기 => 걸린 시간 한 줄만 보이고 끝
    #==============================================================
    if not detail:
        total_ms = result["timings_ms"].get("total", 0)     # 전체 걸린 시간(ms)
        print(f'*시간:{total_ms / 1000:.1f}초 경로:{result.get("route")}')
        print('=' * 80)
        return
    #==============================================================

    print(f'*시간(ms):{result["timings_ms"]}')
    print(f'*호출:{result["counts"]}')
    if result["degraded"]:
        print(f'*빠진 기능:{result["degraded"]}')
    # [bong][2026-12-01] auto 경로 — 고른 경로 · 유형 · J4 · 검증
    print(f'*경로:{result.get("route")} 유형:{result.get("qtype")} J0={result.get("chitchat_p")} J4={result.get("p_j4")} '
          f'올림:{result.get("route_upgraded")}({result.get("upgrade_reason")})')
    if result.get("verify"):
        print(f'*검증:{result["verify"].get("verdict")} 걸린 문장:{result["verify"].get("failed")}')
    # [bong][2026-12-01] complex 경로 — 라운드 · 충분성 · 추론
    if "rounds_trace" in result:
        print(f'*라운드:{result["rounds"]} 충분:{result["sufficient"]} (J6={result["p_sufficient"]})')
        for round_trace in result["rounds_trace"]:
            print(f'\t{round_trace}')
        if result.get("reasoning"):
            print(f'*추론:{json.dumps(result["reasoning"], ensure_ascii=False)[:600]}')
        if result.get("calc_warnings"):
            print(f'*계산 경고:{result["calc_warnings"]}')
        #==============================================================
        # [bong][2026-12-16] AR-001 클레임 판정 표 (claim_mode = "facts" 일 때만 나옴)
        #==============================================================
        if result.get("claims"):
            print(f'*클레임:{len(result["claims"])}개 (출처 · 확률 · 충분)')
            for claim in result["claims"]:
                #-------------------------------------------------------------------
                if not claim.get("judged"):
                    verdict = "미판정"
                #-------------------------------------------------------------------
                elif claim.get("sufficient"):
                    verdict = "충분"
                #-------------------------------------------------------------------
                else:
                    verdict = "부족 → 재검색"
                p_text = "-" if claim.get("p") is None else f'{claim["p"]:.3f}'
                print(f'\t[{claim.get("source")}] p={p_text} {verdict} | {claim.get("text")} {claim.get("eids") or ""}')
        #==============================================================
    print('=' * 80)


#----------------------------------------------------------------------
# [bong][2026-12-01] ask 명령 => 질문 하나를 simple 경로로 답하고 근거 · 시간을 보여 줌
# [bong][2026-12-07] 출력은 print_result 로 옮김
# -in : config, args (args.question, args.no_obs)
# -out: exit_code:int
#----------------------------------------------------------------------
async def run_ask(config:dict, args)->int:
    recorder = make_recorder(config=config, enabled=not args.no_obs)
    pipeline = Pipeline.from_config(config, recorder=recorder)
    try:
        result = await pipeline.ask(args.question, mode=args.mode)
    finally:
        await pipeline.aclose()
        recorder.close()

    print_result(question=args.question, result=result, detail=True)
    return 0


#----------------------------------------------------------------------
# [bong][2026-12-07] chat 명령 안내 글 (시작할 때 · /help 때 보여 줌)
#----------------------------------------------------------------------
CHAT_HELP = """[대화형] 질문을 입력하고 Enter. 앞 대화를 이어서 묻습니다 (예: "그럼 부장은?").
  /new     새 대화 (앞 대화 지움)
  /detail  자세히 보기 켜기 · 끄기 (시간 · 호출 · 경로 · 라운드)
  /history 지금까지 대화 보기
  /help    이 안내
  /quit    끝 (Ctrl+D 도 됨)"""


#----------------------------------------------------------------------
# [bong][2026-12-07] chat 명령 => 질문을 계속 받아 답함. 앞 대화(질문 · 답)를 history 로 넘겨 멀티턴으로 묻는다
# - Pipeline 을 한 번만 만들어 끝까지 씀 (질문마다 서버 연결을 새로 맺지 않으려고)
# - history 모양은 pipeline.ask 가 받는 [{"q": 질문, "a": 답}] — 몇 턴까지 쓸지는 설정
#   ([retrieve].history_queries · [generate].history_turns) 이 정한다
# - 한 질문에서 오류가 나도 대화는 끝내지 않고 다음 질문을 받는다
# -in : config, args (args.mode, args.no_obs, args.detail)
# -out: exit_code:int
#----------------------------------------------------------------------
async def run_chat(config:dict, args)->int:
    history:list = []               # 앞 대화 [{"q": "…", "a": "…"}]
    detail:bool = args.detail       # 자세히 보기 여부 (/detail 로 바꿈)

    # 1) 파이프라인 준비 (DB · 서버 연결)
    recorder = make_recorder(config=config, enabled=not args.no_obs)
    pipeline = Pipeline.from_config(config, recorder=recorder)
    print(f'*DB:{config["mongo"]["db"]} 경로:{args.mode}')
    print(CHAT_HELP)

    try:
        while True:
            # 2) 질문 한 줄 받기 — Ctrl+D(EOF) · Ctrl+C 면 끝
            #    => input() 은 막히는(blocking) 호출이라 스레드로 돌려 이벤트 루프를 막지 않음
            try:
                line = await asyncio.to_thread(input, f'\n질문({len(history) + 1}턴)> ')
            except (EOFError, KeyboardInterrupt):
                print()
                break
            question = line.strip()

            #-------------------------------------------------------------------
            # 빈 줄 => 다시 묻기
            if question == "":
                continue
            #-------------------------------------------------------------------
            # 명령어 처리
            elif question in ("/quit", "/exit", "/q"):
                break
            #-------------------------------------------------------------------
            elif question == "/new":
                history = []
                print('*새 대화를 시작합니다.')
                continue
            #-------------------------------------------------------------------
            elif question == "/detail":
                detail = not detail
                print(f'*자세히 보기:{"켬" if detail else "끔"}')
                continue
            #-------------------------------------------------------------------
            elif question == "/history":
                if len(history) == 0:
                    print('*대화 없음')
                for turn_index, turn in enumerate(history, start=1):
                    print(f'[{turn_index}] Q: {turn["q"]}')
                    print(f'    A: {turn["a"]}')
                continue
            #-------------------------------------------------------------------
            elif question == "/help":
                print(CHAT_HELP)
                continue
            #-------------------------------------------------------------------
            elif question.startswith("/"):
                print(f'*모르는 명령:{question} (/help 로 안내 보기)')
                continue
            #-------------------------------------------------------------------

            # 3) 답 받기 — 앞 대화를 같이 넘김
            try:
                result = await pipeline.ask(question, history=history, mode=args.mode)
            except Exception as e:
                print(f'[error]run_chat=>{e}')
                continue

            # 4) 보여 주고, 이번 질문 · 답을 앞 대화에 더함
            print_result(question=question, result=result, detail=detail)
            # [bong][2026-12-07] topic_start = 이 질문이 앞 대화를 이어받지 않은 새 주제인지 (검색 질의에 그 앞 질문을 안 붙이려고)
            #   => history_used 가 없으면(판정 안 함) 예전처럼 이어진 것으로 본다
            is_topic_start = len(history) == 0 or result.get("history_used") is False
            history.append({"q": question, "a": result["answer"], "topic_start": is_topic_start})
    finally:
        # 5) 연결 정리
        await pipeline.aclose()
        recorder.close()

    print('*대화를 끝냅니다.')
    return 0


#----------------------------------------------------------------------
# [bong][2026-12-01] '절.키=값' 목록 → {"절": {"키": 값}} (값은 JSON 으로 읽고, 안 되면 글)
# -in : items = ['analyze.max_evidence=4', 'retrieve.mode=vector']
# -out: overrides:dict
#----------------------------------------------------------------------
def parse_overrides(items:list)->dict:
    overrides:dict = {}
    for item in items:
        key_path, _, raw_value = item.partition("=")
        section_name, _, key = key_path.partition(".")
        assert section_name and key, f'override is wrong:{item}'
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        if section_name not in overrides:
            overrides[section_name] = {}
        overrides[section_name][key] = value
    return overrides


#----------------------------------------------------------------------
# [bong][2026-12-01] eval 명령 => run · report · search · packets · score
# -in : config, args
# -out: exit_code:int
#----------------------------------------------------------------------
async def run_eval_command(config:dict, args)->int:
    #-------------------------------------------------------------------
    if args.action == "run":
        recorder = make_recorder(config=config, enabled=not args.no_obs)
        try:
            await run_eval(config=config, set_name=args.set, name=args.name, limit=args.limit,
                           generate=not args.no_generate, recorder=recorder,
                           overrides=parse_overrides(args.override), mode=args.mode)
        finally:
            recorder.close()
        summary = report(config=config, name=args.name)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    #-------------------------------------------------------------------
    elif args.action == "report":
        summary = report(config=config, name=args.name)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    #-------------------------------------------------------------------
    elif args.action == "search":
        await run_search_compare(config=config, set_name=args.set, name=args.name)
    #-------------------------------------------------------------------
    elif args.action == "packets":
        make_packets(config=config, name=args.name, batches=args.batches)
    #-------------------------------------------------------------------
    elif args.action == "score":
        result = await score_ac(config=config, name=args.name)
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    #-------------------------------------------------------------------
    elif args.action == "nav":                    # [bong][2026-12-09] 검색 없이 OKF 번들 탐색으로 답하기
        await run_eval_nav(config=config, set_name=args.set, name=args.name, limit=args.limit)
        summary = report(config=config, name=args.name)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


#----------------------------------------------------------------------
# [bong][2026-12-02] onto 명령 => build · status · show · export (kgbuild.py)
# -in : config, args
# -out: exit_code:int
#----------------------------------------------------------------------
async def run_onto_command(config:dict, args)->int:
    assert "graph" in config, f'config 에 [graph] 절이 없음'
    #-------------------------------------------------------------------
    if args.action == "build":
        return await run_build(config=config, args=args)
    #-------------------------------------------------------------------
    if args.action == "status":
        return await run_onto_status(config=config)
    #-------------------------------------------------------------------
    if args.action == "show":
        return await run_show(config=config, query=args.query)
    #-------------------------------------------------------------------
    out_path = args.out or os.path.join(os.path.dirname(config["eval"]["runs_dir"]), "kg", "kg_export.jsonl")
    return await run_export(config=config, out_path=out_path)


#----------------------------------------------------------------------
# 명령줄 인자 정의
# -out: argparse.ArgumentParser
#----------------------------------------------------------------------
def build_arg_parser()->argparse.ArgumentParser:
    arg_parser = argparse.ArgumentParser(prog="agentic-rag", description="AgenticRAG CLI")
    arg_parser.add_argument("--config", default=os.path.join(os.getcwd(), DEFAULT_CONFIG_NAME),
                            help="설정 파일 (default=./config.toml)")
    arg_parser.add_argument("--db", default=None, help="서비스 DB 이름 바꾸기 (예: agentic_rag_eval)")
    commands = arg_parser.add_subparsers(dest="command", required=True)

    # index
    index_parser = commands.add_parser("index", help="증분 색인")
    index_parser.add_argument("--root", action="append", default=None, help="색인할 폴더 (여러 번 가능, 없으면 설정값)")
    index_parser.add_argument("--force", action="store_true", help="지문이 같아도 모두 다시 (임베딩은 캐시)")
    index_parser.add_argument("--no-prune", action="store_true", help="사라진 문서를 지우지 않음")
    index_parser.add_argument("--no-obs", action="store_true", help="실행 기록을 남기지 않음")

    # [bong][2026-12-09] index-okf — OKF 번들 색인 (OKF 설계서 5장)
    okf_parser = commands.add_parser("index-okf", help="OKF 번들 색인 (okf | hybrid)")
    okf_parser.add_argument("--mode", default=None, choices=["okf", "hybrid"], help="색인 모드 (없으면 [okf].mode)")
    okf_parser.add_argument("--force", action="store_true", help="지문이 같아도 모두 다시 (임베딩은 캐시)")
    okf_parser.add_argument("--no-prune", action="store_true", help="사라진 문서를 지우지 않음")
    okf_parser.add_argument("--no-obs", action="store_true", help="실행 기록을 남기지 않음")
    okf_parser.add_argument("--build", action="store_true", help="[bong][2026-12-10] 색인 전에 DLL 로 번들부터 만들기 (build-okf)")
    okf_parser.add_argument("--no-llm", action="store_true", help="--build 때 LLM 없이 규칙으로만 (요약 개념 없음)")

    # [bong][2026-12-10] build-okf — 원본 문서 → OKF 번들 (OKF-WikiBuilder DLL)
    build_okf_parser = commands.add_parser("build-okf", help="OKF 번들 만들기 (OKF-WikiBuilder DLL, 증분)")
    build_okf_parser.add_argument("--no-llm", action="store_true", help="LLM 없이 규칙으로만 (요약 개념 없음)")
    build_okf_parser.add_argument("--files", action="append", default=None, help="이 글이 이름에 든 원본만 (여러 번 가능)")
    build_okf_parser.add_argument("--dry-run", action="store_true", help="파일을 쓰지 않고 바뀔 것만 셈")

    # status
    commands.add_parser("status", help="색인 현황")

    # [bong][2026-12-01] ask
    ask_parser = commands.add_parser("ask", help="질문 하나 답하기 (simple 경로)")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--mode", default="simple", choices=["simple", "complex", "auto"], help="[bong][2026-12-01] 경로")
    ask_parser.add_argument("--no-obs", action="store_true", help="실행 기록을 남기지 않음")

    # [bong][2026-12-07] chat — 대화형으로 계속 묻기 (앞 대화를 이어 감)
    chat_parser = commands.add_parser("chat", help="대화형으로 계속 묻기 (멀티턴)")
    chat_parser.add_argument("--mode", default="auto", choices=["simple", "complex", "auto"], help="경로 (default=auto, 운영과 같음)")
    chat_parser.add_argument("--no-obs", action="store_true", help="실행 기록을 남기지 않음")
    chat_parser.add_argument("--detail", action="store_true", help="처음부터 자세히 보기 (시간 · 호출 · 경로 · 라운드)")

    # [bong][2026-12-01] eval
    eval_parser = commands.add_parser("eval", help="평가")
    eval_parser.add_argument("action", choices=["run", "report", "search", "packets", "score", "nav"])   # [bong][2026-12-09] nav = OKF 목차 · 링크 탐색
    eval_parser.add_argument("--set", default="v2", choices=SET_NAMES,
                             help="평가셋 ([bong][2026-12-01] onto = 온톨로지 평가셋, doc2 를 색인한 --db 에서)")
    eval_parser.add_argument("--name", required=True, help="결과 이름 (eval/runs/<이름>.jsonl)")
    eval_parser.add_argument("--limit", type=int, default=0, help="문항 수 제한 (0=전부)")
    eval_parser.add_argument("--no-generate", action="store_true", help="답 생성 없이 검색 · 판단만")
    eval_parser.add_argument("--batches", type=int, default=3, help="판정 묶음 파일 수")
    eval_parser.add_argument("--no-obs", action="store_true", help="실행 기록을 남기지 않음")
    eval_parser.add_argument("--mode", default="simple", choices=["simple", "complex", "auto"],
                             help="[bong][2026-12-01] 경로 강제 (11.3-1 경로 비교)")
    eval_parser.add_argument("--override", action="append", default=[],
                             help="설정 덮어쓰기 '절.키=값' (예: analyze.max_evidence=4, 여러 번 가능)")

    # [bong][2026-12-02] onto — 온톨로지 그래프 구축 · 현황 · 보기 · 내보내기 (온톨로지통합 설계서 5.5)
    onto_parser = commands.add_parser("onto", help="온톨로지 그래프")
    onto_parser.add_argument("action", choices=["build", "status", "show", "export"])
    onto_parser.add_argument("query", nargs="?", default="", help="show 로 찾을 이름 (id · 이름 · 별칭에 들어간 글자)")
    onto_parser.add_argument("--force", action="store_true", help="build: 해시 · 판이 같아도 모두 다시 추출")
    onto_parser.add_argument("--doc", default="", help="build: 경로에 이 글자가 들어간 문서만")
    onto_parser.add_argument("--limit", type=int, default=0, help="build: 추출할 문서 수 제한 (0=전부)")
    onto_parser.add_argument("--llm", default="", choices=["", "large", "small"], help="build: 추출 모델 (비우면 설정값)")
    onto_parser.add_argument("--no-post", action="store_true", help="build: 후처리(버전 연결 · 합치기 · 상충) 건너뜀")
    onto_parser.add_argument("--out", default="", help="export: 저장할 jsonl 경로")

    # obs replay-spool
    obs_parser = commands.add_parser("obs", help="실행 기록 관리")
    obs_parser.add_argument("action", choices=["replay-spool"])

    return arg_parser


#----------------------------------------------------------------------
# 진입점
# -out: 프로세스 종료 코드
#----------------------------------------------------------------------
def main():
    args = build_arg_parser().parse_args()
    config = load_config(args.config)
    if args.db:
        config["mongo"]["db"] = args.db         # 평가용 색인 이름 등 (설계서 11.1 "별도 색인 이름")

    exit_code:int = 0
    #-------------------------------------------------------------------
    if args.command == "index":
        exit_code = asyncio.run(run_index(config=config, args=args))
    #-------------------------------------------------------------------
    elif args.command == "index-okf":                     # [bong][2026-12-09] OKF 번들 색인
        exit_code = asyncio.run(run_index_okf(config=config, args=args))
    #-------------------------------------------------------------------
    elif args.command == "build-okf":                     # [bong][2026-12-10] OKF 번들 만들기 (DLL)
        exit_code = run_build_okf(config=config, args=args)
    #-------------------------------------------------------------------
    elif args.command == "status":
        exit_code = run_status(config=config)
    #-------------------------------------------------------------------
    elif args.command == "ask":
        exit_code = asyncio.run(run_ask(config=config, args=args))
    #-------------------------------------------------------------------
    elif args.command == "chat":
        exit_code = asyncio.run(run_chat(config=config, args=args))      # [bong][2026-12-07] 대화형
    #-------------------------------------------------------------------
    elif args.command == "eval":
        exit_code = asyncio.run(run_eval_command(config=config, args=args))
    #-------------------------------------------------------------------
    elif args.command == "onto":
        exit_code = asyncio.run(run_onto_command(config=config, args=args))     # [bong][2026-12-02]
    #-------------------------------------------------------------------
    elif args.command == "obs":
        exit_code = run_replay_spool(config=config)

    sys.exit(exit_code)
