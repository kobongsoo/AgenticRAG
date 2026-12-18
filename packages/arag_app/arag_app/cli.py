#----------------------------------------------------------------------
# AgenticRAG 명령줄 (CLI) — 1단계: 색인 · 색인 현황 · 기록 예비 파일 다시 넣기
# - 실행 : cd AgenticRAG
#          .venv/bin/python -m arag_app index                 # 증분 색인 (config.toml [index].roots)
#          .venv/bin/python -m arag_app index --force         # 모두 다시 (임베딩은 캐시로)
#          .venv/bin/python -m arag_app index --root dataset/doc --no-prune
#          .venv/bin/python -m arag_app --db agentic_rag_okf index-okf --mode okf     # [bong][2026-12-09] OKF 번들 색인
#          .venv/bin/python -m arag_app build-okf [--no-llm]                          # [bong][2026-12-10] OKF 번들 만들기 (DLL)
#          .venv/bin/python -m arag_app lint-okf [--fail-on error|warn|never|코드,코드] [--json]   # [bong][2026-12-16] OKF 번들 점검 (AR-002)
#          .venv/bin/python -m arag_app status                # 문서 · 청크 수, 실패 문서
#          .venv/bin/python -m arag_app --db agentic_rag_onto versions [--apply] [--as-of 2024-10-01]   # [bong][2026-12-16] 판 메타 보기 · 채우기 (AR-003)
#          .venv/bin/python -m arag_app --db agentic_rag_onto versions --summarize [--apply] [--force]   # [bong][2026-12-18] 개정 요지 (AR-004)
#          .venv/bin/python -m arag_app obs replay-spool      # MongoDB 장애 때 쌓인 logs/obs-*.jsonl 넣기
#          [bong][2026-12-01] 2단계
#          .venv/bin/python -m arag_app ask "부장 출장 숙박비 한도는?"
#          [bong][2026-12-07] 대화형 — 앞 대화를 이어 가며 계속 묻기 (/new 새 대화, /detail 자세히, /quit 끝)
#          .venv/bin/python -m arag_app chat --mode auto --no-obs
#          [bong][2026-12-16] AR-010 답변 스트리밍 — --stream 켬 · --no-stream 끔 (없으면 [cli].stream, 기본 끔)
#          .venv/bin/python -m arag_app ask "경조휴가 며칠?" --stream [--timing-log eval/runs/ttft.jsonl]
#          .venv/bin/python -m arag_app eval run --set v2 --name s_chk --mode auto --stream-check   # 화면 답 = 저장 답 확인
#          .venv/bin/python -m arag_app eval run --set v2 --name base        # 평가셋 돌리기 (이어서 가능)
#          .venv/bin/python -m arag_app eval report --name base
#          .venv/bin/python -m arag_app eval search --set mismatch --name s_mm # 검색 방식 비교
#          .venv/bin/python -m arag_app eval packets --name base              # AC 판정 묶음
#          .venv/bin/python -m arag_app eval score --name base                # AC 점수
#          [bong][2026-12-17] AR-014 두 결과 비교 (쌍대 부트스트랩 95% 구간 · 부호 검정 · 판정 문구) · 판정자 일치도
#          .venv/bin/python -m arag_app eval compare --name base_a,base_b --vs new1 [--metric ac] [--rounds 1000] [--seed 0] [--force]
#          .venv/bin/python -m arag_app eval agree --name base --judges claude,qwen4
#          .venv/bin/python -m arag_app eval jev-calib --name ar008_v4 --conformal --samples eval/calib/ar008_v4/samples.jsonl   # [bong][2026-12-17] AR-012 J9 conformal 거래표
#          .venv/bin/python -m arag_app eval jev-calib --name ar011_pol --polarity-labels eval/polarity/labels.jsonl --fit   # [bong][2026-12-17] AR-011 J9C 모순 판정 성적표
#          [bong][2026-12-18] AR-016 검수 대기열 · 두 검수자 κ · 그룹별 보정 · 평가셋 겹침 검사
#          .venv/bin/python -m arag_app eval polarity-review --reviewer bong [--file eval/polarity/manual_candidates.jsonl] [--redo]
#          .venv/bin/python -m arag_app eval polarity-review --agree bong,kim
#          .venv/bin/python -m arag_app eval jev-calib --name RUN1,GOVRUN --group-by set --fit
#          .venv/bin/python -m arag_app eval jev-calib --samples eval/calib/ar008_v4/samples.jsonl --group-by set --fit --out ar016_group
#          .venv/bin/python -m arag_app eval split-check [--evalset dataset/eval/evalset_gov_v2.jsonl --calibset dataset/eval/calibset_gov_v1.jsonl]
#          .venv/bin/python -m arag_app eval ragas --name base [--judge-config 설정] [--tag r2]   # [bong][2026-12-16] AR-005 RAGAS (평가 뒤 따로)
#          .venv/bin/python -m arag_app mcp [--groups 인사팀] [--strict-acl] [--no-obs]   # [bong][2026-12-16] AR-007 MCP 서버 (stdio)
#          [bong][2026-12-16] AR-009 리랭커 생략 · BM25 분석기 비교
#          .venv/bin/python -m arag_app eval search --set v2 --name c_v2 --dump-candidates         # 후보 · 갈래 정보 저장
#          .venv/bin/python -m arag_app eval rerank-sim --name c_v2,c_mismatch                      # 생략 규칙 모의 실험
#          .venv/bin/python -m arag_app --db agentic_rag_ar009 index-text-variant --variant all     # 시험 DB 에 변형 인덱스
#          .venv/bin/python -m arag_app --db agentic_rag_ar009 eval search --set v2 --name s --variants text@nori,text@kiwi
#          [bong][2026-12-17] AR-013 KoPub-VDR 페이지 검색 평가 (전용 DB agentic_rag_kopub)
#          .venv/bin/python -m arag_app eval kopub-import --name kopub --src dataset/KoPub_VDR/_raw [--limit-docs 20]
#          .venv/bin/python -m arag_app --db agentic_rag_kopub index --root dataset/KoPub_VDR/docs --no-prune
#          .venv/bin/python -m arag_app --db agentic_rag_kopub eval search --set kopub --name kopub_base --variants text,vector,hybrid_1_1+rerank
#          .venv/bin/python -m arag_app --db agentic_rag_kopub eval kopub-diag --name kopub_base [--candidates kopub_dump]
#          [bong][2026-12-02] 온톨로지 1단계 (온톨로지통합 설계서 5.5)
#          .venv/bin/python -m arag_app --db agentic_rag_onto onto build [--force] [--doc 경조사] [--llm small]
#          .venv/bin/python -m arag_app --db agentic_rag_onto onto status | show 대표이사 | export --out eval/kg/kg.jsonl
# - 공통 옵션 : --config 경로 (default=./config/config.toml), --db 서비스 DB 이름 바꾸기
#----------------------------------------------------------------------
import argparse
import asyncio
import json
import os
import re          # [bong][2026-12-18] AR-017 status --ocr-pages 문서 이름 찾기 (re.escape)
import signal      # [bong][2026-12-16] AR-010 chat 에서 답 흘리는 중 Ctrl+C 로 그 답만 멈추기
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
# [bong][2026-12-18] AR-017 그림 · 표 쪽 OCR 채움 설정 · 채우기
from arag_parse.figure_ocr import FigureOcrFiller, FigureOcrSettings, figure_hash_options

from .config import CONFIG_DIR_NAME, DEFAULT_CONFIG_NAME, load_config   # [bong][2026-12-16] CONFIG_DIR_NAME 추가
from .evaluate import make_packets, report, run_eval, run_search_compare, score_ac   # [bong][2026-12-01] 2단계 평가
from .evaluate import run_eval_nav     # [bong][2026-12-09] OKF 목차 · 링크 탐색 평가 (okf_nav)
from .evaluate import SET_NAMES     # [bong][2026-12-01] 평가셋 이름 (온톨로지 평가셋 onto 추가)

# [bong][2026-12-18] AR-016 --name 없이 도는 eval 명령 · 모순 라벨 폴더
NAME_OPTIONAL_ACTIONS = ["polarity-review", "split-check"]
POLARITY_DIR = os.path.join("eval", "polarity")          # 후보 · 검수자 파일 폴더 (프로젝트 기준)
from .stream_view import StreamView   # [bong][2026-12-16] AR-010 답변 스트리밍 화면
from .kgbuild import run_build, run_export, run_show, run_status as run_onto_status   # [bong][2026-12-02] 온톨로지 구축
from .pipeline import Pipeline
from .pipeline import attach_otel     # [bong][2026-12-16] AR-005 OTel 내보내기
from .versions_cmd import run_versions     # [bong][2026-12-16] AR-003 판 메타 보기 · 채우기
from .text_variant_cmd import run_index_text_variant   # [bong][2026-12-16] AR-009 BM25 분석기 변형 인덱스 (시험 DB)
from arag_extract.versions import compute_document_versions   # [bong][2026-12-16] AR-003 색인기에 넣을 판 계산 함수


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

    recorder = MongoRecorder(writer=writer, level=obs_config["level"])
    recorder = attach_otel(config=config, recorder=recorder)   # [bong][2026-12-16] AR-005 [obs.otel] 켜면 OTel 사본도 (Tee)
    return recorder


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
    #==============================================================
    # [bong][2026-12-17] AR-013 2차 — [parser] ocr_force_when = "missing_digits" 이면 파싱마다 넘김 (기본 "" = 안 넘김)
    #==============================================================
    call_ocr_options:dict = {}
    ocr_force_when = config["parser"].get("ocr_force_when", "")
    if ocr_force_when:
        call_ocr_options["force_when"] = ocr_force_when                      # 지금 파서가 아는 값은 missing_digits 뿐
        call_ocr_options["force_mode"] = config["parser"].get("ocr_force_mode", "fill")   # fill = 빠진 숫자 틈만 채움 | replace
    #==============================================================
    # [bong][2026-12-18] AR-017 [parser] figure_ocr = "missing_numbers" 면 그림 · 표 쪽 OCR 채움 (기본 "" = 끔)
    #   => 끔이면 None — 지문(options_hash)에 아무것도 안 더해 운영 DB 가 다시 색인되지 않는다
    #==============================================================
    figure_settings = FigureOcrSettings.from_parser_config(config["parser"])
    figure_hash:dict|None = None
    if figure_settings is not None:
        figure_hash = figure_hash_options(figure_settings)
    #==============================================================
    parser = DocParserWrapper(
        lib_path=config["parser"]["lib_path"],
        binding_dir=config["parser"]["binding_dir"],
        min_version=config["parser"]["min_version"],
        chunk_options=config["parser"]["chunk"],
        ocr_options={"enabled": True, "mode": config["parser"].get("ocr_mode", "inline")},
        call_ocr_options=call_ocr_options,     # [bong][2026-12-17] AR-013 2차
        figure_ocr_options=figure_hash,        # [bong][2026-12-18] AR-017 (끔이면 None)
    )
    embed_config = config["embed"]
    embedder = BgeEmbedder(url=embed_config["url"], model=embed_config["model"], dim=embed_config["dim"],
                           batch=embed_config["batch"], timeout_sec=embed_config["timeout_sec"], recorder=recorder)
    mongo_config = config["mongo"]
    store = MongoIndexStore(uri=mongo_config["uri"], db=mongo_config["db"],
                            vector_index=mongo_config["vector_index"], text_index=mongo_config["text_index"],
                            text_analyzer=mongo_config["text_analyzer"])

    print(f'*파서:{parser.version_text}')
    if call_ocr_options:
        print(f'*파싱 호출 OCR 옵션:{call_ocr_options}')     # [bong][2026-12-17] AR-013 2차
    #==============================================================
    # [bong][2026-12-18] AR-017 그림 쪽 OCR 채움기 — 켰는데 pypdfium2 가 없으면 여기서 분명한 오류로 멈춘다
    #==============================================================
    figure_filler = None
    if figure_settings is not None:
        try:
            figure_filler = FigureOcrFiller(settings=figure_settings, ocr_text_fn=parser.ocr_image_text)
        except RuntimeError:
            parser.close()
            raise
        tables_label = "끔"                       # [bong][2026-12-18] 표만 있는 쪽 옵션 표시
        if figure_settings.tables:
            tables_label = "켬(그림 쪽 먼저)"
        print(f'*그림 쪽 OCR:{figure_settings.mode} (쪽 상한 {figure_settings.max_pages} · 합침 기준 '
              f'×{figure_settings.min_gain[0]}+{figure_settings.min_gain[1]:g} · {figure_settings.dpi}dpi'
              f' · 표만 있는 쪽 {tables_label})')
    else:
        print('*그림 쪽 OCR:끔')
    #==============================================================
    print(f'*청킹 옵션 지문:{parser.options_hash}  임베딩:{embedder.model_name}  DB:{mongo_config["db"]}')
    print(f'*폴더:{roots}  force:{args.force}  prune:{indexer_config.prune}')

    summary = None
    try:
        # 3) 컬렉션 · 인덱스 준비 → 색인
        await store.ensure_schema(embed_dim=embedder.dim, wait=False)
        if make_indexer is None:
            #==============================================================
            # [bong][2026-12-16] AR-003 판 메타 — [index].version_meta (기본 true) 면 색인 끝에 판 묶음을 다시 계산
            #   => OKF 색인(make_indexer)은 개념 문서라 판 대상이 아니다
            #==============================================================
            version_planner = None
            if index_config.get("version_meta", True):
                version_planner = compute_document_versions
            #==============================================================
            # [bong][2026-12-16] AR-009 [index].extra_text_fields (기본 없음) — 색인 때 text_morph · text_bigram 필드
            #   => kiwi 변형 인덱스(chunks_text_morph)를 쓰는 DB 만 필요. 인덱스는 index-text-variant 로 만든다
            #==============================================================
            text_field_maker = None
            extra_text_fields = index_config.get("extra_text_fields", [])
            if extra_text_fields:
                from arag_adapters.text_variants import make_extra_text_fields

                def text_field_maker(chunk_rows:list):
                    make_extra_text_fields(chunk_rows=chunk_rows, field_names=extra_text_fields)
                print(f'*검색용 추가 필드:{extra_text_fields}')
            indexer = Indexer(parser=parser, embedder=embedder, store=store, config=indexer_config, recorder=recorder,
                              version_planner=version_planner, text_field_maker=text_field_maker,
                              figure_filler=figure_filler)     # [bong][2026-12-18] AR-017 (끔이면 None)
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


#######################################################################################################
# [bong][2026-12-16] lint-okf 명령 — OKF 번들 점검 · 오류장부 (AR-002)
# => 검사 규칙 · 수정 제안 · 오류장부 비교는 OKF-WikiBuilder DLL(okfb_validate_ex)이 한다.
#    여기서는 DLL 을 불러 요약 표를 보이고 --fail-on 으로 종료 코드만 정한다.
#######################################################################################################
LINT_FAIL_ON_DEFAULT:list = ["frontmatter", "broken_link", "no_sources", "empty_body"]   # [okf.lint].fail_on 이 없을 때
LINT_ERRORBOOK_DIR_DEFAULT:str = ".okf-lint"                                           # 번들 기준 오류장부 폴더
LINT_ERRORBOOK_FILE:str = "errorbook.yaml"                                             # 오류장부 파일 이름
LINT_EXIT_PASS:int = 0        # 통과
LINT_EXIT_FAIL:int = 1        # --fail-on 에 걸림
LINT_EXIT_MISSING:int = 2     # 번들 · DLL 없음
LINT_SPECIAL_TOKENS:list = ["error", "warn", "never"]   # --fail-on 의 특수 값 (나머지는 규칙 코드)


#------------------------------------------------------------------
# --fail-on 값 풀기
#=> 'error' · 'warn' · 'never' 또는 쉼표로 나눈 코드 목록. 섞어 써도 된다('error,broken_link').
#
# -in: value = 'broken_link,no_sources' | 'error' | ['frontmatter', 'broken_link'] (설정 목록)
#
# -out: tokens = ['broken_link', 'no_sources'] (공백 · 빈 칸 뺌)
# -out: error = 예외 없음
#------------------------------------------------------------------
def parse_fail_on(value)->list:
    raw_items:list = []
    if isinstance(value, (list, tuple)):
        raw_items = [str(item) for item in value]   # 설정 파일 목록
    else:
        raw_items = str(value or "").split(",")     # 명령줄 '코드,코드'

    tokens:list = []
    for item in raw_items:
        token = item.strip()
        if token and token not in tokens:
            tokens.append(token)
    return tokens


#------------------------------------------------------------------
# 점검 결과의 코드별 개수 (오류 · 경고 합침)
#=> 경고 목록은 잘릴 수 있으므로(옛 DLL 200개) 목록이 아니라 DLL 이 센 warning_counts 를 쓴다.
#    error_counts 는 0.1.2 부터라, 없으면 오류 목록(늘 전부 담김)에서 센다.
#
# -in: report = validate_bundle 결과 dict
#
# -out: counts = {'error': {'frontmatter': 1}, 'warning': {'broken_link': 2, …}}
# -out: error = 예외 없음
#------------------------------------------------------------------
def lint_code_counts(report:dict)->dict:
    error_counts:dict = dict(report.get("error_counts") or {})
    if not error_counts:
        for issue in report.get("errors", []):
            code = issue.get("code", "")
            error_counts[code] = error_counts.get(code, 0) + 1
    warning_counts:dict = dict(report.get("warning_counts") or {})
    return {"error": error_counts, "warning": warning_counts}


#------------------------------------------------------------------
# --fail-on 으로 종료 코드 정하기
#=> error = 적합성 오류가 하나라도 있으면 실패, warn = 오류 · 경고 하나라도, never = 늘 통과,
#    그 밖의 값 = 그 코드가 하나라도 있으면 실패 (등급과 상관없이)
#
# -in: report  = validate_bundle 결과 dict
# -in: fail_on = parse_fail_on 결과 ['frontmatter', 'broken_link']
#
# -out: (exit_code, hits) = (0 | 1, 걸린 코드 목록 ['broken_link'] — 'error' · 'warn' 이 걸리면 그 글자)
# -out: error = 예외 없음
#------------------------------------------------------------------
def lint_exit_code(report:dict, fail_on:list)->tuple:
    counts = lint_code_counts(report)
    error_total:int = sum(counts["error"].values())
    warning_total:int = sum(counts["warning"].values())
    hits:list = []

    # never 가 있으면 다른 값과 상관없이 통과
    if "never" in fail_on:
        return LINT_EXIT_PASS, hits

    for token in fail_on:
        #-------------------------------------------------------------------
        if token == "error":            # 적합성 오류
            if error_total > 0:
                hits.append("error")
        #-------------------------------------------------------------------
        elif token == "warn":           # 오류 또는 경고
            if error_total + warning_total > 0:
                hits.append("warn")
        #-------------------------------------------------------------------
        else:                           # 규칙 코드 (오류 · 경고 어느 쪽이든)
            code_total = counts["error"].get(token, 0) + counts["warning"].get(token, 0)
            if code_total > 0:
                hits.append(token)

    if len(hits) > 0:
        return LINT_EXIT_FAIL, hits
    return LINT_EXIT_PASS, hits


#------------------------------------------------------------------
# 요약 표 줄 만들기 (코드 · 등급 · 개수 · new · open · closed)
#=> new · open 은 오류장부를 쓴 결과의 항목 status 로 센다(경고를 전부 받았을 때 정확).
#    closed 는 errorbook.closed 목록(이번에 사라진 항목)에서 센다.
#
# -in: report = validate_bundle 결과 dict
#
# -out: lines = 출력할 글 줄 목록
# -out: error = 예외 없음
#------------------------------------------------------------------
def format_lint_table(report:dict)->list:
    counts = lint_code_counts(report)
    has_errorbook = "errorbook" in report

    # 1) 코드별 new · open (항목 status)
    status_counts:dict = {}    # code → {'new': n, 'open': n}
    for issue in list(report.get("errors", [])) + list(report.get("warnings", [])):
        code = issue.get("code", "")
        status = issue.get("status", "")
        per_code = status_counts.setdefault(code, {"new": 0, "open": 0, "closed": 0})
        if status in per_code:
            per_code[status] += 1

    # 2) 코드별 closed (이번에 고쳐진 것)
    if has_errorbook:
        for closed_issue in report["errorbook"].get("closed", []):
            code = closed_issue.get("code", "")
            per_code = status_counts.setdefault(code, {"new": 0, "open": 0, "closed": 0})
            per_code["closed"] += 1

    # 3) 표 줄 (오류 먼저, 코드 이름순)
    rows:list = []
    for code in sorted(counts["error"]):
        rows.append((code, "error", counts["error"][code]))
    for code in sorted(counts["warning"]):
        rows.append((code, "warning", counts["warning"][code]))
    for code in sorted(status_counts):
        has_row = code in counts["error"] or code in counts["warning"]
        if not has_row:
            rows.append((code, "-", 0))     # 이번에 모두 고쳐져 closed 만 남은 코드

    lines:list = [f'  {"코드":<26} {"등급":<8} {"개수":>5}' + (f' {"new":>5} {"open":>5} {"closed":>6}' if has_errorbook else "")]
    for code, severity, count in rows:
        line = f'  {code:<26} {severity:<8} {count:>5}'
        if has_errorbook:
            per_code = status_counts.get(code, {"new": 0, "open": 0, "closed": 0})
            line += f' {per_code["new"]:>5} {per_code["open"]:>5} {per_code["closed"]:>6}'
        lines.append(line)
    return lines


#------------------------------------------------------------------
# 수정 제안이 있는 항목 줄 (제안 생성은 WikiBuilder)
#
# -in: report = validate_bundle 결과 dict
# -in: limit  = 최대 줄 수 (기본 30)
#
# -out: lines = ['  notes/a.md : /notes/출장비규정.md → /notes/출장비-규정.md', …]
# -out: error = 예외 없음
#------------------------------------------------------------------
def format_lint_suggestions(report:dict, limit:int=30)->list:
    lines:list = []
    for issue in list(report.get("errors", [])) + list(report.get("warnings", [])):
        suggestion = issue.get("suggestion", "")
        if not suggestion:
            continue
        lines.append(f'  [{issue.get("code")}] {issue.get("path")} : {issue.get("target", "")} → {suggestion}')
    if len(lines) > limit:
        hidden_count = len(lines) - limit
        lines = lines[:limit] + [f'  … {hidden_count}개 더 (--json 으로 전부)']
    return lines


#------------------------------------------------------------------
# 번들 폴더 · 오류장부 경로 정하기
#=> 번들 = --bundle, 없으면 [okf].bundles 첫 번들 (이 파일 기준 상대경로)
#    오류장부 = [okf.lint].errorbook_dir (번들 기준 상대 · 절대 모두 됨) / errorbook.yaml, --no-errorbook 이면 ''
#
# -in: config = 설정 dict, args = 명령줄 인자 (bundle · no_errorbook)
#
# -out: (bundle_dir, errorbook_path) = 절대경로 둘 (장부를 안 쓰면 errorbook_path = '')
# -out: error = 번들 설정이 비었으면 AssertionError
#------------------------------------------------------------------
def lint_paths(config:dict, args)->tuple:
    project_root = config.get("_root", os.getcwd())
    okf_config = config.get("okf", {})
    lint_config = okf_config.get("lint", {})

    # 1) 번들 폴더
    bundle_arg = getattr(args, "bundle", None) or ""
    if bundle_arg:
        bundle_dir = os.path.abspath(bundle_arg)                     # 명령줄 경로는 실행 폴더 기준
    else:
        bundle_rel = (okf_config.get("bundles") or [""])[0]
        assert bundle_rel, f'--bundle 도 [okf].bundles 도 비어 있음'
        bundle_dir = os.path.normpath(os.path.join(project_root, bundle_rel))

    # 2) 오류장부
    if getattr(args, "no_errorbook", False):
        return bundle_dir, ""
    errorbook_dir = lint_config.get("errorbook_dir", LINT_ERRORBOOK_DIR_DEFAULT)
    errorbook_path = os.path.normpath(os.path.join(bundle_dir, errorbook_dir, LINT_ERRORBOOK_FILE))   # 절대경로면 join 이 그것을 씀
    return bundle_dir, errorbook_path


#------------------------------------------------------------------
# lint-okf 명령 — OKF 번들 점검 (OKF-WikiBuilder DLL okfb_validate_ex)
#=> 1) 번들 · 오류장부 경로, --fail-on 정하기
#    2) DLL 로 점검 (번들 파일은 고치지 않음, 오류장부만 씀)
#    3) --json 이면 DLL 결과 그대로, 아니면 요약 표 · 수정 제안 · 오류장부 요약
#    4) --fail-on 으로 종료 코드
#
# -in: config = 설정 dict ([okf].bundles · [okf.lint] · [okf.dll])
# -in: args   = 명령줄 인자 (bundle · fail_on · json · no_errorbook · status_trust)
#
# -out: exit_code = 0 통과, 1 --fail-on 걸림, 2 번들 · DLL 없음
# -out: error = 예외 없음 (DLL · 번들 문제는 코드 2 와 [error] 줄)
#------------------------------------------------------------------
def run_lint_okf(config:dict, args)->int:
    from arag_okf.okfdll import configure_from_config, validate_bundle

    lint_config = config.get("okf", {}).get("lint", {})

    # 1) 경로 · 옵션
    try:
        bundle_dir, errorbook_path = lint_paths(config=config, args=args)
    except AssertionError as e:
        print(f'[error]run_lint_okf=>{e}')
        return LINT_EXIT_MISSING
    if not os.path.isdir(bundle_dir):
        print(f'[error]run_lint_okf=>번들 폴더 없음: {bundle_dir}')
        return LINT_EXIT_MISSING
    fail_on_value = getattr(args, "fail_on", None)
    if fail_on_value is None:
        fail_on_value = lint_config.get("fail_on", LINT_FAIL_ON_DEFAULT)
    fail_on = parse_fail_on(fail_on_value)
    all_warnings = bool(lint_config.get("all_warnings", True))
    status_trust = bool(getattr(args, "status_trust", False) or lint_config.get("status_trust_mismatch", False))

    # 2) DLL 로 점검
    start_time = time.time()
    try:
        configure_from_config(config)
        report = validate_bundle(bundle_dir, errorbook=errorbook_path, all_warnings=all_warnings,
                                 status_trust_mismatch=status_trust)
    except Exception as e:
        print(f'[error]run_lint_okf=>DLL 점검 실패: {e}')
        return LINT_EXIT_MISSING
    elapsed_time = "{:.2f}".format(time.time() - start_time)
    exit_code, hits = lint_exit_code(report=report, fail_on=fail_on)

    # 3) 출력
    if getattr(args, "json", False):
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return exit_code

    print('=' * 80)
    print(f'*OKF 번들 점검:{bundle_dir}')
    print(f'*DLL:{report.get("okfb_version", "0.1.1 이하")}  개념 {report.get("concepts", 0)}개'
          f'  적합:{"예" if report.get("conformant") else "아니오"}  오류 {report.get("error_count", 0)} · 경고 {report.get("warning_count", 0)}'
          f'  {elapsed_time}초')
    if report.get("legacy"):
        print(f'[info] {report.get("legacy_reason", "DLL 이 옛 판")} → 기존 okfb_validate 로 봄 (경고 200개 한도 · 오류장부 없음).'
              f' 새 규칙 · 수정 제안 · 오류장부는 OKF-WikiBuilder 0.1.2 이상 필요')
    for line in format_lint_table(report):
        print(line)
    suggestion_lines = format_lint_suggestions(report)
    if suggestion_lines:
        print('*수정 제안 (파일은 고치지 않음):')
        for line in suggestion_lines:
            print(line)
    errorbook = report.get("errorbook")
    if errorbook:
        summary = errorbook.get("summary", {})
        print(f'*오류장부:{errorbook.get("path")}  new {summary.get("new", 0)} · open {summary.get("open", 0)} · closed {summary.get("closed", 0)}')
        if errorbook.get("warning"):
            print(f'[info] {errorbook["warning"]}')

    # 4) 판정
    if exit_code == LINT_EXIT_FAIL:
        print(f'*판정:실패 (--fail-on {",".join(fail_on)} 에 걸림: {",".join(hits)})')
    else:
        print(f'*판정:통과 (--fail-on {",".join(fail_on)})')
    print('=' * 80)
    return exit_code


# [bong][2026-12-18] AR-017 쪽 선택 이유 → 화면 표시 (status --ocr-pages)
REASON_LABELS = {
    "figure": "그림", "table": "표", "figure+table": "그림+표", "enough_digits": "글자층 숫자 충분",
    "already_ocr": "파서가 이미 OCR", "page_limit": "쪽 상한 넘음",
    "table_only_skipped": "표만 있는 쪽 (figure_ocr_tables 끔)",     # [bong][2026-12-18] 사용자 결정 "ocr_error": "OCR 실패", "no_figure": "그림 · 표 없음",
}


#----------------------------------------------------------------------
# [bong][2026-12-18] AR-017 문서 하나의 그림 OCR 쪽 표 만들기 (status --ocr-pages) — 순수 함수 (시험용)
# -in : document = documents 행 {"path", "title", "ocr_fill": {"picked_pages", "merged_pages", "ocr_ms", "pages": [...]}}
# -out: lines:list = 출력할 줄들
#----------------------------------------------------------------------
def format_ocr_fill_lines(document:dict)->list:
    lines:list = []
    title = document.get("title") or document.get("path") or ""
    fill_info = document.get("ocr_fill")
    if not fill_info:
        lines.append(f'*{title}: 그림 쪽 OCR 기록 없음 (figure_ocr 를 켜고 색인한 문서만 기록이 있음)')
        return lines

    lines.append(f'*{title}: OCR {fill_info.get("picked_pages", 0)}쪽 · 합침 {fill_info.get("merged_pages", 0)}쪽'
                 f' · {fill_info.get("ocr_ms", 0) / 1000:.1f}초')
    if fill_info.get("skipped"):
        lines.append(f'\t건너뜀:{fill_info["skipped"]}')
    lines.append('\t쪽 | 이유 | 그림 | 표 | 글자층 숫자 | OCR 숫자 | 합침')
    for page_record in fill_info.get("pages") or []:
        reason = page_record.get("reason", "")
        reason_label = REASON_LABELS.get(reason, reason)
        merged_label = "-"
        if page_record.get("picked"):
            merged_label = "아니오"
            if page_record.get("merged"):
                merged_label = "예"
        lines.append(f'\t{page_record.get("page")} | {reason_label} | {page_record.get("figure_blocks", 0) + page_record.get("figure_objects", 0)}'
                     f' | {page_record.get("table_blocks", 0)} | {page_record.get("text_digits", 0)}'
                     f' | {page_record.get("ocr_digits", 0)} | {merged_label}')
    return lines


#----------------------------------------------------------------------
# [bong][2026-12-18] AR-017 status --ocr-pages <문서> => 이름(제목 · 경로 일부)이 맞는 문서마다 그림 OCR 쪽 표
# -in : db = 색인 DB, name = '37_청탁금지법_Q&A_사례집'
# -out: exit_code:int = 0=찾음, 1=문서 없음
#----------------------------------------------------------------------
def print_ocr_fill_pages(db, name:str)->int:
    pattern = re.escape(name)                   # 사용자가 준 글을 그대로 찾기 (정규식 기호를 글자로)
    query = {"$or": [{"title": {"$regex": pattern}}, {"path": {"$regex": pattern}}]}
    documents = list(db.documents.find(query, {"title": 1, "path": 1, "ocr_fill": 1}).limit(20))
    if len(documents) == 0:
        print(f'[error]문서를 찾지 못함:{name}')
        return 1
    for document in documents:
        for line in format_ocr_fill_lines(document):
            print(line)
    return 0


#----------------------------------------------------------------------
# status 명령 => 색인 현황 (문서 형식별 수 · 실패 문서 · 최근 색인 기록)
# -in : config = 설정 dict
# -option : ocr_pages = [bong][2026-12-18] AR-017 문서 이름 — 주면 그 문서의 그림 OCR 쪽 표만 (default='')
# -out: exit_code:int = 0
#----------------------------------------------------------------------
def run_status(config:dict, ocr_pages:str="")->int:
    client = MongoClient(config["mongo"]["uri"], tz_aware=True)
    #==============================================================
    # [bong][2026-12-18] AR-017 --ocr-pages : 문서 하나의 쪽 표만 보이고 끝
    #==============================================================
    if ocr_pages:
        print('=' * 80)
        print(f'*DB:{config["mongo"]["db"]}')
        exit_code = print_ocr_fill_pages(db=client[config["mongo"]["db"]], name=ocr_pages)
        print('=' * 80)
        client.close()
        return exit_code
    #==============================================================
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
# [bong][2026-12-17] 답 생성 정보 한 줄 => 답 끝 '*시간:' 아래에 모델 · TTFT · LLM응답 · TPS · 출력 토큰
#   => [bong][2026-12-17] 이름 · 순서 바꿈 (사용자 요청)
#      · TTFT     = 질문을 넣은 때 → 화면 첫 답 글자 (예전 '첫 글자', 검색 · 판단까지 포함한 체감 시간)
#      · LLM응답  = 답 생성 요청 → 첫 토큰 (예전 'TTFT', LLM 서버만의 시간)
#      · 순서     = 모델 → TTFT → LLM응답 → TPS → 출력
# -in : generation = result["generation"]
#        = {"model":"/Volumes/데이터/model/qwen4-35b-a3b-reap25-ssd","ttft_ms":412.3,"ttft_mode":"stream","tps":41.8,"tokens_out":118}
# -option : first_char_ms = 질문 시작 → 화면 첫 답 글자(ms), 스트리밍일 때만 — 없으면 TTFT 칸을 안 찍음 (default=None)
# -out: line:str = '*생성:qwen4-35b-a3b-reap25-ssd TTFT:9.8초 LLM응답:0.41초 TPS:41.8토큰/초 출력:118토큰'
#        생성 정보가 없으면(답을 안 만듦 · 오류) ''
#----------------------------------------------------------------------
def generation_line(generation:dict|None, first_char_ms:float|None=None)->str:
    if not generation:
        return ''

    # 1) 모델 이름 — 설정은 경로('/Volumes/.../qwen4-35b-a3b-reap25-ssd')나 repo id('mlx-community/…')라 끝 이름만
    model_name = generation.get("model") or "-"
    short_model_name = model_name.rstrip("/").split("/")[-1]

    # 2) TTFT — 질문을 넣은 때 → 화면 첫 답 글자 (스트리밍일 때만 잴 수 있음)
    ttft_part = ''
    if first_char_ms is not None:
        ttft_part = f' TTFT:{first_char_ms / 1000:.1f}초'

    # 3) LLM응답 — 생성 요청 → 첫 토큰 (derived = 스트리밍 안 쓸 때 '요청~응답 − 생성 시간' 으로 어림한 값이라 '≈' 표시)
    llm_ttft_ms = generation.get("ttft_ms")
    llm_response_text = '-'
    if llm_ttft_ms is not None:
        llm_response_text = f'{llm_ttft_ms / 1000:.2f}초'
        if generation.get("ttft_mode") == "derived":
            llm_response_text = '≈' + llm_response_text

    # 4) TPS — 생성 속도
    tps = generation.get("tps")
    tps_text = '-'
    if tps is not None:
        tps_text = f'{tps:.1f}토큰/초'

    # 5) 한 줄로 — 모델 → TTFT → LLM응답 → TPS → 출력
    line = (f'*생성:{short_model_name}{ttft_part} LLM응답:{llm_response_text} TPS:{tps_text}'
            f' 출력:{generation.get("tokens_out", 0)}토큰')
    return line


#----------------------------------------------------------------------
# [bong][2026-12-07] 답 결과 출력 => ask · chat 이 같이 쓰려고 run_ask 에서 떼어 냄 (출력 모양은 예전과 같음)
# -in : question = '경조사 휴가는 며칠이야?'
# -in : result = pipeline.ask(...) 의 결과 dict
# -option : detail = True 면 시간 · 호출 · 경로 · 라운드까지 모두, False 면 답과 근거만 (default=True)
# [bong][2026-12-16] AR-010 -option : streamed = True 면 머리(질문 · 답)를 안 찍음 — StreamView 가 이미 흘려 찍었으므로
#           show_evidence = False 면 근거 목록을 안 찍음 — 흘리기 전에 같은 근거를 찍었을 때 (default=True)
# [bong][2026-12-17] -option : first_char_ms = 스트리밍일 때 화면 첫 답 글자 시각(ms) — 생성 줄에 같이 (default=None)
#----------------------------------------------------------------------
def print_result(question:str, result:dict, detail:bool=True, streamed:bool=False, show_evidence:bool=True,
                 first_char_ms:float|None=None):
    if not streamed:
        print('=' * 80)
        print(f'*질문:{question}')
        print(f'*답:{result["answer"]}')
    if show_evidence:
        if streamed:
            print('*근거(최종):')                 # [bong][2026-12-16] AR-010 흘리기 전 근거와 달라졌을 때 (거절 재시도 등)
        else:
            print('*근거:')
        for evidence in result["evidence"]:
            rel = evidence["rel"]
            rel_text = f'{rel:.2f}' if rel is not None else '-'
            # [bong][2026-12-16] AR-003 판 묶음 문서면 판 표시 '(2025-04-01 시행 · 현행)' 를 제목 뒤에
            version_text = f' ({evidence["version"]})' if evidence.get("version") else ''
            print(f'\t[{evidence["eid"]}] {evidence["doc_title"]}{version_text} rel={rel_text} 청크 {evidence["chunk_ids"]}')

    #==============================================================
    # [bong][2026-12-16] AR-003 판 필터 — 방식 · 기준일 · 출처 · 걸러진 문서 수 (자세히 보기와 간단히 보기 모두)
    #==============================================================
    version = result.get("version") or {}
    if version:
        print(f'*판 필터:{version.get("filter")} 기준일:{version.get("date") or version.get("label_date")}'
              f'({version.get("source")}) 걸러진 문서:{len(version.get("excluded_docs") or [])}개'
              f' · 청크:{version.get("excluded_chunks", 0)}개')
    #==============================================================

    #==============================================================
    # [bong][2026-12-07] 간단히 보기 => 걸린 시간 한 줄만 보이고 끝
    #==============================================================
    if not detail:
        total_ms = result["timings_ms"].get("total", 0)     # 전체 걸린 시간(ms)
        print(f'*시간:{total_ms / 1000:.1f}초 경로:{result.get("route")}')
        # [bong][2026-12-17] 모델 · TTFT · TPS 한 줄 (생성 정보가 없으면 안 찍음)
        generation_text = generation_line(generation=result.get("generation"), first_char_ms=first_char_ms)
        if generation_text:
            print(generation_text)
        print('=' * 80)
        return
    #==============================================================

    print(f'*시간(ms):{result["timings_ms"]}')
    # [bong][2026-12-17] 모델 · TTFT · TPS 한 줄 (자세히 보기에서도)
    generation_text = generation_line(generation=result.get("generation"), first_char_ms=first_char_ms)
    if generation_text:
        print(generation_text)
    print(f'*호출:{result["counts"]}')
    if result["degraded"]:
        print(f'*빠진 기능:{result["degraded"]}')
    # [bong][2026-12-01] auto 경로 — 고른 경로 · 유형 · J4 · 검증
    print(f'*경로:{result.get("route")} 유형:{result.get("qtype")} J0={result.get("chitchat_p")} J4={result.get("p_j4")} '
          f'올림:{result.get("route_upgraded")}({result.get("upgrade_reason")})')
    if result.get("verify"):
        #==============================================================
        # [bong][2026-12-17] AR-011 모순 문장이 있으면 같은 줄 뒤에 (polarity 꺼짐 · 모순 없음이면 예전과 같은 줄)
        #==============================================================
        verify_line = f'*검증:{result["verify"].get("verdict")} 걸린 문장:{result["verify"].get("failed")}'
        contradicted_sentences = result["verify"].get("contradicted") or []
        if len(contradicted_sentences) > 0:
            verify_line = f'{verify_line} 모순 문장:{contradicted_sentences}'
        print(verify_line)
        #==============================================================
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
    #==============================================================
    # [bong][2026-12-16] AR-010 스트리밍이면 사건을 받아 답을 흘려 찍고, 끝에 상세 꼬리만
    #==============================================================
    use_stream = cli_stream_enabled(config=config, args=args)
    view = None
    try:
        if use_stream:
            view = make_stream_view(config=config, question=args.question, detail=True)
            result = await pipeline.ask(args.question, mode=args.mode, on_event=view.on_event)
        else:
            result = await pipeline.ask(args.question, mode=args.mode)
    finally:
        await pipeline.aclose()
        recorder.close()

    if view is not None:
        print_result(question=args.question, result=result, detail=True, streamed=True,
                     show_evidence=view.evidence_changed(result["evidence"]),
                     first_char_ms=view.first_char_ms)          # [bong][2026-12-17] 첫 글자 시각
    else:
        print_result(question=args.question, result=result, detail=True)
    #==============================================================

    # [bong][2026-12-16] AR-010 SC-001 측정 — 첫 글자 · 끝 시각을 한 줄 JSON 으로 덧붙임
    if getattr(args, "timing_log", ""):
        write_timing_log(path=args.timing_log, question=args.question, result=result, view=view, mode=args.mode)
    return 0


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-010 이번 실행에서 스트리밍을 쓸지 => --stream · --no-stream 이 있으면 그것, 없으면 [cli].stream
#   => 설정에 없으면 켬 (DEFAULT_CLI_STREAM) — 끄려면 config/config.toml [cli] stream = false 또는 --no-stream
#   => [bong][2026-12-17] 사용자 결정으로 기본 끔 → 켬 (스펙 FR-008 대로)
# -in : config, args (args.stream = True | False | None)
# -out: use_stream:bool
#----------------------------------------------------------------------
DEFAULT_CLI_STREAM = True     # [bong][2026-12-17] 기본 켬 (사용자 결정)


def cli_stream_enabled(config:dict, args)->bool:
    flag = getattr(args, "stream", None)
    if flag is not None:
        return bool(flag)
    cli_config = config.get("cli") or {}
    return bool(cli_config.get("stream", DEFAULT_CLI_STREAM))


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-010 화면 만들기 => 근거 줄 떼기 설정([generate].evidence_line)을 화면 정리에도 씀
# -in : config, question = '경조휴가 며칠?', detail = 자세히 보기
# -out: StreamView
#----------------------------------------------------------------------
def make_stream_view(config:dict, question:str, detail:bool)->StreamView:
    evidence_line = bool((config.get("generate") or {}).get("evidence_line", False))
    return StreamView(question=question, detail=detail, evidence_line=evidence_line)


#----------------------------------------------------------------------
# [bong][2026-12-16] AR-010 첫 글자 · 끝 시각 기록 (SC-001) => 파일 끝에 JSON 한 줄
# -in : path = 'eval/runs/ttft.jsonl', question, result, view = StreamView 또는 None (비스트리밍), mode
#----------------------------------------------------------------------
def write_timing_log(path:str, question:str, result:dict, view, mode:str):
    timings = result.get("timings_ms") or {}
    row = {"question": question, "mode": mode, "route": result.get("route"), "stream": view is not None,
           "total_ms": timings.get("total"), "generate_ms": timings.get("generate"),
           "answer_chars": len(result.get("answer") or ""), "refused": result.get("refused")}
    if view is not None:
        row.update(view.timing())
    else:
        # 비스트리밍은 답 전체가 한 번에 찍히므로 첫 글자 시각 = 끝 시각 (ask 가 끝난 뒤)
        row["first_char_ms"] = timings.get("total")
        row["done_ms"] = timings.get("total")
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


#----------------------------------------------------------------------
# [bong][2026-12-07] chat 명령 안내 글 (시작할 때 · /help 때 보여 줌)
#----------------------------------------------------------------------
CHAT_HELP = """[대화형] 질문을 입력하고 Enter. 앞 대화를 이어서 묻습니다 (예: "그럼 부장은?").
  /new     새 대화 (앞 대화 지움)
  /detail  자세히 보기 켜기 · 끄기 (시간 · 호출 · 경로 · 라운드)
  /history 지금까지 대화 보기
  Ctrl+C   답을 흘려 쓰는 중이면 그 답만 멈춤 (대화 기록에 안 넣음), 질문 입력 중이면 끝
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
    use_stream = cli_stream_enabled(config=config, args=args)      # [bong][2026-12-16] AR-010
    print(f'*DB:{config["mongo"]["db"]} 경로:{args.mode} 스트리밍:{"켬" if use_stream else "끔"}')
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

            #==============================================================
            # 3) 답 받기 — 앞 대화를 같이 넘김
            # [bong][2026-12-16] AR-010 질문 하나를 작업(Task)으로 돌리고, 그동안 Ctrl+C 는 그 작업만 취소 (앱은 안 끝남)
            #   => 취소하면 LLM 스트림 연결이 닫혀 서버 생성도 멈춤. 답은 대화 기록에 안 넣음
            #==============================================================
            view = None
            if use_stream:
                view = make_stream_view(config=config, question=question, detail=detail)
                ask_coroutine = pipeline.ask(question, history=history, mode=args.mode, on_event=view.on_event)
            else:
                ask_coroutine = pipeline.ask(question, history=history, mode=args.mode)
            ask_task = asyncio.create_task(ask_coroutine)
            cancel_installed = install_cancel_handler(ask_task)
            try:
                result = await ask_task
            except asyncio.CancelledError:
                print('\n(답변 중단)')
                continue
            except Exception as e:
                print(f'[error]run_chat=>{e}')
                continue
            finally:
                if cancel_installed:
                    asyncio.get_running_loop().remove_signal_handler(signal.SIGINT)
            #==============================================================

            # 4) 보여 주고, 이번 질문 · 답을 앞 대화에 더함
            if view is not None:
                print_result(question=question, result=result, detail=detail, streamed=True,
                             show_evidence=view.evidence_changed(result["evidence"]),   # [bong][2026-12-16] AR-010
                             first_char_ms=view.first_char_ms)                          # [bong][2026-12-17] 첫 글자 시각
            else:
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
# [bong][2026-12-16] AR-010 Ctrl+C(SIGINT) 를 받으면 질문 작업만 취소하게 걸기
# => 이벤트 루프의 신호 처리기라 Windows 처럼 못 거는 곳에서는 False (그때는 Ctrl+C 가 예전처럼 앱을 끝냄)
# -in : ask_task = asyncio.Task
# -out: installed:bool = 걸었으면 True (끝나면 remove_signal_handler 로 뗀다)
#----------------------------------------------------------------------
def install_cancel_handler(ask_task)->bool:
    try:
        asyncio.get_running_loop().add_signal_handler(signal.SIGINT, ask_task.cancel)
        return True
    except (NotImplementedError, RuntimeError):
        return False


#----------------------------------------------------------------------
# [bong][2026-12-17] AR-012 --alphas '0.05,0.1' → [0.05, 0.1] (비우면 None = 설정값 · 기본값)
# -in : value = '0.05,0.1,0.15,0.2'
# -out: alphas:list|None
#----------------------------------------------------------------------
def parse_alphas(value:str):
    if not value:
        return None
    alphas:list = []
    for part in value.split(","):
        part = part.strip()
        if part:
            alphas.append(float(part))
    return alphas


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
# [bong][2026-12-18] AR-016 eval polarity-review => 검수 대기열(--reviewer) 또는 두 검수자 일치도(--agree a,b)
#   => 검수 CLI 는 질의가 아니라 obs 기록을 남기지 않음 (plan Constitution Check)
# -in : config, args (reviewer · file · redo · agree)
# -out: exit_code:int (0=정상, 2=입력 잘못)
#----------------------------------------------------------------------
def run_polarity_review(config:dict, args)->int:
    from .polarity import load_label_rows, review_agreement, review_file_path, review_queue
    review_dir = os.path.join(config.get("_root", os.getcwd()), POLARITY_DIR)        # eval/polarity

    #-------------------------------------------------------------------
    if args.agree:                                 # 두 검수자 일치도
        reviewers = [name.strip() for name in args.agree.split(",") if name.strip()]
        if len(reviewers) != 2:
            print('[error]polarity-review=>--agree 는 검수자 두 명 (예: --agree bong,kim)')
            return 2
        rows_a = load_label_rows(review_file_path(review_dir=review_dir, reviewer=reviewers[0]))
        rows_b = load_label_rows(review_file_path(review_dir=review_dir, reviewer=reviewers[1]))
        result = review_agreement(rows_a=rows_a, rows_b=rows_b)
        print("=" * 80)
        print(f'*검수자:{reviewers[0]} 대 {reviewers[1]} 공통:{result["n_common"]} '
              f'{reviewers[0]}만:{result["n_a_only"]} {reviewers[1]}만:{result["n_b_only"]}')
        if result["kappa"] is None:
            print('*공통 판정이 없어 κ 를 낼 수 없음')
            return 0
        print(f'*일치율:{result["agree_rate"]:.3f} Cohen κ:{result["kappa"]:.3f}')
        print(f'*혼동표 ({reviewers[0]} 행 → {reviewers[1]} 열):')
        for verdict_a, row in sorted(result["confusion"].items()):
            parts = [f'{verdict_b}={count}' for verdict_b, count in sorted(row.items())]   # 'contradict=3' 꼴
            print(f'\t{verdict_a}\t' + " ".join(parts))
        print(f'*불일치:{len(result["disagreements"])}건')
        for entry in result["disagreements"]:
            print(f'\t{entry["id"]}\t{reviewers[0]}={entry["a"]}\t{reviewers[1]}={entry["b"]}\t{entry["sentence"][:80]}')
        return 0

    #-------------------------------------------------------------------
    if not args.reviewer:                          # 검수 대기열
        print('[error]polarity-review=>--reviewer 가 필요함 (예: --reviewer bong)')
        return 2
    candidates_path = args.file or os.path.join(review_dir, "manual_candidates.jsonl")
    if not os.path.isabs(candidates_path):
        candidates_path = os.path.join(config.get("_root", os.getcwd()), candidates_path)
    if not os.path.isfile(candidates_path):
        print(f'[error]polarity-review=>후보 파일 없음:{candidates_path}')
        return 2
    out_path = review_file_path(review_dir=review_dir, reviewer=args.reviewer)
    review_queue(candidates_path=candidates_path, reviewer=args.reviewer, out_path=out_path, redo=args.redo)
    return 0


#----------------------------------------------------------------------
# [bong][2026-12-01] eval 명령 => run · report · search · packets · score
# -in : config, args
# -out: exit_code:int
#----------------------------------------------------------------------
async def run_eval_command(config:dict, args)->int:
    #==============================================================
    # [bong][2026-12-18] AR-016 --name 은 polarity-review · split-check · jev-calib --samples --group-by 에서만 빼도 됨
    #   => 예전에는 argparse 가 --name 을 필수로 막았음 → 다른 명령은 여기서 똑같이 막음 (종료 코드 2)
    #==============================================================
    is_name_optional = args.action in NAME_OPTIONAL_ACTIONS
    is_group_samples = args.action == "jev-calib" and bool(args.samples) and bool(args.group_by)
    if not args.name and not is_name_optional and not is_group_samples:
        print(f'[error]eval {args.action}=>--name 이 필요함 (결과 이름, eval/runs/<이름>.jsonl)')
        return 2
    #==============================================================
    #-------------------------------------------------------------------
    if args.action == "run":
        recorder = make_recorder(config=config, enabled=not args.no_obs)
        try:
            await run_eval(config=config, set_name=args.set, name=args.name, limit=args.limit,
                           generate=not args.no_generate, recorder=recorder,
                           overrides=parse_overrides(args.override), mode=args.mode,
                           stream_check=args.stream_check)     # [bong][2026-12-16] AR-010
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
        #==============================================================
        # [bong][2026-12-17] AR-013 kopub 평가는 전용 DB 에서만 (운영 DB 보호, FR-003) — 종료 코드 2
        #==============================================================
        if args.set == "kopub":
            from .kopub import kopub_db_allowed, kopub_settings
            if not kopub_db_allowed(db_name=config["mongo"]["db"], config=config):
                print(f'[error][eval search] kopub 평가는 --db {kopub_settings(config=config)["db"]} '
                      f'(또는 그 이름_꼬리) 에서만 돌립니다 — 지금 DB:{config["mongo"]["db"]}')
                return 2
        #==============================================================
        # [bong][2026-12-16] AR-009 --variants (분석기 변형 '<방식>@<분석기>' 포함) · --dump-candidates
        variant_names = [variant.strip() for variant in args.variants.split(",") if variant.strip()]   # 'a,b' → ['a','b']
        await run_search_compare(config=config, set_name=args.set, name=args.name, variants=variant_names,
                                 dump_candidates=args.dump_candidates)
    #-------------------------------------------------------------------
    elif args.action == "rerank-sim":             # [bong][2026-12-16] AR-009 저장한 후보로 리랭커 생략 규칙 모의 실험
        from .rerank_sim import run_rerank_sim
        names = [name.strip() for name in args.name.split(",") if name.strip()]     # 'c_v2,c_gov' → 여러 평가셋
        run_rerank_sim(config=config, names=names, out_name=args.out)
    #-------------------------------------------------------------------
    elif args.action == "packets":
        make_packets(config=config, name=args.name, batches=args.batches,
                     judge_input=args.judge_input)          # [bong][2026-12-17] AR-014 판정 방식 기록
    #-------------------------------------------------------------------
    elif args.action == "score":
        result = await score_ac(config=config, name=args.name, judge=args.judge)   # [bong][2026-12-17] AR-014 판정자 꼬리표
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    #==============================================================
    # [bong][2026-12-17] AR-014 eval compare — 두 결과 비교 (종료 코드 0 정상 · 2 입력 오류)
    #   --name 기준(쉼표로 여러 회 → 문항별 평균), --vs 비교. 'RUN@판정자' 는 <RUN>.ac.<판정자>.json
    #==============================================================
    elif args.action == "compare":
        from .compare import run_compare          # numpy 가 필요한 명령이라 이때만 가져옴
        base_names = [name.strip() for name in args.name.split(",") if name.strip()]   # 'a,b' → ['a','b']
        new_names = [name.strip() for name in args.vs.split(",") if name.strip()]
        if len(new_names) == 0:
            print('[error][eval compare] --vs 로 비교할 결과 이름을 주세요 (예: --vs new1,new2)')
            return 2
        outcome = run_compare(config=config, base_names=base_names, new_names=new_names, metric=args.metric,
                              rounds=args.rounds, seed=args.seed, force=args.force, out_name=args.out)
        return outcome["exit_code"]
    #-------------------------------------------------------------------
    elif args.action == "agree":                  # [bong][2026-12-17] AR-014 판정자 2종 일치도 (사실 단위 Cohen κ)
        from .compare import run_agree
        judge_names = [judge.strip() for judge in args.judges.split(",") if judge.strip()]   # 'claude,qwen4' → 두 판정자
        outcome = run_agree(config=config, name=args.name, judges=judge_names)
        return outcome["exit_code"]
    #==============================================================
    #==============================================================
    # [bong][2026-12-17] AR-013 KoPub-VDR 원본 변환 · 놓친 문항 진단 (kopub.py)
    #==============================================================
    elif args.action == "kopub-import":
        from .kopub import import_kopub, kopub_settings, project_dir_path
        if not args.src:
            print('[error][eval kopub-import] --src 로 원본 폴더를 주세요 (예: dataset/KoPub_VDR/_raw)')
            return 2
        kopub_config = kopub_settings(config=config)
        #==============================================================
        # [bong][2026-12-18] AR-017 --with-image : 쪽 그림 PDF — --out 폴더 · 평가셋 이름을 글 PDF 판과 따로
        #   => --out 이 없으면 dataset/KoPub_VDR/docs_img, 평가셋은 [eval.kopub].evalset 이름에 _img 를 붙임
        #==============================================================
        out_docs = kopub_config["docs_dir"]
        out_evalset = kopub_config["evalset"]
        if args.with_image:
            out_docs = args.out or os.path.join(os.path.dirname(os.path.normpath(kopub_config["docs_dir"])), "docs_img")
            evalset_stem, evalset_ext = os.path.splitext(kopub_config["evalset"])
            out_evalset = f'{evalset_stem}_img{evalset_ext}'
        elif args.out:
            out_docs = args.out
        #==============================================================
        import_kopub(src=project_dir_path(config, args.src),
                     out_docs=project_dir_path(config, out_docs),
                     out_evalset=project_dir_path(config, out_evalset),
                     limit_docs=args.limit_docs, font_path=args.font, force=args.rewrite_pdf,
                     prefer=args.prefer_text, with_image=args.with_image)
    #-------------------------------------------------------------------
    elif args.action == "kopub-diag":
        from .kopub import kopub_db_allowed, kopub_settings, run_kopub_diag
        if not kopub_db_allowed(db_name=config["mongo"]["db"], config=config):
            print(f'[error][eval kopub-diag] --db {kopub_settings(config=config)["db"]} (또는 그 이름_꼬리) 에서만 — '
                  f'지금 DB:{config["mongo"]["db"]}')
            return 2
        outcome = run_kopub_diag(config=config, name=args.name, variant=args.variant,
                                 candidates_name=args.candidates, base_variant=args.base_variant,
                                 vs_names=[vs.strip() for vs in args.vs_name.split(",") if vs.strip()],   # 'a,b' → ['a','b']
                                 diag_metric=args.diag_metric)
        return outcome["exit_code"]
    #==============================================================
    #-------------------------------------------------------------------
    elif args.action == "nav":                    # [bong][2026-12-09] 검색 없이 OKF 번들 탐색으로 답하기
        await run_eval_nav(config=config, set_name=args.set, name=args.name, limit=args.limit)
        summary = report(config=config, name=args.name)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    #-------------------------------------------------------------------
    elif args.action == "ragas":                  # [bong][2026-12-16] AR-005 저장된 평가 결과를 RAGAS 로 채점 (답변 모델과 다른 채점 모델)
        from .ragas_eval import run_ragas         # 이 명령일 때만 가져옴 (ragas 는 선택 설치)
        summary, exit_code = await run_ragas(config=config, name=args.name, judge_config_path=args.judge_config,
                                             tag=args.tag, limit=args.limit)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return exit_code
    #-------------------------------------------------------------------
    elif args.action == "jev-calib":              # [bong][2026-12-16] AR-008 Jev 판정 성적표 (+ --fit 보정표 · 문턱 제안)
        from .calibrate import run_jev_calib      # 이 명령일 때만 가져옴 (numpy · scipy · sklearn · matplotlib 는 선택 설치)
        names = [name.strip() for name in args.name.split(",") if name.strip()]     # 'run1,run2' → 여러 run
        #==============================================================
        # [bong][2026-12-18] AR-016 --group-by + --samples : 이미 모은 표본만으로 그룹별 보정표 · 지표표 (평가 run · obs · Jev 안 부름)
        #==============================================================
        if args.group_by and args.samples and not args.conformal:
            from .calibrate import run_group_calibration_from_file
            out_name = args.out
            if not out_name and len(names) > 0:
                out_name = names[0]
            if not out_name:
                print('[error]jev-calib --group-by=>결과 폴더 이름이 필요함 (--out 또는 --name)')
                return 2
            group_result = run_group_calibration_from_file(config=config, samples_path=args.samples, out_name=out_name,
                                                           fit=args.fit, group_by=args.group_by)
            return group_result["exit_code"]
        #==============================================================
        #==============================================================
        # [bong][2026-12-17] AR-012 --conformal --samples : 이미 모은 표본만으로 α별 J9 문턱 · 거래표 (평가 run · obs 안 읽음)
        #==============================================================
        if args.conformal and args.samples:
            from .conformal import run_conformal
            out_dir = os.path.join(config.get("eval", {}).get("calib", {}).get("out_dir", "eval/calib"), args.out or names[0])
            conformal_result = run_conformal(config=config, samples_path=args.samples, out_dir=out_dir,
                                             alphas=parse_alphas(args.alphas), rounds=args.rounds or 1000,
                                             seed=args.seed if args.seed is not None else 0,
                                             unit=args.conformal_unit, min_items=args.min_items)
            return conformal_result["exit_code"]
        #==============================================================
        #==============================================================
        # [bong][2026-12-17] AR-011 --polarity-labels : --name 은 결과 폴더 이름으로만 쓰고 평가 run 은 읽지 않음
        #==============================================================
        run_names = names
        out_name = args.out
        if args.polarity_labels:
            run_names = []
            if not out_name:
                out_name = names[0]
        #==============================================================
        result = run_jev_calib(config=config, names=run_names, fit=args.fit, out_name=out_name,
                               calib_out=args.calib_out, j7_testset=args.j7_testset,
                               polarity_labels=args.polarity_labels,          # [bong][2026-12-17] AR-011 모순 라벨
                               group_by=args.group_by)                        # [bong][2026-12-18] AR-016 그룹별 보정 (없으면 예전과 같음)
        #==============================================================
        # [bong][2026-12-17] AR-012 --conformal : 방금 모은 표본(samples.jsonl)으로 이어서 conformal 표
        #==============================================================
        if args.conformal and result["exit_code"] == 0:
            from .conformal import run_conformal
            conformal_result = run_conformal(config=config, samples_path=os.path.join(result["out_dir"], "samples.jsonl"),
                                             out_dir=result["out_dir"], alphas=parse_alphas(args.alphas),
                                             rounds=args.rounds or 1000, seed=args.seed if args.seed is not None else 0,
                                             unit=args.conformal_unit, min_items=args.min_items)
            return conformal_result["exit_code"]
        #==============================================================
        return result["exit_code"]
    #-------------------------------------------------------------------
    elif args.action == "polarity-review":        # [bong][2026-12-18] AR-016 모순 라벨 사람 검수 대기열 · 두 검수자 κ
        return run_polarity_review(config=config, args=args)
    #-------------------------------------------------------------------
    elif args.action == "split-check":            # [bong][2026-12-18] AR-016 평가셋 · 보정용 셋 겹침 · 문서군별 문항 수
        from .evalsets import DEFAULT_MIN_GROUP_ITEMS, run_split_check
        evalset_paths = [path.strip() for path in args.evalset.split(",") if path.strip()]   # 쉼표로 여러 평가셋
        min_group_items = DEFAULT_MIN_GROUP_ITEMS
        if args.min_items > 0:
            min_group_items = args.min_items
        outcome = run_split_check(config=config, evalset_paths=evalset_paths, calibset_path=args.calibset,
                                  min_group_items=min_group_items)
        return outcome["exit_code"]
    #-------------------------------------------------------------------
    elif args.action == "jev-drift":              # [bong][2026-12-16] AR-008 운영 중 Jev 확률 분포 감시 (PSI)
        from .calibrate import run_jev_drift
        result = run_jev_drift(config=config, name=args.name, days=args.days, calibration_path=args.calibration)
        return result["exit_code"]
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
    # [bong][2026-12-16] 기본 설정을 config/ 폴더로 옮김 => ./config/config.toml (이름만 주면 config/ 안에서 찾음)
    arg_parser.add_argument("--config", default=os.path.join(os.getcwd(), CONFIG_DIR_NAME, DEFAULT_CONFIG_NAME),
                            help="설정 파일 (default=./config/config.toml, 이름만 주면 config/ 안에서 찾음)")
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

    # [bong][2026-12-16] lint-okf — OKF 번들 점검 · 오류장부 (AR-002, OKF-WikiBuilder DLL okfb_validate_ex)
    lint_okf_parser = commands.add_parser("lint-okf", help="OKF 번들 점검 (끊긴 링크 · 고아 · 출처 없음 · 제목 중복 · 빈 본문)")
    lint_okf_parser.add_argument("--bundle", default=None, help="점검할 번들 폴더 (없으면 [okf].bundles 첫 번들)")
    lint_okf_parser.add_argument("--fail-on", default=None,
                                 help="종료 코드 1 로 막을 것: error | warn | never | 코드,코드 (없으면 [okf.lint].fail_on)")
    lint_okf_parser.add_argument("--json", action="store_true", help="DLL 결과 JSON 을 그대로 출력")
    lint_okf_parser.add_argument("--no-errorbook", action="store_true", help="오류장부를 읽고 쓰지 않음")
    lint_okf_parser.add_argument("--status-trust", action="store_true", help="status_trust_mismatch 규칙 켜기 (기본 꺼짐)")

    # status
    status_parser = commands.add_parser("status", help="색인 현황")
    # [bong][2026-12-18] AR-017 그림 · 표 쪽 OCR 대상 쪽 보기
    status_parser.add_argument("--ocr-pages", default="", help="문서 이름(제목 · 경로 일부) — 그 문서의 그림 쪽 OCR 쪽 표")

    # [bong][2026-12-16] versions — 규정 판 메타 보기 · 채우기 (AR-003, 다시 색인하지 않음)
    versions_parser = commands.add_parser("versions", help="규정 판(버전) 메타 보기 · 채우기 (다시 색인 안 함)")
    versions_parser.add_argument("--apply", action="store_true", help="검색 인덱스에 판 필드를 더하고 판 메타를 씀 (없으면 보기만)")
    versions_parser.add_argument("--as-of", default="", help="상태를 볼 기준일 YYYY-MM-DD (없으면 오늘)")
    # [bong][2026-12-18] AR-004 US2 개정 요지 — --summarize 만 주면 보기, --apply 를 같이 주면 documents 에 저장
    versions_parser.add_argument("--summarize", action="store_true",
                                 help="판마다 바로 앞 판 대비 개정 요지 만들기 (LLM 호출, --apply 와 함께면 저장)")
    versions_parser.add_argument("--force", action="store_true",
                                 help="--summarize 에서 두 판 본문이 그대로여도 요지를 다시 만들기")

    # [bong][2026-12-01] ask
    ask_parser = commands.add_parser("ask", help="질문 하나 답하기 (simple 경로)")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--mode", default="simple", choices=["simple", "complex", "auto"], help="[bong][2026-12-01] 경로")
    ask_parser.add_argument("--no-obs", action="store_true", help="실행 기록을 남기지 않음")
    # [bong][2026-12-16] AR-010 답변 스트리밍 — 없으면 [cli].stream (기본 끔)
    ask_parser.add_argument("--stream", action=argparse.BooleanOptionalAction, default=None,
                            help="답을 만들어지는 대로 흘려 찍기 (--no-stream 이면 한 번에)")
    ask_parser.add_argument("--timing-log", default="", help="첫 글자 · 끝 시각을 JSON 한 줄로 덧붙일 파일 (SC-001 측정)")

    # [bong][2026-12-07] chat — 대화형으로 계속 묻기 (앞 대화를 이어 감)
    chat_parser = commands.add_parser("chat", help="대화형으로 계속 묻기 (멀티턴)")
    chat_parser.add_argument("--mode", default="auto", choices=["simple", "complex", "auto"], help="경로 (default=auto, 운영과 같음)")
    chat_parser.add_argument("--stream", action=argparse.BooleanOptionalAction, default=None,
                             help="[bong][2026-12-16] AR-010 답을 흘려 찍기 (--no-stream 이면 한 번에, 없으면 [cli].stream)")
    chat_parser.add_argument("--no-obs", action="store_true", help="실행 기록을 남기지 않음")
    chat_parser.add_argument("--detail", action="store_true", help="처음부터 자세히 보기 (시간 · 호출 · 경로 · 라운드)")

    # [bong][2026-12-01] eval
    eval_parser = commands.add_parser("eval", help="평가")
    eval_parser.add_argument("action", choices=["run", "report", "search", "packets", "score", "nav", "ragas",
                                                "jev-calib", "jev-drift",
                                                "rerank-sim",
                                                "compare", "agree",
                                                "kopub-import", "kopub-diag",    # [bong][2026-12-17] kopub-* = AR-013
                                                "polarity-review", "split-check"])   # [bong][2026-12-18] AR-016
                                                # [bong][2026-12-17] compare · agree = AR-014   # [bong][2026-12-09] nav = OKF 목차 · 링크 탐색 · [bong][2026-12-16] ragas = AR-005 · jev-calib · jev-drift = AR-008 · rerank-sim = AR-009
    eval_parser.add_argument("--set", default="v2", choices=SET_NAMES,
                             help="평가셋 ([bong][2026-12-01] onto = 온톨로지 평가셋, doc2 를 색인한 --db 에서)")
    # [bong][2026-12-18] AR-016 required=True → 실행 때 확인 (polarity-review · split-check 는 --name 없이 돌게)
    eval_parser.add_argument("--name", default="", help="결과 이름 (eval/runs/<이름>.jsonl) — polarity-review · split-check 외에는 필수")
    eval_parser.add_argument("--limit", type=int, default=0, help="문항 수 제한 (0=전부)")
    eval_parser.add_argument("--no-generate", action="store_true", help="답 생성 없이 검색 · 판단만")
    eval_parser.add_argument("--batches", type=int, default=3, help="판정 묶음 파일 수")
    eval_parser.add_argument("--no-obs", action="store_true", help="실행 기록을 남기지 않음")
    eval_parser.add_argument("--mode", default="simple", choices=["simple", "complex", "auto"],
                             help="[bong][2026-12-01] 경로 강제 (11.3-1 경로 비교)")
    eval_parser.add_argument("--override", action="append", default=[],
                             help="설정 덮어쓰기 '절.키=값' (예: analyze.max_evidence=4, 여러 번 가능)")
    eval_parser.add_argument("--stream-check", action="store_true",
                             help="[bong][2026-12-16] AR-010 run: 스트리밍으로 돌려 화면 답 = 저장 답 확인 (요약 stream_mismatch)")
    # [bong][2026-12-16] AR-005 eval ragas 옵션
    eval_parser.add_argument("--judge-config", default="", help="ragas: 채점 모델 설정 파일 ([eval.ragas.judge] 를 이 파일에서 읽음)")
    eval_parser.add_argument("--tag", default="", help="ragas: 결과 파일 꼬리표 (같은 채점 모델로 다시 돌릴 때, 예: r2)")
    # [bong][2026-12-16] AR-008 eval jev-calib · jev-drift 옵션 (--name 은 쉼표로 여러 run: v2 run 들 + gov run)
    eval_parser.add_argument("--fit", action="store_true", help="jev-calib: 보정용 30%% 로 판정별 보정표 + 문턱 제안(suggest.toml)")
    eval_parser.add_argument("--out", default="", help="jev-calib: 결과 폴더 이름 eval/calib/<이름> (default=첫 run 이름)"
                             " · kopub-import: 변환 PDF 폴더 ([bong][2026-12-18] AR-017, 없으면 docs_dir · --with-image 면 docs_img)")
    eval_parser.add_argument("--calib-out", default="", help="jev-calib: 보정표를 이 경로에도 저장 (예: config/jev_calibration/jev-v4-q4_k_m.json)")
    eval_parser.add_argument("--j7-testset", default="", help="jev-calib: J7 라벨 시험지 jsonl (default=[eval.calib].j7_testset)")
    eval_parser.add_argument("--days", type=int, default=7, help="jev-drift: 최근 며칠 obs 를 볼지")
    eval_parser.add_argument("--calibration", default="", help="jev-drift: 기준 분포가 든 보정표 (default=[jev.calibration].file)")
    # [bong][2026-12-17] AR-012 eval jev-calib --conformal 옵션 (부트스트랩 횟수 · 시드는 --rounds · --seed 를 같이 씀)
    eval_parser.add_argument("--conformal", action="store_true", help="jev-calib: J9 conformal 문턱 · α별 거래표 (conformal.md)")
    eval_parser.add_argument("--alphas", default="", help="jev-calib --conformal: 목표 미지지 비율 쉼표 목록 (default=[eval.calib].alphas, 0.05,0.1,0.15,0.2)")
    eval_parser.add_argument("--samples", default="", help="jev-calib --conformal: 기존 표본 파일만으로 (예: eval/calib/ar008_v4/samples.jsonl)")
    eval_parser.add_argument("--conformal-unit", default="", choices=["", "question", "run"],
                             help="jev-calib --conformal: 교환가능 단위 (default=[eval.calib].conformal_unit → question = 같은 질문의 반복 run 을 한 문항으로)")
    eval_parser.add_argument("--min-items", type=int, default=0,
                             help="jev-calib --conformal: 최소 보정용 문항 수 (0=설정값, 기본 30 — 실제 기준 max(이 값, ⌈1/α⌉))")
    # [bong][2026-12-17] AR-011 eval jev-calib --polarity-labels (모순 라벨로 J9 · J9C 성적표, --name 없이도 됨)
    eval_parser.add_argument("--polarity-labels", default="",
                             help="jev-calib: 모순 라벨 파일 (예: eval/polarity/labels.jsonl) — Jev 로 J9 · J9C 를 물어 polarity.md · J9C 줄")
    #==============================================================
    # [bong][2026-12-18] AR-016 eval polarity-review · split-check · jev-calib --group-by 옵션
    #==============================================================
    eval_parser.add_argument("--reviewer", default="", help="polarity-review: 검수자 이름 → eval/polarity/labels_review_<이름>.jsonl")
    eval_parser.add_argument("--file", default="", help="polarity-review: 후보 파일 (default=eval/polarity/manual_candidates.jsonl)")
    eval_parser.add_argument("--redo", action="store_true", help="polarity-review: 이미 판정한 줄도 다시 보기 (마지막 판정이 이김)")
    eval_parser.add_argument("--agree", default="", help="polarity-review: 두 검수자 일치도 'a,b' (Cohen κ · 불일치 목록)")
    eval_parser.add_argument("--group-by", default="", choices=["", "set"],
                             help="jev-calib: 표본을 평가셋(set)별로 나눠 그룹별 보정표 calibration.<그룹>.json · groups.md (없으면 예전과 같음)")
    eval_parser.add_argument("--evalset", default="", help="split-check: 평가셋 경로 쉼표 목록 (default=[eval].evalset_gov_v2,evalset_gov)")
    eval_parser.add_argument("--calibset", default="", help="split-check: 보정용 셋 경로 (default=[eval].calibset_gov)")
    #==============================================================
    # [bong][2026-12-16] AR-009 eval search · rerank-sim 옵션
    eval_parser.add_argument("--variants", default="",
                             help="search: 방식 이름 쉼표 목록 (예: hybrid_1_1,hybrid_1_1+rerank@nori+bigram_0.3, 없으면 전부)")
    eval_parser.add_argument("--dump-candidates", action="store_true",
                             help="search: 갈래 정보 · 후보 · 리랭커 점수를 eval/runs/<이름>.candidates.jsonl 로 (rerank-sim 입력)")
    #==============================================================
    # [bong][2026-12-17] AR-014 eval compare · agree · packets · score 옵션 (--out 은 compare 결과 폴더 이름으로도 씀)
    #==============================================================
    eval_parser.add_argument("--vs", default="", help="compare: 비교할 결과 이름 (쉼표로 여러 회, 예: new1,new2)")
    eval_parser.add_argument("--metric", default="ac", choices=["ac", "f1", "cos"], help="compare: 비교 지표 (default=ac)")
    eval_parser.add_argument("--rounds", type=int, default=0, help="compare: 부트스트랩 횟수 (0=설정값, 기본 1000)")
    eval_parser.add_argument("--seed", type=int, default=None, help="compare: 다시 뽑기 시드 (없으면 설정값, 기본 0)")
    eval_parser.add_argument("--force", action="store_true", help="compare: 평가셋 · 판정 방식 · 빠진 문항 문제를 경고로만 두고 비교")
    eval_parser.add_argument("--judges", default="claude,qwen4", help="agree: 판정자 두 명 (기본 판정자 이름 = 꼬리표 없는 verdicts)")
    eval_parser.add_argument("--judge", default="", help="score: 판정자 꼬리표 — verdicts_<이름>__<판정자>_NN.jsonl → <이름>.ac.<판정자>.json")
    eval_parser.add_argument("--judge-input", default="", choices=["", "answer", "answer_evidence"],
                             help="packets: 판정 입력 방식 (비우면 [eval].judge_input, 기본 answer=답만)")
    #==============================================================
    #==============================================================
    # [bong][2026-12-17] AR-013 eval kopub-import · kopub-diag 옵션
    #==============================================================
    eval_parser.add_argument("--src", default="", help="kopub-import: KoPub-VDR 원본 폴더 (parquet 3개, 예: dataset/KoPub_VDR/_raw)")
    eval_parser.add_argument("--limit-docs", type=int, default=0, help="kopub-import: 이름순 앞 N 문서만 (0=전부, 스모크용)")
    eval_parser.add_argument("--font", default="", help="kopub-import: PDF 글자 층 한글 TTF (없으면 AppleGothic 등 자동)")
    eval_parser.add_argument("--rewrite-pdf", action="store_true", help="kopub-import: 이미 있는 PDF 도 다시 씀")
    # [bong][2026-12-18] AR-017 쪽 그림 PDF 가져오기
    eval_parser.add_argument("--with-image", action="store_true",
                             help="kopub-import: 쪽 그림 + 보이지 않는 글자층 PDF (그림 쪽 OCR 효과 측정용, 기본 폴더 docs_img)")
    eval_parser.add_argument("--prefer-text", default="text", choices=["text", "ocr"],
                             help="kopub-import: 쪽 글 우선 (text=pypdf 추출 글, ocr=OCR 마크다운 — 이때는 [eval.kopub].docs_dir 를 따로)")
    eval_parser.add_argument("--variant", default="", help="kopub-diag: 진단할 방식 (없으면 기록의 마지막 방식)")
    eval_parser.add_argument("--candidates", default="", help="kopub-diag: 후보 파일 실행 이름 (<이름>.candidates.jsonl, 없으면 --name)")
    eval_parser.add_argument("--base-variant", default="", help="kopub-diag: 방식 비교 기준 (없으면 text)")
    eval_parser.add_argument("--diag-metric", default="", choices=["", "page_recall", "page_unit_recall"],
                             help="kopub-diag: 놓침 판정 지표 (없으면 [eval.kopub].diag_metric, 기본 page_recall=청크 기준)")
    eval_parser.add_argument("--vs-name", default="", help="kopub-diag: 함께 비교할 다른 실행 이름 (쉼표 목록, 방식은 '<실행>:<방식>')")
    #==============================================================

    # [bong][2026-12-16] AR-009 index-text-variant — 시험 DB 에 BM25 분석기 변형 인덱스 · 필드 (운영 DB 는 거부)
    variant_parser = commands.add_parser("index-text-variant", help="시험 DB 에 BM25 분석기 변형 인덱스 만들기 (AR-009)")
    variant_parser.add_argument("--variant", default="all", choices=["all", "nori+bigram", "bigram", "kiwi"],
                                help="만들 변형 (all = 셋 다)")
    variant_parser.add_argument("--rebuild", action="store_true", help="이미 있는 변형 인덱스를 지우고 다시 (색인 시간 재기)")
    variant_parser.add_argument("--force-fields", action="store_true", help="text_morph 등 필드를 이미 있어도 다시 씀")
    variant_parser.add_argument("--fields", default="", choices=["", "text_bigram"],
                                help="2안 필드도 쓰기 (사용자 정의 분석기를 못 쓰는 mongot 용)")
    variant_parser.add_argument("--size-container", default="agentic-mongo",
                                help="인덱스 크기를 잴 mongodb-atlas-local 도커 컨테이너 이름 (비우면 안 잼)")
    variant_parser.add_argument("--allow-service-db", action="store_true", help="운영 DB 에도 허용 (쓰지 말 것)")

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

    #==============================================================
    # [bong][2026-12-16] AR-007 mcp — stdio MCP 서버 (ask · search · get_source)
    #==============================================================
    mcp_parser = commands.add_parser("mcp", help="MCP 서버 (stdio) — Claude Desktop · Code 등에서 질문 · 검색 · 원문 조회")
    mcp_parser.add_argument("--groups", default=None,
                            help="보기 범위 그룹, 쉼표로 여러 개 (예: 인사팀,임원). 없으면 환경변수 ARAG_MCP_GROUPS > [mcp].groups")
    mcp_parser.add_argument("--strict-acl", action="store_true",
                            help="그룹 제한인데 ACL 미지원 경로(OKF · 그래프)가 켜져 있으면 시작 거부 ([mcp].strict_acl 과 같음)")
    mcp_parser.add_argument("--no-obs", action="store_true", help="실행 기록을 남기지 않음")
    #==============================================================

    #==============================================================
    # [bong][2026-12-18] AR-006 console — 운영 콘솔 1단계 (obs 실행 기록 읽기 화면, 선택 설치 [console])
    #==============================================================
    console_parser = commands.add_parser("console", help="운영 콘솔 (실행 기록 읽기 화면) — http://127.0.0.1:8090/")
    console_parser.add_argument("--host", default=None,
                                help="열 주소 (없으면 [console].host). 127.0.0.1 밖은 [console].allow_remote = true 일 때만")
    console_parser.add_argument("--port", type=int, default=None, help="열 포트 (없으면 [console].port = 8090)")
    #==============================================================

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
    elif args.command == "lint-okf":                      # [bong][2026-12-16] OKF 번들 점검 (AR-002)
        exit_code = run_lint_okf(config=config, args=args)
    #-------------------------------------------------------------------
    elif args.command == "status":
        exit_code = run_status(config=config, ocr_pages=args.ocr_pages)   # [bong][2026-12-18] AR-017 --ocr-pages
    #-------------------------------------------------------------------
    elif args.command == "versions":                      # [bong][2026-12-16] 판 메타 보기 · 채우기 (AR-003)
        exit_code = asyncio.run(run_versions(config=config, args=args))
    #-------------------------------------------------------------------
    elif args.command == "index-text-variant":            # [bong][2026-12-16] AR-009 BM25 분석기 변형 인덱스 (시험 DB)
        exit_code = run_index_text_variant(config=config, args=args)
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
    #-------------------------------------------------------------------
    elif args.command == "mcp":                           # [bong][2026-12-16] AR-007 MCP 서버 (stdio)
        from .mcp_server import run_mcp                   # mcp 는 선택 설치 — 이 명령에서만 가져옴
        exit_code = run_mcp(config=config, cli_groups=args.groups, strict=args.strict_acl,
                            make_recorder=make_recorder, obs_enabled=not args.no_obs)
    #-------------------------------------------------------------------
    elif args.command == "console":                       # [bong][2026-12-18] AR-006 운영 콘솔 (읽기 전용)
        from .console import run_console                  # fastapi 는 선택 설치 — run_console 안에서 확인 · 안내
        exit_code = run_console(config=config, cli_host=args.host, cli_port=args.port)

    sys.exit(exit_code)
