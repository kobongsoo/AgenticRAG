#----------------------------------------------------------------------
# 증분 색인기 (설계서 4.2.1)
#   1) 폴더 스캔 → 파일 지문(content_hash)이 같고 청킹 옵션 · 판 · 임베딩 모델도 같으면 건너뜀
#   2) 파싱 + 청킹 (struct_docparse, MD 청크)
#   3) 청크마다 '모델:hash' 로 임베딩 캐시 조회 → 없는 것만 임베딩
#      => 문서를 다시 색인해도 안 바뀐 청크는 임베딩을 다시 하지 않는다
#   4) 부모 절(sections) · 문서 카드(card) 만들기
#   5) 트랜잭션으로 documents · chunks · sections 교체
#   6) 폴더에서 사라진 문서는 색인에서 지움 (prune)
#   2-1) [bong][2026-12-18] AR-017 그림 · 표 쪽 OCR 채움 (설정했을 때만) — PDF 의 그림 · 표 쪽 중 글자층 숫자가
#        적은 쪽을 OCR 해, 숫자가 충분히 늘면 같은 쪽 청크(source='ocr_fill')를 더한다 (figure_filler)
#   7) [bong][2026-12-16] AR-003 판 메타 다시 계산 — 같은 규정의 판 묶음이 바뀌면(추가 · 삭제 · 개정) 묶음 전체를 고침
#      => 판 계산 함수는 조립기가 넣어 준다 (version_planner = arag_extract.versions.compute_document_versions)
#         블록 패키지끼리 import 하지 않는다는 규칙(설계서 16.7) 때문에 여기서 직접 import 하지 않는다
# - 바깥(모델 · DB · 기록)은 포트로만 부른다: Embedder · IndexStore · Recorder (설계서 16.2)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# indexer = Indexer(parser=parser, embedder=embedder, store=store, recorder=recorder, config=IndexerConfig(...))
# summary = await indexer.run()
#--------------------------------------------------------------------------------
import asyncio
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from arag_core.contracts import IndexDocResult
from arag_core.errors import PortError
from arag_core.recorder import NOOP_RECORDER

from .docparse import DocParserWrapper
from .figure_ocr import merge_rows
from .normalize import (append_extra_rows, count_ocr_pages, file_sha256, make_card, make_chunk_rows, make_doc_id,
                        make_section_rows, nfc, text_key)

__all__ = ["IndexerConfig", "Indexer"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
CHUNK_FORMAT = "md"             # 청크 출력 형식 (설계서 4.1 — 2026-11-30 결정)


#######################################################################################################
# 색인기 설정 (기본값 내장 — 파일을 읽는 것은 조립기 arag_app)
#######################################################################################################
@dataclass
class IndexerConfig:
    project_root:str                                # 상대경로 기준 폴더 (AgenticRAG)
    roots:list[str]                                 # 색인할 폴더 (project_root 기준 상대경로) ['dataset/doc', 'dataset/doc1']
    extensions:list[str] = field(default_factory=lambda: [
        ".pdf", ".doc", ".docx", ".hwp", ".hwpx", ".ppt", ".pptx", ".xls", ".xlsx", ".txt", ".md", ".html"])
    acl_rules:dict[str, list[str]] = field(default_factory=dict)   # 폴더(앞부분) → 그룹 {'dataset/doc': ['all']}
    default_groups:list[str] = field(default_factory=lambda: ["all"])  # 규칙에 안 걸리면
    card_chars:int = 300                            # 문서 카드 글자 수
    prune:bool = True                               # 폴더에서 사라진 문서를 색인에서 지울지
    force:bool = False                              # True 면 지문이 같아도 모두 다시 (임베딩은 캐시로)


#######################################################################################################
# 증분 색인기
#######################################################################################################
class Indexer:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : parser = DocParserWrapper
    # -in : embedder = Embedder 포트 (BgeEmbedder)
    # -in : store = IndexStore 포트 (MongoIndexStore)
    # -in : config = IndexerConfig
    # -option : recorder = Recorder 포트 (default=아무것도 안 함)
    # -option : version_planner = [bong][2026-12-16] AR-003 판 메타 계산 함수 (default=None → 판 메타 안 씀)
    #           docs:list[{"_id","title"}] → {doc_id: {"version_group","valid_from","valid_to","superseded_by"}}
    # -option : text_field_maker = [bong][2026-12-16] AR-009 청크 행에 검색용 필드를 더하는 함수 (default=None → 안 씀)
    #           chunk_rows:list → 없음 (제자리에서 text_morph · text_bigram 등을 더함, [index].extra_text_fields)
    # -option : figure_filler = [bong][2026-12-18] AR-017 그림 · 표 쪽 OCR 채움 (default=None → 안 씀)
    #           FigureOcrFiller — run(pdf_path, result) → {"fills": {쪽: 글}, "picked_pages", …}
    #------------------------------------------------------------------
    def __init__(self, parser:DocParserWrapper, embedder, store, config:IndexerConfig, recorder=NOOP_RECORDER,
                 version_planner=None, text_field_maker=None, figure_filler=None):
        assert parser is not None, f'parser is empty'
        assert embedder is not None, f'embedder is empty'
        assert store is not None, f'store is empty'
        assert len(config.roots) > 0, f'roots is empty'

        self.parser = parser
        self.embedder = embedder
        self.store = store
        self.config = config
        self.recorder = recorder
        self.port_down_error:str = ""   # [bong][2026-12-01] 임베딩 서버가 안 되면 여기에 이유를 적고 색인을 멈춘다
        self.version_planner = version_planner   # [bong][2026-12-16] AR-003 판 메타 계산 함수 (None 이면 안 씀)
        self.text_field_maker = text_field_maker # [bong][2026-12-16] AR-009 검색용 추가 필드 함수 (None 이면 안 씀)
        self.figure_filler = figure_filler       # [bong][2026-12-18] AR-017 그림 · 표 쪽 OCR 채움 (None 이면 안 씀)

    #==================================================================
    # 1부. 전체 흐름
    #==================================================================

    #------------------------------------------------------------------
    # 색인 한 번 실행
    # -out: summary:dict = {"job_id", "files", "ok", "failed", "skipped", "removed", "embed_new", "embed_cache_hits", "results":[…]}
    #------------------------------------------------------------------
    async def run(self)->dict:
        # 1) 파일 목록 · 이미 색인된 문서
        files = self.scan_files()
        existing_docs = await self.store.list_documents()
        print(f'*색인 대상 파일:{len(files)}개, 이미 색인된 문서:{len(existing_docs)}개')

        job_id = self.recorder.start_run("index", {
            "roots": self.config.roots, "force": self.config.force,
            "parser": self.parser.parser_name, "embed_model": self.embedder.model_name,
            "chunk_options_hash": self.parser.options_hash,
        })

        # 2) 문서마다 색인
        results:list = []
        seen_doc_ids:set = set()
        for index, (abs_path, rel_path) in enumerate(files):
            doc_id = self.doc_id_for(abs_path=abs_path, rel_path=rel_path)     # [bong][2026-12-09] 하위 클래스가 바꿀 수 있게 (OKF 색인)
            seen_doc_ids.add(doc_id)
            result = await self.index_file(abs_path=abs_path, rel_path=rel_path, doc_id=doc_id,
                                           existing=existing_docs.get(doc_id), job_id=job_id)
            results.append(result)
            self._print_result(position=index + 1, total=len(files), result=result)

            #==============================================================
            # [bong][2026-12-01] 임베딩 서버가 안 되면 남은 문서도 모두 실패하므로 바로 멈춘다
            # => 문서마다 재시도 3번씩 기다리며 전부 실패로 적는 것을 막는다
            #==============================================================
            if self.port_down_error != "":
                print(f'[error]Indexer.run=>임베딩 서버 연결 실패로 색인 중단 ({index + 1}/{len(files)}):{self.port_down_error}')
                break
            #==============================================================

        # 3) 사라진 문서 지우기 — 중단했으면 하지 않는다 (못 본 문서를 사라졌다고 오해하지 않게)
        is_aborted = self.port_down_error != ""
        if self.config.prune and not is_aborted:
            removed_results = await self.prune_missing(existing_docs=existing_docs, seen_doc_ids=seen_doc_ids,
                                                       job_id=job_id)
            results.extend(removed_results)

        #==============================================================
        # [bong][2026-12-16] 3-1) AR-003 판 메타 다시 계산 — 중단했으면 하지 않는다 (다음 실행 때 함)
        #   => 문서 하나가 바뀌어도 같은 규정의 다른 판 상태가 바뀌므로 늘 전체를 다시 계산하고, 바뀐 문서만 쓴다
        #==============================================================
        version_changed:list = []
        if self.version_planner is not None and not is_aborted:
            version_changed = await self.refresh_version_meta()
        #==============================================================

        # 4) 합계
        summary = self._summarize(job_id=job_id, files=files, results=results)
        #==============================================================
        # [bong][2026-12-18] AR-017 그림 OCR 합계 — 켰을 때만 넣는다 (끈 상태의 기록 모양은 예전 그대로)
        #==============================================================
        fill_totals:dict = {}
        if self.figure_filler is not None:
            fill_totals = self._sum_ocr_fill(results=results)
            summary["ocr_fill"] = fill_totals
            print(f'*그림 쪽 OCR 합계: OCR {fill_totals["pages"]}쪽 · 합침 {fill_totals["merged"]}쪽'
                  f' · {fill_totals["ms"] / 1000:.1f}초')
        #==============================================================
        summary["version_changed"] = version_changed     # [bong][2026-12-16] 판 메타를 바꾼 문서 id
        summary["aborted"] = self.port_down_error      # [bong][2026-12-01] 중단 이유 ('' = 끝까지 함)
        job_status = "ok"
        if summary["failed"] > 0:
            job_status = "partial"
        if is_aborted:
            job_status = "error"
        self.recorder.end_run(job_id, job_status, {
            "aborted": self.port_down_error,
            "paths": len(files), "ok": summary["ok"], "failed": summary["failed"], "skipped": summary["skipped"],
            "removed": summary["removed"], "embed_new": summary["embed_new"],
            # [bong][2026-12-01] 복사해서 넘긴다 — 기록기가 total 을 더하면서 summary 쪽 dict 까지 바뀌던 것 막음
            "embed_cache_hits": summary["embed_cache_hits"], "timings_ms": dict(summary["timings_ms"]),
            **self._fill_job_fields(fill_totals=fill_totals),   # [bong][2026-12-18] AR-017 (끔이면 아무것도 안 더함)
        })
        return summary

    #------------------------------------------------------------------
    # [bong][2026-12-18] AR-017 문서별 그림 OCR 결과 합치기
    # -in : results = IndexDocResult 목록
    # -out: totals:dict = {"pages": OCR 쪽 수, "merged": 합친 쪽 수, "ms": OCR 시간 합, "docs": OCR 한 문서 수}
    #------------------------------------------------------------------
    @staticmethod
    def _sum_ocr_fill(results:list)->dict:
        totals = {"pages": 0, "merged": 0, "ms": 0.0, "docs": 0}
        for result in results:
            if result.ocr_fill_pages > 0:
                totals["docs"] += 1
            totals["pages"] += result.ocr_fill_pages
            totals["merged"] += result.ocr_fill_merged
            totals["ms"] += result.timings_ms.get("ocr_fill", 0.0)
        totals["ms"] = round(totals["ms"], 1)
        return totals

    #------------------------------------------------------------------
    # [bong][2026-12-18] AR-017 index_jobs 끝 기록에 더할 필드 (FR-007)
    # -in : fill_totals = _sum_ocr_fill 결과 (끔이면 {})
    # -out: dict = {"ocr_fill_pages", "ocr_fill_merged", "ocr_fill_ms"} | {}
    #------------------------------------------------------------------
    @staticmethod
    def _fill_job_fields(fill_totals:dict)->dict:
        if not fill_totals:
            return {}
        return {"ocr_fill_pages": fill_totals["pages"], "ocr_fill_merged": fill_totals["merged"],
                "ocr_fill_ms": fill_totals["ms"]}

    #==============================================================
    # [bong][2026-12-09] 하위 클래스 확장점 3개 — OKF 번들 색인(arag_okf)이 개념 경로 id · 제목 · 추가 필드를 넣는다
    # => 기본 동작은 예전과 같다 (경로 해시 id · 파일 이름 제목 · 추가 필드 없음)
    #==============================================================

    #------------------------------------------------------------------
    # 문서 id 정하기 (기본 = 절대경로 해시 'd_…')
    # -in : abs_path = '/abs/…/x.doc', rel_path = 'dataset/doc/x.doc'
    # -out: str = 문서 id
    #------------------------------------------------------------------
    def doc_id_for(self, abs_path:str, rel_path:str)->str:
        return make_doc_id(abs_path)

    #------------------------------------------------------------------
    # 문서 제목 정하기 (기본 = 파일 이름에서 확장자 뺀 것) — 청크 머리 줄 '[제목 > 절]' 에 들어감
    # -out: str
    #------------------------------------------------------------------
    def title_for(self, abs_path:str, rel_path:str)->str:
        return nfc(os.path.splitext(os.path.basename(abs_path))[0])

    #------------------------------------------------------------------
    # documents 행에 더할 필드 (기본 = 없음) — 같은 키는 덮어쓴다 (예: path 를 원본 경로로)
    # -out: dict
    #------------------------------------------------------------------
    def document_extra(self, abs_path:str, rel_path:str)->dict:
        return {}
    #==============================================================

    #------------------------------------------------------------------
    # 폴더 스캔 => 확장자가 맞는 파일 (숨김 · 오피스 임시 파일 제외), 경로 순서
    # -out: files:list = [(절대경로, 상대경로), …]
    #------------------------------------------------------------------
    def scan_files(self)->list:
        files:list = []
        allowed_extensions = [extension.lower() for extension in self.config.extensions]   # 소문자로 비교

        for root in self.config.roots:
            root_abs = os.path.join(self.config.project_root, root)
            if not os.path.isdir(root_abs):
                print(f'[error]Indexer.scan_files=>폴더 없음:{root_abs}')
                continue

            for dir_path, dir_names, file_names in os.walk(root_abs):
                dir_names.sort()                                    # 하위 폴더도 이름 순서로
                for file_name in sorted(file_names):
                    is_hidden = file_name.startswith(".") or file_name.startswith("~$")   # .DS_Store · 워드 임시 파일
                    extension = os.path.splitext(file_name)[1].lower()
                    if is_hidden or extension not in allowed_extensions:
                        continue
                    abs_path = os.path.join(dir_path, file_name)
                    rel_path = nfc(os.path.relpath(abs_path, self.config.project_root))
                    files.append((abs_path, rel_path))

        return files

    #==================================================================
    # 2부. 문서 하나
    #==================================================================

    #------------------------------------------------------------------
    # 다시 색인해야 하는지
    # -in : existing = documents 행 (없으면 None)
    # -in : content_hash = 지금 파일 지문
    # -out: reason:str = 다시 하는 이유, 건너뛸 때는 ''
    #------------------------------------------------------------------
    def reindex_reason(self, existing:dict|None, content_hash:str)->str:
        if self.config.force:
            return "force"
        if existing is None:
            return "new"
        #-------------------------------------------------------------------
        if existing.get("content_hash") != content_hash:
            return "changed"
        #-------------------------------------------------------------------
        if existing.get("status") not in ["ok", "partial"]:
            return "retry_failed"
        #-------------------------------------------------------------------
        if existing.get("chunk_options_hash") != self.parser.options_hash:
            return "chunk_options"
        #-------------------------------------------------------------------
        if existing.get("embed_model") != self.embedder.model_name:
            return "embed_model"
        return ""

    #------------------------------------------------------------------
    # 파일 하나 색인 (건너뛰기 · 실패 포함)
    # -in : abs_path = '/abs/…/03.경조사지원규정_12.01.01.doc'
    # -in : rel_path = 'dataset/doc/03.경조사지원규정_12.01.01.doc'
    # -in : doc_id = 'd_…'
    # -in : existing = documents 행 (없으면 None)
    # -in : job_id = 'j_…'
    # -out: IndexDocResult
    #------------------------------------------------------------------
    async def index_file(self, abs_path:str, rel_path:str, doc_id:str, existing:dict|None, job_id:str)->IndexDocResult:
        content_hash = file_sha256(abs_path)
        reason = self.reindex_reason(existing=existing, content_hash=content_hash)

        # 건너뛰기 — 아무것도 바뀌지 않음
        if reason == "":
            result = IndexDocResult(doc_id=doc_id, path=rel_path, status="skipped")
            self._record_event(job_id=job_id, result=result, reason="unchanged")
            return result

        with self.recorder.span("index.doc", stage="index", kind="stage") as span:
            result = await self._index_document(abs_path=abs_path, rel_path=rel_path, doc_id=doc_id,
                                                content_hash=content_hash)
            span.set(input={"doc_id": doc_id, "path": rel_path, "reason": reason},
                     output={"status": result.status, "chunks": result.chunks, "embed_new": result.embed_new},
                     status="ok" if result.status != "failed" else "error", error=result.error)

        self._record_event(job_id=job_id, result=result, reason=reason)
        return result

    #------------------------------------------------------------------
    # 문서 하나 실제 색인 => 파싱 → 행 만들기 → 임베딩(캐시) → 교체
    # -in : abs_path, rel_path, doc_id, content_hash
    # -out: IndexDocResult
    #------------------------------------------------------------------
    async def _index_document(self, abs_path:str, rel_path:str, doc_id:str, content_hash:str)->IndexDocResult:
        now = datetime.now(timezone.utc)
        doc_title = self.title_for(abs_path=abs_path, rel_path=rel_path)     # [bong][2026-12-09] 기본은 파일 이름에서 확장자 뺀 것
        timings:dict = {}

        # 1) 파싱 + 청킹 — CPU 를 많이 쓰므로 별도 스레드에서 (이벤트 루프를 막지 않게)
        with self.recorder.span("parse", stage="index", kind="stage") as span:
            outcome = await asyncio.to_thread(self.parser.parse, abs_path, doc_title)
            span.set(output={"rc": outcome.rc}, service_ms=outcome.parse_ms)
        timings["parse"] = round(outcome.parse_ms, 1)

        # 파싱 실패 => 상태만 적고 이전 판 청크는 둔다 (검색은 계속 되게)
        if not outcome.ok:
            return await self._mark_failed(doc_id=doc_id, rel_path=rel_path, content_hash=content_hash,
                                           rc=outcome.rc, error=outcome.error, timings=timings, now=now)

        result = outcome.result

        # 2) 저장 행 만들기
        acl_groups = self.groups_for(rel_path=rel_path)
        chunk_rows = make_chunk_rows(result=result, doc_id=doc_id, doc_title=doc_title, acl_groups=acl_groups, now=now)
        if len(chunk_rows) == 0:
            # 글이 하나도 안 나온 문서 (그림만 있고 OCR 도 비었거나, 빈 문서)
            return await self._mark_failed(doc_id=doc_id, rel_path=rel_path, content_hash=content_hash,
                                           rc=0, error="청크 0개 (글 없음)", timings=timings, now=now)
        #==============================================================
        # [bong][2026-12-18] 2-1) AR-017 그림 · 표 쪽 OCR 채움 — 설정했을 때만, PDF 만 (그 밖은 건너뛰고 로그)
        #   => 원문 청크는 그대로, 합칠 쪽만 새 청크(source='ocr_fill')를 뒤에 붙인다
        #==============================================================
        fill_report:dict|None = None
        if self.figure_filler is not None:
            fill_report = await asyncio.to_thread(self.figure_filler.run, abs_path, result)   # 렌더 · OCR 은 CPU 일
            timings["ocr_fill"] = fill_report["ocr_ms"]
            if fill_report["skipped"] != "":
                print(f'\t[info]그림 쪽 OCR 건너뜀({fill_report["skipped"]}) {os.path.basename(abs_path)}')
            fill_rows = merge_rows(chunk_rows=chunk_rows, fills=fill_report["fills"], doc_id=doc_id,
                                   doc_title=doc_title, now=now, acl_groups=acl_groups)
            chunk_rows = append_extra_rows(chunk_rows=chunk_rows, extra_rows=fill_rows)
        #==============================================================
        # [bong][2026-12-16] AR-009 검색용 추가 필드 (Kiwi 형태소 text_morph 등) — 설정했을 때만
        if self.text_field_maker is not None:
            await asyncio.to_thread(self.text_field_maker, chunk_rows)     # 형태소 분석은 CPU 일이라 스레드로
        section_rows = make_section_rows(chunk_rows=chunk_rows)
        card = make_card(doc_title=doc_title, chunk_rows=chunk_rows, max_chars=self.config.card_chars)

        # 3) 임베딩 (캐시 먼저)
        embed_start = time.perf_counter()
        try:
            embed_new, embed_hits, card_vector = await self.embed_with_cache(chunk_rows=chunk_rows, card=card)
        except PortError as e:
            timings["embed"] = round((time.perf_counter() - embed_start) * 1000, 1)
            self.port_down_error = str(e)      # [bong][2026-12-01] 색인 중단 신호 (run 이 보고 멈춤)
            return await self._mark_failed(doc_id=doc_id, rel_path=rel_path, content_hash=content_hash,
                                           rc=0, error=str(e), timings=timings, now=now)
        timings["embed"] = round((time.perf_counter() - embed_start) * 1000, 1)

        # 4) documents 행
        status = "ok"
        ocr_info = result.get("ocr") or {}
        if len(ocr_info.get("pending") or []) > 0:
            status = "partial"          # OCR 이 아직 안 끝난 쪽이 있음
        document = {
            "_id": doc_id,
            "path": rel_path,                                   # 프로젝트 기준 상대경로
            "title": doc_title,
            "format": result.get("format", ""),
            "content_hash": content_hash,
            "file_size": os.path.getsize(abs_path),
            "pages": result.get("pages"),
            "status": status,
            "error": None,
            "parser": self.parser.parser_name,                  # 'struct_docparse 0.5.0'
            "blocks_version": result.get("blocks_version"),
            "chunk_version": result.get("chunk_version"),
            "chunk_format": (result.get("chunking") or {}).get("format", CHUNK_FORMAT),
            "chunk_options_hash": self.parser.options_hash,
            "embed_model": self.embedder.model_name,
            "acl": {"groups": acl_groups, "users": []},
            "card": card,
            "card_embedding": card_vector,
            "counts": {"blocks": len(result.get("blocks") or []), "chunks": len(chunk_rows),
                       "sections": len(section_rows)},
            "ocr_pages": count_ocr_pages(result, extra_pages=self._fill_count(fill_report, "picked_pages")),
            "warnings": (result.get("warnings") or [])[:20],    # 너무 많으면 앞 20개만
            "indexed_at": now,
            "updated_at": now,
        }
        document.update(self.document_extra(abs_path=abs_path, rel_path=rel_path))   # [bong][2026-12-09] 하위 클래스 추가 필드
        #==============================================================
        # [bong][2026-12-18] AR-017 쪽별 그림 OCR 기록 (status --ocr-pages 가 읽음) — 켰을 때만 필드를 만든다
        #   => 고르지 않은 쪽(no_figure 등)은 많아서 빼고, 골라졌거나 OCR 이 필요 없다고 본 이유가 있는 쪽만 남긴다
        #==============================================================
        if fill_report is not None:
            document["ocr_fill"] = self._fill_document_field(fill_report=fill_report)
        #==============================================================

        #==============================================================
        # [bong][2026-12-16] AR-003 판 필드 자리 — 새 청크도 처음부터 null 을 가진다
        #   => 필드가 아예 없으면 검색 필터({valid_from: null})에 안 잡혀 빠지므로. 실제 값은 색인 끝(3-1)에 채운다
        #==============================================================
        if self.version_planner is not None:
            empty_meta = {"version_group": None, "valid_from": None, "valid_to": None, "superseded_by": None}
            document.update(empty_meta)
            for chunk_row in chunk_rows:
                chunk_row.update(empty_meta)
        #==============================================================

        # 5) 트랜잭션으로 교체
        write_start = time.perf_counter()
        with self.recorder.span("write", stage="index", kind="db") as span:
            await self.store.replace_document(document=document, chunks=chunk_rows, sections=section_rows)
            span.set(output={"chunks": len(chunk_rows), "sections": len(section_rows)})
        timings["write"] = round((time.perf_counter() - write_start) * 1000, 1)

        return IndexDocResult(
            doc_id=doc_id, path=rel_path, status=status, format=document["format"], pages=document["pages"],
            ocr_pages=document["ocr_pages"], blocks=document["counts"]["blocks"], chunks=len(chunk_rows),
            sections=len(section_rows), embed_new=embed_new, embed_cache_hits=embed_hits, timings_ms=timings,
            ocr_fill_pages=self._fill_count(fill_report, "picked_pages"),     # [bong][2026-12-18] AR-017
            ocr_fill_merged=self._fill_count(fill_report, "merged_pages"),
        )

    #------------------------------------------------------------------
    # [bong][2026-12-18] AR-017 그림 OCR 보고에서 수 하나 꺼내기 (끔이면 0)
    # -in : fill_report = FigureOcrFiller.run 결과 | None, key = 'picked_pages'
    # -out: int
    #------------------------------------------------------------------
    @staticmethod
    def _fill_count(fill_report:dict|None, key:str)->int:
        if fill_report is None:
            return 0
        return int(fill_report.get(key, 0))

    #------------------------------------------------------------------
    # [bong][2026-12-18] AR-017 documents.ocr_fill 필드 (data-model, plan.md)
    # -in : fill_report = FigureOcrFiller.run 결과
    # -out: dict = {"picked_pages", "merged_pages", "ocr_ms", "skipped", "error", "pages": [...]}
    #       pages 에는 '그림 · 표가 있는 쪽' 만 (no_figure 쪽은 빼서 문서 행이 커지지 않게)
    #------------------------------------------------------------------
    @staticmethod
    def _fill_document_field(fill_report:dict)->dict:
        kept_pages:list = []
        for page_record in fill_report["pages"]:
            if page_record["reason"] == "no_figure":
                continue
            kept_pages.append(page_record)
        return {"picked_pages": fill_report["picked_pages"], "merged_pages": fill_report["merged_pages"],
                "ocr_ms": fill_report["ocr_ms"], "skipped": fill_report["skipped"], "error": fill_report["error"],
                "pages": kept_pages}

    #------------------------------------------------------------------
    # 파싱 · 임베딩 실패 기록 => documents 에 상태만 (이전 판 청크는 그대로)
    # -out: IndexDocResult(status='failed')
    #------------------------------------------------------------------
    async def _mark_failed(self, doc_id:str, rel_path:str, content_hash:str, rc:int, error:str|None,
                           timings:dict, now:datetime)->IndexDocResult:
        # content_hash 는 일부러 'failed_hash' 로 따로 적는다
        # => content_hash 를 덮으면 다음 색인 때 "안 바뀜" 으로 보고 건너뛸 수 있어서. status=failed 면 늘 다시 시도한다
        fields = {"path": rel_path, "status": "failed", "error": error, "sdp_rc": rc,
                  "failed_hash": content_hash, "updated_at": now}
        await self.store.mark_document(doc_id=doc_id, fields=fields)
        return IndexDocResult(doc_id=doc_id, path=rel_path, status="failed", sdp_rc=rc, error=error,
                              timings_ms=timings)

    #------------------------------------------------------------------
    # 경로로 ACL 그룹 정하기 => 가장 길게 맞는 폴더 규칙, 없으면 기본 그룹
    # -in : rel_path = 'dataset/doc/03.경조사지원규정_12.01.01.doc'
    # -out: groups:list = ['all']
    #------------------------------------------------------------------
    def groups_for(self, rel_path:str)->list:
        best_prefix:str = ""
        best_groups:list = list(self.config.default_groups)

        for prefix, groups in self.config.acl_rules.items():
            normalized_prefix = nfc(prefix.rstrip("/")) + "/"
            is_match = rel_path.startswith(normalized_prefix)
            is_longer = len(normalized_prefix) > len(best_prefix)
            if is_match and is_longer:
                best_prefix = normalized_prefix
                best_groups = list(groups)

        return best_groups

    #==================================================================
    # 3부. 임베딩 캐시
    #==================================================================

    #------------------------------------------------------------------
    # 청크 · 카드 임베딩 => 캐시에 있으면 가져오고, 없는 것만 임베딩해서 캐시에 넣는다
    # -in : chunk_rows = 청크 행 목록 (embedding 필드를 채움)
    # -in : card = 문서 카드 글
    # -out: embed_new:int = 새로 임베딩한 수 (카드 포함), embed_hits:int = 캐시에서 가져온 수, card_vector:list
    # => 캐시 키 = '모델이름:청크 hash' (설계서 4.1 — 모델이 바뀌면 키가 갈려 자동으로 다시 임베딩)
    #------------------------------------------------------------------
    async def embed_with_cache(self, chunk_rows:list, card:str):
        model_name = self.embedder.model_name

        # 1) 키 만들기 — 청크는 파서가 준 hash, 카드는 카드 글 지문
        text_by_key:dict = {}
        chunk_keys:list = []
        for chunk_row in chunk_rows:
            key = f'{model_name}:{chunk_row["hash"]}'
            chunk_keys.append(key)
            text_by_key[key] = chunk_row["text"]
        card_cache_key = f'{model_name}:card_{text_key(card)}'
        text_by_key[card_cache_key] = card

        # 2) 캐시 조회
        with self.recorder.span("embed.cache", stage="index", kind="db") as span:
            cached = await self.store.get_cached_embeddings(list(text_by_key.keys()))
            span.set(output={"keys": len(text_by_key), "hits": len(cached)})

        # 3) 없는 것만 임베딩
        missing_keys:list = []
        for key in text_by_key:
            if key not in cached:
                missing_keys.append(key)

        new_vectors:dict = {}
        if len(missing_keys) > 0:
            missing_texts = [text_by_key[key] for key in missing_keys]     # 키 순서대로 글만 뽑음
            with self.recorder.span("embed", stage="index", kind="model") as span:
                vectors = await self.embedder.embed(missing_texts)
                span.set(input={"count": len(missing_texts)})
            for key, vector in zip(missing_keys, vectors):
                new_vectors[key] = vector
            await self.store.put_cached_embeddings(new_vectors)

        # 4) 청크 행에 벡터 채우기
        embed_hits:int = 0
        for chunk_row, key in zip(chunk_rows, chunk_keys):
            if key in cached:
                chunk_row["embedding"] = cached[key]
                embed_hits += 1
            else:
                chunk_row["embedding"] = new_vectors[key]

        # 카드 벡터
        if card_cache_key in cached:
            card_vector = cached[card_cache_key]
        else:
            card_vector = new_vectors[card_cache_key]

        embed_new = len(new_vectors)
        return embed_new, embed_hits, card_vector

    #==================================================================
    # 4부. 정리 · 기록
    #==================================================================

    #------------------------------------------------------------------
    # 폴더에서 사라진 문서 지우기 => 이번에 스캔한 폴더 아래에 있던 문서만 (다른 폴더 색인은 건드리지 않음)
    # -in : existing_docs = 색인 전 documents 목록
    # -in : seen_doc_ids = 이번 스캔에서 본 doc_id
    # -in : job_id = 'j_…'
    # -out: results:list[IndexDocResult(status='removed')]
    #------------------------------------------------------------------
    async def prune_missing(self, existing_docs:dict, seen_doc_ids:set, job_id:str)->list:
        results:list = []
        root_prefixes = [nfc(root.rstrip("/")) + "/" for root in self.config.roots]   # 'dataset/doc/' …

        for doc_id, existing in existing_docs.items():
            if doc_id in seen_doc_ids:
                continue

            # 이번에 스캔한 폴더 아래 문서인지
            existing_path = existing.get("path", "")
            is_under_scanned_root = False
            for prefix in root_prefixes:
                if existing_path.startswith(prefix):
                    is_under_scanned_root = True
            if not is_under_scanned_root:
                continue

            await self.store.remove_document(doc_id=doc_id)
            result = IndexDocResult(doc_id=doc_id, path=existing_path, status="removed")
            self._record_event(job_id=job_id, result=result, reason="missing")
            results.append(result)
            print(f'\t[지움] {existing_path}')

        return results

    #------------------------------------------------------------------
    # [bong][2026-12-16] AR-003 판 메타 다시 계산 => 모든 문서 제목으로 판 묶음을 다시 만들고, 바뀐 문서만 documents · chunks 에 씀
    #   예) 2025판 삭제 → 2012판 valid_to · superseded_by 가 None 으로 (현행이 됨)
    # -out: changed:list = 판 메타를 바꾼 doc_id
    #------------------------------------------------------------------
    async def refresh_version_meta(self)->list:
        start_time = time.perf_counter()
        docs = await self.store.list_version_docs()
        meta_by_doc = self.version_planner(docs)
        changed = await self.store.update_version_meta(meta_by_doc)

        # 판 묶음 수 (확인용 출력)
        groups:set = set()
        for meta in meta_by_doc.values():
            if meta.get("version_group"):
                groups.add(meta["version_group"])
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        print(f'*판 메타:문서 {len(meta_by_doc)}개 · 판 묶음 {len(groups)}개 {sorted(groups)} · 바꾼 문서 {len(changed)}개'
              f' ({elapsed_ms:.0f}ms)')
        return changed

    #------------------------------------------------------------------
    # 문서 하나 결과를 index_events 에 기록
    # -in : job_id, result = IndexDocResult, reason = 'new' | 'changed' | 'unchanged' …
    #------------------------------------------------------------------
    def _record_event(self, job_id:str, result:IndexDocResult, reason:str):
        event = result.model_dump(by_alias=True)
        event["job_id"] = job_id
        event["reason"] = reason
        event["at"] = datetime.now(timezone.utc)
        self.recorder.event("index_events", event)

    #------------------------------------------------------------------
    # 문서 하나 결과 한 줄 출력
    # -in : position = 3, total = 27, result = IndexDocResult
    #------------------------------------------------------------------
    @staticmethod
    def _print_result(position:int, total:int, result:IndexDocResult):
        file_name = os.path.basename(result.path)
        #-------------------------------------------------------------------
        if result.status == "skipped":
            print(f'\t[{position}/{total}] 건너뜀 {file_name}')
        #-------------------------------------------------------------------
        elif result.status == "failed":
            print(f'\t[{position}/{total}] 실패(rc={result.sdp_rc}) {file_name}: {result.error}')
        #-------------------------------------------------------------------
        else:
            parse_ms = result.timings_ms.get("parse", 0)
            embed_ms = result.timings_ms.get("embed", 0)
            print(f'\t[{position}/{total}] {result.status} {result.format} 청크 {result.chunks} · 절 {result.sections}'
                  f' · 임베딩 새로 {result.embed_new}/캐시 {result.embed_cache_hits}'
                  f' · 파싱 {parse_ms:.0f}ms · 임베딩 {embed_ms:.0f}ms  {file_name}')

    #------------------------------------------------------------------
    # 합계 만들기
    # -out: summary:dict
    #------------------------------------------------------------------
    @staticmethod
    def _summarize(job_id:str, files:list, results:list)->dict:
        summary = {"job_id": job_id, "files": len(files), "ok": 0, "failed": 0, "skipped": 0, "removed": 0,
                   "chunks": 0, "embed_new": 0, "embed_cache_hits": 0,
                   "timings_ms": {"parse": 0.0, "embed": 0.0, "write": 0.0}, "results": results}

        for result in results:
            #-------------------------------------------------------------------
            if result.status in ["ok", "partial"]:
                summary["ok"] += 1
            #-------------------------------------------------------------------
            elif result.status == "failed":
                summary["failed"] += 1
            #-------------------------------------------------------------------
            elif result.status == "skipped":
                summary["skipped"] += 1
            #-------------------------------------------------------------------
            elif result.status == "removed":
                summary["removed"] += 1

            summary["chunks"] += result.chunks
            summary["embed_new"] += result.embed_new
            summary["embed_cache_hits"] += result.embed_cache_hits
            for stage_name in ["parse", "embed", "write"]:
                summary["timings_ms"][stage_name] += result.timings_ms.get(stage_name, 0.0)

        # 소수점 정리
        for stage_name in summary["timings_ms"]:
            summary["timings_ms"][stage_name] = round(summary["timings_ms"][stage_name], 1)

        return summary
