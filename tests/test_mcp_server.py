#----------------------------------------------------------------------
# AR-007 MCP 서버 단위 시험 — 서버 · DB 없이 돈다 (가짜 파이프라인 · 가짜 원문 저장소 + SDK 메모리 클라이언트)
# - 대상 : arag_app.mcp_server (도구 목록 · ask · search · get_source · ACL 범위 · strict_acl · 시간 예산) · cli mcp 인자
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_mcp_server.py -q
#----------------------------------------------------------------------
import asyncio

import pytest

from arag_adapters.obs import RUN_COLLECTION_BY_KIND
from arag_app import cli
from arag_app import mcp_server
from arag_app.mcp_server import (McpApp, acl_unsafe_paths, apply_acl_scope, create_server, mcp_settings,
                                 normalize_history, resolve_groups, AclScopeError)
from arag_app.pipeline import Pipeline
from arag_core.contracts import ChunkRef, Evidence
from arag_retrieve.block import RetrieveOutput

mcp_client = pytest.importorskip("mcp")       # mcp 선택 설치가 없으면 이 파일은 건너뜀


#######################################################################################################
# 가짜 부품들
#######################################################################################################
# 시험용 문서 · 청크 — 공개(all) 문서 하나, 인사팀 문서 하나, 임원 문서 하나
DOCS = {
    "d_pub": {"_id": "d_pub", "title": "03.경조사지원규정", "path": "dataset/_acl_test/공개/03.경조사지원규정.doc",
              "acl": {"groups": ["all"], "users": []}},
    "d_hr": {"_id": "d_hr", "title": "28.학자금 지원 제도", "path": "dataset/_acl_test/인사팀/28.학자금.docx",
             "acl": {"groups": ["인사팀"], "users": []}},
    "d_exec": {"_id": "d_exec", "title": "16.이사회운영규정", "path": "dataset/_acl_test/임원/16.이사회.doc",
               "acl": {"groups": ["임원"], "users": []}},
}
CHUNK_ACL = {"d_pub:0": ["all"], "d_pub:1": ["all"], "d_hr:0": ["인사팀"], "d_exec:0": ["임원"]}
SECTIONS = {
    "d_pub": [{"section_id": 0, "path": ["1. 적용대상"], "page_from": None, "page_to": None, "text": "경조사 적용대상 본문"},
              {"section_id": 1, "path": ["2. 지원기준"], "page_from": None, "page_to": None, "text": "결혼 50만원 " * 10}],
    "d_hr": [{"section_id": 0, "path": ["1. 목적"], "page_from": 1, "page_to": 2, "text": "학자금 목적 본문"}],
}
CHUNKS = {
    "d_hr": [{"_id": "d_hr:0", "no": 0, "section_id": 0, "path": ["1. 목적"], "page_from": 1, "page_to": 2,
              "text": "학자금 1쪽 청크"}],
}


#######################################################################################################
# 가짜 원문 저장소 (SourceStore 와 같은 메서드)
#######################################################################################################
class FakeStore:
    async def get_document(self, doc_id:str)->tuple:
        if doc_id in DOCS:
            return DOCS[doc_id], "agentic_rag_acl_test"
        return None, ""

    async def chunk_acl(self, chunk_ids:list)->dict:
        found:dict = {}
        for chunk_id in chunk_ids:
            if chunk_id in CHUNK_ACL:
                found[chunk_id] = CHUNK_ACL[chunk_id]
        return found

    async def get_sections(self, db_name:str, doc_id:str, section_id:int|None=None)->list:
        rows = SECTIONS.get(doc_id, [])
        if section_id is None:
            return rows
        return [row for row in rows if row["section_id"] == section_id]      # 그 절만

    async def get_chunks(self, db_name:str, doc_id:str, page:int|None=None)->list:
        rows = CHUNKS.get(doc_id, [])
        if page is None:
            return rows
        return [row for row in rows if row["page_from"] <= page <= row["page_to"]]   # 그 쪽에 걸친 것만

    async def aclose(self):
        pass


#######################################################################################################
# 가짜 파이프라인 — ask 인자를 적어 두고, 정해진 근거를 돌려줌
#######################################################################################################
class FakePipeline:
    #------------------------------------------------------------------
    # -option : evidence_chunk = 돌려줄 근거 청크 id (default='d_pub:1')
    # -option : delays = 경로별 걸리는 시간(초) {"auto": 2.0} (시간 예산 시험용)
    # -option : hits = search 가 돌려줄 청크 id 목록
    #------------------------------------------------------------------
    def __init__(self, evidence_chunk:str="d_pub:1", delays:dict|None=None, hits:list|None=None):
        self.evidence_chunk = evidence_chunk
        self.delays = delays or {}
        self.hits = hits if hits is not None else ["d_pub:0", "d_pub:1"]
        self.ask_calls:list = []          # [{"question","history","groups","mode","kind","run_fields"}]
        self.retrieve_calls:list = []     # [RetrieveInput]

    async def ask(self, question:str, history:list|None=None, groups:list|None=None, mode:str="simple",
                  kind:str="ask", run_fields:dict|None=None, generate:bool=True)->dict:
        self.ask_calls.append({"question": question, "history": history, "groups": groups, "mode": mode,
                               "kind": kind, "run_fields": run_fields})
        await asyncio.sleep(self.delays.get(mode, 0.0))
        doc_id = self.evidence_chunk.split(":")[0]
        evidence = [{"eid": "E1", "doc_id": doc_id, "doc_title": DOCS[doc_id]["title"], "chunk_ids": [self.evidence_chunk],
                     "rel": 0.91, "round": 0, "tokens": 30, "text": "결혼 축하금 50만원 " * 200, "source": "search",
                     "version": "", "section_id": 1, "path": ["2. 지원기준", "가. 결혼"], "page_from": None,
                     "page_to": None}]
        return {"run_id": "r_test", "answer": f'답:{question} [E1]', "refused": False, "citations": ["E1"],
                "evidence": evidence, "timings_ms": {"total": 1234.5}, "degraded": [], "route": mode,
                "version": {"filter": "off"}, "error": None}

    async def _decide_version(self, question:str)->dict:
        return {"filter": "off", "date": None}

    async def _retrieve(self, inp):
        self.retrieve_calls.append(inp)
        hits:list = []
        for position, chunk_id in enumerate(self.hits):
            doc_id = chunk_id.split(":")[0]
            hits.append(ChunkRef(chunk_id=chunk_id, doc_id=doc_id, doc_title=DOCS[doc_id]["title"], section_id=1,
                                 path=["2. 지원기준"], page_from=3, page_to=3, text="청크 본문 " * 500,
                                 score=0.9 - position * 0.1, rank=position + 1))
        return RetrieveOutput(hits=hits[:inp.top_k])

    async def aclose(self):
        pass


#######################################################################################################
# 가짜 기록기 — start_run · end_run 을 적어 둠
#######################################################################################################
class FakeRecorder:
    def __init__(self):
        self.runs:list = []

    def start_run(self, kind:str, fields:dict)->str:
        self.runs.append({"kind": kind, "fields": dict(fields), "end": None})
        return f'r_{len(self.runs)}'

    def end_run(self, run_id:str, status:str, fields:dict):
        self.runs[-1]["end"] = (status, dict(fields))

    def close(self):
        pass


#----------------------------------------------------------------------
# 시험용 앱 만들기
# -option : groups = 서버 그룹 (default=['인사팀','all']), settings_override = [mcp] 덮어쓰기
#----------------------------------------------------------------------
def make_app(groups:list|None=None, pipeline=None, settings_override:dict|None=None, acl_degraded:list|None=None,
             recorder=None)->McpApp:
    if groups is None:
        groups = ["인사팀", "all"]
    config = {"mongo": {"db": "agentic_rag_acl_test"}, "mcp": dict(settings_override or {})}
    settings = mcp_settings(config)
    return McpApp(config=config, settings=settings, groups=groups, acl_degraded=acl_degraded or [],
                  recorder=recorder or FakeRecorder(), pipeline=pipeline or FakePipeline(), store=FakeStore())


#----------------------------------------------------------------------
# 메모리 MCP 클라이언트로 도구 하나 부르기 => structured_content 돌려줌
#----------------------------------------------------------------------
def call_tool(app:McpApp, name:str, arguments:dict)->dict:
    from mcp import Client

    async def run()->dict:
        async with Client(create_server(app)) as client:
            result = await client.call_tool(name, arguments)
            assert result.is_error is False, result
            return result.structured_content

    return asyncio.run(run())


#######################################################################################################
# T003 — 도구 목록
#######################################################################################################
def test_tool_list_has_three_tools():
    from mcp import Client

    async def run()->list:
        async with Client(create_server(make_app())) as client:
            tools = await client.list_tools()
            return sorted(tool.name for tool in tools.tools)     # 도구 이름만 정렬

    assert asyncio.run(run()) == ["ask", "get_source", "search"]


#######################################################################################################
# T004a — ACL 경로 판정 · 범위 적용 · strict
#######################################################################################################
def base_config(okf:bool=False, graph:bool=False, source:str="db")->dict:
    return {"mongo": {"db": "x"}, "retrieve": {"mode": "hybrid", "okf": {"enabled": okf, "source": source}},
            "graph": {"enabled": graph}, "verify": {"enabled": True}, "obs": {"otel": {"enabled": True}},
            "okf": {"enabled": False}, "_root": {"enabled": True}}


def test_acl_unsafe_paths_allowlist():
    assert acl_unsafe_paths(base_config()) == []                                 # verify · obs.otel 은 안전, _root 무시
    names = [item["name"] for item in acl_unsafe_paths(base_config(okf=True, graph=True))]   # 이름만 뽑음
    assert names == ["okf", "graph"]
    nav = acl_unsafe_paths(base_config(okf=True, source="nav"))
    assert nav == [{"switch": "retrieve.okf", "name": "okf_nav"}]
    unknown_config = base_config()
    unknown_config["rerank"] = {"enabled": True}                                 # 모르는 경로 → 끔
    assert acl_unsafe_paths(unknown_config) == [{"switch": "rerank", "name": "unknown:rerank"}]


def test_apply_acl_scope_all_keeps_config():
    config = base_config(okf=True, graph=True)
    scoped, degraded, switches = apply_acl_scope(config=config, groups=["all"])
    assert scoped is config and degraded == [] and switches == []               # 그룹 all → 그대로 (SC-001)


def test_apply_acl_scope_restricted_turns_off_on_copy():
    config = base_config(okf=True, graph=True)
    scoped, degraded, switches = apply_acl_scope(config=config, groups=["인사팀", "all"])
    assert degraded == ["okf", "graph"] and switches == ["retrieve.okf", "graph"]
    assert scoped["retrieve"]["okf"]["enabled"] is False and scoped["graph"]["enabled"] is False
    assert config["retrieve"]["okf"]["enabled"] is True                          # 원본은 그대로
    assert scoped["verify"]["enabled"] is True                                   # 안전 경로는 안 건드림


def test_apply_acl_scope_strict_refuses():
    with pytest.raises(AclScopeError) as error:
        apply_acl_scope(config=base_config(graph=True), groups=["인사팀"], strict=True)
    assert "[graph].enabled" in str(error.value)
    # 끌 경로가 없으면 strict 여도 시작
    scoped, degraded, _ = apply_acl_scope(config=base_config(), groups=["인사팀"], strict=True)
    assert degraded == []


def test_resolve_groups_priority_and_public():
    settings = mcp_settings({})
    assert resolve_groups(cli_groups="인사팀, 임원", env_groups="재무팀", settings=settings) == (["인사팀", "임원", "all"], "cli")
    assert resolve_groups(cli_groups=None, env_groups="재무팀", settings=settings) == (["재무팀", "all"], "env")
    assert resolve_groups(cli_groups=None, env_groups=None, settings=settings) == (["all"], "config")
    no_public = mcp_settings({"mcp": {"include_public": False}})
    assert resolve_groups(cli_groups="인사팀", env_groups=None, settings=no_public) == (["인사팀"], "cli")


def test_normalize_history_formats():
    history = [{"q": "연차는?", "a": "15일"}, {"question": "그럼 이월은?", "answer": "불가"}, {"a": "질문 없음"}, "x"]
    assert normalize_history(history) == [{"q": "연차는?", "a": "15일"}, {"q": "그럼 이월은?", "a": "불가"}]
    assert normalize_history(None) == []


#######################################################################################################
# T005 · T006 — ask
#######################################################################################################
def test_ask_returns_structured_evidence_and_passes_groups():
    pipeline = FakePipeline()
    app = make_app(pipeline=pipeline, acl_degraded=["okf", "graph"], settings_override={"max_text_chars": 100})
    result = call_tool(app, "ask", {"question": "경조사 결혼 지원금은?", "history": [{"q": "안녕", "a": "네"}],
                                    "mode": "simple"})

    assert result["answer"].startswith("답:경조사")
    assert result["status"]["state"] == "ok"
    assert result["status"]["acl_degraded"] == ["okf", "graph"]              # FR-004a 응답 표시
    assert result["status"]["groups"] == ["인사팀", "all"]
    evidence = result["evidence"][0]
    assert evidence["doc_id"] == "d_pub" and evidence["title"] == "03.경조사지원규정"
    assert evidence["section_path"] == "2. 지원기준 > 가. 결혼" and evidence["section_id"] == 1
    assert "page" in evidence and len(evidence["text"]) == 100 and evidence["truncated"] is True
    call = pipeline.ask_calls[0]
    assert call["groups"] == ["인사팀", "all"] and call["mode"] == "simple"       # FR-003 그룹 전달
    assert call["kind"] == "mcp" and call["run_fields"]["tool"] == "ask"         # FR-006 obs
    assert call["history"] == [{"q": "안녕", "a": "네"}]


def test_ask_default_mode_from_settings():
    pipeline = FakePipeline()
    call_tool(make_app(pipeline=pipeline), "ask", {"question": "질문"})
    assert pipeline.ask_calls[0]["mode"] == "auto"                               # [mcp].default_mode 기본


def test_ask_falls_back_to_simple_when_over_budget():
    pipeline = FakePipeline(delays={"auto": 2.0})
    app = make_app(pipeline=pipeline, settings_override={"time_budget_sec": 1.0, "fallback_reserve_sec": 0.5})
    result = asyncio.run(app.ask(question="오래 걸리는 질문", mode="auto"))
    assert result["status"]["state"] == "fallback" and result["status"]["fallback"] == "simple"
    assert [call["mode"] for call in pipeline.ask_calls] == ["auto", "simple"]
    assert pipeline.ask_calls[1]["run_fields"]["mcp"]["fallback_from"] == "auto"
    assert result["answer"] != ""


def test_ask_timeout_when_simple_over_budget():
    pipeline = FakePipeline(delays={"simple": 2.0})
    app = make_app(pipeline=pipeline, settings_override={"time_budget_sec": 0.3})
    result = asyncio.run(app.ask(question="느린 질문", mode="simple"))
    assert result["status"]["state"] == "timeout" and result["answer"] == ""


def test_ask_hides_answer_when_evidence_out_of_scope():
    pipeline = FakePipeline(evidence_chunk="d_exec:0")                           # 임원 문서 근거 (안전장치 시험)
    result = asyncio.run(make_app(pipeline=pipeline).ask(question="이사회 소집은?", mode="simple"))
    assert result["status"]["state"] == "acl_blocked"
    assert result["answer"] == "" and result["evidence"] == []
    assert result["status"]["blocked_chunks"] == ["d_exec:0"]


@pytest.mark.parametrize("delays, fallback", [({}, None), ({"auto": 2.0}, "simple")])
def test_ask_result_error_becomes_error_state(delays, fallback):
    # [bong][2026-12-24] 검색 서버 오류처럼 결과에 error 가 있으면 state 도 error (simple 로 바꾼 뒤 실패해도), 안내 글은 그대로 전달
    class ErrorPipeline(FakePipeline):
        async def ask(self, question:str, **kwargs)->dict:
            result = await super().ask(question, **kwargs)
            result.update({"answer": "문서 검색 서버에 오류가 나서 답하지 못했습니다.", "evidence": [], "citations": [],
                           "error": "[mongo] 검색 실패", "degraded": ["retrieve"]})
            return result

    app = make_app(pipeline=ErrorPipeline(delays=delays),
                   settings_override={"time_budget_sec": 1.0, "fallback_reserve_sec": 0.5})
    result = asyncio.run(app.ask(question="질문", mode="auto"))
    assert result["status"]["state"] == "error" and result["status"]["error"] == "[mongo] 검색 실패"
    assert result["status"]["fallback"] == fallback and result["status"]["degraded"] == ["retrieve"]
    assert "검색 서버에 오류" in result["answer"] and result["refused"] is False


def test_ask_bad_mode_and_start_error():
    app = make_app()
    assert asyncio.run(app.ask(question="q", mode="fast"))["status"]["state"] == "error"
    app.start_error = "MongoDB 연결 실패"
    result = asyncio.run(app.ask(question="q", mode="simple"))
    assert result["status"]["state"] == "error" and "MongoDB" in result["status"]["error"]


#######################################################################################################
# T009 · T010 — search · get_source
#######################################################################################################
def test_search_limits_top_k_and_filters_out_of_scope():
    pipeline = FakePipeline(hits=["d_pub:0", "d_exec:0", "d_hr:0", "d_pub:1"])
    recorder = FakeRecorder()
    app = make_app(pipeline=pipeline, recorder=recorder, settings_override={"max_top_k": 3, "max_text_chars": 50})
    result = call_tool(app, "search", {"query": "규정", "top_k": 10})

    assert pipeline.retrieve_calls[0].top_k == 3                                 # 상한으로 줄임
    assert pipeline.retrieve_calls[0].groups == ["인사팀", "all"]
    ids = [row["id"] for row in result["results"]]                               # 결과 청크 id 만 뽑음
    assert ids == ["d_pub:0", "d_hr:0"]                                          # 임원 청크는 빠짐
    row = result["results"][0]
    assert row["title"] == "03.경조사지원규정" and row["page"] == 3 and row["section_path"] == "2. 지원기준"
    assert len(row["text"]) == 50 and row["truncated"] is True
    assert result["status"]["blocked_chunks"] == ["d_exec:0"]
    assert recorder.runs[0]["kind"] == "mcp" and recorder.runs[0]["fields"]["tool"] == "search"   # FR-006
    assert recorder.runs[0]["end"][0] == "ok"


def test_search_default_top_k():
    pipeline = FakePipeline(hits=[f'd_pub:{number}' for number in range(2)])
    asyncio.run(make_app(pipeline=pipeline).search(query="규정"))
    assert pipeline.retrieve_calls[0].top_k == 5


def test_get_source_forbidden_returns_no_text():
    result = call_tool(make_app(), "get_source", {"doc_id": "d_exec"})
    assert result["status"]["state"] == "forbidden" and result["status"]["error"] == "권한 없음"
    assert result["text"] == "" and result["title"] == ""                       # 제목도 싣지 않음


def test_get_source_section_page_whole_and_not_found():
    app = make_app(settings_override={"source_max_chars": 30})
    section = call_tool(app, "get_source", {"doc_id": "d_pub", "section_id": "0"})
    assert section["status"]["state"] == "ok" and section["text"] == "경조사 적용대상 본문"
    assert section["section_path"] == "1. 적용대상" and section["title"] == "03.경조사지원규정"

    whole = asyncio.run(app.get_source(doc_id="d_pub"))
    assert len(whole["text"]) == 30 and whole["truncated"] is True and whole["chars"] > 30

    page = asyncio.run(app.get_source(doc_id="d_hr", page=2))
    assert page["status"]["state"] == "ok" and page["text"] == "학자금 1쪽 청크"

    assert asyncio.run(app.get_source(doc_id="d_nope"))["status"]["state"] == "not_found"
    assert asyncio.run(app.get_source(doc_id="d_pub", section_id=9))["status"]["state"] == "not_found"
    assert asyncio.run(app.get_source(doc_id="d_pub", section_id="가"))["status"]["state"] == "error"


def test_get_source_all_scope_cannot_see_group_docs():
    # 그룹 all 서버는 인사팀 전용 문서를 못 봄 (all 은 '모두 보기' 가 아니라 '공개 문서' 그룹)
    result = asyncio.run(make_app(groups=["all"]).get_source(doc_id="d_hr"))
    assert result["status"]["state"] == "forbidden"


#######################################################################################################
# T011 · CLI · 파이프라인 근거 필드
#######################################################################################################
def test_obs_kind_mcp_goes_to_runs():
    assert RUN_COLLECTION_BY_KIND["mcp"] == "runs"


def test_cli_has_mcp_command():
    args = cli.build_arg_parser().parse_args(["mcp", "--groups", "인사팀,임원", "--strict-acl", "--no-obs"])
    assert args.command == "mcp" and args.groups == "인사팀,임원" and args.strict_acl and args.no_obs


def test_run_mcp_strict_refuses_before_serving(monkeypatch):
    monkeypatch.delenv(mcp_server.ENV_GROUPS, raising=False)
    config = base_config(graph=True)
    config["mcp"] = {"strict_acl": True}
    assert mcp_server.run_mcp(config=config, cli_groups="인사팀", obs_enabled=False) == 2


def test_base_result_evidence_has_section_and_page():
    item = Evidence(eid="E1", doc_id="d_1", doc_title="규정", section_id=4, path=["제1장", "제2조"], page_from=3,
                    page_to=4, chunk_ids=["d_1:7"], text="본문")
    result = Pipeline._base_result(query_text="q", hits=[], evidence=[item], judged=[], generate_output=None,
                                   timings={}, degraded=[], counts=Pipeline._empty_counts())
    row = result["evidence"][0]
    assert row["section_id"] == 4 and row["path"] == ["제1장", "제2조"] and row["page_from"] == 3 and row["page_to"] == 4
