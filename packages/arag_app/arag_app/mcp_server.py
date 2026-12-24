#----------------------------------------------------------------------
# AgenticRAG MCP 서버 (AR-007 1단계) — stdio 로 ask · search · get_source 도구를 연다
# - 설치 : uv pip install --python .venv/bin/python -e "packages/arag_app[mcp]"   (mcp==2.3.0)
# - 실행 : cd AgenticRAG
#          .venv/bin/python -m arag_app mcp                          # 그룹 = [mcp].groups (기본 ["all"])
#          .venv/bin/python -m arag_app mcp --groups 인사팀           # 보기 범위를 인사팀 (+ 공개 all) 으로
#          ARAG_MCP_GROUPS=인사팀,임원 .venv/bin/python -m arag_app mcp
# - 등록 : claude mcp add agentic-rag -- /Volumes/데이터/project/AgenticRAG/.venv/bin/python -m arag_app mcp --groups 인사팀
# - 출처 : https://modelcontextprotocol.io/  · Python SDK https://github.com/modelcontextprotocol/python-sdk
#          도구 이름 · 응답 모양은 사내 mpower_rag MCP 규격(spec 024 search · fetch)에 맞춤 — results[] · status · id
# - 주의 :
#   1) stdio 서버는 stdout 이 프로토콜 통로다. 서빙 중에는 SDK 가 fd 1 을 stderr 로 돌려 두므로 print 가 섞이지 않지만,
#      서빙 전(파이프라인 · 기록기 만들 때) 출력은 이 모듈이 stderr 로 돌린다.
#   2) 1단계 ACL(--groups)은 서버를 띄우는 사람이 정하는 '보기 범위 설정'이지 보안 경계가 아니다 (spec 검토 3).
#   3) 그룹을 좁히면 ACL 을 못 지키는 경로(OKF · 그래프)를 끄고 벡터 + BM25 로만 찾는다 (FR-004a).
#      [mcp].strict_acl = true 면 그런 설정일 때 시작을 거부한다 (FR-004b).
#----------------------------------------------------------------------
#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.mcp_server import McpApp, create_server, apply_acl_scope, mcp_settings
# settings = mcp_settings(config)
# scoped_config, acl_degraded, switches = apply_acl_scope(config=config, groups=["인사팀", "all"], strict=False)
# app = McpApp(config=scoped_config, settings=settings, groups=["인사팀", "all"], acl_degraded=acl_degraded)
# server = create_server(app)
# asyncio.run(server.run_stdio_async())
#--------------------------------------------------------------------------------
import asyncio
import contextlib
import copy
import os
import sys
import time
from typing import Any

from pymongo import ASCENDING, AsyncMongoClient     # pip install pymongo

from arag_core.recorder import NOOP_RECORDER
from arag_retrieve import RetrieveInput

from .pipeline import VERSION_DECISION, Pipeline, okf_search_config


#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
SERVER_NAME = "agentic-rag"                 # MCP 클라이언트에 보이는 서버 이름
ENV_GROUPS = "ARAG_MCP_GROUPS"              # 그룹을 환경변수로 줄 때 이름 (쉼표로 여러 개)
PUBLIC_GROUP = "all"                        # 모두 열람 그룹 — 색인 [index.acl] 의 "all"
ASK_MODES = ["auto", "simple", "complex"]   # ask 도구가 받는 경로 (pipeline.MODES 와 같음)

# [mcp] 절 기본값 — 설정 파일에 [mcp] 가 없어도 돈다
MCP_DEFAULTS:dict = {
    "groups": [PUBLIC_GROUP],       # 서버 보기 범위 기본값 (CLI --groups > 환경변수 ARAG_MCP_GROUPS > 이 값)
    "include_public": True,         # True 면 준 그룹에 "all"(공개 문서)을 늘 더함 — 인사팀도 공개 규정은 봐야 하므로
    "default_mode": "auto",         # ask 의 mode 를 안 줬을 때 경로 (auto = Jev 라우팅이 simple · complex 를 고름)
    "time_budget_sec": 45,          # ask 한 번의 시간 예산(초) — MCP 클라이언트 시간 제한(보통 60초)보다 작게
    "fallback_reserve_sec": 15,     # auto · complex 가 예산을 넘길 때 simple 로 다시 답할 몫(초) — 예산 - 이 값까지 기다림
    "default_top_k": 5,             # search 의 top_k 를 안 줬을 때 개수
    "max_top_k": 20,                # search 의 top_k 상한 (클라이언트가 크게 불러도 여기까지)
    "max_text_chars": 1500,         # ask 근거 · search 결과 글 앞부분 글자 수 상한 (클라이언트 컨텍스트 낭비 방지)
    "source_max_chars": 8000,       # get_source 원문 글자 수 상한 (넘으면 자르고 truncated=true)
    "strict_acl": False,            # True 면 그룹 제한 + ACL 미지원 경로 설정일 때 시작 거부
}

# ACL 경로 판정 허용 목록 (plan 위험 대책: "ACL을 지원한다고 표시된 경로만 허용" — 모르는 경로는 끔)
#   => 설정에서 enabled = true 인 절을 모두 찾아, 아래 '안전' 목록에 없으면 ACL 미지원으로 보고 끈다
ACL_SAFE_SWITCHES:dict = {
    "verify": "답 검증 — 이미 고른 근거 안에서만 봄",
    "obs.otel": "실행 기록 내보내기 — 검색에 관여 안 함",
}
# 알려진 ACL 미지원 경로 → 응답 status.acl_degraded 에 쓸 이름
ACL_UNSAFE_SWITCHES:dict = {
    "retrieve.okf": "okf",          # 세 갈래 검색 — OKF 개념은 여러 문서를 합친 것 (문서 단위 권한 없음)
    "okf": "okf",                   # 질의 단계 OKF 기능 (아직 없음, 켜면 끔)
    "graph": "graph",               # 그래프 확장 — 관계 · 사실이 여러 문서에서 옴
}


#######################################################################################################
# 시작 거부 오류 (strict_acl)
#######################################################################################################
class AclScopeError(Exception):
    pass


#----------------------------------------------------------------------
# [mcp] 설정 읽기 => 기본값 + 설정 파일 값
# -in : config = load_config 결과
# -out: settings:dict = MCP_DEFAULTS 키 모두
#----------------------------------------------------------------------
def mcp_settings(config:dict)->dict:
    settings = dict(MCP_DEFAULTS)                   # 기본값 복사 (원본을 바꾸지 않으려고)
    file_settings = config.get("mcp", {})           # 설정 파일의 [mcp] (없으면 빈 dict)
    settings.update(file_settings)

    # 값 확인
    assert settings["default_mode"] in ASK_MODES, f'[mcp].default_mode is wrong:{settings["default_mode"]}'
    assert settings["time_budget_sec"] > 0, f'[mcp].time_budget_sec is wrong'
    assert settings["max_top_k"] > 0, f'[mcp].max_top_k is wrong'
    return settings


#----------------------------------------------------------------------
# 그룹 글 → 목록 => '인사팀, 임원' → ['인사팀', '임원'] (빈 칸 · 빈 값 버림, 순서 유지, 중복 제거)
# -in : text = '인사팀,임원'
# -out: groups:list
#----------------------------------------------------------------------
def parse_groups(text:str)->list:
    groups:list = []
    for piece in text.split(","):
        name = piece.strip()
        if name == "":
            continue
        if name not in groups:
            groups.append(name)
    return groups


#----------------------------------------------------------------------
# 서버 그룹 정하기 => CLI --groups > 환경변수 ARAG_MCP_GROUPS > [mcp].groups, include_public 이면 "all" 더함
# -in : cli_groups = '인사팀' 또는 None
# -in : env_groups = os.environ.get('ARAG_MCP_GROUPS') 값 또는 None
# -in : settings = mcp_settings 결과
# -out: (groups:list = 실제로 검색에 쓸 그룹, source:str = 'cli' | 'env' | 'config')
#----------------------------------------------------------------------
def resolve_groups(cli_groups:str|None, env_groups:str|None, settings:dict)->tuple:
    source:str = "config"
    groups:list = list(settings["groups"])

    #-------------------------------------------------------------------
    if cli_groups:                                   # 1) 명령줄이 가장 우선
        groups = parse_groups(cli_groups)
        source = "cli"
    #-------------------------------------------------------------------
    elif env_groups:                                 # 2) 환경변수
        groups = parse_groups(env_groups)
        source = "env"

    assert len(groups) > 0, f'groups is empty'

    # 3) 공개 그룹 더하기 — 인사팀 사용자도 공개(all) 규정은 볼 수 있어야 함
    if settings["include_public"] and PUBLIC_GROUP not in groups:
        groups.append(PUBLIC_GROUP)
    return groups, source


#----------------------------------------------------------------------
# 그룹이 좁혀졌는지 => ["all"] 하나뿐이면 False (CLI 와 같은 범위), 그 밖은 True
# -in : groups = ['인사팀', 'all']
# -out: restricted:bool
#----------------------------------------------------------------------
def is_restricted(groups:list)->bool:
    unique_groups = sorted(set(groups))             # 순서 · 중복 무시
    return unique_groups != [PUBLIC_GROUP]


#----------------------------------------------------------------------
# 설정에서 enabled = true 인 절 찾기 (재귀) => ['retrieve.okf', 'graph', 'verify']
# -in : config = 설정 dict
# -option : prefix = 지금 절 이름 (재귀용, default='')
# -out: switches:list = 점으로 이은 절 이름
#----------------------------------------------------------------------
def find_enabled_switches(config:dict, prefix:str="")->list:
    switches:list = []
    for key, value in config.items():
        if key.startswith("_"):                     # _root · _hash 같은 내부 값은 건너뜀
            continue
        if not isinstance(value, dict):
            continue
        section_name = key if prefix == "" else f'{prefix}.{key}'
        if value.get("enabled") is True:
            switches.append(section_name)
        switches.extend(find_enabled_switches(config=value, prefix=section_name))   # 하위 절도 확인
    return switches


#----------------------------------------------------------------------
# ACL 미지원 경로 판정 (허용 목록 방식) => 켜져 있는 절 중 안전 목록에 없는 것
# -in : config = 설정 dict
# -out: unsafe:list[dict] = [{"switch": "retrieve.okf", "name": "okf"}, {"switch": "graph", "name": "graph"}]
#       => 이름 규칙 : 알려진 경로는 okf · okf_nav · graph, 모르는 경로는 'unknown:절이름'
#----------------------------------------------------------------------
def acl_unsafe_paths(config:dict)->list:
    unsafe:list = []
    for switch in find_enabled_switches(config=config):
        #-------------------------------------------------------------------
        if switch in ACL_SAFE_SWITCHES:              # 안전하다고 표시된 경로 → 그대로 둠
            continue
        #-------------------------------------------------------------------
        elif switch in ACL_UNSAFE_SWITCHES:          # 알려진 ACL 미지원 경로
            name = ACL_UNSAFE_SWITCHES[switch]
            # 세 갈래 중 위키 nav 탐색이면 이름을 따로 (OKF 탐색 검색 — groups 를 아예 안 씀)
            if switch == "retrieve.okf" and config.get("retrieve", {}).get("okf", {}).get("source") == "nav":
                name = "okf_nav"
        #-------------------------------------------------------------------
        else:                                        # 모르는 경로 → ACL 을 지킨다는 표시가 없으니 끔
            name = f'unknown:{switch}'
        unsafe.append({"switch": switch, "name": name})
    return unsafe


#----------------------------------------------------------------------
# 그룹 범위에 맞춰 설정 사본 만들기 (plan 결정 5) => 그룹이 ["all"] 이면 설정 그대로
# -in : config = 설정 dict, groups = ['인사팀', 'all']
# -option : strict = True 면 끌 경로가 있을 때 AclScopeError (default=False)
# -out: (scoped_config:dict = 경로를 끈 사본(또는 원본), acl_degraded:list = 끈 경로 이름, switches:list = 끈 절 이름)
#----------------------------------------------------------------------
def apply_acl_scope(config:dict, groups:list, strict:bool=False)->tuple:
    # 1) 그룹 제한이 아니면 아무것도 안 바꿈 (SC-001: CLI 와 같은 결과)
    if not is_restricted(groups):
        return config, [], []

    # 2) 끌 경로 찾기
    unsafe = acl_unsafe_paths(config=config)
    if len(unsafe) == 0:
        return config, [], []

    switches = [item["switch"] for item in unsafe]       # 끌 절 이름만 뽑음 ['retrieve.okf', 'graph']

    # 3) strict 면 시작 거부 — 어느 설정을 끄라는지 알림
    if strict:
        switch_text = ", ".join(f'[{switch}].enabled' for switch in switches)
        raise AclScopeError(f'그룹 {groups} 로 제한된 서버에서는 ACL 을 지키지 못하는 경로가 켜져 있어 시작하지 않습니다 '
                            f'([mcp].strict_acl = true). 끌 설정: {switch_text} = false')

    # 4) 사본에서 끄기 (원본 설정은 그대로 — 질문마다 바꾸지 않음, 한 서버 = 한 그룹 범위)
    scoped_config = copy.deepcopy(config)
    for switch in switches:
        section = scoped_config
        for part in switch.split("."):
            section = section[part]
        section["enabled"] = False

    # 5) 끈 경로 이름 (한 번씩만)
    acl_degraded:list = []
    for item in unsafe:
        if item["name"] not in acl_degraded:
            acl_degraded.append(item["name"])
    return scoped_config, acl_degraded, switches


#----------------------------------------------------------------------
# 앞 대화 형식 맞추기 => [{"q","a"}] 또는 [{"question","answer"}] → [{"q","a"}]
# -in : history = [{"q": "연차는?", "a": "15일"}] 또는 None
# -out: normalized:list = [{"q": …, "a": …}] (q 가 빈 줄은 버림)
#----------------------------------------------------------------------
def normalize_history(history:list|None)->list:
    normalized:list = []
    if not history:
        return normalized
    for turn in history:
        if not isinstance(turn, dict):
            continue
        question = turn.get("q") or turn.get("question") or ""
        answer = turn.get("a") or turn.get("answer") or ""
        if question == "":
            continue
        normalized.append({"q": str(question), "a": str(answer)})
    return normalized


#----------------------------------------------------------------------
# 글 앞부분만 남기기
# -in : text = 긴 글, max_chars = 1500
# -out: (clipped:str, truncated:bool = 잘랐으면 True)
#----------------------------------------------------------------------
def clip_text(text:str, max_chars:int)->tuple:
    if text is None:
        return "", False
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    return text[:max_chars], True


#----------------------------------------------------------------------
# 절 경로 목록 → 글 => ['제2장 복무', '제9조 안전'] → '제2장 복무 > 제9조 안전'
#----------------------------------------------------------------------
def section_path_text(path:list|None)->str:
    if not path:
        return ""
    return " > ".join(path)


#----------------------------------------------------------------------
# 두 그룹 목록이 겹치는지 => 문서 ACL 과 서버 그룹 중 하나라도 같으면 볼 수 있음 (검색의 $in 과 같은 규칙)
#----------------------------------------------------------------------
def groups_overlap(doc_groups:list, groups:list)->bool:
    for group in doc_groups:
        if group in groups:
            return True
    return False


#######################################################################################################
# 원문 · ACL 조회 저장소 — get_source 와 근거 ACL 재확인용 (MongoDB 직접 읽기)
#######################################################################################################
class SourceStore:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : uri = 'mongodb://127.0.0.1:27017/?directConnection=true', db = 'agentic_rag_sdp07'
    # -option : extra_dbs = 원본 DB 에 없을 때 더 찾아볼 DB (세 갈래 OKF 개념 DB 등, default=[])
    #------------------------------------------------------------------
    def __init__(self, uri:str, db:str, extra_dbs:list|None=None):
        assert uri, f'uri is empty'
        assert db, f'db is empty'
        self.client = AsyncMongoClient(uri, tz_aware=True)      # 연결은 처음 쓸 때 맺음 (서버가 없어도 시작은 됨)
        self.db_names:list = [db]                                # 찾아볼 DB 순서 (원본이 먼저)
        for extra_db in extra_dbs or []:
            if extra_db and extra_db not in self.db_names:
                self.db_names.append(extra_db)

    #------------------------------------------------------------------
    # 문서 행 찾기 => DB 를 순서대로 보고 처음 찾은 것
    # -in : doc_id = 'd_fc2895e9fcee7453'
    # -out: (document:dict|None, db_name:str)
    #------------------------------------------------------------------
    async def get_document(self, doc_id:str)->tuple:
        for db_name in self.db_names:
            document = await self.client[db_name]["documents"].find_one({"_id": doc_id}, {"card_embedding": 0})
            if document is not None:
                return document, db_name
        return None, ""

    #------------------------------------------------------------------
    # 청크 ACL 그룹 읽기 (근거 · 검색 결과 재확인용)
    # -in : chunk_ids = ['d_…:0', 'd_…:3']
    # -out: acl_by_chunk:dict = {chunk_id: ['all']} (못 찾은 청크는 빠짐)
    #------------------------------------------------------------------
    async def chunk_acl(self, chunk_ids:list)->dict:
        acl_by_chunk:dict = {}
        if len(chunk_ids) == 0:
            return acl_by_chunk
        for db_name in self.db_names:
            cursor = self.client[db_name]["chunks"].find({"_id": {"$in": list(chunk_ids)}}, {"acl_groups": 1})
            rows = await cursor.to_list()
            for row in rows:
                acl_by_chunk[row["_id"]] = list(row.get("acl_groups") or [])
        return acl_by_chunk

    #------------------------------------------------------------------
    # 문서의 절 목록 (section_id 순)
    # -in : db_name, doc_id
    # -option : section_id = 이 절 하나만 (default=None → 모두)
    # -out: sections:list[dict] = [{"section_id","path","page_from","page_to","text"}]
    #------------------------------------------------------------------
    async def get_sections(self, db_name:str, doc_id:str, section_id:int|None=None)->list:
        query:dict = {"doc_id": doc_id}
        if section_id is not None:
            query["section_id"] = section_id
        projection = {"section_id": 1, "path": 1, "page_from": 1, "page_to": 1, "text": 1}
        cursor = self.client[db_name]["sections"].find(query, projection).sort("section_id", ASCENDING)
        return await cursor.to_list()

    #------------------------------------------------------------------
    # 문서의 청크 목록 (no 순) => 절이 없는 문서 · 쪽으로 찾을 때
    # -in : db_name, doc_id
    # -option : page = 이 쪽이 걸친 청크만 (default=None → 모두)
    # -out: chunks:list[dict] = [{"no","section_id","path","page_from","page_to","text"}]
    #------------------------------------------------------------------
    async def get_chunks(self, db_name:str, doc_id:str, page:int|None=None)->list:
        query:dict = {"doc_id": doc_id}
        if page is not None:
            # 쪽 범위가 page 를 덮는 청크 (page_from ≤ page ≤ page_to)
            query["page_from"] = {"$lte": page}
            query["page_to"] = {"$gte": page}
        projection = {"no": 1, "section_id": 1, "path": 1, "page_from": 1, "page_to": 1, "text": 1}
        cursor = self.client[db_name]["chunks"].find(query, projection).sort("no", ASCENDING)
        return await cursor.to_list()

    #------------------------------------------------------------------
    # 연결 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        await self.client.close()


#######################################################################################################
# MCP 앱 — 도구 세 개의 실제 처리 (MCP SDK 와 떨어뜨려 단위 시험이 쉬움)
#######################################################################################################
class McpApp:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : config = 그룹 범위를 적용한 설정 (apply_acl_scope 결과)
    # -in : settings = mcp_settings 결과
    # -in : groups = 검색에 쓸 그룹 ['인사팀', 'all']
    # -option : acl_degraded = 끈 ACL 미지원 경로 이름 ['okf', 'graph'] (default=[])
    # -option : recorder = 기록기 (default=NOOP)
    # -option : pipeline · store = 시험용으로 미리 넣을 때 (default=None → start 에서 설정으로 만듦)
    #------------------------------------------------------------------
    def __init__(self, config:dict, settings:dict, groups:list, acl_degraded:list|None=None,
                 recorder=NOOP_RECORDER, pipeline=None, store=None):
        assert len(groups) > 0, f'groups is empty'
        self.config = config                        # 설정 (그룹 제한이면 OKF · 그래프 끈 사본)
        self.settings = settings                    # [mcp] 값
        self.groups = list(groups)                  # 모든 도구 호출에 쓸 그룹 (FR-003)
        self.acl_degraded = list(acl_degraded or [])   # 끈 경로 — 모든 응답 status 에 실음 (FR-004a)
        self.recorder = recorder
        self.pipeline = pipeline                    # Pipeline (start 에서 만듦)
        self.store = store                          # SourceStore (start 에서 만듦)
        self.start_error:str = ""                   # 시작 때 부품을 못 만들었으면 그 이유 (도구가 오류로 알림)
        self.owns_parts:bool = pipeline is None     # 내가 만든 부품만 close 에서 닫음

    #------------------------------------------------------------------
    # 부품 만들기 (서버 시작 때 한 번) => Pipeline · 원문 저장소
    # => 여기서 실패해도 서버는 뜨고, 도구 호출 때 status.state='error' 로 알린다 (spec Edge Case)
    #------------------------------------------------------------------
    def start(self):
        if self.pipeline is not None and self.store is not None:
            return
        try:
            if self.pipeline is None:
                self.pipeline = Pipeline.from_config(self.config, recorder=self.recorder)
            if self.store is None:
                mongo_config = self.config["mongo"]
                extra_dbs:list = []
                okf_config = okf_search_config(config=self.config)
                if okf_config["enabled"] and okf_config["source"] == "db":
                    extra_dbs.append(okf_config["db"])     # 세 갈래 OKF 개념 문서도 원문 조회 (그룹 all 일 때만 켜짐)
                self.store = SourceStore(uri=mongo_config["uri"], db=mongo_config["db"], extra_dbs=extra_dbs)
        except Exception as e:
            self.start_error = f'{type(e).__name__}: {e}'
            print(f'[error]McpApp.start=>부품 만들기 실패:{self.start_error}', file=sys.stderr)

    #------------------------------------------------------------------
    # 부품 닫기 (서버 끝날 때)
    #------------------------------------------------------------------
    async def close(self):
        if not self.owns_parts:
            return
        if self.pipeline is not None:
            await self.pipeline.aclose()
        if self.store is not None:
            await self.store.aclose()

    #------------------------------------------------------------------
    # 모든 응답에 들어갈 status 바탕
    # -option : state = 'ok' | 'fallback' | 'timeout' | 'error' | 'acl_blocked' (default='ok')
    # -option : error = 오류 글 (default=None)
    # -out: status:dict = {"state","groups","acl_degraded","error"}
    #------------------------------------------------------------------
    def make_status(self, state:str="ok", error:str|None=None)->dict:
        return {"state": state, "groups": list(self.groups), "acl_degraded": list(self.acl_degraded), "error": error}

    #------------------------------------------------------------------
    # 실행 기록에 붙일 MCP 정보
    # -in : tool = 'ask' | 'search' | 'get_source'
    # -out: fields:dict
    #------------------------------------------------------------------
    def run_fields(self, tool:str)->dict:
        return {"tool": tool, "mcp": {"tool": tool, "groups": list(self.groups), "acl_degraded": list(self.acl_degraded),
                                      "db": self.config.get("mongo", {}).get("db", "")}}

    #------------------------------------------------------------------
    # 청크 ACL 재확인 => 서버 그룹으로 볼 수 없는 청크 id 목록 (검색 필터를 한 번 더 확인 — 안전장치)
    # -in : chunk_ids = ['d_…:0']
    # -out: blocked:list = 권한 밖 청크 id. 그룹 제한 서버에서는 DB 에서 못 찾은 청크(출처 모름)도 막음
    #------------------------------------------------------------------
    async def blocked_chunks(self, chunk_ids:list)->list:
        blocked:list = []
        if len(chunk_ids) == 0 or self.store is None:
            return blocked
        acl_by_chunk = await self.store.chunk_acl(chunk_ids)
        restricted = is_restricted(self.groups)
        for chunk_id in chunk_ids:
            #-------------------------------------------------------------------
            if chunk_id in acl_by_chunk:                     # 찾은 청크 → 그룹이 겹쳐야 통과
                if not groups_overlap(acl_by_chunk[chunk_id], self.groups):
                    blocked.append(chunk_id)
            #-------------------------------------------------------------------
            elif restricted:                                 # 못 찾음 + 그룹 제한 → 출처를 확인할 수 없으니 막음
                blocked.append(chunk_id)
        return blocked

    #------------------------------------------------------------------
    # 파이프라인 근거 행 → MCP 근거 (doc_id · title · page · section_path · text)
    # -in : evidence_rows = pipeline.ask 결과의 evidence
    # -out: rows:list[dict]
    #------------------------------------------------------------------
    def evidence_to_rows(self, evidence_rows:list)->list:
        rows:list = []
        for item in evidence_rows:
            text, truncated = clip_text(item.get("text", ""), self.settings["max_text_chars"])
            rows.append({
                "eid": item.get("eid"),                              # 답 속 인용 번호 [E1] 과 이어짐
                "doc_id": item.get("doc_id"),
                "title": item.get("doc_title", ""),
                "page": item.get("page_from"),                       # 시작 쪽 (PDF 만, 아니면 null)
                "page_to": item.get("page_to"),
                "section_id": item.get("section_id"),                # get_source(doc_id, section_id) 로 원문 열기
                "section_path": section_path_text(item.get("path")),
                "version": item.get("version", ""),                  # 판 표시 (판 묶음 규정만)
                "rel": item.get("rel"),                              # 관련도 (Jev J2)
                "source": item.get("source", "search"),              # search | graph
                "chunk_ids": list(item.get("chunk_ids") or []),
                "text": text,
                "truncated": truncated,
            })
        return rows

    #==================================================================
    # 도구 1 — ask
    #==================================================================

    #------------------------------------------------------------------
    # 질문에 답하기 => Pipeline.ask 를 시간 예산 안에서 부르고, 근거를 구조화해 돌려줌
    # -in : question = '연차 이월 규정은?'
    # -option : history = [{"q": "…", "a": "…"}] (default=None)
    # -option : mode = 'auto' | 'simple' | 'complex' (default=None → [mcp].default_mode)
    # -out: response:dict = {"answer","refused","evidence"[],"citations","status","run_id","timings_ms"}
    #       status.state : ok | fallback(예산 넘겨 simple 로 답함) | timeout | error | acl_blocked
    #------------------------------------------------------------------
    async def ask(self, question:str, history:list|None=None, mode:str|None=None)->dict:
        assert question, f'question is empty'
        response:dict = {"answer": "", "refused": None, "evidence": [], "citations": [], "run_id": "",
                         "timings_ms": {}, "status": self.make_status()}

        # 1) 경로 · 앞 대화 확인
        if mode is None or mode == "":
            mode = self.settings["default_mode"]
        if mode not in ASK_MODES:
            response["status"] = self.make_status(state="error", error=f'mode 는 {ASK_MODES} 중 하나여야 합니다: {mode}')
            return response
        turns = normalize_history(history)
        if self.start_error:
            response["status"] = self.make_status(state="error", error=f'서버 준비 실패: {self.start_error}')
            return response

        # 2) 시간 예산 안에서 묻기 — auto · complex 는 (예산 - 여유) 까지만 기다리고 넘으면 simple 로 다시
        start_time = time.perf_counter()
        budget_sec = float(self.settings["time_budget_sec"])
        state:str = "ok"
        fallback:str|None = None
        result:dict|None = None
        try:
            #-------------------------------------------------------------------
            if mode == "simple":                         # simple → 예산 전부
                result = await self._ask_with_timeout(question=question, history=turns, mode="simple",
                                                      timeout_sec=budget_sec, extra={})
            #-------------------------------------------------------------------
            else:                                        # auto · complex → 여유를 남기고 기다림
                first_timeout = max(budget_sec - float(self.settings["fallback_reserve_sec"]), 1.0)
                try:
                    result = await self._ask_with_timeout(question=question, history=turns, mode=mode,
                                                          timeout_sec=first_timeout, extra={})
                except asyncio.TimeoutError:
                    elapsed_sec = time.perf_counter() - start_time
                    remaining_sec = max(budget_sec - elapsed_sec, 1.0)
                    print(f'[info]McpApp.ask=>{mode} 가 {first_timeout:.0f}초를 넘어 simple 로 다시 답함'
                          f' (남은 {remaining_sec:.0f}초)', file=sys.stderr)
                    result = await self._ask_with_timeout(question=question, history=turns, mode="simple",
                                                          timeout_sec=remaining_sec,
                                                          extra={"fallback_from": mode})
                    state = "fallback"
                    fallback = "simple"
        except asyncio.TimeoutError:
            response["status"] = self.make_status(state="timeout",
                                                  error=f'시간 예산 {budget_sec:.0f}초 안에 답하지 못했습니다')
            response["timings_ms"] = {"total": round((time.perf_counter() - start_time) * 1000, 1)}
            return response
        except Exception as e:
            print(f'[error]McpApp.ask=>{type(e).__name__}:{e}', file=sys.stderr)
            response["status"] = self.make_status(state="error", error=f'{type(e).__name__}: {e}')
            return response

        # 3) 근거 ACL 재확인 — 권한 밖 근거가 하나라도 섞였으면 답을 숨긴다 (SC-002 안전장치)
        evidence_rows = result.get("evidence", [])
        chunk_ids:list = []
        for item in evidence_rows:
            chunk_ids.extend(item.get("chunk_ids") or [])
        blocked = await self.blocked_chunks(chunk_ids)

        # 4) 응답 만들기
        response["run_id"] = result.get("run_id", "")
        response["timings_ms"] = {"total": round((time.perf_counter() - start_time) * 1000, 1),
                                  "pipeline": result.get("timings_ms", {}).get("total")}
        # [bong][2026-12-24] 결과에 오류(검색 · 생성 실패)가 있으면 state 도 'error' — 예전에는 오류 글이 있어도 'ok' 였음
        #   => 예산을 넘겨 simple 로 바꾼 뒤 실패해도 'error' (바꾼 사실은 status.fallback 에 남음)
        if result.get("error"):
            state = "error"
        status = self.make_status(state=state, error=result.get("error"))
        status["mode"] = mode                                   # 요청한 경로
        status["route"] = result.get("route")                   # 실제로 간 경로 (auto 가 고른 것)
        status["fallback"] = fallback                           # 예산 넘겨 바꾼 경로 (없으면 null)
        status["degraded"] = list(result.get("degraded") or [])  # 빠진 기능 (rerank · embed …)
        status["version"] = result.get("version")               # 판 필터 기준일 · 출처
        if len(blocked) > 0:
            status["state"] = "acl_blocked"
            status["error"] = f'권한 밖 근거 {len(blocked)}개가 섞여 답을 숨겼습니다'
            status["blocked_chunks"] = blocked
            print(f'[error]McpApp.ask=>권한 밖 근거 차단:{blocked}', file=sys.stderr)
            response["status"] = status
            return response

        response["answer"] = result.get("answer", "")
        response["refused"] = result.get("refused")
        response["citations"] = list(result.get("citations") or [])
        response["evidence"] = self.evidence_to_rows(evidence_rows)
        response["status"] = status
        return response

    #------------------------------------------------------------------
    # Pipeline.ask 를 시간 제한과 함께 부르기
    # -in : question, history, mode, timeout_sec = 30.0
    # -in : extra = 실행 기록 mcp 필드에 더할 값 {"fallback_from": "auto"}
    # -out: result:dict (넘기면 asyncio.TimeoutError)
    #------------------------------------------------------------------
    async def _ask_with_timeout(self, question:str, history:list, mode:str, timeout_sec:float, extra:dict)->dict:
        run_fields = self.run_fields(tool="ask")
        run_fields["mcp"].update(extra)
        ask_call = self.pipeline.ask(question, history=history, groups=list(self.groups), mode=mode,
                                     kind="mcp", run_fields=run_fields)
        return await asyncio.wait_for(ask_call, timeout=timeout_sec)

    #==================================================================
    # 도구 2 — search
    #==================================================================

    #------------------------------------------------------------------
    # 검색만 => Retrieve(벡터 + BM25 → 리랭커) 결과 청크를 돌려줌 (답 생성 없음)
    # -in : query = '연차 이월'
    # -option : top_k = 5 (default=None → [mcp].default_top_k, 상한 [mcp].max_top_k)
    # -out: response:dict = {"results": [{"id","doc_id","title","page","section_id","section_path","score","text"}],
    #                        "status", "run_id"}
    #------------------------------------------------------------------
    async def search(self, query:str, top_k:int|None=None)->dict:
        assert query, f'query is empty'
        response:dict = {"results": [], "run_id": "", "status": self.make_status()}
        if self.start_error:
            response["status"] = self.make_status(state="error", error=f'서버 준비 실패: {self.start_error}')
            return response

        # 1) 개수 정하기 — 1 ~ max_top_k
        if top_k is None or top_k <= 0:
            top_k = int(self.settings["default_top_k"])
        top_k = min(int(top_k), int(self.settings["max_top_k"]))

        # 2) 기록 시작
        start_time = time.perf_counter()
        fields = {"question": query, "query": query, "mode": "search", "route": "search",
                  "user": {"id": "", "groups": list(self.groups)}}
        fields.update(self.run_fields(tool="search"))
        run_id = self.recorder.start_run("mcp", fields)
        response["run_id"] = run_id

        try:
            # 3) 판 필터 기준일 정하고 검색 (ask 와 같은 규칙 — 옛 판은 기본으로 빠짐)
            decision = await self.pipeline._decide_version(question=query)
            token = VERSION_DECISION.set(decision)
            try:
                retrieve_output = await self.pipeline._retrieve(RetrieveInput(queries=[query], groups=list(self.groups),
                                                                              top_k=top_k))
            finally:
                VERSION_DECISION.reset(token)

            # 4) ACL 재확인 — 막힌 청크는 결과에서 뺌
            hit_ids = [hit.chunk_id for hit in retrieve_output.hits]     # 결과 청크 id 만 뽑음
            blocked = await self.blocked_chunks(hit_ids)

            # 5) 결과 행 만들기
            results:list = []
            for hit in retrieve_output.hits:
                if hit.chunk_id in blocked:
                    continue
                text, truncated = clip_text(hit.text, self.settings["max_text_chars"])
                results.append({
                    "id": hit.chunk_id,                          # 청크 id (doc_id:번호)
                    "doc_id": hit.doc_id,
                    "title": hit.doc_title,
                    "page": hit.page_from,
                    "page_to": hit.page_to,
                    "section_id": hit.section_id,
                    "section_path": section_path_text(hit.path),
                    "score": hit.score,                          # 리랭커 점수 (리랭커가 빠지면 검색 점수)
                    "rank": hit.rank,
                    "text": text,
                    "truncated": truncated,
                })
            response["results"] = results

            status = self.make_status(state="ok", error=retrieve_output.error)
            if retrieve_output.status == "error":
                status["state"] = "error"
            status["degraded"] = list(retrieve_output.degraded)
            status["version"] = decision
            if len(blocked) > 0:
                status["blocked_chunks"] = blocked
                print(f'[error]McpApp.search=>권한 밖 청크 뺌:{blocked}', file=sys.stderr)
            response["status"] = status
            self.recorder.end_run(run_id, "ok" if status["state"] == "ok" else "error", {
                "hits": len(results), "blocked": len(blocked), "degraded": status["degraded"],
                "timings_ms": {"retrieve": round((time.perf_counter() - start_time) * 1000, 1)}})
        except Exception as e:
            print(f'[error]McpApp.search=>{type(e).__name__}:{e}', file=sys.stderr)
            response["status"] = self.make_status(state="error", error=f'{type(e).__name__}: {e}')
            self.recorder.end_run(run_id, "error", {"error": str(e)})
        return response

    #==================================================================
    # 도구 3 — get_source
    #==================================================================

    #------------------------------------------------------------------
    # 원문 열기 => 문서 하나의 절 · 쪽 · 전체 글 (문서 ACL 확인 — FR-004)
    # -in : doc_id = 'd_fc2895e9fcee7453'
    # -option : section_id = 2 (절 하나, default=None)
    # -option : page = 3 (그 쪽에 걸친 청크, default=None) — 둘 다 없으면 문서 전체
    # -out: response:dict = {"id","doc_id","title","path","section_id","section_path","page","text","chars","truncated",
    #                        "status": {"state": ok | not_found | forbidden | error, …}, "run_id"}
    #       => 권한 밖이면 state='forbidden', error='권한 없음' (제목 · 글을 싣지 않음)
    #------------------------------------------------------------------
    async def get_source(self, doc_id:str, section_id:str|int|None=None, page:int|None=None)->dict:
        assert doc_id, f'doc_id is empty'
        response:dict = {"id": doc_id, "doc_id": doc_id, "title": "", "path": "", "section_id": None,
                         "section_path": "", "page": page, "text": "", "chars": 0, "truncated": False,
                         "run_id": "", "status": self.make_status()}
        if self.start_error:
            response["status"] = self.make_status(state="error", error=f'서버 준비 실패: {self.start_error}')
            return response

        # 1) section_id 는 글로 와도 숫자로 ('3' → 3)
        section_number:int|None = None
        if section_id is not None and str(section_id).strip() != "":
            try:
                section_number = int(str(section_id).strip())
            except ValueError:
                response["status"] = self.make_status(state="error", error=f'section_id 는 숫자여야 합니다: {section_id}')
                return response
        response["section_id"] = section_number

        # 2) 기록 시작
        fields = {"question": f'get_source {doc_id}', "query": doc_id, "mode": "get_source", "route": "get_source",
                  "user": {"id": "", "groups": list(self.groups)}}
        fields.update(self.run_fields(tool="get_source"))
        fields["mcp"].update({"doc_id": doc_id, "section_id": section_number, "page": page})
        run_id = self.recorder.start_run("mcp", fields)
        response["run_id"] = run_id

        try:
            state, error = await self._fill_source(response=response, doc_id=doc_id, section_number=section_number,
                                                   page=page)
        except Exception as e:
            print(f'[error]McpApp.get_source=>{type(e).__name__}:{e}', file=sys.stderr)
            state, error = "error", f'{type(e).__name__}: {e}'

        response["status"] = self.make_status(state=state, error=error)
        self.recorder.end_run(run_id, "ok" if state == "ok" else "error",
                              {"source_state": state, "chars": response["chars"]})
        return response

    #------------------------------------------------------------------
    # get_source 본 처리 => response 를 채우고 (state, error) 를 돌려줌
    # -in : response = 채울 dict, doc_id, section_number, page
    # -out: (state:str, error:str|None)
    #------------------------------------------------------------------
    async def _fill_source(self, response:dict, doc_id:str, section_number:int|None, page:int|None)->tuple:
        # 1) 문서 찾기
        document, db_name = await self.store.get_document(doc_id)
        if document is None:
            return "not_found", "문서 없음"

        # 2) 문서 ACL 확인 — documents.acl.groups (없으면 청크 acl_groups) 와 서버 그룹이 겹쳐야 함
        doc_groups = list((document.get("acl") or {}).get("groups") or [])
        if len(doc_groups) == 0:
            first_chunks = await self.store.get_chunks(db_name=db_name, doc_id=doc_id)
            if len(first_chunks) > 0:
                acl_by_chunk = await self.store.chunk_acl([first_chunks[0]["_id"]])
                doc_groups = acl_by_chunk.get(first_chunks[0]["_id"], [])
        if not groups_overlap(doc_groups, self.groups):
            print(f'[info]McpApp.get_source=>권한 없음 doc_id:{doc_id} 문서 그룹:{doc_groups} 서버 그룹:{self.groups}',
                  file=sys.stderr)
            return "forbidden", "권한 없음"

        response["title"] = document.get("title", "")
        response["path"] = document.get("path", "")

        # 3) 글 모으기 — 절 > 쪽 > 문서 전체
        pieces:list = []
        #-------------------------------------------------------------------
        if section_number is not None:                       # 절 하나
            sections = await self.store.get_sections(db_name=db_name, doc_id=doc_id, section_id=section_number)
            if len(sections) == 0:
                return "not_found", f'절 없음: section_id={section_number}'
            response["section_path"] = section_path_text(sections[0].get("path"))
            response["page"] = sections[0].get("page_from")
            response["page_to"] = sections[0].get("page_to")
            pieces = [section.get("text", "") for section in sections]      # 절 글만 뽑음
        #-------------------------------------------------------------------
        elif page is not None:                               # 그 쪽에 걸친 청크
            chunks = await self.store.get_chunks(db_name=db_name, doc_id=doc_id, page=page)
            if len(chunks) == 0:
                return "not_found", f'쪽 없음: page={page} (쪽 정보는 PDF 만 있음)'
            response["section_path"] = section_path_text(chunks[0].get("path"))
            pieces = [chunk.get("text", "") for chunk in chunks]            # 청크 글만 뽑음
        #-------------------------------------------------------------------
        else:                                                # 문서 전체 — 절이 있으면 절 순, 없으면 청크 순
            sections = await self.store.get_sections(db_name=db_name, doc_id=doc_id)
            if len(sections) > 0:
                pieces = [section.get("text", "") for section in sections]  # 절 글만 뽑음
            else:
                chunks = await self.store.get_chunks(db_name=db_name, doc_id=doc_id)
                pieces = [chunk.get("text", "") for chunk in chunks]        # 청크 글만 뽑음

        # 4) 합치고 상한까지 자르기
        full_text = "\n\n".join(pieces)
        text, truncated = clip_text(full_text, self.settings["source_max_chars"])
        response["text"] = text
        response["chars"] = len(full_text)
        response["truncated"] = truncated
        return "ok", None


#----------------------------------------------------------------------
# MCP 서버 만들기 (MCPServer, mcp 2.x) => 도구 세 개 등록, 시작 · 끝에 app 부품을 만들고 닫음
# -in : app = McpApp
# -out: server = mcp.server.mcpserver.MCPServer
#----------------------------------------------------------------------
def create_server(app:McpApp):
    # mcp 는 선택 설치라 여기서 가져옴 (없으면 안내)
    try:
        from mcp.server.mcpserver import MCPServer       # pip install mcp==2.3.0
    except ImportError as e:
        raise ImportError('mcp 패키지가 없습니다: uv pip install --python .venv/bin/python "mcp==2.3.0"') from e

    #------------------------------------------------------------------
    # 서버 수명 => 시작 때 부품 만들기, 끝날 때 닫기
    #------------------------------------------------------------------
    @contextlib.asynccontextmanager
    async def lifespan(_server):
        app.start()
        try:
            yield {}
        finally:
            await app.close()

    instructions = ("사내 규정 · 문서를 찾고 답하는 AgenticRAG 서버. 질문에 바로 답이 필요하면 ask, "
                    "근거 청크만 필요하면 search, 근거의 원문(절 · 쪽 · 문서 전체)을 읽으려면 get_source(doc_id, section_id) 를 쓴다. "
                    f'보기 범위 그룹: {app.groups}. status.acl_degraded 에 꺼진 검색 경로가 적힌다.')
    server = MCPServer(name=SERVER_NAME, instructions=instructions, version="1", lifespan=lifespan, log_level="WARNING")

    #------------------------------------------------------------------
    # 도구 ask
    #------------------------------------------------------------------
    @server.tool(name="ask", structured_output=True,
                 description=("사내 문서로 질문에 답한다. 답 · 근거(doc_id, title, page, section_path, text) · status 를 돌려준다. "
                              "history 는 앞 대화 [{\"q\": 질문, \"a\": 답}], mode 는 auto(기본, 알아서 고름) · simple(빠름) · complex(여러 번 검색). "
                              "status.state 가 fallback 이면 시간 예산을 넘겨 simple 로 답한 것."))
    async def ask(question:str, history:list[dict]|None=None, mode:str|None=None)->dict[str, Any]:
        return await app.ask(question=question, history=history, mode=mode)

    #------------------------------------------------------------------
    # 도구 search
    #------------------------------------------------------------------
    @server.tool(name="search", structured_output=True,
                 description=("사내 문서에서 질의와 관련된 청크를 찾는다(벡터 + 키워드 → 리랭커, 답 생성 없음). "
                              "results[] 에 id · doc_id · title · page · section_id · section_path · score · text(앞부분). "
                              "원문 전체는 get_source(doc_id, section_id) 로 연다."))
    async def search(query:str, top_k:int|None=None)->dict[str, Any]:
        return await app.search(query=query, top_k=top_k)

    #------------------------------------------------------------------
    # 도구 get_source
    #------------------------------------------------------------------
    @server.tool(name="get_source", structured_output=True,
                 description=("search · ask 근거의 원문을 연다. section_id 를 주면 그 절, page 를 주면 그 쪽(PDF), 둘 다 없으면 문서 전체(앞부분). "
                              "보기 범위 밖 문서면 status.state='forbidden', error='권한 없음'."))
    async def get_source(doc_id:str, section_id:str|None=None, page:int|None=None)->dict[str, Any]:
        return await app.get_source(doc_id=doc_id, section_id=section_id, page=page)

    return server


#----------------------------------------------------------------------
# mcp 명령 실행 (cli.py 가 부름) => 그룹 정하기 → ACL 범위 적용(strict 면 거부) → stdio 서버
# -in : config = load_config 결과
# -in : cli_groups = '--groups' 값 또는 None
# -option : strict = True 면 [mcp].strict_acl 과 같은 효과 (default=False)
# -option : make_recorder = 기록기 만드는 함수 (config, enabled) → recorder (default=None → 기록 안 함)
# -option : obs_enabled = 기록 남길지 (default=True)
# -out: exit_code:int = 0=정상 종료, 2=strict_acl 로 시작 거부, 1=그 밖의 시작 오류
#----------------------------------------------------------------------
def run_mcp(config:dict, cli_groups:str|None, strict:bool=False, make_recorder=None, obs_enabled:bool=True)->int:
    # 서빙 전 출력은 모두 stderr 로 (stdout 은 MCP 프로토콜 통로)
    with contextlib.redirect_stdout(sys.stderr):
        print('=' * 80)
        # 1) 설정 · 그룹
        settings = mcp_settings(config)
        groups, groups_source = resolve_groups(cli_groups=cli_groups, env_groups=os.environ.get(ENV_GROUPS),
                                               settings=settings)
        strict_acl = bool(settings["strict_acl"]) or strict

        # 2) ACL 범위 적용 — strict 면 시작 거부
        try:
            scoped_config, acl_degraded, switches = apply_acl_scope(config=config, groups=groups, strict=strict_acl)
        except AclScopeError as e:
            print(f'[error]run_mcp=>{e}')
            return 2

        print(f'*MCP 서버:{SERVER_NAME} (stdio) DB:{scoped_config["mongo"]["db"]} 설정:{config.get("_config_path", "")}')
        print(f'*그룹:{groups} (출처 {groups_source}) strict_acl:{strict_acl}')
        if len(acl_degraded) > 0:
            print(f'[warn]그룹 제한이라 ACL 미지원 경로를 끔:{acl_degraded} (설정 {switches}) — 벡터 + BM25 로만 검색')
        print('*1단계 ACL 은 보기 범위 설정이지 보안 경계가 아닙니다 (--groups 는 실행자가 정함)')

        # 3) 기록기 · 앱
        recorder = NOOP_RECORDER
        if make_recorder is not None and obs_enabled:
            recorder = make_recorder(scoped_config, True)
        app = McpApp(config=scoped_config, settings=settings, groups=groups, acl_degraded=acl_degraded,
                     recorder=recorder)
        try:
            server = create_server(app)
        except ImportError as e:
            print(f'[error]run_mcp=>{e}')
            return 1
        print('=' * 80)
        sys.stdout.flush()

    # 4) stdio 서빙 (끝날 때까지) — SDK 가 서빙 중 fd 1 을 stderr 로 돌려 둠
    #   => 다만 Python 의 stdout 버퍼에 남은 글(기록기 end_run 의 요약 줄 등)이 서빙이 끝나 SDK 가 fd 1 을
    #      프로토콜 통로로 되돌린 뒤에 비워지면 클라이언트로 흘러가 JSON-RPC 오류가 난다 (실검증에서 확인)
    #   => 서빙 전 버퍼는 stderr 로 비우고, 서빙 중에는 줄마다 바로 비우고, 끝나면 fd 1 을 stderr 로 묶어 둔다
    flush_stdout_to_stderr()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)     # print 마다 바로 fd 1(서빙 중 = stderr)로
    try:
        asyncio.run(server.run_stdio_async())
    except KeyboardInterrupt:
        pass
    finally:
        os.dup2(sys.stderr.fileno(), 1)                 # 끝난 뒤 fd 1 = stderr (곧 프로세스가 끝나므로 되돌리지 않음)
        sys.stdout.flush()
        with contextlib.redirect_stdout(sys.stderr):
            recorder.close()
    return 0


#----------------------------------------------------------------------
# stdout 버퍼를 stderr 로 비우기 => 서빙 전에 쌓인 글이 프로토콜 통로(fd 1)에 섞이지 않게
# - fd 1 을 잠깐 stderr 로 돌려 비운 뒤 되돌림 (SDK 가 fd 1 을 통로로 쓰므로)
#----------------------------------------------------------------------
def flush_stdout_to_stderr():
    try:
        saved_fd = os.dup(1)                            # 지금 fd 1 (= 프로토콜 통로) 보관
    except OSError:
        sys.stdout.flush()
        return
    try:
        os.dup2(sys.stderr.fileno(), 1)                 # fd 1 → stderr
        sys.stdout.flush()                              # 남은 글은 stderr 로
    finally:
        os.dup2(saved_fd, 1)                            # fd 1 되돌림
        os.close(saved_fd)
