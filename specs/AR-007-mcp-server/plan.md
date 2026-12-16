# Implementation Plan: AR-007 MCP 서버

- **Spec**: `specs/AR-007-mcp-server/spec.md` · **기준 커밋**: `49b25c0`

## Summary
`arag_app`에 `mcp_server.py`를 추가한다. 공식 Python MCP SDK(FastMCP)로 stdio 서버를 만들고, 시작 시 `Pipeline.from_config(config, recorder)`를 한 번 만들어 재사용한다. 도구는 `Pipeline.ask`, Retrieve+Rerank 단계, MongoDB 문서·절 조회를 감싼다.

## Technical Context
- **Language/Version**: Python 3.11+
- **Primary Dependencies**: `mcp` (Python SDK, FastMCP), 기존 Pipeline·MongoIndexStore
- **Storage**: 변경 없음
- **Testing**: pytest — FastMCP의 in-memory 클라이언트로 도구 호출, 가짜 Pipeline 주입
- **Constraints**: stdio 서버는 stdout을 프로토콜에 쓰므로 모든 로그는 stderr로

## Constitution Check
- [x] 설정: `[mcp]`(groups 기본값, default_mode, time_budget_sec, max_top_k, max_text_chars, strict_acl)
- [x] 블록 분리: 앱 계층(arag_app)에만 추가, 블록 수정 없음
- [x] obs: run kind="mcp"
- [x] 보안: ACL은 기존 retrieve 경로 재사용, get_source도 documents.acl_groups 검사, ACL 미지원 경로(OKF·그래프)는 그룹 제한 시 끔

## Project Structure
```
packages/arag_app/arag_app/mcp_server.py   # (신규) FastMCP 서버, 도구 3개, ACL 검사
packages/arag_app/arag_app/cli.py          # `mcp` 하위 명령
packages/arag_app/pyproject.toml           # mcp 선택 의존성(extras: mcp)
config/config.toml                         # [mcp]
config/config.acl_test.toml                # (신규) 권한 시험용 — [index.acl] 일부 폴더를 특정 그룹으로, --db agentic_rag_acl_test
doc/MCP_사용설명서_202612xx.md               # Claude Desktop·Code 등록 예시
tests/test_mcp_server.py                   # (신규)
```

## Phase 0: Research
- **결정 1**: stdio 먼저. **근거**: 인증·네트워크 노출 없이 로컬 검증 가능. **대안**: streamable HTTP → 인증 설계 필요(2단계).
- **결정 2**: 도구 이름·인자는 mpower_rag spec 024(search-and-raw-fetch)의 의미에 맞춘다(search / 원문 가져오기). 사내 클라이언트 프롬프트 재사용 가능.
- **결정 3**: `ask` 기본 mode=simple(필요 시 Jev 라우팅이 complex로 올림), 시간 예산 초과 시 현재까지 근거로 답.
- **결정 4 (2차)**: ACL 미지원 경로는 **그룹이 제한될 때만 끄고 벡터+BM25로 계속 검색**한다(기본). **근거**: 벡터·BM25 결과는 청크 = 문서 하나라 `acl_groups`로 정확히 걸러진다. OKF 개념 페이지·그래프 관계는 여러 문서를 합친 결과라 문서 단위로 거를 수 없다(예: "연차" 개념 = 전체 공개 취업규칙 + 임원 전용 규정). **대안**: ① 시작 거부 — 안전하지만 설정을 바꿔야만 쓸 수 있어 `strict_acl` 선택지로만 둠. ③ 결과 사후 거르기 — 개념·관계별 출처 기록이 OKF-WikiBuilder·kgbuild에 필요해 2단계.
- **결정 5 (2차)**: 경로 끄기는 Pipeline을 만들기 전에 설정 사본을 고쳐서 한다(`retrieve.okf.enabled=false`, `graph.enabled=false`, OKF 탐색 모드 → 하이브리드). 질문마다 바꾸지 않으므로 한 서버 = 한 그룹 범위다. 그룹이 `["all"]`이면 설정을 건드리지 않는다.

## Phase 1: Design
- **ACL 경로 판정**: `acl_unsafe_paths(config) -> list[str]` — `[retrieve.okf].enabled`, `[graph].enabled`, OKF 탐색 검색 사용 여부를 보고 `["okf", "graph"]` 등을 돌려줌. 그룹 제한 시 이 목록을 끄고 `status.acl_degraded`에 싣는다.
- **도구 계약**
  - `ask(question:str, history:list[dict]|None=None, mode:"auto"|"simple"="auto") -> {answer, evidence[], status, run_id}`
  - `search(query:str, top_k:int=5) -> {hits:[{doc_id,title,page,section_path,score,text}]}`
  - `get_source(doc_id:str, section_id:str|None=None, page:int|None=None) -> {title, text, page, section_path}`
- **등록 예시(Claude Code)**: `claude mcp add agentic-rag -- /path/.venv/bin/python -m arag_app mcp --groups 인사팀`
- **quickstart**: 서버 실행 → `npx @modelcontextprotocol/inspector`로 도구 목록·호출 확인 → Claude Code에서 질문

## Complexity Tracking
해당 없음.

## 위험과 대책
- 긴 complex 경로가 클라이언트 시간 제한 초과 → time_budget_sec(기본 45초) + 진행 알림(MCP progress) 지원 여부 확인.
- 근거 원문이 너무 길어 클라이언트 컨텍스트 낭비 → text 앞부분 N자 제한(`[mcp].max_text_chars`).
- OKF·그래프로 권한 밖 내용 노출 → 그룹 제한 시 경로 끄기(결정 4), strict_acl 선택, 시험(SC-002)은 OKF·그래프 켠 설정으로도 실행.
- `--groups`를 실행자가 정하므로 1단계는 보안 경계가 아님 → 사용설명서에 명시, 공유 PC·원격 노출 금지(stdio만).
- 새로 생기는 검색 경로가 ACL 판정에서 빠질 위험 → `acl_unsafe_paths`에 "ACL을 지원한다고 표시된 경로만 허용"하는 허용 목록 방식으로 구현(모르는 경로는 끔).
