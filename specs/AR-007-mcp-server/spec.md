# Feature Specification: MCP 서버로 질의·검색·원문 조회 노출(ACL 유지)

- **Feature ID**: AR-007 · **폴더**: `specs/AR-007-mcp-server/`
- **작성일**: 2026-12-16 · **상태**: Draft
- **기준 커밋**: AgenticRAG `49b25c0`
- **입력**: 백로그 AR-007(근거: RAGFlow MCP 도구)
- **검토 반영**: AgenticRAG에는 아직 HTTP 서버가 없다(CLI만, jev_server는 별도). 1단계는 **stdio MCP 서버로 `Pipeline.ask`·검색·원문 조회를 감싸는 것**(약 3MD)이다. 원격용 streamable HTTP·OAuth는 2단계로 미룬다. 도구 이름·응답 형식은 사내 mpower_rag의 MCP 규격(spec 024: 검색·원문 가져오기)과 맞춰 일관성을 확보한다.
- **검토 반영(2026-12-16, 2차)**
  1. **ACL을 지키지 못하는 검색 경로가 있다.** 벡터·BM25는 MongoDB에서 `acl_groups`로 거른다(`arag_adapters/mongo_search.py`). OKF 탐색 검색(`arag_okf/nav_search.py`)은 groups를 쓰지 않고, OKF 세 갈래(`[retrieve.okf]`)·그래프(`[graph]`)는 여러 문서를 합쳐 만든 결과라 문서 단위 권한이 없다(OKF 색인 `dataset/_okf_stage` = `["all"]`). CLI 혼자 쓸 때는 문제가 없지만 MCP로 열면 권한 밖 내용이 나올 수 있다.
     - **기본(권장)**: 서버 그룹이 `["all"]`이면 지금 설정 그대로 쓴다. 그룹을 좁히면 **ACL 미지원 경로(OKF 탐색·OKF 세 갈래·그래프)만 끄고 벡터+BM25로 검색**하며, 응답 status에 `acl_degraded: ["okf", "graph"]`를 적는다.
     - **선택**: `[mcp].strict_acl = true`면 그룹 제한 + ACL 미지원 경로 설정일 때 서버가 시작을 거부한다.
     - **2단계**: OKF 개념·그래프 관계마다 출처 문서를 기록하고, 출처 중 하나라도 권한 밖이면 빼는 거르기를 넣어 OKF·그래프도 쓴다(OKF-WikiBuilder·kgbuild 수정 필요).
  2. **권한 시험 데이터가 없다.** `config/config.toml`의 `[index.acl]` 규칙이 모두 `["all"]`이라 SC-002를 잴 수 없다. 시험용 설정 `config/config.acl_test.toml`과 별도 DB(`agentic_rag_acl_test`)에 일부 폴더를 특정 그룹으로 묶어 색인한다.
  3. **1단계 ACL의 성격**: `--groups`는 서버를 실행하는 사람이 직접 정한다. 따라서 1단계 ACL은 **보안 경계가 아니라 '보기 범위 설정'**이다(누구나 `--groups all`로 띄울 수 있다). 실제 권한 통제는 2단계(HTTP + 토큰 → 그룹 매핑)에서 생긴다.

## User Scenarios & Testing

### User Story 1 — Claude Desktop·Claude Code에서 사내 문서에 질문 (Priority: P1)
개발자가 MCP 클라이언트 설정에 AgenticRAG 서버를 등록하면, 클라이언트에서 `ask` 도구로 질문하고 근거(문서·쪽·절)가 붙은 답을 받는다.

**Why this priority**: 웹 UI 없이도 에이전트 생태계에서 바로 시연·활용할 수 있는 가장 싼 경로다.

**Independent Test**: `mcp` 공식 inspector 또는 Claude Code에서 `ask`를 호출해 CLI `ask`와 같은 답·근거가 나오는지 비교한다.

**Acceptance Scenarios**:
1. **Given** 서버가 groups=["인사팀"]으로 실행되고, **When** `ask("연차 이월 규정은?")`를 호출하면, **Then** 답과 근거 목록(doc_id, title, page, section_path)이 반환된다.
2. **Given** 같은 서버에서, **When** 인사팀 권한 밖 문서에만 답이 있는 질문을 하면, **Then** 그 문서는 근거로 쓰이지 않고 "찾을 수 없습니다"가 반환된다.

### User Story 2 — 검색만 하거나 원문을 직접 열기 (Priority: P2)
에이전트가 `search`로 관련 청크 목록을 받고, `get_source`로 특정 문서의 절·쪽 원문을 가져와 스스로 추론한다.

**Why this priority**: 외부 에이전트가 자체 추론을 하는 경우 생성 단계 없이 근거만 필요하다.

**Acceptance Scenarios**:
1. **Given** `search(query, top_k=5)`, **When** 호출하면, **Then** 리랭크된 청크 5개(텍스트 앞부분, 점수, 출처)가 반환된다.
2. **Given** `get_source(doc_id, section_id)`, **When** 권한 밖 문서면, **Then** 오류 "권한 없음"을 반환한다.

### User Story 3 — 실행 기록 연결 (Priority: P3)
MCP로 들어온 질문도 obs에 `kind="mcp"` run으로 남아 CLI 질문과 같은 방식으로 조회된다.

### Edge Cases
- MCP 클라이언트 시간 제한(보통 60초)보다 complex 경로가 길 수 있음 → `ask`에 `mode` 인자(simple 기본)와 서버측 `time_budget` 적용.
- 멀티턴: 1단계는 `history` 인자(이전 질문·답 목록)를 받아 `Pipeline.ask(history=…)`에 넘긴다.
- 서버 시작 시 MongoDB·Jev·LLM이 안 닿으면 도구 호출 때 명확한 오류(degraded 표시)를 반환한다.
- 그룹 제한 + `[retrieve.okf].enabled = true` 또는 `[graph].enabled = true` 설정: 기본은 그 경로만 끄고 시작 로그(stderr)와 응답 status에 알린다. `strict_acl = true`면 시작을 거부하고 어느 설정을 끄라는지 알린다.
- OKF 탐색 모드처럼 **검색 자체가 OKF에만 의존하는 설정**: 그룹이 제한되면 벡터+BM25 검색으로 바꾼다(검색 결과가 비지 않게).
- 그룹 `["all"]`이면 끄는 경로가 없다(CLI와 같은 결과 — SC-001).

## Requirements

### Functional Requirements
- **FR-001**: 시스템은 stdio 전송의 MCP 서버를 제공해야 한다(`python -m arag_app mcp`).
- **FR-002**: 시스템은 도구 `ask(question, history?, mode?)`, `search(query, top_k?)`, `get_source(doc_id, section_id?, page?)`를 제공해야 한다.
- **FR-003**: 시스템은 서버 실행 인자·환경변수(`ARAG_MCP_GROUPS`)로 받은 ACL 그룹을 모든 도구 호출에 적용해야 한다(기존 `RetrieveInput.groups` 경로).
- **FR-004**: 시스템은 `get_source`에서도 문서 ACL을 검사해야 한다.
- **FR-004a**: 시스템은 서버 그룹이 `["all"]`이 아니면 ACL을 지키지 못하는 검색 경로(OKF 탐색, `[retrieve.okf]` 세 갈래, `[graph]` 확장)를 끄고 벡터+BM25로 검색해야 하며, 끈 경로를 응답 `status.acl_degraded`와 시작 로그에 남겨야 한다.
- **FR-004b**: 시스템은 `[mcp].strict_acl = true`이고 FR-004a에 해당하는 설정이면 서버 시작을 거부해야 한다.
- **FR-005**: 시스템은 도구 응답에 근거 출처(doc_id, title, page, section_path)를 구조화해 넣어야 한다.
- **FR-006**: 시스템은 MCP 호출을 obs run(`kind="mcp"`, tool 이름 포함)으로 기록해야 한다.

### Key Entities
- **McpToolResult**: answer?, evidence[{doc_id, title, page, section_path, text}], status{state, acl_degraded[]}, run_id

### Success Criteria
- **SC-001**: 같은 질문에 대해 MCP `ask`와 CLI `ask`의 답·근거가 일치(결정성 설정 동일 시)한다.
- **SC-002**: 권한 밖 문서가 MCP 응답에 노출되는 경우 0건(ACL 시험 10문항, `config/config.acl_test.toml` + 시험 DB). OKF·그래프를 켠 설정으로 그룹을 제한해 띄워도 0건(FR-004a).
- **SC-002a**: 그룹 제한 시 끈 경로가 `status.acl_degraded`에 100% 표시되고, `strict_acl = true`에서는 시작이 거부된다.
- **SC-003**: simple 질문 MCP 응답 시간이 CLI 대비 +0.5초 이내다.

## Assumptions
- 1단계는 로컬 단일 사용자(실행자 = 권한 주체) 시나리오다. `--groups`는 보기 범위 설정이지 보안 경계가 아니다. 다중 사용자 인증은 2단계(HTTP + 토큰→그룹 매핑)에서 다룬다.
- 그룹 제한 시 OKF·그래프가 꺼지므로 답 품질은 기준 설정 수준이다(OKF 혼합 최고 0.862 → 기준 0.842, 2026-12-11 평가). 2단계 출처별 거르기로 되찾는다.

[NEEDS CLARIFICATION: 2단계 인증은 사내 SSO(엠파워) 토큰을 쓸까요, 자체 API 토큰 발급을 쓸까요?]
