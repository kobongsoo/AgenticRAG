# Feature Specification: 운영 웹 콘솔 1단계 — 실행 추적(run · span) 읽기 뷰어

- **Feature ID**: AR-006 · **폴더**: `specs/AR-006-obs-run-viewer/`
- **작성일**: 2026-12-18 · **상태**: Draft
- **기준 커밋**: `20cba2d` (AgenticRAG, 맥북 로컬)
- **입력(백로그 요약)**: 질문별 실행 흐름(run/span), 단계별 중간값, 검색 근거를 보는 웹 화면을 만든다. 이어서 청크 · OKF 개념을 사람이 검토 · 수정할 수 있게 한다. (비교 제품 RAGFlow · Dify · LightRAG 모두 웹 UI 보유, AgenticRAG 만 API · CLI)
- **검토 의견 반영(12-18)**: 조건부 권장. 백로그는 "arag_app HTTP API 위에"라고 했지만 **packages/ 안에 HTTP 서버가 없다**(바깥 접점은 CLI 와 stdio MCP 뿐, AR-007). 그래서 이번 범위를 **로컬 전용 읽기 뷰어**로 줄인다. 청크 · OKF 검토 · 수정(백로그 2단계)은 인증 · ACL 방식과 moaiplatform UI 재사용 여부를 정한 뒤 별도 기능으로 한다.

## User Scenarios & Testing

### User Story 1 — 최근 질문 목록과 한 질문의 단계 흐름 보기 (Priority: P1)

연구원이 `arag_app console` 을 띄우고 브라우저에서 최근 질문 목록을 본 뒤, 하나를 누르면 단계(Query → Retrieve → Rerank → Analyze → Generate → Verify …)별 소요 시간과 상태가 시간 막대로 나온다.

**Why this priority**: 시연 · 오답 분석 때 지금은 CLI 출력과 MongoDB `agentic_rag_obs.runs/spans` 를 직접 조회해야 한다. 이 화면 하나로 가장 큰 불편이 풀린다.

**Independent Test**: 시험 obs DB 에 run 2건 · span 10건을 넣고 콘솔을 띄우면, 목록 2줄과 run 상세의 단계 막대 10개가 보인다.

**Acceptance Scenarios**:
1. **Given** obs DB 에 오늘 run 50건, **When** `http://127.0.0.1:8090/` 를 열면, **Then** 시각 · 질문(level 이 허락할 때) · 경로(route) · 상태 · 총 시간 · 사용자 id 가 최신순으로 나오고 경로 · 상태 · 느린 순으로 거를 수 있다.
2. **Given** run 하나, **When** 누르면, **Then** span 이 시작 시각 순 시간 막대(단계 · 이름 · duration_ms · 상태)로 나오고 막대를 누르면 그 span 필드(JSON)가 펼쳐진다.
3. **Given** `[obs].level = "off"` 로 기록된 run(span 없음), **When** 열면, **Then** "단계 기록 없음(level=off)" 을 보여 준다.

### User Story 2 — 검색 근거와 답 보기 (Priority: P2)

run 상세에서 최종 답, 근거 청크(문서 · 쪽 · 점수 · 글 앞부분), Verify 결과(문장별 판정)를 본다.

**Why this priority**: "왜 이 답이 나왔나"는 근거를 봐야 알 수 있다. 다만 원문이 담기는 범위는 obs level 에 달려 있어 US1 다음.

**Independent Test**: level=full 로 기록된 시험 run 에서 근거 3개 · 답 · Verify 표가 보이고, level=summary run 에서는 "원문 미기록" 표시만 나온다.

**Acceptance Scenarios**:
1. **Given** level=full run, **When** 상세의 "근거" 탭, **Then** 근거 순위 · doc · page · score · 글 앞 300자가 표로 나온다.
2. **Given** level=summary run, **When** 같은 탭, **Then** 개수 · doc id 만 보이고 원문은 "기록 안 됨"으로 표시된다.

### User Story 3 — 단계 지표 요약 (Priority: P3)

기간을 고르면 단계별 p50 · p95 시간과 실패 수를 표로 본다(`stage_metrics`).

**Why this priority**: 운영 추세용이라 시연 · 분석보다 덜 급하다.

**Independent Test**: 시험 지표 100건으로 p50 · p95 가 numpy 계산과 같다.

### Edge Cases

- obs DB 연결 실패 → 화면에 오류 한 줄, 서버는 살아 있음.
- run 이 수십만 건 → 목록은 페이지 단위(기본 50), 인덱스(`created_at`, `route+status`) 를 쓰는 쿼리만.
- span_payloads(프롬프트 · thinking, 14일 보존)가 만료 → "만료됨" 표시.
- 원문에 HTML 이 들어 있음 → 모두 글자로 표시(삽입 금지).
- 다른 컴퓨터에서 접속 시도 → 기본 127.0.0.1 바인딩이라 불가. 0.0.0.0 은 설정으로만, 시작 때 경고.

## Functional Requirements

- **FR-001**: 시스템은 obs DB 의 run 을 최신순 페이지 목록으로 보여 주고 경로 · 상태 · 사용자 · 기간 · 최소 시간으로 거를 수 있어야 한다.
- **FR-002**: 시스템은 run 하나의 span 을 시간 순 막대로 보여 주고 span 필드를 펼쳐 볼 수 있어야 한다.
- **FR-003**: 시스템은 obs level 이 허락한 범위의 질문 · 답 · 근거 · Verify 만 보여 줘야 하며, 기록되지 않은 원문을 다른 곳(색인 DB)에서 끌어오지 않아야 한다.
- **FR-004**: 시스템은 읽기 전용이어야 한다(obs · 색인 DB 에 쓰지 않음).
- **FR-005**: 시스템은 기본으로 로컬 주소에만 열려야 하고, 바깥 주소로 열 때는 설정과 시작 경고가 필요해야 한다.
- **FR-006**: 시스템은 선택 설치 없이도 기존 CLI · MCP 가 지금처럼 동작해야 한다.
- **FR-007**: 시스템은 단계별 p50 · p95 · 실패 수를 기간별로 보여 줘야 한다(US3).

## Key Entities

- **run**: run_id · kind(ask/eval/mcp) · created_at · route · status · timings_ms · user · conv_id · turn · (level 에 따라) question · answer.
- **span**: run_id · stage · name · started_at · duration_ms · status · 필드들.
- **span_payload**: run_id · span id · prompt · response · thinking (level=full, 14일).
- **stage_metric**: 시계열 지표.

## Success Criteria

- **SC-001**: 시연에서 질문 1건의 단계 흐름 · 근거를 **MongoDB 조회 없이** 화면 두 번 클릭 안에 볼 수 있다.
- **SC-002**: run 목록 첫 화면 응답이 obs run 10만 건 규모에서 1초 안(로컬).
- **SC-003**: 콘솔이 obs · 색인 DB 에 쓰는 작업 0건(시험으로 확인).
- **SC-004**: 선택 설치를 안 한 환경에서 기존 시험(`pytest tests/`) 결과 변화 없음.

## Assumptions

- 사용자는 연구원 · 운영자 본인(로컬). 인증은 1단계 범위 밖.
- obs 스키마(`packages/arag_adapters/arag_adapters/obs.py` 의 runs · spans · stage_metrics · span_payloads)는 바뀌지 않는다.
- 화면은 빌드 단계 없는 정적 HTML + 순수 JS(저장소에 프런트엔드 빌드 체계가 없음).

## 불명확한 점

- [NEEDS CLARIFICATION: 2단계(청크 · OKF 검토 · 수정)에서 moaiplatform UI 를 재사용할 계획이 있나요? 있다면 1단계 화면 기술(정적 HTML)을 그쪽에 맞출지 정해야 합니다.]
- [NEEDS CLARIFICATION: 시연 때 다른 PC(고객 회의실)에서 이 화면을 열어야 하나요? 그렇다면 1단계에도 최소 인증(토큰)이 필요합니다.]
