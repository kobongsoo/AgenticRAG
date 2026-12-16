# Tasks: AR-007 MCP 서버

**MVP**: Phase 1~3(US1)

## Phase 1: Setup
- [x] T001 `mcp` 선택 의존성 추가 — packages/arag_app/pyproject.toml
- [x] T002 [P] `[mcp]` 설정(groups, default_mode, time_budget_sec, max_top_k, max_text_chars, strict_acl=false) — config/config.toml
- [x] T002a [P] 권한 시험용 설정·색인: 일부 폴더를 특정 그룹(예: 인사팀·임원)으로 묶은 `[index.acl]`, 시험 DB `agentic_rag_acl_test`, ACL 시험 10문항(권한 밖 문서에만 답이 있는 질문 포함) — config/config.acl_test.toml, eval/acl_questions.jsonl

## Phase 2: Foundational
- [x] T003 시험 먼저: in-memory MCP 클라이언트로 도구 목록 3개 확인 — tests/test_mcp_server.py
- [x] T004 서버 골격, Pipeline 1회 생성·종료 시 aclose, stderr 로깅 — packages/arag_app/arag_app/mcp_server.py
- [x] T004a 시험 먼저 + 구현: `acl_unsafe_paths()` 허용 목록 판정, 그룹 제한 시 OKF·그래프 끄기(설정 사본), `status.acl_degraded`, `strict_acl` 시작 거부, 그룹 all 이면 설정 그대로 — packages/arag_app/arag_app/mcp_server.py, tests/test_mcp_server.py

## Phase 3: User Story 1 — ask (P1) 🎯 MVP
- [x] T005 [US1] 시험 먼저: 가짜 Pipeline으로 ask 결과·근거 구조, ACL 그룹 전달 — tests/test_mcp_server.py
- [x] T006 [US1] `ask` 도구 구현(history, mode, time_budget) — packages/arag_app/arag_app/mcp_server.py
- [x] T007 [US1] CLI `mcp` 하위 명령(--groups) — packages/arag_app/arag_app/cli.py
- [x] T008 [US1] ACL 시험 10문항(권한 밖 문서 노출 0): 기본 설정 + OKF·그래프 켠 설정 두 가지로(SC-002·SC-002a) — tests/test_mcp_server.py

## Phase 4: User Story 2 — search·get_source (P2)
- [x] T009 [US2] 시험 먼저: top_k 제한, 권한 밖 get_source 오류 — tests/test_mcp_server.py
- [x] T010 [US2] `search`(Retrieve+Rerank), `get_source`(documents·sections 조회 + groups 검사) — packages/arag_app/arag_app/mcp_server.py

## Phase 5: User Story 3 — obs (P3)
- [x] T011 [US3] run kind="mcp", tool 필드 기록 — packages/arag_app/arag_app/mcp_server.py

## Phase 6: Polish
- [x] T012 사용설명서(Claude Desktop·Code 등록, 예시 질문, **1단계 `--groups`는 보기 범위 설정이지 보안이 아님**, 그룹 제한 시 OKF·그래프가 꺼진다는 점) — report/MCP서버_사용설명서_20261216.md (+ 평가 report/MCP서버_평가보고서_20261216.md)
- [x] T013 [P] 설계서 8장 외부 인터페이스에 MCP 추가 — Plan/AgenticRAG_설계서_20261130.md

## 진행 기록
- 2026-12-16 T001~T013 끝. mcp==2.3.0(2.x MCPServer). pytest 253 통과(새 tests/test_mcp_server.py 22).
  실검증: ACL 10문항 × 4범위 노출 0 · strict 거부(exit 2) · acl_degraded 표시 100% · CLI 비교 5/5 같음 · 도구 부담 ≤ 35ms.
  계획과 다른 점: search 응답 키 hits → results(mpower spec 024 맞춤), 설명서 위치 doc/ → report/, 검증 도구 tools/mcp/mcp_check.py 추가.
