# Tasks: AR-006 운영 웹 콘솔 1단계 — 실행 추적 읽기 뷰어

- 기준 커밋: `20cba2d` · 입력: `spec.md`, `plan.md`
- 형식: `- [ ] T번호 [P] [US#] 설명 — 파일 경로` ([P] = 다른 파일이라 병렬 가능). 테스트를 구현보다 먼저 쓰고 실패를 확인한다.
- **MVP 범위**: Phase 1~3 (US1 목록 · 단계 흐름) — 시험 obs DB 만으로 독립 검증.

## Phase 1 — Setup

- [x] T001 [P] 선택 설치 `console = ["fastapi==<고정>", "uvicorn==<고정>"]` (2주 이상 지난 판) — packages/arag_app/pyproject.toml
- [x] T002 [P] `[console]` host="127.0.0.1" · port=8090 · page_size=50 · allow_remote=false · mongo_uri="" (비면 [obs].uri → [mongo].uri) — config/config.toml

## Phase 2 — Foundational

- [x] T003 시험 fixture: 시험 obs DB 에 run 2건(level summary · full) · span 10건 · payload 2건 · stage_metrics 100건 넣고 지우기 — tests/conftest.py (또는 tests/fixtures_obs.py)
- [x] T004 [P] 쿼리 시험 먼저: 목록 정렬 · 필터 · 페이지, run 상세 span 순서, payload 만료, 쓰기 명령 0건 — tests/test_obs_query.py
- [x] T005 `obs_query.py` 구현 (find · aggregate 만, 인덱스 맞는 정렬) — packages/arag_adapters/arag_adapters/obs_query.py

## Phase 3 — US1 목록 · 단계 흐름 (P1) 🎯 MVP

- [x] T006 [US1] API 시험 먼저: `GET /api/runs`, `GET /api/runs/{id}`, 없는 id 404, 쓰기 메서드 405 — tests/test_console_api.py
- [x] T007 [US1] `create_app(config)` · 라우트 구현 — packages/arag_app/arag_app/console/server.py
- [x] T008 [US1] 목록 · 상세(단계 시간 막대 · span 펼침) 화면, 모든 값 textContent — packages/arag_app/arag_app/console/static/index.html, console.js
- [x] T009 [US1] `arag_app console --host --port` 명령, allow_remote=false 인데 0.0.0.0 이면 거부, true 면 경고 — packages/arag_app/arag_app/cli.py
- [x] T010 [US1] level=off run 은 "단계 기록 없음" 표시 — console.js

## Phase 4 — US2 답 · 근거 · Verify (P2)

- [x] T011 [US2] 시험 먼저: summary run 은 원문 필드 없음, full run 은 근거 · Verify 필드 — tests/test_console_api.py
- [x] T012 [US2] `GET /api/runs/{id}/payloads` · 상세 탭(답 / 근거 / Verify / 원문) — server.py, console.js
- [x] T013 [US2] 근거 표(순위 · doc · page · score · 앞 300자), 기록 안 된 원문은 "기록 안 됨" — console.js

## Phase 5 — US3 단계 지표 (P3)

- [x] T014 [US3] 시험 먼저: p50 · p95 가 numpy 계산과 같음 — tests/test_obs_query.py
- [x] T015 [US3] `stage_summary()` · `GET /api/stages` · 지표 탭 — obs_query.py, server.py, console.js

## Phase 6 — Polish

- [x] T016 [P] 사용설명서(설치 · 띄우기 · 화면 · 원문 범위 · 원격 공개 주의) — report/운영콘솔_사용설명서_20261218.md
- [x] T017 [P] README 추가 기능 현황 표에 AR-006(1단계) 줄 — README.md
- [x] T018 선택 설치 없는 환경에서 `pytest tests/` 회귀 없음(SC-004), 10만 run 시험 DB 로 목록 응답 시간 측정(SC-002) — tests/
- [x] T019 2단계(청크 · OKF 검토 · 수정) 요구 정리 메모 — clarification 답 반영 — specs/AR-006-obs-run-viewer/notes.md

## 의존 관계

- T003 → T004 → T005 → T006 → T007 → T008 · T009 · T010.
- US2 · US3 는 US1 의 server.py 뼈대 이후, 서로 독립(병렬 가능).
- T001 · T002 는 언제든 병렬.
