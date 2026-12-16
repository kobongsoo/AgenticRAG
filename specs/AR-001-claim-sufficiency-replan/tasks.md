# Tasks: AR-001 클레임 단위 충분성 판정과 표적 재검색

**입력**: `spec.md`, `plan.md` · **MVP**: Phase 1~3(US1)만으로 독립 검증 가능

## Phase 1: Setup
- [x] T001 `config.toml` `[agent]`에 `claim_mode = "off"`, `claim_threshold = 0.5`, `max_claims = 6` 추가 — config.toml
- [x] T002 [P] 새 키 기본값·형식 검증 — [2026-12-16] config.py 는 키별 검증이 없어 조립기 `.get(기본값)` + `Reason.__init__` assert(claim_mode · max_claims · claim_threshold)로 대신함

## Phase 2: Foundational
- [x] T003 `Claim` 계약 추가, `ReasonOutput.claims` 선택 필드 추가 — packages/arag_core/arag_core/contracts.py
- [x] T004 [P] 계약 직렬화 시험(기존 계약 호환) — tests/test_claims.py

## Phase 3: User Story 1 — 빠진 항목만 다시 찾기 (P1) 🎯 MVP
- [x] T005 [US1] 시험 먼저: 사실 3개 중 1개 부족 → missing 1개, 모두 충분 → 재검색 없음, off → 기존 동작 — tests/test_claims.py
- [x] T006 [US1] `build_claims(facts, question, max_claims, min_overlap)` 구현(중복 합치기, 질문 겹침 순 자르기) — packages/arag_reason/arag_reason/claims.py
- [x] T007 [US1] `ReasonConfig`에 claim_mode·claim_threshold·max_claims, `_judge_claims()`(yesno_many batch, J6C 문장) — packages/arag_reason/arag_reason/block.py
- [x] T008 [US1] Reason.run 흐름에 클레임 판정 삽입, 부족 클레임 → `reasoning.missing`, sufficient 규칙(FR-004) — packages/arag_reason/arag_reason/block.py
- [x] T009 [US1] Summarize 꺼짐·사실 없음 폴백, Jev 상한 도달 시 미판정 처리 — packages/arag_reason/arag_reason/block.py
- [x] T010 [US1] 조립기에서 config 값을 ReasonConfig로 전달 — packages/arag_app/arag_app/pipeline.py
- [x] T011 [US1] 평가: v2 complex 문항 on/off 비교(AC·라운드·Jev 호출·p90) → doc/클레임판정_202612xx.md

## Phase 4: User Story 2 — 실행 기록 (P2)
- [x] T012 [US2] reason span output에 claims 기록, `obs` 조회 출력에 클레임 표 — packages/arag_reason/arag_reason/block.py, packages/arag_app/arag_app/cli.py
- [x] T013 [P] [US2] span 기록 시험(NoopRecorder 대체 가짜 기록기) — tests/test_claims.py

## Phase 5: User Story 3 — 질문 열거 항목 보강 (P3)
- [x] T014 [US3] 시험 먼저: "A와 B, C" 질문에서 대응 사실 없는 항목이 missing으로 — tests/test_claims.py
- [x] T015 [US3] 열거 항목 규칙 추출 + 사실 대응 검사 — packages/arag_reason/arag_reason/claims.py

## Phase 6: Polish
- [x] T016 설계서 6.6절(Reason)에 클레임 판정 추가 설명 — Plan/AgenticRAG_설계서_20261130.md
- [x] T017 [P] README 설정 표에 새 키 — README.md

## 의존 관계
T001·T002 → T003 → T005~T010 → T011(측정) → US2·US3 병렬 가능 → Polish

## [2026-12-16] 구현 메모 (스펙과 다르게 한 곳)
- 클레임 판정을 J7 **앞**이 아니라 **뒤**에 둠 — J7 은 LLM 이 말한 missing 만 거르고, 클레임은 J6C · J7 로 따로 판정했으니 다시 거르지 않음 (Jev 호출 중복 방지).
- 질문 항목 클레임은 바로 missing 으로 넣지 않고 **J7 로 한 번 확인**함 — 규칙 추출이 틀려도 헛 재검색이 안 되게.
- '없음' 사실("…근거에 명시되어 있지 않음")은 클레임 · 항목 대응에서 뺌 (실측: 긴 문장이 재검색 질의가 됨).
- `ReasonOutput` 은 contracts.py 가 아니라 `arag_reason/block.py` 에 있어 거기에 `claims` · `claim_note` 를 더함. `Claim` 계약만 contracts.py.
- obs 조회 명령에는 클레임 표가 없음(조회 명령 자체가 없음) → `ask` 출력 · 결과 dict · reason span 에 남김.
- 사용설명서 `report/클레임판정_사용설명서_20261216.md`, 평가 `report/클레임판정_평가보고서_20261216.md`.
