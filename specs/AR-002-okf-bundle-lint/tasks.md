# Tasks: AR-002 OKF 번들 점검기 — WikiBuilder validate 확장 + AgenticRAG 연동

**선행**: OKF-WikiBuilder 0.1.2(작업 목록 `OKF-WikiBuilder/Plan/번들점검_확장_작업목록_20261216.md`의 W01~W12)
**MVP**: WikiBuilder W01~W08 + 아래 Phase 1~3(US1)

## Phase 0: OKF-WikiBuilder (별도 저장소 — 상세는 WikiBuilder 작업 목록)
- [x] W01~W08 규칙 4개·안정 id·suggestion·경고 제한 해제·DLL `okfb_validate_ex` (US1·US3)
- [x] W09~W10 오류장부 읽기·비교·쓰기, CLI `--errorbook` (US2)
- [x] W11~W12 연동설명서·DLL 0.1.2 배포

## Phase 1: Setup (AgenticRAG)
- [x] T001 (설정 절은 선택 — 없으면 코드 기본값이 같음. 설정을 config/ 로 옮기는 중이라 루트 config.toml 은 바꾸지 않음) `config.toml`에 `[okf.lint]` errorbook_dir=".okf-lint", fail_on=["frontmatter","broken_link","no_sources","empty_body"], all_warnings=true — config.toml

## Phase 2: Foundational
- [x] T002 `okfdll.validate_bundle(dir, errorbook, all)` — `okfb_validate_ex` 호출, 옛 DLL이면 `okfb_validate`로 대체하고 `legacy=True` 표시 — packages/arag_okf/arag_okf/okfdll.py

## Phase 3: User Story 1 — 구조 오류 자동 찾기 (P1) 🎯 MVP
- [x] T003 [US1] 시험 먼저: WikiBuilder 결함 시험 번들로 5종 탐지, 깨끗한 번들 0건, `--fail-on` 코드 목록·error·warn·never 종료 코드, DLL 없음 2, CLI(`okfb validate`)와 항목 id 일치(SC-004) — tests/test_okf_lint.py
- [x] T004 [US1] CLI `lint-okf` + run_lint_okf(): 코드별 개수 표, `--json` 통과, 종료 코드 — packages/arag_app/arag_app/cli.py
- [x] T005 [US1] 회사 번들 실측(시간·코드별 건수) 기록 — doc/OKF_번들점검_사용설명서_202612xx.md

## Phase 4: User Story 2 — 회차 비교 (P2)
- [x] T006 [US2] 시험: 두 번 돌려 new/open/closed·first_seen 유지 확인(계산은 WikiBuilder) — tests/test_okf_lint.py
- [x] T007 [US2] 요약 표에 new/open/closed 열 — packages/arag_app/arag_app/cli.py

## Phase 5: User Story 3 — 수정 제안 (P3)
- [x] T008 [US3] 요약 표 아래 suggestion 있는 항목 목록 출력(제안 생성은 WikiBuilder) — packages/arag_app/arag_app/cli.py

## Phase 6: Polish
- [x] T009 설계서 3.3절에 점검 단계 추가(규칙은 WikiBuilder, 연동은 lint-okf) — Plan/AgenticRAG_설계서_20261130.md
- [ ] T010 (보류 — 회사 번들에 고칠 결함 0건이라 번들이 안 바뀜, 모델 서버는 다른 작업이 씀) 고친 번들로 `eval run --set v2`(config.okf3.toml) 재측정(SC-003) — doc/OKF_번들점검_사용설명서_202612xx.md
- [x] T011 [P] 2단계(사실 지지 Jev·모순·규칙 주입) 후속 스펙 초안 메모 — doc/OKF_번들점검_사용설명서_202612xx.md

## 구현 메모 (2026-12-16)
- 2026-12-16 두 저장소 master 에 합침 (AgenticRAG `ar002-okf-lint` · OKF-WikiBuilder `ar002-validate-ext` 0.1.2)
- 설명서 위치는 `doc/` 대신 `report/OKF_번들점검_사용설명서_20261216.md` (T005 · T010 · T011 내용 포함)
- W12 배포: WikiBuilder master 에서 `cargo build --release` 로 `target/release` DLL 0.1.2 갱신함
- 시험: WikiBuilder `cargo test` 전부 통과, AgenticRAG `pytest tests` 188 통과 · 1 건너뜀 (새 DLL 기준), `tests/test_okf_lint.py` 14개
- 회사 번들 실측: 개념 781, 0.14초, 적합, duplicate_title 23 · not_concept 1, 그 밖 0 (status_trust_mismatch 켜도 0)
- obs `okf_lint_jobs` 기록(선택)은 하지 않음
