# Tasks: AR-004 규정 판별 '개정 요지'와 상충 근거의 판 시점 안내

- **Feature ID**: AR-004 · **입력**: `specs/AR-004-revision-summary/spec.md`, `plan.md`
- **작성일**: 2026-12-17 · **기준 커밋**: AgenticRAG `c3b806c`
- **형식**: `- [ ] T번호 [P] [US] 설명 — 파일 경로` ([P] = 다른 파일이라 병렬 가능)
- **MVP**: Phase 1~3(US1)만으로 독립 검증 가능 — LLM 호출 없이 판 간 상충에 시행일·판 상태 안내

## Phase 1: Setup

- [x] T001 `[versions]` 절 추가(conflict_note · summary_in_conflict · summary_evidence=false · conflict_policy · summary_llm · summary_max_articles), [bong][날짜] AR-004 주석 — config/config.toml — **[2026-12-17] config/config.toml 에 [versions] conflict_note · conflict_policy 만 (summary_* 키는 US2 · US3 때)**
- [x] T002 [P] 설정 읽기 기본값(절이 없으면 conflict_note=false 와 같게 동작) — packages/arag_app/arag_app/config.py — **[2026-12-17] config.py 대신 pipeline.from_config 의 AR-004 블록에서 읽음 (절 없으면 conflict_note=false)**
- [x] T003 [P] 판 묶음 규정 2쌍 이상으로 시험 고정 데이터(가짜 판 메타 · 근거 · fact · Conflict) 만들기 — tests/fixtures/version_conflict_case.json

## Phase 2: Foundational (모든 스토리의 선행)

- [x] T004 `Conflict.version_note: str = ""` 선택 필드 추가(schema arag.conflict/0 유지) — packages/arag_core/arag_core/contracts.py
- [x] T005 [P] 계약 직렬화 회귀 시험(필드 없는 옛 obs 기록도 읽힘) — tests/test_blocks.py — **[2026-12-17] tests/test_version_conflict_note.py 에 넣음 (test_blocks.py 는 사용자 수정 중이라 안 건드림)**
- [x] T006 `previous_version_map(meta_by_doc)`(superseded_by 역방향 → 앞 판 id) 추가, `__all__` 갱신 — packages/arag_extract/arag_extract/versions.py — **[2026-12-18] 지운 문서 · 묶음이 바뀐 옛 superseded_by 값도 거름**
- [x] T007 [P] previous_version_map 단위 시험(2판·3판 사슬, unknown 판 제외) — tests/test_version_filter.py

**Checkpoint**: 기존 `pytest tests/` 전부 통과, 동작 변화 없음

## Phase 3: User Story 1 — 판끼리 상충할 때 시점으로 설명하기 (P1) 🎯 MVP

### 테스트 (먼저 작성, 실패 확인)

- [x] T008 [P] [US1] 같은 묶음 다른 판 → version_note 에 두 판 '시행일 · 상태' 포함 — tests/test_version_conflict_note.py
- [x] T009 [P] [US1] 다른 묶음 · 판 묶음 밖 · 판 메타 없음(그래프/OKF 근거) → version_note 빈 글 — tests/test_version_conflict_note.py
- [x] T010 [P] [US1] 질문 기준일(as_of) 로 상태 판단, unknown → '시행일 미상', future → '시행 예정' — tests/test_version_conflict_note.py
- [x] T011 [P] [US1] Generate `[상충]` 글에 version_note 줄 · conflict_policy=current_first 일 때만 지시 한 줄 — tests/test_complex_blocks.py — **[2026-12-17] tests/test_version_conflict_note.py 에 넣음**

### 구현

- [x] T012 [US1] `conflict_version_note(conflict, facts, evidence, version_docs, label_date)` — fact.eids → 근거 doc_id → 판 메타, 여러 근거면 최근 시행 판 대표, `version_label` 재사용 — packages/arag_app/arag_app/version_policy.py — **[2026-12-17] from_question 인자 추가 (질문 기준일이면 '그 당시 현행(기준일 …)')**
- [x] T013 [US1] Aggregate 뒤 · Generate 입력 직전(`generate_input.conflicts = aggregate_output.conflicts` 부근)에서 conflicts 보강, `[versions].conflict_note` 로 켜고 끔, `VERSION_DECISION` 없으면 건너뜀 — packages/arag_app/arag_app/pipeline.py — **[2026-12-17] Pipeline._generate 안 _attach_version_notes — 모든 경로(Verify 뒤 다시 생성 포함) 공통, 판 필터 all 이어도 conflict_note 면 판 메타 읽음**
- [x] T014 [US1] `[상충]` 줄 출력에 `version_note` 붙이기, 판 간 상충 지시 한 줄(프롬프트 판 g3 유지, 조건부 추가) — packages/arag_generate/arag_generate/block.py — **[2026-12-17] GenerateInput.version_conflict_policy 로 지시 켜고 끔**
- [x] T015 [US1] obs 기록: run 에 `version_notes` 개수, generate span 입력 conflicts 에 version_note — packages/arag_app/arag_app/pipeline.py — **[2026-12-17] run · 결과 dict 에 version_notes, conflicts[].version_note (generate span 은 안 고침 — 결과 conflicts 에 남음)**
- [x] T016 [US1] 수동 확인: `ask "동호회 지원금은 얼마야?" --mode complex --override retrieve.version_filter=all` 켬/끔 비교 기록 — specs/AR-004-revision-summary/quickstart 결과 메모(report/ 에 저장) — **[2026-12-17] report/판상충_시점안내_사용설명서_20261217.md 7장**

**Checkpoint**: US1 단독으로 판 간 상충 안내 동작, `conflict_note=false` 면 기준과 동일

> **[2026-12-17] 진행 상황**: US1(T001~T005 · T008~T016)만 구현. T006 · T007 · US2(T017~T026) · US3(T027~T029) · Polish(T030~T033)는 **안 함**. 사용설명서 `report/판상충_시점안내_사용설명서_20261217.md`.

> **[2026-12-18] 진행 상황**: T006 · T007 · T017~T025 · T027~T029 · T032~T034 끝 (GPU 불필요 부분 — LLM 은 가짜로만 시험). 사용설명서 `report/개정요지_사용설명서_20261218.md`.
> 남은 것: T026 · T031 = GPU 사용 가능해지면. T030 은 12-18 사용자 승인 뒤 끝.
> **[2026-12-18] T021 보완**: 실제 회사 규정은 '제n조' 가 취업규칙뿐(동호회규정 = `# 13. …` 번호 제목, 교통비 = 글머리만) → split_articles 가 ① 제n조 ② 번호 제목 ③ 8,000자 이하 문서는 본문 통째 순으로 나누고 시행일 줄은 비교에서 뺌. 조는 이름으로 먼저 짝지어 번호가 밀려도 같은 조로 봄, document_text 는 청크 중간 접두 줄도 뗌, 부칙 날짜가 판 시행일보다 이르면(최초 제정일) 판 시행일. agentic_rag_onto 읽기 확인: 동호회 '변경: 13. 동호회 지원금 지급', 교통비 '변경: 본문' (30만원 한도 줄만 LLM 입력), 취업규칙 '전면 개정 — 변경 20 · 신설 13 · 삭제 1'.

## Phase 4: User Story 2 — 판마다 '개정 요지' 만들고 보기 (P2)

### 테스트 (먼저)

- [x] T017 [P] [US2] `split_articles` — '제5조(지원금)', '제7조의2', '부 칙' 경계, 조문 0개 문서 — tests/test_revision_summary.py
- [x] T018 [P] [US2] `diff_articles` — 추가 · 삭제 · 변경 조, 공백만 다른 조는 변경 아님 — tests/test_revision_summary.py
- [x] T019 [P] [US2] 요지 캐시: 본문 해시 같으면 LLM 호출 0, `--force` 면 다시, 요약 숫자가 본문에 없으면 조 목록만 저장 — tests/test_revision_summary.py — **[2026-12-18] 가짜 LLM · 가짜 저장소로 versions --summarize 흐름(보기 · --apply · 재실행 0회 · --force), 실제 MongoDB 시험 DB(agentic_rag_revision_test)로 document_text · set_revision_summary**
- [x] T020 [P] [US2] 부칙 시행일 추출('이 규정은 2025년 4월 1일부터 시행한다') · 없으면 valid_from — tests/test_revision_summary.py

### 구현

- [x] T021 [US2] `split_articles` · `diff_articles` · `addendum_date` · `summarize_revision(llm, diff)` · `REVISION_VERSION = "rev/0"` — packages/arag_extract/arag_extract/revisions.py — **[2026-12-18] + build_revision_summary · revision_is_fresh · text_sha256. 부칙 안 '제1조(시행일)' 은 본칙과 안 섞음, 목차 줄 중복은 본문 긴 쪽, 바뀐 조 > summary_max_articles 면 LLM 없이 '전면 개정'**
- [x] T022 [P] [US2] `document_text(doc_id)`(청크 순서대로 이어 붙이기), `set_revision_summary(doc_id, summary)`, `list_version_docs` projection 에 revision_summary — packages/arag_adapters/arag_adapters/mongo_store.py — **[2026-12-18] 청크 접두 줄 '[문서 > 절]' 은 뗌. Pipeline._load_versions 가 revision_summary · title 을 version_docs 에 옮김(요지 있는 판만)**
- [x] T023 [US2] `--summarize`(보기) · `--apply`(저장) · `--force`, 판 묶음 출력에 요지 한 줄, 첫 판 · 시행일 미상 이유 출력 — packages/arag_app/arag_app/versions_cmd.py — **[2026-12-18] run_versions(store=, llm=) 주입 가능, LLM 은 처음 필요할 때 [versions].summary_llm 로 만듦(kgbuild.make_llm). 명령줄 인자는 T024**
- [x] T024 [P] [US2] versions_parser 에 `--summarize`, `--force` 인자 — packages/arag_app/arag_app/cli.py — **[2026-12-18] AR-015 커밋(687faaf) 뒤**
- [x] T025 [US2] `summary_in_conflict=true` 면 T012 안내 끝에 '개정: …' 한 줄 — packages/arag_app/arag_app/version_policy.py — **[2026-12-18] conflict_version_note(with_summary=) · revision_line, 앞 판이 지금 사슬과 다르면(오래됨) · '본문 변경 없음' 이면 안 붙임. pipeline _attach_version_notes 가 [versions].summary_in_conflict 를 넘김**
- [ ] T026 [US2] 회사규정개정변경 판 묶음 전체에 `--summarize --apply` 실행, 표본 검토(SC-004) 결과 기록 — report/ — **[2026-12-18] GPU 사용 가능해지면 (요지 LLM = Mac 8085, Cartridge 학습 중)**

**Checkpoint**: 요지 저장 · 재실행 LLM 0회(SC-005), US1 안내에 요지 한 줄

## Phase 5: User Story 3 — 판 비교 질문에 개정 요지를 근거로 (P3)

- [x] T027 [P] [US3] 시험: 판 필터 all + 요지 있음 → '[개정 요지]' 근거 1개 추가 · 판 표시 / 요지 없음 → 변화 없음 — tests/test_version_conflict_note.py
- [x] T028 [US3] `revision_evidence(evidence, version_docs, decision)` — 근거 문서들의 판 묶음에서 현행(기준일) 판 요지를 Evidence 1개로 — packages/arag_app/arag_app/version_policy.py — **[2026-12-18] 근거 순서상 첫 판 묶음, 이미 넣었으면 다시 안 넣음(Verify 뒤 다시 생성)**
- [x] T029 [US3] `decision["filter"] == "all"` 이고 `summary_evidence=true` 일 때만 근거 추가, obs `revision_evidence` — packages/arag_app/arag_app/pipeline.py — **[2026-12-18] Pipeline._attach_revision_evidence(_generate 안, 모든 경로 공통 · 다시 생성 중복 없음), 결과 evidence 목록에도 넣음, 켬일 때만 결과 · run 에 revision_evidence 키. config.toml [versions] summary_in_conflict · summary_evidence = false, summary_llm, summary_max_articles**

## Phase 6: Polish & 평가

- [x] T030 [P] 판 간 상충 문항 10+개 작성(Clarification 3 확인 후) — eval/version_conflict.jsonl — **[2026-12-18] 사용자 승인 뒤 12문항 dataset/eval/evalset_vconflict_v1.jsonl (다른 평가셋과 같은 자리, 동호회 3 · 교통비 2 · 취업규칙 7, 인용문 원문 대조), `eval run --set vconf` (판 기준일 2026-12-01 고정, 판정은 onto 유형 지침). 만들며 실제 규정 형식(번호 제목 · 구분 없는 글머리)을 조문 나누기가 못 읽는 것을 발견해 고침 — 아래 T021 보완**
- [ ] T031 v2 · gov 전체 끔/켬 평가(`eval run` · `score` · `report`), 판 상충 셋 비교, 가능하면 AR-014 compare 로 쌍대 판단(SC-001~003·SC-006) — eval/runs/, report/개정요지_판상충안내_평가보고서_2026MMDD.md — **[2026-12-18] GPU 사용 가능해지면**
- [x] T032 [P] 설정 설명 · 사용법(versions --summarize) 추가 — README.md — **[2026-12-18] README 기능 표에 AR-004 줄, 자세한 사용법은 report/개정요지_사용설명서_20261218.md**
- [x] T033 [P] 설계서 판 관리 절에 AR-004 확장 내용 반영 — Plan/ (해당 설계서) — **[2026-12-18] Plan/AgenticRAG_설계서_20261130.md 4.3.2 documents · 6.2 판 필터 절**
- [x] T034 전체 회귀 `pytest tests/ -q` — **[2026-12-17] US1 기준 362 통과 · [2026-12-18] US2 · US3 연결까지 570 통과 · 7 건너뜀**

## 의존 관계

- Phase 1 → Phase 2 → US1(Phase 3) → US2(Phase 4) → US3(Phase 5) → Polish
- US1 은 US2 없이 동작(요지 없으면 시점만). US2 의 T025 는 T012 에 의존. US3 는 US2(T021~T023 저장된 요지)에 의존
- [P] 표시 작업은 같은 Phase 안에서 동시에 해도 된다(서로 다른 파일)
- 테스트(T008~T011, T017~T020, T027)는 해당 구현 전에 쓰고 실패를 확인

## 작업 수

- 전체 34개 (Setup 3 · Foundational 4 · US1 9 · US2 10 · US3 3 · Polish 5)
- MVP = T001~T016 (16개, 약 0.5~1 MD)
