# Tasks: AR-014 평가 비교 신뢰구간 · 판정 프로토콜 고정

- **기준 커밋**: `c3b806c` · **작성일**: 2026-12-17 · **상태**: Draft
- **MVP**: Phase 1~3 (US1 비교 명령) — US1 만으로 기존 결과 쌍을 비교해 독립 검증 가능
- **공수**: 2MD ([P] = 다른 파일이라 병렬 가능)

## Phase 1: Setup
- [x] T001 [P] `/eval/compare/` 를 .gitignore 에 추가 — .gitignore
- [x] T002 [P] `[eval.compare]` 절 추가(rounds=1000, seed=0, min_items=20, max_missing_ratio=0.3, out_dir="eval/compare"), `# [bong][2026-12-17] AR-014` 주석 — config/config.toml

## Phase 2: Foundational
- [x] T003 시험 먼저: 합성 점수로 paired_bootstrap 구간(알려진 차이 포함 여부) · sign_test p값 · min_detectable_diff · verdict_of 세 경우 · 시드 재현성 — tests/test_compare.py
- [x] T004 통계 함수 paired_bootstrap · sign_test · min_detectable_diff · verdict_of (numpy 벡터화, -in/-out 주석) — packages/arag_app/arag_app/compare.py

## Phase 3: User Story 1 — 두 실행 결과 비교 (P1) 🎯 MVP
- [x] T005 [US1] 시험 먼저: 가짜 `.ac.json` 두 개로 공통 문항 짝짓기 · 누락 경고 · 평가셋 불일치 거부 · 자기 비교 0 · 유형별 결과 — tests/test_compare.py
- [x] T006 [US1] load_run_scores(`.ac.json` items + `.jsonl` set) · pair_items · compare_runs(전체 + by_type) — packages/arag_app/arag_app/compare.py
- [x] T007 [US1] write_report: compare.json(정렬된 키, 결정적) · compare.md 표 · MDE 문장 — packages/arag_app/arag_app/compare.py
- [x] T008 [US1] CLI `eval compare` + `--vs · --metric · --rounds · --seed · --force`, 종료 코드 0/2 — packages/arag_app/arag_app/cli.py
- [x] T009 [US1] 검증: 자기 비교, 기존 보고서 3건 결과 쌍 비교, 두 번 실행 동일 확인 → 결과를 이 폴더 `verify.md` 에 기록 (SC-001~003)

**체크포인트**: 여기까지로 MVP 완료 — 이후 실험 보고서에서 바로 사용

## Phase 4: User Story 2 — 판정 입력 방식 기록 · 고정 (P2)
- [x] T010 [US2] 시험 먼저: 묶음 · `.ac.json` summary 에 judge_input 기록, 방식 다르면 compare 거부, 기록 없는 옛 결과는 "answer" 간주 + 경고 — tests/test_compare.py
- [x] T011 [US2] make_packet/make_packets 에 judge_input(기본 "answer") 필드, score_ac summary 에 judge_input 저장 — packages/arag_app/arag_app/evaluate.py
- [x] T012 [US2] compare 가 set · judge_input 불일치 검사 — packages/arag_app/arag_app/compare.py
- [x] T013 [P] [US2] 판정 지침에 "판정 입력 방식", "답 없음 · 부분답 채점 규칙" 절 추가 — eval/ac_judge_guide.md

## Phase 5: User Story 3 — 판정자 2종 일치도 (P3)
- [x] T014 [US3] 시험 먼저: 판정 두 벌로 일치율 · Cohen κ · 불일치 목록 — tests/test_compare.py
- [x] T015 [US3] score_ac 가 verdicts 파일 judge 꼬리표(`verdicts_<이름>_<judge>_<NN>.jsonl`)를 읽게 — packages/arag_app/arag_app/evaluate.py
- [x] T016 [US3] agreement(사실 단위 κ) + CLI `eval agree --judges a,b`, κ < 0.6 이면 compare.md 에 "판정 불안정" 경고 — packages/arag_app/arag_app/compare.py, packages/arag_app/arag_app/cli.py
- [ ] T017 [US3] v2 기준 묶음 1벌을 두 번째 판정자로 채점해 일치도 기록 (SC-005)

## Phase 6: Polish
- [x] T018 [P] README 평가 절에 `eval compare` 사용법 · 판정 문구 해석 추가 — README.md
- [x] T019 [P] 보고서 양식에 "비교: 차이 · 95% 구간 · 부호 p · 판정" 줄 추가 안내 — report/ (해당 템플릿이 있으면)
  - 저장소에 보고서 템플릿 파일이 없어 `report/평가비교_사용설명서_20261217.md` 5.1절 "평가 보고서에 비교 결과 적는 법"에 기록. 사용자 전역 `project-docs` 스킬 평가 보고서 항목(3. 결과 표)에도 같은 "비교" 줄을 넣을 수 있음(스킬은 수정하지 않음, 사용자 판단)

## 의존 관계
- T003 → T004 → T005 → T006 → T007 → T008 → T009 (MVP 직렬)
- T001 · T002 는 언제든 병렬
- US2(T010~T013) 는 US1 완료 후. T013 은 독립 병렬
- US3(T014~T017) 는 US2 의 judge 기록(T011) 이후. T017 은 판정 비용이 들어 별도 일정
