# Tasks: AR-016 평가셋 확장 · 사람 검수 라벨

- 기준 커밋: `20cba2d` · 입력: `spec.md`, `plan.md`
- 형식: `- [ ] T번호 [P] [US#] 설명 — 파일 경로` ([P] = 다른 파일이라 병렬 가능). 테스트를 구현보다 먼저 쓰고 실패를 확인한다.
- **MVP 범위**: Phase 1~3 (US1 검수 대기열)만으로 라벨 작업을 시작할 수 있고 독립 검증된다.

## Phase 1 — Setup

- [x] T001 [P] `[eval] evalset_gov_v2` · `calibset_gov` 경로, `[calib] min_group_n = 30` 키 추가 (기본값은 기존 동작 그대로, [bong][날짜] AR-016 주석) — config/config.toml (실제 키는 기존 보정 설정 절 `[eval.calib] min_group_n` 에 둠)
- [x] T002 [P] 새 데이터 파일 이름을 git 제외 목록에 추가 (`dataset/eval/evalset_gov_v2.jsonl`, `calibset_gov_v1.jsonl`, `eval/polarity/labels_review_*.jsonl`) — .gitignore (`/dataset/` · `/eval/polarity/*.jsonl` 규칙에 이미 걸리지만 이름을 따로 적음, 재검수 대기 파일은 `review_pending.jsonl`)

## Phase 2 — Foundational

- [x] T003 라벨 줄 읽기 · 추가 쓰기 · 마지막 판정 우선 합치기 함수 (`load_label_rows`, `append_label`, `latest_by_id`) — packages/arag_app/arag_app/polarity.py
- [x] T004 [P] 위 함수 단위 시험 (중단 후 재개, 같은 id 두 번 판정 시 마지막 우선) — tests/test_polarity_review.py

## Phase 3 — US1 검수 대기열 (P1) 🎯 MVP

- [x] T005 [US1] 대기열 시험 먼저: 가짜 후보 10건, 키 입력 흉내(stdin)로 5건 판정 → 파일 5줄 · 필드 확인, `--redo` 동작 — tests/test_polarity_review.py
- [x] T006 [US1] `review_queue()` 구현: 후보 표시(문장 · E번호별 근거, 긴 근거는 앞 600자 + 펼치기 키), 키 처리 s/c/u/k/n/q — packages/arag_app/arag_app/polarity.py
- [x] T007 [US1] CLI `eval polarity-review --reviewer --file --redo` 연결 — packages/arag_app/arag_app/cli.py
- [x] T008 [US1] κ 시험 먼저 → `--agree a,b` 구현 (AR-014 `compare.py` 의 κ 함수 재사용, 불일치 목록 출력) — tests/test_polarity_review.py, packages/arag_app/arag_app/polarity.py
- [x] T009 [US1] `make_labels.py --merge` 가 reviewer · verdict · reviewed_at 을 보존하고 두 검수자 합의 규칙 적용 — eval/polarity/make_labels.py
- [x] T010 [P] [US1] README 에 새 필드 · 검수 절차 · 합의 규칙 — eval/polarity/README.md

## Phase 4 — US2 문서군별 보정표 (P1)

- [x] T011 [US2] 시험 먼저: 그룹 옵션 없는 실행이 기존 결과와 같음(SC-004), 그룹별 파일 생성, 표본 부족 경고 — tests/test_calib_group.py
- [x] T012 [US2] `--group-by set` 구현: 표본을 `set` 으로 나눠 기존 `fit_method` · ECE · Brier · AUROC 를 그룹마다, `calibration.<group>.json` · 그룹 지표표 — packages/arag_app/arag_app/calibrate.py
- [x] T013 [US2] CLI 옵션 연결 · 도움말 — packages/arag_app/arag_app/cli.py
- [x] T014 [US2] `ar008_v4` + gov run 으로 실측, 그룹별 ECE 차이를 기록 — eval/calib/ar016_group/ — 완료(12-18): `eval jev-calib --samples eval/calib/ar008_v4/samples.jsonl --group-by set --fit --out ar016_group`, 새 LLM · Jev 호출 없음. gov J2 확인용 ECE v2표 0.093 → gov표 0.034, gov J9 는 AUROC 0.417 이라 판단 보류

## Phase 5 — US3 보정용 분할 · gov 확장셋 (P2)

- [x] T015 [US3] 시험 먼저: 겹침 검사(id · 질문 정규화 문장), 문서군별 집계 — tests/test_evalsets.py
- [x] T016 [US3] `split_check()` · `group_counts()` 구현 + CLI `eval split-check` — packages/arag_app/arag_app/evalsets.py, cli.py
- [x] T017 [US3] gov 확장 문항 작성(문서군별 층화, 100+) — dataset/eval/evalset_gov_v2.jsonl  ← 검수자 작업 — **[2026-12-18] 106문항 · 문서군 9개(7~18문항) — Claude 초안(근거 인용문은 gov07 청크와 글자 대조) → 사용자 정답 확인 106/106 `review=확인`. 확인표 dataset/eval/gov_v2_정답확인표_20261218.md**
- [x] T018 [US3] 보정용 질문 30+ 작성(평가셋과 겹침 0) — dataset/eval/calibset_gov_v1.jsonl  ← 검수자 작업 — **[2026-12-18] 31문항, 사용자 확인 31/31. `eval split-check` 겹침 0 · 목표 106/100 · 31/30 충족**
- [ ] T019 [US3] 모순 후보 검수로 진짜 모순 30+ 확보(SC-001), 두 번째 검수자 50건 κ — eval/polarity/ — **[2026-12-18] 진짜 모순 30+ 는 충족, κ 남음.** 검수 294건(Claude 판정 초안 → bong 확인, `labels_review_bong.jsonl`) → `make_labels.py --merge` 로 labels.jsonl 474건(모순 138 · 근거에 없음 169 · 뒷받침 167). (12-18 재검수: M0012 · N0046 · N0035 근거에 없음 → 모순, qwen4 생각 켬 판정 보고 → 모순 141 · 근거에 없음 166). 모순 출처: 실제 답 17(1차 57 · 2차 82 후보, 2차는 1차에 안 쓴 run 13개) · 규칙 변조 81(98건 중 17건은 자동 라벨이 틀려 u/s 로 바꿈, 어색한 변조 `odd` 표시) · 판 차이 40(agentic_rag_onto 옛 판 ↔ 새 판 13개 조항, candidates_version.jsonl, item_id=VER:<규정>:<조>). 남은 것: 두 번째 검수자 50건 `--agree` κ. 확인표는 dataset/eval/polarity_draft/ (git 밖)
- [ ] T020 [US3] 재측정: gov v2 로 기존 켬/끔 비교 `eval compare`(MDE), AR-012 conformal 문턱(보정용 셋), AR-011 J9C 정밀도 · 재현율 — eval/runs/, eval/calib/ — **미착수: 생성 LLM(8085) 재측정 필요, GPU 사용 중이라 보류**

## Phase 6 — Polish

- [ ] T021 [P] 보고서(검수 라벨 수 · κ · 그룹별 보정 지표 · gov MDE 전후) — report/평가셋확장_검수라벨_보고서_2026MMDD.md — **부분(12-18)**: 1단계 그룹별 보정 수치만 `report/평가셋확장_검수라벨_보고서_20261218.md` 에, 라벨 수 · κ · MDE 는 T019 · T020 뒤 2단계 절로
- [x] T022 [P] README 추가 기능 현황 표에 AR-016 줄 — README.md
- [x] T023 전체 시험 통과 확인 `pytest tests/test_polarity_review.py tests/test_calib_group.py tests/test_evalsets.py` — tests/

## 의존 관계

- T003 → T005~T009 · T004. T011 → T012 → T013 → T014. T015 → T016 → T017 · T018.
- T019 는 T007 완료 후 시작. T020 은 T014 · T017 · T018 · T019 이후.
- US1 · US2 는 서로 독립(병렬 가능). US3 의 재측정(T020)만 둘 다 필요.
