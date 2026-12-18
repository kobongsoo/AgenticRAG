# Tasks: AR-008 Jev 확률 보정표와 품질 보증 절차

**MVP**: Phase 1~4(US1 성적표 · US2 보정표)
**공수**: 4~5MD

## Phase 1: Setup
- [x] T001 [P] numpy·scikit-learn·scipy·matplotlib 의존성(평가 extras) — packages/arag_app/pyproject.toml
- [x] T002 [P] `eval/calib/`를 .gitignore에, `config/jev_calibration/` 폴더 — .gitignore
  - 2026-12-16: `/eval/calib/` 를 .gitignore 끝에 추가, `config/jev_calibration/` 은 사용자 미추적 `config/` 아래 (커밋 때 함께)
- [x] T002a 보정용 30% / 확인용 70% 문항 분할 확인(기존 분할 재사용, 없으면 고정 시드로 만들고 기록) — eval/splits/
  - 2026-12-16: `eval/runs/split.json`(12-01, 보정 30 · 측정 70) 재사용, 그 밖 평가셋은 시드 7 해시 30/70

## Phase 2: Foundational
- [x] T003 시험 먼저: 합성 데이터로 ECE·Brier·AUROC·온도 스케일링·Platt 값 검증, 보정 전후 AUROC 동일 — tests/test_calibrate.py
- [x] T004 지표·보정 맞춤 함수 — packages/arag_app/arag_app/calibrate.py
- [x] T005 **먼저** span 기록 점검: Analyze(J2 청크별)·Reason(J6·J7 항목별, 질문 항목 여부)·Verify(J9 문장별) 확률·대상 id가 남는지 확인, 빠지면 보강하고 v2·gov 평가 1회 다시 — packages/arag_analyze/…/block.py, packages/arag_reason/…/block.py, packages/arag_verify/…/block.py
  - 2026-12-16: 점검 결과 보강 불필요 — analyze(judged 청크별 p_j2 · 라운드마다 span) · reason(p_sufficient · missing_checks · claims) · verify(sentences p) 모두 이미 기록됨. 다시 평가 안 함

## Phase 3: User Story 1 — 성적표 (P1) 🎯 MVP
- [x] T006 [US1] 시험 먼저: 가짜 span·eval 행으로 JudgeSample 수집·라벨·조각·분할 — tests/test_calibrate.py
- [x] T007 [US1] 수집기(obs spans + eval/runs), 라벨 규칙(FR-002), 조각 키(J7 질문 항목, J2 경로·라운드, J9 길이) — packages/arag_app/arag_app/calibrate.py
- [x] T008 [US1] 신뢰도 도표·report.md(라벨 정의·표본 편향 한계 명시) — packages/arag_app/arag_app/calibrate.py
- [x] T009 [US1] CLI `eval jev-calib` — packages/arag_app/arag_app/cli.py

## Phase 4: User Story 2 — 보정표 (P1) 🎯 MVP
- [x] T010 [US2] 시험 먼저: 보정표 모델·질문 지문 불일치 시 원래 확률, judge 없는 호출은 보정 안 함, prob_raw·prob_cal 기록 — tests/test_calibrate.py
- [x] T011 [US2] `--fit`: 보정용 30%로 판정별 보정 맞춤, 부트스트랩 신뢰구간, ECE 개선 없으면 none, calibration.json(+기준 분포) — packages/arag_app/arag_app/calibrate.py
- [x] T012 [US2] Jev 클라이언트 보정 적용, 블록 호출에 judge 키 전달 — packages/arag_adapters/arag_adapters/jev.py, 각 블록
  - 2026-12-16: 블록 호출 모양은 그대로 두고 클라이언트가 질문 글로 판정 id 를 찾음(`arag_app/jev_judges.py`), `yesno(…, judge=)` 선택 인자도 둠
- [x] T013 [US2] `[jev.calibration]` 설정(기본 enabled=false) — config/config.toml
- [x] T014 [US2] v4 보정표 실측 → 확인용 70%·gov에서 ECE 전·후(SC-002) → config/jev_calibration/jev-v4-q4_k_m.json
  - 2026-12-16: J2 Platt · J9 온도, 확인용 · gov ECE 모두 감소 — report/Jev보정_평가보고서_20261216.md

## Phase 5: User Story 3 — 정책 문턱 확정 (P2)
- [x] T015 [US3] 그리드·목표별 제안·suggest.toml(보정된 확률 기준, 보정용 30%에서만) — packages/arag_app/arag_app/calibrate.py
- [ ] T016 [US3] 문턱 하나씩 확정(J9 → J2 → J6 → J7), 각각 확인용 70%·gov 재평가(SC-003), 보정 적용과 같은 릴리스로 `enabled = true` → doc/Jev보정_202612xx.md
  - 2026-12-16 안 함 (SC-003 미측정) — `enabled = false` 유지

## Phase 6: User Story 4 — 분포 감시 (P2)
- [x] T017 [US4] 시험 먼저 + 구현: PSI·경보 수준·표본 부족, CLI `eval jev-drift --days 7` — packages/arag_app/arag_app/calibrate.py, cli.py, tests/test_calibrate.py

## Phase 7: User Story 5 — 범용 모델 비교 (P3)
- [ ] T018 [US5] `--compare-url`로 같은 입력 재판정(JevHttpDecider 재사용), 성적표에 나란히 — packages/arag_app/arag_app/calibrate.py
  - 2026-12-16 안 함 — obs summary 에 판정 입력 글이 없어 `level = full` 재평가가 필요

## Phase 8: Polish
- [x] T019 출시 절차 리허설(SC-005): v4 보정표를 지우고 절차대로 다시 만들어 같은 결과 확인 → doc/Jev보정_202612xx.md 출시 절차 절
  - 2026-12-16: 보정표 · 결과를 지우고 재생성 → 바이트 동일 (doc 대신 report/Jev보정_사용설명서_20261216.md 5절)
- [ ] T020 설계서 11장(평가)·4.4.3(판단 목록)에 보정 절차·분포 감시 추가, config 주석 "[제안] 11장 보정 전" 3곳을 "보정된 확률 기준 정책 값"으로 갱신 — Plan/AgenticRAG_설계서_20261130.md, config/config.toml
  - 2026-12-16 일부: 설계서 11.4 절 추가. config `[jev.thresholds]` "[제안]" 주석은 문턱 확정(T016) 전이라 그대로
  - 2026-12-18 일부: 설계서 4.4.3(보정·문턱 뜻 안내)과 11.4("언제 다시 재는가" 표 · 경보 후 절차) 보완. config.toml 의 "11장 보정 전" 주석 2곳(실제 config.toml 에는 2곳뿐)은 "아직 보정 전 값 · 설계서 11.4 · T016 전" 으로 바꿈. **"보정된 확률 기준 정책 값" 으로의 갱신과 `[x]` 는 T016(문턱 확정 + `enabled = true`) 이후** — 그때 두 주석과 4.4.3 안내를 마저 고친다
