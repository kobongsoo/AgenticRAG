# Tasks: Conformal 선택적 답변 (AR-012)

- **기준 커밋**: AgenticRAG `c3b806c` · **작성일**: 2026-12-17
- **입력**: `spec.md` · `plan.md` (같은 폴더)
- 형식: `- [ ] T### [P] [US#] 설명 — 파일` · [P] = 다른 파일이라 병렬 가능 · 테스트 작업을 구현보다 먼저
- **MVP = Phase 1~3 (US1)**: 평가 쪽 α별 문턱 · 거래표만으로 독립 검증 가능, 답 동작 불변

## Phase 1: Setup
- [x] T001 기준 표본 확인 — `eval/calib/ar008_v4/samples.jsonl` J9 라벨 분할별 수(calib 192 · check 463 · gov 213) 기록 — `specs/AR-012-conformal-selective-answer/notes.md`
- [x] T002 [P] `[eval.calib].alphas` 기본값 추가(주석 [bong][날짜] AR-012) — `config/config.toml`

## Phase 2: Foundational
- [x] T003 문항 단위 손실 · 표본 묶기 테스트(합성 표본: 문항 5개 × 문장 3개) — `tests/test_conformal.py`
- [x] T004 `group_j9_by_item(samples, basis, table)` — (run, item_id, round) 묶음, raw/cal 확률 선택 — `packages/arag_app/arag_app/calibrate.py`

## Phase 3: User Story 1 — α별 conformal 문턱 · 거래표 (P1) 🎯 MVP
- [x] T005 [US1] 테스트: CRC 문턱 공식(손으로 계산한 값과 일치), calib만 사용(check 라벨을 바꿔도 문턱 불변), 최소 표본 미만 skip, 같은 시드 재현 — `tests/test_conformal.py`
- [x] T006 [US1] 테스트: 빈 응답률 · 유지율 계산(라벨 None 포함) — `tests/test_conformal.py`
- [x] T007 [US1] `conformal_threshold(items, alpha)` — 고유 확률값 탐색, CRC 식 — `calibrate.py`
- [x] T008 [US1] `conformal_table(samples, alphas, table)` — check/gov 위험 · 부트스트랩 1,000회 구간 · 유지율 · 빈 응답률, 문장 단위 분위수 참고값 — `calibrate.py`
- [x] T009 [US1] `run_jev_calib(..., conformal=False, alphas=None, samples_path="")` 단계 6) 추가 · `conformal.json` 저장 · `suggest.toml`에 `[verify.conformal]` 제안 — `calibrate.py`
- [x] T010 [US1] `write_conformal_report()` → `conformal.md`(raw/cal 두 표, skip 사유) — `calibrate.py`
- [x] T011 [US1] CLI `--conformal` · `--alphas` · `--samples` 옵션, jev-calib 분기 전달 — `packages/arag_app/arag_app/cli.py`
- [x] T012 [US1] 기존 표본으로 실행 · SC-001/SC-002/SC-005 확인, 결과를 보고서로 — `report/Conformal선택적답변_1단계_202612xx.md`
- **Checkpoint**: 여기서 멈추고 SC-004 가능성(유지율 ≥ 70% · 빈 응답 ≤ 10%인 α 존재) 판단 → 없으면 US2 보류
  - [bong][2026-12-17] 결과: 그런 α 없음(α=0.20 도 check 유지율 0.603 · gov 빈 응답 0.232) → **US2 보류 권고**. 보고서 `report/Conformal선택적답변_평가보고서_20261217.md`
  - 구현 메모: 계산은 새 모듈 `packages/arag_app/arag_app/conformal.py`(calibrate.py 안 건드림), 기본 단위 = 질문 — `notes.md` 참고
  - US2 · US3 · Polish(T013~T023)는 **안 함**(미완료). T023 의 전체 pytest 는 US1 범위로만 돌림(378 통과), ruff 는 환경에 없음

## Phase 4: User Story 2 — verify에서 문장 거르기 (P2)
- [x] T013 [P] [US2] 테스트: 끔=기존과 동일, 보정 끔=경고 후 미적용, threshold 0=미적용, 켬=문턱 미만 문장 삭제 + `UNVERIFIED_NOTE` — `tests/test_verify_conformal.py`
- [x] T014 [P] [US2] `VerifyConfig.conformal_threshold:float|None` · 문장 dict `conformal_ok` · span output — `packages/arag_verify/arag_verify/block.py`
- [x] T015 [US2] `[verify.conformal]` 섹션(기본 alpha 0.10 · threshold 0.0 · basis "cal") — `config/config.toml`
- [x] T016 [US2] Verify 생성 시 문턱 전달 · 시작 시 보정 켬 여부 검사 — `packages/arag_app/arag_app/pipeline.py`(blocks["verify"] 생성부)
- [x] T017 [US2] `_apply_verify` `action == "conformal"` 분기: 재생성 없이 문장 삭제, AR-010 스트리밍 reset + 고친 답 흘리기(기존 delete 경로 재사용) — `pipeline.py`
- [ ] T018 [US2] v2 확인용 70% · gov 재평가(보정 켬 + conformal) → AC · 유지율 · 빈 응답률 · 미지지 비율 보고(SC-003 · SC-004) — `eval/runs/`, 보고서
  - [bong][2026-12-18] **미완료 — GPU 사용 가능해지면** (답 생성 LLM 8085 필요, 맥 GPU 가 Cartridge 학습 중). 잴 것 · 명령은 `report/conformal선택답변_사용설명서_20261218.md` 6장

## Phase 5: User Story 3 — 전부 걸러질 때 거절 (P3)
- [x] T019 [US3] 테스트: 모든 문장 탈락 + `refuse_when_empty=true` → `REFUSAL_TEXT` · 근거 유지 · `refused=true` — `tests/test_verify_conformal.py`
- [x] T020 [US3] `_apply_verify` conformal 분기에 빈 답 처리 — `pipeline.py`
- [x] T021 [US3] evaluate 보고서에 빈 응답률 · 문장 유지율 칸 추가 — `packages/arag_app/arag_app/evaluate.py`(`report`)

## Phase 6: Polish
- [x] T022 [P] README 평가 절 · config 주석 정리(기본 끔, 켜는 순서: 보정 켬 → 문턱 재확정 → conformal) — `README.md`, `config/config.toml`
- [x] T023 [P] 전체 pytest · ruff — `tests/`

## 의존 관계
- T003 → T004 → T005~T011 → T012 (US1)
- US2(T013~T018)는 T012 결과와 AR-008 SC-003(보정 켬 · 문턱 재확정) 이후
- US3(T019~T021)는 US2 이후
- [P] 표시 작업은 서로 다른 파일이라 동시 진행 가능

- [bong][2026-12-18] US2 · US3 · Polish 구현 메모 (브랜치 `ar012-us2-us3`)
  - 적용 판단 · 문장 지우기는 새 모듈 `arag_app/conformal_apply.py` — 조건: action="conformal" · basis="cal" · threshold>0 · 보정표 실제 적용 중. 하나라도 어긋나면 시작 때 경고, Verify 에 문턱을 안 넘겨 예전과 똑같음
  - `--override verify.conformal.threshold=…` 는 점 붙은 키로 들어와 conformal_settings 가 받음. `[jev.calibration]` 은 --override 로 못 켬(설정 파일로)
  - 빈 답 = 지운 뒤 split_sentences 기준 남은 문장 0 (max_sentences 넘어 검사 안 한 문장이 있으면 빈 답 아님). verdict · failed 는 J9 문턱 기준 그대로
  - T023: 전체 pytest 498 통과 · 9 건너뜀(새 18), ruff 는 uvx 로 — 새 파일 0, 수정 파일은 master 와 같은 40건
  - Clarification 2(부분 근거 범위)는 "근거 목록(citations)만 유지" 로 구현, 걸러진 문장을 "확인 안 됨" 으로 보여 주는 것은 안 함

## 작업 수
총 23개 — Setup 2 · Foundational 2 · US1 8 · US2 6 · US3 3 · Polish 2 (2026-12-17 완료 12: T001~T012 · 2026-12-18 완료 10: T013~T017 · T019~T023, 남음: T018)
