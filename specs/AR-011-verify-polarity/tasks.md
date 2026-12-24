# Tasks: AR-011 답 문장 모순 판정(J9C) 1단계

- **기준 커밋**: AgenticRAG `c3b806c` · **작성일**: 2026-12-17
- **MVP**: Phase 1~3(US1 — 모순/미지지 구분 기록). US1만으로 가짜 Decider 시험과 v2 꺼짐/켬 run으로 독립 검증 가능
- **공수**: 3~4MD(US1 1.5MD · US2 0.5MD · US3 1~1.5MD · 마무리 0.5MD)
- **범위 밖(후속 2단계)**: 3분류 헤드 파인튜닝, 문장 오프셋 저장·문장 단위 인용, 재생성 프롬프트에 모순 근거 넣기, regenerate 시 모순 우선 처리

## Phase 1: Setup
- [x] T001 [P] `[verify] polarity = false`, `contradict_threshold = 0.5` 추가([bong][날짜] AR-011 주석) — config/config.toml
- [x] T002 [P] 라벨 폴더와 형식 설명(필드·source 구분) — eval/polarity/README.md

## Phase 2: Foundational
- [x] T003 시험 먼저: `judge_questions()`에 J9C가 있고 질문 글로 판정 id를 찾는지 확인 — tests/test_calibrate.py
- [x] T004 `J9C_QUESTION = "이 문장은 근거와 모순되는가?"` 상수, `__all__`에 추가 — packages/arag_verify/arag_verify/block.py
- [x] T005 J9C를 판정 목록에 등록 — packages/arag_app/arag_app/jev_judges.py

## Phase 3: User Story 1 — 모순/미지지 구분 기록 (P1) 🎯 MVP
- [x] T006 [US1] 시험 먼저: 가짜 Decider로 ① polarity 꺼짐이면 J9C 호출 0·출력 동일 ② 켬이면 걸린 문장에만 J9C ③ J9C 실패 시 degraded `jev_polarity`·unsupported 유지 — tests/test_blocks.py
- [x] T007 [US1] `VerifyConfig.polarity`·`contradict_threshold`, `VerifyOutput.contradicted` 필드 — packages/arag_verify/arag_verify/block.py
- [x] T008 [US1] `Verify.run()` 3) 뒤에 2차 판정: 걸린 문장 입력을 재사용해 `yesno_many`를 한 번 호출하고 `polarity`·`p_contradict` 기록, span 출력에 포함 — packages/arag_verify/arag_verify/block.py
- [x] T009 [US1] Verify 생성 때 `[verify].polarity`·`contradict_threshold` 전달(444행 부근), `result["verify"]["contradicted"]` — packages/arag_app/arag_app/pipeline.py
- [x] T010 [US1] v2 꺼짐 run과 기준 run 비교(SC-001), 켬 run의 호출 수·p50 지연(SC-002) — eval/runs/ar011_off·ar011_on

## Phase 4: User Story 2 — 모순 문장 표시 (P2)
- [x] T011 [P] [US2] 시험 먼저: 모순 문장이 있을 때 CLI 출력 줄, 없거나 꺼짐이면 지금과 같음 — tests/test_cli_chat.py
- [x] T012 [US2] `*검증:` 줄에 `모순 문장:` 추가(782행 부근) — packages/arag_app/arag_app/cli.py
- [x] T013 [P] [US2] `report()`의 verify 집계에 contradict 문장 수·비율(823행 부근) — packages/arag_app/arag_app/evaluate.py
- [ ] T014 [US2] HTTP·MCP 응답에 `contradicted` 노출 — NEEDS CLARIFICATION 2 결정 후 — packages/arag_app/arag_app/mcp_server.py  ← **안 함** (MCP 응답에 지금 verify 필드 자체가 없음 + 품질 미달이라 노출 보류, 2026-12-17)

## Phase 5: User Story 3 — J9C 품질 측정·보정 판단 (P3)
- [x] T015 [US3] 시험 먼저: 라벨 30건 미만이면 "표본 부족", 이상이면 ECE·AUROC·문턱 그리드(정밀도 ≥ 0.9) — tests/test_calibrate.py
- [x] T016 [P] [US3] 변조 문장 생성기: v2·gov 정답 사실의 숫자·날짜·부정어를 바꿔 contradict 문장을 만들고, 근거에 없는 사실로 unsupported 문장을 만듦 — eval/polarity/make_labels.py
- [x] T017 [US3] 실제 걸린 문장 수작업 라벨(NEEDS CLARIFICATION 3의 건수) — eval/polarity/labels.jsonl
- [x] T018 [US3] `LABELED_JUDGES`에 J9C, `load_polarity_labels()`, `--polarity-labels` 옵션, 성적표를 source별로 분리 — packages/arag_app/arag_app/calibrate.py, packages/arag_app/arag_app/cli.py
- [x] T019 [US3] 질문 문구 2안 비교 후 고정(plan D3), SC-003~005 측정, 결과 보고서 — report/모순판정_J9C_평가보고서_2026MMDD.md

## Phase 6: Polish
- [x] T020 [P] README `[verify]` 설명에 polarity 추가 — README.md
- [x] T021 2단계 진행 여부 판단 메모(SC-003 결과, 3분류 헤드·문장 인용 필요성) — specs/AR-011-verify-polarity/tasks.md 하단

## 의존 관계
- T001·T002 → T003 → T004·T005 → US1(T006→T007→T008→T009→T010)
- US2(T011~T014)는 T009 뒤. T014는 NEEDS CLARIFICATION 2 결정이 필요하다.
- US3(T015~T019)는 T005 뒤면 US1과 병렬 가능. T017은 T010 run의 걸린 문장을 쓴다.
- Polish는 US1~US3 뒤.

## 구현 기록 (2026-12-17)

- 구현 위치 (계획과 다른 점):
  - 시험은 `tests/test_blocks.py` · `tests/test_calibrate.py` · `tests/test_cli_chat.py` 대신 새 파일 `tests/test_verify_polarity.py` 하나에 모음(16개) — 공유 시험 파일과 따로 커밋할 수 있게.
  - 라벨 생성 · 채점 · 성적표 로직은 새 모듈 `packages/arag_app/arag_app/polarity.py`, `eval/polarity/make_labels.py` 는 그것을 부르는 얇은 스크립트. calibrate.py 는 J9C 등록 · 문턱 제안 · `run_jev_calib(polarity_labels=…)` 만.
  - `--polarity-labels` 를 주면 `--name` 은 결과 폴더 이름으로만 쓰고 평가 run 은 읽지 않음 (`--set` 대신).
  - 추가 도구 `tools/ar011/replay_verify.py` — 저장된 답 · 근거로 Verify 만 꺼짐 / 켬 (SC-001 · SC-002).
  - `ask` 에는 `--override` 가 없어 CLI 확인은 메모리에서 설정을 켜고 `run_ask` 를 부름.
- T017 수작업 라벨 57건은 Claude 가 붙임 (NEEDS CLARIFICATION 3 미결정) — 사람 검수 전 잠정.
- T019 문구 비교: J9C_alt 가 조금 나으나(정밀도 0.657 대 0.579) 둘 다 목표와 멀어 J9C 문구 유지.

## T021 2단계 진행 판단 (2026-12-17)

- SC-001 ✅ · SC-002 ✅ · SC-003 ❌ (실제 흐름 정밀도 0.579 · 재현율 0.218, 수작업 라벨 0 · 0) · SC-004 ✅ (6.5%) · SC-005 ✅.
- 모순 101건 중 66건을 **J9 가 통과**시켜 J9C 를 묻지도 않음 → J9C 문구 · 문턱 조정으로는 재현율 상한 0.35. 수작업 라벨에서는 J9C AUROC 0.42 (동전 이하).
- eval compare v2 +0.008 [−0.002, +0.019] · gov +0.004 [−0.035, +0.047] 모두 차이 없음 → **기본 끔 유지**.
- 결론: 제로샷 J9C 로는 1단계 목표 불가. 2단계로 가려면 (1) 3분류 헤드 학습(bge-reranker-v2-m3-ko 백본, 변조기 `build_labels` 를 키워 학습 데이터), (2) 문장 × 근거 문장 단위 비교(문장 오프셋 인용), (3) 사람이 검수한 실제 걸린 문장 라벨 수백 건이 필요. 자세한 것은 report/모순판정_J9C_평가보고서_20261217.md.

## 보류 (2026-12-18)

- **결정**: 사용자 결정으로 AR-011 보류. 코드는 지우지 않고 그대로 둔다 — 기본 끔이면 Verify 판정 · 호출 수가 예전과 완전히 같고(SC-001), 라벨 · 채점 도구(`polarity.py` · `make_labels.py` · `eval jev-calib --polarity-labels`)는 다시 잴 때 그대로 쓴다.
- **이유**: 실제 답의 모순은 제로샷 Jev(J9C · 3분류)로는 못 잡고(실제 답 2/20, 틀린 경고 7~17), 잡을 수 있는 것은 qwen4 35B 생각 켬 + 질문 붙임뿐(11/20 · 정밀도 0.917)인데 문장당 12.7초라 운영 판정기로 쓸 수 없음. 실제 답 모순은 드물고(J9 걸린 문장 139개 중 20건) 모두 J9 에 이미 걸려 재생성 대상이 되므로, 별도 판정기 대신 원인 쪽(AR-004 판 상충 안내 · 계산 경고 · Verify 입력에 질문 넣기)을 먼저 함.
- **12-18 측정 요약** (라벨 474건, AR-016 검수 반영 · 재검수 3건 뒤 모순 141):
  - Jev v4 흐름 J9→J9C 재측정: 정밀도 0.587 · 재현율 0.268 (합성 모순 위주), 실제 답 2/20 · 틀린 경고 17.
  - J9 통과 문장에도 J9C: 라벨셋 재현율 0.348 로 오르나 실제 답 통과 문장 327개에서 진짜 모순 0 · 헛경보만, 질문당 Jev +2.4~2.8회 → 채택 안 함.
  - 모델 비교: Jev v4 3분류 0.849 · 0.326 (실제 답 정밀도 0.13), jev-v3 · Qwen3.5-2B/4B · Qwen3-4B 쓸 수 없음, qwen4 35B 생각 끔 0.955 · 0.457 (실제 답 0/17).
  - qwen4 생각 켬 + 질문 붙임 (실제 답 139건): 11/20 · 틀린 경고 1 · 정밀도 0.917 · 3분류 정확도 0.791, 문장당 12.7초(p90 24.4초).
- **남은 열린 항목**: 두 번째 검수자 κ(AR-016 T019), 통과 문장 숨은 모순 확인(위 '다시 열 조건' ①), 2단계(학습) 스펙은 다시 열 때 작성.
