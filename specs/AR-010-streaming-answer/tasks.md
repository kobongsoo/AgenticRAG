# Tasks: AR-010 답변 스트리밍

**MVP**: Phase 1~3 (US1 흘리기 + US2 다시 쓰기 처리) — 둘이 같이 있어야 화면 답 = 저장 답이 지켜진다
**공수**: 약 3.5MD (US1 1.5 · US2 1 · US3 0.5 · US4 0.5)

## Phase 1: Setup
- [x] T001 **먼저** mlx_vlm.server 8085 에 `stream: true` 요청 확인 — SSE 조각 모양, 마지막 조각의 `usage` · `timings` 유무, `stream_options.include_usage` 수락 여부, 연결을 끊으면 생성이 멈추는지(GPU 사용 확인). 결과를 plan 2장에 메모. 안 되면 US1 중단하고 사용자에게 보고
- [x] T002 [P] 사건 형식 `PipelineEvent`(TypedDict)와 `EVENT_SINK` contextvar · `emit()` 도우미 — packages/arag_core/arag_core/contracts.py
- [x] T003 [P] `[cli] stream` 절과 주석 (작업 규칙에 따라 처음 false → 2026-12-17 사용자 결정으로 true) — config/config.toml

## Phase 2: User Story 1 — CLI 에서 답이 흘러나온다 (P1) 🎯 MVP
- [x] T004 [US1] `chat_stream()` — SSE 읽기 · `on_token` · 첫 조각 TTFT · usage 없을 때 어림 · 첫 조각 전 실패 시 `chat()` 대체 — packages/arag_adapters/arag_adapters/llm.py
- [x] T005 [US1] 가짜 SSE 시험(조각 나눔 · `[DONE]` · 중간 끊김 · 거부 → 대체) — tests/test_streaming.py
- [x] T006 [US1] Generate `_chat` 이 `EVENT_SINK` 가 있으면 `chat_stream` 사용, span 에 `streamed` · `ttft_mode` — packages/arag_generate/arag_generate/block.py
- [x] T007 [US1] `StreamFilter`(SimpleRAG `StreamWriter` 옮김 + 근거 줄 · 인용 범위 · 거절 앞머리 · `finish`) — packages/arag_core/arag_core/stream_filter.py
- [x] T008 [US1] `StreamFilter` 단위 시험: `[E5]` 지움(근거 3) · 닫히지 않은 `[` · `근거: E2` 줄 버림 · 거절 앞머리 붙듦/풀림 · finish 앞부분 일치/불일치 — tests/test_streaming.py
- [x] T009 [US1] `Pipeline.ask(on_event=None)` — contextvar 설정, `evidence` · `done` 사건 — packages/arag_app/arag_app/pipeline.py
- [x] T010 [US1] CLI `ask` · `chat` 스트리밍 출력, `--no-stream`, `print_result` 머리 · 몸 · 꼬리로 나눔 — packages/arag_app/arag_app/cli.py
- [x] T011 [US1] `on_event` 없는 경로 회귀: pytest 전체 + 사건 콜백 없을 때 `chat_stream` 이 불리지 않음을 시험 (SC-003)

## Phase 3: User Story 2 — 이미 나간 답을 다시 만들 때 (P1) 🎯 MVP
- [x] T012 [US2] `_rewrite_foreign` 이 고친 답을 쓰기로 할 때 `reset("cjk")` + 고친 답 통째로 (고쳐 쓰기 호출 자체는 흘리지 않음 — plan 2장 구현 메모) — packages/arag_generate/arag_generate/block.py
- [x] T013 [US2] `_retry_refusal` 진입 때 `reset("refusal_retry")` + `stage`, `_apply_verify` regenerate/delete 때 `reset("verify")` — packages/arag_app/arag_app/pipeline.py
- [x] T014 [US2] `StreamFilter.reset(reason, attempt)` · attempt 다른 토큰 버리기 · 사유별 구분선 — packages/arag_core/arag_core/stream_filter.py
- [x] T015 [US2] 강제 주입 시험(가짜 LLM: 거절 → 재시도 답, 한자 섞인 답 → 고친 답, Verify fail + action=regenerate) — 사건 순서와 최종 화면 = `result["answer"]` (SC-005) — tests/test_streaming.py

## Phase 4: User Story 3 — 앞 단계 진행 표시 (P2)
- [x] T016 [US3] `stage` 사건 넣기: 라우팅 경로 · retrieve(후보 수) · analyze(근거 수) · Reason 라운드 · generate · verify — packages/arag_app/arag_app/pipeline.py
- [x] T017 [US3] CLI 진행 줄 — tty 면 `\r` 덮어쓰기 · 답 시작 때 지움, `/detail` 이면 시간과 함께 남김, tty 아니면 덮어쓰기 안 함 — packages/arag_app/arag_app/cli.py

## Phase 5: User Story 4 — 생성 중 취소 (P3)
- [x] T018 [US4] `chat` 에서 질문 하나를 Task 로 돌리고 Ctrl+C 때 그 Task 만 cancel, `(답변 중단)`, 대화 기록에 넣지 않음 — packages/arag_app/arag_app/cli.py
- [x] T019 [US4] 취소 시 스트림 연결이 닫히는지 시험(가짜 서버에서 연결 종료 확인) — tests/test_streaming.py

## Phase 6: 검증 · 문서
- [x] T020 `eval run --stream-check` 옵션(콜백으로 `StreamFilter` 를 돌려 화면 글 = 최종 답 비교, 불일치 수를 요약에 기록) — packages/arag_app/arag_app/evaluate.py
- [x] T021 SC-001: v2 20문항 `ask` 스트리밍 대 `--no-stream` 첫 글자 시각 p50 (8085 단독)
- [x] T022 SC-002 · SC-004: v2 100문항 auto `--stream-check` — 불일치 0, AC 대 직전 기준(±0.01), 문항 단위 다른 답 수
- [x] T023 평가 보고서 + 사용설명서(ask · chat 스트리밍, `--no-stream`, 진행 줄, Ctrl+C, 화면 구분선 뜻) — report/

## Dependencies
- T001 → 전체 (서버가 스트리밍을 못 하면 중단)
- T002 → T006 · T009 · T013 · T016
- T004 → T006 → T009 → T010
- T007 → T010 · T014 · T020
- Phase 3 은 Phase 2 이후. Phase 4 · 5 는 Phase 2 이후 서로 독립

## 결과 (2026-12-16)
- 시험 320 통과(새 `tests/test_streaming.py` 23). SC-001 첫 글자 p50 3.85→1.47초(−61.7%) · SC-002 100/100 · SC-003 AC 0.845 · SC-004 AC 0.840(다른 답 5) · SC-005 reset 실측 거절 10 · 한자 4 · verify 6, 불일치 0
- 보고서 `report/답변스트리밍_평가보고서_20261216.md` · 설명서 `report/답변스트리밍_사용설명서_20261216.md`
