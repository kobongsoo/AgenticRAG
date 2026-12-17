# Tasks: AR-015 멀티턴 주제 바뀜 거절 회복

- **기준 커밋**: AgenticRAG `49dc204` · **작성일**: 2026-12-18
- **MVP**: Phase 1~3. 평가셋 shift2 를 만들고 US1(거절이면 앞 대화 없이 다시 답하기)을 넣는다. 이것만으로 사례 재현과 v2 · shift2 비교가 된다.
- **공수**: 2~3MD (US3 평가셋 0.5MD · US1 1MD · US2 0.5~1MD · 평가 · 보고서 0.5MD)
- **범위 밖**: J_FOLLOW 개선(학습), 오타 교정("돌아기시면"), 형태소 분석 기반 용어 연결

## Phase 1: Setup

- [ ] T001 [P] 설정 키 추가 (기본 끔, [bong][날짜] AR-015 주석) — config/config.toml
  - `[routing].history_free_retry = false`
  - `[retrieve].term_map = false`, `term_map_file = "config/term_map.yaml"`
  - `[eval].evalset_shift2`
- [ ] T002 [P] `config/term_map.yaml` 첫 판을 만든다(plan 의 표, PyYAML 6.0.4 있음).
- [ ] T003 [P] `RESET_DIVIDERS` 에 `"history_free": "── 앞 대화 없이 다시 쓴 답 ──"`, `stage_message` 에 `history_free_retry` start → "앞 대화 없이 다시 찾는 중…" 을 추가한다.
  - packages/arag_core/arag_core/stream_filter.py
  - packages/arag_app/arag_app/stream_view.py

## Phase 2: User Story 3 — 사례 모양 평가셋 (P1, 먼저)

- [ ] T004 [US3] 후보 60개를 만드는 스크립트를 쓴다(시드 고정). 모양은 같은 문서 주변의 답 없는 질문 1~2턴(거절 답) + 다른 문서의 답 있는 질문이고, 일상어 질문을 1/3 이상 넣는다. — tools/ar015/make_shift_v2.py
- [ ] T005 [US3] `SET_NAMES` 에 `shift2`, `load_items` 에 경로를 읽는 분기를 넣는다(shift 와 같은 모양). — packages/arag_app/arag_app/evaluate.py
- [ ] T006 [US3] 후보 60개를 지금 판으로 돌려 거절 문항을 우선해 30문항을 고른다. 기준 거절 5개 이상이 목표다. 못 미치면 T004 를 고쳐 다시 만든다.
  - dataset/eval/evalset_shift_v2.jsonl
  - eval/runs/ar015_cand_shift2.jsonl
- [ ] T007 [US3] shift2 기준 run 을 돌리고 판정 · 점수를 낸다. — eval/runs/ar015_base_shift2

## Phase 3: User Story 1 — 거절이면 앞 대화 없이 다시 답하기 (P1) 🎯 MVP

- [ ] T008 [US1] 시험을 먼저 쓴다(가짜 LLM · 가짜 검색). — tests/test_refusal_recovery.py
  - ① 끄면 호출 · 결과가 같다.
  - ② 앞 대화가 없으면 작동하지 않는다.
  - ③ 최종 답이 거절이 아니면 작동하지 않는다.
  - ④ 거절 + 앞 대화가 있으면 검색 질의 = `[question]` 이고, 답 생성에 `history=[]` 이 들어간다.
  - ⑤ 새 답이 거절이면 원래 결과를 둔다.
  - ⑥ 답했으면 answer · evidence · generation · `history_free_retry.answered` 를 갱신하고, reset 사유가 `history_free` 다.
- [ ] T009 [US1] `_history_free_retry()` 를 만든다(plan 1~8단계). `_retry_refusal` 과 같은 결과 갱신 규칙을 따른다. — packages/arag_app/arag_app/pipeline.py
- [ ] T010 [US1] `_ask_auto` 에서 `_retry_refusal` 뒤 · `_apply_verify` 앞에 호출하고, simple 경로 조기 반환(1288행 부근)에도 넣는다. 답했으면 `extra_input = None` 이다. — packages/arag_app/arag_app/pipeline.py
- [ ] T011 [US1] mode=simple · complex 강제 경로에도 넣을지 정한다. 넣으면 `_ask_core` 끝에 둔다. — packages/arag_app/arag_app/pipeline.py
- [ ] T012 [US1] 평가 결과 줄에 `history_free_retry` 를 넣고, `report()` 에 시도 · 답함 수를 집계한다. — packages/arag_app/arag_app/evaluate.py
- [ ] T013 [US1] 사례를 재현한다. `tools/ar015/replay_topic_shift.py B` 를 US1 을 켜고 3회 돌려 SC-001 을 본다(재현 스크립트에 `--override` 같은 켬 인자를 더한다).

## Phase 4: User Story 2 — 일상어 사전 추가 질의 (P2)

- [ ] T014 [P] [US2] 시험을 먼저 쓴다. — tests/test_refusal_recovery.py
  - `find_terms` 가 조사가 붙은 말("할아버지가")도 찾는다.
  - `exact` 낱말은 띄어 쓴 경우만 걸린다.
  - 사전 단어가 없으면 `[query_text]` 하나다.
  - 걸리면 `[query_text, term_query]` 이고 리랭커 기준은 `queries[0]` 이다.
- [ ] T015 [US2] 사전 읽기 · 찾기 · 질의 만들기 모듈을 만든다. — packages/arag_app/arag_app/term_map.py
- [ ] T016 [US2] `_queries_with_terms()` 를 만들고, 첫 검색 · complex 재검색 · 거절 재시도 · US1 검색(4곳)에 적용한다. `result["term_queries"]` 에 기록한다. — packages/arag_app/arag_app/pipeline.py
- [ ] T017 [US2] (선택 실험, plan D7) 사전에 걸린 질문에만 근거 앞에 "[용어] 할아버지 = 조부모" 한 줄을 넣는 변형을 만든다. 설정 `[generate].term_hint = false` 로 둔다. — packages/arag_generate/arag_generate/block.py

## Phase 5: 평가 · 판단

- [ ] T018 v2 · shift2 · shift 에서 US1 만 / US2 만 / 둘 다 켜고 각 1회 돌려 판정 · 점수를 낸다(8085 단독, 차례로). — eval/runs/ar015_*
- [ ] T019 `eval compare` 로 SC-002 · SC-003(부호 검정 p ≥ 0.05 포함)을 본다. v2 후속 25문항의 AC · fp 를 따로 집계해 생략 질문이 피해를 봤는지 확인한다.
- [ ] T020 누출(SC-004) · 지연(SC-005)을 본다. 거절 문항과 아닌 문항을 나눠 p50 · p90 을 낸다.
- [ ] T021 평가 보고서를 쓴다(12-17 보고서 형식, 조합별 표 + 결론 + 재현 명령). — report/멀티턴거절회복_평가보고서_2026MMDD.md

## Phase 6: Polish

- [ ] T022 [P] 기본값을 정한다(사용자 결정). 통과한 기능만 켜고, 결정은 config 주석과 보고서에 남긴다. — config/config.toml
- [ ] T023 [P] README 의 추가 기능 현황 표에 AR-015 줄을 넣고, 사용설명서(켜고 끄기 · 사전 고치는 법 · 화면 구분선)를 쓴다. — README.md, report/멀티턴거절회복_사용설명서_2026MMDD.md
- [ ] T024 이 파일 아래에 구현 기록(계획과 다른 점 · 결과 숫자)을 남긴다.

## 의존 관계

- **Setup**: T001 · T002 · T003 은 서로 독립(병렬)이다.
- **평가셋(US3) 먼저**: T004 → T005 → T006 → T007. 기준에서 거절이 나오는 평가셋이 있어야 US1 · US2 효과를 잴 수 있다.
- **US1**: T008 → T009 → T010 → T011 → T012 → T013. T001 · T003 이 끝난 뒤에 시작한다.
- **US2**: T014 → T015 → T016 (T017 은 선택). T001 · T002 뒤에 시작하며, US1 과 병렬로 할 수 있다.
  - T016 은 US1 의 검색에도 닿으므로 T009 뒤에 합친다.
- **평가**: T018 ~ T021 은 US1 · US2 와 T007 이 끝난 뒤.
- **마무리**: T022 ~ T024 는 평가 뒤. T022 는 사용자 결정이 필요하다.

## 참고 — 12-17 숫자 (기준)

| 판 | v2 AC | shift(v1) AC | 사례 B 3턴째 |
|---|---|---|---|
| 기준 3회 (ar010_base · ar010_stream · ar011_on) | 0.845 | — | 거절 |
| 49dc204 (거절 답 빼기 · 다시 쓰기 거르기) | 0.844 | — | 거절 |
| 프롬프트 일상어 줄 넣은 판 (채택 안 함) | 0.836 (32승 53패) | 0.792 (기준 0.815) | 정답 2/2 |
