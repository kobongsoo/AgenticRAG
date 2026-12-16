# Feature Specification: 답변 스트리밍 (CLI 먼저, HTTP 는 같은 사건 모델로)

- **Feature ID**: AR-010 · **폴더**: `specs/AR-010-streaming-answer/`
- **작성일**: 2026-12-16 · **상태**: Draft
- **기준 커밋**: AgenticRAG `813ecfe`
- **입력**: 사용자 질문 — "CLI 로 질문하면 왜 stream 으로 안 나오고 한꺼번에 답변이 나오지?"
- **현재 상태(2026-12-16 확인)** — AgenticRAG 는 처음부터 끝까지 스트리밍을 쓴 적이 없다(git 기록에도 없음).
  1. LLM 호출이 `"stream": False` 고정 (`packages/arag_adapters/arag_adapters/llm.py:73`). TTFT 도 "요청~응답 − 서버 생성 시간"으로 간접 계산한다(e7480ef).
  2. `Pipeline.ask()` 는 완성된 결과 dict 하나만 돌려준다. 그 전에 **답 전체가 있어야 하는 후처리**가 있다.
     - 첫 줄 `근거: E2` 떼기(`[generate].evidence_line`), 없는 인용 `[E숫자]` 지우기
     - 근거에 없는 한자 · 가나가 섞이면 1회 고쳐 쓰기(`retry_on_cjk`, `_rewrite_foreign`)
     - 거절이면 다시 찾아 다시 답하기(`[routing].refusal_retry = true`, `_retry_refusal`)
     - Verify(J9) — 기본 `action = "mark"`(표시만), `regenerate` · `delete` 는 답을 바꿈(`_apply_verify`)
  3. CLI `ask` · `chat` 은 결과를 받은 뒤 `print_result()` 로 한 번에 찍는다(`cli.py:808` · `:841`).
- **참고 구현**: SimpleRAG CLI (`SimpleRAG/src/simplerag/cli.py` 의 `render_answer` · `StreamWriter`)
  - 파이프라인이 `evidence` → `token` … → `done` 사건을 차례로 내고, CLI 가 토큰을 바로 찍는다. `--no-stream` 으로 끔.
  - 짝 없는 `**` · 닫히지 않은 `[` 같은 짧은 꼬리(2~6자)만 잠깐 붙들고, 없는 인용 번호는 흘리면서 지운다(`soft_clean`).
  - 끝에 `done` 의 정리된 답(`answer_stream`)으로 남은 꼬리를 맞춘다(`writer.finish`).
  - **AgenticRAG 에 없는 문제**: SimpleRAG 는 답을 통째로 다시 만드는 단계(한자 고쳐 쓰기 · 거절 재시도 · Verify 다시 쓰기)가 없다. 이 스펙의 핵심은 **이미 화면에 나간 답을 다시 만들 때의 처리**다.
- **설계서 연결**: 설계서 861줄 "스트리밍은 Generate 단계만 SSE 로 내보낸다(앞 단계 진행 상황은 `event: stage`)" — 이 스펙의 사건 모델(stage · evidence · token · reset · done)을 그 HTTP SSE 에 그대로 쓸 수 있게 만든다. HTTP 서버 자체는 범위 밖.
- **공수**: 약 3.5MD (US1 1.5 · US2 1 · US3 0.5 · US4 0.5)

## User Scenarios & Testing

### User Story 1 — CLI 에서 답이 만들어지는 대로 보인다 (Priority: P1)
사용자가 `ask` · `chat` 으로 질문하면, 답의 첫 글자가 생성 모델이 첫 토큰을 낸 직후 화면에 나오고 이어서 흘러나온다.

**Why this priority**: 사용자가 직접 겪는 불편이다. simple 경로에서 생성이 답 전체 시간의 대부분이라, 이것만으로 체감 대기가 크게 준다.

**Independent Test**: v2 20문항을 `ask` 로 돌려 "첫 글자 표시 시각"과 "답 완료 시각"을 기록하고, 화면에 최종으로 남은 답과 `result["answer"]` 를 비교한다.

**Acceptance Scenarios**:
1. **Given** 기본 설정, **When** `ask "경조휴가 며칠?"`, **Then** 근거 목록이 먼저 나오고 답이 토큰 단위로 흘러나온다.
2. **Given** 답 첫 줄이 `근거: E2`(evidence_line 켬), **Then** 그 줄은 화면에 나오지 않는다(첫 줄바꿈까지 붙들었다가 `근거:` 로 시작하면 버림).
3. **Given** 근거가 3개인데 모델이 `[E5]` 를 쓰면, **Then** `[E5]` 는 화면에 나오지 않는다(근거 수를 생성 전에 알고 있으므로 흘리면서 지움).
4. **Given** `--no-stream` 또는 `[cli].stream = false`, **Then** 지금처럼 한 번에 찍는다.
5. **Given** 스트림 끝, **Then** 화면에 남은 답은 `result["answer"]` 와 글자까지 같다(SC-002).

### User Story 2 — 이미 나간 답을 다시 만들 때 (Priority: P1)
한자 고쳐 쓰기 · 거절 재시도 · Verify 다시 쓰기처럼 답이 통째로 바뀌는 경우, 사용자가 **옛 답과 새 답을 헷갈리지 않게** 화면을 정리한다.

**Why this priority**: 이것 없이 토큰만 흘리면, 화면에 남은 답과 저장된 답이 달라진다(거절 문장이 찍힌 뒤 진짜 답이 나오거나, 한자가 섞인 답이 그대로 남음).

**Independent Test**: 거절 · 한자 · Verify 실패가 일어나는 문항(평가 기록에서 고름)과 강제 주입 시험으로, `reset` 사건 뒤 화면 결과가 최종 답과 같은지 본다.

**Acceptance Scenarios**:
1. **거절 앞머리 붙들기**: 답이 거절 문장(`제공된 문서에서 해당 내용을 찾을 수 없습니다.`)의 앞부분과 일치하는 동안은 화면에 내보내지 않는다. 거절로 확정되고 `refusal_retry` 가 켜져 있으면 "다시 찾는 중…" 단계 표시만 나오고 재시도 답이 흘러나온다. 거절 앞머리와 어긋나는 순간 붙든 글을 한꺼번에 내보낸다.
2. **한자 · 가나**: 흘리는 중에 근거에 없는 한자 · 가나가 나오면 그대로 흘리고, 끝에 고쳐 쓰기가 일어나면 `reset(reason="cjk")` → 화면에 `── 표기를 고친 답 ──` 구분선을 찍고 고친 답을 흘린다.
3. **Verify**: `action = "mark"`(기본)면 답은 그대로이고, 끝에 "근거 확인 안 된 문장 N개" 줄만 덧붙인다. `regenerate` · `delete` 면 `reset(reason="verify")` → `── 근거로 다시 쓴 답 ──` 구분선 뒤 새 답.
4. 어떤 `reset` 이든 끝난 뒤 화면 마지막 답 = `result["answer"]`.

### User Story 3 — 앞 단계 진행 표시 (Priority: P2)
complex · auto 경로처럼 생성 전 단계(라우팅 · 검색 · 판단 · Reason 라운드)가 긴 질문에서, 지금 무엇을 하는지 한 줄씩 보인다.

**Why this priority**: complex 경로는 첫 글자까지 수십 초 걸릴 수 있어, 토큰 스트리밍만으로는 "멈춘 것 같은" 시간이 남는다.

**Acceptance Scenarios**:
1. **Given** `chat`(기본 auto), **Then** `· 경로: complex` · `· 검색 (후보 30)` · `· 근거 4개 고름` · `· 2라운드 재검색` · `· 답 쓰는 중` 같은 줄이 생성 전에 나온다.
2. **Given** `/detail` 끔, **Then** 진행 줄은 한 줄을 덮어쓰며 갱신하고(`\r`), 답이 시작되면 지운다. 켬이면 시간과 함께 남긴다.

### User Story 4 — 생성 중 취소 (Priority: P3)
`chat` 에서 답이 흘러나오는 중 Ctrl+C 를 누르면 그 답만 멈추고 다음 질문을 받는다(앱은 끝나지 않음).

**Acceptance Scenarios**:
1. **Given** 흘러나오는 중 Ctrl+C, **Then** LLM 요청을 끊고 `(답변 중단)` 을 찍고 대화 기록에는 넣지 않는다.
2. **Given** 질문 입력 중 Ctrl+C, **Then** 지금처럼 끝낸다.

### Edge Cases
- 생성 서버가 `stream: true` 를 거부하거나 SSE 가 중간에 끊기면 → 그 호출만 비스트리밍으로 다시 요청하고(`degraded` 에 `stream_fallback`), 화면은 `reset(reason="fallback")` 로 처음부터 다시 찍는다.
- 근거가 0개라 LLM 없이 거절하는 경우 → 토큰 없이 `done` 만. 지금 출력과 같다.
- direct 경로(잡담) → 같은 방식으로 흘린다(근거 · 인용 정리 없음).
- thinking 이 켜진 호출(complex Reason 등) → 생성(Generate) 단계만 흘린다. Reason · Jev · 질의 다시 쓰기는 흘리지 않는다.
- 평가(`eval run`) · MCP `ask` 도구 → 스트리밍을 쓰지 않는다(사건 콜백 없음 = 지금과 같은 코드 경로).
- 터미널이 아닌 출력(파이프 `| tee`) → 흘리되 `\r` 덮어쓰기 진행 줄은 쓰지 않는다(`sys.stdout.isatty()`).
- 생성이 `max_tokens` 로 잘리면 → 지금처럼 결과에 표시하고 화면 끝에 `(길이 제한으로 잘림)`.

## Requirements

### Functional Requirements
- **FR-001**: `OpenAICompatLLM` 에 스트리밍 호출을 더한다. 같은 `LLMResult` 를 돌려주고, 받는 동안 토큰 조각을 콜백으로 넘긴다. TTFT 는 **첫 토큰 도착 시각으로 직접** 잰다.
- **FR-002**: `Pipeline.ask()` 에 선택 인자 `on_event`(비동기 콜백)를 더한다. **없으면 지금과 같은 경로 · 같은 결과**다(평가 · MCP 영향 없음).
- **FR-003**: 사건 종류는 `stage` · `evidence` · `token` · `reset` · `done` 다섯 가지다. 모양은 plan 1장. HTTP SSE 의 `event:` 이름과 같게 둔다.
- **FR-004**: Generate 블록은 `on_event` 가 있을 때만 스트리밍 호출을 쓴다. 후처리(근거 줄 떼기 · 인용 정리 · 거절 판정 · 한자 검사)는 **지금과 같은 코드로 최종 답에 한 번 더** 적용하고, 그 결과가 `done.answer` 다.
- **FR-005**: 흘리는 중 정리(화면용)는 세 가지만 한다.
  - (a) 첫 줄 `근거:` 붙들기 · 버리기
  - (b) 근거 수를 넘는 `[E숫자]` 지우기(닫히지 않은 `[` 는 붙듦)
  - (c) 거절 문장 앞머리 붙들기
- **FR-006**: 답이 통째로 바뀌는 단계(한자 고쳐 쓰기 · 거절 재시도 · Verify regenerate/delete · 스트림 실패 대체)는 반드시 `reset(reason)` 을 먼저 낸다. `reset` 뒤에 오는 토큰이 새 답이다.
- **FR-007**: `done` 은 최종 `result` 를 그대로 싣는다. CLI 는 `done.answer` 와 지금까지 화면에 찍은 답을 비교해, 다르면 남은 차이를 고쳐 찍는다(SimpleRAG `writer.finish` 와 같은 역할).
- **FR-008**: CLI `ask` · `chat` 은 기본 스트리밍. `--no-stream` · `[cli].stream = false` 로 끈다.
- **FR-009**: obs `generate` span 에 `streamed`(참/거짓) · `ttft_mode`(`stream` | `derived`) · `resets`(사유 목록)를 더한다. 기존 `ttft_ms` 필드 뜻은 `ttft_mode` 로 구분한다.
- **FR-010**: Ctrl+C 취소(US4)는 진행 중인 생성 요청을 닫고(`httpx` 스트림 닫기) 대화 기록에 넣지 않는다.

### Key Entities
- **PipelineEvent**: `{"type": "stage"|"evidence"|"token"|"reset"|"done", ...}` — plan 1장.
- **StreamFilter**: 화면용 흘림 정리기(FR-005). 붙든 꼬리 · 근거 수 · 거절 앞머리 상태를 가진다. CLI 와 나중 HTTP 서버가 같이 쓴다.

## Success Criteria
- **SC-001**: simple 경로 v2 20문항에서 **첫 답 글자 표시 시각 p50 ≤ (생성 전 단계 시간 + 생성 TTFT + 0.5초)**. 비스트리밍 대비 체감 대기(첫 글자까지)를 p50 기준 **50% 이상** 줄인다.
- **SC-002**: v2 100문항(auto)에서 스트림이 끝난 뒤 **화면 마지막 답 = `result["answer"]` 100/100**(reset 이 있었던 문항 포함).
- **SC-003**: `on_event` 없이 돌린 평가는 지금과 같다 — 단위 시험 전부 통과, v2 1회 AC 가 직전 기준과 잡음 범위(±0.01) 안.
- **SC-004**: 스트리밍으로 돌린 v2 100문항의 AC 가 비스트리밍과 잡음 범위(±0.01) 안(같은 서버 · temperature 0, qwen4 비결정성은 있다고 보고 문항 단위 차이 수를 함께 적는다).
- **SC-005**: 거절 재시도 · 한자 고쳐 쓰기 · Verify regenerate 각각을 강제 주입한 시험에서 `reset` 사건이 나오고, 화면에 옛 답이 "최종 답처럼" 남는 경우 0.

## Assumptions
- 생성 서버(mlx_vlm.server 8085, OpenAI 호환)가 `stream: true` SSE 를 지원한다 — **T001 에서 먼저 확인**. 안 되면 FR-001 은 대체 경로(비스트리밍)만 남고 US1 은 막힌다.
- 스트리밍 응답에는 서버 `timings`(prefill · decode)가 없을 수 있다 — 그러면 `tps` 는 토큰 수 / (마지막 − 첫 토큰 시각)으로 계산한다.
- HTTP API(SSE) 서버 · 웹 화면은 범위 밖(설계서 6단계). 이 스펙은 그때 그대로 쓸 사건 모델과 `StreamFilter` 까지만 만든다.
- MCP `ask` 도구는 결과를 한 번에 돌려주는 규격이라 그대로 둔다(진행 알림은 AR-007 2단계에서 검토).

## Out of Scope
- HTTP 서버 · 웹 화면 · SSE 재연결(mpower_rag `stream-resume` 같은 것)
- Reason · Jev · 질의 다시 쓰기 같은 내부 LLM 호출의 스트리밍
- 흘리는 중 문장 단위 Verify(문장 끝날 때마다 J9) — 지연 · 호출 수가 늘어 이번엔 끝에 한 번만

## Open Questions
- [NEEDS CLARIFICATION] Verify `action` 을 앞으로 `regenerate` 로 바꿀 계획이 있으면, 스트리밍과 어울리지 않는다(거의 늘 reset). 그 경우 스트리밍 때만 `mark` 로 두는 설정(`[cli].stream_verify_action`)이 필요한지.
- [결정됨(제안)] 거절 앞머리 붙들기 — 거절이 확정될 때까지 화면에 거절 문장을 보이지 않는다. 재시도 후에도 거절이면 그때 거절 문장을 찍는다.
