# Implementation Plan: AR-010 답변 스트리밍

- **Spec**: `specs/AR-010-streaming-answer/spec.md` · **기준 커밋**: `813ecfe`

## Summary
- **LLM 어댑터**에 스트리밍 호출(`chat_stream`)을 더하고, `Pipeline.ask(on_event=…)` 가 단계 · 근거 · 토큰 · 다시 쓰기 · 완료 사건을 낸다.
- **Generate 블록**은 콜백이 있을 때만 스트리밍 호출을 쓰고, 후처리는 지금 코드를 최종 답에 그대로 적용한다. 따라서 **저장 · 평가되는 답은 지금과 같은 함수로 만든다.**
- **CLI** 는 SimpleRAG `StreamWriter` 방식(짧은 꼬리 붙들기 + 끝에 맞추기)을 옮겨 `StreamFilter` 로 만든다. AgenticRAG 고유의 `reset`(답 통째로 다시 만들기) 처리를 더한다.
- 평가 · MCP 는 `on_event` 를 넘기지 않으므로 코드 경로가 지금과 같다.

## Technical Context
- **Language/Version**: Python 3.11+
- **Primary Dependencies**: 기존 `httpx`(`AsyncClient.stream`), OpenAI 호환 SSE(`data: {...}` · `data: [DONE]`). 새 패키지 없음
- **생성 서버**: mlx_vlm.server 8085(qwen4 REAP25). `stream: true` 지원 여부와 마지막 조각의 `usage` · `timings` 유무를 T001 에서 확인
- **Testing**: pytest — 가짜 SSE 서버(httpx MockTransport)로 조각 나눔 · 끊김 · 대체, `StreamFilter` 단위 시험(인용 · 근거 줄 · 거절 앞머리), 파이프라인 사건 순서(reset 포함)

## Constitution Check
- [x] 설정 주도: `[cli].stream`(기본 true), `--no-stream`. 파이프라인 · 평가 기본 동작 무변경
- [x] 블록 분리: 어댑터(`llm.py`) · Generate 블록 · Pipeline(사건 전달) · CLI(화면)
- [x] 같은 답 보장: 최종 답은 지금 후처리 함수로만 만든다. 화면용 정리는 보기만 바꾼다(SC-002)
- [x] 관측: obs span 에 `streamed` · `ttft_mode` · `resets`

## Project Structure
```
packages/arag_core/arag_core/contracts.py          # PipelineEvent 형식(TypedDict), LLMResult 에 ttft_mode
packages/arag_core/arag_core/stream_filter.py      # [새 파일] StreamFilter — 화면용 흘림 정리(CLI · 나중 HTTP 공용)
packages/arag_adapters/arag_adapters/llm.py        # chat_stream(): SSE 읽기 · 토큰 콜백 · 실패 시 비스트리밍 대체
packages/arag_generate/arag_generate/block.py      # run(inp, on_token=None) — 콜백 있으면 chat_stream, _rewrite_foreign 앞에 reset
packages/arag_app/arag_app/pipeline.py             # ask(..., on_event=None) — stage · evidence 사건, _retry_refusal · _apply_verify 에 reset
packages/arag_app/arag_app/cli.py                  # run_ask · run_chat 스트리밍 출력, --no-stream, Ctrl+C 취소
config/config.toml                                 # [cli] stream = true (주석)
tests/test_streaming.py                            # [새 파일]
```

## 1. 사건 모델 (FR-003)
| type | 언제 | 내용 |
|---|---|---|
| `stage` | 단계 시작 · 끝 | `{"name": "route"\|"retrieve"\|"analyze"\|"reason"\|"retry_refusal"\|"generate"\|"verify", "status": "start"\|"end", "info": {...}}` — info 예: `{"path": "complex"}`, `{"round": 2}`, `{"evidence": 4}` |
| `evidence` | 생성 직전 | `[{"eid": "E1", "doc_name": …, "snippet": 앞 160자}]` — 인용 번호 범위를 정한다 |
| `token` | 생성 조각마다 | `{"text": "…", "attempt": 1}` — 원문 조각(정리 전). 정리는 받는 쪽 `StreamFilter` |
| `reset` | 답을 통째로 다시 만들기 직전 | `{"reason": "refusal_retry"\|"cjk"\|"verify"\|"fallback", "attempt": 2}` |
| `done` | 끝 | `{"result": <ask 결과 dict 그대로>}` |

- `attempt` 는 reset 할 때마다 1씩 오른다. 받는 쪽은 현재 attempt 가 아닌 토큰을 버린다(늦게 도착한 조각 방지).
- HTTP 서버를 만들 때는 `event: <type>` · `data: <json>` 으로 그대로 옮긴다(설계서 861줄).

## 2. LLM 스트리밍 호출 (FR-001)
- `chat_stream(messages, *, max_tokens, thinking, on_token)` — `_make_body` 에 `stream: True`, `stream_options: {"include_usage": true}`(서버가 받으면).
- `httpx.AsyncClient.stream("POST", …)` 로 줄 단위 읽기 → `choices[0].delta.content` 를 `on_token` 으로 넘기고 모은다.
- TTFT = 요청 보낸 시각 → 첫 `content` 조각 도착 시각(`ttft_mode="stream"`). tps = 출력 토큰 / (마지막 − 첫 조각). 토큰 수는 `usage` 가 있으면 그 값, 없으면 조각 수로 어림하고 `tokens_out_estimated=True`.
- 실패 처리: 연결 · 첫 조각 전 오류 → 비스트리밍 `chat()` 으로 다시(`reset("fallback")` 은 토큰을 하나라도 보낸 뒤에만). 세마포어 · 재시도는 `chat()` 과 같게.
- 취소: 호출자가 작업을 취소하면 `async with` 가 응답 스트림을 닫는다 → 서버 쪽 생성 중단(mlx_vlm.server 가 연결 끊김에 멈추는지는 T001 에서 확인).
- **T001 확인 (2026-12-16, 8085 qwen4 REAP25)**: `stream: true` + `stream_options.include_usage` 받음. 조각마다 `choices[0].delta.content`(+ `timings.predicted_per_second`), 마지막 조각은 `choices: []` 에 `usage`(prompt · completion · `prompt_tokens_details.cached_tokens`) · `timings`(prompt_ms · predicted_ms · predicted_per_second · cache_n), 끝 `data: [DONE]`. 긴 요청을 1.5초에 끊은 직후 짧은 요청이 0.22초(평소 0.55~0.70초) → 끊으면 생성이 멈춘다(간접 확인).
- **구현 메모**: 한자 고쳐 쓰기 호출은 흘리지 않는다 — 고친 답을 쓰기로 했을 때만 `reset("cjk")` + 고친 답 통째로(버릴 수 있는 답을 흘리면 reset 이 두 번 생김). `[cli].stream` 은 작업 규칙(새 기능 기본 끔)에 따라 기본 false. → 2026-12-17 사용자 결정으로 기본 true(스펙 FR-008 대로).

## 3. Generate 블록 (FR-004 · FR-006)
- `run(inp, on_token=None)` — 콜백이 있으면 `_chat` 이 `chat_stream` 을 쓴다.
- `_rewrite_foreign` 이 실제로 고쳐 쓰기를 할 때 호출 직전에 `on_reset("cjk")`. 고쳐 쓰기 호출도 흘린다.
- 나머지(근거 줄 떼기 · `_clean_citations` · `is_refusal` · `_collect_citations`)는 **바꾸지 않는다.**
- 콜백은 Generate 입력이 아니라 `contextvars` 로 넘긴다. 그러면 경로마다 `GenerateInput` 을 고치지 않아도 된다. AR-003 `VERSION_DECISION` 과 같은 방식이다.

## 4. Pipeline (FR-002 · FR-006)
- `ask(..., on_event=None)` → `EVENT_SINK` contextvar 에 넣고, 없으면 모든 emit 이 아무 일도 하지 않는다.
- `stage` 를 내는 곳: 라우팅 결정, `_retrieve`, analyze, Reason 라운드, `_generate`, `_apply_verify`.
- `_retry_refusal`: 재시도에 들어갈 때 `reset("refusal_retry")` + `stage(retry_refusal)`.
- `_apply_verify`: `should_regenerate` 일 때 `reset("verify")`. `mark` 면 `done` 의 `result["verify"]` 만.
- 거절 앞머리 붙들기는 **화면 쪽(StreamFilter)** 이 한다. 파이프라인은 지금처럼 끝에 `is_refusal` 로 판정하므로 동작이 바뀌지 않는다.

## 5. StreamFilter (FR-005 · FR-007)
SimpleRAG `StreamWriter(hold=0, soft=…, short=True)` 를 옮기고 AgenticRAG 용으로 셋을 더한다.
1. **근거 줄**: `evidence_line` 켬이면 첫 줄바꿈까지 붙듦. `근거:` 로 시작하면 버림, 아니면 내보냄.
2. **인용**: `[` 를 보면 `]` 또는 6자까지 붙듦 → `[E숫자]` 이고 숫자 > 근거 수면 지움.
3. **거절 앞머리**: 붙든 글이 `REFUSAL_TEXT` 의 앞부분과 같은 동안 붙듦. 어긋나면 한꺼번에 내보냄. 거절 문장을 다 채우면 "거절 후보"로 붙든 채 `done` · `reset` 을 기다림.
4. `reset(attempt)` → 상태를 비우고, 화면에는 사유별 구분선을 찍는다(`refusal_retry` 는 구분선 없이 진행 줄만. 앞 답이 화면에 안 나갔으므로).
5. `finish(final_answer)` → 지금까지 내보낸 글이 `final_answer` 의 앞부분이면 나머지만 찍는다. 아니면 `── 정리된 답 ──` 뒤에 `final_answer` 를 통째로 찍고 `mismatch` 로 센다(SC-002 시험에서 0 이어야 함).

## 6. CLI
- `run_ask` · `run_chat`: `stream` 이면 `on_event` 를 넘기고, 사건마다 출력한다.
  - `evidence` → 근거 목록 머리
  - `token` → `StreamFilter.write`
  - `stage` → 진행 줄(tty 면 `\r` 덮어쓰기)
  - `done` → `finish` + 지금 `print_result` 의 꼬리 부분(시간 · 경로 · 인용 · Verify 표시)
- `print_result` 를 "머리(근거) · 몸(답) · 꼬리(상세)"로 나눠 스트리밍 · 비스트리밍이 같은 꼬리를 쓰게 한다.
- Ctrl+C(US4): `chat` 은 질문 하나를 `asyncio.Task` 로 돌리고, SIGINT 에서 그 작업만 `cancel()` 한다. 대화 기록에 넣지 않는다.

## 7. 검증
| SC | 방법 |
|---|---|
| SC-001 | v2 20문항을 `ask` 스트리밍 · `--no-stream` 으로 각각 돌려 첫 글자 시각(CLI 가 찍은 시각을 `--timing-log` 로 남김) p50 비교 |
| SC-002 | `eval run --stream-check`(콜백으로 `StreamFilter` 를 돌려 화면 글을 모으고 `result["answer"]` 와 비교, 평가 AC 는 그대로) v2 100문항 auto |
| SC-003 | pytest 전체 + v2 1회 `eval run`(콜백 없음) |
| SC-004 | SC-002 run 의 AC 대 직전 기준, 문항 단위 다른 답 수 |
| SC-005 | 가짜 LLM 으로 거절 → 재시도, 한자 섞인 답, Verify fail(action=regenerate)을 강제해 사건 순서 · 최종 화면 확인 |

## 8. 결정
1. **사건 콜백 방식**(비동기 생성기 대신): `ask()` 의 반환 모양을 바꾸지 않으므로 평가 · MCP · 시험이 그대로다.
2. **화면용 정리와 최종 후처리 분리**: 흘리는 중에는 확실한 것만 지우고, 최종 답은 지금 함수로 만든다. 그래서 스트리밍 때문에 답 품질이 바뀌지 않는다.
3. **거절은 붙들고, 한자 · Verify 는 흘린 뒤 다시 쓴다**: 거절은 첫 문장으로 알 수 있고 재시도가 잦다(거절률 3~7%). 한자 섞임은 끝까지 봐야 알고 드물다. 그래서 둘의 처리를 다르게 했다.
4. **HTTP 는 이번 범위 밖**: 사건 모델 · `StreamFilter` 를 `arag_core` 에 두어 나중에 HTTP 서버가 그대로 쓴다.
