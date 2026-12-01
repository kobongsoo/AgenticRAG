# jev_server

Jev-Style 2B v4 GGUF(Q4_K_M) 판단 모델을 감싼 얇은 HTTP 서버. A30 서버(10.10.4.10) 도커에서 포트 18012 로 돈다.

- 설계: `Plan/AgenticRAG_설계서_20261130.md` 4.4.2 · 4.4.3
- 실행 방법: `doc/A30_컨테이너_실행_20261201.md`
- 파일: `app.py` (FastAPI 서버), `Dockerfile` (`agentic-jev:cu124` = `decide-llama:cu124` + fastapi · uvicorn)

| 경로 | 요청 | 응답 |
|---|---|---|
| `GET /health` | – | `{status, quant, load_s, queue, decided}` |
| `POST /v1/decide` | `{state, question, options: null \| {"A": "…"}}` | `{probabilities, input_tokens, ms}` |
| `POST /v1/decide/batch` | `{items: [ … ]}` (최대 256건) | `{results: [ … ], count, ms}` — 실패한 건은 `{error}` |

- yes/no 는 `probabilities = {"true": p, "false": 1-p}`, 다중선택은 보기 키별 확률.
- `ms` 는 서버 안 모델 계산 시간(큐 대기 제외). 워커 1개, 요청은 서버 안 큐로 먼저 온 순서대로 처리.
- 모델 폴더의 `jev_style_decision_gguf.JevStyleDecisionGGUF(model_dir, quant, binary)` 를 그대로 부른다 (Decide `bench/run_bench.py` 의 `JevGGUF` 와 같은 방식).
