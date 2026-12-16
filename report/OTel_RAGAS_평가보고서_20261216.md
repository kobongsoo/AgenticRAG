# OTel 내보내기 · RAGAS 지표 평가보고서 (AR-005)

- 측정일: 2026-12-16 · 기준 커밋 AgenticRAG `3e126e0` + AR-005 작업분(커밋 전)
- 사용법: [OTel_RAGAS_사용설명서_20261216.md](OTel_RAGAS_사용설명서_20261216.md)

## 한 줄 결론

- **OTel**: 켜도 질문당 기록 부담이 **+0.36ms**(p50, SC-001 50ms 이하 충족), 수신기가 죽어도 답변 실패 0(SC-002 충족), Jaeger 의 trace 1개 · span 수 · 이름 · 시간이 MongoDB spans 와 같았습니다. 채택 가능(기본 끔 유지).
- **RAGAS**: 답변 모델(qwen4)과 다른 27B 로 v2 앞 10문항을 두 번 채점 — **context precision 0.853 · context recall 0.933 · faithfulness 0.921**, 두 번의 평균 차이 **0.000**(SC-005 충족), 외부 연결 0건(SC-004 충족). 다만 Mac 27B 채점은 문항당 평균 92~122초라 **v2 100문항은 약 2.5~3.4시간**으로 SC-003(30분)은 **충족하지 못합니다**.

---

## 1. 조건

| 항목 | 값 |
|---|---|
| 평가셋 | v2 앞 20문항으로 `eval run`(A001~A020), RAGAS 는 그중 앞 10문항(A001~A010: single 4 · multi 2 · reasoning 3 · 멀티턴 2 포함, 답 없음 문항 없음) |
| 평가 경로 | `--mode auto` (운영과 같음), 색인 DB `agentic_rag_sdp07`(운영, 읽기만) |
| 답변 모델 | qwen4-35b-a3b-reap25-ssd, 8085 (평가 동안 단독) |
| 채점 모델 | `mlx-community/Qwen3.8-27B-4bit`, Mac `mlx_vlm.server` 0.8.3, 8090, `--prefill-step-size 256 --kv-bits 4`, thinking 끔, temperature 0 |
| 임베딩 | `[embed]` bge-m3-ko (A30 `10.10.4.10:18002`) — 세 지표는 임베딩을 안 쓰므로 연결 확인 1회만 |
| 라이브러리 | ragas 0.4.4 (`ragas.metrics.collections`: ContextPrecisionWithReference · ContextRecall · Faithfulness), opentelemetry-sdk 1.46.1 |
| 수신기 | Jaeger `jaegertracing/jaeger:2.23.0` (4318 · 16686), Collector `otel/opentelemetry-collector:0.167.0` (4319) — colima, compose 없이 `run-without-compose.sh` |
| 설정 | `config/config.toml` + `config/ragas_judge_qwen38.toml`(`--judge-config`). OTel 은 설정 파일을 바꾸지 않고 확인용 스크립트에서 `[obs.otel].enabled = true` 만 켜 cli `run_ask` 를 그대로 부름 |

---

## 2. OTel 결과

### 2.1 Jaeger 와 MongoDB 대조 (SC: span 수 = MongoDB spans)

질문 `부장 출장 숙박비 한도는?` (`ask --mode auto`, run_id `r_20261216_043316_83b44f7b3aed`, complex 경로, 11.2초):

| 항목 | Jaeger (`/api/v3/traces`) | MongoDB `agentic_rag_obs` |
|---|---|---|
| trace | 1개 | runs 1건 |
| 자식 span 수 | 21 (+ 뿌리 `arag.ask`) | spans 21 |
| span 이름 분포 | 같음 (`jev.batch` 6 · `qwen_small.chat` 2 · 그 밖 1씩 13종) | 같음 |
| 이름별 걸린 시간 합 차이 | 최대 **0.51ms** | — |
| 뿌리 속성 | `arag.run_id` 같음, `arag.counts.jev` 18 · `arag.counts.qwen_large` 1 · `arag.timings_ms.total` 11226.9 | — |
| 원문(질문 글) 들어감 | 없음 (`level = summary`) | — |

### 2.2 지연 부담 (SC-001)

기록기만 따로 잼 — 질문 1건 = span 21개(실제 ask 와 같은 수), 300회 반복, OTel 은 실제 Jaeger(4318)로 보냄:

| 기록기 | 질문당 p50 | p90 |
|---|---|---|
| MongoDB 만 (기존) | 0.103ms | 0.112ms |
| MongoDB + OTel | 0.462ms | 0.508ms |
| **증가** | **+0.36ms** | +0.40ms |

- 6600 span 모두 보냄(실패 0). 대기 상한을 기본 2048 에서 16384 로 올린 뒤 값입니다 — 기본값일 때는 몰아서 보낼 때 2304개만 가고 나머지는 버려졌습니다.
- 실제 ask 의 LLM 시간(2~11초) 흔들림이 수백 ms 라, 실제 질문 on/off 비교로는 이 차이를 볼 수 없어 기록기만 쟀습니다.

### 2.3 수신기 중단 (SC-002)

`endpoint` 를 아무도 안 받는 4399 로 두고 `ask --mode simple "경조휴가 신청할 때 내야 하는 서류는?"`:

| 항목 | 값 |
|---|---|
| 답 | 정상 (`휴가원 1부`) |
| 질문 처리 시간 | 2172ms (같은 질문 4318 정상일 때 2140~2933ms) |
| 알림 | `[warn]OTel 내보내기 실패 … (답변에는 영향 없음, 실패 4건)` 한 줄 |
| 프로세스 종료까지 | 3.3초 (고치기 전 7.8초 — 닫을 때 재시도로 늦어지던 것을 '마지막이 실패면 남은 것 버림'으로 고침) |

### 2.4 Collector 경유

4319 로 질문 → Collector debug 로그에 `"spans": 4`, `"spans": 3` … 묶음이 찍히고 Jaeger 에도 같은 trace. 경고 0 (batch 프로세서 · `otlphttp` 별칭 폐기 경고를 설정에서 없앤 뒤).

---

## 3. RAGAS 결과

### 3.1 전체 (10문항, 같은 채점 모델로 2회)

| 지표 | r1 | r2 | 차이 | 계산 문항 | null |
|---|---|---|---|---|---|
| context precision | 0.8533 | 0.8533 | 0.000 | 10 | 0 |
| context recall | 0.9333 | 0.9333 | 0.000 | 10 | 0 |
| faithfulness | 0.9208 | 0.9208 | 0.000 | 10 | 0 |

| 실행 | 걸린 시간 | 채점 요청 | 형식 재요청 | 막은 외부 연결 | 종료 코드 |
|---|---|---|---|---|---|
| r1 | 919.4초 (문항당 평균 91.9초) | 62 | 0 | 0 | 0 |
| r2 | 1215.2초 (문항당 평균 121.5초) | 62 | 0 | 0 | 0 |

같은 평가 결과 · 같은 채점 모델에서 문항별 점수까지 모두 같았습니다(temperature 0). 시간 차이(r2 가 30% 느림)는 같은 Mac 에서 다른 작업과 겹친 영향으로 보이며 원인은 확인하지 않았습니다.

### 3.2 문항별

| id | 유형 | 근거 수 | P | R | F | 풀이 |
|---|---|---|---|---|---|---|
| A001 | single | 6 | 1.0 | 1.0 | 0.875 | |
| A002 | single | 1 | 1.0 | 1.0 | 1.0 | |
| A003 | multi(멀티턴) | 4 | 1.0 | 1.0 | 1.0 | |
| A004 | reasoning | 3 | 0.333 | 0.667 | 0.667 | 근거 앞 두 개가 방해 문서(청탁금지법 사례집), 정답 근거(경조사 지원기준)가 세 번째 → precision 낮음. 답(합계 50만원)은 정답과 같지만 F 0.667 |
| A005 | single | 2 | 1.0 | 1.0 | 1.0 | |
| A006 | single | 1 | 1.0 | 1.0 | 1.0 | |
| A007 | multi(멀티턴) | 6 | 0.7 | 1.0 | 1.0 | |
| A008 | reasoning | 1 | 1.0 | 1.0 | 1.0 | |
| A009 | single | 6 | 1.0 | 1.0 | 1.0 | |
| A010 | reasoning | 2 | 0.5 | 0.667 | 0.667 | 답은 정답(2만원 초과라 그대로는 안 됨)과 같은 결론, 정답에 없는 안내("별도 기안 후 사업부장 전결")가 더 붙어 있음 |

- 계산형(reasoning) 문항 A004 · A010 은 답이 정답과 같은 결론인데도 faithfulness 가 0.667 이었습니다. 어느 문장이 '뒷받침 안 됨'으로 판정됐는지는 결과 파일에 남기지 않아 확인하지 못했습니다(문장별 판정 저장은 다음 할 일). AC 와 함께 봐야 합니다.
- 이번 20문항 평가의 AC 는 재지 않았습니다(Claude 판정 단계 생략). 같은 평가 결과로 RAGAS 와 AC 를 나란히 놓는 비교는 하지 않았습니다.

### 3.3 실패했던 첫 시도 (기록)

- 27B 서버를 옵션 없이 띄우고 채점하자 5문항째부터 Metal GPU 메모리 부족(`kIOGPUCommandBufferCallbackErrorOutOfMemory`)으로 서버가 죽었고, 그 뒤 r1 의 6~10번, r2 전체가 500 오류로 빈 값이 되었습니다(그때 결과는 버리고 scratchpad 로 옮김).
- 대책 두 가지: ① 서버를 `--prefill-step-size 256 --kv-bits 4` 로 다시 띄움 → 20문항 동안 메모리 오류 0. ② `eval ragas` 가 5xx · 시간초과는 한 번 더 시도하고, 3문항 연달아 서버 오류뿐이면 멈추고 종료 코드 1(시험 추가).
- 옵션 없이 돌린 3문항 시험(try3)에서 A003 의 faithfulness 가 0.1667 이었고, KV 4비트 서버에서는 1.0 이었습니다. 서버 설정(KV 양자화)이 판정을 바꿀 수 있다는 뜻이라, **채점 결과를 비교할 때는 채점 서버 옵션도 같게** 맞춰야 합니다. 원인은 따로 확인하지 않았습니다.

### 3.4 외부 연결 차단 (SC-004)

- 실제 채점 2회: `blocked = []` (0건).
- 같은 허용 목록(`127.0.0.1`, `10.10.4.10`)에서 일부러 통계를 켜고 외부 요청 → OpenAI 임베딩(httpx) · ragas 사용 통계(requests) · ragas 기본 `OpenAIEmbeddings` · ragas `track()` **4건 모두 이름 찾기 단계에서 막힘**, A30 임베딩(1024차원)만 통과.

### 3.5 100문항 시간 추정 (SC-003)

| 근거 | 문항당 | 100문항 |
|---|---|---|
| r1 | 91.9초 | 약 2.6시간 |
| r2 | 121.5초 | 약 3.4시간 |

30분 안에 끝내려면 문항당 18초 이하여야 합니다. Mac 27B(디코드 약 11 tok/s, 문항당 요청 약 6회)로는 어렵습니다. 선택지: 채점을 A30 같은 GPU 서버의 모델로 옮기기(`[eval.ragas.judge].url` 만 바꾸면 됨, 허용 목록은 자동), `concurrency` 를 올릴 수 있는 서버 쓰기, 또는 v2 일부 문항만 채점.

---

## 4. 한계 · 다음 할 일

- RAGAS 는 10문항 · 답 있음 문항만. 답 없음(U) · 거절 문항의 제외 규칙은 단위 시험으로만 확인했습니다.
- v2 100문항 RAGAS 기준선(T012 원래 계획)은 시간 때문에 하지 않았습니다 — GPU 채점 서버가 생기면 재야 합니다.
- RAGAS 와 AC 를 같은 결과로 나란히 본 비교 없음.
- 문장별 판정(어느 주장이 근거 없음으로 나왔는지)을 결과 파일에 남기지 않음 — 낮은 점수의 원인을 보려면 필요.
- `docker-compose.yml` 은 이 Mac 에 compose 가 없어 실행해 보지 못했고, 같은 구성을 `run-without-compose.sh` 로 확인했습니다.
- Langfuse 연동은 안내만, 실제 Langfuse 로는 확인하지 않았습니다.

## 5. 재현 방법

```bash
cd /Volumes/데이터/project/AgenticRAG
# 평가 (8085 단독, 3.1분)
.venv/bin/python -m arag_app eval run --set v2 --mode auto --limit 20 --name ar005_v2a20
# 채점 서버 (평가 뒤)
cd ~/mlx && source .venv/bin/activate && mlx_vlm.server --model mlx-community/Qwen3.8-27B-4bit --host 127.0.0.1 --port 8090 --prefill-step-size 256 --kv-bits 4
# 채점 2회 (15.3분 · 20.3분)
.venv/bin/python -m arag_app eval ragas --name ar005_v2a20 --judge-config ragas_judge_qwen38.toml --limit 10 --tag r1
.venv/bin/python -m arag_app eval ragas --name ar005_v2a20 --judge-config ragas_judge_qwen38.toml --limit 10 --tag r2
.venv/bin/python -m arag_app eval report --name ar005_v2a20
# OTel
bash docker/otel/run-without-compose.sh up
# config/config.toml [obs.otel] enabled = true 후
.venv/bin/python -m arag_app ask --mode auto "부장 출장 숙박비 한도는?"
```

## 6. 결과 파일

| 무엇 | 위치 |
|---|---|
| 평가 결과 (근거 글 포함) | `eval/runs/ar005_v2a20.jsonl` (20줄, 근거 글 문항당 약 4.5KB) |
| RAGAS 문항별 · 요약 | `eval/runs/ar005_v2a20.ragas.qwen3.8-27b-4bit.r1.jsonl` / `.r1.json`, `.r2.jsonl` / `.r2.json` |
| 실패했던 첫 시도 · 3문항 시험 | `/private/tmp/claude-501/s/946105619569/scratchpad/ragas_old/` (임시 폴더) |
| 채점 로그 | `…/scratchpad/ragas_run2.log`, 27B 서버 로그 `…/scratchpad/judge8090_b.log` (임시) |
| OTel 실행 기록 | MongoDB `agentic_rag_obs` runs · spans (run_id `r_20261216_043316_83b44f7b3aed` 등), Jaeger 메모리(컨테이너 `arag-jaeger`, 다시 띄우면 사라짐) |
| Jaeger 화면 캡처 | `report/images/OTel_RAGAS_사용설명서_20261216/` |
