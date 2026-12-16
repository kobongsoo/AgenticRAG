# 표준 관측 내보내기(OpenTelemetry) · RAGAS 지표 사용설명서 (AR-005)

- 작성일: 2026-12-16 · 기준 커밋: AgenticRAG `3e126e0` (+ AR-005 작업분, 커밋 전)
- 스펙: `specs/AR-005-otel-ragas-export/` (spec.md · plan.md · tasks.md)
- 평가 결과: [OTel_RAGAS_평가보고서_20261216.md](OTel_RAGAS_평가보고서_20261216.md)

---

## 1. 무엇인가

두 가지 기능입니다. 둘 다 **선택 설치 · 기본 끔**이라, 켜지 않으면 지금과 똑같이 돌고 관련 라이브러리를 import 하지도 않습니다.

| 기능 | 하는 일 | 언제 쓰나 |
|---|---|---|
| **OTel 내보내기** | MongoDB 실행 기록(`agentic_rag_obs` runs · spans)은 그대로 두고, 같은 질문 1건을 OpenTelemetry trace 1개로 Jaeger · Langfuse 같은 표준 추적 도구에 사본으로 보냄 | PoC 시연 · 고객 감사 대응에서 "어떤 단계를 거쳐 답을 만들었는지"를 표준 화면으로 보여 줄 때 |
| **RAGAS 지표** (`eval ragas`) | 평가(`eval run`)가 끝난 뒤 따로, 저장된 질문 · 답 · 근거 글 · 정답으로 context precision · context recall · faithfulness 를 계산. 채점은 답변 모델과 **다른** 로컬 모델 | 외부 제품(LightRAG 등)과 같은 척도로 비교할 때. 주 지표는 계속 AC |

구조 한눈에:

```
질문 ─ Pipeline ─ 기록기(TeeRecorder) ─┬─ MongoRecorder → MongoDB agentic_rag_obs (원본, 그대로)
                                       └─ OtelRecorder  → OTLP HTTP → Jaeger(16686 화면) / Collector / Langfuse

eval run (8085 단독) → eval/runs/<이름>.jsonl (+ evidence_texts)
     └─ (평가 끝난 뒤) eval ragas ─ 채점 LLM(예: 27B 8090) + [embed](A30 bge-m3-ko) ─ 그 밖의 주소는 차단
                                 → eval/runs/<이름>.ragas.<채점모델>[.<꼬리표>].jsonl / .json → eval report 의 "ragas"
```

---

## 2. 준비

### 2.1 선택 설치

```bash
cd /Volumes/데이터/project/AgenticRAG
uv pip install --python .venv/bin/python opentelemetry-sdk==1.46.1 opentelemetry-exporter-otlp-proto-http==1.46.1   # OTel
uv pip install --python .venv/bin/python ragas==0.4.4                                                               # RAGAS
```

또는 패키지 선택 묶음으로: `uv pip install -e "packages/arag_adapters[otel]"` · `uv pip install -e "packages/arag_app[ragas]"`.
판을 고정한 이유: ragas 는 판마다 LLM · 임베딩 래퍼 API 가 바뀝니다(래퍼는 `arag_app/ragas_eval.py` 한 곳에만 있음).

### 2.2 개발용 수신기 (Jaeger · Collector)

`docker/otel/` 에 예시가 있습니다.

| 파일 | 내용 |
|---|---|
| `docker-compose.yml` | Jaeger 올인원 `jaegertracing/jaeger:2.23.0`(기본, 화면 16686 · OTLP 4318) + Collector `otel/opentelemetry-collector:0.167.0`(`collector` 프로필, 바깥 4319) |
| `collector.yaml` | Collector 설정 — OTLP 받기 → `debug` 로그 + Jaeger(`otlp_http`) 전달 |
| `run-without-compose.sh` | `docker compose` 플러그인이 없는 환경(이 Mac 의 colima)용 — 같은 이미지 · 포트, 설정 파일은 `docker cp` 로 넣음 |

compose 가 있으면:

```bash
docker compose -f docker/otel/docker-compose.yml up -d                       # Jaeger 만
docker compose -f docker/otel/docker-compose.yml --profile collector up -d   # + Collector
```

이 Mac 처럼 compose 가 없으면 (실제로 돌린 명령):

```bash
bash docker/otel/run-without-compose.sh up
```

출력:

```
*Jaeger 켬 : 화면 http://localhost:16686 · OTLP http://localhost:4318/v1/traces
*Collector 켬 : OTLP http://localhost:4319/v1/traces (로그: docker logs arag-otel-collector)
```

- 끄기: `bash docker/otel/run-without-compose.sh down` → `*수신기 끔`
- Jaeger 만: `bash docker/otel/run-without-compose.sh jaeger`
- Jaeger 올인원은 메모리 저장입니다. 컨테이너를 다시 띄우면 기록이 사라집니다(시연 · 개발용).

### 2.3 RAGAS 채점 서버

채점 모델은 답변 모델(qwen4, 8085)과 **다른** 로컬 모델이어야 합니다. 검증에 쓴 것은 Qwen3.8-27B 4bit 입니다(HF 캐시에 있음, MTP 없이).

```bash
cd ~/mlx && source .venv/bin/activate
mlx_vlm.server --model mlx-community/Qwen3.8-27B-4bit --host 127.0.0.1 --port 8090 --prefill-step-size 256 --kv-bits 4
```

- **`--prefill-step-size 256 --kv-bits 4` 를 꼭 주세요.** 옵션 없이 띄웠을 때 8085(qwen4)와 함께 돌자 5문항째부터 `[METAL] Command buffer execution failed: Insufficient Memory` 로 27B 서버가 죽었습니다(그 뒤 모든 요청이 500). 이 두 옵션으로 다시 띄운 뒤에는 20문항(10문항 × 2회) 동안 메모리 오류 0건이었습니다.
- 처음 요청은 모델을 불러오는 동안 `{"detail":{"code":"model_loading",…}}` 를 돌려줍니다. 이 Mac 에서 처음엔 약 3~4분, 두 번째(파일 캐시) 띄울 땐 10초 안에 응답했습니다.
- 메모리: 8085(qwen4) + 8090(27B)를 함께 띄우면 여유 메모리가 75~86% → **14~28%** 로 줄었습니다(51GB Mac). 다른 큰 작업과 겹치지 않게 하고, 채점이 끝나면 8090 을 내립니다.
- **평가 중에는 띄우지 않습니다** — 평가는 8085 단독 원칙(답변 지연 측정이 흔들리지 않게). 평가가 끝난 뒤 띄우고 채점합니다.

채점 설정은 `config/ragas_judge_qwen38.toml` 에 따로 두었습니다(`--judge-config` 로 줌, 이 파일에서는 `[eval.ragas.judge]` 만 읽음):

```toml
[eval.ragas.judge]
url = "http://127.0.0.1:8090/v1/chat/completions"
model = "mlx-community/Qwen3.8-27B-4bit"   # 서버 --model 값과 글자까지 같게
allow_self_judge = false
concurrency = 1
timeout_sec = 600
max_tokens = 2048
```

---

## 3. 빠르게 시작

### 3.1 OTel — 질문 하나를 Jaeger 에서 보기

1. 수신기 켜기: `bash docker/otel/run-without-compose.sh up` (2.2)
2. `config/config.toml` 의 `[obs.otel]` 에서 `enabled = true` (또는 `config/config.local.toml` 에 같은 절을 적어 이 컴퓨터에서만 켬)
3. 질문:

```bash
.venv/bin/python -m arag_app ask --mode auto "부장 출장 숙박비 한도는?"
```

출력 (앞부분):

```
*OTel 내보내기 켬:http://localhost:4318/v1/traces (서비스 agentic-rag, level summary, 준비 0.08초)
{"run_id": "r_20261216_043316_83b44f7b3aed", "kind": "ask", "status": "ok", "total_ms": 11227}
*질문:부장 출장 숙박비 한도는?
*답:질문에서 국내 또는 해외 출장인지 명시되지 않았으므로, 별표1(국내)과 별표2(해외) 모두 안내드립니다. …
*호출:{'jev': 18, 'qwen_large': 1, 'qwen_small': 2, 'embed': 1, 'rerank': 1, …}
*경로:complex 유형:single …
```

- 첫 줄이 나오면 OTel 이 켜진 것입니다. `run_id` 가 MongoDB `runs._id` 이고, Jaeger 에서도 같은 값을 `arag.run_id` 속성으로 찾습니다.

4. 브라우저 `http://localhost:16686` → 왼쪽 **Service** 에서 `agentic-rag` → (특정 질문만 보려면) **Attributes** 칸에 `arag.run_id=r_20261216_043316_83b44f7b3aed` → **Find Traces**

![Jaeger 검색 — trace 1개, span 22개, 11.2초](images/OTel_RAGAS_사용설명서_20261216/01_jaeger_검색.jpg)

검색 결과: trace 1개, span 22개(뿌리 `arag.ask` 1 + 단계 · 모델 호출 21), 11.2초. 줄을 누르면 단계별 막대 그림이 열립니다.

![Jaeger trace — 단계별 막대](images/OTel_RAGAS_사용설명서_20261216/02_jaeger_trace.jpg)

- 맨 위 `arag.ask` 가 질문 전체, 그 아래 `version` · `analyze_query`(Jev 판정) · `retrieve`(`embed.batch` · `rerank`) · `analyze` · `summarize`(`qwen_small.chat` 2회) · `aggregate` · `reason` · `generate`(`qwen_large.chat`) · `verify` 순서입니다.
- 막대를 누르면 속성(`arag.stage`, `arag.service_ms`, `arag.tokens_in`, `arag.target.model` …)이 보입니다. 뿌리 span 에는 `arag.counts.jev = 18`, `arag.counts.qwen_large = 1`, `arag.timings_ms.total` 등이 있습니다.

### 3.2 RAGAS — 평가 → 채점 → 보고

```bash
# ① 평가 (8085 단독) — 결과 줄에 근거 글(evidence_texts)이 저장됨
.venv/bin/python -m arag_app eval run --set v2 --mode auto --limit 20 --name ar005_v2a20
# ② 채점 서버 (평가가 끝난 뒤) — 2.3
# ③ 채점 (같은 채점 모델로 두 번 → 안정성 비교)
.venv/bin/python -m arag_app eval ragas --name ar005_v2a20 --judge-config ragas_judge_qwen38.toml --limit 10 --tag r1
.venv/bin/python -m arag_app eval ragas --name ar005_v2a20 --judge-config ragas_judge_qwen38.toml --limit 10 --tag r2
# ④ 보고 — AC 옆에 "ragas" 로
.venv/bin/python -m arag_app eval report --name ar005_v2a20
```

③ 1회차 출력 (실제):

```
*RAGAS 채점:ar005_v2a20 10문항 → …/eval/runs/ar005_v2a20.ragas.qwen3.8-27b-4bit.r1.jsonl
*채점 모델:mlx-community/Qwen3.8-27B-4bit @ http://127.0.0.1:8090/v1/chat/completions (자기 채점 False)
*임베딩:bge-m3-ko @ http://10.10.4.10:18002/v1/embeddings
*허용 주소:['127.0.0.1', '10.10.4.10']
*임베딩 연결 확인:{'ok': True, 'dim': 1024}
	[1/10] A001 P=1.0 R=1.0 F=0.875 152.4초 (경과 2.5분)
	[2/10] A002 P=1.0 R=1.0 F=1.0 54.4초 (경과 3.4분)
	…
	[10/10] A010 P=0.5 R=0.6667 F=0.6667 124.8초 (경과 15.3분)
*RAGAS 끝:919.4초, 채점 요청 62회, 막은 외부 연결 0건 → …/eval/runs/ar005_v2a20.ragas.qwen3.8-27b-4bit.r1.json
{
  "item_count": 10,
  "context_precision": 0.8533,
  "context_recall": 0.9333,
  "faithfulness": 0.9208,
  "null_count": 0,
  "judge_model": "mlx-community/Qwen3.8-27B-4bit",
  "self_judge": false,
  "blocked_requests": 0,
  "aborted": false
}
```

2회차(`--tag r2`)는 앞 결과(r1)와 평균 차이를 자동으로 비교해 요약에 넣습니다 — 이번엔 `"stability_max_diff": {"context_precision": 0.0, "context_recall": 0.0, "faithfulness": 0.0}`(SC-005 의 0.03 을 넘으면 `[warn]… 평균 차이가 0.03 를 넘음` 경고).

④ `eval report` 에서는 기존 지표 끝에 이렇게 붙습니다:

```
  "ragas": {
    "qwen3.8-27b-4bit.r1": {"item_count": 10, "context_precision": 0.8533, …, "context_recall": 0.9333, …, "faithfulness": 0.9208, …, "null_count": 0, "judge_model": "mlx-community/Qwen3.8-27B-4bit", "self_judge": false, …},
    "qwen3.8-27b-4bit.r2": {…}
  }
```

아래는 처음 3문항 시험 채점(`--limit 3 --tag try3`, 서버를 옵션 없이 띄웠을 때) 출력입니다:

```
*RAGAS 채점:ar005_v2a20 3문항 → …/eval/runs/ar005_v2a20.ragas.qwen3.8-27b-4bit.try3.jsonl
*채점 모델:mlx-community/Qwen3.8-27B-4bit @ http://127.0.0.1:8090/v1/chat/completions (자기 채점 False)
*임베딩:bge-m3-ko @ http://10.10.4.10:18002/v1/embeddings
*허용 주소:['127.0.0.1', '10.10.4.10']
*임베딩 연결 확인:{'ok': True, 'dim': 1024}
	[1/3] A001 P=1.0 R=1.0 F=0.875 173.3초 (경과 2.9분)
	[2/3] A002 P=1.0 R=1.0 F=1.0 68.5초 (경과 4.0분)
	[3/3] A003 P=1.0 R=1.0 F=0.1667 147.2초 (경과 6.5분)
*RAGAS 끝:389.1초, 채점 요청 20회, 막은 외부 연결 0건 → …/eval/runs/ar005_v2a20.ragas.qwen3.8-27b-4bit.try3.json
{
  "item_count": 3,
  "context_precision": 1.0,
  "context_recall": 1.0,
  "faithfulness": 0.6806,
  …
  "null_count": 0,
  "judge_model": "mlx-community/Qwen3.8-27B-4bit",
  "self_judge": false,
  "blocked_requests": 0
}
```

읽는 법:
- `P` = context precision(근거 글 중 정답에 쓸모 있는 글이 앞에 있는 정도), `R` = context recall(정답 문장이 근거 글로 뒷받침되는 비율), `F` = faithfulness(답의 주장 문장이 근거 글로 뒷받침되는 비율). 모두 0~1, 높을수록 좋음.
- `허용 주소` 밖으로 나가려는 연결은 막히고 `막은 외부 연결 n건` 으로 셉니다. `임베딩 연결 확인` 은 `[embed]` 로컬 서버로 한 번 보내 본 결과입니다.
- 문항당 채점에 1~3분 걸렸습니다(27B, Mac). 시간은 4장 · 평가보고서 참고.

---

## 4. 사용법 자세히

### 4.1 설정 키

| 키 | 기본값 | 뜻 | 예 |
|---|---|---|---|
| `[obs.otel].enabled` | `false` | OTel 내보내기 켜기. 끄면 opentelemetry 를 import 하지 않음 | `enabled = true` |
| `[obs.otel].endpoint` | `"http://localhost:4318/v1/traces"` | OTLP HTTP 수신 주소. 외부 기본 주소 없음(폐쇄망) | Collector 경유 `"http://localhost:4319/v1/traces"` |
| `[obs.otel].service_name` | `"agentic-rag"` | 수신기 화면의 서비스 이름 | `"agentic-rag-poc"` |
| `[obs.otel].headers` | `{}` | OTLP 요청 머리글(인증) | `{ Authorization = "env:LANGFUSE_OTEL_AUTH" }` |
| `[obs].level` | `"summary"` | (기존 키) OTel 원문 포함 여부도 이것을 따름 | 아래 표 |
| `[eval].save_evidence_text` | `true` (설정에 없어도 켬) | `eval run` 결과 줄에 최종 근거 글 저장. 끄면 그 결과로는 `eval ragas` 를 못 돌림 | `false` |
| `[eval.ragas.judge].url` · `model` | 없음(빈 값) | 채점 LLM (OpenAI 호환 로컬). 비우면 `eval ragas` 거부 | 2.3 |
| `[eval.ragas.judge].allow_self_judge` | `false` | 답변 모델과 같아도 돌림 (결과에 `self_judge: true`) | `true` |
| `[eval.ragas.judge].concurrency` | `1` | 동시에 채점할 문항 수 | Mac 한 대면 1 |
| `[eval.ragas.judge].timeout_sec` · `max_tokens` | `300` · `2048` | 채점 요청 제한 시간 · 응답 최대 토큰 | `600` · `2048` |

`[obs].level` 에 따른 OTel 내용:

| level | 내보내는 것 |
|---|---|
| `off` | 질문 1건 = 뿌리 span 1개만 (단계 span 없음) |
| `summary` | + 단계 · 모델 호출 span. 속성은 숫자 · 짧은 값만 — 질문 · 답 · 질의 · 프롬프트 · 문장 목록 같은 원문은 **넣지 않음**(목록은 `….count` 개수만) |
| `full` | + 원문 글 (값마다 4KB 로 자름) |

실제 확인(summary): 3.1 의 trace 22개 span 속성 어디에도 질문 글 "숙박비" 가 들어 있지 않았습니다.

### 4.2 `eval ragas` 옵션

| 옵션 | 뜻 | 예 |
|---|---|---|
| `--name` | 평가 이름 (`eval/runs/<이름>.jsonl`) | `--name ar005_v2a20` |
| `--judge-config` | 채점 설정 파일. 이름만 주면 `config/` 안에서 찾음 (`--config` 와 같은 규칙). 없으면 지금 설정의 `[eval.ragas.judge]` | `--judge-config ragas_judge_qwen38.toml` |
| `--tag` | 결과 파일 꼬리표. 같은 채점 모델로 다시 돌릴 때 구분 + 앞 결과와 평균 차이 비교(SC-005) | `--tag r2` |
| `--limit` | 앞에서 N문항만 | `--limit 10` |

지표 계산 규칙:

| 문항 | context precision · recall | faithfulness |
|---|---|---|
| 답 있음 · 답함 | 계산 | 계산 |
| 답 있음 · 거절 | 계산 | 뺌 (`refused`) |
| 답 없음(U 문항) | 뺌 (`unanswerable` — 정답이 '문서에 없음') | 답했으면 계산, 거절이면 뺌 |
| 근거 글 0개 | 뺌 (`no_context`) | 뺌 |
| 옛 결과 줄(근거 글 없음) | 뺌 (`no_evidence_text`) | 뺌 |
| 채점 모델 응답이 형식에 안 맞음(3회 시도 뒤) | 그 지표만 `null`, `….null` · `null_count` 로 셈 | 같음 |
| 채점 서버 5xx · 시간초과 | 10초 쉬고 한 번 더. 그래도 실패면 `null` | 같음 |
| 연달아 3문항이 서버 오류뿐 | 채점을 멈추고 남은 문항은 `"aborted": true`, 종료 코드 **1** | 같음 |

요약 파일의 `context_recall.n` = 실제로 계산한 문항 수, `.skipped` = 뺀 이유별 수, `.null` = 채점 실패 수입니다.

### 4.3 거부되는 경우 (종료 코드 2) — 실제 출력

채점 설정이 비어 있을 때 (`config.toml` 기본):

```bash
.venv/bin/python -m arag_app eval ragas --name base; echo "exit=$?"
```
```
[error]eval ragas=>채점 모델이 없음 — 설정 [eval.ragas.judge] 에 url · model 을 적거나 --judge-config 를 주세요
{ "error": "no_judge" }
exit=2
```

채점 모델이 답변 모델(`[llm]` qwen4 8085)과 같을 때:

```
[error]eval ragas=>채점 모델이 답변 모델과 같음(자기 채점) — judge /Volumes/데이터/model/qwen4-35b-a3b-reap25-ssd @ http://127.0.0.1:8085/v1/chat/completions / 답변 [llm] /Volumes/데이터/model/qwen4-35b-a3b-reap25-ssd @ http://127.0.0.1:8085/v1/chat/completions
	다른 모델을 [eval.ragas.judge] 에 적으세요 (꼭 같은 모델로 하려면 allow_self_judge = true — 보고서에 "자기 채점" 표시)
{ "error": "self_judge" }
```

- 주소(호스트 · 포트 · 경로, `localhost` = `127.0.0.1`) **또는** 모델 이름 중 하나만 같아도 자기 채점으로 봅니다.

AR-005 이전 평가 결과(근거 글 없음):

```bash
.venv/bin/python -m arag_app eval ragas --name base --judge-config ragas_judge_qwen38.toml
```
```
[error]eval ragas=>근거 글 없음 — AR-005 전 결과입니다. eval run 을 다시 돌리세요 (/Volumes/데이터/project/AgenticRAG/eval/runs/base.jsonl)
{ "error": "no_evidence_text" }
```

ragas 가 설치되지 않았을 때: `[error]eval ragas=>ragas 가 설치되지 않음 (…) — 평가 결과는 그대로입니다` + 설치 명령, 종료 코드 2 (시험 `test_ragas_not_installed` 로 확인).

### 4.4 폐쇄망 — 외부 주소 차단

`eval ragas` 는 채점하는 동안 **채점 서버 · `[embed]` 서버의 호스트만** 연결을 허용합니다. `socket.getaddrinfo`(이름 찾기)와 `socket.connect`(연결)를 잠시 바꿔 끼우는 방식이라 httpx · requests · openai 클라이언트 · asyncio 어느 것을 쓰든 막힙니다. ragas 사용 통계도 `RAGAS_DO_NOT_TRACK=true` 로 끕니다(혹시 나가도 위에서 막힘).

실제 확인 — 같은 허용 목록(`127.0.0.1`, `10.10.4.10`)에서 일부러 통계를 켜고 외부 요청을 보낸 결과:

```
허용 [embed] A30: 1024 차원
OpenAI 임베딩(httpx): 막힘 — ConnectError: 허용 목록 밖 주소로 나가는 연결을 막음:api.openai.com
ragas 사용 통계(requests): 막힘 — ConnectionError: HTTPSConnectionPool(host='t.explodinggradients.com', port=443): …
ragas 기본 OpenAIEmbeddings: 막힘 — APIConnectionError: Connection error.
막힌 시도: [{'host': 'api.openai.com', 'at': 'getaddrinfo'}, {'host': 't.explodinggradients.com', 'at': 'getaddrinfo'}, …]
```

- 막힌 시도는 요약 파일 `blocked` 목록과 `blocked_requests` 수에 남습니다. 실제 채점 실행에서는 0건이었습니다.
- 임베딩: ragas 0.4.4 의 세 지표는 임베딩을 쓰지 않습니다. 그래도 라이브러리 기본값(OpenAI 임베딩)을 찾지 않도록 `[embed]` 래퍼를 끼워 두고, 채점 전에 한 번 불러 연결을 확인합니다(`임베딩 연결 확인:{'ok': True, 'dim': 1024}`).

### 4.5 OTel 세부 동작

| 항목 | 동작 |
|---|---|
| run ↔ trace | run 1건 = trace 1개. 뿌리 span 이름 `arag.<kind>` (`arag.ask` · `arag.eval` · `arag.index`) |
| 단계 span | `recorder.span(name, stage, kind)` 와 같은 이름 · 부모 관계. 모델 호출(`kind="model"`)은 CLIENT span |
| 교차 조회 | 모든 span 에 `arag.run_id` (= MongoDB `runs._id`, `spans.run_id`) |
| 속성 | `span.set(**fields)` → `arag.<키>`. dict 는 한 단계만 펼침(`arag.counts.jev`), 목록은 `….count` |
| 보내기 | BatchSpanProcessor(별도 스레드, 1초마다 · 512개씩, 대기 상한 16384). 질문 경로는 큐에 넣기만 |
| 수신기 장애 | 답변 그대로, `[warn]OTel 내보내기 실패 — 수신기 주소를 확인하세요 (답변에는 영향 없음, 실패 n건)` 한 줄. 닫을 때 남은 span 은 버림 |
| opentelemetry 미설치 + enabled | `[warn]attach_otel=>[obs.otel].enabled 인데 opentelemetry 가 없어 MongoDB 에만 기록` 후 계속 |
| `--no-obs` | MongoDB · OTel 모두 기록 안 함 |

수신기가 죽어 있을 때 실제 출력 (`endpoint` 를 아무도 안 받는 4399 로):

```
*OTel 내보내기 켬:http://127.0.0.1:4399/v1/traces (서비스 agentic-rag, level summary, 준비 0.08초)
[warn]OTel 내보내기 실패 — 수신기 주소를 확인하세요 (답변에는 영향 없음, 실패 4건)
{"run_id": "r_20261216_043501_51eac7516168", "kind": "ask", "status": "ok", "total_ms": 2172}
[warn]OTel 수신기에 못 보낸 span 4건 이상을 버리고 닫음
*답:경조휴가 신청 시 제출해야 하는 서류는 **휴가원 1부**입니다. [E1]
```

- 답 · 시간(2.2초)은 정상과 같았고, 프로세스 전체는 3.3초에 끝났습니다.

### 4.6 Collector 를 거쳐 보내기

`endpoint = "http://localhost:4319/v1/traces"` 로 질문하면 Collector 로그에 span 묶음이 찍히고, 같은 trace 가 Jaeger 에도 보입니다.

```bash
docker logs arag-otel-collector 2>&1 | grep Traces
```
```
… info	Traces	{… "otelcol.component.id": "debug", … "resource spans": 1, "spans": 4}
… info	Traces	{… "otelcol.component.id": "debug", … "resource spans": 1, "spans": 3}
```

- span 마다 속성까지 보려면 `collector.yaml` 의 `verbosity: basic` 을 `detailed` 로.

### 4.7 Langfuse 연동 (안내만 — 설치는 범위 밖)

Langfuse 는 OTLP 를 받습니다. 주소와 Basic 인증 머리글만 바꾸면 됩니다.

```toml
[obs.otel]
enabled = true
endpoint = "https://<langfuse 주소>/api/public/otel/v1/traces"
headers = { Authorization = "env:LANGFUSE_OTEL_AUTH" }   # 비밀값은 파일에 쓰지 않음
```

```bash
export LANGFUSE_OTEL_AUTH="Basic $(printf '%s' 'pk-lf-…:sk-lf-…' | base64)"   # 공개키:비밀키
```

- `env:이름` 은 설정을 읽을 때 환경변수 값으로 바뀝니다(`config.py` resolve_env).
- Langfuse 는 DB 등 여러 컨테이너가 필요해 개발용 예시에는 넣지 않았습니다. 이 연동은 실제 Langfuse 로는 확인하지 않았습니다.

### 4.8 폐쇄망 설치 — 이미지 옮기기

```bash
docker pull jaegertracing/jaeger:2.23.0 && docker pull otel/opentelemetry-collector:0.167.0
docker save -o otel-images.tar jaegertracing/jaeger:2.23.0 otel/opentelemetry-collector:0.167.0
# (사내로 옮긴 뒤)
docker load -i otel-images.tar
```

사내 레지스트리를 쓰면 `docker tag` · `docker push` 후 `docker-compose.yml` · `run-without-compose.sh` 의 이미지 이름을 바꿉니다.

---

## 5. 결과물

| 무엇 | 어디 | 형식 |
|---|---|---|
| OTel trace | 수신기 (Jaeger 메모리 · Langfuse 등) | OTLP. 서비스 `agentic-rag`, 속성 `arag.*` |
| MongoDB 기록 | `agentic_rag_obs` runs · spans · stage_metrics | 그대로 (바뀐 것 없음) |
| 평가 결과 근거 글 | `eval/runs/<이름>.jsonl` 의 `evidence_texts` | 문항마다 근거 글 목록 (v2 20문항에서 문항당 약 4.5KB) |
| RAGAS 문항별 | `eval/runs/<이름>.ragas.<채점모델>[.<꼬리표>].jsonl` | `{"id","type","context_precision","context_recall","faithfulness","skipped","failed","seconds","judge_model"}` |
| RAGAS 요약 | `eval/runs/<이름>.ragas.<채점모델>[.<꼬리표>].json` | RagasRun: `eval_name, judge{url,model}, embed{url,model,check}, self_judge, started_at, finished_at, elapsed_sec, item_count, null_count, judge_calls, judge_format_retries, blocked, allowed_hosts, summary, stability` |
| 보고 | `eval report --name <이름>` 의 `"ragas": {"<채점모델>[.<꼬리표>]": {…요약…}}` | AC(`"ac"`) 옆 |

`<채점모델>` 은 모델 이름의 마지막 조각을 소문자로 바꾼 것입니다(`mlx-community/Qwen3.8-27B-4bit` → `qwen3.8-27b-4bit`). 채점 모델을 바꿔 다시 돌리면 파일이 따로 생깁니다.

---

## 6. 문제 해결 (검증하다 만난 것)

| 증상 | 원인 · 고치는 법 |
|---|---|
| `docker: unknown command: docker compose` | compose 플러그인이 없음(이 Mac). `bash docker/otel/run-without-compose.sh up` 을 쓰거나 `brew install docker-compose` |
| Collector 가 `error mounting "/Volumes/…/collector.yaml" … not a directory` 로 안 뜸 | colima 가 외장 디스크(`/Volumes/…`)를 VM 에 공유하지 않음. `run-without-compose.sh` 는 `docker cp` 로 넣어 해결 |
| Collector 로그 `The batch processor is deprecated` · `"otlphttp" alias is deprecated` | 0.167.0 기준으로 `collector.yaml` 을 고침(batch 빼고 `otlp_http`). 지금 설정은 경고 0 |
| Jaeger `/api/traces` 가 404 | Jaeger v2 는 `/api/v3/traces` (OTLP JSON). 화면은 그대로 16686 |
| Jaeger 화면 검색이 `invalid query: min and max start time are required` | 주소에 `start`/`end` 없이 들어온 경우. **Find Traces** 를 한 번 누르면 됨 |
| 수신기가 죽었을 때 `Transient error … retrying` 이 여러 줄 | OTLP 라이브러리 경고. 라이브러리 로그를 ERROR 이상만 보이게 하고 우리 경고 한 줄로 바꿈 |
| 채점 중 `HTTPStatusError: Server error '500 Internal Server Error'` 가 이어지고 서버 로그에 `[METAL] … Insufficient Memory` | 27B 서버가 GPU 메모리 부족으로 죽음(8085 와 함께 돌 때). 8090 을 내리고 `--prefill-step-size 256 --kv-bits 4` 로 다시 띄움. 이제는 3문항 연달아 서버 오류면 `[error]eval ragas=>채점 서버 오류가 3문항 연달아 나서 멈춤` 으로 멈추고 종료 코드 1 |
| `eval ragas` 첫 요청이 오래 걸림 / `model_loading` | 27B 서버가 모델을 불러오는 중(약 3~4분). 서버에 짧은 요청을 보내 응답이 올 때까지 기다린 뒤 채점 |
| `FileNotFoundError: 'ragas_judge_qwen38.toml'` | (고침) `--judge-config` 도 이름만 주면 `config/` 에서 찾음 |

---

## 7. 검증 기록 (2026-12-16)

| 무엇 | 명령 | 결과 |
|---|---|---|
| 단위 시험 전체 | `.venv/bin/python -m pytest tests -q` | **231 passed** (기존 211 + 새 20) |
| OTel 시험 | `tests/test_otel_recorder.py` | 8개 — trace 1 · span 이름 · 부모 · run_id · 원문 숨김 · off · 4KB · 오류 · 수신기 중단 · 꺼짐이면 import 안 함 |
| RAGAS 시험 | `tests/test_evaluate_ragas.py` | 12개 — 자기 채점 · 설정 없음 · 옛 결과 · 미설치 · 제외 규칙 · 외부 차단 · 채점 · 파일 형식 · null · 꼬리표 · 근거 글 저장 · 서버가 죽으면 멈춤 |
| OTel 실제 ask | 3.1 (Jaeger 4318) | trace 1개, span 22 (자식 21 = MongoDB spans 21, 이름 같음, 이름별 시간 합 차이 최대 0.51ms), 원문 없음 |
| Collector 경유 | 4.6 (4319) | Collector debug 로그에 span 찍힘, Jaeger 에도 trace |
| 수신기 중단 | 4.5 (4399) | 답 정상, 경고 한 줄, 종료 3.3초 |
| 지연 부담 | 평가보고서 2장 | 질문당 기록 부담 p50 0.10 → 0.46ms (SC-001 50ms 이하) |
| RAGAS 거부 3종 | 4.3 | 종료 코드 2 |
| 외부 주소 차단 | 4.4 | 4건 모두 막힘, 허용 A30 임베딩만 통과 |
| RAGAS 실측 | 3.2 · 평가보고서 | v2 앞 10문항 × 2회, 27B 채점: P 0.853 · R 0.933 · F 0.921, 두 번 차이 0.0, null 0, 차단 0 |
