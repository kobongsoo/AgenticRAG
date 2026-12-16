# Implementation Plan: AR-005 OTel 내보내기와 RAGAS 지표

- **Spec**: `specs/AR-005-otel-ragas-export/spec.md` · **기준 커밋**: `49b25c0`

## Summary
`arag_adapters/obs.py`의 `MongoRecorder`를 감싸는 `TeeRecorder`(Mongo + OTel)를 만든다. OTel 쪽은 opentelemetry-sdk의 BatchSpanProcessor + OTLP HTTP exporter를 쓴다. 평가는 `eval run`이 문항별 근거 글을 결과에 저장하게 하고, **채점은 별도 명령 `eval ragas`**가 저장본을 읽어 답변 모델과 다른 로컬 채점 모델·로컬 임베딩(bge-m3-ko)으로 계산한다(`arag_app/ragas_eval.py`).

## Technical Context
- **Language/Version**: Python 3.11+
- **Primary Dependencies**: opentelemetry-sdk, opentelemetry-exporter-otlp-proto-http(선택 설치), ragas(선택 설치), 기존 `NoopRecorder`·`MongoRecorder` 인터페이스(start_run, end_run, span, event)
- **Storage**: 평가 결과 jsonl에 `evidence_texts` 열 추가(옛 결과와 호환), RAGAS 결과는 `eval/runs/<이름>.ragas.<채점모델>.jsonl/json`
- **Testing**: pytest — InMemorySpanExporter로 span 수·이름 검증, ragas는 가짜 LLM·가짜 임베딩으로 형식 검증, 자기 채점 거부, 외부 주소 차단(허용 목록 밖 요청이 오류인지)
- **Constraints**: 폐쇄망 — 외부 엔드포인트 기본값 없음, endpoint는 설정 필수

## Constitution Check
- [x] 설정: `[obs.otel]`, `[eval].save_evidence_text`, `[eval.ragas.judge]`(url·model·allow_self_judge), 임베딩은 기존 `[embed]` 재사용
- [x] 블록 분리: 기록기 포트(Recorder) 구현만 추가, 블록 코드는 수정 없음
- [x] obs: MongoDB 기록은 그대로(OTel은 추가 사본)
- [x] 평가: v2에서 RAGAS 기준선 1회 측정해 문서화

## Project Structure
```
packages/arag_adapters/arag_adapters/otel.py     # (신규) OtelRecorder, TeeRecorder
packages/arag_app/arag_app/pipeline.py           # from_config에서 recorder 조립 시 Tee 선택
packages/arag_app/arag_app/evaluate.py           # 결과 행에 evidence_texts 저장, report 에 RAGAS 열
packages/arag_app/arag_app/ragas_eval.py         # (신규) 저장본 읽기 → RAGAS 계산(채점 LLM·임베딩 래퍼, 자기 채점 검사, 외부 주소 차단)
packages/arag_app/arag_app/cli.py                # eval ragas --name … [--judge-config …], eval report 에 RAGAS 표시
config.toml                                      # [obs.otel]
docker/otel/docker-compose.yml                   # (신규) 개발용 수신기 예시: Jaeger 올인원(기본) + Collector(collector 프로필)
docker/otel/collector.yaml                       # (신규) Collector 설정: OTLP 받기 → debug 로그 + Jaeger로 전달
doc/관측_OTel_202612xx.md                        # Jaeger 보는 법, Langfuse 연동 안내(OTLP 주소·인증 헤더)
tests/test_otel_recorder.py                      # (신규)
tests/test_evaluate_ragas.py                     # (신규)
```

## Phase 0: Research
- **결정 1**: SDK 직접 사용(자동 계측 아님). **근거**: 단계 경계는 이미 recorder.span이 정의한다.
- **결정 2**: run_id를 trace 속성 `arag.run_id`로 넣어 MongoDB와 교차 조회.
- **결정 2a (3차)**: 화면은 만들지 않고 기존 도구를 쓴다. 개발용 기본 수신기 = **Jaeger 올인원**. **근거**: 컨테이너 하나로 OTLP 수신·저장·화면이 다 되어 시연·개발에 바로 쓴다. **대안**: Collector만 → 로그로만 확인, 그림 없음(선택 구성으로 남김). Langfuse → LLM 특화 화면은 좋지만 DB 등 여러 컨테이너가 필요해 개발 예시로 무거움(연동 안내만).
- **결정 3 (2차 수정)**: RAGAS 채점 LLM은 `[eval.ragas.judge]`의 OpenAI 호환 로컬 엔드포인트를 ragas LLM 래퍼로 연결한다. **답변 모델과 같으면 거부**(url·model 비교). **근거**: 같은 모델이 자기 답을 채점하면 후한 점수(자기 선호 편향). `[llm_small]`(Scout 0.8B)은 채점관으로 너무 작다. 후보: 27B 판. **대안**: 외부 API(GPT 등) → 폐쇄망·데이터 반출 불가(기각).
- **결정 4 (2차)**: 채점은 **평가 뒤 별도 단계**. **근거**: 평가 중 qwen4(8085) 단독 원칙, 답변 지연 측정이 채점 부하로 흔들리지 않게, 같은 답에 채점 모델만 바꿔 다시 채점할 수 있게. 이를 위해 결과 행에 최종 근거 글을 저장(문항당 수 KB, v2 100문항이면 수백 KB).
- **결정 5 (2차)**: RAGAS 임베딩은 `[embed]`(bge-m3-ko, A30 vLLM)를 ragas 임베딩 래퍼로 연결. 채점 동안 HTTP 요청을 허용 목록(judge url·embed url)으로 감싸, 라이브러리 기본값이 외부 API를 부르면 바로 오류가 나게 한다(폐쇄망 확인).
- **결정 6 (2차)**: 지표는 context precision·context recall·faithfulness 3개만(정답 문장 필요한 answer correctness 등은 제외). 거절 문항은 faithfulness 제외, 답 없음 문항은 recall 제외.

## Phase 1: Design
- **TeeRecorder.span(name, stage, kind)**: Mongo span과 OTel span을 함께 열고, `set(**fields)`를 양쪽에 반영(OTel은 스칼라·짧은 문자열만)
- **설정**
```toml
[obs.otel]
enabled = false
endpoint = "http://localhost:4318/v1/traces"
service_name = "agentic-rag"
headers = {}
```
- **채점 설정 예**
```toml
[eval]
save_evidence_text = true

[eval.ragas.judge]               # 답변 모델([llm])과 달라야 함
url = "http://127.0.0.1:<27B 서버 포트>/v1/chat/completions"
model = "<27B 모델 경로 — 서버 --model 값과 같게>"
allow_self_judge = false
```
- **개발용 compose 구성**
```yaml
# docker/otel/docker-compose.yml (예시)
services:
  jaeger:                                   # 기본 — OTLP 직접 수신 + 화면
    image: jaegertracing/all-in-one:<판 고정>
    environment: {COLLECTOR_OTLP_ENABLED: "true"}
    ports: ["16686:16686", "4318:4318"]      # 16686 = 화면, 4318 = OTLP HTTP
  collector:                                # 선택 — docker compose --profile collector up
    profiles: ["collector"]
    image: otel/opentelemetry-collector:<판 고정>
    volumes: ["./collector.yaml:/etc/otelcol/config.yaml:ro"]
    ports: ["4319:4318"]                    # 4319 로 받아 debug 로그 + jaeger:4318 로 전달
```
  - 기본 흐름: AgenticRAG → `http://localhost:4318/v1/traces`(Jaeger) → 브라우저 `http://localhost:16686`
  - Collector를 거쳐 보려면 `[obs.otel].endpoint = "http://localhost:4319/v1/traces"`
  - 폐쇄망: 이미지는 판을 고정하고 사내 레지스트리로 옮겨 두는 방법을 설명서에 적는다
- **Langfuse 연동 안내(설명서만)**: Langfuse의 OTLP 수신 주소(`…/api/public/otel/v1/traces`)를 `endpoint`에, 공개·비밀 키를 `headers`(Basic 인증)에 넣는다. Langfuse 설치는 범위 밖.
- **quickstart**: `docker compose -f docker/otel/docker-compose.yml up -d` → `enabled = true` → `ask "…"` → 브라우저 `http://localhost:16686`에서 trace 확인 → `eval run --set v2 --name r1`(8085 단독) → 채점 모델 서버 띄우기 → `eval ragas --name r1` → `eval report --name r1`

## Complexity Tracking
해당 없음(선택 의존성, 꺼져 있으면 import도 하지 않음).

## 위험과 대책
- opentelemetry 미설치 환경 → enabled=true인데 없으면 경고 후 Mongo만 기록.
- RAGAS 판정이 로컬 모델에서 불안정 → 지표는 참고용으로 표시, AC를 주 지표로 유지, 두 번 돌려 차이 확인(SC-005).
- ragas 판마다 LLM·임베딩 래퍼 API가 바뀜 → requirements에 ragas 판을 고정하고, 래퍼는 `ragas_eval.py` 한 곳에만 둔다.
- 채점 모델 서버와 평가 서버를 동시에 띄우면 메모리 부족 → 순서대로(평가 끝 → 8085 내리고 채점 서버 올림) 하도록 설명서에 적는다.
