# Feature Specification: 표준 관측 내보내기(OpenTelemetry)와 RAGAS 지표

- **Feature ID**: AR-005 · **폴더**: `specs/AR-005-otel-ragas-export/`
- **작성일**: 2026-12-16 · **상태**: Draft
- **기준 커밋**: AgenticRAG `49b25c0`
- **입력**: 백로그 AR-005(근거: LightRAG의 RAGAS 평가·Langfuse 추적 통합)
- **검토 반영**: obs(MongoDB runs·spans·stage_metrics)가 이미 있으므로 **기록기에 OTel 내보내기를 덧붙이는 방식**으로 한다. RAGAS 판정 LLM은 외부 API가 아니라 로컬 모델로 한다. 공수 3~4MD 유지.
- **검토 반영(2026-12-16, 2차)**: RAGAS를 세 가지로 고친다. ① **채점 모델은 답변 모델과 다른 모델**로 둔다(같은 모델이 자기 답을 채점하면 점수가 후해지는 자기 선호 편향). 채점 모델은 `[eval.ragas.judge]`에 따로 적고, 답변 모델(`[llm]`)과 같으면 실행을 거부한다(`allow_self_judge = true`로만 허용, 보고서에 표시). ② **채점은 평가가 끝난 뒤 따로 돌리는 단계**(`eval ragas --name …`)로 한다. 평가 중에는 qwen4(8085)를 단독으로 쓴다는 원칙을 지키고, 답변 시간과 채점 시간이 섞이지 않게 한다. 이를 위해 `eval run`이 문항별 근거 글을 결과에 저장한다. ③ RAGAS가 임베딩을 쓸 때 외부 API를 찾지 않도록 **로컬 임베딩 서버(`[embed]`, bge-m3-ko)**에 연결한다. 외부 주소로 나가는 요청은 막는다(폐쇄망). 작업량 3~4MD → **4MD**.
- **검토 반영(2026-12-16, 3차)**: 추적 **화면(UI)은 만들지 않는다**. 단계별 막대 그림은 Jaeger·Langfuse에 원래 있는 화면을 쓰고, AR-005 범위는 표준 형식(OTLP)으로 내보내는 데까지다(자체 화면은 AR-006 웹 콘솔). 다만 개발·PoC 시연에서 바로 그림을 볼 수 있도록 개발용 compose 예시에 **Jaeger 올인원**(OTLP를 직접 받고 브라우저 화면 제공)을 기본으로 넣는다. 중계형 OpenTelemetry Collector(화면 없음, 로그로 확인)는 선택 구성으로 남기고, Langfuse는 무거워(DB 등 여러 컨테이너) 연동 방법만 안내한다.

## 용어: 수신기
AgenticRAG가 OTLP로 보낸 추적 데이터를 **받는 서버 프로그램**. 두 종류가 있다.

| 종류 | 예 | 화면 | AR-005에서 |
|---|---|---|---|
| 수신 + 저장 + 화면 | **Jaeger 올인원**, Langfuse | 있음 | Jaeger = 개발용 compose 기본, Langfuse = 연동 안내만 |
| 중계형 | OpenTelemetry Collector | 없음(로그·다른 곳으로 전달) | compose 선택 구성(`collector` 프로필) |

## User Scenarios & Testing

### User Story 1 — 질문 실행 흐름을 표준 추적 도구에서 보기 (Priority: P1)
운영자가 자가호스팅 Langfuse(또는 Jaeger 등 OTLP 수신기)에서 질문 하나의 단계별 span(Analyze-Query → Retrieve → … → Verify), 걸린 시간, Jev·LLM 호출 수를 본다.

**Why this priority**: 고객·감사 대응과 PoC 시연에서 "어떻게 답을 만들었는지"를 표준 화면으로 보여 줄 수 있다. 웹 콘솔(AR-006) 없이도 가시성을 얻는다.

**Independent Test**: 개발용 compose로 Jaeger 올인원을 띄우고 `[obs.otel].enabled = true`로 질문 1개 실행 → Jaeger 화면(`http://localhost:16686`)에서 서비스 `agentic-rag`의 trace 1개, span 수 = MongoDB spans 수, 단계 이름·시간이 같다.

**Acceptance Scenarios**:
1. **Given** OTel이 켜져 있고, **When** 질문을 처리하면, **Then** run 1개가 trace 1개, 각 단계 span이 자식 span으로 같은 이름·시간으로 내보내진다.
2. **Given** OTLP 수신기가 죽어 있으면, **When** 질문을 처리하면, **Then** 답변은 지연 없이 나가고 내보내기 실패는 경고 로그로만 남는다.
3. **Given** `level = "summary"`, **When** 내보내면, **Then** 프롬프트·응답 원문은 span 속성에 들어가지 않는다(개인정보 보호).
4. **Given** Jaeger 화면에서 trace를 열면, **Then** span 속성 `arag.run_id`로 MongoDB runs의 같은 실행을 찾을 수 있다.
5. **Given** compose `collector` 프로필로 Collector를 함께 띄우면, **When** 질문을 처리하면, **Then** Collector 로그에 span이 찍히고 같은 trace가 Jaeger로도 전달된다.

### User Story 2 — 평가에서 RAGAS 지표 함께 보기 (Priority: P2)
개발자가 평가(`eval run`)를 마친 뒤 **따로** `eval ragas --name <평가 이름>`을 돌리면, 저장된 질문·답·근거 글·정답으로 context precision, context recall, faithfulness를 계산하고, `eval report`에서 기존 AC 옆에 본다. 채점은 답변 모델과 **다른** 로컬 모델이 한다.

**Why this priority**: 외부 제품(LightRAG 등)과 같은 척도로 비교할 수 있다.

**Acceptance Scenarios**:
1. **Given** `eval run --set v2 --name r1`이 끝난 결과, **When** `eval ragas --name r1`을 돌리면, **Then** 결과 파일 옆에 `r1.ragas.jsonl`(문항별)·`r1.ragas.json`(평균)이 생기고 `eval report --name r1`에 RAGAS 3지표가 AC 옆에 나온다.
2. **Given** ragas 패키지가 없으면, **When** `eval ragas`를 돌리면, **Then** 설치 안내를 내고 종료 코드 2로 끝난다(평가 결과는 그대로).
3. **Given** `[eval.ragas.judge]`의 모델·주소가 평가에 쓴 `[llm]`과 같으면, **When** `eval ragas`를 돌리면, **Then** "채점 모델이 답변 모델과 같음(자기 채점)" 오류로 거부한다. `allow_self_judge = true`면 돌리되 보고서 머리에 "자기 채점 — 참고만"을 표시한다.
4. **Given** 근거 글이 저장되지 않은 옛 평가 결과(AR-005 이전), **When** `eval ragas`를 돌리면, **Then** "근거 글 없음 — eval run을 다시 돌리세요"로 거부한다.
5. **Given** 채점 중, **When** RAGAS가 임베딩을 부르면, **Then** `[embed]` 로컬 서버로만 가고, 그 밖의 주소로 나가려는 요청은 오류로 막힌다(시험에서 외부 주소 차단 확인).
6. **Given** 같은 평가 결과에 다른 채점 모델로 다시 돌리면, **Then** 결과 파일에 채점 모델 이름이 남아 서로 구분된다(`r1.ragas.<채점모델 짧은 이름>.json`).

### Edge Cases
- obs `level = "off"`면 OTel도 run 단위만 내보낸다.
- span 속성 크기 제한(값 4KB) 초과 시 잘라서 보낸다.
- 평가셋에 정답 근거 문서가 없는 문항(답 없음)은 context recall을 계산하지 않는다.
- 답을 거절한 문항(refused)은 faithfulness를 계산하지 않고 따로 센다.
- 채점 모델이 형식에 맞지 않는 응답을 내면 그 문항·지표만 비우고(`null`) 계속한다. 비운 수를 보고서에 적는다.
- 채점은 평가 서버(8085)가 아닌 다른 서버를 쓰므로, 평가와 동시에 돌려도 되지만 권장 순서는 평가 → 채점이다.

## Requirements

### Functional Requirements
- **FR-001**: 시스템은 `MongoRecorder`가 만드는 run·span을 OpenTelemetry trace·span으로도 내보내야 한다(OTLP HTTP).
- **FR-002**: 시스템은 내보내기를 비동기 배치로 처리해 답변 경로를 막지 않아야 한다.
- **FR-003**: 시스템은 span 속성에 단계 이름, stage, 시간, Jev·LLM 호출 수, 상태, 모델 이름을 넣고, 원문 텍스트는 `level = "full"`일 때만 넣어야 한다.
- **FR-004**: 시스템은 `[obs.otel]` 설정(enabled, endpoint, service_name, headers)으로 켜고 끌 수 있어야 하고 기본은 꺼짐이어야 한다.
- **FR-005**: 시스템은 RAGAS를 평가와 분리된 명령 `eval ragas --name <평가 이름> [--judge-config <설정>]`으로 제공해야 한다. 채점 LLM은 `[eval.ragas.judge]`(url·model, OpenAI 호환 로컬)로 받고 기본값을 두지 않는다(반드시 적어야 함).
- **FR-005a**: 시스템은 채점 모델이 평가에 쓴 답변 모델(`[llm]`의 url·model)과 같으면 거부해야 한다. `allow_self_judge = true`일 때만 허용하고 보고서에 표시한다.
- **FR-005b**: 시스템은 `eval run`에서 문항별 최종 근거 글(`evidence_texts`)을 결과 jsonl에 저장해야 한다(`[eval].save_evidence_text = true`, 기본 켬). RAGAS는 이 저장본만 읽고 검색·답변을 다시 하지 않는다.
- **FR-005c**: 시스템은 RAGAS의 임베딩을 `[embed]` 로컬 서버(OpenAI 호환 `/v1/embeddings`)에 연결하고, 채점 중 `[eval.ragas.judge]`·`[embed]` 밖의 주소로 가는 HTTP 요청을 막아야 한다.
- **FR-006**: 시스템은 RAGAS 결과를 평가 결과 옆 파일(`<이름>.ragas.<채점모델>.jsonl/json`)에 저장하고, `eval report`에 AC 옆 참고 지표로 표시해야 한다(채점 모델 이름·비운 문항 수 함께).

### Key Entities
- **OtelExporter**: endpoint, service_name, batch, 실패 카운터
- **RagasScore**: item_id, context_precision, context_recall, faithfulness, judge_model, skipped_reason?
- **RagasRun**: eval_name, judge{url, model}, embed{url, model}, self_judge(bool), started_at, finished_at, item_count, null_count

### Success Criteria
- **SC-001**: OTel을 켜도 문항당 p50 지연 증가가 50ms 이하다.
- **SC-002**: OTLP 수신기 중단 상황에서 답변 실패 0건.
- **SC-003**: v2 100문항 RAGAS 계산이 30분 안에 끝난다(평가와 분리된 단계, 채점 모델 기준).
- **SC-004**: 채점 중 외부 주소로 나간 요청 0건(차단 시험).
- **SC-005**: 같은 평가 결과·같은 채점 모델로 두 번 돌린 RAGAS 평균의 차이가 지표별 0.03 이하(로컬 채점 안정성 확인, 넘으면 보고서에 경고).

## Assumptions
- 고객사 설치 시 Jaeger·Langfuse 같은 추적 도구는 선택 구성요소이고, 없으면 OTel을 끈다. 추적 도구의 화면·설치·운영은 AR-005 범위 밖이다.
- 개발용 compose의 Jaeger 올인원은 메모리 저장이라 재시작하면 기록이 사라진다(시연·개발용). 운영 보관이 필요하면 고객사 추적 도구 쪽에서 저장소를 정한다.
- 채점 모델 후보는 답변 모델(qwen4)과 다른 로컬 모델이다. 예: 27B 판(`config/config.qwen38.toml`의 서버). 운영 `[llm_small]`(Scout 0.8B)은 너무 작아 채점관으로 쓰지 않는다.
- RAGAS는 참고 지표이고, 주 지표는 계속 AC다.
