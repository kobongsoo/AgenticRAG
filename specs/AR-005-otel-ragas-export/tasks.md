# Tasks: AR-005 OTel 내보내기와 RAGAS 지표

**MVP**: Phase 1~3(US1)

## Phase 1: Setup
- [x] T001 `[obs.otel]` 설정 추가(기본 끔), `[eval].save_evidence_text = true`, `[eval.ragas.judge]` 틀(값 비움) — config/config.toml
- [x] T002 [P] 선택 의존성 안내(opentelemetry, ragas 판 고정), 평가 → 채점 순서·서버 교대 안내 — README.md
- [x] T003 [P] 개발용 수신기 compose 예시: Jaeger 올인원(기본, 화면 16686·OTLP 4318) + Collector(`collector` 프로필, 4319 → debug 로그 + Jaeger 전달), 이미지 판 고정 — docker/otel/docker-compose.yml, docker/otel/collector.yaml

## Phase 2: Foundational
- [x] T004 시험 먼저: InMemorySpanExporter로 run 1 = trace 1, span 이름·부모 관계 — tests/test_otel_recorder.py

## Phase 3: User Story 1 — 표준 추적 (P1) 🎯 MVP
- [x] T005 [US1] OtelRecorder·TeeRecorder 구현(배치, 실패 무시, 속성 잘라내기, level별 원문 포함 여부) — packages/arag_adapters/arag_adapters/otel.py
- [x] T006 [US1] 조립기에서 recorder 선택 — packages/arag_app/arag_app/pipeline.py
- [x] T007 [US1] 수신기 중단 시 답변 영향 없음 시험 — tests/test_otel_recorder.py
- [x] T008 [US1] 지연 측정(OTel on/off p50·p90) — doc/관측_OTel_202612xx.md
- [x] T008a [US1] Jaeger 화면 확인(trace 1개·span 수 = MongoDB spans·arag.run_id로 교차 조회) 캡처와 보는 법, Collector 경유 확인, Langfuse 연동 안내(주소·인증 헤더) — doc/관측_OTel_202612xx.md

## Phase 4: User Story 2 — RAGAS (P2)
- [x] T009 [US2] 시험 먼저: 가짜 LLM·가짜 임베딩으로 RagasScore 계산·저장 형식, 자기 채점 거부·allow_self_judge 표시, 근거 글 없는 옛 결과 거부, 외부 주소 차단, 거절·답 없음 문항 제외 — tests/test_evaluate_ragas.py
- [x] T010 [US2] eval run 결과 행에 evidence_texts 저장(옛 결과 호환) — packages/arag_app/arag_app/evaluate.py
- [x] T010a [US2] ragas_eval.py: 저장본 읽기, 채점 LLM·임베딩([embed]) 래퍼, 허용 목록 밖 요청 차단, 결과 파일 쓰기 — packages/arag_app/arag_app/ragas_eval.py
- [x] T011 [US2] `eval ragas --name … [--judge-config …]` 명령, `eval report`에 RAGAS 열(채점 모델·비운 수) — packages/arag_app/arag_app/cli.py
- [x] T012 [US2] v2 RAGAS 기준선 측정(8085로 평가 → 27B로 채점, 두 번 돌려 안정성 SC-005) — doc/관측_OTel_202612xx.md

## Phase 5: Polish
- [x] T013 설계서 15장(관측성)에 OTel 내보내기 절 추가 — Plan/AgenticRAG_설계서_20261130.md

## 진행 기록 (2026-12-16)
- 구현 · 시험 끝, 커밋 전. pytest 231 통과(기존 211 + test_otel_recorder 8 + test_evaluate_ragas 12).
- 문서 위치: plan 의 `doc/관측_OTel_202612xx.md` 대신 `report/OTel_RAGAS_사용설명서_20261216.md`(T008a · Langfuse 안내 · Jaeger 캡처) · `report/OTel_RAGAS_평가보고서_20261216.md`(T008 지연 · T012 RAGAS 실측)로 씀.
- T001: `[eval.ragas.judge]` 틀은 config/config.toml 에, 실측용 27B 채점 설정은 config/ragas_judge_qwen38.toml(`--judge-config`). config/ 는 아직 커밋 전이라 새 키는 모두 코드 기본값으로도 동작.
- T003: 이 Mac 은 docker compose 플러그인이 없어 같은 구성을 `docker/otel/run-without-compose.sh` 로 띄워 확인(compose 파일 자체는 이 Mac 에서 실행해 보지 못함).
- T012: v2 100문항이 아니라 v2 앞 10문항(auto)으로 두 번 채점 — 27B 가 문항당 1~3분이라 100문항은 SC-003(30분)을 넘음(평가보고서 참고).
