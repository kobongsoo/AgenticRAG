# Tasks: AR-003 판 상태 청크 메타와 현행 판 우선 검색

**MVP**: Phase 1~3(US1)

## Phase 1: Setup
- [x] T001 `[retrieve].version_filter="current"`, `[retrieve].version_today=""`, `[index].version_meta=true` — config/config.toml — 완료: `[index].version_meta`, `[retrieve].version_filter` · `version_today` 를 config/config.toml 에 넣음
- [x] T001a 판 필터를 시험하는 평가 설정(온톨로지 DB 사용)에 `version_today` 고정 날짜 — config/config.*.toml — 완료: 설정 파일을 따로 만들지 않고 `[eval.version_today] onto = "2026-12-01"` 로 평가셋별 고정 (evaluate.eval_version_overrides). 다른 실험용 config.*.toml 에는 넣지 않음

## Phase 2: Foundational
- [x] T002 시험 먼저: 판 묶기·valid_to 계산이 kgbuild 기존 결과와 같음 — tests/test_version_filter.py — 완료
- [x] T003 판 규칙을 공유 모듈로 이동 — packages/arag_extract/arag_extract/versions.py — 완료 (+ 판 상태 version_status, 문서 제목 판 키 document_version_key)
- [x] T004 kgbuild가 공유 모듈을 쓰게 변경(회귀: tests/test_kgbuild.py) — packages/arag_app/arag_app/kgbuild.py — 완료 (test_kgbuild 4개 그대로 통과)

## Phase 3: User Story 1 — 현행 판으로 답하기 (P1) 🎯 MVP
- [x] T005 [US1] 시험 먼저: current/as_of/all 필터 식, unknown 통과, 기준일 우선순위(질문 > version_today > graph.today > 오늘), 시행 전 판 제외, 고정 기준일이면 날짜를 바꿔도 같은 결과(SC-004) — tests/test_version_filter.py — 완료 (tests/test_version_filter.py 20개, 실제 MongoDB 필터 포함)
- [x] T006 [US1] 색인 시 문서 판 메타 계산·저장 — packages/arag_parse/arag_parse/indexer.py — 완료: document_extra 대신 색인 끝 refresh_version_meta 로 (판 계산 함수는 조립기가 넣음 — 블록 독립성 16.7). 새 청크는 null 자리를 먼저 가짐
- [x] T007 [US1] 인덱스 filter 필드 추가, 그룹 단위 메타 갱신 함수 — packages/arag_adapters/arag_adapters/mongo_store.py — 완료: ensure_schema/ensure_version_filter_fields, update_version_meta, version_filter_ready
- [x] T008 [US1] Retrieve 필터 조립(vector·text 두 갈래 모두) — packages/arag_retrieve/arag_retrieve/block.py — 완료: 블록은 version_date 를 넘기기만, 필터 식은 mongo_search (vector · text · hybrid), 세 갈래는 원본 갈래에만
- [x] T009 [US1] 조립기: 기준일 결정(우선순위)·resolve_as_of로 모드 결정, span·평가 행에 기준일과 출처 기록, 기본 설정에 고정 날짜면 시작 경고 — packages/arag_app/arag_app/pipeline.py — 완료: version_policy.py + pipeline._decide_version/_retrieve/_generate, version span, 평가 행 version, 운영 설정 고정 날짜 경고
- [x] T010 [US1] 평가 onto·v2·gov 재측정 → doc/판필터_202612xx.md
  - (2026-12-16) onto 끔 2회 · 켬 2회(2차 규칙) AC 0.657 대 0.649(흔들림 안), 옛 판 섞인 문항 10→0. v2 · gov 는 판 묶음 0 → 검색 100/100 같음으로 갈음. 보고서는 report/판필터_평가보고서_20261216.md

## Phase 4: User Story 2 — 근거 판 표시 (P2)
- [x] T011 [US2] 근거 줄에 시행일·상태 붙이기(tests/test_evidence_line.py 확장) — packages/arag_app/arag_app/pipeline.py — 완료: Evidence.version, format_evidence · citations · ask 출력 (시험은 test_version_filter.py — test_evidence_line.py 는 사용자 수정 중이라 건드리지 않음)

## Phase 5: User Story 3 — 증분 재계산 (P3)
- [x] T012 [US3] 시험 먼저: 새 판 추가·삭제 시 그룹 상태 갱신 — tests/test_version_filter.py — 완료
- [x] T013 [US3] prune_missing·index_file 후 그룹 재계산 — packages/arag_parse/arag_parse/indexer.py — 완료: Indexer.run 끝(prune 뒤)에 묶음 전체 재계산, 바뀐 문서만 씀. `versions --apply` 명령도 같은 함수

## Phase 6: Polish
- [x] T014 설계서 4.3절·6.2절 갱신, AR-004(타임라인) 통합 사실 기록 — Plan/AgenticRAG_설계서_20261130.md — 완료
