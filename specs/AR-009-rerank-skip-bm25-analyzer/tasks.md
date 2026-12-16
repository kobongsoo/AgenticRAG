# Tasks: AR-009 리랭커 생략 조건 · 한국어 BM25 분석기 비교

**MVP**: Phase 1~3(US1 측정 · US3 분석기 비교) — US2는 US1 관문 통과 시
**공수**: 약 4.5MD (US1 0.5 · US2 1.5 · US3 2.5)

## Phase 1: Setup
- [x] T001 **먼저** mongot(`mongodb-atlas-local`)에서 사용자 정의 nGram 분석기·multi 분석기 인덱스가 만들어지고 `$search`·`$rankFusion`에서 동작하는지 확인(안 되면 결정 5 2안) — tools/mongo_check/, doc/ 보고서 메모 → 1안 통과(사용자 정의 nGram · multi 분석기 모두 동작, 인덱스 개수 제한 없음). 기록은 보고서 4.1
- [x] T002 [P] 시험 DB `agentic_rag_bm25` 만들기(운영 DB 복사)와 시험 설정 — config/config.bm25.toml → 실제 이름 `agentic_rag_ar009`(sdp07 복사) · `agentic_rag_ar009_gov`(gov 복사). config.bm25.toml 대신 `--db` · `--override` 사용
- [x] T003 [P] spacing 평가 세트 20문항(띄어쓰기 8 · 고유명사·약어 6 · 조사·어미 3 · 오타 3, 정답 근거는 v2에서, Claude 작성 표시)과 `SET_NAMES`에 `spacing` 추가 — dataset/eval/evalset_spacing_v1.jsonl, packages/arag_app/arag_app/evaluate.py, config/config.toml `[eval].evalset_spacing`

## Phase 2: User Story 1 — 리랭커 끔 손실 측정 (P1) 🎯 MVP
- [x] T004 [US1] 검색 비교: `eval search --variants hybrid_1_1,hybrid_1_1+rerank`를 v2·mismatch·gov(`--db agentic_rag_gov`)·multi로
- [x] T005 [US1] 전체 평가: `eval run --override retrieve.use_rerank=false`(v2·gov·multi, mode auto) — AC·거절률·지연 p50/p90, obs에서 리랭커 ms와 답 전체 지연 중 비중
- [x] T006 [US1] 보고서 1절 + **판정 관문**(US2 진행/중단) — doc/리랭커생략_BM25분석기_실험_202612xx.md → 보고서는 `report/리랭커생략_BM25분석기_평가보고서_20261216.md` 2절. 관문: US2 진행

## Phase 3: User Story 3 — BM25 분석기 비교 (P1) 🎯 MVP
- [x] T007 [US3] 시험 먼저: 바이그램 생성(한글 구간만, 한 글자·영문·숫자 처리), Kiwi 형태소 필드, 변형별 인덱스 정의 JSON, `_text_stage` 변형별 질의 모양(compound.should + boost) — tests/test_text_variants.py
- [x] T008 [US3] 변형 인덱스 정의(ko_bigram, multi)와 `text_morph`·`text_bigram` 필드 생성 — packages/arag_adapters/arag_adapters/mongo_store.py, packages/arag_parse/arag_parse/indexer.py → 변형 정의는 `arag_adapters/text_variants.py`, 만들기는 `arag_app/text_variant_cmd.py`
- [x] T009 [US3] `_text_stage`가 `text_variant`·`text_weights`로 인덱스·경로·가중치 선택 — packages/arag_adapters/arag_adapters/mongo_search.py
- [x] T010 [US3] CLI `index-text-variant`(시험 DB에 인덱스·필드 추가), `eval search --variants`에 분석기 변형, 인덱스 크기·색인 시간 보고 — packages/arag_app/arag_app/cli.py, evaluate.py
- [x] T011 [US3] 측정: 변형 5개(nori · nori+bigram 0.3 · nori+bigram 0.5 · bigram · kiwi) × (BM25 단독 · 혼합 · 혼합+리랭커) × (v2 · mismatch · gov · spacing) → 전문 단독 · 혼합 · 혼합+리랭커 × v2 · mismatch · gov · spacing · multi
- [x] T012 [US3] SC-004 판정, 채택 시 전체 평가(`eval run` v2·gov) 1회로 AC 확인 → 보고서 3절 → kiwi 전체 평가 v2 0.833 (−0.010) · gov 0.758 (+0.018) 엇갈림 → Nori 유지

## Phase 4: User Story 2 — 리랭커 생략 규칙 (P2, US1 관문 통과 시)
- [x] T013 [US2] 시험 먼저: 규칙 4종 판정(합성 후보), 생략 시 RRF 순위 상위 rerank_top 사용, span 사유 기록 — tests/test_rerank_skip.py
- [x] T014 [US2] 갈래별 점수·순위 반환과 `eval search --dump-candidates`(candidates.jsonl) — packages/arag_adapters/arag_adapters/mongo_search.py, evaluate.py → 후보 파일 위치 `eval/runs/<이름>.candidates.jsonl`
- [x] T015 [US2] 리랭커 결정성 확인(20문항 두 번) 후 `eval rerank-sim`(규칙 × 문턱 그리드, 세트별 생략률·손실·절약 ms) — packages/arag_app/arag_app/evaluate.py, cli.py → 시뮬레이터는 `arag_app/rerank_sim.py`, 결정성: 리랭크 상위 10 같음 90/90
- [x] T016 [US2] `[retrieve.adaptive_rerank]`(기본 false)와 Retrieve 블록 생략 규칙, `rerank_skipped`·사유 span — packages/arag_retrieve/arag_retrieve/block.py, config/config.toml
- [x] T017 [US2] v2에서 문턱 고르고 gov·mismatch로 확인, 고른 규칙으로 전체 평가(SC-002·SC-003) → 보고서 2절 → SC-002 미달(gov 생략률 15% · AC −0.019, 생략 문항 손실 0) → 채택 안 함, 기본 끔

## Phase 5: Polish
- [x] T018 회귀: 기본 설정 v2 결과가 이전과 같음(SC-005), 기존 테스트 전부 → SC-005 같음, 297 통과
- [x] T019 설계서 4.3.5(분석기 비교 결과)·11.3-5(Kiwi 비교 완료 표시)·6.2(리랭커 생략) 갱신, 채택한 것만 config 주석 — Plan/AgenticRAG_설계서_20261130.md, config/config.toml → 설계서 4.3.1 · 4.3.5 · 6.2 · 11.3-5 갱신, config 주석은 측정 결과(채택 안 함) · 생략 값 0.01/1/1
- [x] T020 사용설명서: 분석기 변형·리랭커 생략 설정, 시험 DB 만드는 법(채택 시) — doc/ → `report/리랭커생략_BM25분석기_사용설명서_20261216.md`
