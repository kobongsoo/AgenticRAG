# Tasks: AR-013 KoPub-VDR 페이지 검색 평가 (1단계)

- **기준 커밋**: `c3b806c` · **작성일**: 2026-12-17 · **상태**: 구현 · 평가 끝 (2026-12-17, verify.md)
- T022: 별도 '세 갈래 검색 사용설명서' 대신 `report/KoPubVDR_페이지검색_사용설명서_20261217.md` 를 새로 씀 (README 4.3 에서 링크)
- **MVP**: Phase 1~3 (US1 페이지 Recall) — US1 만으로 공개셋 수치를 얻어 독립 검증 가능
- **공수**: 2~3MD ([P] = 다른 파일이라 병렬 가능). 2단계(페이지 이미지 갈래)는 이 작업 범위 밖

## Phase 1: Setup
- [x] T001 [P] `dataset/KoPub_VDR/` 이 git 제외인지 확인, 아니면 추가 — .gitignore
- [x] T002 [P] `[eval]` 에 `evalset_kopub = "dataset/eval/evalset_kopub_v1.jsonl"` · `kopub_db = "agentic_rag_kopub"`, `[eval.kopub]`(page_ks = [1,3,5], page_match = "any"), `[index.acl]` 에 `"dataset/KoPub_VDR" = ["all"]`, `# [bong][2026-12-xx] AR-013` 주석 — config/config.toml
- [x] T003 KoPub-VDR 원본 받기 → `dataset/KoPub_VDR/_raw/` (위치·라이선스는 spec [NEEDS CLARIFICATION] 1 답에 따름)

## Phase 2: Foundational
- [x] T004 시험 먼저: `page_hits` — 단일 쪽 · 여러 쪽 청크(page_from≠page_to) · 페이지 없는 청크 · 정답 여러 쪽(any) · 다른 문서 같은 쪽 번호 비적중 · k=1/3/5 — tests/test_kopub_eval.py
- [x] T005 `page_hits(item, hits, ks, path_by_doc_id, doc_prefix)` → `{"page_recall@k":0|1, "first_page_rank", "pageless"}` (-in/-out 주석) — packages/arag_app/arag_app/kopub.py

## Phase 3: User Story 1 — 페이지 Recall 수치 얻기 (P1) 🎯 MVP
- [x] T006 [US1] 시험 먼저: 가짜 원본 3문항으로 `import_kopub` — 평가셋 줄 모양 · 유형 매핑 · 정답 문서 없는 문항 누락 집계 · `--limit-docs` — tests/test_kopub_eval.py
- [x] T007 [US1] `import_kopub(src, out_docs, out_evalset, limit_docs)` — 원본 형식 흡수는 앞단 함수 하나, PDF 복사, 요약 dict 반환 — packages/arag_app/arag_app/kopub.py
- [x] T008 [US1] 시험 먼저: `gold_pages` 없는 v2 문항이면 `score_hits` 결과 키가 기존과 똑같음(회귀), kopub 문항이면 page 키 추가 — tests/test_kopub_eval.py
- [x] T009 [US1] `SET_NAMES` 에 "kopub", `load_items` 분기(`evalset_kopub`), `score_hits` 가 `gold_pages` 있을 때 `page_hits` 결과 병합, `run_search_compare` 요약에 `page_recall@k` · 유형별 `page_recall@3.<type>` · `pageless_hits` — packages/arag_app/arag_app/evaluate.py
- [x] T010 [US1] `--set kopub` 일 때 DB 이름이 `[eval].kopub_db`(또는 `_smoke` 접미사)가 아니면 거부, 종료 코드 2 — packages/arag_app/arag_app/evaluate.py
- [x] T011 [US1] CLI `eval kopub-import` + `--src · --limit-docs` — packages/arag_app/arag_app/cli.py
- [x] T012 [US1] 스모크: 20문서 import → `agentic_rag_kopub_smoke` 색인 → `eval search --set kopub --limit 30`, 1건 수동 대조 → verify.md
- [x] T013 [US1] 전체: import → `agentic_rag_kopub` 색인 → `eval search --set kopub --name kopub_base --variants text,vector,hybrid_1_1+rerank` 2회(SC-001·002) → verify.md
- [x] T014 [US1] 회귀: v2 `eval search` 전후 `doc_hit@10 · doc_recall@10 · mrr` 동일(SC-003) → verify.md

**체크포인트**: 여기까지로 MVP 완료 — 공개셋 페이지 Recall 수치 확보

## Phase 4: User Story 2 — 놓친 문항 원인 진단 (P2)
- [x] T015 [US2] 시험 먼저: 가짜 candidates.jsonl + docs 행으로 원인 분류(no_chunk · out_of_k · doc_failed) · 유형별 비율 — tests/test_kopub_eval.py
- [x] T016 [US2] `diagnose_misses(config, name)` — `<이름>.candidates.jsonl`(AR-009 `--dump-candidates`) 과 docs `ocr_pages`·색인 상태를 읽어 `<이름>.kopub_diag.jsonl` 작성 — packages/arag_app/arag_app/kopub.py
- [x] T017 [US2] CLI `eval kopub-diag` — packages/arag_app/arag_app/cli.py
- [x] T018 [US2] 운영 방식 1개로 `--dump-candidates` 실행 후 진단 → verify.md

## Phase 5: User Story 3 — 2단계 판단 보고서 (P3)
- [x] T019 [US3] 보고서: 논문 기준 대비 표 · 유형별 Recall@1/3/5 · 원인 비율 · SC-004 판단(진행/보류)과 근거 — report/KoPubVDR_페이지검색_평가보고서_YYYYMMDD.md
- [x] T020 [US3] 판단이 "진행"이면 AR-013b(페이지 이미지 갈래) 백로그 메모용 요약 3줄 작성 — verify.md

## Phase 6: Polish
- [x] T021 [P] README 평가 절에 kopub 셋 · 두 명령 사용법 — README.md
- [x] T022 [P] 사용설명서(세 갈래 검색 사용설명서 평가 명령 절)에 kopub 항목 추가 — doc/ (해당 문서)

## 의존 관계
- T003 은 T007 실행(T012) 전에 필요. T001 · T002 는 언제든 병렬
- T004 → T005 → T008 → T009 → T010 (점수 경로 직렬), T006 → T007 → T011 (변환 경로 직렬) — 두 경로는 병렬 가능
- T012 → T013 → T014 (MVP 검증 직렬)
- US2(T015~T018) 는 T013 이후. US3(T019~T020) 는 T018 이후
