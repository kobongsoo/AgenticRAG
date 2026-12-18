# Tasks: AR-017 그림 · 표 쪽 숫자 채움 OCR 색인

- 기준 커밋: `20cba2d` · 입력: `spec.md`, `plan.md`
- 형식: `- [ ] T번호 [P] [US#] 설명 — 파일 경로` ([P] = 다른 파일이라 병렬 가능). 테스트를 구현보다 먼저 쓰고 실패를 확인한다.
- **MVP 범위**: Phase 1~3 (US1) — 시험 PDF 로 "그림 속 숫자가 켬일 때만 검색에 잡힘"을 독립 검증.

## 진행 기록 (2026-12-18, 1단계 — GPU 없이 할 수 있는 것)

- **Step 0 GPU 확인 — 파서 OCR 은 CPU 전용.** `Struct-DocParse-OCR-rust/crates/sdp-core/src/session.rs` 의 `make_ocr_session` 이
  onnxruntime `CPUExecutionProvider` 만 등록한다(0.7.0 빌드 커밋 1feb569 도 같음). 번들 `libonnxruntime.dylib` 는 CoreML 을 링크하지만
  등록하지 않음. → T001 실측 · T013 실제 OCR 을 돌렸다(쪽당 약 0.3~1.3초). LLM 서버 8085 · 8087 은 부르지 않았다.
- **T001 결과**: 0.7.0 블록 라벨에 그림 종류가 없다 → 그림은 pypdfium2 로 PDF 이미지 객체(쪽 면적 5% 이상)를 센다.
  회사 PDF 3 · 정부 PDF 4 분포와 해석은 사용설명서 7장(`report/그림쪽OCR채움_사용설명서_20261218.md`).
- **사용자 결정 (12-18, clarification 2 해결)**: 쪽 상한 `figure_ocr_max_pages = 50` 그대로. 청탁금지법 Q&A 처럼 상한에 걸려
  문서당 약 50초 드는 것을 받아들임. 1단계에서 사용자가 정할 일은 더 남지 않음(켤지는 T024, 측정 뒤).
- **사용자 결정 (12-18)**: 표만 있는 쪽은 따로 켜는 옵션 `[parser] figure_ocr_tables`(기본 false). 끄면 그런 쪽은 `table_only_skipped`,
  켜면 그림 쪽을 먼저 채우고 쪽 상한이 남을 때만 표 쪽. 그림 OCR 이 켜졌을 때만 지문에 들어감(끔이면 `d0d43b4c1126` 그대로).
  근거: ISM 매뉴얼에서 표만 있는 쪽 32개가 골라졌음(표 글은 이미 글자층에 있어 숫자가 늘 가능성 낮음).
- 시험: 새 시험 19개(test_figure_ocr 17 · test_kopub_with_image 2) 통과, 전체 `pytest tests/` 589 통과 · 7 건너뜀.

## Phase 1 — Setup

- [x] T001 파서 0.7.0 결과의 블록 종류 · 쪽 번호 필드 조사 (회사 PDF 7개 · KoPub 쪽 PNG 몇 장으로 `result["blocks"]` 라벨 분포 출력, 보고서에 표로) — eval/runs/figure_ocr_probe/probe_blocks.py (회사 3 · 정부 4 PDF 로 실측 — 결과는 설명서 7장. 600문항 쪽 PNG 조사는 T017 때)
- [x] T002 [P] 선택 설치 `figure_ocr = ["pypdfium2==<2주 이상 지난 고정판>"]` — packages/arag_parse/pyproject.toml
- [x] T003 [P] `[parser] figure_ocr = ""` · `figure_ocr_max_pages` · `figure_ocr_min_gain` · `figure_ocr_dpi` 키 추가(기본 끔, [bong][날짜] AR-017 주석) — config/config.toml

## Phase 2 — Foundational

- [x] T004 시험 PDF 만들기 도구: 그림 안에만 숫자가 있는 쪽 1 + 보통 글 쪽 1 (원문 없음) — tests/samples/figure_ocr/make_samples.py
- [x] T005 [P] 지문 시험 먼저: figure_ocr 끔이면 `options_hash` 가 기존 값과 같고, 켜면 달라짐 — tests/test_figure_ocr.py
- [x] T006 `DocParserWrapper` 가 figure 옵션을 지문에 포함(끔이면 미포함) + 쪽별 블록 요약 접근자 `page_summaries(result)` — packages/arag_parse/arag_parse/docparse.py

## Phase 3 — US1 그림 · 표 쪽 OCR 채움 (P1) 🎯 MVP

- [x] T007 [US1] 시험 먼저: `digit_groups()`(2자리 이상 숫자 덩어리), `pick_pages()`(그림 · 표 블록 + 숫자 적음), `should_merge()`(×1.5+3), `merge_rows()`(이미 있는 숫자 줄 제거, 쪽 · ACL 상속, source=ocr_fill) — tests/test_figure_ocr.py
- [x] T008 [US1] 위 함수 구현 — packages/arag_parse/arag_parse/figure_ocr.py
- [x] T009 [US1] `render_page_png()`(pypdfium2, dpi) · `ocr_page()`(파서 `parse(png)` 결과 글) 구현, pypdfium2 없으면 시작 때 분명한 오류 — packages/arag_parse/arag_parse/figure_ocr.py
- [x] T010 [US1] 청크 만들기에 extra_rows 합류, `count_ocr_pages` 에 ocr_fill 반영 — packages/arag_parse/arag_parse/normalize.py
- [x] T011 [US1] 색인기에서 PDF 일 때만 figure_ocr 실행, 쪽 상한, 문서별 통계를 index_jobs 에 — packages/arag_parse/arag_parse/indexer.py
- [x] T012 [US1] 설정 읽기 · 전달, 시작 로그에 `*그림 쪽 OCR:` 표시 — packages/arag_app/arag_app/cli.py
- [x] T013 [US1] 통합 시험: 시험 PDF 색인 끔/켬 → 켬에서만 숫자 청크, `ask` 근거에 그 쪽 — tests/test_figure_ocr.py (ask 는 LLM(GPU)이라 대신 시험 DB 에서 BM25 · 벡터 검색 1위가 ocr_fill 청크임을 확인 — 설명서 3장 7))
- [x] T014 [US1] `missing_digits` 와 동시 켬일 때 같은 쪽 중복 OCR 없음(ocr_fix 블록이 있으면 남은 숫자만) — tests/test_figure_ocr.py, figure_ocr.py (구현: 파서가 이미 OCR 한 쪽(ocr_fix · ocr.done)은 `already_ocr` 로 아예 다시 OCR 하지 않음 — 파서 OCR 글을 받을 길이 없어 '남은 숫자만'은 못 함, 중복 OCR 금지를 우선)

## Phase 4 — US2 원본 PDF 로 효과 재기 (P1)

- [x] T015 [US2] 시험 먼저: `--with-image` PDF 가 쪽 그림 1장 + 보이지 않는 글자층(pypdf 글과 같음) — tests/test_kopub_with_image.py
- [x] T016 [US2] `import_kopub(with_image=True)` 구현(쪽 PNG 배경 + 글자층) — packages/arag_app/arag_app/kopub.py
- [ ] T017 [US2] 그림 KoPub 코퍼스 끔/켬 DB 색인(`agentic_rag_kopub_img`, `_img_fig`) — 운영 DB 거부 규칙 유지 — **GPU 사용 가능해지면** (1단계에서 하지 않음)
- [ ] T018 [US2] `eval search --set kopub` 두 DB → `eval kopub-diag --vs-name` 600문항, 시각형 · 교차 · 글 별 판정(SC-001) — eval/runs/ — **GPU 사용 가능해지면** (1단계에서 하지 않음)
- [ ] T019 [US2] 회사 · 정부 문서 켬 DB(`agentic_rag_sdp07_fig`, `agentic_rag_gov07_fig`) → v2 · gov · mismatch 쌍대 비교(SC-002), 색인 시간 비교(SC-003) — eval/runs/ — **GPU 사용 가능해지면** (1단계에서 하지 않음)

## Phase 5 — US3 OCR 대상 쪽 보기 (P3)

- [x] T020 [US3] `status --ocr-pages <문서>` : 쪽 · 선택 이유 · 숫자 수 · 합침 여부 표 — packages/arag_app/arag_app/cli.py

## Phase 6 — Polish

- [ ] T021 [P] 평가보고서(쪽 선택 분포 · 600문항 결과 · 회귀 · 색인 시간 · 기본값 제안) — report/그림쪽OCR채움_평가보고서_2026MMDD.md — **GPU 사용 가능해지면** (1단계에서 하지 않음)
- [x] T022 [P] 사용설명서 절 추가(켜는 법 · 선택 설치 · missing_digits 와 차이) — report/KoPubVDR_페이지검색_사용설명서_20261217.md 또는 새 설명서 → 새 설명서 report/그림쪽OCR채움_사용설명서_20261218.md
- [x] T023 [P] README 추가 기능 현황 표에 AR-017 줄 — README.md
- [ ] T024 시트 기본값 결정 사항을 사용자에게 보고(켤지 · 쪽 상한) — 보고서 결론 — **GPU 사용 가능해지면** (1단계에서 하지 않음)

## 의존 관계

- T001 → T007 · T008(블록 라벨 이름 확정). T002 → T009. T004 → T013. T006 → T010~T012.
- US1(T007~T014) 완료 → US2 의 T017~T019. T015 → T016 → T017.
- US3 는 T011 통계가 있으면 독립.
- [NEEDS CLARIFICATION 1] 이 "파서 쪽"으로 정해지면 T009 를 "파서 호출 옵션 전달"로 바꾸고 T002 는 빠진다.
