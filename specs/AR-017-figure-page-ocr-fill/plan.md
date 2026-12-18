# Implementation Plan: AR-017 그림 · 표 쪽 숫자 채움 OCR 색인

- **Feature ID**: AR-017 · **Spec**: `specs/AR-017-figure-page-ocr-fill/spec.md`
- **작성일**: 2026-12-18 · **기준 커밋**: `20cba2d`

## Summary

색인 경로(`arag_app index` → `DocParserWrapper.parse` → `normalize.make_chunk_rows`)에 "쪽 선택 → 쪽 그림 렌더 → 파서 OCR → 숫자 기준 통과 시 같은 쪽 청크 추가" 단계를 넣는다. 규칙은 보고서 11장 `ourfill` 을 실제 PDF 에 맞게 옮긴 것이다. 기존 `ocr_force_when = "missing_digits"`(법령 글 빈 숫자)와는 별개 키로 두고 함께 켤 수 있게 한다. 효과는 그림을 담은 KoPub PDF(가져오기 옵션 추가)와 운영 문서로 다시 잰다. 공수 3~5 MD (백로그 그대로).

## Technical Context

- **언어 · 버전**: Python ≥ 3.11
- **의존성**: struct-docparse 0.7.0 DLL(기존), **pypdfium2**(선택 설치 `arag_parse[figure_ocr]`, Apache-2.0/BSD) — 쪽 PNG 렌더용
- **저장소**: MongoDB 청크 컬렉션(기존 스키마 + `source`), obs `index_jobs` 에 OCR 통계
- **테스트**: pytest, 시험 PDF 는 reportlab 이나 pypdfium2 로 만든 그림 + 글자층 1쪽 파일(원문 없음)
- **대상 환경**: 맥북(arm64) 색인, OCR 은 CPU(onnxruntime, 4스레드)
- **성능 목표**: OCR 쪽당 약 0.9~2초(보고서 12.4 · 11.2 실측) → 문서당 상한으로 제어
- **제약**: 끈 상태 지문 불변(운영 DB 재색인 방지), 원문 글 변경 금지

## Constitution Check

| 원칙 | 이 기능 | 결과 |
|---|---|---|
| config.toml 로 켜고 끄기 | `[parser] figure_ocr = ""`(기본 끔) · `figure_ocr_max_pages` · `figure_ocr_min_gain` | ✅ |
| arag_* 블록 분리 | 쪽 선택 · 렌더 · 합치기는 `arag_parse`(새 `figure_ocr.py`), 조립은 `arag_app/cli.py` | ✅ |
| obs 기록 | `index_jobs` 에 ocr_fill_pages · ocr_fill_ms, 문서별 `ocr_pages` 옆에 기록 | ✅ |
| 평가셋 재측정 | KoPub(그림 PDF) · v2 · gov 재측정을 tasks 에 포함, AR-014 판정 | ✅ |
| [bong][날짜] 주석 | 바뀌는 줄마다 `# [bong][2026-12-xx] AR-017 …` | ✅ |

## Project Structure

```
packages/arag_parse/arag_parse/
├── figure_ocr.py     # (신규) pick_pages · render_page_png · ocr_page · digit_groups · merge_rows
├── docparse.py       # (수정) ParseOutcome 에 쪽별 블록 요약 접근자, figure 옵션을 지문에 포함
├── normalize.py      # (수정) make_chunk_rows 에 extra_rows(source="ocr_fill") 합류, count_ocr_pages 에 ocr_fill 반영
└── indexer.py        # (수정) 문서별 figure_ocr 호출 · 통계를 index_jobs 에
packages/arag_parse/pyproject.toml   # (수정) optional figure_ocr = ["pypdfium2==<고정판>"]
packages/arag_app/arag_app/
├── cli.py            # (수정) [parser] figure_ocr 읽어 DocParserWrapper/indexer 에 전달, status --ocr-pages
└── kopub.py          # (수정) import_kopub --with-image : 쪽 그림 + 글자층 PDF
config/config.toml    # (수정) [parser] figure_ocr · figure_ocr_max_pages · figure_ocr_min_gain
tests/
├── test_figure_ocr.py        # (신규) 쪽 선택 · 숫자 기준 · 합치기 · 지문 불변
└── test_kopub_with_image.py  # (신규)
report/그림쪽OCR채움_평가보고서_2026MMDD.md   # (신규)
```

## Phase 0 — Research (결정 · 근거 · 대안)

1. **규칙 위치 = AgenticRAG 쪽(1단계)** — 근거: 연결된 저장소에서 바로 고치고 잴 수 있음. 파서 `missing_digits` 는 정규식 기반 법령 글 전용(보고서 12.2)이라 재사용 불가. 대안: struct-docparse 에 `force_when = "figure_digits"` 추가 — 파서가 이미 쪽 이미지를 갖고 있어 렌더 의존성이 없고 빠름. **[NEEDS CLARIFICATION 1]** 결정에 따라 Phase 2 를 파서 호출 옵션 전달로 바꿀 수 있게, 쪽 선택 · 합치기 함수는 렌더 방식과 분리한다.
2. **쪽 선택 기준** — 블록 종류 중 표 · 그림(실제 라벨은 T001 에서 파서 결과로 확인) ≥ 1 이고, 그 쪽 글자층 2자리 이상 숫자 덩어리 수가 적은 쪽. 근거: 보고서 11.4(숫자 누락이 주원인). 대안: 모든 쪽 OCR(`ourocr`, R@3 +0.107 이나 진 문항 6, 섹션 구조 붕괴).
3. **합치기 기준** — OCR 숫자 덩어리 > 글자층 × 1.5 + 3 일 때만(보고서 `ourfill` 규칙, 정답을 보지 않음). `figure_ocr_min_gain` 으로 조정.
4. **합치는 방식 = 추가 청크** — 원문 청크는 그대로, OCR 글은 같은 쪽 번호 · ACL 의 새 청크(`source="ocr_fill"`, 글자층에 이미 있는 숫자 줄은 뺌). 근거: FR-005, `ourfill` 이 구조를 지켜 진 문항 1개뿐이었음. 대안: 쪽 본문 교체(`replace`, 제목 구조 사라짐).
5. **렌더 = pypdfium2, 150~200 dpi** — 근거: 순수 wheel, macOS arm64 지원, 라이선스 허용. 대안: pdftoppm(외부 실행 파일 의존).
6. **효과 측정용 데이터** — KoPub 원본 PDF 가 없으므로 `kopub-import --with-image` 로 쪽 PNG 를 바탕에 깔고 pypdf 글을 보이지 않는 글자층으로 얹은 PDF 를 만든다. 대안: 공개 정부 PDF 를 새로 모아 문항 작성(AR-016 과 겹치는 데이터 작업).

## Phase 1 — Design

### data-model

청크(추가 필드): `source: "text" | "ocr" | "ocr_fix" | "ocr_fill"`.

`index_jobs` 문서별 통계(추가):
```json
{"doc_id":"…", "ocr_fill": {"picked_pages": 12, "merged_pages": 7, "ocr_ms": 15400,
  "pages": [{"page": 17, "figure_blocks": 2, "text_digits": 1, "ocr_digits": 14, "merged": true}]}}
```

### 설정 계약 (config.toml)

```toml
[parser]
# [bong][2026-12-xx] AR-017 그림 · 표 쪽 숫자 채움 OCR (missing_digits 와 별개 — 그건 법령 글 빈 숫자용)
figure_ocr = ""                 # "" = 끔(기본) | "missing_numbers" = 그림 · 표 있고 글자층 숫자 적은 쪽만
figure_ocr_max_pages = 50       # 문서당 OCR 쪽 상한
figure_ocr_min_gain = [1.5, 3]  # OCR 숫자 덩어리 > 글자층 × 1.5 + 3 이면 합침
figure_ocr_dpi = 170
```

### CLI 계약

```bash
uv pip install -e "packages/arag_parse[figure_ocr]"
.venv/bin/python -m arag_app --config config/config.figocr.toml --db agentic_rag_sdp07_fig index --no-obs
.venv/bin/python -m arag_app status --ocr-pages "37_청탁금지법_Q&A_사례집"
.venv/bin/python -m arag_app eval kopub-import --src dataset/KoPub_VDR/_raw --with-image --out dataset/KoPub_VDR/docs_img
```

### quickstart (검증 절차)

1. 시험 PDF(그림 안에만 숫자) 색인 끔/켬 → 켬에서만 `ocr_fill` 청크, 끔 지문 = 기존 지문.
2. `kopub-import --with-image --limit-docs 5` → PDF 를 열어 그림 · 글자층 확인.
3. 그림 KoPub 끔/켬 DB → `eval search --set kopub` → `eval kopub-diag --vs-name` (AR-014 부트스트랩).
4. 회사 · 정부 문서 켬 DB → v2 · gov `eval search` · 쌍대 비교, 색인 시간 비교.

## Complexity Tracking

| 항목 | 왜 필요한가 | 더 단순한 대안을 안 쓴 이유 |
|---|---|---|
| 렌더 의존성(pypdfium2) | 파서에 쪽 이미지를 넘길 방법이 지금 없음 | 파서 쪽 규칙은 다른 저장소 작업(clarification 1) |
| KoPub 그림 PDF 가져오기 | 실제 경로로 효과 재기 | 스크립트 흉내 수치만으로는 기본값 결정 근거 부족 |

## 위험과 대책

- **블록 라벨이 그림 · 표를 충분히 구분하지 못함** → T001 에서 실제 라벨 분포 확인, 부족하면 "글자층 글자 수가 쪽 면적 대비 적음"을 보조 기준으로.
- **OCR 숫자 잡음이 엉뚱한 질의에 걸림** → 합치기 기준 + v2 · gov 회귀(SC-002) + 결과가 나쁘면 기본 끔 유지.
- **색인 시간 증가** → 문서당 쪽 상한, 통계 기록 후 사용자 결정(clarification 2).
- **지문 변경으로 운영 전체 재색인** → 끈 상태 지문 불변 시험(SC-004).
