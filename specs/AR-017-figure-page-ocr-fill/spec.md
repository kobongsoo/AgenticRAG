# Feature Specification: 그림 · 표 쪽 숫자 채움 OCR 색인

- **Feature ID**: AR-017 (시트에서 AR-015 → AR-017 로 번호 변경, 12-18) · **폴더**: `specs/AR-017-figure-page-ocr-fill/`
- **작성일**: 2026-12-18 · **상태**: Draft
- **기준 커밋**: `20cba2d` (AgenticRAG, 맥북 로컬)
- **입력(백로그 요약)**: 색인할 때 표 · 그림 숫자가 글자층에서 빠진 쪽만 골라 struct-docparse 내장 OCR 글을 같은 쪽 청크에 합친다. 페이지 이미지 임베딩 갈래 없이 시각형(표 · 차트) 질의의 검색 재현율을 올린다.
- **검토 의견 반영(12-18 재확인)**: 조건부 권장, 부분 구현.
  - 이미 있는 것: `[parser] ocr_force_when = "missing_digits"`(커밋 fb6dc40). **글꼴 문제로 법령 글 숫자가 빠진 쪽("제 조제 항")만** 고르는 파서 규칙이라 그림 · 차트 속 숫자는 고르지도 채우지도 않는다(보고서 12.2). 회사 문서 실측도 끝남(1건에만 걸림, v2 차이 없음, +140초).
  - 없는 것: **그림 · 표가 있는 쪽을 골라 OCR 글을 합치는 규칙.** 보고서 11장의 R@3 0.697 → 0.770(`ourfill`)은 KoPub 쪽 이미지로 **스크립트가 흉내 낸 값**이다.
  - 따라서 이 기능 = "ourfill 규칙을 실제 색인 경로에 넣기" + "원본 PDF 로 다시 재기".

## User Scenarios & Testing

### User Story 1 — 그림 · 표 쪽 숫자를 색인에 넣기 (Priority: P1)

운영자가 설정 하나를 켜고 다시 색인하면, 글자층에 숫자가 거의 없는데 그림 · 표가 있는 PDF 쪽만 OCR 되고, 그 쪽에서 새로 읽힌 숫자 글이 같은 쪽 청크로 검색에 잡힌다.

**Why this priority**: 시각형 질의 재현율 격차(KoPub 시각형 쪽 단위 R@3 0.584)의 주원인이 숫자 누락으로 확인됐고(보고서 11.5), 페이지 이미지 갈래(6~8 MD)보다 싸다.

**Independent Test**: 막대그래프 그림 안에만 "2,345억" 이 있는 시험 PDF 1개를 색인 → 켬일 때만 그 쪽 청크 글에 "2,345" 가 있고 `source = "ocr_fill"` 표시가 붙는다. 끔이면 청크 · 지문이 기존과 같다.

**Acceptance Scenarios**:
1. **Given** `[parser] figure_ocr = "missing_numbers"`, **When** `arag_app index`, **Then** 그림 · 표 블록이 있고 글자층 숫자가 적은 쪽만 OCR 대상이 되고, OCR 숫자 덩어리가 글자층보다 충분히 많을 때만(규칙: OCR ≥ 글자층 × 1.5 + 3) 그 쪽에 OCR 글이 합쳐진다.
2. **Given** 같은 문서, **When** 질문 "2023년 국방 R&D 예산은?" 으로 `arag_app ask`, **Then** 검색 근거에 그 쪽 청크가 오른다(끔일 때는 안 오름).
3. **Given** `figure_ocr = ""`(기본), **When** 색인, **Then** 청크 지문 · 결과가 지금과 같고 운영 DB 는 다시 색인되지 않는다.

### User Story 2 — 원본 PDF 로 효과 재기 (Priority: P1)

연구원이 KoPub 쪽 이미지를 "그림 + 글자층" PDF 로 다시 만들어 실제 색인 경로로 600문항을 재고, 회사 · 정부 문서로 회귀를 확인한다.

**Why this priority**: 지금 수치는 스크립트 흉내라, 실제 경로에서 같은 효과가 나는지 재야 기본값을 정할 수 있다.

**Independent Test**: `eval kopub-import --with-image` 로 만든 PDF 1개를 열면 쪽 그림이 보이고 글자층은 pypdf 글과 같다.

**Acceptance Scenarios**:
1. **Given** 그림 포함 KoPub 코퍼스, **When** 끔/켬 두 DB 로 `eval search --set kopub` → `eval kopub-diag --vs-name`, **Then** 쪽 단위 R@3 차이 · 95% 구간 · 판정이 나온다.
2. **Given** 운영 문서(회사 27 · 정부 27), **When** 켬으로 별도 DB 색인 후 v2 · gov `eval search` · `eval compare`, **Then** 회귀 여부(차이 없음/나빠짐)와 색인 시간 증가가 기록된다.

### User Story 3 — OCR 대상 쪽 보기 (Priority: P3)

운영자가 색인 결과에서 어떤 쪽이 왜 OCR 됐는지(그림 블록 수, 글자층 · OCR 숫자 수)를 본다.

**Why this priority**: 운영 판단(켤지, 시간 허용)에 필요하지만 기능 자체는 아님.

**Independent Test**: `arag_app status --ocr-pages <문서>` 가 쪽 번호 · 선택 이유 · 합침 여부를 표로 보여 준다.

### Edge Cases

- 글자층이 아예 없는 스캔 PDF → 기존 `ocr_mode = inline` 이 이미 처리, 이 규칙은 건너뜀(중복 OCR 금지).
- `missing_digits` 와 동시에 켬 → 같은 쪽이 두 규칙 모두 걸리면 파서 쪽(`ocr_fix`) 결과를 먼저 두고, 이 규칙은 남은 숫자만 추가.
- HWP/DOCX → 쪽 그림을 만들 수 없음 → 1단계는 PDF 만, 나머지는 건너뛰고 로그에 남김.
- OCR 이 표 칸 구분 없이 숫자를 늘어놓아 엉뚱한 질의에 걸림 → 합칠 때 블록 줄바꿈 유지, 중복 숫자 제거.
- 거대 문서(수백 쪽 차트) → 문서당 OCR 쪽 상한(`figure_ocr_max_pages`).

## Functional Requirements

- **FR-001**: 시스템은 설정으로 그림 · 표 쪽 OCR 채움을 켜고 끌 수 있어야 하며, 기본은 꺼짐이어야 한다.
- **FR-002**: 시스템은 PDF 쪽마다 그림 · 표 블록 존재와 글자층 숫자 밀도로 OCR 대상 쪽을 골라야 한다.
- **FR-003**: 시스템은 OCR 결과의 숫자 덩어리가 글자층보다 기준 이상 많을 때만 그 쪽에 OCR 글을 합쳐야 한다.
- **FR-004**: 시스템은 합친 글을 같은 쪽 번호 · ACL 을 가진 청크로 만들고, 출처를 `ocr_fill` 로 표시해야 한다.
- **FR-005**: 시스템은 원문 글을 지우거나 바꾸지 않아야 한다(추가만).
- **FR-006**: 시스템은 켜고 끌 때 청크 지문이 달라져 해당 문서가 다시 색인되게 해야 하며, 끈 상태의 지문은 지금과 같아야 한다.
- **FR-007**: 시스템은 문서별 OCR 쪽 수 · 합친 쪽 수 · 추가 시간을 색인 기록(index_jobs)에 남겨야 한다.
- **FR-008**: 시스템은 KoPub 가져오기에서 쪽 그림을 담은 PDF 를 만들 수 있어야 한다.

## Key Entities

- **쪽 선택 결과(page pick)**: doc_id · page · figure_blocks · table_blocks · text_digit_groups · reason · picked.
- **OCR 채움(ocr fill)**: doc_id · page · ocr_digit_groups · merged(bool) · added_text · ocr_ms.
- **청크**: 기존 필드 + `source = "ocr_fill"`.

## Success Criteria

- **SC-001**: 그림 포함 KoPub 600문항에서 켬이 끔보다 쪽 단위 R@3 를 올리고 AR-014 판정이 "채택 가능"(시각형 기준).
- **SC-002**: 운영 v2 · gov 검색 지표가 "나빠짐" 판정 0개.
- **SC-003**: 회사 · 정부 문서 색인 시간 증가가 사용자가 정한 허용 범위 안(기록 필수).
- **SC-004**: 끈 상태에서 운영 DB 청크 지문 변화 0건.

## Assumptions

- struct-docparse 0.7.0 의 `parse()` 가 PNG 한 장을 OCR 해 블록을 돌려준다(보고서 11.1 에서 사용).
- 파서 결과 블록에 쪽 번호와 블록 종류(표 · 그림 등)가 들어 있다 — Phase 0 에서 실제 라벨 이름 확인.
- 쪽 그림 만들기는 PDF 렌더러(pypdfium2)를 선택 설치로 쓴다.

## 불명확한 점

- [NEEDS CLARIFICATION: 이 규칙을 AgenticRAG 쪽(쪽 그림을 만들어 파서 OCR 호출)에 둘지, struct-docparse 에 새 `force_when` 값(예: "figure_digits")으로 넣을지? 이 설계는 AgenticRAG 쪽 1단계를 기준으로 썼고, 파서 쪽으로 옮기면 Phase 2 가 바뀝니다.]
- ~~[NEEDS CLARIFICATION: 색인 시간 증가 허용 범위 — 문서당 몇 초 / 전체 색인 몇 % 까지?]~~ → **해결(2026-12-18 사용자 결정)**: 쪽 상한 50 그대로, 상한에 걸리는 문서(청탁금지법 Q&A)의 문서당 약 50초를 받아들임.
