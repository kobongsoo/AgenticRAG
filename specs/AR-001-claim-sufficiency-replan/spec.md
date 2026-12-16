# Feature Specification: 클레임 단위 충분성 판정과 표적 재검색

- **Feature ID**: AR-001 · **폴더**: `specs/AR-001-claim-sufficiency-replan/`
- **작성일**: 2026-12-16 · **상태**: Implemented (기본 off) — 2026-12-16 v2 평가: AC 유지, SC-002 미달 (`report/클레임판정_평가보고서_20261216.md`)
- **기준 커밋**: AgenticRAG `49b25c0` (2026-12-15, 로컬 작업 트리)
- **입력**: 백로그 AR-001 "클레임 분해 기반 충분성 판정·표적 재검색"(근거: RAGFlow Agentic RAG의 클레임별 근거·충분성, LazyGraphRAG 하위 질의)
- **검토 반영**: 새 분해기를 만들지 않는다. Summarize가 이미 만드는 `Fact(claim, quote)`를 클레임 단위로 재사용하고, Jev 재학습 없이 프롬프트(새 판정 질문)만으로 먼저 측정한다. 범위는 6~8MD에서 **4~5MD**로 줄였다.

## User Scenarios & Testing

### User Story 1 — 빠진 항목만 다시 찾기 (Priority: P1)
complex 질문(예: "출장비 한도와 승인권자, 정산 기한을 알려줘")에서 일부 항목만 근거가 부족하면, 시스템이 부족한 항목만 골라 다시 검색하고 이미 충분한 항목은 다시 찾지 않는다.

**Why this priority**: 현재 Reason은 질문 전체에 대해 J6(충분성) 하나만 보고, J7로 빠진 항목을 거른 뒤 replan이 하위 질의를 만든다. 질문 단위 판정이라 어떤 항목이 부족한지가 흐려지고, 재검색 라운드가 낭비된다.

**Independent Test**: 다항목 질문 20개(평가셋 v2·gov의 complex 문항)에서 `[agent].claim_mode = "facts"`를 켜고 끄며 라운드 수·Jev 호출 수·AC를 비교한다.

**Acceptance Scenarios**:
1. **Given** 질문의 요구 항목 3개 중 2개가 근거로 뒷받침되고, **When** Reason이 클레임 판정을 하면, **Then** 부족 클레임 1개만 `missing`에 들어가고 replan 하위 질의는 그 항목에 대해서만 만들어진다.
2. **Given** 모든 클레임이 충분하고, **When** Reason을 실행하면, **Then** 재검색 없이 Generate로 가고 `sufficient=True`이다.
3. **Given** `claim_mode = "off"`, **When** 같은 질문을 실행하면, **Then** 현재와 같은 J6·J7 동작을 한다(회귀 없음).

### User Story 2 — 클레임별 판정을 실행 기록에서 보기 (Priority: P2)
개발자가 obs(run/span)에서 클레임마다 근거 eid·Jev 확률·충분 여부를 확인해 오판을 분석할 수 있다.

**Why this priority**: 판정 문턱 보정(AR-008)과 오류 분석에 필요한 데이터를 남긴다.

**Independent Test**: `level = "summary"`로 질문 하나를 실행한 뒤 `reason` span의 output에 `claims` 배열이 있는지 확인한다.

**Acceptance Scenarios**:
1. **Given** obs가 켜져 있고, **When** complex 질문을 처리하면, **Then** reason span에 `claims: [{text, eids, p, sufficient}]`가 남는다.

### User Story 3 — 요구 항목 추출 보강 (Priority: P3)
질문에 열거된 요구 항목("A와 B, C")이 Summarize 사실에 하나도 대응하지 않으면, 질문에서 규칙으로 항목을 뽑아 부족 클레임으로 추가한다.

**Why this priority**: 사실이 아예 안 나온 항목은 사실 기반 분해로는 보이지 않는다.

**Acceptance Scenarios**:
1. **Given** 질문 항목 "정산 기한"에 대응하는 사실이 없고, **When** 판정하면, **Then** "정산 기한"이 missing 클레임으로 추가된다.

### Edge Cases
- Summarize를 끈 실험 설정(`use_summarize = false`)에서는 사실이 없으므로 기존 질문 단위 판정으로 자동 폴백한다.
- 클레임이 `max_claims`보다 많으면 질문과 낱말이 많이 겹치는 순서로 자른다.
- Jev 호출 상한(`[agent].max_jev_calls = 60`)에 닿으면 남은 클레임은 판정하지 않고 "미판정"으로 두며 재검색하지 않는다.
- 같은 항목을 말하는 중복 클레임은 `min_claim_overlap` 기준으로 합친다.

## Requirements

### Functional Requirements
- **FR-001**: 시스템은 Summarize 출력 `Fact` 목록과 질문 요구 항목으로 클레임 목록을 만들어야 한다(최대 `max_claims`, 기본 6).
- **FR-002**: 시스템은 클레임마다 "제시된 근거가 이 주장을 뒷받침하는가"를 Jev 확률로 판정해야 한다(새 질문 `J6C`, batch 호출).
- **FR-003**: 시스템은 문턱(`claim_threshold`, 기본 0.5) 미만 클레임만 `missing`으로 넘겨 replan 하위 질의를 만들어야 한다.
- **FR-004**: 시스템은 전체 `sufficient`를 "모든 클레임 충분 그리고 J6 ≥ sufficient_threshold"로 정해야 한다.
- **FR-005**: 시스템은 `[agent].claim_mode`(off | facts)로 기능을 켜고 끌 수 있어야 하고, 기본값은 off여야 한다.
- **FR-006**: 시스템은 클레임 판정 결과를 reason span output에 남겨야 한다.
- **FR-007**: 시스템은 Jev 호출 상한·시간 예산을 넘지 않아야 한다.

### Key Entities
- **Claim**: text, source(fact | question), eids(근거 번호), p(J6C 확률), sufficient, judged
- **ReasonOutput 확장**: `claims: list[Claim]`

### Success Criteria
- **SC-001**: v2 complex 문항에서 AC가 기준(scout 0.842) 대비 떨어지지 않는다(95% 구간 안).
- **SC-002**: 재검색이 일어난 문항의 평균 라운드 수가 10% 이상 줄거나, 재검색 뒤 정답 근거 회수율(doc_recall)이 5%p 이상 오른다.
- **SC-003**: 문항당 p90 지연 증가가 1.5초 이하다.
- **SC-004**: `claim_mode = "off"`일 때 기존 테스트(`tests/test_complex_blocks.py` 등)가 모두 통과한다.

## Assumptions
- Jev-Style 2B v4는 새 판정 문장(J6C)에도 일반 yes/no 확률을 낸다(재학습 없이 시작).
- Summarize 사실의 `claim`은 질문과 관련된 한 문장 주장이다(현행 프롬프트 기준).

[NEEDS CLARIFICATION: J6C 판정 결과가 나쁘면(AUROC 0.7 미만) Jev 학습 데이터에 클레임 판정을 추가할지, 이 기능을 보류할지?]
