# Feature Specification: 평가셋 확장 · 사람 검수 라벨 (gov · 보정용 · 모순)

- **Feature ID**: AR-016 · **폴더**: `specs/AR-016-evalset-expansion-review-labels/`
- **작성일**: 2026-12-18 · **상태**: Draft
- **기준 커밋**: `20cba2d` (AgenticRAG, 맥북 로컬)
- **입력(백로그 요약)**: gov 평가셋을 공공 규정 문서군별로 100문항 이상으로 늘리고, conformal 보정용 질문을 30개 이상 따로 둔다. 모순 · 지지 라벨에 사람 검수 필드를 붙이고, 문서군(v2/gov)별 보정표를 분리한다.
- **검토 의견 반영(12-18)**: 개발 권장. **도구(검수 대기열 · 분할 파일 · 문서군별 보정표)를 먼저(1단계)** 만들고, 라벨 작업은 검수자 일정에 맞춰 2단계로 진행한다.

## 배경 — 지금 무엇이 막혀 있나

- `eval compare` 최소 검출 차이(MDE): v2 0.02~0.03, **gov(33문항) 약 0.10**, 온톨로지(26) 약 0.07 → 이번 주 실험 다수가 "차이 없음(잴 수 없음)".
- AR-012: 보정용 질문 27개로 최소 30에 못 미치고, v2로 구한 문턱이 gov에서 α를 지키지 못함.
- AR-011: 모순 라벨 `eval/polarity/labels_manual.jsonl` 57건 중 진짜 모순 3건 → 2단계(3분류 헤드) 학습 · 평가 불가.

## User Scenarios & Testing

### User Story 1 — 사람 검수 대기열로 라벨 확정하기 (Priority: P1)

연구원이 자동 변조 · 실제 J9 실패 문장 후보를 CLI 대기열에서 한 건씩 보고 `supported / contradict / unsupported` 를 고르면, 검수자 · 시각 · 판정이 라벨 파일에 남는다.

**Why this priority**: AR-011 2단계와 AR-012 문턱 재확정이 모두 "사람이 확인한 라벨"에 막혀 있다. 도구가 없으면 라벨 작업을 시작할 수 없다.

**Independent Test**: 후보 10건짜리 시험 파일로 대기열을 열어 5건을 판정하고 종료 → 다시 열면 남은 5건부터 이어지고, `labels_manual.jsonl` 에 5줄이 `reviewer · reviewed_at · verdict` 를 갖고 저장된다.

**Acceptance Scenarios**:
1. **Given** `manual_candidates.jsonl` 에 label 빈칸 후보 57건, **When** `eval polarity-review --reviewer bong` 을 실행해 문장 · 근거를 보고 `c` 를 누르면, **Then** 그 줄이 `label: contradict, reviewer: bong, reviewed_at: <시각>` 으로 저장되고 다음 후보가 나온다.
2. **Given** 이미 검수한 줄, **When** 대기열을 다시 열면, **Then** 그 줄은 건너뛴다(`--redo` 일 때만 다시 보인다).
3. **Given** 두 검수자가 같은 줄을 판정, **When** `eval polarity-review --agree` 를 실행하면, **Then** 두 사람 일치도(Cohen κ)와 불일치 목록이 나온다.

### User Story 2 — 문서군별 보정표 (Priority: P1)

`eval jev-calib --group-by set` 으로 v2 · gov 보정표를 따로 맞추고, 문서군별 ECE · Brier · AUROC 를 비교한다.

**Why this priority**: v2 문턱이 gov에서 α를 지키지 못한 원인(문서군 차이)을 바로 다룬다.

**Independent Test**: 기존 run(예: `ar008_v4`)으로 `--group-by set` 실행 → 보정표 파일이 `set` 마다 1개씩 생기고, 그룹 없는 실행 결과는 지금과 같다.

**Acceptance Scenarios**:
1. **Given** v2 · gov 라벨이 섞인 run, **When** `eval jev-calib --name RUN1,GOVRUN --group-by set --fit`, **Then** `eval/calib/<name>/calibration.v2.json` · `calibration.gov.json` 과 그룹별 지표표가 나온다.
2. **Given** 한 그룹 표본이 최소 수(기본 30) 미만, **When** 실행, **Then** 그 그룹은 맞추지 않고 "표본 부족" 경고를 낸다.

### User Story 3 — 보정용 분할 · gov 확장셋 (Priority: P2)

gov 평가셋을 문서군(규정 종류)별로 층화해 100문항 이상으로 늘리고, conformal 보정용 질문 30개 이상을 평가셋과 겹치지 않게 별도 파일로 둔다.

**Why this priority**: 데이터 작업이라 사람 시간이 들고, US1 · US2 도구가 있어야 효과를 잴 수 있다.

**Independent Test**: `eval split-check` 가 평가셋 · 보정용 파일의 문항 id · 질문 문장 중복 0건, 문서군별 문항 수 표를 출력.

**Acceptance Scenarios**:
1. **Given** `evalset_gov_v2.jsonl`(100+) 과 `calibset_gov_v1.jsonl`(30+), **When** `eval split-check`, **Then** 겹침 0 · 문서군별 최소 문항 수 충족 여부가 나온다.
2. **Given** 확장셋, **When** 기존 기능 켬/끔 run을 `eval compare` 로 다시 비교, **Then** gov MDE 가 보고서에 기록된다.

### Edge Cases

- 근거 글에 회사 · 정부 문서 원문이 들어 있어 라벨 파일은 git 에서 빠져 있다(`.gitignore`) → 새 파일도 같은 규칙.
- 검수 도중 강제 종료 → 판정 1건마다 바로 저장(추가 쓰기)해 잃지 않는다.
- 같은 문장이 변조 · 실제 실패 양쪽에 있으면 `id` 기준으로 하나만 보인다.
- 기존 `labels.jsonl`(병합본) 형식을 바꾸면 `eval jev-calib --polarity-labels` 가 깨질 수 있음 → 필드는 추가만 한다.

## Functional Requirements

- **FR-001**: 시스템은 label 이 빈 후보를 한 건씩 보여 주고 키 하나로 판정을 받아 즉시 저장해야 한다.
- **FR-002**: 시스템은 판정 줄에 `reviewer`, `reviewed_at`, `verdict`, `note` 를 남겨야 하며 기존 필드는 바꾸지 않아야 한다.
- **FR-003**: 시스템은 두 검수자 판정의 일치도(κ)와 불일치 목록을 낼 수 있어야 한다.
- **FR-004**: 시스템은 `eval jev-calib` 에서 평가셋 이름(`set`)별로 보정표와 지표를 따로 만들 수 있어야 하며, 옵션이 없으면 지금 결과와 같아야 한다.
- **FR-005**: 시스템은 표본이 최소 수 미만인 그룹은 맞추지 않고 경고해야 한다.
- **FR-006**: 시스템은 평가셋 · 보정용 셋 사이의 문항 중복을 검사해야 한다.
- **FR-007**: 시스템은 평가셋의 문서군별 문항 수를 표로 보여 줘야 한다.

## Key Entities

- **라벨 줄(polarity label)**: id · item_id · set · sentence · evidence · label · source · kind + (신규) reviewer · reviewed_at · verdict · note.
- **보정표(calibration)**: 판정(J0~J9)별 보정 방법 · 파라미터, (신규) 문서군 키.
- **평가 문항 / 보정용 문항**: id · question · answer · 근거 · 문서군(group).

## Success Criteria

- **SC-001**: 사람 검수 모순 라벨이 **진짜 모순 30건 이상** 포함해 확정된다(현재 3건).
- **SC-002**: conformal 보정용 질문 **30개 이상**(gov), 평가셋과 겹침 0건.
- **SC-003**: gov 평가셋 **100문항 이상**, `eval compare` gov MDE 가 현재 약 0.10 보다 작아짐(측정값 기록).
- **SC-004**: `--group-by set` 없이 돌린 `eval jev-calib` 결과가 기존(`ar008_v4`)과 숫자까지 같다.
- **SC-005**: 검수 1건 처리 시간이 키 입력 기준 수 초 안(사람 판단 시간 제외).

## Assumptions

- 라벨 판정은 사내 검수자(최소 1명, 일치도용 2명)가 한다. 일정은 1단계 도구 완성 뒤 정한다.
- gov 확장 원문은 `dataset/정부문서` 와 같은 공개 · 공공 규정 범위에서 고른다.
- 평가 실행 · 판정 LLM 구성은 현재 `config.toml [eval]` 을 그대로 쓴다.

## 불명확한 점

- [NEEDS CLARIFICATION: 사내 검수자는 몇 명이 언제부터 참여할 수 있나요? (κ 측정에는 2명 필요)]
- [NEEDS CLARIFICATION: gov 확장 문서군의 범위 — 지금 정부문서 27개 안에서 문항만 늘릴지, 새 규정 문서를 추가 색인할지?]
