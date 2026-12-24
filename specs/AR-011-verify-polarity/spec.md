# Feature Specification: 답 문장 모순 판정(J9C) — 미지지와 모순 구분 1단계

- **Feature ID**: AR-011 · **폴더**: `specs/AR-011-verify-polarity/`
- **작성일**: 2026-12-17 · **상태**: **보류 (2026-12-18)** — 1단계 코드는 master 에 그대로(`a662012`, `[verify] polarity = false` 기본 끔 = 예전과 같음), 2단계 착수 안 함
- **보류 결정 (2026-12-18, 사용자)**: 실제 답의 모순은 제로샷 Jev(J9C · 3분류)로는 못 잡고(실제 답 2/20, 틀린 경고 7~17), 잡을 수 있는 것은 qwen4 35B 생각 켬 + 질문 붙임뿐(11/20 · 정밀도 0.917)인데 문장당 12.7초라 운영 판정기로 쓸 수 없음. 실제 답 모순은 드물고(J9 걸린 문장 139개 중 20건) 모두 J9 에 이미 걸려 재생성 대상이 되므로, 별도 판정기 대신 원인 쪽(AR-004 판 상충 안내 · 계산 경고 · Verify 입력에 질문 넣기)을 먼저 함.
  - 근거 보고서: `report/모순판정_J9C_재측정_보고서_20261218.md` · `report/모순판정_J9C_전체문장_실험보고서_20261218.md` · `report/모순판정_모델비교_보고서_20261218.md`
  - 다시 열 조건: ① J9 를 통과한 실제 답 문장에 숨은 모순이 의미 있게 있다고 확인될 때 (확인 방법: 통과 문장 327개에 qwen4 생각 켬, 약 70분 — 아직 안 함) ② 질문을 입력에 넣은 빠른 판정기(학습)가 실제 답 139건에서 qwen4 생각 켬에 가까운 성적을 낼 때
- **기준 커밋**: AgenticRAG `c3b806c` (작업 트리에 커밋 안 된 변경 있음)
- **입력**: 백로그 AR-011 「문장-근거 극성 검증(지지/모순/무관)·모순 문장 표시」
  - 시트 ID가 AR-009에서 AR-011로 바뀜(로컬 AR-009는 리랭커 생략 기능).
  - 원안: Verify 단계에서 답 문장마다 '미지지'와 '근거와 모순'을 구분해 판정한다. 모순 문장은 재생성할 때 먼저 처리하고, 응답에 근거 문장 단위 인용과 모순 여부를 표시한다.
  - 근거: eTracer(arXiv 2601.03669)는 문장×근거 문장 극성 행렬로 Contradict F1 89.20을 냈다. 사용자가 모순을 알아본 비율은 27.9%에서 51.9%로 올랐고, '지지'만 표시했을 때는 개선이 없었다.
- **1단계 검토(2026-12-17) — 조건부 권장, 3~4MD로 축소**
  - 지금 Verify(J9 "이 문장은 근거로 뒷받침되는가?")는 **뒷받침 여부 하나만** 본다. 그래서 "근거에 없음(미지지)"과 "근거와 반대됨(모순)"이 같은 `failed`로 섞인다. 모순은 사용자를 잘못 이끌 위험이 훨씬 크다.
  - 1단계에서는 **J9로 걸린 문장에만** 두 번째 판정 J9C "이 문장은 근거와 모순되는가?"를 더 묻는다. 기본값은 끔이고, 켜도 **표시만** 한다(`[verify].action`은 그대로 둔다).
  - **범위 밖(후속)**: 3분류 헤드 파인튜닝(bge-reranker-v2-m3-ko 백본), 청크 안 문장 오프셋 저장과 문장 단위 인용, 재생성 프롬프트에 모순 근거 넣기, J9C 학습 데이터 구축.
  - 보정·평가는 AR-008 체계(`calibrate.py`, `eval jev-calib`)를 그대로 쓰고, 모순 라벨은 소량(목표 150~300건)만 만든다.

## User Scenarios & Testing

### User Story 1 — 걸린 문장이 '모순'인지 '미지지'인지 구분해 기록한다 (Priority: P1)
운영자가 `[verify] polarity = true`로 켜면, J9가 걸러 낸 문장마다 "근거와 모순되는가"를 한 번 더 판정해 결과에 `polarity`(contradict / unsupported)를 남긴다.

**Why this priority**: 모순과 미지지를 나누지 못하면 이후의 표시·재생성 우선순위·평가가 모두 불가능하다. 1단계의 핵심 가치다.

**Independent Test**: 근거와 반대되는 문장("휴가는 3일" ↔ 근거 "5일")과 근거에 없는 문장이 섞인 답으로 Verify를 실행한다. 가짜 Decider를 쓰고 앞의 것만 contradict로 나오면 된다.

**Acceptance Scenarios**:
1. **Given** polarity가 꺼져 있을 때, **When** Verify를 실행하면, **Then** J9C를 호출하지 않고 결과·Jev 호출 수가 지금과 같다.
2. **Given** polarity가 켜져 있고 J9가 문장 2개를 걸렀을 때, **When** Verify를 실행하면, **Then** 그 2문장에만 J9C를 묻고(통과 문장에는 묻지 않음) 각 문장에 `polarity`와 `p_contradict`를 남긴다.
3. **Given** J9C 호출이 실패할 때, **When** Verify를 실행하면, **Then** J9 결과는 그대로 두고 `degraded`에 `jev_polarity`를 넣으며, 문장은 `unsupported`로 둔다.

### User Story 2 — 응답과 CLI에 모순 문장을 표시한다 (Priority: P2)
사용자가 `ask`·`chat`·HTTP·MCP 응답에서 모순으로 판정된 문장을 따로 볼 수 있다.

**Why this priority**: eTracer 연구에서 '모순' 표시가 사용자의 오류 식별을 크게 높였다. 다만 판정 품질을 US3로 확인하기 전까지는 운영자용 표시가 우선이다.

**Independent Test**: polarity를 켜고 모순 문장이 있는 질문을 CLI `ask`로 실행하면 "*검증: … 모순 문장: …" 줄이 나온다.

**Acceptance Scenarios**:
1. **Given** 모순 문장이 1개 이상일 때, **When** 결과를 만들면, **Then** `result["verify"]`에 `contradicted`(문장 목록)가 들어가고 CLI에 별도 줄로 나온다.
2. **Given** polarity가 꺼져 있을 때, **Then** `contradicted` 키가 없거나 빈 목록이고 출력 모양이 지금과 같다.

### User Story 3 — J9C 품질을 라벨로 재고 보정 여부를 정한다 (Priority: P3)
개발자가 소량의 모순 라벨로 J9C의 정밀도·재현율·ECE를 재고, AR-008 보정표에 J9C를 넣을지 정한다.

**Why this priority**: 숫자가 있어야 2단계(재생성 우선 처리·사용자 노출)로 갈지 판단할 수 있다.

**Independent Test**: 라벨 파일(`eval/polarity/labels.jsonl`)로 `eval jev-calib`를 실행하면 성적표에 J9C 줄이 생긴다.

**Acceptance Scenarios**:
1. **Given** 라벨이 30건 이상일 때, **When** jev-calib를 실행하면, **Then** J9C의 ECE·Brier·AUROC와 문턱 그리드(정밀도 ≥ 0.9에서 재현율 최대)가 나온다.
2. **Given** 라벨이 30건 미만일 때, **Then** 보정하지 않고 "표본 부족"으로 표시한다(AR-008 `MIN_FIT_SAMPLES` 규칙과 같음).

### Edge Cases
- 거절 답("찾을 수 없습니다")이거나 근거가 0개일 때는 지금처럼 검증하지 않는다.
- 인용이 없는 문장은 전체 근거와 비교한다(J9와 같은 규칙). 근거가 길면 `state_max_chars`로 자른다.
- 근거끼리 서로 상충할 때(J5 상충 근거 병기 상황): 한 근거와 일치하고 다른 근거와 반대되는 문장은 모순으로 볼지 정해야 한다 → [NEEDS CLARIFICATION 1].
- 숫자·날짜만 다른 경우("30일" ↔ "7일")와 부정 표현("~할 수 없다" ↔ "~할 수 있다")이 대표 모순 사례로 라벨셋에 들어가야 한다.
- 문장 수 상한 `max_sentences`(8)를 넘는 문장은 J9·J9C 모두 판정하지 않는다.

## Requirements

### Functional Requirements
- **FR-001**: 시스템은 설정 `[verify].polarity`(기본 false)로 모순 판정을 켜고 끌 수 있어야 한다.
- **FR-002**: 시스템은 polarity가 켜지면 J9 미통과 문장에만 J9C "이 문장은 근거와 모순되는가?"를 물어야 한다.
- **FR-003**: 시스템은 각 문장 결과에 `polarity`(supported / contradict / unsupported)와 `p_contradict`를 기록해야 한다.
- **FR-004**: 시스템은 `p_contradict ≥ [verify].contradict_threshold`(기본 0.5)이면 contradict로 판정해야 한다.
- **FR-005**: 시스템은 J9C를 판정 id로 등록해 AR-008 보정·기록 체계(`judge_questions`, obs span)에 포함해야 한다.
- **FR-006**: 시스템은 J9C 호출 실패 시 J9 결과를 유지하고 상태를 degraded로 표시해야 한다.
- **FR-007**: 시스템은 polarity 결과를 응답(`result["verify"].contradicted`)·CLI·eval 결과 행에 남겨야 한다.
- **FR-008**: 시스템은 1단계에서 `[verify].action`의 동작(mark / regenerate / delete)을 바꾸지 않아야 한다.
- **FR-009**: 시스템은 모순 라벨 파일로 J9C 성적표(정밀도·재현율·ECE·AUROC)를 낼 수 있어야 한다.

### Key Entities
- **SentenceVerdict**: 답 문장 하나의 검증 결과. `text`, `cited`, `p`(J9), `ok`, `polarity`, `p_contradict`.
- **PolarityLabel**: 평가용 라벨. `item_id`, `sentence`, `evidence_ids`, `label`(contradict / unsupported / supported), `source`(수작업 / 변조 생성).
- **J9C 판정**: Jev 예/아니오 질문. 판정 id `J9C`, 질문 문구, 보정표 항목.

## Success Criteria
- **SC-001**: polarity가 꺼져 있으면 v2 평가셋에서 AC와 Jev 호출 수가 기준 run과 같다(차이 0).
- **SC-002**: polarity를 켜면 추가 Jev 호출이 질문당 평균 1회 이하이고, simple 경로 p50 지연 증가가 150ms 이하이다.
- **SC-003**: 모순 라벨셋(150건 이상)에서 J9C contradict 판정 정밀도 ≥ 0.80, 재현율 ≥ 0.60.
- **SC-004**: 라벨셋에서 '미지지'인데 '모순'으로 잘못 판정한 비율이 15% 이하이다.
- **SC-005**: J9C 성적표가 `eval jev-calib` 출력에 포함되고, 보정 전후 ECE가 기록된다.

## Assumptions
- Jev-Style 2B v4가 새 질문 문구에도 제로샷으로 쓸 만한 확률을 낸다고 가정한다. 3분류 헤드 학습 없이 시작한다.
- 모순 라벨은 v2·gov 평가셋 정답 사실을 숫자·부정으로 바꾼 변조 문장과, 실제 걸린 문장의 수작업 라벨을 섞어 만든다.
- J5(Aggregate 상충 판정)는 근거끼리의 비교이므로 J9C와 섞지 않는다.

## [NEEDS CLARIFICATION]
1. [NEEDS CLARIFICATION: 근거끼리 상충할 때(J5가 상충으로 본 근거 쌍), 한쪽 근거와만 반대되는 답 문장을 '모순'으로 표시할까요, 아니면 '상충 근거 중 하나와 일치'로 따로 둘까요?]
2. [NEEDS CLARIFICATION: 1단계 표시 범위를 CLI·eval 기록만으로 할까요, HTTP·MCP 응답 필드(`contradicted`)까지 바로 열까요?]
3. [NEEDS CLARIFICATION: 라벨 150~300건 중 수작업 라벨은 몇 건까지 직접 만들 수 있나요? (나머지는 변조 문장으로 채움)]
