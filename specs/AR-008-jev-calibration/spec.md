# Feature Specification: Jev 확률 보정표와 품질 보증 절차

- **Feature ID**: AR-008 · **폴더**: `specs/AR-008-jev-calibration/`
- **작성일**: 2026-12-16 · **상태**: Draft(2차 검토 반영)
- **기준 커밋**: AgenticRAG `49b25c0`
- **입력**: 백로그 AR-008(근거: RAGFlow 1.0이 Jev 결정 모델을 채택해 차별성이 잠식될 우려, jevrag의 보정 중심 평가)
- **1차 검토**: `config/config.toml`의 `[jev.thresholds]`·`[analyze]` 문턱 다수가 "[제안] 11장 보정 전" 상태로 남아 있다(3곳). obs에 Jev 호출이 이미 기록된다.
- **2차 검토(2026-12-16) — 방향 변경**: 처음 안은 "문턱값 숫자를 데이터로 다시 고르기"였다. 그렇게 하면 Jev 모델·질문 문구·문서가 바뀔 때마다 다시 재야 해서 **소모성 작업**이 된다. 또 고객 문서에는 정답지가 없어 고객사별로 다시 잴 수도 없다. 그래서 다음으로 바꾼다.
  1. **문턱이 아니라 확률 자체를 보정한다.** Jev 모델 판마다 판정별 **보정표**(온도 스케일링 또는 Platt, 숫자 1~2개)를 만들어 Jev 클라이언트가 적용한다. 그러면 Jev의 0.6이 "실제로 60% 맞음"이 되고, 문턱은 **"몇 % 확신이면 통과"라는 정책 값**이 되어 모델이 바뀌어도 그대로 둔다.
  2. **측정 시점은 Jev 모델 출시 때 한 번**이다. 출시 절차에 `eval jev-calib`을 넣어 성적표·보정표·범용 모델 대비 비교가 함께 나오게 한다.
  3. **운영 중에는 정답 없이 확률 분포만 감시**한다. 분포가 기준에서 크게 벗어날 때만 다시 잰다.
  4. 문턱 제안(그리드)은 남기되 **보정된 확률 위에서, 정책 값 1회 확정용**으로만 쓴다.
- 공수: 4~5MD(보정표 적용·분포 감시 추가로 1MD 늘어남).

## 언제 다시 재는가

| 바뀌는 것 | 다시 측정 | 하는 일 |
|---|---|---|
| Jev 모델 판(v4 → v5) | **예** | 출시 절차에서 `eval jev-calib --fit` → 새 보정표 |
| 판정 질문 문구(예: `[analyze].j2_question`) | **예**(그 판정만) | 보정표 키에 질문 문구 지문이 있어 자동으로 "보정표 없음" 경고 |
| 문서 데이터·고객사 | 아니오 | 분포 감시(US4)가 경보를 낼 때만 |
| 문턱 정책 값 | 아니오 | 사람이 정책으로 정함(보정된 확률 기준) |

## User Scenarios & Testing

### User Story 1 — 판정별 성적표 (Priority: P1)
개발자가 평가 결과(eval/runs)와 obs 기록으로 판정마다 ECE·Brier·AUROC와 신뢰도 도표를 받는다. 성적표는 **상황별 조각(slice)**으로도 나뉜다.

**Why this priority**: 보정표를 만들고 검증하는 출발점이고, "한국어 도메인 튜닝 판단 모델이 범용보다 낫다"는 주장의 정량 근거다.

**Independent Test**: v2 평가 1회분으로 `eval jev-calib --name <run>` → 판정별 표, 조각별 표, PNG 도표가 나온다.

**Acceptance Scenarios**:
1. **Given** v2 평가 run과 obs span, **When** 실행하면, **Then** 라벨이 있는 판정(J2·J6·J7·J9)마다 표본 수·ECE·Brier·AUROC가 나온다.
2. **Given** 조각 정의, **Then** J7은 "질문에 든 항목인가 아닌가", J2는 simple·complex와 라운드 1·2, J9는 답 문장 길이 구간으로 따로 나온다(AR-001에서 J7 질문 항목 확률이 낮게 치우친 것을 확인 — 전체 평균에 묻히지 않게).
3. **Given** 라벨이 없는 판정(J0 잡담 등), **Then** "라벨 없음"으로 표시하고 분포 통계만 낸다.
4. **Given** obs span에 판정 대상별 확률이 없으면, **Then** 어느 단계 기록이 모자라는지 알리고 멈춘다(T005 보강 후 다시 평가).

### User Story 2 — 보정표 만들기와 적용 (Priority: P1)
`eval jev-calib --fit`이 **보정용 30%** 문항으로 판정별 보정표를 맞추고, **확인용 70%와 gov 세트**에서 보정 전·후 ECE를 비교한다. 결과 `calibration.json`을 `[jev.calibration].file`에 지정하면 Jev 클라이언트가 모든 확률에 보정을 적용한다.

**Why this priority**: 문턱을 모델마다 다시 고르지 않게 하는 핵심이다.

**Acceptance Scenarios**:
1. **Given** 보정표, **When** 확인용 70%로 평가하면, **Then** 판정별 ECE가 보정 전보다 줄거나 같다(늘면 그 판정은 보정표에서 빼고 원래 확률을 쓴다).
2. **Given** 보정표의 모델 이름이 `[jev].model`과 다르면, **When** 서버·CLI가 시작하면, **Then** 경고하고 보정 없이 원래 확률을 쓴다.
3. **Given** 판정 질문 문구가 보정 때와 다르면(지문 불일치), **Then** 그 판정만 보정하지 않고 경고한다.
4. **Given** 보정은 단조 변환이므로, **Then** AUROC(순서)는 보정 전·후가 같다.
5. **Given** obs에는 **원래 확률과 보정 확률을 함께** 기록한다(다음 보정 때 원래 확률이 필요).

### User Story 3 — 정책 문턱 확정 (Priority: P2)
보정된 확률 위에서 판정별 목표(J2·J6 = F1 최대, J9 = 정밀도 ≥ 0.95에서 재현율 최대)에 맞는 문턱을 0.05 간격 그리드로 찾아 `suggest.toml`로 낸다. 설정은 바꾸지 않는다. 확정한 값은 "보정된 확률 기준 정책 값"으로 config 주석에 적고, 이후 모델이 바뀌어도 바꾸지 않는다.

**Acceptance Scenarios**:
1. **Given** 문턱 후보, **When** 확정하려면, **Then** **한 번에 문턱 하나씩** 바꿔 v2 확인용 70%·gov로 재평가한다(판정끼리 이어져 있어 — J2 문턱이 J6 입력을 바꾼다 — 동시에 바꾸면 원인을 모른다).
2. **Given** 표본 수 30 미만 판정, **Then** "표본 부족"으로 제안하지 않는다.

### User Story 4 — 운영 중 분포 감시 (Priority: P2)
정답 없이 obs의 판정별 확률 분포(평균, 사분위, 0.5 이상 비율)를 기준 분포(보정 때 저장)와 비교해, 차이(PSI)가 기준을 넘으면 "재보정 검토" 경보를 낸다.

**Acceptance Scenarios**:
1. **Given** 최근 7일 obs, **When** `eval jev-drift`를 실행하면, **Then** 판정별 PSI와 경보 여부가 나온다(PSI ≥ 0.2 = 경보, 0.1~0.2 = 주의).
2. **Given** 판정 표본이 200 미만이면, **Then** "표본 부족"으로 판단하지 않는다.

### User Story 5 — 범용 판단 모델 대비 비교 (Priority: P3)
같은 판정 입력을 다른 판단 모델(`--compare-url`, 같은 `/v1/decide` 규격)로도 돌려 AUROC·ECE를 나란히 비교한다. 출시 성적표에 함께 넣는다.

### Edge Cases
- obs `level = "off"`로 돈 평가는 span이 없으므로 "obs summary 이상으로 다시 평가" 안내.
- 같은 질문의 재시도 라운드 판정은 라운드 번호를 붙여 따로 센다(조각 J2-라운드).
- **표본 선택 편향**: J2 확률은 검색에 걸린 청크에만 있다. 검색에서 빠진 정답 청크는 표본에 없어 재현율이 실제보다 좋아 보인다 → 보고서에 명시.
- **대리 라벨**: J6 라벨("AC ≥ 0.7이고 정답 문서가 근거에 포함")은 대리 라벨이다 → 보고서에 정의를 적고 gov로 교차 확인.
- 보정 때 쓴 평가셋이 작아 보정표가 흔들리면(부트스트랩 신뢰구간이 넓으면) 그 판정은 보정하지 않는다.

## Requirements

### Functional Requirements
- **FR-001**: 시스템은 eval run 결과와 obs spans(run_id로 연결)에서 판정별 (원래 확률, 라벨, 조각 키) 쌍을 모아야 한다.
- **FR-002**: 시스템은 라벨을 평가셋 정답으로 만든다: J2 = 청크가 정답 근거 문서·절에 속하는가, J6 = 문항 AC ≥ 0.7이고 근거에 정답 문서가 있는가, J7 = 빠졌다고 본 항목이 정답에 실제로 필요하고 근거에 없었는가, J9 = 문장이 정답 사실과 일치하는가(AC 판정 verdict 재사용).
- **FR-003**: 시스템은 ECE(10구간), Brier, AUROC, 신뢰도 도표(PNG)를 판정별·조각별로 계산해야 한다.
- **FR-004**: 시스템은 문항을 고정 시드로 **보정용 30% / 확인용 70%**로 나누고(기존 보정용 30% 관례와 같은 분할), 보정표 맞춤·문턱 그리드는 보정용에서만, 효과 확인은 확인용 70%와 gov에서만 해야 한다.
- **FR-005**: 시스템은 판정별 보정표(방식: temperature | platt | none, 계수, 모델 이름, 질문 문구 지문, 맞춘 날짜, 표본 수, 보정 전·후 ECE)를 `calibration.json`으로 내야 한다.
- **FR-006**: Jev 클라이언트(`arag_adapters/jev.py`)는 `[jev.calibration].file`이 있으면 판정별 보정표를 적용해야 하며, 모델 이름 또는 질문 지문이 다르면 그 판정을 보정하지 않고 경고해야 한다. obs에는 원래 확률과 보정 확률을 함께 남긴다.
- **FR-007**: 시스템은 보정된 확률 위에서 판정별 문턱 그리드(0.05 간격)로 제안값을 `suggest.toml`로 내고, `config/config.toml`은 수정하지 않아야 한다.
- **FR-008**: 시스템은 obs 확률 분포를 기준 분포(보정 때 `calibration.json`에 함께 저장)와 비교해 판정별 PSI와 경보를 내야 한다(`eval jev-drift`).
- **FR-009**: 시스템은 다른 판정 서버 주소로 같은 입력을 재판정해 비교할 수 있어야 한다(선택).

### Key Entities
- **JudgeSample**: run_id, item_id, split(calib|check), judge, slice, round, prob_raw, prob_cal, label
- **CalibrationMap**: judge, method, params, model, question_fp, fitted_at, n, ece_before, ece_after, baseline_hist
- **CalibReport**: judge, slice, n, ece, brier, auroc, best_threshold, current_threshold
- **DriftReport**: judge, window, n, psi, level(ok|warn|alert)

### Success Criteria
- **SC-001**: v2 기준 J2·J6·J7·J9 성적표(조각 포함)가 10분 안에 나온다.
- **SC-002**: 보정표 적용 후 **확인용 70%와 gov**에서 판정별 ECE가 보정 전보다 줄거나 같다(보정용 30%로만 맞춤).
- **SC-003**: 확정 문턱을 하나씩 적용한 재평가(확인용 70%·gov)에서 AC가 기준 이상이고, 거절률 또는 p90 지연 중 하나가 개선된다.
- **SC-004**: 보고서의 AUROC가 sklearn 기준 계산과 소수 셋째 자리까지 일치하고, 보정 전·후 AUROC가 같다.
- **SC-005**: 다음 Jev 모델 판이 나왔을 때, 문턱 정책 값은 그대로 두고 `eval jev-calib --fit` 1회(평가 run 포함 1시간 안)로 보정표만 갈아 끼워 확인용 AC가 유지된다(출시 절차 리허설: 현재 v4 모델로 보정표를 지웠다 다시 만들어 같은 결과 확인).

## Assumptions
- AC 판정 결과(eval/ac verdicts)가 평가 run마다 남아 있다.
- 보정용 30% 분할은 기존 `max_evidence`·`j2_question` 보정 때 쓴 분할과 같은 것을 쓴다(없으면 고정 시드로 새로 만들고 기록).
- jev_server(A30)는 고치지 않는다. 보정은 AgenticRAG의 Jev 클라이언트에서 적용한다. jev_server 쪽에 넣는 것은 다른 앱(cli_decide 등)도 쓰게 될 때 검토한다.
- 비교용 범용 판정 모델은 같은 `/v1/decide` 규격으로 띄울 수 있다.
