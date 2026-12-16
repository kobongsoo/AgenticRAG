# Implementation Plan: AR-008 Jev 확률 보정표와 품질 보증 절차

- **Spec**: `specs/AR-008-jev-calibration/spec.md` · **기준 커밋**: `49b25c0`

## Summary
- `arag_app`에 `calibrate.py`를 추가하고 `eval jev-calib`(성적표·보정표·문턱 제안), `eval jev-drift`(분포 감시) 하위 명령을 연다.
- obs MongoDB(`agentic_rag_obs`) spans에서 판정 확률을 읽고, eval/runs의 문항 결과·정답 근거·AC verdict로 라벨을 만든다.
- `arag_adapters/jev.py`의 `JevHttpDecider`가 `calibration.json`의 판정별 보정을 적용한다(원래 확률도 함께 기록).
- 측정은 **Jev 모델 출시 때 한 번**이 원칙이다. 문턱은 보정된 확률 기준 정책 값으로 한 번 확정하고 모델이 바뀌어도 그대로 둔다.

## Technical Context
- **Language/Version**: Python 3.11+
- **Primary Dependencies**: numpy, scikit-learn(roc_auc_score, LogisticRegression — Platt), scipy(optimize — 온도 스케일링 1변수 최소화), matplotlib, pymongo(기존), 기존 `evaluate.py` 함수(load_items, score_hits, judge_set_of)
- **Storage**: 출력 `eval/calib/<name>/`(git 제외). 운영에 쓰는 보정표는 `config/jev_calibration/<model>.json`(git 포함 — 모델 판과 함께 관리)
- **Testing**: pytest — 합성 (prob, label)로 ECE·Brier·AUROC·온도 스케일링 값 검증, 가짜 span 묶음으로 수집기 검증, 보정표 모델·지문 불일치 시 원래 확률 사용 검증

## Constitution Check
- [x] 설정 주도: `[jev.calibration]`(file, enabled), 문턱은 사람이 config에. 제안만 출력(`suggest.toml`)
- [x] 블록 분리: 평가 계층(arag_app) + 어댑터(jev.py) 한 곳. 블록 로직은 그대로(받는 확률만 보정됨)
- [x] obs 활용: 기존 spans 읽기 전용 + Jev span에 prob_raw·prob_cal 함께 기록
- [x] 재측정: 보정·문턱 효과는 확인용 70%·gov로만 확인해 문서에

## Project Structure
```
packages/arag_app/arag_app/calibrate.py        # (신규) 수집·라벨·조각·분할·지표·보정 맞춤·그리드·분포 감시·보고서
packages/arag_app/arag_app/cli.py              # eval jev-calib --name RUN [--fit] [--set v2] [--compare-url URL], eval jev-drift [--days 7]
packages/arag_adapters/arag_adapters/jev.py    # 보정표 읽기·판정 키(judge)·질문 지문 대조·보정 적용·prob_raw 기록
packages/arag_analyze/arag_analyze/block.py    # (필요 시) span output에 청크별 J2 확률·chunk_id 기록 보강
packages/arag_reason/arag_reason/block.py      # (필요 시) J6·J7 확률과 항목(질문 항목 여부) 기록 보강
packages/arag_verify/arag_verify/block.py      # (필요 시) 문장별 J9 확률 기록 보강
config/config.toml                             # [jev.calibration], [jev.thresholds] 주석 "보정된 확률 기준 정책 값"
config/jev_calibration/jev-v4-q4_k_m.json      # (신규) 현 모델 보정표
tests/test_calibrate.py                        # (신규)
doc/Jev보정_202612xx.md                         # 결과 문서 + 출시 절차
```

## Phase 0: Research
- **결정 1**: 지표는 ECE(등간격 10구간) + Brier + AUROC. **근거**: 확률 품질(보정)과 변별력을 나눠 본다.
- **결정 2**: J6 라벨은 "AC ≥ 0.7이고 정답 문서가 근거에 포함" — 대리 라벨임을 보고서에 명시.
- **결정 3**: 문턱 목표는 판정 성격별: J2·J6 = F1 최대, J9 = 정밀도 ≥ 0.95에서 재현율 최대(오탐 삭제 위험).
- **결정 4 (2차)**: **문턱 대신 확률을 보정한다.** 방식은 판정별 온도 스케일링(계수 1개)을 기본, 표본이 충분하고(≥ 300) 치우침이 한쪽이면 Platt(계수 2개). 등위 회귀(isotonic)는 표본이 작아 과적합 위험이라 쓰지 않는다. **근거**: 보정 후 문턱은 "확신 정도" 정책이 되어 모델이 바뀌어도 유지된다. 고객 문서는 정답지가 없어 고객사별 재측정이 불가능하므로, 모델 판 단위로 한 번 맞추는 구조가 맞다. **대안**: 모델마다 문턱 다시 고르기(처음 안) — 소모성, 판정끼리 얽혀 매번 재평가 여러 번 필요(기각).
- **결정 5 (2차)**: 보정표 키 = (판정 id, 질문 문구 지문 sha256 앞 12자), 파일 머리에 모델 이름. 질문 문구를 바꾸면(예: `j2_question` 개선) 그 판정만 자동으로 "보정표 없음"이 된다. 판정 id는 호출하는 블록이 `yesno(..., judge="J2")`로 넘긴다(없으면 보정하지 않음).
- **결정 6 (2차)**: 분할은 문항 단위 고정 시드 30/70. 같은 문항의 판정(청크 여러 개, 라운드 여러 개)은 같은 쪽에 둔다(누출 방지).
- **결정 7 (2차)**: 문턱은 **한 번에 하나씩** 확정한다. 순서 = J9(verify, 답 출력에만 영향) → J2(analyze.drop) → J6(sufficient) → J7(missing). 앞 단계가 뒤 단계 입력을 바꾸므로 위쪽부터.
- **결정 8 (2차)**: 분포 감시는 PSI(10구간, 기준 = 보정 때 분포). 경보는 재보정 "검토" 신호일 뿐 자동으로 보정표를 바꾸지 않는다.
- **결정 9 (2차)**: 보정은 jev_server(A30)가 아니라 AgenticRAG 클라이언트에서 한다. **근거**: 서버는 다른 저장소·다른 장비에 있고, 질문 문구 지문은 클라이언트가 안다. 다른 앱이 같은 보정을 원하면 그때 서버로 옮긴다.

## Phase 1: Design
- **수집 질의**: `spans.find({run_id: {$in: run_ids}, stage: {$in: ["analyze","reason","verify","route"]}}, {output: 1, …})` — 먼저 T005로 대상별 확률이 남는지 확인
- **calibration.json (예)**
```json
{"model": "jev-v4-q4_k_m", "fitted_at": "2026-12-xx", "split_seed": 7,
 "judges": {
   "J9": {"question_fp": "a1b2c3d4e5f6", "method": "temperature", "params": {"T": 1.6},
          "n": 412, "ece_before": 0.11, "ece_after": 0.04, "baseline_hist": [ … 10구간 … ]},
   "J2": {"question_fp": "…", "method": "none", "reason": "ECE 개선 없음"}
 }}
```
- **config**
```toml
[jev.calibration]
enabled = true
file = "config/jev_calibration/jev-v4-q4_k_m.json"   # 모델 판이 바뀌면 새 파일로

[jev.thresholds]   # 보정된 확률 기준 정책 값 — 모델이 바뀌어도 그대로 (AR-008)
verify = 0.5       # "50% 이상 지지되면 통과"
```
- **출시 절차(Jev 새 판)**: ① 새 모델로 v2·gov 평가(obs summary) → ② `eval jev-calib --name <run> --fit` → ③ 확인용 ECE·AC 확인 → ④ `config/jev_calibration/<새 모델>.json` 커밋, `[jev].model`·`[jev.calibration].file` 갱신 → ⑤ 성적표(+ `--compare-url` 범용 모델 비교)를 출시 문서에
- **quickstart**: `eval run --set v2 --name base1` → `eval jev-calib --name base1 --fit` → `eval/calib/base1/report.md` 확인 → 보정표 적용해 확인용으로 재평가 → 문턱 하나씩 확정

## Complexity Tracking
| 추가 복잡도 | 이유 | 더 단순한 대안을 안 쓴 이유 |
|---|---|---|
| 클라이언트 보정 적용 | 문턱을 모델 독립 정책 값으로 만들기 | 문턱만 다시 고르기는 모델·문구 바뀔 때마다 반복(소모성) |

## 위험과 대책
- span에 대상별 확률이 일부만 남음 → T005로 먼저 확인, 모자라면 보강 후 평가 1회 다시(v2 수십 분 — 일정에 포함).
- 대리 라벨·표본 선택 편향 → 보고서에 정의·한계 명시, gov 교차 확인.
- 평가셋이 작아 보정이 흔들림 → 부트스트랩 신뢰구간이 넓으면 그 판정은 `method: none`.
- 보정 적용이 기존 동작을 바꿈(확률이 달라져 현재 문턱 의미가 바뀜) → 보정표 적용과 문턱 재확정을 **같은 릴리스**에서 한다. 그 전에는 `[jev.calibration].enabled = false`.
- AR-001 J7 질문 항목 문턱(0.2) 같은 조각별 문턱 → 보정도 조각별로 할지(J7만) 성적표 보고 결정.
