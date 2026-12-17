# Implementation Plan: AR-014 평가 비교 신뢰구간 · 판정 프로토콜 고정

- **Spec**: `specs/AR-014-eval-compare-bootstrap/spec.md` · **기준 커밋**: `c3b806c`
- **작성일**: 2026-12-17 · **상태**: Draft · **공수**: 2MD (P1 1MD · P2 0.5MD · P3 0.5MD, 판정 비용 별도)

## Summary
- `arag_app` 에 `compare.py` 를 새로 두고 `eval compare --name BASE --vs NEW` 하위 명령을 연다.
- 입력은 `eval/runs/<이름>.ac.json` 의 `items`(문항별 `ac · f1 · cos · type`)와 `<이름>.jsonl` 의 `set`. 새 판정 · 새 모델 호출 없음.
- 문항 단위 쌍대 부트스트랩(기본 1,000회, 시드 0) 95% 구간 + 정확 부호 검정(이항, 비긴 문항 제외) + 최소 검출 차이(MDE ≈ 2.8 × 차이 표준오차) → 판정 문구.
- 결과는 `eval/compare/<BASE>__vs__<NEW>/compare.json · compare.md` (git 제외).
- P2: `make_packets` · `score_ac` 가 `judge_input`(기본 `answer`)을 묶음 · `.ac.json` summary 에 기록, `compare` 가 다르면 거부. 판정 지침에 답 없음 · 부분답 규칙 추가.
- P3: `eval agree --name RUN --judges a,b` — 판정 결과 두 벌(`verdicts_<이름>_<NN>.jsonl`, `verdicts_<이름>_<judge>_<NN>.jsonl`)의 사실 단위 일치율 · Cohen κ · 불일치 목록.

## Technical Context
- **Language/Version**: Python 3.11+
- **Primary Dependencies**: numpy(기존), scipy.stats.binomtest(기존 의존 — AR-008 에서 추가됨). 새 의존성 없음
- **Storage**: 읽기 `eval/runs/*.ac.json`, `eval/runs/*.jsonl`, `eval/ac/verdicts_*.jsonl` / 쓰기 `eval/compare/`(git 제외)
- **Testing**: pytest — 합성 문항 점수로 구간 · p값 · 판정 문구 · 재현성, 자기 비교, 문항 불일치 경고, 판정 방식 불일치 거부
- **Target Platform**: 개발 Mac(평가 실행 환경) · A30 서버 불필요(계산만)
- **Performance Goals**: 문항 200개 × 1,000회 다시 뽑기 1초 이내(numpy 벡터화)
- **Constraints**: 결과가 시드에 대해 결정적, 기존 `eval` 명령 동작 불변

## Constitution Check (AgenticRAG 원칙)
- [x] **설정으로 켜고 끄기**: `[eval.compare]`(rounds, seed, min_items, alpha, out_dir) — 없으면 코드 기본값. 파이프라인 동작에는 영향 없음(평가 계층만)
- [x] **arag_* 블록 분리**: 질의 블록은 건드리지 않음. `arag_app` 평가 계층에 모듈 하나 추가
- [x] **obs 기록**: 해당 없음(실행 기록이 아닌 사후 계산). 비교 결과 파일에 입력 run 이름 · 시드 · 설정을 남겨 추적
- [x] **평가셋 재측정**: 새 판정 없음. 기존 보고서 3건 결과 쌍으로 검증(SC-001)
- [x] **주석 관례**: 바꾸는 곳마다 `# [bong][2026-12-17] AR-014 …`, 함수 머리에 `-in / -out` 주석(calibrate.py 와 같은 형식)

## Project Structure
```
packages/arag_app/arag_app/compare.py      # (신규) load_run_scores · pair_items · paired_bootstrap · sign_test · min_detectable_diff · verdict_of · compare_runs · write_report
packages/arag_app/arag_app/cli.py          # eval action 에 "compare"(P1) · "agree"(P3) 추가, --vs · --metric(ac|f1|cos) · --rounds · --seed · --force 인자
packages/arag_app/arag_app/evaluate.py     # (P2) make_packet/make_packets · score_ac 에 judge_input 기록, verdicts 파일 judge 꼬리표 지원
config/config.toml                         # [eval.compare] 절 추가 (주석 포함)
eval/ac_judge_guide.md                     # (P2) 판정 입력 방식 · 답 없음 · 부분답 채점 규칙 절 추가
tests/test_compare.py                      # (신규) 단위 시험
.gitignore                                 # /eval/compare/ 추가
```

## Phase 0: Research (결정 · 근거 · 대안)
1. **다시 뽑기 단위 = 문항** — 같은 문항의 기준 · 비교 점수를 한 쌍으로 같이 뽑는다(쌍대). 대안: 각 run 독립 뽑기 → 문항 난이도 분산이 섞여 구간이 불필요하게 넓어짐.
2. **횟수 1,000 · 시드 0** — 백로그 지정값. AR-008 `BOOT_ROUNDS=200` 은 보정 재적합 비용 때문이고, 여기는 평균만이라 1,000 도 1초 이내.
3. **구간 = 백분위(2.5 · 97.5%)** — 단순 · 해석 쉬움. 대안 BCa → 문항 수 100 내외에서 이득 작고 구현 복잡.
4. **부호 검정 = 정확 이항(scipy binomtest), |차이| < 1e-9 은 비김으로 제외** — 분포 가정 없음. 대안 Wilcoxon → AC 가 연속값이라 가능하지만 결과 해석이 덜 직관적, 보조 지표로만 고려.
5. **판정 문구** — 구간 하한 > 0 이면 "채택 가능", 상한 < 0 이면 "악화", 그 밖 "차이 없음"(NEEDS CLARIFICATION 1 에서 p값 병행 여부 확정).
6. **MDE** — 차이의 표준편차 sd/√n × 2.8(α=0.05 양측, 검정력 0.8) 근사. 정밀 검정력 계산은 범위 밖.
7. **일치도(P3)** — 사실 단위 판정(맞음/틀림/없음)의 Cohen κ. 대안: 문항 AC 의 상관 → 판정 차이를 숨김.

## Phase 1: Design

### Data model
- `RunScores = {"name", "set", "judge_input", "items": {item_id: {"ac","f1","cos","type"}}}` — `.ac.json` + `.jsonl` 첫 줄 `set`
- `ComparisonResult = {"base","new","set","metric","n_common","n_base_only","n_new_only","mean_base","mean_new","diff","ci_low","ci_high","wins","losses","ties","sign_p","mde","verdict","by_type":{type:{…같은 키}},"rounds","seed","warnings":[…]}`
- `AgreementResult = {"name","judges":[a,b],"n_facts","agree_rate","kappa","disagreements":[{"item_id","fact","a","b"}]}` (P3)

### CLI 계약
```
python -m arag_app eval compare --name a5_calc --vs a5_calc_r2 [--metric ac] [--rounds 1000] [--seed 0] [--force]
  → 표 출력 + eval/compare/a5_calc__vs__a5_calc_r2/compare.{json,md}
  종료 코드: 0 정상 · 2 입력 오류(파일 없음 · 평가셋/판정 방식 불일치, --force 면 경고만)
python -m arag_app eval agree --name v2_base --judges claude,qwen4      (P3)
```

### 출력 예 (compare.md)
```
| 구분 | n | 기준 | 비교 | 차이 | 95% 구간 | 승/패/무 | 부호 p | 판정 |
| 전체 | 90 | 0.657 | 0.649 | −0.008 | [−0.031, +0.014] | 21/27/42 | 0.47 | 차이 없음 |
최소 검출 차이 ≈ 0.034 — 이보다 작은 개선은 이 표본으로 가려낼 수 없음
```

### Quickstart (검증 절차)
1. `pytest tests/test_compare.py`
2. `eval compare --name a5_calc --vs a5_calc` → 차이 0, [0, 0], "차이 없음" (SC-002)
3. 기존 보고서 3건의 결과 쌍으로 비교 → 판정 문구 확인, 보고서 수치와 평균 일치 (SC-001)
4. 같은 명령 두 번 → `compare.json` 동일 (SC-003)

## Complexity Tracking
| 항목 | 이유 | 더 단순한 대안을 안 쓴 이유 |
|---|---|---|
| 유형별 구간 | complex 문항에서만 효과가 나는 기능이 많음 | 전체만 보면 유형별 상쇄를 놓침 |
| 판정자 일치도(P3) | MARO 에서 판정자 의존 확인 | 판정 비용이 커서 P3 로 미룸 |

## 위험과 대책
- **표본 부족으로 늘 "차이 없음"** → MDE 를 함께 보여 "측정 불가"와 "효과 없음"을 구분, `min_items` 경고.
- **두 run 의 문항 집합 불일치(--limit 등)** → 공통 문항만 쓰고 빠진 수를 경고, 30% 이상 빠지면 기본 거부.
- **판정 방식 기록이 없는 옛 결과** → `judge_input` 없으면 "answer"로 간주하고 경고(옛 결과는 모두 답만 판정).
- **다중 비교(유형별 여러 구간)로 우연 채택** → 판정 문구는 전체 기준으로만, 유형별은 참고 표시.
