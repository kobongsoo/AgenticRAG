# Implementation Plan: Conformal 선택적 답변

- **Feature ID**: AR-012 · **Spec**: `specs/AR-012-conformal-selective-answer/spec.md`
- **작성일**: 2026-12-17 · **기준 커밋**: AgenticRAG `c3b806c`

## Summary
AR-008이 만든 `eval jev-calib` 표본(J9 문장 확률 · 라벨 · 문항 단위 분할)에 **conformal risk control** 계산을 붙여 α별 J9 문턱과 거래표(미지지 비율 · 문장 유지율 · 빈 응답률)를 낸다(P1, `--conformal` 옵션). 적용(P2)은 `Verify` 블록에 문턱을 넘기고 `pipeline._apply_verify`에 `action = "conformal"` 분기를 더해 문턱 미만 문장을 지우며, 보정이 꺼져 있으면 적용하지 않는다. 전부 걸러질 때 거절(P3)은 같은 분기 안의 설정으로 둔다. 기본은 모두 끔.

## Technical Context
- **언어 · 버전**: Python 3.11(기존 `.venv`), uv 워크스페이스 패키지
- **의존성**: numpy(기존 `arag_app[calib]` 추가 의존성 안에 있음) — 새 패키지 없음
- **저장소**: 파일만 — `eval/calib/<이름>/conformal.json · conformal.md`, 제안값은 기존 `suggest.toml`에 섹션 추가. MongoDB obs spans는 읽기만(기존 `fetch_spans`)
- **테스트**: pytest — `tests/test_calibrate.py`(22개 기존)에 이어 `tests/test_conformal.py` 신설, `tests/test_verify*.py`에 conformal 경우 추가
- **대상 환경**: 맥 개발 환경 + A30 jev_server(J9 확률), 평가 run은 기존과 동일
- **성능 목표**: 표본 9,354줄 기준 산출 < 10초(SC-001 1분 여유), verify 추가 지연 0(문턱 비교만)
- **제약**: 문턱 결정에 check · gov 사용 금지(누출 방지), 보정 끔이면 적용 금지, 기본 동작 불변

## Constitution Check (AgenticRAG 원칙)
| 원칙 | 정합 |
|---|---|
| config.toml로 켜고 끄기 | `[verify].action = "conformal"`, `[verify.conformal]` 섹션(enabled=false 기본) — 코드 기본값과 동일 |
| arag_* 블록 분리 | 판정 로직은 `arag_verify`(문턱 비교만), 계산은 `arag_app.calibrate`, 답 고치기는 기존처럼 조립기(`pipeline._apply_verify`) |
| obs 기록 | verify span `output`에 `conformal: {alpha, threshold, basis, removed}` 추가 |
| 평가셋 재측정 | P2 켬 전 v2 확인용 70% · gov 재평가, AR-014 compare(있으면)로 AC 차이 판단 |
| [bong][날짜] 주석 | 수정 지점마다 `# [bong][2026-12-xx] AR-012 …` |
→ 위반 없음.

## Project Structure
```
packages/arag_app/arag_app/
  calibrate.py          # 수정: conformal_threshold(), conformal_table(), run_jev_calib(conformal=…) 단계 6), write_conformal_report()
  cli.py                # 수정: eval --conformal, --alphas 옵션, jev-calib 분기에서 전달
  pipeline.py           # 수정(P2·P3): VerifyConfig 생성 시 conformal 문턱 전달, _apply_verify 에 "conformal" 분기
packages/arag_verify/arag_verify/
  block.py              # 수정(P2): VerifyConfig.conformal_threshold:float|None, 문장 dict 에 "conformal_ok"
config/config.toml      # 수정: [verify.conformal] 섹션 · [eval.calib].alphas
tests/
  test_conformal.py     # 신설: 문턱 계산 · 누출 방지 · 최소 표본 · 재현성
  test_verify_conformal.py  # 신설(P2·P3): 끔=불변, 보정 끔=미적용, 지우기, 전부 걸러짐=거절
```

## Phase 0 Research (결정 · 근거 · 대안)
1. **방법 = conformal risk control(CRC)**, 문항 단위 손실
   - 손실 L_i(τ) = 문항 i에서 p ≥ τ로 통과한 라벨 문장 중 미지지(0) 비율(통과 0개면 0). τ가 커질수록 대체로 감소.
   - 문턱 τ̂ = min{τ : (n/(n+1))·mean_i L_i(τ) + 1/(n+1) ≤ α}, n = 보정용 문항 수. 보장: 새 문항 기대 손실 ≤ α.
   - 근거: 문장끼리 독립이 아니어서 문장 단위 split conformal은 교환가능성 가정이 깨짐 → 문항 단위가 맞다. Angelopoulos et al. 2022 "Conformal Risk Control".
   - 대안: (a) 문장 단위 split conformal 분위수 — 단순하지만 가정 위반, 보고서 참고값으로만 병기. (b) Learn-then-Test(엄격 고확률 보장) — 표본 192문장/문항 수십 개로는 문턱이 너무 높아짐, 보류.
2. **확률 기준**: 보정표가 있으면 `apply_map_list`로 보정 확률을 만들어 cal 기준 문턱도 계산. 적용(P2)은 cal 기준만 허용(보정 켬 필수). 근거: AR-008 결정 — 켜면 `[jev.thresholds]` 의미가 보정 확률 기준으로 바뀜.
3. **τ 탐색 격자**: 보정용 표본의 고유 확률값 + 0/1(정확한 최소값), GRID_STEP 0.05 격자는 쓰지 않음.
4. **구간**: check · gov 미지지 비율은 문항 단위 부트스트랩 1,000회 95% 구간(`BOOT_SEED` 재사용).
5. **빈 응답률**: 문항의 J9 문장(라벨 무관) 중 통과가 0개인 문항 비율 — 라벨 None 문장도 포함(실제 운영에서 지워지는 비율).
6. **최소 표본**: 보정용 라벨 문항 ≥ max(30, ⌈1/α⌉) — 미만이면 해당 α 생략.

## Phase 1 Design
### data-model
- `conformal.json`:
  `{"source": "<표본 경로>", "basis": "raw"|"cal", "n_calib_items": int, "n_calib_sentences": int, "rows": [{"alpha", "threshold", "calib_risk", "check": {"risk", "low", "high", "keep_rate", "empty_rate", "n_items"}, "gov": {…}, "sentence_quantile_ref"}], "skipped": [{"alpha", "reason"}]}`
- `suggest.toml` 추가 섹션: `[verify.conformal] alpha = 0.10 · threshold = 0.xx · basis = "cal"` (주석으로 표의 해당 행)
- verify span output: `sentences[i].conformal_ok: bool`, `conformal: {"alpha", "threshold", "basis", "removed": [문장]}`

### CLI 계약
```
.venv/bin/python -m arag_app eval jev-calib --name scout08bq4_r2_v2a,scout08bq4_r2_gov --fit --conformal [--alphas 0.05,0.1,0.15,0.2]
# 기존 표본만 다시 쓰기(평가 run 없이):
.venv/bin/python -m arag_app eval jev-calib --name ar008_v4 --conformal --samples eval/calib/ar008_v4/samples.jsonl
```
→ `eval/calib/<이름>/conformal.json · conformal.md`, 화면에 α별 한 줄 요약.

### 설정 계약
```toml
[verify]
action = "mark"                # mark | regenerate | delete | conformal  ([bong][2026-12-xx] AR-012)
[verify.conformal]             # AR-012 — action = "conformal" 일 때만
alpha = 0.10                   # 목표 미지지 비율 (표의 행)
threshold = 0.0                # eval jev-calib --conformal 이 낸 값 (0 이면 적용 안 함 + 경고)
basis = "cal"                  # 보정 확률 기준만 허용 — [jev.calibration].enabled = false 면 적용 안 함
refuse_when_empty = false      # P3 — 전부 걸러지면 거절 문구 + 근거
[eval.calib]
alphas = [0.05, 0.10, 0.15, 0.20]
```

### quickstart 검증 절차
1. `pytest tests/test_conformal.py -q` 통과.
2. 기존 표본으로 P1 실행 → `conformal.md`에서 α=0.10 행의 check 미지지 비율 ≤ 0.10(SC-002) 확인.
3. 기능 끔 상태 v2 재평가 → AC 기준 run과 동일(SC-003).
4. (P2) `--override jev.calibration.enabled=true --override verify.action=conformal` 로 v2 확인용 · gov 재평가 → 남은 문장 미지지 비율 · 유지율 · 빈 응답률 보고(SC-004).

## Complexity Tracking
| 추가 복잡도 | 이유 | 더 단순한 대안을 안 쓴 이유 |
|---|---|---|
| 문항 단위 CRC | 문장 간 상관 | 문장 단위 분위수는 보장 가정 위반 — 참고값으로만 병기 |
| `--samples` 재사용 옵션 | 평가 run 재실행 비용 | 없으면 SC-001(1분) 불가 |

## 위험과 대책
| 위험 | 대책 |
|---|---|
| 보정용 문항 수가 적어 문턱이 흔들림 | 부트스트랩 구간 표시, SC-002에 구간 허용폭, 필요 시 calib 비율 상향은 AR-008 분할 변경이므로 별도 결정 |
| 대리 라벨(2-gram 매칭) 오차가 보장을 흐림 | 보고서에 "라벨 기준 보장" 명시, None 제외 수 표시 |
| 높은 문턱으로 빈 답 급증 | P3 기본 끔, SC-004 미충족 시 P2 켜지 않음 |
| regenerate · delete와 동시 사용 혼선 | `action` 하나로 배타 선택 |
| 보정 끔 상태에서 cal 문턱 오용 | 시작 시 검사 · 경고 · 미적용(FR-008) |
