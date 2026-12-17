# Conformal 선택적 답변 1단계 (AR-012 US1) — 사용설명서 (2026-12-17)

## 1. 무엇인가

`eval jev-calib --conformal` 은 AR-008 이 모은 J9 표본(답 문장마다 Jev "근거로 뒷받침되는가" 확률 · 대리 라벨 · 문항 분할)으로, 목표 미지지 비율 α 마다

- "통과한 문장 중 미지지 비율 ≤ α"를 보장하는 **J9 문턱**(보정용 분할만으로 정함, conformal risk control),
- 그 문턱을 확인용(check) · gov 에 적용했을 때의 **실제 미지지 비율(95% 구간) · 문장 유지율 · 빈 응답률**

을 한 표로 낸다. **평가용 표만 만들고 답 동작(verify)은 전혀 바꾸지 않는다.** 실제로 문장을 거르는 기능(US2)과 모두 걸러질 때 거절(US3)은 아직 없다.

언제 쓰나: 고객에게 "오류율 ≤ α"를 말할 수 있는지, 문장 거르기를 켜면 답이 얼마나 비는지를 답 품질에 손대지 않고 먼저 볼 때. J9 라벨이나 Jev 모델이 바뀐 뒤 다시 잴 때.

## 2. 준비

- AgenticRAG `.venv` (추가 설치 없음 — 표준 라이브러리만 씀)
- J9 표본 파일: `eval jev-calib --name RUN…` 이 만든 `eval/calib/<이름>/samples.jsonl` (기준 = `eval/calib/ar008_v4/samples.jsonl`)
- (선택) 보정표: `eval/calib/<이름>/calibration.json` 또는 `[jev.calibration].file` — 있으면 보정 확률 기준 표도 나옴
- 서버 · DB 불필요 (`--samples` 를 줄 때)

## 3. 빠르게 시작

기준 표본으로 그대로 실행:

```bash
cd /Volumes/데이터/project/AgenticRAG
.venv/bin/python -m arag_app eval jev-calib --name ar008_v4 --conformal --samples eval/calib/ar008_v4/samples.jsonl
```

출력:

```
*conformal 표:/Volumes/데이터/project/AgenticRAG/eval/calib/ar008_v4/conformal.md
================================================================================
raw α=0.05 생략 — 보정용 라벨 문항 27 < 최소 30 (max(30, ⌈1/α⌉))
raw α=0.10 생략 — 보정용 라벨 문항 27 < 최소 30 (max(30, ⌈1/α⌉))
…
cal α=0.20 생략 — 보정용 라벨 문항 27 < 최소 30 (max(30, ⌈1/α⌉))
```

- 기준 표본은 같은 27개 질문을 3번 돌린 것이라 보정용 "질문"이 27개다. 기본 최소 30 보다 적어 문턱을 내지 않고 사유만 남긴다(spec FR-005).
- 탐색용으로 최소를 낮추면 표가 나온다:

```bash
.venv/bin/python -m arag_app eval jev-calib --name ar008_v4 --out ar008_v4_conformal_q20 --min-items 20 --conformal --samples eval/calib/ar008_v4/samples.jsonl
```

```
*conformal 표:/Volumes/데이터/project/AgenticRAG/eval/calib/ar008_v4_conformal_q20/conformal.md
================================================================================
raw α=0.05 문턱=∞(모두 거름) check 위험=0.000[0.000, 0.000] 유지=0.000 빈=1.000 | gov 위험=0.000 유지=0.000 빈=1.000
raw α=0.10 문턱=0.9654 check 위험=0.034[0.008, 0.071] 유지=0.159 빈=0.624 | gov 위험=0.121 유지=0.123 빈=0.788
raw α=0.15 문턱=0.9190 check 위험=0.123[0.063, 0.190] 유지=0.340 빈=0.323 | gov 위험=0.215 유지=0.388 빈=0.394
raw α=0.20 문턱=0.7735 check 위험=0.234[0.154, 0.316] 유지=0.603 빈=0.048 | gov 위험=0.289 유지=0.604 빈=0.232
cal α=0.05 문턱=∞(모두 거름) …
cal α=0.10 문턱=0.8410 check 위험=0.034[0.008, 0.071] 유지=0.159 빈=0.624 | …
…
```

읽는 법 (α=0.10 줄):
- `문턱=0.9654` — J9 원래 확률이 이 이상인 문장만 남기면 된다(보정 확률로는 0.8410).
- `check 위험=0.034[0.008, 0.071]` — 확인용에서 남은 문장 중 미지지 비율(답마다 낸 비율의 평균)과 95% 구간. α=0.10 이하라 보장이 지켜졌다.
- `유지=0.159 빈=0.624` — 문장은 16%만 남고, 답 62%는 남는 문장이 하나도 없다. 운영에 쓰기엔 너무 많이 버린다.
- `∞(모두 거름)` — 그 α 는 모든 문장을 지워야만 맞출 수 있다는 뜻.

## 4. 사용법 자세히

### 4.1 명령 옵션 (`eval jev-calib`)

| 옵션 | 뜻 | 기본값 | 예시 |
|---|---|---|---|
| `--conformal` | conformal 표를 만든다 | 끔 | `--conformal` |
| `--samples 경로` | 이 표본 파일만으로 만든다 (평가 run · obs 안 읽음). 없으면 `--name` 으로 표본을 새로 모은 뒤 이어서 만든다 | (없음) | `--samples eval/calib/ar008_v4/samples.jsonl` |
| `--alphas` | 목표 미지지 비율 목록 | `[eval.calib].alphas` → 0.05,0.10,0.15,0.20 | `--alphas 0.1,0.2` |
| `--conformal-unit` | 교환가능 단위: `question` = 같은 질문의 반복 run 을 한 문항으로(손실은 답 평균), `run` = run×질문을 따로 | `question` | `--conformal-unit run` |
| `--min-items` | 최소 보정용 문항 수. 실제 기준은 max(이 값, ⌈1/α⌉) | 30 (0 = 설정값) | `--min-items 20` |
| `--out` | 결과 폴더 이름 `eval/calib/<이름>` | `--name` 첫 값 | `--out ar008_v4_conformal_q20` |
| `--rounds` · `--seed` | 부트스트랩 횟수 · 시드 (AR-014 compare 와 같은 옵션) | 1000 · 0 | `--rounds 2000 --seed 1` |

예 — α 두 개만:

```bash
.venv/bin/python -m arag_app eval jev-calib --name ar008_v4 --conformal --samples eval/calib/ar008_v4/samples.jsonl --out ar008_v4_conformal_q20 --min-items 20 --alphas 0.1,0.2
```

```
*conformal 표:…/eval/calib/ar008_v4_conformal_q20/conformal.md
================================================================================
raw α=0.10 문턱=0.9654 check 위험=0.034[0.008, 0.071] 유지=0.159 빈=0.624 | gov 위험=0.121 유지=0.123 빈=0.788
…
```

예 — run×질문 단위(계획서 원안, 비교용):

```bash
.venv/bin/python -m arag_app eval jev-calib --name ar008_v4 --out ar008_v4_conformal_run --conformal-unit run --conformal --samples eval/calib/ar008_v4/samples.jsonl
```

```
raw α=0.05 문턱=0.9863 check 위험=0.000[0.000, 0.000] 유지=0.005 빈=0.984 | gov 위험=0.015 유지=0.023 빈=0.970
raw α=0.10 문턱=0.9654 check 위험=0.034[0.016, 0.058] 유지=0.159 빈=0.624 | …
```

보정용이 81문항으로 세어져 최소 30을 넘고 표가 나오지만, 반복 답을 독립으로 보아 구간이 실제보다 좁다(0.016~0.058 대 질문 단위 0.008~0.071).

예 — 표본을 새로 모으면서 이어서 만들기(평가 run 과 obs span 이 필요, AR-008 과 같음):

```bash
.venv/bin/python -m arag_app eval jev-calib --name scout08bq4_r2_v2a,scout08bq4_r2_gov --fit --conformal --out 새이름
```

(이번 작업에서는 돌리지 않음 — `--samples` 경로만 검증)

### 4.2 설정 키 (`config/config.toml` `[eval.calib]`)

| 키 | 뜻 | 기본값 | 예시 |
|---|---|---|---|
| `alphas` | α 목록 | `[0.05, 0.10, 0.15, 0.20]` | `alphas = [0.10, 0.20]` |
| `conformal_unit` | 교환가능 단위 (`question` · `run`) | `"question"` (설정에 없음 = 코드 기본값) | `conformal_unit = "run"` |
| `conformal_min_items` | 최소 보정용 문항 수 | `30` (설정에 없음) | `conformal_min_items = 20` |

`alphas` 만 설정 파일에 넣었고, 나머지 둘은 코드 기본값으로 돈다.

### 4.3 파이썬에서

```python
from arag_app.config import load_config
from arag_app.conformal import run_conformal
config = load_config("config/config.toml")
result = run_conformal(config, samples_path="eval/calib/ar008_v4/samples.jsonl",
                       out_dir="eval/calib/ar008_v4_conformal_q20", min_items=20)
row = result["tables"]["cal"]["rows"][1]          # α=0.10
print(row["threshold"], row["check"]["risk"], row["check"]["keep_rate"])
# 0.8410452681114253 0.03439153439153439 0.15944540727902945
```

## 5. 결과물

`eval/calib/<이름>/` 아래 (git 제외 폴더):

| 파일 | 내용 |
|---|---|
| `conformal.json` | `tables.raw` · `tables.cal` 의 `rows[]`: `alpha` · `threshold`(모두 거름이면 null + `all_filtered:true`) · `calib_risk` · `sentence_reference` · `calib`/`check`/`gov` 별 `risk` · `risk_ci` · `sentence_risk` · `sentence_risk_ci` · `keep_rate` · `empty_rate` · 개수, `skipped[]`(α · 사유), `baseline`(거르지 않을 때), `missing_basis`(보정 기준을 못 낸 사유) |
| `conformal.md` | 같은 내용의 표 (거르지 않음 기준 · raw 표 · cal 표 · 생략 사유) |
| `suggest.toml` | 끝에 `# >>> AR-012 …` ~ `# <<< …` 블록으로 `[verify.conformal]` 제안(α 0.10 행). AR-008 이 쓴 내용은 그대로 두고 이 블록만 다시 쓴다. 설정 파일은 바꾸지 않는다 |

`suggest.toml` 블록 예 (`ar008_v4_conformal_q20`):

```toml
# >>> AR-012 conformal 제안 (eval jev-calib --conformal 이 다시 쓰는 블록)
# AR-012 conformal 문턱 제안 — 보정용(calib) 문항만으로 정함. config 는 바꾸지 않았음
# 적용(US2)은 [jev.calibration].enabled = true 와 문턱 재확정(AR-008 SC-003) 릴리스 뒤에만 — 지금은 참고값
[verify.conformal]
alpha = 0.1
threshold = 0.8410        # 보정 확률 기준 J9 문턱
basis = "cal"
# check 위험 0.034 [0.008, 0.071] · 유지율 0.159 · 빈 응답 0.624
# gov 위험 0.121 [0.030, 0.227] · 유지율 0.123 · 빈 응답 0.788
# <<< AR-012 conformal 제안 끝
```

### 지표 정의

| 지표 | 정의 |
|---|---|
| 위험(risk) | 답마다 [통과한 라벨 문장 중 라벨 0 비율] (통과 라벨 문장 없으면 0) → 질문 안 평균 → 질문 평균. CRC 가 ≤ α 를 보장하는 값 |
| 문장 위험 | 통과한 라벨 문장을 모두 합친 미지지 비율 (spec 수락 2) |
| 유지율 | 라벨 무관 모든 J9 문장 중 통과 비율 |
| 빈 응답률 | 남는 문장이 0개인 답 비율 (라벨 None 문장도 셈 — 운영에서 답이 통째로 지워질 몫) |
| 문장 참고 문턱 | 보정용 라벨 문장을 합쳐 미지지 비율 ≤ α 인 가장 작은 τ (보장 없음, 비교용) |
| 문턱 계산 | 후보 = 보정용 라벨 문장의 고유 확률 + ∞. 큰 쪽부터 내려오며 (n/(n+1))·평균손실 + 1/(n+1) ≤ α 가 유지되는 가장 작은 후보 |

## 6. 문제 해결

| 증상 | 원인 · 고치는 법 |
|---|---|
| 모든 α 가 `생략 — 보정용 라벨 문항 27 < 최소 30` | 보정용 질문이 적다. 탐색이면 `--min-items 20`, 정식이면 보정용 질문을 늘린다 |
| `[error]conformal=>표본 파일 없음:… ` + 종료 코드 2 | `--samples` 경로가 틀렸다. 먼저 `eval jev-calib --name RUN…` 으로 표본을 모은다 |
| `[warn]conformal=>보정 확률 기준 생략 — 보정표 없음` | 결과 폴더에 `calibration.json` 도, `[jev.calibration].file` 도 없다 → raw 표만 나옴 |
| `보정표 모델 A ≠ [jev].model B` | 다른 Jev 모델의 보정표 — 그 모델로 `--fit` 을 다시 |
| `문턱=∞(모두 거름)` | 그 α 는 모든 문장을 지워야만 맞춤. J9 변별력(AUROC)이 낮거나 맨 위 확률 문장이 미지지 |
| α=0.10 인데 결과 폴더에 다른 α 만 | `--alphas` 를 줬는지 확인 (설정 `alphas` 보다 먼저) |

## 7. 검증 기록 (2026-12-17)

- `tests/test_conformal.py` 16개 통과 — CRC 문턱을 손으로 계산한 값과 비교, 확인용 라벨을 모두 뒤집어도 문턱 불변(누출 없음), 최소 표본 생략 사유, 같은 시드 같은 표, 교환가능 합성 표본에서 위험 ≤ α+0.05, 유지율 · 빈 응답(라벨 None 포함), raw · cal 두 기준(온도 보정 단조 → 문턱 = 보정된 raw 문턱), suggest.toml 블록 두 번 써도 하나 · AR-008 내용 보존, 보정표 모델 불일치.
- 전체 `pytest` 378개 통과 (22.7초).
- 실제 실행: 위 3절 · 4.1 명령 모두 돌려 출력 확인. 같은 명령 두 번 → `conformal.json` tables 같음(SC-005), 0.35초(SC-001). 없는 표본 경로 → 오류 한 줄 · 종료 코드 2.
- 숫자 해석은 `report/Conformal선택적답변_평가보고서_20261217.md`.
