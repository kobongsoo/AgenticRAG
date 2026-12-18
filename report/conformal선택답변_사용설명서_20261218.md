# Conformal 선택적 답변 2 · 3단계 (AR-012 US2 · US3) — 사용설명서 (2026-12-18)

> 1단계(α별 문턱 · 거래표 산출, `eval jev-calib --conformal`)는 [Conformal선택적답변_사용설명서_20261217.md](Conformal선택적답변_사용설명서_20261217.md) · [평가보고서](Conformal선택적답변_평가보고서_20261217.md)를 본다. 이 문서는 그 문턱을 **실제 답에 적용**하는 부분이다.

## 1. 무엇인가

답을 만든 뒤 Verify 블록이 문장마다 Jev J9("이 문장은 근거로 뒷받침되는가?") 확률을 낸다. 지금까지는 `[jev.thresholds].verify`(0.4) 미만이면 표시만 하거나(mark) 다시 생성했다(regenerate · delete).

`[verify].action = "conformal"` 로 바꾸면:

- **2단계 (US2)** — 보정된 J9 확률이 `[verify.conformal].threshold` 미만인 문장을 **다시 생성하지 않고 바로 지우고**, 끝에 "일부 내용은 문서에서 확인되지 않았습니다." 를 붙인다. 문턱은 1단계 표에서 "남은 문장의 미지지 비율 ≤ α" 가 되도록 고른 값이다.
- **3단계 (US3)** — 지우고 나니 남은 문장이 하나도 없고 `refuse_when_empty = true` 면, 답을 거절 문구 "제공된 문서에서 해당 내용을 찾을 수 없습니다." 로 바꾸고 `refused = true` 로 기록한다. 근거 목록(citations · 근거 문서 · 쪽)은 그대로 돌려준다.
- 스트리밍(AR-010) 중이면 이미 흘린 답을 `reset("verify")` 로 지우고 고친 답을 통째로 다시 흘린다 — delete 경로와 같은 방식.

**기본은 끔**(`action = "mark"`)이고, 끈 상태의 답 · 검증 기록 · span 모양은 이 변경 전과 바이트 단위로 같다.

> ⚠️ 2026-12-17 1단계 표(ar008_v4)에서는 "문장 유지율 ≥ 70% · 빈 응답 ≤ 10%" 를 함께 만족하는 α 가 없었다(α=0.10 → 문장 84% 삭제, 답 62% 빔). 그래서 **아직 켜지 않는다.** 켜기 전 재평가(T018)는 아래 6장.

## 2. 준비

- 새 패키지 · 서버 없음. 적용할 때 필요한 것은 Jev 보정표(`config/jev_calibration/jev-v4-q4_k_m.json`, AR-008)와 1단계에서 낸 `cal` 기준 문턱뿐이다.
- 문턱 비교만 더하므로 Jev 호출 수 · 지연은 늘지 않는다(검증 문장 수 그대로, LLM 재생성 없음).

## 3. 켜는 순서 (반드시 이 순서)

| 단계 | 할 일 | 왜 |
|---|---|---|
| ① | `[jev.calibration].enabled = true` (보정표 `model` 이 `[jev].model` 과 같아야 함) | 문턱이 보정 확률 기준이라, 보정이 꺼져 있으면 의미가 없음 |
| ② | 보정 확률 기준으로 `[jev.thresholds]` 재확정 (AR-008 SC-003) | 보정을 켜면 J2 · J6 · J9 문턱 뜻이 모두 바뀜 |
| ③ | `eval jev-calib --conformal` 로 표를 내고, 고른 α 행의 `cal` 문턱을 `threshold` 에 넣은 뒤 `action = "conformal"` | 문턱이 0 이면 적용 안 함 |
| ④ | (선택) `refuse_when_empty = true` | 전부 걸러진 답을 거절로 |

하나라도 빠지면 **시작할 때 경고 한 줄만 남기고 예전과 똑같이 동작**한다(아래 4.2).

### 설정 예 (`config/config.toml` 또는 따로 만든 설정 파일)

```toml
[jev.calibration]
enabled = true
file = "config/jev_calibration/jev-v4-q4_k_m.json"

[verify]
action = "conformal"

[verify.conformal]
alpha = 0.10                   # 기록용 — threshold 를 낸 표의 α 행
threshold = 0.8410             # 1단계 suggest.toml 제안값 (ar008_v4, α=0.10, basis cal)
basis = "cal"
refuse_when_empty = false
```

- `0.8410` 은 2026-12-17 표의 α=0.10 `cal` 문턱이다(`eval/calib/ar008_v4_conformal_q20/suggest.toml`). 보정용 질문이 27개뿐이라 `--min-items 20` 으로 낸 탐색값이므로 그대로 운영에 쓰지 말고 T018 재평가 뒤 정한다.

## 4. 사용법 자세히

### 4.1 설정 키

| 키 | 기본 | 뜻 | 예 |
|---|---|---|---|
| `[verify].action` | `"mark"` | `"conformal"` 이면 이 기능 사용 (regenerate · delete 와 배타) | `action = "conformal"` |
| `[verify.conformal].alpha` | `0.10` | 목표 미지지 비율 — 기록용(실행 기록 · 시작 메시지에 나옴) | `alpha = 0.05` |
| `[verify.conformal].threshold` | `0.0` | 보정 J9 확률 문턱. 0 이면 적용 안 함 + 경고 | `threshold = 0.8410` |
| `[verify.conformal].basis` | `"cal"` | `"cal"` 만 적용. `"raw"` 면 적용 안 함 + 경고 | `basis = "cal"` |
| `[verify.conformal].refuse_when_empty` | `false` | 전부 걸러지면 거절 문구 + 근거 유지 (false 면 안내 문구만 남음) | `refuse_when_empty = true` |

`--override` 로 바꿀 때는 `verify.conformal.threshold=…` 처럼 쓴다(파이프라인이 `conformal.` 로 시작하는 키를 `[verify.conformal]` 값으로 받는다):

```bash
.venv/bin/python -m arag_app eval run --set v2 --name ar012_conf_v2 \
  --override verify.action=conformal --override verify.conformal.threshold=0.8410
```

> `[jev.calibration].enabled` 는 `--override` 로 켤 수 없다(`jev` 절은 덮어쓰기 대상이 아님). 보정은 설정 파일로 켠다 — 예: `config/config.ar012.toml` 을 만들어 `--config` 로 넘긴다.

### 4.2 시작 메시지 — 경우별 (실제 `config/config.toml` 로 조립만 해 본 결과, LLM · Jev 호출 없음)

| 경우 | 시작 메시지 | Verify 문턱 |
|---|---|---|
| 기본 (`action = "mark"`) | (없음) | `None` |
| `action = "conformal"`, `threshold = 0` | `[warn]conformal 거르기 안 씀:[verify.conformal].threshold 가 0 — eval jev-calib --conformal 로 문턱을 정한 뒤 넣어야 함` | `None` |
| `action = "conformal"`, `threshold = 0.55`, 보정 끔 | `[warn]conformal 거르기 안 씀:Jev 보정이 적용되지 않음([jev.calibration] 끔 또는 보정표 모델 불일치) — conformal 거르기 안 함` | `None` |
| 보정 켬 + `threshold = 0.55` + `refuse_when_empty = true` | `*Jev 보정표:…/jev-v4-q4_k_m.json`<br>`*conformal 거르기:α=0.1 문턱=0.55 (cal) 빈 답 거절=True` | `0.55` |

- 경고가 난 경우 답은 예전과 같고, 실행 기록의 `verify.conformal` 에 `{"applied": false, "reason": "<경고 글>"}` 만 남는다.
- 보정표 모델이 `[jev].model` 과 다르면 AR-008 이 `[warn]Jev 보정표 안 씀:…` 을 내고, conformal 도 위 "보정 끔" 경고로 꺼진다.

### 4.3 답이 어떻게 바뀌나 — 예시 (가짜 Jev, `tests/test_verify_conformal.py` 와 같은 입력)

입력 답(문장 3개, 가짜 Jev 확률 0.95 · 0.62 · 0.20):

```
경조휴가는 5일입니다 [E1]. 휴가 신청은 3일 전에 합니다 [E2]. 회사가 축하금 100만원을 줍니다 [E1].
```

**문턱 0.5** — 0.20 문장만 지워짐:

```
answer : 경조휴가는 5일입니다 [E1]. 휴가 신청은 3일 전에 합니다 [E2].
일부 내용은 문서에서 확인되지 않았습니다.
refused: False
resets : ['verify']
conformal: {"applied": true, "alpha": 0.1, "threshold": 0.5, "basis": "cal", "removed": ["회사가 축하금 100만원을 줍니다 [E1]."], "checked": 3, "kept": 2, "empty": false, "refused_empty": false}
```

- `checked` = 검사한 문장 수(최대 `[verify]` 블록의 `max_sentences` 8), `kept` = 남은 문장 수 → 문장 유지율 2/3.
- `resets: ['verify']` — 스트리밍 화면이 한 번 지워지고 고친 답이 다시 나옴. 지운 문장이 없으면 reset 도 없다.

**문턱 0.99 · `refuse_when_empty = true`** — 전부 걸러짐:

```
answer : 제공된 문서에서 해당 내용을 찾을 수 없습니다.
refused: True
resets : ['verify']
conformal: {"applied": true, …, "removed": [3문장], "checked": 3, "kept": 0, "empty": true, "refused_empty": true}
```

- 같은 경우 `refuse_when_empty = false` 면 답은 안내 문구 한 줄("일부 내용은 문서에서 확인되지 않았습니다.")만 남고 `refused = false`.
- `max_sentences` 를 넘어 검사하지 않은 문장이 남아 있으면 빈 답으로 보지 않는다.

### 4.4 기록되는 것

| 위치 | 내용 |
|---|---|
| 결과 `verify.conformal` (평가 jsonl 의 `verify` 칸에도) | `applied · alpha · threshold · basis · removed(지운 문장) · checked · kept · empty · refused_empty` (적용 안 되면 `applied=false · reason`) |
| `verify.sentences[i].conformal_ok` | 문장별 문턱 통과 여부 (적용될 때만 키가 생김) |
| verify span `output.conformal` | `{"threshold", "failed"}` (적용될 때만) |
| `eval report` 요약 | `conformal_applied`(적용 문항 수) · `conformal_keep_rate`(남은 문장 / 검사한 문장) · `conformal_empty_rate`(전부 걸러진 문항 / 적용 문항) · `conformal_refused`(빈 답 거절 수) — 적용한 run 에만 나옴 |

`verify.verdict` · `failed` 는 여전히 `[jev.thresholds].verify` 기준이라 기존 지표(`verify_fail` 등)는 뜻이 그대로다.

## 5. 문제 해결

| 증상 | 원인 · 해결 |
|---|---|
| `[warn]conformal 거르기 안 씀:… threshold 가 0 …` | `[verify.conformal].threshold` 를 1단계 표의 `cal` 값으로 넣는다 |
| `[warn]conformal 거르기 안 씀:Jev 보정이 적용되지 않음…` | `[jev.calibration].enabled = true` 인지, 보정표 `model` 이 `[jev].model` 과 같은지 본다 (`--override` 로는 못 켬, 4.1) |
| `[warn]conformal 거르기 안 씀:… basis 는 "cal" 만 적용함:raw` | 원래 확률 기준 문턱은 참고값일 뿐 — `cal` 문턱을 쓴다 |
| 답이 거의 다 비어 버림 | 1단계 표대로라면 정상(α=0.10 에서 답 62% 빔). α 를 키우거나 켜지 않는다 — T018 결과로 판단 |
| `eval report` 에 `conformal_*` 칸이 없음 | 그 run 에서 conformal 이 한 번도 적용되지 않음(경고로 꺼졌거나 action 이 다름) |

## 6. 아직 안 한 것 — T018 재평가 (GPU 사용 가능해지면)

이 단계는 답 생성 LLM(qwen4, 8085)이 필요해 이번에 하지 않았다(맥 GPU 가 Cartridge 학습 중). 켜기 전에 아래를 재야 한다.

1. **기능 끔 회귀 (SC-003)** — 지금 설정으로 v2 확인용 70% 를 다시 돌려 AC 가 기준 run 과 같은지 (`eval compare` 로 차이 판단, AR-014).
2. **기능 켬 (SC-004)** — 보정 켬 + 문턱 재확정 설정 파일 + `verify.action=conformal` 로 v2 확인용 70% · gov 를 돌려 다음을 보고:
   - `eval report` 의 `conformal_keep_rate`(목표 ≥ 0.70) · `conformal_empty_rate`(목표 ≤ 0.10) · `conformal_refused`
   - AC 변화 (끔 대비)
   - 남은 문장의 미지지 비율(J9 대리 라벨 기준) ≤ α 인지 — 새 run 으로 `eval jev-calib --conformal` 을 다시 돌려 확인
3. 위 목표를 만족하는 α 가 없으면 기본 끔을 유지하고 그 근거를 평가 보고서로 남긴다.

```bash
# 예 (GPU 가 비었을 때) — 설정 파일 이름 · 문턱은 그때 정한 값으로
.venv/bin/python -m arag_app --config config/config.ar012.toml eval run --set v2 --name ar012_conf_v2a
.venv/bin/python -m arag_app eval report --name ar012_conf_v2a
```

## 7. 검증 기록 (2026-12-18)

| 항목 | 결과 |
|---|---|
| 새 시험 `tests/test_verify_conformal.py` | 18개 통과 — 설정 해석 6(끔 · 보정 끔 · threshold 0 · raw · 켬 · --override 키), Verify 블록 2(끔이면 모양 그대로 · conformal_ok), 파이프라인 4(mark 불변 · 미적용 · 삭제+reset · 전부 통과), 빈 답 3(거절+근거 유지 · 안내만 · 검사 안 한 문장 남음), 순수 함수 1, 보고서 2 |
| 전체 `pytest tests/ -q` | **498 통과 · 9 건너뜀** (가짜 LLM · 가짜 Jev, 서버 · GPU 안 씀) |
| ruff | 새 파일 2개 경고 0. 수정한 기존 파일 3개(pipeline · evaluate · verify block)는 경고 40건으로 master 와 같음(이번 변경으로 늘어난 것 없음) |
| 실제 설정으로 조립 | 4.2 의 네 경우 시작 메시지 · Verify 문턱 확인 (LLM · Jev 호출 없음) |
| 8085 · 8087 서버 | 안 씀 |

```bash
cd AgenticRAG && .venv/bin/python -m pytest tests/test_verify_conformal.py -q
```

## 8. 바뀐 파일

| 파일 | 바뀐 것 |
|---|---|
| `packages/arag_app/arag_app/conformal_apply.py` (새) | `conformal_settings()` 적용 조건 판단 · 경고, `filter_answer()` 문장 지우기 · 빈 답 판단 |
| `packages/arag_verify/arag_verify/block.py` | `VerifyConfig.conformal_threshold`, 문장 `conformal_ok`, `VerifyOutput.conformal_failed`, span `output.conformal` (문턱 없으면 모두 안 생김) |
| `packages/arag_app/arag_app/pipeline.py` | 조립 때 보정 적용 여부 검사 · 문턱 전달, `_apply_verify` 의 `conformal` 분기(`_apply_conformal`) — 재생성 없음, AR-010 reset |
| `packages/arag_app/arag_app/evaluate.py` | `report` 에 `conformal_*` 지표 |
| `config/config.toml` | `[verify.conformal]` 절(기본 끔) · 켜는 순서 주석 |
| `README.md` | 4.8 절에 AR-012 문단 |
