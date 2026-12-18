# AR-011 모순 라벨 (eval/polarity)

J9C(답 문장이 근거와 모순되는가) 품질을 재는 라벨 폴더입니다. `*.jsonl` 은 회사 · 정부 문서 근거 글이 들어 있어 git 에서 뺐습니다(`.gitignore`). 이 설명과 `make_labels.py` 만 추적합니다.

## 파일

| 파일 | 내용 |
|---|---|
| `make_labels.py` | 변조 라벨 만들기 · 수작업 후보 뽑기 · 합치기 |
| `labels_perturb.jsonl` | 변조 라벨 (source = perturb) |
| `manual_candidates.jsonl` | 실제 J9 에 걸린 문장 (label 빈칸) |
| `labels_manual.jsonl` | 위 후보에 사람이 label · note 를 채운 것 (source = manual) |
| `labels.jsonl` | 두 파일을 합친 최종 라벨 → `eval jev-calib --polarity-labels` 입력 |

## 한 줄 형식

```json
{"id": "P0001", "item_id": "A001", "set": "v2", "run": "ar010_base_v2",
 "sentence": "경조휴가는 7일입니다 [E1].", "evidence": ["근거 글", "…"],
 "label": "contradict", "source": "perturb", "kind": "number", "orig_sentence": "경조휴가는 5일입니다 [E1]."}
```

- `label` : `supported`(근거가 뒷받침) · `contradict`(근거와 반대) · `unsupported`(근거에 없음)
- `source` : `perturb`(자동 변조) · `manual`(사람 라벨) — 성적표를 따로 냅니다. 판단은 manual 기준
- `kind` : `orig`(AC 가 맞다고 본 답 문장 그대로) · `number`(숫자 바꿈) · `negation`(부정어 바꿈) · `swap`(다른 문서 문항 문장) · `addition`(근거에 없는 조건 덧붙임) · `j9_failed`(실제 걸린 문장)
- `evidence` : Verify 가 실제로 본 근거 글 (문장이 인용한 E번호의 근거, 인용이 없으면 전체 근거)

## 만들기

```bash
cd /Volumes/데이터/project/AgenticRAG
.venv/bin/python eval/polarity/make_labels.py --runs ar010_base_v2,ar010_stream_v2,ar009_kiwi_gov,ar009_skip_gov,ar009_norr_gov --per-kind 30
# manual_candidates.jsonl 을 읽고 label · note 를 채워 labels_manual.jsonl 로 저장한 뒤
.venv/bin/python eval/polarity/make_labels.py --merge
```

재료 run 은 결과 줄에 `evidence_texts` · `verify` 가 있고 AC 판정(`eval/ac/verdicts_<run>_*.jsonl`)이 있어야 합니다.

## 사람 검수 (AR-016)

<!-- [bong][2026-12-18] AR-016 검수 대기열 · 새 필드 · 합의 규칙 -->

후보를 한 건씩 터미널에서 보고 키 하나로 판정합니다. 판정마다 바로 `labels_review_<검수자>.jsonl` 에 한 줄 추가하므로 도중에 끝내도(`q` · Ctrl-C) 잃지 않고, 다시 열면 아직 안 본 후보부터 나옵니다.

```bash
cd /Volumes/데이터/project/AgenticRAG
.venv/bin/python -m arag_app eval polarity-review --reviewer bong                      # 기본 후보 = manual_candidates.jsonl
.venv/bin/python -m arag_app eval polarity-review --reviewer kim --file eval/polarity/labels_perturb.jsonl   # 두 번째 검수자
.venv/bin/python -m arag_app eval polarity-review --reviewer bong --redo               # 이미 판정한 줄도 다시 (마지막 판정이 이김)
.venv/bin/python -m arag_app eval polarity-review --agree bong,kim                     # 두 사람 Cohen κ · 혼동표 · 불일치 목록
.venv/bin/python eval/polarity/make_labels.py --merge                                  # 합의 결과까지 labels.jsonl 로
```

| 키 | 뜻 |
|---|---|
| `s` | supported — 근거가 문장을 뒷받침 |
| `c` | contradict — 근거와 반대 (숫자 · 부정 · 조건이 근거와 다름) |
| `u` | unsupported — 근거에 없는 내용 |
| `k` | 건너뜀 (저장 안 함 — 다음에 다시 나옴) |
| `n` | 메모 입력 (이어서 누르는 판정 줄의 `note` 에 붙음) |
| `e` | 근거 펼치기 (근거는 E번호별로 앞 600자만 보임) |
| `q` | 끝 |

- 후보 파일의 원래 `label`(Claude 라벨 등)은 화면에 보이지 않습니다 — 앞선 판정에 끌리지 않게.
- 같은 id 가 후보 파일에 두 번 있으면 한 번만 나옵니다.

### 새 필드 (기존 필드는 그대로, 추가만)

| 필드 | 뜻 |
|---|---|
| `verdict` | 그 검수자의 판정 (`supported` · `contradict` · `unsupported`) |
| `reviewer` | 검수자 이름. 합친 뒤에는 판정한 사람들 (`bong,kim`) |
| `reviewed_at` | 판정 시각 (`2026-12-19T10:02:11+09:00`). 합친 뒤에는 늦은 쪽 |
| `note` | 메모. 합친 뒤에는 `bong: … / kim: …` |
| `verdicts` | (두 사람 이상일 때만) `{"bong": "contradict", "kim": "contradict"}` |
| `label` | 최종 라벨 — 검수 파일 안에서는 `verdict` 와 같고, `--merge` 뒤에는 합의 결과 |

### 합의 규칙 (`make_labels.py --merge`)

1. 검수자 파일마다 같은 id 는 마지막 판정만 씁니다.
2. 한 사람만 판정한 id → 그 판정이 `label`.
3. 두 사람 이상이 모두 같은 판정 → 그 판정이 `label`.
4. 판정이 다르면 → `labels.jsonl` 에서 빼고 `review_pending.jsonl`(재검수 대기)로. 함께 다시 보고 한 사람이 `--redo` 로 고치면 다음 `--merge` 때 확정됩니다.
5. 검수한 id 는 같은 id 의 기존 라벨(변조 · 수작업)을 바꿉니다. 검수 파일이 하나도 없으면 예전 `--merge` 와 똑같습니다.
