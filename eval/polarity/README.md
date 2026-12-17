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
