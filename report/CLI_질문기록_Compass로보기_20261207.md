# CLI 질문 기록을 MongoDB Compass 로 보기 (2026-12-07)

CLI(`ask` · `chat`)로 물은 질문이 **어떤 경로로, 어떤 순서로, 얼마나 걸려** 답이 나왔는지 MongoDB Compass 에서 찾아보는 방법이다.

> 화면은 2026-12-07 이 Mac 의 Compass 에서 "넌 무슨일을 하는 에이전트야?" 질문 기록을 실제로 찾으며 찍었다 (`report/images/compass_*.jpg`).

---

## 0. 먼저 알아 둘 것

| 항목 | 내용 |
|---|---|
| 기록 DB | **`agentic_rag_obs`** (색인 DB `agentic_rag_sdp07` 와 따로) — `config.toml` 의 `[obs] db` |
| 질문 요약 | 컬렉션 **`runs`** — 질문 하나에 문서 하나 |
| 단계별 순서 · 시간 | 컬렉션 **`spans`** — 질문 하나에 문서 20 ~ 30개 (`run_id` 로 묶임) |
| 프롬프트 · 응답 전문 | 컬렉션 `span_payloads` — `[obs] level = "full"` 일 때만 (14일 보존) |
| 시간대 | `created_at` · `started_at` 은 **UTC** — 한국 시간 = 보이는 값 **+ 9시간** |

- **`--no-obs` 를 붙이면 기록이 안 남는다.** 기록을 보려면 빼고 묻는다.

  ```bash
  cd /Volumes/데이터/project/AgenticRAG
  .venv/bin/python -m arag_app chat
  ```

- `chat` 의 질문도 `ask` 와 똑같이 `kind: "ask"` 로 남고, 몇 번째 턴인지는 `turn` 에 있다.

---

## 1. Compass 접속

1. MongoDB Compass 를 연다.
2. 연결 주소: `mongodb://127.0.0.1:27017/?directConnection=true` → **Connect**.
3. 왼쪽 목록에서 **`agentic_rag_obs`** 를 펼친다.

![1. agentic_rag_obs DB 를 펼친 화면 — runs · spans 컬렉션](images/compass_1_obs_db.jpg)

---

## 2. 질문 찾기 — `runs`

1. 왼쪽에서 **`runs`** 를 누르고 **Documents** 탭.
2. 맨 위 검색창(Filter) 에 질문 일부를 넣는다.

   ```
   { question: /에이전트/ }
   ```

3. 검색창 오른쪽 끝 **Options** 를 눌러 아래 칸을 펼치고, **Sort** 칸에 최신순:

   ```
   { created_at: -1 }
   ```

4. **Find**.

![2. runs 검색 — 위 Filter 칸 · Options 를 펼친 Sort 칸 · 맨 위 결과의 _id](images/compass_2_runs_search.jpg)

- Filter 칸 아래 뜨는 작은 창은 **지난 검색 기록**이다 (눌러서 다시 쓸 수 있음). 화면처럼 Project 칸을 가릴 때가 있는데 무시해도 된다.
- 결과 맨 위 문서의 `_id` 가 3장에서 쓸 값이다.

### 2.1 `runs` 에서 볼 필드

| 필드 | 뜻 |
|---|---|
| `_id` | 실행 id (`r_날짜_시각_...`) — **3장에서 `spans` 를 찾는 열쇠** |
| `question` · `query` | 물은 질문 · **실제 검색 질의** (멀티턴이면 앞 질문이 붙어 있음) |
| `turn` | 대화 몇 번째 턴인지 |
| `route` · `route_upgraded` | 최종 경로(simple · complex) · simple 에서 complex 로 올라갔는지 |
| `qtype` | 질문 유형 (single · multi · reasoning …) |
| `timings_ms` | 단계별 **합계** 시간 (retrieve · analyze · summarize · reason · generate · verify · total) |
| `counts` | 서버 호출 수 · 토큰 수 (jev · qwen_large · qwen_small · embed · rerank) |
| `answer` · `refused` · `citations` | 답 · 거절 여부 · 인용한 근거(문서 제목 · 쪽) |
| `versions` | 그때 쓴 모델 · 프롬프트 · 설정 해시 |

- `timings_ms` · `counts` 는 **합계**라 순서는 안 보인다 → 3장.

---

## 3. 단계별 순서 · 측정값 — `spans`

1. 왼쪽에서 **`spans`** 를 누르고 **Documents** 탭.
2. Filter 에 2장의 `_id` 를 넣는다.

   ```
   { run_id: "r_20261207_035849_29829d3eac6d" }
   ```

3. **Options** 를 펼쳐서
   - **Sort**: `{ started_at: 1 }` ← **실행 순서대로** (1 = 오래된 것부터)
   - **Project**: `{ stage: 1, name: 1, started_at: 1, duration_ms: 1, status: 1, output: 1 }` ← 필요한 필드만
   - **Limit**: `50`
4. **Find**.
5. 결과 위의 보기 버튼에서 **Table**(표 아이콘)을 고르면 한 줄씩 보여 읽기 쉽다.

![3. spans 검색 조건 — Filter · Sort · Project · Limit (오른쪽 작은 창에 넣은 조건이 한꺼번에 보임)](images/compass_3_spans_search.jpg)

![4. spans 를 Table 보기로 — stage · name 이 실행 순서대로 23줄](images/compass_4_spans_table.jpg)

- `duration_ms` · `output` 열은 표 오른쪽에 있다 — 표를 **오른쪽으로 밀어서**(가로 스크롤) 본다.
- 표에서 `output` 칸을 누르면 안의 값이 펼쳐진다. 길면 JSON 보기(`{}` 아이콘)로 바꿔 한 문서씩 본다.
- 단계별 값(아래 3.2 표)을 실제로 읽으면 이렇다 (같은 실행, 터미널로 뽑음):

```
stage          name             duration_ms  output (요약)
               jev.batch           120.7
analyze_query  analyze_query       150.2     chitchat_p 0.48, qtype single
index          embed.batch         123.6
retrieve       retrieve            521.6     candidates 30, hits [...]
retrieve       rerank              364.9
analyze        analyze             874.9     judged [rel 0.46, 0.23, ...]
reason         reason              211.7     p_sufficient 0.43 → 부족
summarize      summarize          3598.1     notes [...]
               qwen_small.chat    1981.1     finish_reason stop
               qwen_small.chat    3596.4     finish_reason length (잘림)
               qwen_small.chat    1803.2     finish_reason stop
aggregate      aggregate             0.5     facts 4
reason         reason              237.1     p_sufficient 0.56 → 충분
               qwen_large.chat    5869.2     cached_tokens 214
generate       generate           5869.3     answer_chars 347, citations E1
verify         verify              854.8     sentences [p 0.17 ok false ...]
```

### 3.1 `spans` 필드 뜻

| 필드 | 뜻 |
|---|---|
| `stage` | 파이프라인 단계 (analyze_query · retrieve · analyze · summarize · aggregate · reason · generate · verify) |
| `name` | 실제로 한 일 — 단계 자체(`retrieve`) 또는 모델 호출(`jev.batch` · `jev.choice` · `embed.batch` · `rerank` · `qwen_small.chat` · `qwen_large.chat`) |
| `kind` | `stage`(단계) 또는 호출 |
| `parent_id` | 어느 단계 안에서 일어난 호출인지 |
| `started_at` | 시작 시각(UTC) — **이 값으로 정렬하면 실행 순서** |
| `duration_ms` | 걸린 시간 |
| `service_ms` | 호출 시간. `jev.batch` 만 서버가 알려 준 처리 시간(네트워크 뺀 값, 나머지는 `wait_ms`)이고, LLM(`qwen_*.chat`) · `embed.batch` · `rerank` 는 요청~응답을 이쪽에서 잰 값(네트워크 포함) [2026-12-07 고침] |
| `tokens_in` · `tokens_out` | LLM 호출의 입력 · 출력 토큰 |
| `ttft_ms` [2026-12-07] | 첫 토큰까지 걸린 시간(ms) = 요청~응답 − 서버 생성 시간. `qwen_large.chat` · `generate` span 에 있음 |
| `tps` [2026-12-07] | 생성 속도(토큰/초), 서버(mlx_vlm)가 잰 값 |
| `prefill_ms` · `decode_ms` [2026-12-07] | 서버가 입력을 처리한 시간 · 답 토큰을 만든 시간. A30 vLLM(`qwen_small.chat`)은 서버가 안 알려 줘서 비어 있음 |
| `status` · `error` | 성공 여부 · 오류 내용 |
| `output` | 단계 결과 요약 (아래) |

### 3.2 단계별 `output` 에서 볼 것

| 단계 | 볼 값 | 뜻 |
|---|---|---|
| analyze_query | `chitchat_p` · `qtype_probs` | 잡담 확률(높으면 검색 없이 끝) · 질문 유형 확률 |
| retrieve | `candidates` · `hits` | 후보 수 · 고른 청크 id |
| analyze | `judged[].rel` · `keep` | 근거마다 관련도 · 남겼는지 |
| reason | `p_sufficient` · `sufficient` | 근거가 충분한 확률 — 부족하면 재검색 · complex |
| summarize | `notes` | 4B 가 근거마다 뽑은 사실 |
| qwen_*.chat | `finish_reason` | `stop` = 정상, **`length` = 상한에 걸려 잘림** |
| generate | `answer_chars` · `citations` · `refused` | 답 길이 · 인용 · 거절 |
| verify | `sentences[].ok` · `p` | 답 문장이 근거와 맞는지 (false 면 근거와 안 맞는 문장) |

### 3.3 위 예시를 읽으면

1. 잡담 확률 0.48 → 잡담 기준을 못 넘어 **문서 검색으로 감**.
2. "에이전트" 라는 낱말에 ISM 매뉴얼의 "배치 에이전트" 청크가 걸림 (관련도 최고 0.46).
3. 1차 reason 부족(0.43) → **simple 에서 complex 로 올라감** (`runs.route_upgraded: true`).
4. 근거 3개를 4B 가 요약 — 하나가 400토큰 상한에 걸려 **3.6초**.
5. 2차 reason 충분(0.56) → qwen4 로 답 생성 5.9초.
6. verify 가 "저는 회사 문서 기반 질의응답 도우미" 같은 문장을 **근거와 안 맞음**으로 표시 (지금 설정 `action = "mark"` 라 답은 그대로 나감).

---

## 4. 매번 편하게 — 정렬 기본값 · 즐겨찾기

### 4.1 최신 기록이 맨 위에 오게

![5. Compass 설정 — 시간대 표시 · 기본 정렬](images/compass_5_settings.jpg)

- Compass **Settings**(`Cmd + ,`) → **General** → **Default Sort for Query Bar** → **`{ $natural: -1 }`** (최근에 들어간 문서부터).
  - `runs` 는 `_id` 가 날짜 · 시각으로 시작하므로 `{ _id: -1 }` 도 최신순.
- **이미 열려 있던 컬렉션 탭에는 바로 안 먹는다** → 탭을 닫고 다시 열거나 Compass 를 다시 켠다.
- Options 의 **Sort 칸에 값이 있으면 그 값이 먼저** 쓰인다 — 기본값을 쓰려면 비워 둔다.
- 같은 화면의 **Personal timezone display preference** 를 `UTC+09:00` 으로 바꾸면 Compass 가 시간을 **한국 시간으로 보여 준다** (저장은 그대로 UTC). 지금은 `UTC+00:00`.

### 4.2 자주 쓰는 질의 저장
1. `runs` 에서 Filter · Sort 를 넣고 Find.
2. 검색창 옆 **Save**(★) → 이름 예: "최신 질문".
3. 다음부터 왼쪽 **My Queries**(또는 Favorites)에서 한 번 누르면 된다.

---

## 5. Compass 없이 터미널에서 한 번에 보기

```bash
cd /Volumes/데이터/project/AgenticRAG
.venv/bin/python -c "
from pymongo import MongoClient
db=MongoClient('mongodb://127.0.0.1:27017/?directConnection=true')['agentic_rag_obs']
r=db.runs.find_one({'question':{'\$regex':'에이전트'}},sort=[('created_at',-1)])
for k in ['_id','turn','route','route_upgraded','qtype','query','answer','refused','timings_ms','counts']: print(f'*{k}:', r.get(k))
print('*단계:')
for s in db.spans.find({'run_id':r['_id']}).sort('started_at',1): print('\t', s.get('stage'), s['name'], s.get('duration_ms'), s['status'], str(s.get('output'))[:150])
"
```

- `'에이전트'` 자리에 찾을 질문 일부를 넣는다.

---

## 6. 프롬프트 · 응답 전문까지 보려면

- `config.local.toml`(git 제외)에 넣고 다시 묻는다.

  ```toml
  [obs]
  level = "full"
  ```

- 그러면 `span_payloads` 컬렉션에 단계별 프롬프트 · 응답 · thinking 이 남는다 (14일 뒤 자동 삭제). Filter `{ run_id: "r_..." }` 로 찾는다.
- 다 봤으면 그 절을 지워 `summary` 로 되돌린다 (전문은 용량이 크다).

---

## 7. 문제가 생기면

| 증상 | 확인할 것 |
|---|---|
| 물은 질문이 안 보인다 | `--no-obs` 를 붙였는지 · Sort 가 최신순인지 · 시간이 UTC(−9시간)인지 |
| `spans` 가 비어 있다 | `run_id` 를 따옴표까지 정확히 넣었는지 · `[obs] level` 이 `off` 가 아닌지 |
| `span_payloads` 컬렉션이 없다 | `level = "full"` 로 물은 적이 없음 (6장) |
| 기본 정렬이 안 먹는다 | 컬렉션 탭을 다시 열기 · Options 의 Sort 칸 비우기 (4.1) |
| 기록 DB 가 죽어 있었다 | `logs/obs-YYYYMMDD.jsonl` 에 대신 쌓임 → `.venv/bin/python -m arag_app obs replay-spool` 로 DB 에 넣기 |

- 관련 문서: [CLI 로 질문 · 답변 해 보기](CLI_질문답변_실행방법_20261207.md)
- 코드: 기록기 `packages/arag_app/arag_app/cli.py`(`make_recorder`), 단계 기록 `packages/arag_app/arag_app/pipeline.py`
