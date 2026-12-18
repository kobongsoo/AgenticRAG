# AgenticRAG

사내 규정 · 문서를 근거로 답하는 **적응형(Adaptive) Agentic RAG** 입니다.
질문을 보고 쉬운 질문은 한 번 검색해 바로 답하고(simple), 여러 근거를 엮거나 계산해야 하는 질문은
근거를 요약 · 통합 · 추론하고 필요하면 다시 검색한 뒤 답합니다(complex).

```
Retrieve → Analyze → Summarize → Aggregate → Reason → Generate → Verify
```

- 설계서 : [Plan/AgenticRAG_설계서_20261130.md](Plan/AgenticRAG_설계서_20261130.md)
- 질문 · 답변 실행 방법 : [report/CLI_질문답변_실행방법_20261207.md](report/CLI_질문답변_실행방법_20261207.md)
- 측정 · 개선 기록 : [doc/](doc/) (색인 1단계 ~ 보정 5단계, 정답률 개선 1~7회차, 생성 모델 비교 등)

---

## 1. 구성

| 역할 | 구성 | 설정 절 |
|---|---|---|
| 문서 파서 | [Struct-DocParse-OCR-rust](https://github.com/kobongsoo/Struct-DocParse-OCR-rust) DLL(`struct_docparse`) **0.7.0** — 블록 + 청크 | `[parser]` |
| 임베딩 · 리랭커 | bge-m3-ko · bge-reranker-v2-m3-ko (A30 GPU 서버 vLLM) | `[embed]` · `[rerank]` |
| 판단 모델 | **Jev-Style 2B v4** (`jev_server`) — J0~J9 질문에 확률로 답함 (경로 · 근거 관련도 · 충분성 · 검증) | `[jev]` |
| 생성 모델 | **qwen4-35b-a3b REAP 25% 판** (Mac `mlx_vlm.server`, 포트 8085) + q2 프롬프트 | `[llm]` · `[generate]` |
| 요약 · 통합 모델 | **Scout scout-0.8b** — qwen4 응답으로 증류한 0.8B 요약 모델 (Mac `mlx_vlm.server`, 포트 8087). 2026-12-15 부터, 예전 qwen4 · A30 Qwen3.5-4B ([보고서](report/Scout요약모델_적용_보고서_20261215.md)) | `[llm_small]` |
| 저장소 | MongoDB Atlas Local — `$vectorSearch` + `$search`(lucene.korean) 하이브리드, 기본 DB `agentic_rag_sdp07` | `[mongo]` |
| 실행 기록 | 질문 · 색인마다 단계 · 시간 · 호출을 MongoDB 에 남김 (장애 때는 `logs/obs-*.jsonl` 예비 파일) | `[obs]` |
| (선택) OKF 번들 | [OKF-WikiBuilder](https://github.com/kobongsoo/OKF-WikiBuilder) DLL 로 만든 지식 번들 색인 · 세 갈래 검색 · 목차 탐색(okf_nav) | `[okf]` · `[retrieve.okf]` |
| (선택) 온톨로지 그래프 | 규정에서 엔티티 · 관계를 뽑아 그래프 근거를 더함 — **기본 끔** | `[graph]` |

서버 주소는 모두 `config/config.toml` 에 있습니다.

### 추가 기능 현황 (백로그 AR-xxx, 2026-12-18 기준)

개발 백로그 「제품 기능·기술 개발 후보」 AgenticRAG 탭에서 **완료**로 닫은 항목입니다. 기본값은 지금 `config/config.toml` 기준입니다.

| ID | 기능 | 기본 | 설정 · 명령 | 문서 |
|---|---|---|---|---|
| AR-001 | 클레임 단위 충분성 판정 · 표적 재검색 | 끔 | `[agent].claim_mode` | [사용설명서](report/클레임판정_사용설명서_20261216.md) · [평가](report/클레임판정_평가보고서_20261216.md) |
| AR-002 | OKF 번들 점검 · 오류장부 | 명령 | `lint-okf`, `[okf.lint]` | [사용설명서](report/OKF_번들점검_사용설명서_20261216.md) |
| AR-003 | 문서 판(버전) 필터 — 현행 판 우선 | **켬** | `[retrieve].version_filter = "current"`, `versions` | [사용설명서](report/판필터_사용설명서_20261216.md) · [평가](report/판필터_평가보고서_20261216.md) |
| AR-004 | 규정 판 간 상충 시점 안내 · 판별 개정 요지(조문 차이 + 한 줄 요약) · 판 비교 질문 요지 근거 (요지 생성 · 평가는 GPU 사용 가능해지면) | 상충 안내 **켬** · 요지 끔 | `[versions]` (`conflict_note` · `summary_in_conflict` · `summary_evidence`), `versions --summarize [--apply] [--force]` | [사용설명서(상충 안내)](report/판상충_시점안내_사용설명서_20261217.md) · [사용설명서(개정 요지)](report/개정요지_사용설명서_20261218.md) |
| AR-005 | OpenTelemetry 내보내기 · RAGAS 지표 | 끔 | `[obs.otel]`, `eval ragas` | [사용설명서](report/OTel_RAGAS_사용설명서_20261216.md) · [평가](report/OTel_RAGAS_평가보고서_20261216.md) |
| AR-006 | 운영 콘솔 1단계 — 실행 기록(run · span · 근거 · 단계 지표) 읽기 화면, 로컬 전용 | 명령 | `console`, `[console]` (선택 설치 `[console]`) | [사용설명서](report/운영콘솔_사용설명서_20261218.md) |
| AR-007 | MCP 서버 (ask · search · get_source, ACL 유지) | 명령 | `mcp --groups` | [사용설명서](report/MCP서버_사용설명서_20261216.md) · [평가](report/MCP서버_평가보고서_20261216.md) |
| AR-008 | Jev 확률 보정표 · 분포 감시 | 끔 | `[jev.calibration]`, `eval jev-calib` · `jev-drift` | [사용설명서](report/Jev보정_사용설명서_20261216.md) · [평가](report/Jev보정_평가보고서_20261216.md) |
| AR-009 | 리랭커 적응형 생략 · BM25 분석기 변형 | 끔 (Nori 유지) | `[retrieve.adaptive_rerank]`, `[mongo].text_variant` | [사용설명서](report/리랭커생략_BM25분석기_사용설명서_20261216.md) · [평가](report/리랭커생략_BM25분석기_평가보고서_20261216.md) |
| AR-010 | 답변 스트리밍 (진행 · 근거 먼저, 답은 토큰 단위) | **켬** | `[cli].stream`, `--no-stream` | [사용설명서](report/답변스트리밍_사용설명서_20261216.md) · [평가](report/답변스트리밍_평가보고서_20261216.md) |
| AR-015 | 멀티턴 거절 회복 — 거절이면 앞 대화 없이 다시 답하기 · 일상어 → 규정 용어 사전 추가 질의 · 사례 모양 평가셋 shift2 후보 (평가는 GPU 사용 가능해지면) | 끔 | `[routing].history_free_retry`, `[retrieve].term_map` · `config/term_map.yaml`, `eval run --set shift2` | [사용설명서](report/멀티턴거절회복_사용설명서_20261218.md) |
| AR-016 | 평가셋 확장 1단계 — 모순 라벨 검수 대기열 · 두 검수자 κ · 문서군별 보정표 · 평가셋 겹침 검사 (2단계 라벨 · 문항 작성은 검수자 몫) | 명령 | `eval polarity-review`, `eval jev-calib --group-by set`, `eval split-check` | [사용설명서](report/평가셋확장_검수라벨_사용설명서_20261218.md) · [평가](report/평가셋확장_검수라벨_보고서_20261218.md) |
| AR-017 | 그림 · 표 쪽 숫자 채움 OCR — 그림이 있고 글자층 숫자가 적은 PDF 쪽만(표만 있는 쪽은 `figure_ocr_tables`, 기본 끔) 렌더해 파서 OCR(CPU), 숫자가 충분히 늘면 같은 쪽 청크(`ocr_fill`) 추가 · KoPub 그림 PDF 가져오기 (효과 측정은 GPU 사용 가능해지면) | 끔 | `[parser].figure_ocr*` (선택 설치 `arag_parse[figure_ocr]`), `status --ocr-pages`, `eval kopub-import --with-image` | [사용설명서](report/그림쪽OCR채움_사용설명서_20261218.md) |

### 질문 경로 (`[routing]`)

| 경로 | 언제 | 흐름 |
|---|---|---|
| direct | 잡담 · "넌 누구야?" 같은 질문 (J0) | 검색 없이 바로 답 |
| simple | 단일 사실 · 절차 질문이고 근거가 적을 때 (J1 · J4) | Retrieve → Analyze → Generate → Verify |
| complex | 그 밖 (여러 근거 · 비교 · 계산) | + Summarize → Aggregate → Reason(계산 유형만) → 부족하면 재검색 (최대 3라운드) |

- simple 에서 거절했는데 근거가 충분해 보이면 complex 로 한 번 다시 갑니다(`refusal_retry`).
- complex 는 라운드 · Jev 호출 · LLM 호출 · 시간 상한(`[agent]`)을 넘으면 바로 답을 씁니다.
- [2026-12-16] 클레임 단위 충분성 판정(AR-001, 기본 끔) — 근거가 부족한 항목만 골라 다시 찾습니다.

| `[agent]` 키 | 기본값 | 뜻 |
|---|---|---|
| `claim_mode` | `"off"` | `off` = 예전 J6 · J7 만, `facts` = 사실 클레임마다 J6C · 질문 열거 항목은 J7 로 판정 |
| `claim_threshold` | `0.5` | 클레임 확률이 이 미만이면 부족 → 그 항목만 재검색 |
| `max_claims` | `6` | 한 번에 판정할 클레임 상한 (중복 합치기는 `min_claim_overlap`) |

켜 본 설정은 `config/config.claim.toml`, 설명은 `report/클레임판정_사용설명서_20261216.md` 에 있습니다.

---

## 2. 폴더

| 폴더 | 내용 |
|---|---|
| `packages/` | 단계별 파이썬 패키지 (모노레포, 각자 `pyproject.toml`) |
| `packages/arag_app` | CLI · 파이프라인 조립 · 평가 · 온톨로지 구축 (`python -m arag_app`) |
| `packages/arag_core` | 공통 계약(contracts) · 포트 · 기록기 · 글 처리 |
| `packages/arag_adapters` | 바깥 서버 연결 — MongoDB 검색 · 저장, 임베딩, 리랭커, Jev, LLM, 세 갈래 검색 |
| `packages/arag_parse` | sdp DLL 파싱 · 정규화 · 증분 색인기 |
| `packages/arag_query` · `arag_retrieve` · `arag_analyze` · `arag_summarize` · `arag_aggregate` · `arag_reason` · `arag_replan` · `arag_generate` · `arag_verify` | 단계 블록 하나씩 |
| `packages/arag_okf` | OKF 번들 펼치기 · 색인 · 목차 탐색(nav) · DLL 바인딩 |
| `packages/arag_extract` · `arag_graph` | 온톨로지 추출 · 그래프 근거 |
| `src/agentic_rag/jev_server` | Jev 판단 서버 (A30 에 띄우는 FastAPI + Dockerfile) |
| `tests/` | 단위 시험 (pytest) |
| `tools/` | 측정 도구 — A30 서버 벤치, Jev 문턱 보정, Qwen 속도, 질문 추적(trace), MongoDB 확인 |
| `eval/` | AC 판정 지침 · 평가 결과(`runs/`, git 제외) |
| `finetune/` | 답변 모델 LoRA · SFT 실험 (결과 요약 `RAG_LORA_결과.md`) |
| `dataset/` | 원본 문서 · 평가셋 (회사 규정이라 **git 제외**) |
| `Plan/` · `doc/` · `report/` | 설계서 · 측정 기록 · 보고서와 사용설명서 |
| `docker/` | vLLM 이미지 |

---

## 3. 준비

### 3.1 설치

파이썬 3.12 가상환경에 패키지를 편집 모드로 설치합니다.

```bash
cd AgenticRAG
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e packages/arag_core -e packages/arag_adapters -e packages/arag_parse \
  -e packages/arag_query -e packages/arag_retrieve -e packages/arag_analyze -e packages/arag_summarize \
  -e packages/arag_aggregate -e packages/arag_reason -e packages/arag_replan -e packages/arag_generate \
  -e packages/arag_verify -e packages/arag_extract -e packages/arag_graph -e packages/arag_okf -e packages/arag_app
```

파서 DLL 은 `../Struct-DocParse-OCR-rust/dist/` 의 0.7.0 릴리스 묶음을 씁니다(`[parser].lib_path`, 0.7.0 보다 낮으면 시작할 때 오류).

### 3.2 켜 두어야 할 서버

| 서버 | 쓰임 |
|---|---|
| qwen4 생성 서버 (Mac, 8085) | 답 생성 · 추론 |
| Scout 요약 서버 (Mac, 8087) | 근거 요약 · 통합 (complex 경로) |
| 임베딩 · 리랭커 · Jev (A30) | 질문 벡터 · 재정렬 · 판단 |
| MongoDB Atlas Local (도커, 27017) | 색인 · 실행 기록 |

```bash
mlx_vlm.server --model /Volumes/데이터/model/qwen4-35b-a3b-reap25-ssd --port 8085 --enable-thinking
mlx_vlm.server --model /Volumes/데이터/model/scout-0.8b-sum --host 127.0.0.1 --port 8087
```

`[llm].model` · `[llm_small].model` 은 각 서버의 `--model` 값과 글자까지 같아야 합니다(다르면 요청마다 모델을 다시 불러옴). thinking 은 요청마다 끕니다.

### 3.3 설정 파일

설정 파일은 모두 `config/` 폴더에 있습니다 (2026-12-16 옮김). 설정 안의 상대경로는 `config/` 의 위 폴더(프로젝트 폴더) 기준이고, `--config config.qwen38.toml` 처럼 이름만 주면 `config/` 안에서 찾습니다.

- `config.toml` — 기본 설정 (모든 값에 뜻 · 단위 · 측정 근거 주석)
- `config.local.toml` — 이 컴퓨터에서만 덮어쓸 값 (git 제외)
- `config.*.toml` — 실험용 사본. `--config` 로 고릅니다.
  - `config.qwen38.toml` : 생성 모델 Qwen3.8-27B (8080) + g2 프롬프트
  - `config.reap25.toml` · `config.reap50.toml` : REAP 가지치기 판 비교
  - `config.okf*.toml` : OKF 번들 · 세 갈래 검색 · 목차 탐색 실험
  - `config.s2b_*.toml` : 소형(2B · 0.8B) 답변 모델 SFT 시범
- DB 이름 우선순위 : `--db` > `config.local.toml` > `config.toml`

---

## 4. 쓰기

모든 명령은 저장소 폴더에서 실행합니다. 공통 옵션은 `--config <파일>` · `--db <DB 이름>` 입니다.

### 4.1 색인

```bash
.venv/bin/python -m arag_app index                 # 증분 색인 ([index].roots — 새 · 바뀐 문서만, 사라진 문서는 지움)
.venv/bin/python -m arag_app index --force         # 모두 다시 (임베딩은 캐시)
.venv/bin/python -m arag_app index --root dataset/회사문서 --no-prune
.venv/bin/python -m arag_app status                # 문서 · 청크 수, 실패 문서
.venv/bin/python -m arag_app obs replay-spool      # MongoDB 장애 때 쌓인 기록 예비 파일 넣기
```

### 4.2 질문하기

```bash
.venv/bin/python -m arag_app ask --mode auto "경조사 휴가는 며칠이야?"   # 질문 하나 (답 · 근거 · 단계별 시간 · 경로)
.venv/bin/python -m arag_app chat --mode auto --no-obs                   # 대화형 (/new 새 대화 · /detail 자세히 · /quit 끝)
```

- `--mode auto` 가 운영과 같은 자동 경로입니다. `ask` 는 빼면 simple 입니다.
- `chat` 은 이어서 묻는 질문일 때만 앞 질문을 검색 질의에 붙입니다.
- 답은 **스트리밍**으로 나옵니다(AR-010, 기본 켬) — 진행 단계와 근거가 먼저 보이고 답은 토큰 단위로 이어집니다. 한 번만 끄려면 `--no-stream`, 늘 끄려면 `[cli].stream = false`. 답을 다시 만드는 경우(한자 고쳐 쓰기 · 거절 재시도 · Verify 재생성)에는 화면의 답을 지우고 다시 씁니다.
- 문서 판 필터(AR-003, 기본 켬)로 같은 규정의 옛 판은 빼고 현행 판을 근거로 씁니다. 날짜를 지정한 판 비교 질문은 모든 판을 봅니다.

### 4.3 평가

```bash
.venv/bin/python -m arag_app eval run --set v2 --mode auto --name base     # 평가셋 돌리기 (끊겨도 이어서) → eval/runs/base.jsonl
.venv/bin/python -m arag_app eval report --name base                       # 검색 · 경로 · 시간 요약
.venv/bin/python -m arag_app eval packets --name base                      # AC 판정 묶음 만들기 (판정은 Claude, eval/ac_judge_guide.md)
.venv/bin/python -m arag_app eval score --name base                        # AC 점수
.venv/bin/python -m arag_app eval search --set mismatch --name s_mm        # 검색 방식 비교 (답 생성 없음)
.venv/bin/python -m arag_app eval run --set v2 --name x --override graph.enabled=true   # 설정 한 값만 바꿔 돌리기
```

| 평가셋 | 내용 | DB |
|---|---|---|
| `v2` | 기본 평가셋 (회사 규정 질문 · 정답 · 근거 문서) | 기본 |
| `mismatch` | v2 질문을 문서와 다른 낱말로 바꾼 것 (검색 강건성) | 기본 |
| `gov` | 정부문서 새 문항 (과적합 확인용) | `agentic_rag_gov` |
| `onto` | 다중 홉 · 열거 · 판 비교 · 상충 · 계산 · 답 없음 26문항 | 온톨로지 DB |

점수는 AC(Answer Correctness = 사실 F1 0.75 + 코사인 0.25, RAGAS · DecideRAG 와 같음)입니다.

**RAGAS 참고 지표 (AR-005, 선택)** — 평가가 끝난 뒤 따로, 답변 모델과 **다른** 로컬 채점 모델로 context precision · context recall · faithfulness 를 잽니다. `eval run` 이 결과 줄에 근거 글(`evidence_texts`)을 저장하고, `eval ragas` 는 그 저장본만 읽습니다. 채점 중에는 채점 서버 · `[embed]` 밖으로 나가는 연결을 막습니다. 자세한 쓰는 법은 [report/OTel_RAGAS_사용설명서_20261216.md](report/OTel_RAGAS_사용설명서_20261216.md).

```bash
uv pip install --python .venv/bin/python ragas==0.4.4                      # 선택 설치
.venv/bin/python -m arag_app eval run --set v2 --mode auto --name r1      # ① 평가 (8085 단독)
mlx_vlm.server --model mlx-community/Qwen3.8-27B-4bit --host 127.0.0.1 --port 8090 --prefill-step-size 256 --kv-bits 4   # ② 채점 서버 (평가 끝난 뒤, 두 옵션 없으면 8085 와 함께 GPU 메모리 부족)
.venv/bin/python -m arag_app eval ragas --name r1 --judge-config ragas_judge_qwen38.toml   # ③ 채점 → eval/runs/r1.ragas.<채점모델>.json
.venv/bin/python -m arag_app eval report --name r1                         # AC 옆에 "ragas" 로 보임
```

<!-- [bong][2026-12-17] AR-014 eval compare · agree -->
**두 결과 비교 (AR-014)** — 기능을 켠 실행과 끈 실행의 AC 차이가 우연 범위인지 한 번에 판단합니다. 같은 문항끼리 짝지어 문항 단위 부트스트랩(1,000회 · 시드 0) 95% 구간, 이긴/진/비긴 문항 수와 부호 검정 p, 최소 검출 차이(MDE)를 내고 **채택 가능**(구간 하한 > 0) / **차이 없음**(0 포함) / **악화**(상한 < 0) 로 판정합니다. 새 판정 · 모델 호출 없이 `.ac.json` 만 읽어 1초 안에 끝나고, 결과는 `eval/compare/<기준>__vs__<비교>/compare.{json,md}` 에 남습니다. 이름을 쉼표로 여러 개 주면 같은 설정의 여러 회를 문항별로 평균합니다. 평가셋이나 판정 방식(답만 / 답+근거)이 다르면 비교를 거부합니다(종료 코드 2). 자세한 쓰는 법은 [report/평가비교_사용설명서_20261217.md](report/평가비교_사용설명서_20261217.md).

```bash
.venv/bin/python -m arag_app eval compare --name base_a,base_b,base_c --vs new1,new2   # 기준 3회 vs 비교 2회
.venv/bin/python -m arag_app eval compare --name base --vs new --metric f1             # 사실 F1 로 비교 (ac | f1 | cos)
.venv/bin/python -m arag_app eval agree --name base --judges claude,qwen4              # 판정자 2종 일치도 (Cohen κ)
```

<!-- [bong][2026-12-17] AR-013 KoPub-VDR 페이지 검색 평가 -->
**공개 공공문서 페이지 검색 평가 (AR-013, KoPub-VDR)** — 삼성SDS 공개셋(공공문서 361건 · 40,781쪽 · 600문항, CC BY-SA 4.0)으로 지금 검색의 **쪽 단위** Recall@1·3·5 를 잽니다. 공개본에는 원본 PDF 가 없어(쪽 이미지 + 추출 글) `kopub-import` 가 쪽마다 추출 글을 글자 층 PDF 한 쪽으로 다시 써서 기존 색인이 쪽 번호를 얻게 합니다. 전용 DB(`agentic_rag_kopub`, 또는 `agentic_rag_kopub_<꼬리>`)에서만 돌고 운영 DB 로는 거부합니다(종료 코드 2). 1단계 결과: 운영 방식 쪽 단위 Recall@3 0.697(논문 BGE-M3 0.68), 시각형 0.584 — OCR 글 우선 색인이면 0.772 · 시각형 0.758. 결과·판단은 [report/KoPubVDR_페이지검색_평가보고서_20261217.md](report/KoPubVDR_페이지검색_평가보고서_20261217.md), 쓰는 법은 [report/KoPubVDR_페이지검색_사용설명서_20261217.md](report/KoPubVDR_페이지검색_사용설명서_20261217.md).

```bash
.venv/bin/python -m arag_app eval kopub-import --name kopub --src dataset/KoPub_VDR/_raw                 # 원본 → PDF · 평가셋
.venv/bin/python -m arag_app --db agentic_rag_kopub index --root dataset/KoPub_VDR/docs --no-prune --no-obs
.venv/bin/python -m arag_app --db agentic_rag_kopub eval search --set kopub --name kopub_base --variants text,vector,hybrid_1_1+rerank
.venv/bin/python -m arag_app --db agentic_rag_kopub eval kopub-diag --name kopub_base --candidates kopub_dump   # 놓친 문항 원인 · 방식 비교
```

### 4.4 OKF 번들 (선택)

```bash
.venv/bin/python -m arag_app build-okf [--no-llm]                          # 원본 문서 → OKF 번들 (OKF-WikiBuilder DLL, 증분)
.venv/bin/python -m arag_app --db agentic_rag_okf index-okf --mode okf     # 번들 개념 색인 (okf | hybrid)
.venv/bin/python -m arag_app eval nav --set v2 --name okfnav_v2            # 검색 없이 목차 · 링크를 따라 답하기
.venv/bin/python -m arag_app lint-okf [--fail-on error|warn]               # 번들 점검 → <번들>/.okf-lint/errorbook.yaml (AR-002)
```

세 갈래 검색(원본 BM25 + 원본 벡터 + OKF 갈래) 설정과 7가지 방식 비교는 [report/세갈래검색_사용설명서_20261211.md](report/세갈래검색_사용설명서_20261211.md) 8장에 있습니다. **기본은 OKF 를 쓰지 않습니다**(`[retrieve.okf].enabled = false`).

### 4.5 온톨로지 그래프 (선택, 기본 끔)

```bash
.venv/bin/python -m arag_app --db agentic_rag_onto onto build [--force] [--doc 경조사]
.venv/bin/python -m arag_app --db agentic_rag_onto onto status | show 대표이사 | export --out eval/kg/kg.jsonl
```

### 4.6 표준 관측 내보내기 — OpenTelemetry (선택, 기본 끔)

MongoDB 실행 기록(`agentic_rag_obs`)은 그대로 두고, 같은 run · span 을 OTLP 로 Jaeger · Langfuse 같은 추적 도구에 사본으로 보냅니다(AR-005).

```bash
uv pip install --python .venv/bin/python opentelemetry-sdk==1.46.1 opentelemetry-exporter-otlp-proto-http==1.46.1
docker compose -f docker/otel/docker-compose.yml up -d     # 개발용 Jaeger (compose 가 없으면 bash docker/otel/run-without-compose.sh up)
# config/config.toml [obs.otel] enabled = true
.venv/bin/python -m arag_app ask --mode auto "경조사 휴가는 며칠이야?"   # → 브라우저 http://localhost:16686 , Service agentic-rag
```

원문(질문 · 답 · 프롬프트)은 `[obs].level = "full"` 일 때만 span 속성에 들어갑니다. 수신기가 죽어 있어도 답변은 그대로 나갑니다.

### 4.7 MCP 서버 — Claude Desktop · Claude Code 에서 묻기 (선택)

stdio MCP 서버로 도구 `ask` · `search` · `get_source` 를 엽니다(AR-007). 보기 범위 그룹은 `--groups` 로 정하고, 그룹을 좁히면 ACL 을 못 지키는 OKF · 그래프 경로는 꺼집니다. 자세한 것은 [report/MCP서버_사용설명서_20261216.md](report/MCP서버_사용설명서_20261216.md).

```bash
uv pip install --python .venv/bin/python "mcp==2.3.0"
claude mcp add agentic-rag -- /Volumes/데이터/project/AgenticRAG/.venv/bin/python -m arag_app --config /Volumes/데이터/project/AgenticRAG/config/config.toml mcp
```

`--groups` 는 실행하는 사람이 정하는 **보기 범위 설정**이지 보안 경계가 아닙니다(사용자별 권한은 2단계 HTTP + 토큰).

### 4.8 Jev 확률 보정 (선택, 기본 끔)

판정(J2 · J6 · J7 · J9)마다 Jev 확률이 실제 맞을 비율과 맞도록 보정표(온도 스케일링 · Platt)를 만들고, 운영 중에는 정답 없이 분포만 감시합니다(AR-008). 자세한 것은 [report/Jev보정_사용설명서_20261216.md](report/Jev보정_사용설명서_20261216.md).

```bash
uv pip install -e "packages/arag_app[calib]"
.venv/bin/python -m arag_app eval jev-calib --name RUN_V2A,RUN_V2B,RUN_GOV --fit --calib-out config/jev_calibration/jev-v4-q4_k_m.json
.venv/bin/python -m arag_app eval jev-drift --name drift_today --days 7
```

보정표를 켜는 것(`[jev.calibration].enabled = true`)과 문턱 재확정은 같은 릴리스에서 합니다 — 켜면 `[jev.thresholds]` 의 뜻이 "보정된 확률 기준"으로 바뀝니다.

<!-- [bong][2026-12-17] AR-011 모순 판정 -->
**답 문장 모순 판정 (AR-011, 기본 끔)** — `[verify] polarity = true` 면 J9 에 걸린 문장에만 J9C "이 문장은 근거와 모순되는가?" 를 더 물어 `contradict`(근거와 반대) / `unsupported`(근거에 없음)로 나눠 기록 · 표시만 합니다(`[verify].action` 은 그대로). 라벨로 품질 재기: `eval jev-calib --name ar011_pol --polarity-labels eval/polarity/labels.jsonl --fit`. 자세한 것은 [report/모순판정_J9C_사용설명서_20261217.md](report/모순판정_J9C_사용설명서_20261217.md).

<!-- [bong][2026-12-18] AR-012 conformal 선택적 답변 -->
**Conformal 선택적 답변 (AR-012, 기본 끔)** — `eval jev-calib --conformal` 이 α별 J9 문턱과 거래표(미지지 비율 · 문장 유지율 · 빈 응답률)를 내고, `[verify].action = "conformal"` 이면 보정 J9 확률이 `[verify.conformal].threshold` 미만인 문장을 다시 생성 없이 지웁니다(`refuse_when_empty = true` 면 전부 걸러질 때 거절 문구 + 근거 유지). 켜는 순서: ① `[jev.calibration].enabled = true` → ② 보정 확률 기준으로 `[jev.thresholds]` 재확정 → ③ 표의 `cal` 문턱을 넣고 `action = "conformal"`. 보정이 꺼져 있거나 문턱이 0 이면 경고만 남기고 예전과 똑같이 동작합니다. `eval report` 에 `conformal_keep_rate`(문장 유지율) · `conformal_empty_rate`(빈 응답률)가 나옵니다. 자세한 것은 [report/conformal선택답변_사용설명서_20261218.md](report/conformal선택답변_사용설명서_20261218.md).

<!-- [bong][2026-12-18] AR-006 운영 콘솔 1단계 -->
### 4.9 운영 콘솔 — 실행 기록 보기 화면 (선택)

obs DB(`agentic_rag_obs`)의 질문 목록 · 단계 시간 막대 · 답 · 근거 · Verify · 단계별 p50/p95 를 브라우저로 봅니다(AR-006). **읽기 전용**이고 기본은 이 컴퓨터(127.0.0.1)에서만 열립니다. 원문(근거 글 · 프롬프트)은 `[obs].level = "full"` 로 기록된 만큼만 보입니다. 자세한 것은 [report/운영콘솔_사용설명서_20261218.md](report/운영콘솔_사용설명서_20261218.md).

```bash
uv pip install -e "packages/arag_app[console]"
.venv/bin/python -m arag_app console            # → http://127.0.0.1:8090/
```

### 4.10 시험

```bash
.venv/bin/python -m pytest tests -q
```

---

## 5. 지금 성적 (2026-12-12 기준)

| 구성 | v2 AC (90문항) | gov AC (33문항) |
|---|---|---|
| qwen4 원본 + q2 | 0.842 (3회 평균) | 0.753 |
| **qwen4 REAP 25% + q2 (운영)** | **0.833** (3회 평균) | **0.766** |
| Qwen3.8-27B + g2 | 0.818 | 0.736 |
| OKF 혼합 색인 최고 (okf_mix2) | 0.862 (시간 +38%) | — |

- REAP 25% 판은 점수 차이가 측정 흔들림 안이고 GPU 메모리를 약 4.5GB 줄여 운영 판으로 씁니다 (`../REAP`).
- 평균 시간은 simple 약 6초, complex 약 23초이고, complex 시간의 절반 이상이 근거 요약(Summarize)입니다 → **2026-12-15 부터 요약 · 통합을 scout-0.8b 로 바꿔 품질은 같고 문항당 시간은 절반**이 됐습니다([보고서](report/Scout요약모델_적용_보고서_20261215.md)).
- 2026-12-16 답변 스트리밍(AR-010)으로 simple 경로 첫 답 글자가 p50 3.85초 → 1.47초가 됐습니다(AC 같은 범위).
- 위 표의 Qwen3.8-27B 는 비교용 예전 후보입니다. **운영 생성 모델은 qwen4-35b-a3b REAP 25% 판**입니다(Qwen3.8-27B 는 RAGAS 채점 모델 `ragas_judge_qwen38.toml` 로만 씀).
- 소형 답변 모델 SFT(2B · 0.8B)는 운영 이득이 없어 보류했습니다 (`../SFT`).

자세한 내용은 [doc/생성모델비교_Qwen38-27B_qwen4-35B-A3B_20261207.md](doc/생성모델비교_Qwen38-27B_qwen4-35B-A3B_20261207.md) · [report/OKF_혼합색인평가_보고서_20261210.md](report/OKF_혼합색인평가_보고서_20261210.md) 를 보세요.

---

## 6. 관련 프로젝트

| 프로젝트 | 관계 |
|---|---|
| `../DecideRAG` | 앞선 판 (BM25 + decide 판단). 측정값과 운영 경험을 이어받음 |
| `../Struct-DocParse-OCR-rust` | 문서 파서 DLL |
| `../OKF` · `../OKF-WikiBuilder` | OKF 지식 번들 생성 (지금은 WikiBuilder DLL 을 씀) |
| `../REAP` · `../SFT` · `../Scout` | 생성 · 보조 모델 실험 |
