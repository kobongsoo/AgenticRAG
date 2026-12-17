# Implementation Plan: AR-013 KoPub-VDR 페이지 검색 평가 (1단계)

- **Branch/폴더**: `specs/AR-013-kopub-vdr-page-eval/` · **작성일**: 2026-12-17 · **상태**: Draft
- **기준 커밋**: AgenticRAG `c3b806c` (작업 트리에 `config.toml` → `config/` 이동이 커밋 전 상태 — 아래 경로는 `config/config.toml` 기준)
- **입력**: `spec.md` (US1 페이지 Recall · US2 원인 진단 · US3 판단 보고서)

## Summary
KoPub-VDR 원본을 내부 평가셋 형식(`evalset_kopub_v1.jsonl`)으로 바꾸는 변환 명령을 만들고, 문서를 별도 DB(`agentic_rag_kopub`)에 기존 `index --root` 로 색인한다. `eval search`(`run_search_compare`)의 점수 함수 `score_hits` 에 페이지 단위 적중(`page_recall@1/3/5`)을 더해, 정답 페이지가 있는 문항에서만 계산한다. 놓친 문항은 `eval kopub-diag` 로 정답 페이지 청크 유무·후보 순위를 진단한다. 새 검색 갈래·모델은 만들지 않는다(2단계로 분리).

## Technical Context
- **언어/버전**: Python 3.12 (`.venv`), 기존 패키지 구조(`packages/arag_*`)
- **주요 의존성**: 기존 그대로 — pymongo/motor, struct-docparse 0.7.0(`arag_parse/docparse.py`), A30 임베딩 `bge-m3-ko`(18002), 리랭커. 원본 읽기에 `pyarrow`(parquet 일 경우) — 이미 설치돼 있지 않으면 선택 의존성으로
- **저장소**: MongoDB 별도 DB `agentic_rag_kopub` (chunks · docs). 운영 DB `agentic_rag_sdp07` 사용 금지
- **데이터 위치**: 원본 `dataset/KoPub_VDR/_raw/`, 색인 대상 PDF `dataset/KoPub_VDR/docs/`, 평가셋 `dataset/eval/evalset_kopub_v1.jsonl` — 모두 git 제외(`dataset/` 관례)
- **테스트**: pytest (`tests/test_kopub_eval.py` 신설), 네트워크·DB 없이 가짜 hits 로 단위 시험
- **대상 환경**: Mac 개발 머신 + A30 임베딩·리랭커 서버
- **성능 목표**: 600문항 검색 평가(생성 없음) 방식당 30분 이내, 색인 361문서는 하루 안(OCR 포함)
- **제약**: 기존 평가셋 결과·형식 불변(SC-003), 운영 DB 거부, 새 모델·GPU 사용 없음

## Constitution Check (저장소 원칙과의 정합)
| 원칙 | 이 계획에서 | 판정 |
|---|---|---|
| config.toml 로 켜고 끄기 | `[eval]` 에 `evalset_kopub` · `kopub_db` 키, `[eval.kopub]` 에 `page_ks = [1,3,5]` · `page_match = "any"` 추가. 기능 자체는 평가 전용이라 운영 경로에 스위치 불필요 | ✅ |
| arag_* 블록 분리 | 검색 블록(`arag_retrieve`)·파서는 손대지 않음. 평가 코드만 `arag_app` 에 추가(`kopub.py`) | ✅ |
| obs 기록 | `eval search` 는 기존처럼 실행 기록을 남김(`--no-obs` 존중). 새 기록 형식 없음 | ✅ |
| 평가셋 재측정 | v2 `eval search` 전후 비교로 SC-003 확인 | ✅ |
| `[bong][날짜]` 주석 | 고치는 함수·설정마다 `# [bong][2026-12-xx] AR-013` | ✅ |
| 운영 DB 보호 | AR-009 `index-text-variant` 처럼 운영 DB 이름이면 거부 | ✅ |

## Project Structure
```
packages/arag_app/arag_app/
├── kopub.py                  # 신설: 원본 → 평가셋 변환(import_kopub), 진단(diagnose_misses), 페이지 적중(page_hits)
├── evaluate.py               # 수정: SET_NAMES 에 "kopub", load_items 분기, score_hits 에 페이지 지표 위임, 요약에 page_recall@k(유형별)
└── cli.py                    # 수정: eval action 에 "kopub-import" · "kopub-diag", --src · --limit-docs 옵션
config/config.toml            # 수정: [eval] evalset_kopub · kopub_db, [eval.kopub], [index.acl] "dataset/KoPub_VDR"
tests/test_kopub_eval.py      # 신설
.gitignore                    # 확인: dataset/KoPub_VDR/ 제외
report/KoPubVDR_페이지검색_평가보고서_YYYYMMDD.md   # US3 산출물
specs/AR-013-kopub-vdr-page-eval/verify.md         # 검증 기록
```

## Phase 0: Research
| 결정 | 근거 | 버린 대안 |
|---|---|---|
| 페이지 적중은 검색 결과 `ChunkRef.page_from/page_to` 로 판정 | `mongo_search.row_to_chunk_ref` 가 이미 채워 주고, `contracts.py` 에 정의돼 있음 — 추가 조회 불필요 | Mongo 에서 chunk_id 로 다시 조회(느림·중복) |
| 기존 `eval search` 확장 | 방식 비교(`SEARCH_VARIANTS`) · 지연 측정 · 결과 저장(`<이름>.search.json`)을 그대로 씀. `score_hits` 는 정답 페이지 없는 문항에서 페이지 키를 안 만들어 기존 결과 불변 | 별도 `eval kopub` 실행기(코드 중복) |
| 문서는 `index --root dataset/KoPub_VDR/docs` + `--db agentic_rag_kopub` | gov·onto 평가와 같은 관례, 증분·캐시 재사용 | 별도 색인기 |
| 정답 문서 경로는 `doc_prefix`("dataset/") 를 붙인 `KoPub_VDR/docs/<파일>` 로 저장 | `doc_recall` · `score_hits` 의 경로 비교 규칙을 그대로 따름 | 문서 ID 매핑 표 |
| 진단은 후보 내보내기(`--dump-candidates`, AR-009) 결과를 읽음 | 후보 순위·리랭커 점수가 이미 파일로 나옴 — DB 재검색 없이 진단 | 진단 때 다시 검색 |
| OCR 여부는 docs 컬렉션 `ocr_pages` · 청크 존재 여부로 판정 | `indexer.py` 가 문서별 `ocr_pages` 를 기록 | 페이지 이미지 재분석 |
| 원본 형식 | 공개본의 실제 형식(parquet/json/폴더)을 import 함수 앞단 하나에서만 흡수 | — ([NEEDS CLARIFICATION] 1) |

## Phase 1: Design

### data-model
**evalset_kopub_v1.jsonl 한 줄**
```json
{"id":"kopub-0001","question":"…","type":"visual","answerable":true,
 "doc_paths":["KoPub_VDR/docs/<문서파일>.pdf"],
 "gold_pages":[{"doc":"KoPub_VDR/docs/<문서파일>.pdf","page":12}],
 "source":{"dataset":"KoPub-VDR","qid":"<원본 id>","query_type":"<원본 유형 값>"}}
```
- `type`: `text` | `visual` | `cross` (원본 유형 값 매핑, 모르면 `unknown`)
- `history` 없음, `reference`·`evidence` 없음(검색 평가 전용)

**`<이름>.search.json` 방식별 요약에 추가되는 키** (kopub 셋일 때만)
`page_recall@1 · page_recall@3 · page_recall@5`, `page_recall@3.<type>`, `pageless_hits`(페이지 없는 청크 비율), `index_failed_items`

**`<이름>.kopub_diag.jsonl` 한 줄**
`{"id","type","gold_pages","gold_chunks":n,"best_rank":r|null,"ocr":true|false,"cause":"no_chunk|out_of_k|doc_failed"}`

### CLI 계약
```
python -m arag_app eval kopub-import --src dataset/KoPub_VDR/_raw [--limit-docs 20]
  → dataset/KoPub_VDR/docs/ 에 PDF 정리, dataset/eval/evalset_kopub_v1.jsonl 작성, 요약 출력(문서·문항·누락)
python -m arag_app --db agentic_rag_kopub index --root dataset/KoPub_VDR/docs
python -m arag_app --db agentic_rag_kopub eval search --set kopub --name kopub_base \
       --variants text,vector,hybrid_1_1+rerank --dump-candidates   # dump 는 방식 1개일 때만 — 진단용은 따로 1회
python -m arag_app --db agentic_rag_kopub eval kopub-diag --name kopub_base
  → eval/runs/kopub_base.kopub_diag.jsonl + 유형별 원인 비율 출력
```
- `--set kopub` 을 `[eval].kopub_db` 와 다른 DB(특히 `agentic_rag_sdp07`)로 돌리면 거부하고 종료 코드 2.

### quickstart (검증 절차)
1. `pytest tests/test_kopub_eval.py` 통과.
2. `kopub-import --limit-docs 20` → 문서 20 · 해당 문항 수 확인.
3. 20문서만 `agentic_rag_kopub_smoke` 에 색인 → `eval search --set kopub --limit 30` → `page_recall@k` 키 확인, 1건 수동 대조.
4. 전체 import · 색인 · 3방식 평가 → 두 번 실행해 값 동일(SC-002).
5. v2 `eval search` 기능 전후 동일(SC-003).
6. `kopub-diag` → 보고서 작성(US3, SC-004 판단).

## Complexity Tracking
| 추가 복잡도 | 이유 | 더 단순한 대안을 버린 이유 |
|---|---|---|
| 평가셋 하나에 새 필드 `gold_pages` | 페이지 단위 평가가 이 기능의 핵심 | 문서 단위만 보면 KoPub-VDR 논문과 비교 불가 |
| 진단 명령 1개 | 2단계 착수 판단(SC-004)에 원인 분류 필요 | 수동 분석은 600문항에서 반복 불가 |

## 위험과 대책
| 위험 | 영향 | 대책 |
|---|---|---|
| 원본 형식이 예상과 다름(이미지만 있고 PDF 없음 등) | 색인 불가 | import 첫 단계에서 형식 점검 후 멈춤. 페이지 이미지만 있으면 이미지→PDF 묶기 옵션 검토, 안 되면 [NEEDS CLARIFICATION] 로 회신 |
| 361문서 OCR 색인 시간이 김 | 일정 지연 | `--limit-docs` 로 단계 색인, 증분 색인 재사용, 야간 실행 |
| 파서가 쪽 번호를 못 주는 문서 | 페이지 Recall 과소 | `pageless_hits` 로 드러내고 문서 Recall 함께 보고 |
| 라이선스 제약 | 외부 공개·저장소 반입 불가 | 데이터는 git 제외 폴더, 보고서에는 수치만 |
| 기존 평가 결과 변경 | 과거 보고서와 비교 깨짐 | 페이지 키는 `gold_pages` 있을 때만 생성, SC-003 회귀 확인 |
