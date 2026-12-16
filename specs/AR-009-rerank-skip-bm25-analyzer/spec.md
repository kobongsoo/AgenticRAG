# Feature Specification: 리랭커 생략 조건 · 한국어 BM25 분석기 비교 실험

- **Feature ID**: AR-009 · **폴더**: `specs/AR-009-rerank-skip-bm25-analyzer/`
- **작성일**: 2026-12-16 · **상태**: Draft
- **기준 커밋**: AgenticRAG `d0b172b`
- **입력**: 사용자 제공 외부 자료 두 가지
  1. **Adaptive Reranking**: 검색 1위와 2위의 상대 점수 차이가 충분히 크면(기본 15%) 리랭커를 생략해 비용을 줄인다.
  2. **한국어 바이그램 BM25**: 인접한 두 글자를 토큰으로 써서 "문서중앙화 / 문서중앙화시스템 / 문서중앙화시스템의"처럼 조사·붙여쓰기가 다른 표현을 부분 일치시킨다. 실제 성능은 별도 평가가 필요하다.
- **검토 결과(2026-12-16)** — 둘 다 **그대로 들이지 않고 측정부터** 한다.
  - **리랭커 생략**: 지금 검색은 벡터 + BM25를 **RRF로 합친 뒤** 리랭커(bge-reranker-v2-m3-ko)로 30 → 10개를 고르고, Analyze(J2)가 그중 근거 4개를 고른다.
    - RRF 점수는 순위로 만든 값이라 "1·2위 15% 차이"는 확신도가 아니라 **"1위가 두 갈래에서 겹쳤는가"**만 뜻한다(두 갈래 모두 1·2위면 차이 1.6%, 2위가 한 갈래에만 있으면 약 50%).
    - 리랭커가 가장 필요한 **단어 불일치 질문**에서 RRF 1위가 흔들린다(설계서 4.3.5: 불일치 MRR 혼합 0.668 → 리랭커 0.846).
    - 1위만이 아니라 **2~10위 순서**가 근거 선택을 정한다(complex 질문은 여러 근거가 필요).
    - 리랭커는 약 0.3초로, 수 초인 답 전체에서 아끼는 몫이 작다.
    - → 먼저 리랭커를 껐을 때의 손실을 재고(US1), 손실이 작을 때만 **의미 있는 신호**(벡터 코사인 차이, 두 갈래 상위 일치)로 생략 조건을 만든다(US2).
  - **바이그램 BM25**: BM25는 이미 공백 기준이 아니라 `lucene.korean`(Nori 형태소)이고, 표준 분석기 대비 근거 포함 +0.144, 불일치 정답 문서 +0.174로 측정해 골랐다(설계서 4.3.5).
    - 자료의 예시(복합명사·조사)는 Nori가 대부분 처리한다(`문서중앙화시스템의` → 문서/중앙/화/시스템).
    - 바이그램의 이득이 기대되는 곳은 **사전에 없는 말**(사내 제품명·신조어·한영 혼합 약어), **띄어쓰기 변형**, 일부 오타다.
    - 위험: 두 글자 조각("중앙", "문서")이 관련 없는 청크에도 걸려 잡음이 늘고, 혼합 검색에서 BM25가 순위를 끌어내린 전례가 있다(불일치 MRR 벡터 0.873 → 혼합 0.668).
    - → Nori를 **대체하지 않고 보조 색인**으로 붙여 비교하고, 미뤄 둔 **Kiwi 형태소 비교(설계서 11.3-5)**와 한 실험으로 묶는다(US3).
- **공수**: 약 4.5MD(US1 0.5 · US2 1.5 · US3 2.5). US2는 US1 결과에 따라 하지 않을 수 있다.

## User Scenarios & Testing

### User Story 1 — 리랭커를 껐을 때의 손실 측정 (Priority: P1)
개발자가 리랭커를 켠 설정과 끈 설정으로 검색 비교와 전체 평가를 돌려, 품질 손실과 아끼는 시간을 한 표로 본다.

**Why this priority**: 반나절이면 끝나고, 리랭커 생략 작업(US2)을 할지 말지를 정한다.

**Independent Test**: `eval search`(이미 있는 `hybrid_1_1` 대 `hybrid_1_1+rerank` 변형)와 `eval run --override retrieve.use_rerank=false`를 v2·mismatch·gov·multi에서 돌린다.

**Acceptance Scenarios**:
1. **Given** 네 평가셋, **When** 검색 비교를 돌리면, **Then** 리랭커 켬·끔의 정답문서@10·MRR·근거포함@10·방해문서@10·검색 ms가 평가셋별로 나온다.
2. **Given** 전체 평가, **Then** AC·거절률·답 지연 p50/p90과 리랭커 단계 ms(obs `retrieve` span의 `timings_ms.rerank`)가 함께 나온다.
3. **Given** 결과, **Then** 보고서는 판정 관문을 적용해 "US2 진행 / 중단"을 적는다.

**판정 관문(US2로 갈 조건)**: 리랭커 끔의 AC 손실이 모든 평가셋에서 0.01 이하**이거나**, 손실이 큰 평가셋이 있어도 "손실이 없는 문항 비율"이 70% 이상이어서 조건부 생략의 여지가 있을 때. 그렇지 않으면 리랭커는 늘 켜 두고 US2를 하지 않는다.

### User Story 2 — 의미 있는 신호로 리랭커 생략 조건 찾기 (Priority: P2, US1 관문 통과 시)
검색할 때마다 두 갈래 후보 목록·점수와 리랭커 결과를 한 번 저장해 두고, 생략 규칙을 **다시 검색하지 않고 모의 실험**해 규칙별 생략률과 손실 곡선을 본다. 가장 나은 규칙을 설정으로 넣는다(기본 끔).

**후보 규칙**
- `rrf_gap`: RRF 1·2위 상대 차이 ≥ t(외부 자료 방식 — **비교 기준으로만**)
- `vec_gap`: 벡터 갈래 1·2위 코사인 차이 ≥ t
- `branch_agree`: 벡터·BM25 두 갈래의 상위 k(기본 3)가 집합으로 같거나 k개 중 m개 이상 겹침
- `vec_gap_and_agree`: 위 두 조건을 함께

**Acceptance Scenarios**:
1. **Given** 저장한 후보·리랭커 결과, **When** 모의 실험을 돌리면, **Then** 규칙·문턱마다 생략률, 생략한 문항의 근거포함@10 손실, 예상 절약 ms가 표로 나온다.
2. **Given** `rrf_gap 0.15`, **Then** 단어 불일치(mismatch) 세트에서의 손실이 따로 나온다(검토에서 예상한 약점 확인).
3. **Given** 고른 규칙을 `[retrieve.adaptive_rerank]`로 켜고 전체 평가를 돌리면, **Then** AC 손실 ≤ 0.005이고 평균 지연이 줄어야 채택한다.
4. **Given** 생략이 일어난 질문, **Then** obs `retrieve` span에 `rerank_skipped: true`와 사유(규칙·값)가 남는다.

### User Story 3 — 한국어 BM25 분석기 비교 (Priority: P1)
같은 청크에 분석기만 다른 전문 색인을 만들어, BM25 단독과 혼합(+리랭커) 검색에서 비교한다.

**비교 대상**
| 이름 | 방식 |
|---|---|
| `nori` | 지금 그대로(`lucene.korean`) — 기준 |
| `nori+bigram` | `text`를 Nori와 바이그램(nGram 2~2) **두 분석기로 함께 색인**(multi), 검색 때 바이그램 가중치 낮게(0.3·0.5 두 값) |
| `bigram` | 바이그램만 (참고용 — 단독 성능 확인) |
| `kiwi` | 색인 때 Kiwi 형태소를 `text_morph` 필드에 공백으로 이어 저장, `lucene.whitespace`로 검색(설계서 4.3.1·11.3-5) |

**Independent Test**: 시험 DB(`agentic_rag_bm25`, 운영 DB 복사)에 색인 4종을 만들고 `eval search`를 v2·mismatch·gov·새 세트(아래)로 돌린다.

**새 평가 세트 `spacing`(20문항)** — 바이그램의 장점이 드러나는 질문. 지금 v2는 규정 문서 중심이라 Nori가 잘 처리하는 질문이 대부분이다.
- 띄어쓰기 변형 8: v2 질문의 복합어를 띄우거나 붙인 것("연차휴가" ↔ "연차 휴가")
- 사내 고유명사·약어 6: 색인 문서에 있는 시스템명·제도명·영문 약어로 묻기
- 조사·어미 변형 3, 오타 1글자 3
- 정답 문서·근거는 원래 v2 문항(또는 문서)에서 가져온다. Claude가 작성하므로 세트 머리에 그렇게 표시한다.

**Acceptance Scenarios**:
1. **Given** 4종 색인, **When** 검색 비교를 돌리면, **Then** 분석기 × (BM25 단독 · 혼합 · 혼합+리랭커) × 평가셋별 정답문서@10·MRR·근거포함@10·방해문서@10·검색 ms가 나온다.
2. **Given** 각 색인, **Then** 색인 크기(인덱스 디스크 용량)와 색인 시간이 함께 나온다.
3. **Given** 판정, **Then** 채택 조건(SC-004)을 만족하는 분석기가 있으면 그 설정을 `config/config.toml` 후보로 적고, 없으면 "Nori 유지"를 근거와 함께 적는다.

### Edge Cases
- 개발용 `mongodb-atlas-local`(mongot)에서 nGram 사용자 정의 분석기·multi 분석기가 동작하지 않을 수 있다 → 가장 먼저 시험(T001). 안 되면 색인 때 바이그램을 직접 만들어 `text_bigram` 필드에 공백으로 이어 저장하고 `lucene.whitespace`로 검색한다(Kiwi와 같은 방식).
- 바이그램은 한 글자 질의어("법", "팀")를 못 찾는다 → 한 글자 토큰은 Nori 갈래가 맡는다(그래서 대체가 아니라 보조).
- 영문·숫자에 바이그램을 걸면 잡음만 늘어난다 → 바이그램은 한글 구간에만 적용(사용자 정의 분석기의 문자 필터 또는 직접 생성 때 한글만).
- US2 모의 실험의 리랭커 결과는 같은 입력이면 같다고 가정한다(vLLM 리랭커는 결정적) → 표본 20문항을 두 번 돌려 확인.
- 리랭커 서버 장애 때 이미 `degraded: ["rerank"]`로 RRF 순위를 쓴다 — 생략 규칙과 별개로 둔다.
- 평가 질문이 대부분 답이 있는 문항이다. 거절해야 하는 문항에서 리랭커 생략이 오답을 늘리는지 v2의 답 없음 문항으로 따로 본다.

## Requirements

### Functional Requirements
- **FR-001**: 시스템은 리랭커 켬·끔 비교 결과(검색 지표·AC·거절률·지연·리랭커 ms)를 평가셋별로 한 보고서에 내야 한다.
- **FR-002**: 시스템은 검색할 때 두 갈래 후보(doc_id·chunk_id·갈래 점수·순위)와 RRF 점수, 리랭커 점수를 `eval/runs/<name>/candidates.jsonl`에 저장할 수 있어야 한다(`eval search --dump-candidates`).
- **FR-003**: 시스템은 저장한 후보로 생략 규칙(`rrf_gap`·`vec_gap`·`branch_agree`·`vec_gap_and_agree`)과 문턱 그리드를 모의 실험해 생략률·손실·절약 ms를 내야 한다(`eval rerank-sim`).
- **FR-004**: 시스템은 `[retrieve.adaptive_rerank]`(enabled 기본 false, rule, threshold, agree_k, agree_m)로 생략 규칙을 켤 수 있어야 하며, 생략 여부·사유를 retrieve span에 남겨야 한다.
- **FR-005**: 시스템은 전문 색인 분석기 변형(`nori` · `nori+bigram` · `bigram` · `kiwi`)을 설정으로 고를 수 있어야 한다(`[mongo].text_analyzer`, `[mongo].text_variant`, `[retrieve].text_weights`).
- **FR-006**: 시스템은 Kiwi 형태소(`text_morph`)와 직접 생성 바이그램(`text_bigram`, 대체 경로) 필드를 색인 때 만들 수 있어야 한다(`[index].extra_text_fields`, 기본 없음).
- **FR-007**: 시스템은 `eval search`에 분석기 변형을 고르는 인자를 받아(`--variants`), 같은 DB 안의 서로 다른 전문 인덱스로 비교해야 한다.
- **FR-008**: 시스템은 색인 변형별 인덱스 크기·색인 시간을 보고서에 적어야 한다.
- **FR-009**: 기본 설정(`config/config.toml`)의 동작은 바뀌지 않아야 한다(모든 새 기능 기본 끔).

### Key Entities
- **CandidateDump**: item_id, query, vec[{chunk_id, rank, score}], txt[{chunk_id, rank, score}], rrf[{chunk_id, score}], rerank[{chunk_id, score}]
- **SkipRule**: name, threshold, agree_k, agree_m
- **SkipSimResult**: set, rule, threshold, skip_rate, evidence_loss, mrr_loss, saved_ms
- **AnalyzerVariant**: name, index_name, fields, weights, index_bytes, index_sec

### Success Criteria
- **SC-001**: US1 보고서가 v2·mismatch·gov·multi 네 세트로 나오고, US2 진행 여부가 판정 관문으로 정해진다.
- **SC-002**(US2 채택 조건): 고른 생략 규칙이 생략률 ≥ 30%에서 전체 평가 AC 손실 ≤ 0.005(v2·gov), mismatch 근거포함@10 손실 ≤ 0.01이다. 못 맞추면 규칙을 채택하지 않는다.
- **SC-003**: `rrf_gap 0.15`(외부 자료 방식)와 고른 규칙의 mismatch 손실 차이가 보고서에 나온다.
- **SC-004**(US3 채택 조건): 혼합+리랭커 기준 v2·gov 근거포함@10이 떨어지지 않으면서(−0.005 이내) mismatch MRR 또는 spacing 근거포함@10이 **+0.02 이상** 오르고, 인덱스 크기 증가가 2배 이하다. 못 맞추면 Nori를 유지한다.
- **SC-005**: 기본 설정으로 돌린 v2 결과가 이 작업 전과 같다(회귀 없음).

## Assumptions
- 평가는 운영 DB를 건드리지 않고 시험 DB(`agentic_rag_bm25`, gov는 `agentic_rag_gov` 복사)에서 한다.
- 리랭커 ms 감소는 A30 공유 자원 부담 감소로도 이어진다(동시 사용자가 늘 때 의미가 커짐). 이번 실험은 단일 사용자 지연만 잰다.
- 외부 자료의 수치(상대 차이 15%)는 참고값이며 이 프로젝트에 맞는지는 US2 모의 실험으로 정한다.
