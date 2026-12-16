# Implementation Plan: AR-009 리랭커 생략 조건 · 한국어 BM25 분석기 비교

- **Spec**: `specs/AR-009-rerank-skip-bm25-analyzer/spec.md` · **기준 커밋**: `d0b172b`

## Summary
- **US1**: 새 코드 거의 없음. 이미 있는 `eval search`(`SEARCH_VARIANTS`의 `hybrid_1_1` · `hybrid_1_1+rerank`)와 `eval run --override retrieve.use_rerank=false`로 측정하고 보고서만 쓴다.
- **US2**: `Retrieve` 블록이 두 갈래 후보·점수를 내보낼 수 있게 하고(`eval search --dump-candidates`), 모의 실험 명령 `eval rerank-sim`과 `[retrieve.adaptive_rerank]` 생략 규칙을 넣는다.
- **US3**: 같은 컬렉션에 분석기만 다른 전문 검색 인덱스를 더 만들고(`chunks_text_bigram` 등), `_text_stage`가 변형에 따라 인덱스·경로·가중치를 고르게 한다. Kiwi는 색인 때 `text_morph` 필드를 만든다.

## Technical Context
- **Language/Version**: Python 3.11+
- **Primary Dependencies**: 기존 MongoDB Search(`$search`, `$rankFusion`), kiwipiepy(US3 kiwi 변형 — 평가 extras), 기존 `evaluate.py`(`run_search_compare`, `score_hits`)
- **Storage**: 시험 DB `agentic_rag_bm25`(운영 DB `agentic_rag_sdp07` 복사 + 추가 인덱스·필드). 운영 DB는 건드리지 않음
- **Testing**: pytest — 생략 규칙 판정(합성 후보), 바이그램 생성(한글만·한 글자 처리), 인덱스 정의 JSON 생성, `_text_stage` 변형별 질의 모양

## Constitution Check
- [x] 설정 주도: `[retrieve.adaptive_rerank]`, `[mongo].text_variant`, `[retrieve].text_weights`, `[index].extra_text_fields` — 모두 기본 끔
- [x] 블록 분리: Retrieve 블록(생략 규칙·후보 내보내기), 어댑터(`mongo_search`·`mongo_store`), 평가 계층만
- [x] 측정 먼저: US2는 US1 관문을 통과할 때만, US3 채택은 SC-004로
- [x] 운영 DB 무변경, 기본 설정 회귀 없음(SC-005)

## Project Structure
```
packages/arag_retrieve/arag_retrieve/block.py      # adaptive_rerank 규칙 판정, rerank_skipped·사유 span 기록, 후보 내보내기(선택)
packages/arag_adapters/arag_adapters/mongo_search.py   # 갈래별 점수·순위 반환(후보 내보내기용), _text_stage 변형(인덱스·경로·multi·가중치)
packages/arag_adapters/arag_adapters/mongo_store.py    # 변형 인덱스 정의(ko_bigram 사용자 정의 분석기, multi), text_morph·text_bigram 필드
packages/arag_parse/arag_parse/indexer.py         # extra_text_fields: kiwi 형태소·바이그램 생성
packages/arag_app/arag_app/evaluate.py             # SEARCH_VARIANTS에 분석기 변형 추가, --dump-candidates, rerank-sim, 인덱스 크기 보고
packages/arag_app/arag_app/cli.py                  # eval search --variants/--dump-candidates, eval rerank-sim, index-text-variant(시험 DB에 인덱스·필드 추가)
config/config.toml                                 # [retrieve.adaptive_rerank](enabled=false), 주석
config/config.bm25.toml                            # (신규) 시험 DB·변형 설정
dataset/eval/evalset_spacing_v1.jsonl              # (신규) 띄어쓰기·고유명사·조사·오타 20문항 (Claude 작성 표시)
tests/test_rerank_skip.py · tests/test_text_variants.py   # (신규)
doc/리랭커생략_BM25분석기_실험_202612xx.md            # 결과 보고서
```

## Phase 0: Research
- **결정 1**: US1을 먼저, US2는 관문 통과 시에만. **근거**: 이미 있는 도구로 반나절에 끝나고, 리랭커 끔의 손실이 크면 생략 규칙은 위험만 더한다.
- **결정 2**: 생략 신호로 RRF 점수 차이를 쓰지 않는다(비교 기준으로만 모의 실험). **근거**: RRF 점수 = Σ 1/(60+순위)라서 1·2위 상대 차이는 두 갈래 순위가 겹치는지만 반영한다(두 갈래 모두 1·2위 → 1.6%, 2위가 한 갈래만 → 약 50%). 확신도에 가까운 신호는 벡터 코사인 차이와 두 갈래 상위 일치다.
- **결정 3**: 생략 규칙은 **저장한 후보로 모의 실험**해 고른다. **근거**: 규칙·문턱 조합마다 전체 평가를 돌리면 시간이 크다. 검색·리랭커는 결정적이라 한 번 저장으로 충분(Edge Case에서 확인).
- **결정 4**: 바이그램은 Nori를 **대체하지 않고 보조**한다. multi 분석기로 `text`를 Nori(`text`)와 바이그램(`text.bigram`) 두 번 색인하고, `compound.should`로 둘 다 묻되 바이그램 점수에 가중치(0.3·0.5)를 곱한다(`score.boost`). **근거**: 한 글자 질의어·Nori의 강점을 살리고 바이그램 잡음은 낮은 가중치로 누른다. **대안**: 바이그램 단독 — 잡음·한 글자 문제(참고용으로만 측정).
- **결정 5**: 바이그램 분석기 정의(1안): `{"name": "ko_bigram", "tokenizer": {"type": "nGram", "minGram": 2, "maxGram": 2}, "tokenFilters": [{"type": "lowercase"}]}`. mongot에서 안 되거나 영문·숫자 잡음이 크면(2안) 색인 때 **한글 구간만** 바이그램을 만들어 `text_bigram`에 공백으로 이어 저장하고 `lucene.whitespace`로 검색.
- **결정 6**: Kiwi는 kiwipiepy로 명사·동사 어간·외국어·숫자 형태소만 남겨 `text_morph`에 저장(조사·어미 제거), 질의도 같은 처리 후 `lucene.whitespace`로 검색. 설계서 4.3.1에 적어 둔 방식 그대로.
- **결정 7**: 시험은 같은 컬렉션에 **인덱스만 더** 만든다(Nori·바이그램·multi는 문서 변경 없음). Kiwi·직접 바이그램 필드만 시험 DB 문서에 필드를 더한다. 운영 DB는 건드리지 않는다.
- **결정 8**: 새 평가 세트 `spacing` 20문항은 기존 v2 문항·문서에서 만든다(정답 근거 재사용). Claude가 작성하므로 세트 머리와 보고서에 표시하고, 결과는 참고 지표로만 쓴다(채택은 v2·gov·mismatch를 함께 봄 — SC-004).

## Phase 1: Design
- **설정 예**
```toml
[retrieve.adaptive_rerank]     # AR-009 — 리랭커 생략 (기본 끔, US1 관문·US2 모의 실험 뒤에만 켬)
enabled = false
rule = "vec_gap_and_agree"     # rrf_gap | vec_gap | branch_agree | vec_gap_and_agree
threshold = 0.08               # vec_gap 문턱 (코사인 차이) — US2 결과로 정함
agree_k = 3                    # 두 갈래 상위 몇 개를 비교
agree_m = 2                    # 그중 몇 개 이상 겹치면 일치

[mongo]
text_variant = "nori"          # nori | nori+bigram | bigram | kiwi
# [retrieve]
# text_weights = { nori = 1.0, bigram = 0.3 }   # nori+bigram 때만
```
- **변형 인덱스(시험 DB)**: `chunks_text`(Nori, 지금) · `chunks_text_multi`(text: Nori + multi `bigram`) · `chunks_text_bigram`(바이그램 단독) · `chunks_text_morph`(`text_morph` whitespace)
- **`eval rerank-sim` 출력 예**
```
set       rule                th     skip%  evid@10 loss  mrr loss  saved ms
v2        rrf_gap             0.15   41%    -0.012        -0.020    120
mismatch  rrf_gap             0.15   28%    -0.041        -0.083     80
v2        vec_gap_and_agree   0.08   33%    -0.002        -0.004     95
```
(숫자는 모양 예시)
- **quickstart**
  1. US1: `eval search --set v2 --name r_v2 --variants hybrid_1_1,hybrid_1_1+rerank` (네 세트) → `eval run --override retrieve.use_rerank=false` → 보고서 1절
  2. US2: `eval search --set v2 --name c_v2 --dump-candidates` → `eval rerank-sim --name c_v2` → 고른 규칙으로 `eval run`
  3. US3: `--config config/config.bm25.toml index-text-variant --all` → `eval search --variants nori,nori+bigram_0.3,nori+bigram_0.5,bigram,kiwi` (네 세트 + spacing)

## Complexity Tracking
| 추가 복잡도 | 이유 | 더 단순한 대안을 안 쓴 이유 |
|---|---|---|
| 생략 규칙 4종 + 모의 실험 | 외부 방식(RRF 차이)이 이 구조에서 맞는지 데이터로 확인 | RRF 차이만 넣기 — 단어 불일치에서 손실 위험(검토) |
| 분석기 변형 4종 | Nori·바이그램·Kiwi를 같은 조건에서 비교 | 바이그램으로 바로 교체 — Nori 대비 손실 위험, 비교 근거 없음 |

## 위험과 대책
- mongot에서 사용자 정의 nGram·multi 분석기 미지원 → T001에서 먼저 확인, 안 되면 결정 5의 2안(직접 생성 필드).
- 바이그램 인덱스 크기 증가 → 인덱스 크기를 재서 SC-004(2배 이하)로 거름.
- spacing 세트가 작고 Claude 작성 → 참고 지표, 채택은 기존 세트와 함께 판단.
- 생략 규칙이 평가셋에 과적합 → 문턱은 v2에서 고르고 gov·mismatch에서 확인(AR-008 보정용·확인용 분리와 같은 원칙).
- 리랭커 생략으로 아끼는 시간이 작아 의미가 없을 수 있음 → US1 보고서에 "답 전체 지연 중 리랭커 비중"을 함께 적어 판단.
