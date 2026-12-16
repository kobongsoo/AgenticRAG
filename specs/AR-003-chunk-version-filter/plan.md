# Implementation Plan: AR-003 판 상태 청크 메타와 현행 판 우선 검색

- **Spec**: `specs/AR-003-chunk-version-filter/spec.md` · **기준 커밋**: `49b25c0`

## Summary
그래프 구축(`kgbuild`)에만 있던 판 연결 규칙을 공유 모듈로 빼서, 일반 색인기(`arag_parse/indexer.py`)가 문서마다 판 메타를 저장하게 한다. Retrieve는 MongoDB 질의 필터로 현행 판만 보고, 근거 줄은 판 상태를 붙인다.

## Technical Context
- **Language/Version**: Python 3.11+
- **Primary Dependencies**: arag_extract(시행일), arag_graph(`resolve_as_of`, `STATUS_LABEL`), MongoDB `$vectorSearch` filter · `$search` compound filter
- **Storage**: documents·chunks 컬렉션 필드 추가(`version_group`, `valid_from`, `valid_to`, `superseded_by`) + 벡터/검색 인덱스 filter 필드 등록
- **Testing**: pytest `tests/test_indexer_mongo.py` 확장, 신규 `tests/test_version_filter.py`, 평가 `--set onto`(doc2 DB)·`--set v2`

## Constitution Check
- [x] 설정: `[retrieve].version_filter = "current"`, `[retrieve].version_today = ""`(비면 `[graph].today` → 오늘), `[index].version_meta = true`
- [x] 블록 분리: 판 계산은 공유 모듈(`arag_extract/versions.py`), 필터는 arag_retrieve, 표시는 arag_generate 근거 줄
- [x] obs: retrieve span에 version_filter, 기준일과 출처(question|retrieve|graph|today), 걸러진 청크 수
- [x] 평가 재측정: onto·v2·gov

## Project Structure
```
packages/arag_extract/arag_extract/versions.py   # (신규) 규정 이름 정규화·판 묶기·valid_to 계산 — kgbuild에서 이동
packages/arag_app/arag_app/kgbuild.py            # versions.py 사용하도록 변경(동작 동일)
packages/arag_parse/arag_parse/indexer.py         # document_extra()에 판 메타, 그룹 변화 시 재계산
packages/arag_adapters/arag_adapters/mongo_store.py  # ensure_schema: 필터 필드, mark_group_versions()
packages/arag_retrieve/arag_retrieve/block.py     # RetrieveConfig.version_filter, 필터 조립
packages/arag_app/arag_app/pipeline.py            # resolve_as_of로 필터 모드 결정, 근거 줄 판 표시
tests/test_version_filter.py                      # (신규)
```

## Phase 0: Research
- **결정 1**: 필터는 검색 단계(MongoDB filter)에서 건다. **근거**: 상위 K를 옛 판이 차지하는 것을 막는다. **대안**: 리랭크 뒤 후처리 → 후보가 줄어 회수율 하락.
- **결정 2**: 상태는 저장하지 않고 `valid_from/valid_to`만 저장, 질의 때 기준일로 판단. **근거**: 날짜가 지나면 상태가 바뀐다.
- **결정 3**: unknown은 필터 조건 `{valid_from: null}`을 OR로 포함.
- **결정 4 (2차)**: 기준일은 설정값. 우선순위 = 질문 속 기준일(`resolve_as_of`) > `[retrieve].version_today` > `[graph].today` > 오늘. **근거**: 운영은 날짜가 지나면 새 판이 저절로 현행이 되어야 하고, 평가는 날짜가 지나도 같은 결과가 나와야 한다. 그래프 쪽에 이미 같은 뜻의 `today`(비우면 오늘)가 있어 두 값이 갈리지 않게 따른다. **대안**: 오늘 고정 → 평가 재현 불가, 판 시행일을 지나는 날 평가 점수가 바뀜(기각).
- **결정 5 (2차)**: 평가에서 판 필터를 시험하는 설정(온톨로지 DB를 쓰는 평가 설정들)에는 `version_today`를 평가셋을 만든 기준 날짜로 고정한다. 평가 결과 행에 쓴 기준일을 남겨 나중에 비교할 때 조건을 확인한다.

## Phase 1: Design
- **기준일 d 결정**: `d = resolve_as_of(question, today=base)`의 날짜, base = version_today or graph.today or 로컬 오늘
- **필터 식(current, 기준일 d)**: `$or: [{valid_from: null}, {$and: [{valid_from: {$lte: d}}, {$or: [{valid_to: null}, {valid_to: {$gt: d}}]}]}]`
- **인덱스**: vector index·search index에 `valid_from`, `valid_to`를 filter 필드로 추가 → 기존 DB는 `ensure_schema`가 재생성(색인 데이터는 유지)
- **quickstart**: `index --db agentic_rag_onto` → `ask "배우자 출산 휴가 며칠?"` 근거 판 확인 → `eval run --set onto --name ver_on`

## Complexity Tracking
| 추가 복잡도 | 이유 | 대안을 버린 이유 |
|---|---|---|
| kgbuild 로직 이동 | 그래프와 일반 색인이 같은 판 규칙을 써야 결과가 일치 | 복제하면 두 곳이 갈라짐 |

## 위험과 대책
- 검색 인덱스 재생성 시간 → 개발 DB에서 먼저, 운영은 색인 창 시간에.
- 시행일 추출 오류로 현행 판을 걸러냄 → unknown 통과 규칙 + 버전 그룹 2개 이상만 대상.
- 운영 설정에 고정 기준일이 남아 새 판이 현행이 안 됨 → 기본 설정 파일에 고정 날짜가 있으면 시작 로그 경고.
