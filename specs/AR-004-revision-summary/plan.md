# Implementation Plan: AR-004 규정 판별 '개정 요지'와 상충 근거의 판 시점 안내

- **Feature ID**: AR-004 · **Spec**: `specs/AR-004-revision-summary/spec.md`
- **작성일**: 2026-12-17 · **상태**: Draft
- **기준 커밋**: AgenticRAG `c3b806c`
- **공수**: 1~2 MD (원안 4~6 MD에서 축소 — 새 timeline 컬렉션 없이 AR-003 판 사슬 확장)

## Summary

AR-003 이 만든 판 사슬(`arag_extract/versions.py` 의 `chain_versions`·`compute_document_versions`, `version_status`)과 판 표시(`arag_app/version_policy.py` 의 `version_label`, `Pipeline._generate` 의 `item.version`)를 그대로 쓴다. 새로 하는 일은 셋이다.

1. **판 시점 안내(US1, MVP · 0.5~1 MD)**: Aggregate 가 낸 `Conflict`(fact a·b) → 각 fact 의 `eids` → 근거 `doc_id` → `self.version_docs` 판 메타로, 두 근거가 같은 `version_group` 의 다른 판이면 `Conflict.version_note` 를 채운다. Generate 는 `[상충]` 줄에 `note` 와 함께 `version_note` 를 붙이고, 판 간 상충 지시 한 줄을 더한다. LLM 호출 추가 없음.
2. **개정 요지(US2 · 0.5 MD)**: `versions --summarize` 가 판 사슬의 인접 판 쌍마다 조문 단위 차이를 결정적으로 계산하고(추가·삭제·변경 조), 변경 조만 LLM 으로 한 줄 요약해 `documents.revision_summary` 에 저장(`--apply` 일 때만).
3. **판 비교 질문 근거(US3 · 0.25 MD, 기본 끔)**: `decide_version` 이 `all` 을 고른 질문에서 근거 문서들의 판 묶음 개정 요지를 근거 1개로 추가.

## Technical Context

- **언어·버전**: Python 3.12 (저장소 `.venv`), pydantic 계약(`arag_core/contracts.py`)
- **의존성**: 추가 없음. 조문 차이는 표준 `difflib`, LLM 은 기존 `arag_adapters.llm`(그래프 구축 `[graph.build].llm` 과 같은 로컬 모델)
- **저장소**: MongoDB `documents` 컬렉션에 `revision_summary` 하위 문서 1개 추가(청크·검색 인덱스 변경 없음 → 다시 색인 불필요)
- **테스트**: `pytest tests/` — 새 `tests/test_revision_summary.py`, 기존 `tests/test_version_filter.py` 회귀
- **평가**: `python -m arag_app eval run/score/report` 로 v2·gov 재측정, 판 간 상충 문항은 `--override retrieve.version_filter=all`
- **대상 환경**: A30 서버(LLM·Jev), 로컬 MongoDB
- **성능 목표**: 질의 시점 추가 지연 p50 ≤ 50ms(메모리 dict 조회만), 요지 생성은 오프라인 배치
- **제약**: 질의 시점에 LLM 을 더 부르지 않는다. `[index].version_meta = false` 이거나 판 메타가 없는 DB(`version_filter_ready()` 가 False)에서는 저절로 꺼진다.

## Constitution Check (AgenticRAG 원칙)

| 원칙 | 이번 설계 | 판정 |
|---|---|---|
| config.toml 로 켜고 끄기 | 새 절 `[versions]`: `conflict_note`(기본 true), `summary_in_conflict`(기본 true), `summary_evidence`(기본 false), `summary_llm`, `summary_max_articles` — 모두 끄면 기준 커밋과 같은 결과 | ✅ |
| arag_* 블록 분리 | Aggregate 블록은 판을 모른다(블록 순수성 유지). 판 안내는 **조립기 규칙**(설계서 16.8 — AR-003 `version_policy.py` 와 같은 자리)에서 `Conflict` 를 보강. Generate 블록은 받은 `version_note` 를 글로 붙이기만 | ✅ |
| obs 기록 | Generate span 입력에 `conflicts[].version_note`, 파이프라인 run 에 `version_notes:int`, `revision_evidence:bool` | ✅ |
| 평가셋 재측정 | v2·gov 전체(끔/켬) + 판 간 상충 문항 셋. 채택 판단은 쌍대 비교(AR-014 compare 가 있으면 사용) | ✅ |
| [bong][날짜] 주석 관례 | 고친 자리마다 `# [bong][2026-12-xx] AR-004 …` | ✅ |
| AR-003 규칙 복제 금지 | 판 묶기·잇기·상태는 `chain_versions`·`version_status`·`version_label` 재사용, 새 날짜 규칙 없음 | ✅ |

## Project Structure

```text
packages/
├── arag_core/arag_core/contracts.py          # 수정: Conflict 에 version_note: str = "" (선택 필드, schema arag.conflict/0 유지)
├── arag_extract/arag_extract/
│   ├── versions.py                           # 수정: previous_version_map(meta_by_doc) — superseded_by 역방향(앞 판 id) 계산 함수만 추가
│   └── revisions.py                          # 신규: split_articles(text) · diff_articles(prev, cur) · summarize_revision(llm, diff) · REVISION_FIELDS
├── arag_adapters/arag_adapters/mongo_store.py # 수정: list_version_docs projection 에 revision_summary, set_revision_summary(doc_id, summary), document_text(doc_id)(청크 이어 붙이기)
├── arag_app/arag_app/
│   ├── version_policy.py                     # 수정: conflict_version_note(conflict, facts, evidence, version_docs, label_date) · revision_evidence(...)
│   ├── versions_cmd.py                       # 수정: --summarize 처리(보기 / --apply 시 저장), 판 묶음 출력에 요지 한 줄
│   ├── cli.py                                # 수정: versions_parser 에 --summarize · --force
│   └── pipeline.py                           # 수정: aggregate 뒤 conflicts 보강(생성 입력 직전, 977행 부근), 판 비교 질문 근거 추가, obs 필드
├── arag_generate/arag_generate/block.py      # 수정: [상충] 줄에 version_note 붙이기(306행 부근), 판 간 상충 지시 한 줄(프롬프트 판 g3 유지, 지시 글만 조건부 추가)
config/config.toml                            # 수정: [versions] 절 추가
tests/
├── test_revision_summary.py                  # 신규: 조문 나누기·차이·요지 캐시·versions --summarize(가짜 LLM)
└── test_version_conflict_note.py             # 신규: 같은 묶음 다른 판 / 다른 묶음 / 판 메타 없음 / unknown·future
eval/
└── version_conflict.jsonl                    # 신규(확인 후): 판 간 상충 문항 10+개
```

## Phase 0: Research (결정 · 근거 · 대안)

| # | 결정 | 근거 | 대안(기각 이유) |
|---|---|---|---|
| R1 | 새 `timeline` 컬렉션 대신 `documents.revision_summary` | 판 사슬·시행일·대체 관계는 AR-003 이 이미 저장. 타임라인은 사슬을 시행일 순으로 읽으면 나온다 | 별도 컬렉션(동기화 지점이 하나 늘고 AR-003 과 판단이 갈라질 위험) |
| R2 | 판 안내는 조립기(pipeline + version_policy)에서 | Aggregate 블록은 근거 글만 보고 판 메타를 모른다. AR-003 도 판 표시를 조립기 `_generate` 에서 붙였다 | Aggregate 블록에 판 메타 포트 추가(블록 계약 변경 · 재사용성 저하) |
| R3 | 조문 차이는 결정적(`difflib`), 요약만 LLM | 바뀐 조 번호 목록은 틀리면 안 되는 사실이라 규칙으로, 자연어 요약은 LLM. 본문 해시로 캐시 | 두 판 전체를 LLM 에 넣어 비교(긴 규정 토큰 초과, 조 번호 환각 위험) |
| R4 | 조문 경계 = 정규식 `^제\s*\d+\s*조(의\s*\d+)?` + 부칙 `^부\s*칙` | 회사 규정 doc/docx 는 struct-docparse 0.7.0 이 조문 제목 블록을 만들고 본문에 '제n조(…)' 가 남는다 | 파서 블록 구조 의존(형식별로 달라 취약) |
| R5 | 부칙 시행일은 부칙 절에서 '이 규정은 YYYY년 M월 D일부터 시행' 패턴 추출, 없으면 판 `valid_from` | `arag_extract/block.py` 가 이미 메타 추출에 뒷부분 1,500자(부칙·시행일)를 쓰는 관례 | LLM 추출(요지 LLM 호출과 합치면 비용 같지만 결정적 값이 우선) |
| R6 | 판 간 상충 답 정책: 현행 판 기준 + 이전 값은 '이전 기준' | 기본 프롬프트(g3) 규칙 "질문의 기준일에 유효한(현행) 규정으로 답하고, 대체된 이전 판은 '이전 기준' 으로만 밝혀라" 와 일치 | "확인 필요" 유지(spec Clarification 2 결과에 따라 바꿀 수 있게 설정 `conflict_policy = "current_first" | "ask"`) |

## Phase 1: Design

### data-model

`documents.revision_summary` (판 2개 이상 묶음의 두 번째 판부터, 없으면 필드 없음)

```json
{
  "prev_id": "d_1",
  "prev_valid_from": "2011-06-01",
  "added": ["제7조의2(온라인 동호회)"],
  "removed": [],
  "changed": ["제5조(지원금)"],
  "summary": "제5조 지원금 월 3만원 → 5만원, 온라인 동호회 조항 신설",
  "addendum_date": "2025-04-01",
  "text_sha256": {"prev": "…", "cur": "…"},
  "model": "large/…", "made_at": "2026-12-17T…", "version": "rev/0"
}
```

`Conflict` (arag_core/contracts.py) — 선택 필드 추가

```python
version_note: str = ""   # [bong][2026-12-xx] AR-004 '2011-06-01 시행 · 대체된 이전 판(~2025-03-31) ↔ 2025-04-01 시행 · 현행 — 개정: 제5조 …'
```

### 계약 (CLI · 설정)

```text
python -m arag_app [--db …] versions --summarize            # 판 묶음마다 개정 요지 보기(LLM 호출, 저장 안 함)
python -m arag_app [--db …] versions --summarize --apply    # 저장 (본문 해시 같으면 건너뜀)
python -m arag_app [--db …] versions --summarize --force    # 해시 같아도 다시 만들기
```

```toml
# [bong][2026-12-xx] AR-004 개정 요지 · 판 간 상충 시점 안내 (AR-003 판 메타가 있어야 동작)
[versions]
conflict_note = true          # 같은 규정의 다른 판끼리 상충이면 시행일 · 판 상태를 덧붙임
summary_in_conflict = true    # 안내에 새 판의 개정 요지 한 줄도 붙임 (요지가 있을 때만)
summary_evidence = false      # 판 비교 질문(판 필터 all)에서 개정 요지를 근거 1개로 추가
conflict_policy = "current_first"   # current_first(현행 판 기준으로 답) | ask(지금처럼 확인 필요 안내)
summary_llm = "large"         # 요지 LLM (graph.build.llm 과 같은 뜻)
summary_max_articles = 12     # 변경 조가 이보다 많으면 '전면 개정' 으로 요약
```

### Generate 글 형식

```text
[상충]
- 지원금 월 3만원 ↔ 지원금 월 5만원
  (판) 2011-06-01 시행 · 대체된 이전 판(~2025-03-31) ↔ 2025-04-01 시행 · 현행 / 개정: 제5조 지원금 3만원 → 5만원
- 같은 규정의 다른 판끼리 상충하면 현행 판 값으로 답하고 다른 판 값은 '이전 기준' 으로 밝혀라.   # conflict_policy=current_first 일 때만
```

### quickstart (검증 절차)

1. `pytest tests/test_version_conflict_note.py tests/test_revision_summary.py tests/test_version_filter.py -q`
2. `python -m arag_app --db agentic_rag_onto versions --summarize` → 동호회규정·교통비 지원 등 판 묶음 요지 확인 → `--apply`
3. `python -m arag_app ask "동호회 지원금은 얼마야?" --mode complex --override retrieve.version_filter=all` → `[상충]` 판 안내·답 확인
4. 같은 질문 `--override versions.conflict_note=false` → 기준과 같은 답인지 확인
5. 평가: `eval run --set v2` / `--set gov` 끔·켬, `eval score`·`report`, 판 상충 셋 별도 비교

## Complexity Tracking

| 추가 복잡도 | 왜 필요한가 | 더 단순한 대안을 버린 이유 |
|---|---|---|
| `Conflict.version_note` 계약 필드 | 판 안내를 Generate 까지 옮길 자리 | `note` 문자열에 덧붙이기 → obs 에서 원래 상충 글과 판 안내를 구분 못 함 |
| `revisions.py` 새 모듈 | 조문 나누기·차이·요약 캐시를 한곳에 | `versions.py` 에 넣기 → AR-003 공유 모듈(색인기·kgbuild 공용)이 LLM 의존을 갖게 됨 |

## 위험과 대책

| 위험 | 영향 | 대책 |
|---|---|---|
| 판 간 상충이 J5 로 잘 안 잡힘(현행 필터 `current` 가 기본이라 옛 판이 애초에 빠짐) | US1 효과가 판 비교 질문·`all` 설정에서만 보임 | 측정 셋을 판 비교·as_of 질문 위주로 구성, 기본 `current` 경로는 회귀만 확인 |
| 조문 정규식이 문서 형식마다 다름(hwp 변환·표 안 조문) | 요지의 조 목록 누락 | 조문 0개면 "조문 구분 실패 — 요지 없음" 으로 저장하지 않음, 표본 검토(SC-004) |
| LLM 요지 환각(없는 수치) | 잘못된 개정 안내 | 요약 입력을 변경 조 본문 쌍으로 한정, 요약의 숫자가 두 판 본문에 있는지 결정적 검사 후 없으면 요약 대신 조 목록만 |
| 현행 단정이 고객 정책과 어긋남 | 공공 고객 불만 | `conflict_policy` 설정(Clarification 2), 기본값은 답변 정책 확정 후 결정 |
| 문서 삭제·새 판 추가로 사슬 변경 | 오래된 요지 | `prev_id` 가 현재 사슬의 앞 판과 다르면 '오래됨' → `--summarize` 때 다시 만듦 |
