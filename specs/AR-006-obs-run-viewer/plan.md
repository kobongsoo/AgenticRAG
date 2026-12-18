# Implementation Plan: AR-006 운영 웹 콘솔 1단계 — 실행 추적 읽기 뷰어

- **Feature ID**: AR-006 · **Spec**: `specs/AR-006-obs-run-viewer/spec.md`
- **작성일**: 2026-12-18 · **기준 커밋**: `20cba2d`

## Summary

`arag_app console` 명령으로 로컬 HTTP 서버(FastAPI + uvicorn, 선택 설치 `arag_app[console]`)를 띄워, obs DB(`[obs].db`, 기본 `agentic_rag_obs`)의 runs · spans · span_payloads · stage_metrics 를 **읽기 전용** JSON API 로 내놓고, 정적 HTML 한 장이 목록 · 상세 · 지표 화면을 그린다. 새 HTTP 서버를 만드는 몫이 백로그 가정에 없던 일이라, 범위를 읽기 뷰어로 줄여 백로그 1단계 공수(10~15 MD 중 일부)를 **5~7 MD 추정**으로 잡는다. 청크 · OKF 편집은 범위 밖.

## Technical Context

- **언어 · 버전**: Python ≥ 3.11
- **의존성(선택 설치)**: `fastapi`, `uvicorn` — 판 고정(AR-007 `mcp==2.3.0` 처럼). 기존 `pymongo` 재사용
- **저장소**: MongoDB obs DB 읽기만
- **테스트**: pytest + FastAPI TestClient, mongomock 또는 시험용 로컬 Mongo DB(`agentic_rag_obs_test`)
- **대상 환경**: 맥북 로컬 브라우저, 127.0.0.1:8090
- **성능 목표**: 목록 1초 안(SC-002) — 기존 인덱스만 쓰는 쿼리
- **제약**: 읽기 전용, level 이 기록하지 않은 원문은 보여 주지 않음, 화면에 HTML 삽입 금지

## Constitution Check

| 원칙 | 이 기능 | 결과 |
|---|---|---|
| config.toml 로 켜고 끄기 | 새 `[console]` 섹션(host · port · page_size · allow_remote=false). 명령을 실행하지 않으면 아무것도 안 뜸 | ✅ |
| arag_* 블록 분리 | 서버 · API 는 `arag_app/console/`, obs 읽기 쿼리는 `arag_adapters/obs_query.py` 로 분리(쓰기 클래스 `ObsWriter` 와 별개) | ✅ |
| obs 기록 | 콘솔 자체는 질의를 만들지 않으므로 run 기록 안 함(접속 로그만 stderr) | ✅ |
| 평가셋 재측정 | 답변 경로를 바꾸지 않음 → 평가 재측정 불필요(SC-004 로 회귀만 확인) | ✅ |
| [bong][날짜] 주석 | 바뀌는 줄마다 `# [bong][2026-12-xx] AR-006 …` | ✅ |

## Project Structure

```
packages/arag_adapters/arag_adapters/
└── obs_query.py          # (신규) list_runs · get_run · list_spans · get_payloads · stage_summary (읽기만)
packages/arag_app/arag_app/
├── console/
│   ├── __init__.py       # (신규)
│   ├── server.py         # (신규) create_app(config) — FastAPI 라우트, 읽기 전용
│   └── static/
│       ├── index.html    # (신규) 목록 · 상세 · 지표 (정적, 빌드 없음)
│       └── console.js    # (신규) fetch → textContent 로 그림
└── cli.py                # (수정) `console` 하위 명령 (--host --port)
packages/arag_app/pyproject.toml   # (수정) optional console = ["fastapi==<고정>", "uvicorn==<고정>"]
config/config.toml        # (수정) [console]
tests/
├── test_obs_query.py     # (신규)
└── test_console_api.py   # (신규) TestClient, 쓰기 0건 확인
report/운영콘솔_사용설명서_2026MMDD.md   # (신규)
```

## Phase 0 — Research (결정 · 근거 · 대안)

1. **서버 = FastAPI + uvicorn(선택 설치)** — 근거: 사내 다른 제품(moai_decide)이 이미 FastAPI 를 써 운영 익숙함, TestClient 로 시험 쉬움. 대안: 표준 라이브러리 `http.server`(의존성 0 이나 라우팅 · 검증을 직접 짜야 함).
2. **화면 = 정적 HTML + 순수 JS** — 근거: 저장소에 프런트엔드 빌드가 없고, 1단계는 표 · 막대 · 펼침이면 충분. 대안: React(백로그 제안) — 2단계 편집 화면에서 다시 판단(clarification 1).
3. **읽기 전용 보장** — 쿼리 모듈이 `find` · `aggregate` 만 쓰고, 시험에서 쓰기 명령 감시(SC-003). 가능하면 Mongo 읽기 전용 사용자 URI 를 `[console].mongo_uri` 로 받을 수 있게.
4. **원문 범위 = obs level 그대로** — 근거: FR-003, 개인 · 문서 원문이 기록 정책 밖으로 새지 않게. 대안: 색인 DB 에서 청크 원문을 끌어오기(ACL 우회 위험 → 2단계에서 ACL 과 함께).
5. **바인딩 = 127.0.0.1 기본** — 근거: 인증이 없으므로. 바깥 공개는 `allow_remote = true` + 시작 경고(clarification 2).

## Phase 1 — Design

### API 계약 (읽기 전용, JSON)

```
GET /api/runs?route=&status=&user=&since=&until=&min_ms=&page=1&size=50
  → {"total": 1234, "items": [{"run_id","created_at","kind","route","status","timings_ms":{"total"},"user":{"id"},"question"?}]}
GET /api/runs/{run_id}
  → {"run": {...}, "spans": [{"stage","name","started_at","duration_ms","status", ...}], "level": "summary|full|off"}
GET /api/runs/{run_id}/payloads      → span_payloads (level=full 일 때만, 없으면 {"expired": true} 또는 404)
GET /api/stages?since=&until=        → [{"stage","name","count","p50_ms","p95_ms","errors"}]
GET /                                → static/index.html
```
- 쓰기 메서드(POST/PUT/DELETE) 라우트 없음.
- 응답의 원문 필드는 obs 에 있는 그대로, 화면은 textContent 로만 넣음.

### 화면 흐름

목록(필터 · 페이지) → run 상세(요약 · 단계 막대 · span JSON 펼침 · 탭: 답 / 근거 / Verify / 원문 payload) → 지표 탭(기간 선택, 단계별 표).

### quickstart (검증 절차)

1. `uv pip install -e "packages/arag_app[console]"`
2. `.venv/bin/python -m arag_app ask "경조휴가는 며칠?"` 로 run 1건 생성
3. `.venv/bin/python -m arag_app console` → `http://127.0.0.1:8090/` → 목록 첫 줄 → 단계 막대 확인
4. `[obs].level = "full"` 로 한 건 더 → 근거 · payload 탭 확인
5. `pytest tests/test_console_api.py tests/test_obs_query.py`

## Complexity Tracking

| 항목 | 왜 필요한가 | 더 단순한 대안을 안 쓴 이유 |
|---|---|---|
| 새 HTTP 서버 | 저장소에 HTTP 접점이 없음 | MCP(stdio)는 브라우저 화면이 될 수 없음 |
| 쿼리 모듈 분리 | 쓰기 클래스와 섞이면 읽기 전용 보장이 어려움 | `ObsWriter` 에 읽기 함수 추가 |

## 위험과 대책

- **원문 노출** → level 준수 + 로컬 바인딩 + 원격은 설정 · 경고. 2단계 전에는 고객 PC 공개 금지 문구를 설명서에.
- **대량 run 에서 느림** → 인덱스 맞는 필터만 허용, `min_ms` 는 `timings_ms.total` 인덱스 사용.
- **스키마 변화** → 화면은 모르는 필드를 JSON 펼침으로만 보여 주고, 고정으로 쓰는 필드는 obs.py 와 같은 이름만.
