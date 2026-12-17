# Implementation Plan: AR-015 멀티턴 주제 바뀜 거절 회복

- **Feature ID**: AR-015 · **Spec**: `specs/AR-015-multiturn-refusal-recovery/spec.md`
- **작성일**: 2026-12-18 · **상태**: Draft (나중에 검증)
- **기준 커밋**: AgenticRAG `49dc204`
  - 이 커밋에 이전 대화 거절 답 빼기 · 다시 쓰기 거르기 · `--set shift` 가 들어 있다.

## Summary

멀티턴에서 최종 답이 거절이면 **앞 대화 없이 한 번 더** 답하는 단계(US1)를 거절 재시도 뒤에 붙인다. 이 단계는 이번 질문만으로 검색하고, 앞 대화 없이 답을 생성한다.

질문에 일상어(할아버지 · 와이프 · 애 …)가 있으면, 사전으로 규정 용어를 붙인 **추가 검색 질의**를 함께 보낸다(US2).

두 기능은 모두 설정으로 켜고 끄며, 기본은 끈다. 검증 전에는 켜지 않는다. 검증에 쓸 "사례와 같은 모양" 평가셋(US3)을 먼저 만들어, 지금 판에서 거절이 실제로 나오는지부터 확인한다.

공수는 2~3MD 로 본다.

## Technical Context

- **언어 · 판**: Python 3.12 (`.venv`), pydantic 계약(`arag_core.contracts`)
- **의존성**: 새 의존성 없음. 사전 파일은 YAML (`.venv` 에 PyYAML 6.0.4 있음)
- **서버**: 8085 qwen4-35b-a3b-reap25-ssd(답 생성), 8087 scout-0.8b(요약), Jev(A30), 임베딩 · 리랭커 — 지금과 같음
- **DB**: agentic_rag_sdp07 (운영, 판 메타 없음)
- **시험**: pytest — 새 파일 `tests/test_refusal_recovery.py`. 공유 시험 파일과 따로 커밋할 수 있게 한다.
- **평가**: `eval run --set v2 | shift | shift2 --mode auto`, Claude 판정, `eval compare` (기준 = 지금 판 3회 또는 ar010_base_v2 · ar010_stream_v2 · ar011_on_v2 · tshift_noline_v2)
- **제약**: 꺼져 있으면 동작 · 출력 · 호출 수가 지금과 글자까지 같아야 한다. 단일 질문(앞 대화 없음)에는 US1 이 닿지 않는다.

## Constitution Check (AgenticRAG 원칙)

| 원칙 | 이 기능에서 | 결과 |
|---|---|---|
| config.toml 로 켜고 끄기 | `[routing].history_free_retry = false` · `[retrieve].term_map = false` · `[retrieve].term_map_file = "config/term_map.yaml"` | ✅ |
| arag_* 블록 분리 | US1 은 조립기(pipeline)의 경로 처리. US2 는 질의 만들기라 pipeline 의 질의 목록 단계에 둔다(블록 계약은 안 바꿈) | ✅ |
| obs 기록 | `result["history_free_retry"] = {"tried","answered","evidence","ms"}`, eval 결과 줄 · span 에 남김 | ✅ |
| 평가셋 재측정 | v2 · shift2 (+ shift) 에서 끔/켬 비교, 사례 재현 3회 | ✅ |
| [bong][날짜] 주석 | 바뀌는 줄마다 `# [bong][2026-12-xx] AR-015 …` | ✅ |
| 12-17 교훈 | 모든 질문에 닿는 프롬프트 변경은 v2 를 낮췄다(0.836) → **거절일 때만** 작동하게 | ✅ |

## Project Structure

```
packages/arag_app/arag_app/pipeline.py    # 수정: _history_free_retry() 추가, _ask_auto · _ask_core(simple·complex) 끝에서 호출
                                          #       _term_queries() — 사전 질의 추가, RetrieveInput(queries=[…]) 만드는 4곳(884·975·1192·1432행 부근)
packages/arag_app/arag_app/term_map.py    # 신규: 사전 읽기 · 질문에서 일상어 찾기 · 규정 용어 붙인 질의 만들기
packages/arag_core/arag_core/stream_filter.py   # 수정: RESET_DIVIDERS 에 "history_free": "── 앞 대화 없이 다시 쓴 답 ──"
packages/arag_app/arag_app/evaluate.py    # 수정: 결과 줄에 history_free_retry · term_queries, SET_NAMES 에 shift2
config/config.toml                        # 수정: [routing].history_free_retry · [retrieve].term_map · term_map_file (기본 끔), [eval].evalset_shift2
config/term_map.yaml                      # 신규: 일상어 → 규정 용어 (사람이 고치는 표)
dataset/eval/evalset_shift_v2.jsonl       # 신규(git 밖, dataset 링크): 사례 모양 30문항
tools/ar015/make_shift_v2.py              # 신규: 평가셋 만들기 (시드 고정)
tests/test_refusal_recovery.py            # 신규
report/멀티턴거절회복_평가보고서_2026MMDD.md   # 신규
```

## Phase 0: Research — 결정

| 결정 | 근거 | 대안 |
|---|---|---|
| D1. US1 은 **거절 재시도(refusal_retry) 뒤**, Verify 앞에 둔다 | 거절 재시도는 앞 대화를 붙인 채 다시 찾는다. 그것도 실패했을 때만 앞 대화를 빼야 후속 질문을 덜 해친다. | 거절 재시도 안에서 앞 대화를 빼기: 진짜 후속 질문의 재시도까지 맥락을 잃는다 |
| D2. US1 은 **앞 대화가 있고(len>0) 최종 거절일 때만** 작동한다 | 첫 턴 · 단일 질문 평가(v2 75문항)에는 닿지 않는다. 12-17 에 확인한 "모든 질문에 닿으면 v2 하락" 을 피한다. | J_FOLLOW 가 새 주제라 할 때만: J_FOLLOW 가 불안정하다(AUC 0.86). 사례 3턴째는 0.236 이라 '후속' 으로 판정돼 놓친다 |
| D3. US1 의 검색은 `[question]` 하나, 근거 고르기는 첫 시도와 같은 문턱, 답 생성은 `history=[]` | 12-17 조합 시험에서 "이번 질문만 검색 + 앞 대화 없음" 이 사례를 풀었다(2/2) | 낮은 문턱(retry_drop 0.05): 문서에 없는 질문 누출 위험 — 시험에서 비교(T015) |
| D4. US1 의 답이 거절이면 원래 결과를 둔다. 답이면 그 답 + 그 근거로 Verify | 거절 재시도(`_retry_refusal`)와 같은 규칙이라 코드 · 화면 흐름을 재사용한다 | — |
| D5. US2 는 **추가 질의**만. 원래 질의가 `queries[0]`(리랭커 기준) | 원래 검색 결과를 해치지 않고 후보만 늘린다. 프롬프트는 안 건드린다(12-17 교훈) | 질의 자체를 바꾸기: 사전 단어가 엉뚱하게 걸릴 때 원래 결과를 잃는다 |
| D6. 사전은 단어 → 용어 목록, 단어 경계는 부분 문자열(한국어 조사 붙음)로 | "할아버지가" · "할아버지는" 도 걸려야 한다. 짧은 단어("애")는 오탐이 많아 `min_len` · 예외 목록으로 막는다 | 형태소 분석(Nori · Kiwi): 의존성 · 지연 증가 — 2단계 |
| D7. US2 의 "근거 앞 용어 한 줄" 변형(spec US2 끝)은 **선택 실험**으로만 | 프롬프트에 닿으므로 사전에 걸린 질문에만 넣어도 v2 영향을 따로 재야 한다 | — |
| D8. 평가셋 shift2 는 **지금 판에서 거절이 나오는 문항만** 고른다 | 기준에서 실패하지 않으면 개선을 잴 수 없다(shift v1 은 기준 거절 0/30) | — |

## Phase 1: Design

### US1 — `_history_free_retry(result, question, history, groups, evidence, counts, generate_prompt)`

```
1) 조건: 설정 켬 · len(history) > 0 · result["refused"] 가 True — 아니면 (result, evidence) 그대로
2) emit_stage("history_free_retry", "start")  → 화면 '앞 대화 없이 다시 찾는 중…'
3) 검색: RetrieveInput(queries=[question] + 사전 질의(US2 켰으면), groups)
4) 근거 고르기: analyze.run(question=question, drop_threshold=평소 값, max_evidence=complex 상한)
5) 근거 0 → 원래 결과
6) emit_reset("history_free") → generate(question, history=[], evidence=new_evidence, prompt=generate_prompt)
7) 거절 아님 · 오류 아님 → new_result (answer · refused=False · citations · evidence · generation 갱신)
   거절 → 원래 결과
8) result["history_free_retry"] = {"tried": True, "answered": …, "evidence": n, "ms": …}
   timings_ms["history_free_retry"], total 에 더함 · counts 에 호출 수 더함
```

호출 위치:
- `_ask_auto` 끝: `_retry_refusal` 뒤, `_apply_verify` 앞 (1312~1319행 부근). 답했으면 `extra_input = None`.
- simple 경로 일찍 끝나는 곳(1288행 부근)
- `_ask_core` 의 simple · complex 강제 경로 — mode 가 auto 가 아닐 때도 같게 할지는 T009 에서 정한다. 운영 기본은 auto 라 P2 로 둔다.

### US2 — `term_map.py`

```yaml
# config/term_map.yaml — 일상어 → 규정 용어 (검색 추가 질의용, 답 생성 프롬프트에는 안 씀)
min_len: 2                 # 이보다 짧은 일상어는 무시 ("애" 처럼 오탐이 많은 말은 아래 exact 로)
terms:
  할아버지: [조부모]
  할머니: [조부모]
  외할아버지: [외조부모]
  와이프: [배우자]
  남편: [배우자]
  아내: [배우자]
  장인: [배우자 부모]
  시어머니: [배우자 부모]
exact:                     # 질문에 띄어 쓴 낱말로 있을 때만
  애: [자녀]
```

- `find_terms(question, term_map) -> list[str]`: 걸린 규정 용어 (중복 제거, 순서 유지)
- `term_query(question, terms) -> str`: `"{question} {' '.join(terms)}"`
- pipeline `_queries_with_terms(query_text, question) -> list[str]`: `[query_text]` 또는 `[query_text, term_query]` (같으면 하나)

### 데이터 모델 (결과 · 평가 줄)

- `result["history_free_retry"]`: `{"tried": bool, "answered": bool, "evidence": int, "ms": float}` 또는 없음
- `result["term_queries"]`: `["할아버지 돌아가시면 … 조부모"]` 또는 `[]`
- eval 결과 줄에 같은 두 칸

### 평가셋 shift2 만들기 (US3)

1. 사례와 같은 모양의 후보 60개를 만든다.
   - 앞 대화: 같은 문서 주변의 답 없는 질문 1~2턴을 넣는다. 답은 거절 글이다.
   - 이번 질문: 다른 문서의 답 있는 v2 질문이다. 그중 1/3 이상은 일상어 질문이다.
   - 일상어 질문은 v2 · spacing 셋의 문항을 고치거나 새로 쓰고, 정답은 v2 근거에서 가져온다.
2. 지금 판(`49dc204`)으로 한 번 돌려 **거절이 나온 문항을 우선** 담아 30문항을 고른다. 목표는 기준 거절 5개 이상이다.
3. `source_id` · `shift_kind` · `colloquial_terms` 칸을 남긴다.

## 검증 계획 (나중에)

| 순서 | 실행 | 보는 것 |
|---|---|---|
| 1 | shift2 기준 run (지금 판) | 거절 ≥ 5/30 인지 (아니면 평가셋 다시) |
| 2 | 사례 재현 `tools/ar015/replay_topic_shift.py B` ×3 (US1 켬 · US2 켬 · 둘 다) | SC-001 |
| 3 | v2 · shift2 · shift 를 US1 만 / US2 만 / 둘 다 켜고 각 1회 | SC-002 · SC-003 · SC-004 |
| 4 | `eval compare` (v2 는 기준 4회, shift2 는 기준 1회 + 재시험 1회) | 차이 · 부호 검정 |
| 5 | 지연: 거절 문항 / 아닌 문항 따로 p50 · p90 | SC-005 |

명령 예:

```bash
.venv/bin/python -m arag_app eval run --set shift2 --mode auto --name ar015_base_shift2
.venv/bin/python -m arag_app eval run --set v2 --mode auto --name ar015_us1_v2 --override routing.history_free_retry=true
.venv/bin/python -m arag_app eval run --set shift2 --mode auto --name ar015_both_shift2 \
    --override routing.history_free_retry=true --override retrieve.term_map=true
.venv/bin/python -m arag_app eval compare --name ar010_base_v2,ar010_stream_v2,ar011_on_v2,tshift_noline_v2 --vs ar015_us1_v2
```

## 위험

| 위험 | 대응 |
|---|---|
| 진짜 생략 질문("그럼 부장은?")이 앞 대화 없이 엉뚱한 답을 냄 | v2 후속 25문항의 AC · fp 를 따로 집계 (T016). 나빠지면 "J_FOLLOW < 0.5 일 때만" 같은 조건을 더함 |
| 문서에 없는 질문이 US1 에서 지어낸 답을 냄 | 근거 문턱은 평소 값(D3), v2 답 없는 10 + shift2 답 없는 문항 누출 0 확인 |
| 사전 단어 오탐("애" → 자녀) | `min_len` · `exact` 분리, 걸린 질의를 결과 줄에 남겨 확인 |
| 거절 문항 지연 증가 | 거절일 때만 검색 1 + 판정 + 답 1회 (≈ +5~10초), SC-005 로 확인 |
