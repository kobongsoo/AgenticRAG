# Implementation Plan: AR-011 답 문장 모순 판정(J9C) 1단계

- **Feature ID**: AR-011 · **Spec**: `specs/AR-011-verify-polarity/spec.md`
- **작성일**: 2026-12-17 · **상태**: Draft
- **기준 커밋**: AgenticRAG `c3b806c`

## Summary
Verify 블록(`packages/arag_verify/arag_verify/block.py`)은 지금 J9 하나로 "뒷받침되는가"만 판정한다. 1단계에서는 J9를 통과하지 못한 문장에만 Jev 질문 J9C "이 문장은 근거와 모순되는가?"를 하나 더 묻는다. 그 결과로 `polarity`(contradict / unsupported)를 기록하고 표시만 한다. 설정 `[verify].polarity`(기본 false)로 켜고 끈다. J9C는 `jev_judges.judge_questions()`에 등록해 AR-008 보정·기록 체계에 그대로 들어가게 한다. 품질은 소량 라벨로 `eval jev-calib`에서 잰다. 3분류 헤드 파인튜닝과 문장 오프셋 인용은 2단계로 미룬다. 공수는 3~4MD다.

## Technical Context
- **언어·버전**: Python 3.11(기존 패키지와 같음), pydantic 계약(`arag_core.contracts.Contract`)
- **의존성**: 새 의존성 없음. Jev는 기존 `JevHttpDecider.yesno_many()`(A30 jev_server, Jev-Style 2B v4)를 쓴다.
- **저장소**: MongoDB obs(`spans`)에 Verify span 출력으로 기록하고, eval 결과 행(`eval/runs/*.jsonl`)의 `verify` 필드에 남긴다.
- **테스트**: pytest(`tests/test_blocks.py`에 가짜 Decider), `tests/test_calibrate.py`(J9C 라벨·성적표), v2·gov 평가셋 재측정
- **대상 환경**: 온프레미스 A30(Jev 서버), CLI `python -m arag_app ask|chat|eval`, HTTP·MCP(`mcp_server.py`)
- **성능 목표**: 추가 Jev 호출은 걸린 문장 수만큼(J9 미통과 비율이 약 8%라 질문당 평균 1회 이하), p50 지연 증가 ≤ 150ms
- **제약**: 꺼져 있을 때는 동작·출력·Jev 호출 수가 지금과 같아야 한다. `[verify].action` 의미는 바꾸지 않는다.

## Constitution Check (AgenticRAG 원칙)
| 원칙 | 이 기능에서 | 결과 |
|---|---|---|
| config.toml로 켜고 끄기 | `[verify] polarity = false`, `contradict_threshold = 0.5`, `[jev.thresholds]`에는 넣지 않음(보정 전 값은 `[verify]`에 둠) | ✅ |
| arag_* 블록 분리 | 판정 로직은 `arag_verify` 블록 안에서 처리하고, pipeline은 설정 전달과 결과 표시만 한다. 블록 계약 schema는 `arag.verify_out/0`에 선택 필드만 추가한다. | ✅ |
| obs 기록 | Verify span `output.sentences`에 `polarity`·`p_contradict`를 추가하고, J9C 호출은 Jev 클라이언트가 판정 id `J9C`로 기록한다. | ✅ |
| 평가셋 재측정 | v2·gov에서 꺼짐/켜짐 두 run(SC-001·SC-002) + 모순 라벨셋 성적표(SC-003~005) | ✅ |
| [bong][날짜] 주석 관례 | 바뀌는 줄마다 `# [bong][2026-12-xx] AR-011 …` | ✅ |
| AR-008 보정 체계 재사용 | `judge_questions()`에 J9C 등록 → 질문 지문으로 보정표 자동 매칭, `LABELED_JUDGES`에 J9C 추가 | ✅ |

## Project Structure
```
packages/
  arag_verify/arag_verify/block.py        # 수정: J9C_QUESTION, VerifyConfig.polarity·contradict_threshold, run()에 2차 판정, VerifyOutput.contradicted
  arag_app/arag_app/jev_judges.py         # 수정: "J9C": J9C_QUESTION 등록
  arag_app/arag_app/pipeline.py           # 수정: VerifyConfig에 [verify].polarity 전달(444행 부근), result["verify"]["contradicted"]
  arag_app/arag_app/cli.py                # 수정: "*검증:" 줄 옆에 모순 문장 출력(782행 부근)
  arag_app/arag_app/evaluate.py           # 수정: report()의 verify_rows 집계에 contradict 수(823행 부근)
  arag_app/arag_app/calibrate.py          # 수정: LABELED_JUDGES에 J9C, 라벨 파일 읽기(load_polarity_labels)
config/config.toml                        # 수정: [verify] polarity·contradict_threshold (기본 끔)
eval/polarity/                            # 신규: labels.jsonl(라벨), make_labels.py(변조 문장 생성), README.md
tests/test_blocks.py                      # 수정: Verify polarity 시험
tests/test_calibrate.py                   # 수정: J9C 라벨·성적표 시험
```

## Phase 0: Research
| 결정 | 근거 | 대안 |
|---|---|---|
| D1. J9C는 **J9 미통과 문장에만** 묻는다 | 통과 문장은 모순일 가능성이 낮다. 추가 호출을 걸린 문장 수(약 8%)로 줄여 지연 목표를 지킨다. | 모든 문장에 묻기: 호출이 2배가 되고, 지지 판정과 충돌할 때 해석이 어렵다. |
| D2. 3분류 대신 **예/아니오 질문을 하나 더** 쓴다 | 기존 Jev 로짓 판정·보정 체계를 그대로 쓸 수 있고 학습이 필요 없다. | bge-reranker 백본 3분류 헤드: 모순 라벨 수백 건과 학습이 필요하다(2단계). |
| D3. 질문 문구는 "이 문장은 근거와 모순되는가?" | J9와 대칭이고, 판정 id를 질문 글로 찾는 Jev 클라이언트 규칙과도 맞다. 문구가 바뀌면 보정표가 자동으로 꺼진다. | "근거와 반대되는 내용을 말하는가?": 라벨셋에서 둘을 비교해 고정한다(T004). |
| D4. 문턱은 `[verify].contradict_threshold`에 둔다 | AR-008 원칙상 보정 전 값은 정책 문턱 영역(`[jev.thresholds]`)과 분리한다. 보정 켬과 함께 옮긴다. | `[jev.thresholds].contradict`: 보정 켬 릴리스 때 옮긴다. |
| D5. 라벨은 변조 문장 + 수작업 | 정답 사실의 숫자·날짜·부정어를 바꾸면 모순 사례를 값싸게 만들 수 있다. 실제 분포는 수작업 라벨로 보완한다. | eTracer-Bench 번역: 도메인이 달라 2단계 학습용으로 미룬다. |

## Phase 1: Design

### Data model
- `VerifyOutput.sentences[i]`: `{"text","cited","p","ok"}` + **`"polarity"`**(`supported`|`contradict`|`unsupported`, polarity 꺼짐이면 키 없음) + **`"p_contradict"`**(float|None)
- `VerifyOutput.contradicted: list[str] = []`(신규, 기본 빈 목록 → 계약 호환)
- `VerifyOutput.degraded`에 `"jev_polarity"` 값이 추가될 수 있음
- `eval/polarity/labels.jsonl` 한 줄: `{"item_id","set","sentence","evidence":[…text…],"label":"contradict|unsupported|supported","source":"manual|perturb"}`

### 계약(설정·CLI)
```toml
[verify]
enabled = true
action = "mark"
polarity = false               # [bong][2026-12-xx] AR-011 true 면 J9 에 걸린 문장에만 J9C(모순인가) 를 더 묻고 표시만 함
contradict_threshold = 0.5     # J9C 이 이상이면 모순 (보정 전 초기값 — US3 성적표로 다시 정함)
```
- CLI: `ask` 출력에 `*검증:fail 걸린 문장:[…] 모순 문장:[…]`
- eval: `python -m arag_app eval jev-calib --set v2 --polarity-labels eval/polarity/labels.jsonl`(라벨 파일이 있으면 J9C 줄 추가)

### Quickstart(검증 절차)
1. `pytest tests/test_blocks.py -k polarity tests/test_calibrate.py -k j9c`
2. 꺼짐 기준: `eval run --set v2 --name ar011_off` → 기준 run과 AC·jev 호출 수 비교(SC-001)
3. 켬: `eval run --set v2 --name ar011_on --override verify.polarity=true` → 지연·호출 수(SC-002)
4. `python eval/polarity/make_labels.py` → `labels.jsonl` 확인 → `eval jev-calib --polarity-labels …`(SC-003~005)

## Complexity Tracking
| 추가 복잡도 | 왜 필요한가 | 더 단순한 대안을 버린 이유 |
|---|---|---|
| VerifyOutput 필드 2개 추가 | 모순 문장을 결과·기록에 남겨야 한다. | `failed`에 접두어를 붙이기: 기존 소비자(regenerate의 `avoid_sentences`)를 깨뜨린다. |
| 라벨 생성 스크립트 | 평가 없이는 2단계 판단을 할 수 없다. | 수작업만: 150건을 넘기기 어렵다. |

## 위험과 대책
| 위험 | 대책 |
|---|---|
| Jev-Style 2B가 '모순'과 '없음'을 잘 구분하지 못한다(제로샷) | 기본 끔·표시만으로 시작한다. SC-003 미달이면 질문 문구를 비교하고(T004), 그래도 미달이면 2단계 학습으로 넘긴다. |
| 변조 라벨이 너무 쉬워 점수가 부풀려진다 | 성적표를 source(manual / perturb)별로 따로 낸다. 판단은 manual 기준으로 한다. |
| 상충 근거(J5)와 겹쳐 오판한다 | NEEDS CLARIFICATION 1을 정하기 전에는 상충 근거가 있는 문항을 성적표에서 따로 표시한다. |
| 지연 증가 | 걸린 문장에만 묻고 `yesno_many`로 묶어 1회 왕복으로 처리한다. |
