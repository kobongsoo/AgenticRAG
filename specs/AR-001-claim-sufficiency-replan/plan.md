# Implementation Plan: AR-001 클레임 단위 충분성 판정과 표적 재검색

- **Spec**: `specs/AR-001-claim-sufficiency-replan/spec.md` · **기준 커밋**: `49b25c0`

## Summary
Reason 블록에 "클레임 판정" 단계를 추가한다. 클레임은 Summarize가 이미 만든 `Fact.claim`과 질문의 열거 항목에서 얻는다. 클레임마다 Jev에 새 질문 J6C를 batch로 묻고, 부족한 클레임만 Replan의 `missing`으로 넘긴다. 설정으로 켜고 끄며 기본은 꺼 둔다.

## Technical Context
- **Language/Version**: Python 3.11+ (packages/arag_* 패키지)
- **Primary Dependencies**: 기존 `JevHttpDecider.yesno_many` (packages/arag_adapters/arag_adapters/jev.py), pydantic 계약(arag_core/contracts.py)
- **Storage**: 변경 없음(obs MongoDB span에 필드 추가)
- **Testing**: pytest `tests/test_complex_blocks.py`, `tests/test_adaptive_blocks.py` + 평가 `python -m arag_app eval run --set v2`
- **Target Platform**: Mac(파이프라인) + A30 jev_server
- **Performance Goals**: 클레임 6개 batch J6C 1회 ≈ 0.4초(batch 40건 2.5초 측정 기준)
- **Constraints**: `[agent].max_jev_calls`, `time_budget_complex` 준수

## Constitution Check
- [x] config.toml로 켜고 끄기: `[agent].claim_mode`, `claim_threshold`, `max_claims`
- [x] 블록 분리: 판정은 arag_reason 안, 질의 생성은 arag_replan 그대로(입력만 바뀜)
- [x] obs 기록: reason span output에 claims
- [x] 평가셋 재측정: v2·gov, 결과를 `doc/클레임판정_<날짜>.md`로 남김
- [x] 주석 관례: 바꾼 줄에 `# [bong][2026-12-xx]`

## Project Structure
```
packages/arag_core/arag_core/contracts.py      # Claim 계약 추가, Reasoning/ReasonOutput에 claims
packages/arag_reason/arag_reason/block.py      # ReasonConfig(claim_mode·claim_threshold·max_claims), _judge_claims(), build_claims()
packages/arag_reason/arag_reason/claims.py     # (신규) 사실·질문 → 클레임 만들기, 중복 합치기, 질문 열거 항목 규칙
packages/arag_app/arag_app/pipeline.py         # Reason 호출 시 facts 전달 확인, missing → Replan 연결부
packages/arag_app/arag_app/config.py           # [agent] 새 키 기본값·검증
config.toml                                    # [agent] claim_mode = "off" 등 3줄
tests/test_claims.py                           # (신규) 클레임 만들기·판정·폴백 단위 시험
```

## Phase 0: Research
- **결정 1**: 클레임 출처는 `Fact.claim`(Summarize 결과). **근거**: 이미 질문 관련 사실만 뽑고 quote로 근거가 붙어 있다. **대안**: 27B로 질문 분해 → 호출·지연 증가, scout로 분해 → 새 프롬프트·평가 필요.
- **결정 2**: 판정은 Jev 새 질문 J6C "제시된 근거가 다음 주장을 그대로 뒷받침하는가? 주장: {claim}". **근거**: J9(문장 지지)와 같은 형태라 Jev가 잘하는 유형이다. **대안**: J9 재사용 → 답 문장용 프롬프트라 상태 구성이 다르다(측정 후 선택 가능).
- **결정 3**: 질문 열거 항목은 규칙(‘A와 B, C’ · ‘A·B’ · ‘~및~’)으로만 뽑는다. LLM은 쓰지 않는다.

## Phase 1: Design
- **data-model**: `Claim(text:str, source:Literal["fact","question"], eids:list[str], p:float|None, sufficient:bool|None, judged:bool)`
- **흐름(Reason.run)**: J6 → (27B 추론) → [claim_mode=facts] build_claims → J6C batch → 부족 클레임을 `reasoning.missing` 앞쪽에 넣음 → J7 → sufficient 판정
- **계약**: `ReasonOutput.claims`(기본 빈 목록, 스키마 판은 `arag.reason_out/0` 유지 — 선택 필드 추가)
- **quickstart**:
  1. `config.toml`에서 `[agent] claim_mode = "facts"`
  2. `python -m arag_app ask --mode complex "출장비 한도와 승인권자, 정산 기한은?"` → 출력의 클레임 표 확인
  3. `python -m arag_app eval run --set v2 --name claim_on` / `claim_off` 비교 → `eval report`

## Complexity Tracking
| 추가 복잡도 | 이유 | 더 단순한 대안을 버린 이유 |
|---|---|---|
| 새 모듈 claims.py | 클레임 만들기·합치기 규칙을 Reason 본문과 분리해 시험 | block.py에 넣으면 470줄 파일이 더 커지고 단위 시험이 어려움 |

## 위험과 대책
- J6C 오판(맞는 클레임을 부족으로) → 불필요 재검색: `claim_threshold`를 AR-008 보정 결과로 정한다. 초기값 0.5, 측정 후 조정.
- 사실이 질문 항목을 놓침 → US3 규칙 보강으로 일부 대응, 남는 것은 기존 J7가 잡는다.
