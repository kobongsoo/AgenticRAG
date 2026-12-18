# Implementation Plan: AR-016 평가셋 확장 · 사람 검수 라벨

- **Feature ID**: AR-016 · **Spec**: `specs/AR-016-evalset-expansion-review-labels/spec.md`
- **작성일**: 2026-12-18 · **기준 커밋**: `20cba2d`

## Summary

1단계(도구, 2~3 MD 추정)는 ① 모순 라벨 검수 대기열 CLI(`eval polarity-review`), ② `eval jev-calib --group-by set`, ③ 평가셋 · 보정용 분할 검사(`eval split-check`)이다. 2단계(데이터, 4~7 MD + 검수자 시간)는 gov 확장셋 · 보정용 셋 작성과 검수, 그리고 AR-011 · AR-012 재측정이다. 백로그 공수 6~10 MD는 두 단계 합이다.

## Technical Context

- **언어 · 버전**: Python ≥ 3.11 (`packages/*/pyproject.toml`), uv 가상환경 `.venv`
- **의존성**: 새 의존성 없음. 보정 계산은 기존 선택 설치 `arag_app[calib]`(numpy · scipy · scikit-learn · matplotlib)
- **저장소**: 라벨 · 평가셋은 JSONL 파일(`eval/polarity/`, `dataset/eval/`), git 제외 규칙 유지. 결과는 `eval/calib/<name>/`
- **테스트**: pytest (`tests/`), 시험 데이터는 원문 없는 가짜 문장으로
- **대상 환경**: 연구원 맥북 터미널(CLI)
- **성능 목표**: 대기열 화면 전환 즉시(파일 수천 줄 규모)
- **제약**: 원문이 담긴 라벨 · 평가셋은 커밋하지 않음. 기존 `labels.jsonl` 형식은 필드 추가만.

## Constitution Check

| 원칙 | 이 기능 | 결과 |
|---|---|---|
| config.toml 로 켜고 끄기 | 새 CLI 명령 · 옵션만 추가, 기본 동작 불변. 보정용 셋 경로는 `[eval] calibset_gov` 키 | ✅ |
| arag_* 블록 분리 | 평가 도구만 `packages/arag_app` 안(polarity.py · calibrate.py · 신규 evalsets.py) | ✅ |
| obs 기록 | 평가 명령은 기존과 같게 run 기록(검수 CLI 는 기록 안 함 — 질의가 아님) | ✅ |
| 평가셋 재측정 | 2단계 끝에 AR-011 · AR-012 · gov MDE 재측정을 tasks 에 포함 | ✅ |
| [bong][날짜] 주석 | 바뀌는 줄마다 `# [bong][2026-12-xx] AR-016 …` | ✅ |

## Project Structure

```
packages/arag_app/arag_app/
├── polarity.py          # (수정) 검수 대기열 · κ 계산 함수 추가
├── calibrate.py         # (수정) --group-by 로 그룹별 맞춤 · 지표
├── evalsets.py          # (신규) 평가셋 · 보정용 분할 검사, 문서군별 집계
└── cli.py               # (수정) eval polarity-review · eval split-check · jev-calib --group-by
eval/polarity/
├── README.md            # (수정) 새 필드 · 검수 절차
└── make_labels.py       # (수정) --merge 때 reviewer · verdict 보존
dataset/eval/
├── evalset_gov_v2.jsonl     # (신규, git 제외) 100+ 문항, group 필드
└── calibset_gov_v1.jsonl    # (신규, git 제외) 보정용 30+
config/config.toml       # (수정) [eval] evalset_gov_v2 · calibset_gov 경로, [calib] min_group_n = 30
tests/
├── test_polarity_review.py  # (신규)
├── test_calib_group.py      # (신규)
└── test_evalsets.py         # (신규)
report/평가셋확장_검수라벨_보고서_2026MMDD.md   # (신규, 2단계 끝)
```

## Phase 0 — Research (결정 · 근거 · 대안)

1. **검수 화면 = 터미널 대기열** — 근거: 라벨 원문이 git 밖 로컬 파일이고 연구원 1~2명 작업. 대안: 웹 화면(AR-006 콘솔 2단계에 붙일 수 있음, 지금은 과함), 스프레드시트(원문 외부 반출 위험).
2. **판정 즉시 추가 쓰기(append) + 마지막 판정 우선** — 근거: 중단해도 잃지 않음. 대안: 끝에 한 번 저장(중단 시 손실).
3. **κ = Cohen κ (두 검수자)** — 근거: AR-014 `eval agree` 가 이미 κ 를 씀(`compare.py`) → 같은 함수 재사용.
4. **그룹 키 = 결과 줄의 `set`** — 근거: 라벨 줄 · run 결과에 이미 `set`(v2/gov) 이 있음. 대안: 문서 폴더 기준(더 세밀하지만 지금 표본이 작음).
5. **최소 그룹 표본 30** — 근거: AR-012 에서 보정용 27개가 부족으로 판정된 기준과 맞춤.

## Phase 1 — Design

### data-model

라벨 줄(추가 필드만):
```json
{"id":"M0001", "...기존 필드...", "label":"contradict",
 "reviewer":"bong", "reviewed_at":"2026-12-19T10:02:11+09:00", "verdict":"contradict", "note":"숫자 다름"}
```
- `label` 은 병합 결과(최종). `verdict` 는 그 검수자의 판정. 두 사람이면 `labels_review_<reviewer>.jsonl` 에 따로 두고 `--merge` 때 합의 규칙(일치 → label, 불일치 → 비워 두고 재검수 대기열).

평가 문항(추가 필드): `group` (예: "인사규정", "보안규정", "계약 · 조달").

### CLI 계약

```bash
.venv/bin/python -m arag_app eval polarity-review --reviewer bong [--file eval/polarity/manual_candidates.jsonl] [--redo]
#   화면: 문장 · 근거(E번호별) · 키  s=supported c=contradict u=unsupported k=건너뜀 n=메모 q=끝
.venv/bin/python -m arag_app eval polarity-review --agree bong,kim     # κ · 불일치 목록
.venv/bin/python -m arag_app eval jev-calib --name RUN1,GOVRUN --group-by set [--fit]
.venv/bin/python -m arag_app eval split-check [--evalset dataset/eval/evalset_gov_v2.jsonl --calibset dataset/eval/calibset_gov_v1.jsonl]
```

### quickstart (검증 절차)

1. 가짜 후보 10건으로 `polarity-review` → 5건 판정 후 q → 다시 열어 6번째부터 나오는지.
2. `eval jev-calib --name ar008_v4` (옵션 없음) 결과를 기존 `eval/calib/ar008_v4` 와 비교 → 같음(SC-004).
3. `--group-by set --fit` → 그룹별 파일 · 표 생성, 작은 그룹 경고.
4. `split-check` 에 일부러 겹치는 문항 1개 → 겹침 1건 보고.

## Complexity Tracking

| 항목 | 왜 필요한가 | 더 단순한 대안을 안 쓴 이유 |
|---|---|---|
| 두 검수자 파일 분리 | κ 계산 · 합의 규칙 | 한 파일에 덮어쓰면 누가 무엇을 골랐는지 잃음 |

## 위험과 대책

- **검수자 시간 부족** → 1단계 도구는 혼자서도 쓰게 하고, κ 는 표본 50건만 두 번째 검수자에게.
- **gov 확장이 과적합 확인 목적(E1)을 해침** → 확장 문항은 기존 `evalset_gov_v1` 을 고치지 않고 v2 새 파일로.
- **보정표가 그룹마다 갈리면 운영 설정이 복잡** → 운영 적용은 이번 범위 밖, 보고서에 "그룹별 필요 여부"만 결론.
