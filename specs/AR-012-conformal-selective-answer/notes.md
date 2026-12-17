# AR-012 작업 메모 (2026-12-17, US1)

## T001 기준 표본 — `eval/calib/ar008_v4/samples.jsonl` J9
| 분할 | 질문(set,item_id) | 답(run×질문) | J9 문장 | 라벨 문장 | 라벨 None | 라벨 0 |
|---|---:|---:|---:|---:|---:|---:|
| calib | 27 | 81 | 234 | 192 | 42 | 45 |
| check | 63 | 189 | 577 | 463 | 114 | 144 |
| gov | 33 | 99 | 260 | 213 | 47 | 91 |
- run 6개: v2 `scout08bq4_r2_v2a/b/c`, gov `scout08bq4_r2_gov/_gov_b/_gov_c` — 같은 질문 3회 반복.

## 계획과 다른 점 (구현 결정)
1. 교환가능 단위 기본 = 질문(set, item_id). 계획(T004)의 (run, item_id, round)는 반복 run 을 독립으로 세어 n 이 3배로 부풀고 구간이 좁아짐 → `--conformal-unit run` 으로 남김.
   - 그 결과 기본 최소 30문항에서 ar008_v4 는 모든 α 생략(보정용 질문 27). 탐색값은 `--min-items 20`.
2. 계산은 새 모듈 `arag_app/conformal.py` 에 두고 `calibrate.py`(AR-008, 커밋됨)는 안 건드림. `run_jev_calib` 인자 추가 대신 CLI 가 run_jev_calib 뒤에 `run_conformal` 을 부름(T009 변형).
3. 부트스트랩 `--rounds` · `--seed` 는 AR-014 compare 옵션을 같이 씀.
4. 문장 참고 문턱은 단조화 없이(합친 미지지 비율 ≤ α 인 가장 작은 τ) — 단조화하면 맨 위 미지지 문장 하나로 늘 비어 버림.
