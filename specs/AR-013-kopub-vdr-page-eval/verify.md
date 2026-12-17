# AR-013 검증 기록 (2026-12-17)

- 구현: `packages/arag_app/arag_app/kopub.py`(신규), `evaluate.py` · `cli.py` 의 `[bong][2026-12-17] AR-013` 블록, `config/config.toml`(미추적) `[eval]` 2줄 · `[eval.kopub]` · `[index.acl]` 1줄
- 시험: `tests/test_kopub_eval.py` 29 통과, 전체 `pytest` 423 통과
- 원본: HF `SamsungSDS-Research/SDS-KoPub-VDR-Benchmark` (CC BY-SA 4.0) → `/Volumes/데이터/dataset/KoPub_VDR/_raw` (20GB). 공개본에 PDF 가 없어 쪽 글을 글자 층 PDF 로 다시 써서 색인
- 보고서: `report/KoPubVDR_페이지검색_평가보고서_20261217.md`, 설명서: `report/KoPubVDR_페이지검색_사용설명서_20261217.md`

## T012 스모크 (20문서 · 30문항, `agentic_rag_kopub_smoke`)

- 변환 1.8초 · 색인 55.4초(청크 3,038) · `eval search` 3방식 OK — 운영 방식 p@1/3/5 0.533 / 0.700 / 0.733
- 손 대조: kopub-0047(text형) 1위 청크 = 정답 문서 17쪽, 문장 "전작권 전환 관련 구체적 일정이 아예 합의조차…" 가 원본 17쪽 글에 있고 16쪽엔 없음 → 적중 판정 맞음
- 운영 DB 거부: `eval search --set kopub` (DB 기본값 sdp07) → `[error][eval search] …` 종료 코드 2

## T013 전체 (SC-001 · SC-002)

- 변환: 문서 361 · 쪽 40,781 · 문항 600 · 누락 0 (쪽 글 text 38,764 · ocr 836 · 빈 쪽 1,181)
- 색인 `agentic_rag_kopub`: 361 성공 · 실패 0 · 청크 93,182 · 30.4분
- SC-001: 600/600 문항 산출 (색인 실패 문항 0)
- SC-002: `kopub_base` · `kopub_base_r2` 세 방식 `page_recall@k` · `page_unit_recall@k`(전체 · 유형별) 차이 0, MRR 같음, top-10 목록 1,797/1,800 같음

| 운영 방식 hybrid_1_1+rerank | @1 | @3 | @5 | 시각형 @3 |
|---|---:|---:|---:|---:|
| 청크 기준 page_recall | 0.528 | 0.723 | 0.788 | 0.640 |
| 쪽 단위 page_unit_recall | 0.412 | 0.697 | 0.782 | 0.584 |

## T014 회귀 (SC-003)

v2 `eval search --variants hybrid_1_1+rerank` (운영 DB): 12-16 `ar009_sc005_final` 과 `ar013_sc003_v2` 의 doc_hit@10 1.0 · doc_recall@10 1.0 · MRR 0.98611 · evidence@10 0.95 · distractors@10 0.7556 · 유형별 doc_recall 모두 같음, 키 목록 같음.

## T018 진단 (청크 기준 @3, 운영 방식)

놓침 166 (visual 58 · cross 87 · text 21). 시각형: 색인 실패 0% · 정답 쪽 청크 없음 3% · 순위 밖 97% · 후보 30 안 60% · 답 수치 절반↑ 쪽 글에 없음 40%(40문항 중).
추가 실험: OCR 글 우선 색인(`agentic_rag_kopub_ocr`, 청크 117,866 · 33.6분) → 운영 방식 R@3 0.723 → 0.802 (+0.078 [+0.045, +0.113]), 시각형 0.640 → 0.789 (+0.149 [+0.068, +0.224]) — AR-014 부트스트랩 "채택 가능".

## T019 · T020 판단 (SC-004)

- 청크 기준(명세 정의): 시각형 R@3 0.640 (0.67 대비 −0.030) · 추출 실패 3% → **보류**
- 쪽 단위(논문 단위): 0.584 (−0.086) → 첫 기준에 걸려 **진행**
- 두 지표가 갈려 사용자 결정 필요. 측정상 원인은 표 · 그림 숫자 글 추출 — 2단계 전에 파서 OCR · VLM 글 추출 시험을 제안
- AR-013b 메모 3줄: 보고서 8장

## 정리

- DB `agentic_rag_kopub` · `_ocr` · `_smoke` 삭제(명세에 보관 지시 없음). 운영 DB `agentic_rag_sdp07` 손대지 않음(청크 2,567 그대로)
- reportlab 4.5.1 을 .venv 에 설치 (pyproject 에는 넣지 않음 — 평가 전용 선택 의존성)
