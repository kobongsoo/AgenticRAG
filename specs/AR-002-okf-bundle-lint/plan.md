# Implementation Plan: AR-002 OKF 번들 점검기 — WikiBuilder validate 확장 + AgenticRAG 연동

- **Spec**: `specs/AR-002-okf-bundle-lint/spec.md` · **기준 커밋**: AgenticRAG `49b25c0` · OKF-WikiBuilder `03a7d9f`
- **WikiBuilder 쪽 상세 계획·작업**: `OKF-WikiBuilder/Plan/번들점검_확장_작업목록_20261216.md`

## Summary
검사 규칙은 번들을 만드는 OKF-WikiBuilder의 `validate`(Rust, `crates/okfb-core/src/validate.rs`)에 모은다. 새 규칙 4개·수정 제안·안정 id·오류장부 비교·경고 개수 제한 해제를 WikiBuilder 0.1.2로 추가한다. AgenticRAG는 `arag_okf/okfdll.py`의 기존 DLL 로더에 `okfb_validate` 호출을 붙이고, CLI `lint-okf`로 요약 표와 `--fail-on` 종료 코드만 맡는다. LLM·Jev는 쓰지 않는다.

## Technical Context
- **WikiBuilder**: Rust(okfb-core · okfb-cli · okfb-ffi), 기존 `load_bundle`·`link_target_of`·`text::nfc`·`ValidationReport` 재사용, 새 의존 없음(해시는 이미 쓰는 `sha2`)
- **AgenticRAG**: Python 3.11+, 기존 `arag_okf.okfdll`(DLL 로더, okfb_read_bundle·okfb_build 호출 방식), PyYAML 불필요(오류장부는 WikiBuilder가 씀)
- **Storage**: 번들 폴더 아래 `.okf-lint/errorbook.yaml`(번들 산출물과 분리, WikiBuilder가 읽고 씀)
- **Testing**: WikiBuilder `cargo test`(결함 시험 번들 픽스처) · AgenticRAG pytest `tests/test_okf_lint.py`(DLL 없으면 skip, tests/test_okf_dll.py 방식과 같게)
- **Performance Goals**: 개념 수천 개 기준 30초 이내(목표 수 초)
- **Constraints**: 번들 파일 수정 금지. DLL C ABI 호환 유지(기존 `okfb_validate(h, dir, &out)` 시그니처는 그대로, 새 기능은 옵션 JSON을 받는 `okfb_validate_ex` 추가)

## Constitution Check
- [x] 설정: AgenticRAG `[okf.lint]`(errorbook_dir, fail_on 코드 목록, all_warnings=true)
- [x] 블록 분리: 규칙은 WikiBuilder 하나에만, AgenticRAG는 얇은 연동 — 같은 규칙 이중 구현 없음
- [x] obs: CLI 실행을 `index_jobs`와 같은 방식으로 `okf_lint_jobs` 이벤트 1건 기록(선택)
- [x] 평가: 고친 번들로 `eval run --set v2`(세 갈래 설정 config.okf3.toml) 재측정

## Project Structure
```
# OKF-WikiBuilder
crates/okfb-core/src/validate.rs        # 규칙 4개, suggestion, issue_id, to_json 에 id·target·suggestion
crates/okfb-core/src/errorbook.rs       # (신규) 오류장부 읽기·비교·쓰기
crates/okfb-cli/src/main.rs             # okfb validate --errorbook <파일> --all
crates/okfb-ffi/src/lib.rs              # okfb_validate_ex(h, dir, options_json, &out)
include/okf_builder.h · okf_builder.def · bindings/python · bindings/rust  # 새 함수 선언·바인딩
tests/samples/lint_defects/ · lint_clean/  # 결함 5종 · 깨끗한 시험 번들
doc/연동설명서.md                         # 새 코드 표·옵션

# AgenticRAG
packages/arag_okf/arag_okf/okfdll.py    # validate_bundle(dir, errorbook, all) → dict (okfb_validate_ex)
packages/arag_app/arag_app/cli.py       # lint-okf 하위 명령, run_lint_okf()
config.toml                             # [okf.lint]
tests/test_okf_lint.py                  # (신규)
doc/OKF_번들점검_사용설명서_202612xx.md   # (신규) 사용법·코드 표(WikiBuilder 표 인용)
```

## Phase 0: Research
- **결정 1 (2차 검토)**: 검사 규칙은 WikiBuilder `validate`에 둔다. **근거**: 끊긴 링크·출처 없음은 이미 있고, 링크 해석·형식 프로필도 WikiBuilder가 가진다. 만드는 쪽이 검사해야 사용처(AgenticRAG·MoAI-S)마다 결과가 같다. **대안**: AgenticRAG 파이썬 lint.py → 같은 규칙 이중 구현·결과 갈림(기각).
- **결정 2**: 등급은 WikiBuilder 원칙(error = 스펙 적합성, warning = 고칠 것)을 그대로 둔다. 운영 차단은 AgenticRAG `--fail-on` 코드 목록으로 한다. **근거**: 끊긴 링크는 스펙상 적합하므로 error로 올리면 `okfb build`가 `OKFB_EINVALID`로 실패하게 되어 기존 연동이 깨진다.
- **결정 3**: 항목 id = sha256(code + 경로 + 대상) 앞 12자. 회차 비교에 안정적이다. 메시지 글은 id에 넣지 않는다(문구를 고쳐도 id 유지).
- **결정 4**: 고아 판정 = 들어오는 링크 수(개념 본문 링크 + 모든 index.md 목록 링크) 0. 루트 index·log·README는 대상 아님.
- **결정 5**: 수정 제안 = 대상 이름을 NFC·공백·구두점 제거로 정규화해 개념 경로·title과 비교, 같은 것이 하나뿐이면 제안. 그다음 편집 거리 ≤ 2인 후보가 하나뿐일 때만 제안.
- **결정 6**: DLL은 새 함수 `okfb_validate_ex`(옵션 JSON: errorbook 경로, all_warnings)로 확장하고 기존 `okfb_validate`는 그대로 둔다(ABI 호환).

## Phase 1: Design
- **CLI 계약 (AgenticRAG)**: `python -m arag_app lint-okf [--bundle PATH] [--fail-on error|warn|never|코드,코드] [--json]` → 표준출력에 코드별 개수·new/open/closed 표, 종료 코드 0(통과)/1(fail-on 걸림)/2(번들·DLL 없음)
- **CLI 계약 (WikiBuilder)**: `okfb validate <번들> [--json] [--errorbook <파일>] [--all]` → 적합 0, 부적합 3(기존과 같음)
- **errorbook.yaml 예시 (WikiBuilder가 씀)**
```yaml
bundle_root: dataset/_okf_bundle/company
okfb_version: 0.1.2
okf_version: "0.3"
bundle_lock_hash: 3f2a…
generated_at: 2026-12-17T09:10:00+09:00
summary: {new: 1, open: 3, closed: 2, by_code: {broken_link: 2, orphan_concept: 1, duplicate_title: 1}}
issues:
  - issue_id: a1b2c3d4e5f6
    code: broken_link
    severity: warning
    path: reg/travel-expense.md
    target: "출장비규정"
    message: "링크 대상 없음: 출장비규정"
    suggestion: "reg/출장비-규정.md"
    first_seen: 2026-12-16
    last_seen: 2026-12-17
    status: open
```
- **quickstart**: `build-okf --no-llm` → `lint-okf` → 오류 확인 → 원본·규칙 수정 → 다시 `build-okf` → `lint-okf`로 closed 확인

## Complexity Tracking
해당 없음(WikiBuilder 모듈 하나 추가, AgenticRAG는 함수·명령 하나).

## 위험과 대책
- 두 저장소 일정 의존(DLL 0.1.2 배포 전에는 AgenticRAG가 새 규칙을 못 씀) → AgenticRAG `lint-okf`는 옛 DLL이면 `okfb_validate`로 기존 규칙만 보여 주도록 대체 경로를 둔다. WikiBuilder 일정은 M5 앞에 끼워 넣을지 결정 필요.
- 고아 판정 오탐(의도적으로 목차에만 있는 개념) → index.md 링크를 들어오는 링크로 치고, warning이라 기본 fail 대상에서 제외.
- 새 경고가 기존 build 결과 JSON의 `warning_count`를 늘림 → 연동설명서에 0.1.2 변경 사항으로 공지(적합 판정 conformant는 변하지 않음).
