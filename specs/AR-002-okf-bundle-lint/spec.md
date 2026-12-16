# Feature Specification: OKF 번들 점검기(오류장부 1단계) — WikiBuilder validate 확장 + AgenticRAG 연동

- **Feature ID**: AR-002 · **폴더**: `specs/AR-002-okf-bundle-lint/`
- **작성일**: 2026-12-16 · **상태**: 구현 끝 · master 반영 (2026-12-16)
- **기준 커밋**: AgenticRAG `49b25c0` · OKF-WikiBuilder `03a7d9f`(0.1.1)
- **입력**: 백로그 AR-002 "OKF 컴파일 오류장부(Error Book) 자가개선"(근거: Tencent LLM-Wiki의 Error Book, RAGFlow 지식 컴파일 로그, 자체 OKF 혼합색인 보고서 12-10)
- **검토 반영(1차)**: OKF는 아직 기본 꺼짐이다(세 갈래 검색 0.844, 기준 0.842). 이번 범위는 **결정적 점검 + 오류장부 기록**까지로 줄였다. 사실 지지 검증(Jev)·모순 검사·컴파일 규칙 자동 주입은 OKF 운영 채택 뒤 2단계로 미룬다.
- **검토 반영(2차, 2026-12-16)**: 번들을 만드는 OKF-WikiBuilder에 **이미 번들 검사기 `okfb validate`(core `validate.rs`, CLI `okfb validate`, DLL `okfb_validate`)가 있고**, AR-002 규칙 가운데 끊긴 링크(`broken_link`·`index_broken_link`)와 출처 없음(`no_sources`·`source_no_resource`)을 이미 검사한다. AgenticRAG에 파이썬으로 따로 만들면 같은 검사가 두 곳에 생겨 결과가 갈린다. 그래서 **검사 규칙·수정 제안·오류장부는 WikiBuilder `validate`를 확장**하고(작업 목록: `OKF-WikiBuilder/Plan/번들점검_확장_작업목록_20261216.md`), **AgenticRAG는 DLL을 부르는 얇은 `lint-okf` 명령**만 둔다. 작업량은 WikiBuilder 약 1.5MD + AgenticRAG 약 0.5MD.

## 역할 나눔

| 위치 | 맡는 일 |
|---|---|
| **OKF-WikiBuilder** (`okfb-core` validate · CLI · DLL) | 규칙 4개 추가(orphan_concept · duplicate_title · empty_body · status_trust_mismatch), 끊긴 링크 수정 제안, 항목별 안정 id, 오류장부 쓰기·회차 비교(`--errorbook`), 경고 개수 제한 없이 전부 돌려주기 옵션 |
| **AgenticRAG** (`arag_okf` · `arag_app` CLI) | `lint-okf` 명령: DLL `okfb_validate` 호출 → 요약 표 출력 → `--fail-on` 종료 코드. AgenticRAG에만 필요한 규칙이 생기면 여기에만 둔다(현재 없음) |

등급 원칙은 WikiBuilder를 따른다: **error = OKF 스펙 적합성 위반**, **warning = 적합하지만 고칠 것**. 끊긴 링크·출처 없음은 WikiBuilder에서 warning 이다. 운영에서 막을지는 AgenticRAG `--fail-on`이 **코드 목록**으로 정한다(등급을 바꾸지 않음).

## User Scenarios & Testing

### User Story 1 — 번들을 만든 뒤 구조 오류를 자동으로 찾기 (Priority: P1)
개발자가 `build-okf` 뒤에 `lint-okf`를 돌리면 끊긴 링크, 고아 개념, 출처 없는 개념, 제목 중복, 빈 본문을 한 번에 찾아 오류장부 파일로 받는다. 검사 자체는 WikiBuilder `validate`가 하고, AgenticRAG는 결과를 보여 주고 종료 코드를 정한다.

**Why this priority**: 끊긴 링크와 출처 없는 개념은 okf_nav 탐색과 세 갈래 검색 품질을 직접 떨어뜨리지만 지금은 눈으로만 찾는다. 기존 `okfb validate` 경고는 build 결과 JSON에 묻혀 있고 200개에서 잘린다.

**Independent Test**: WikiBuilder 시험 번들에 일부러 끊긴 링크 1개·출처 없는 개념 1개·빈 본문 1개·제목 중복 1쌍·고아 1개를 넣고 `okfb validate`와 `lint-okf`를 각각 돌리면 다섯 건이 같은 코드로 나온다.

**Acceptance Scenarios**:
1. **Given** 번들의 개념 A 본문이 존재하지 않는 개념으로 링크하고, **When** `lint-okf`를 실행하면, **Then** 결과에 `broken_link` 1건(개념 경로, 링크 원문, 항목 id)이 있다(WikiBuilder 기존 규칙 재사용).
2. **Given** 오류·경고가 없는 번들이고, **When** 점검하면, **Then** 종료 코드 0, 오류장부 issues는 빈 목록이다.
3. **Given** `--fail-on broken_link,no_sources,empty_body`와 해당 코드가 1건 이상이면, **When** 점검하면, **Then** 종료 코드 1로 끝나 배치에서 막을 수 있다.
4. **Given** `--fail-on error`이면, **When** 적합성 error(앞머리 깨짐 등)가 있으면, **Then** 종료 코드 1. warning만 있으면 0.
5. **Given** 경고가 200개를 넘는 번들, **When** 점검하면, **Then** 오류장부에는 전부 기록된다(표준출력 요약은 코드별 개수).

### User Story 2 — 오류장부를 회차마다 비교 (Priority: P2)
같은 번들을 다시 만든 뒤 점검하면, 지난 회차 대비 새로 생긴 오류·고쳐진 오류·남은 오류가 구분된다. 비교는 WikiBuilder `okfb validate --errorbook`이 하고, DLL 결과 JSON에도 같은 요약이 실린다.

**Why this priority**: 규칙·프롬프트를 바꿨을 때 품질이 나아졌는지 숫자로 본다.

**Acceptance Scenarios**:
1. **Given** 지난 오류장부에 오류 3건, 이번 회차에 그중 2건이 사라지고 1건이 새로 생기면, **When** 점검하면, **Then** 요약에 closed 2, open 1, new 1이 나온다.
2. **Given** 같은 결함이 두 회차 연속 남으면, **When** 점검하면, **Then** 항목 id가 같고 `first_seen`은 처음 날짜를 유지한다.

### User Story 3 — 결정적 오류 자동 수정 제안 (Priority: P3)
끊긴 링크의 대상과 이름이 비슷한 개념이 하나뿐이면 수정 제안을 결과에 함께 적는다(파일은 고치지 않음). WikiBuilder가 만든다.

**Acceptance Scenarios**:
1. **Given** 링크 대상 "출장비규정"이 없고 "출장비 규정" 개념이 있으면, **When** 점검하면, **Then** 해당 항목에 `suggestion`이 붙는다.
2. **Given** 비슷한 후보가 둘 이상이면, **Then** 제안하지 않는다.

### Edge Cases
- 번들 외부 링크(http/https)는 점검하지 않는다(WikiBuilder 기존 동작).
- NFC/NFD 정규화 차이로 생긴 가짜 끊김은 WikiBuilder `text::nfc`로 맞춘 뒤 판정한다(기존 동작, 이름 자체가 NFD면 `name_not_nfc` 경고).
- 번들 경로가 없거나 DLL이 없으면 `lint-okf`는 명확한 오류 메시지로 끝난다(종료 코드 2).
- DLL이 새 규칙을 모르는 옛 판(0.1.1 이하)이면 `lint-okf`는 기존 규칙 결과만 보여 주고 "DLL 0.1.2 이상 필요" 안내를 붙인다(종료 코드는 그대로 계산).
- 고아 판정에서 루트·하위 `index.md` 목록 링크도 들어오는 링크로 친다. 의도적으로 목차에만 있는 개념은 고아가 아니다.

## Requirements

### Functional Requirements — OKF-WikiBuilder (상세: WikiBuilder 작업 목록)
- **FR-W01**: `validate`는 새 warning 코드 `orphan_concept`(들어오는 링크 0이고 어느 index.md에도 없음), `duplicate_title`(NFC·공백 정규화한 title이 같은 개념 둘 이상), `empty_body`(본문에서 앞머리·제목·공백을 빼면 비어 있음), `status_trust_mismatch`(status가 stable인데 verified 기록이 없음)를 검사해야 한다. 단 형식 프로필의 `status_default`가 stable이라 LLM이 만든 개념 대부분이 걸릴 수 있으므로 `status_trust_mismatch`는 **기본 꺼짐**이고, 회사 번들 실측 뒤 기본값·판정을 다시 정한다.
- **FR-W02**: `validate`는 `broken_link`·`index_broken_link`에 대해 유일한 유사 후보가 있으면 `suggestion`(대상 개념 경로)을 붙여야 한다.
- **FR-W03**: 모든 항목에 안정 id = sha256(code + 경로 + 대상) 앞 12자를 붙여야 한다.
- **FR-W04**: CLI `okfb validate --errorbook <파일>`과 DLL 옵션은 지난 오류장부를 읽어 new/open/closed와 first_seen·last_seen을 계산하고 새 오류장부를 써야 한다. 번들 파일은 절대 고치지 않는다.
- **FR-W05**: DLL `okfb_validate`는 옵션으로 경고 개수 제한을 풀 수 있어야 한다(기본은 지금처럼 200, 호환 유지).

### Functional Requirements — AgenticRAG
- **FR-001**: `lint-okf`는 DLL `okfb_validate`(arag_okf의 기존 DLL 로더 재사용)로 번들을 검사해야 한다. 파이썬으로 규칙을 다시 구현하지 않는다.
- **FR-002**: `lint-okf`는 표준출력에 코드별 개수·new/open/closed 요약 표를, `--json`이면 DLL 결과 JSON을 그대로 내야 한다.
- **FR-003**: `lint-okf`는 오류장부를 `[okf.lint].errorbook_dir`(기본 `<번들>/.okf-lint/errorbook.yaml`)에 쓰도록 DLL에 경로를 넘겨야 한다.
- **FR-004**: `--fail-on`은 `error|warn|never` 또는 **코드 목록**(쉼표 구분)을 받아 종료 코드를 정해야 한다. 기본은 `[okf.lint].fail_on = ["frontmatter","broken_link","no_sources","empty_body"]`(적합성 error 포함).
- **FR-005**: 시스템은 번들 파일을 절대 고치지 않아야 한다(수정 제안만).

### Key Entities
- **LintIssue**(WikiBuilder 결과 JSON의 항목): issue_id, code, severity(error|warning), path, message, target?, suggestion?, first_seen, last_seen, status(new|open|closed)
- **ErrorBook**(WikiBuilder가 쓰는 YAML): bundle_root, okfb_version, okf_version, bundle_lock_hash(okf.lock.json), generated_at, summary{new, open, closed, by_code}, issues[]

### Success Criteria
- **SC-001**: 현재 회사 번들(`dataset/_okf_bundle/company`) 전체 점검이 30초 안에 끝난다(Rust 검사, 목표 수 초).
- **SC-002**: 시험 번들에 넣은 결함 5종을 100% 찾고, 결함 없는 시험 번들에서 오탐 0건이다.
- **SC-003**: 점검 결과로 고친 뒤 세 갈래 검색 평가(v2)가 기준 이상을 유지한다.
- **SC-004**: 같은 번들에 대해 `okfb validate`(CLI)와 `lint-okf`(DLL 경유)의 항목 id·코드 목록이 100% 같다.

## Assumptions
- 개념의 원문 출처는 OKF `sources` 필드(WikiBuilder `no_sources` 규칙이 보는 곳)와 앞머리 확장(`x-arag-src.path`)에 있다. 출처 판정 기준은 WikiBuilder 규칙 하나로 통일한다.
- WikiBuilder 확장은 DLL 0.1.2로 배포하고, AgenticRAG는 그 DLL을 받아 쓴다.
- 2단계(사실 지지·모순)는 OKF 운영 채택이 결정되면 새 스펙으로 연다. 그때도 결정적 규칙은 WikiBuilder, LLM 검사는 별도 단계로 나눈다.
