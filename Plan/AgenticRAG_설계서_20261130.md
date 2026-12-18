# AgenticRAG 설계서 — Analyze → Summarize → Aggregate → Reason → Generate (Adaptive Agentic RAG)

- 작성일: 2026-11-30 (2026-12-10 3장에 OKF · 온톨로지 선택 구성요소 추가, 같은 날 OKF 번들 만들기 · 읽기를 OKF-WikiBuilder DLL 로 교체 — 3.3)
- 참조 구조: "A Step-by-Step Guide for Developing Your Personal Agentic System" (Medium, Data Science Collective)의 워크플로 변경
  `Retrieve → Generate` ⇒ `Retrieve → Analyze → Summarize → Aggregate → Reason → Generate`
  (해설: `/Volumes/데이터/워크플로 단계 설명.html` — ChatGPT 공유 대화 사본)
- 앞선 설계: `DecideRAG/plan/DecideRAG_설계서_20261126.md` (BM25+벡터+리랭크+decide 판단). 측정값과 운영 경험을 이어받는다.
- 정해진 구성 (사용자 지정):

| 역할 | 구성 |
|---|---|
| 문서 파서 | **struct-docparse-ocr-rust** (`struct_docparse` DLL · C ABI 1) |
| 판단(decision) 모델 | **Jev-Style 2B v4**, 4비트 양자화 (GGUF Q4_K_M, 1.22GB) |
| 생성 모델 | **mlx-community/Qwen3.8-27B-MTP-4bit** (MLX, MTP 추측 디코딩) — 실제 서빙은 본 모델 `Qwen3.8-27B-4bit` + MTP 보조 모델(4.5.1) |
| 벡터 DB | **MongoDB** (Vector Search + 전문 검색) |

이 문서에서 **[측정]** 은 앞선 프로젝트(Decide 벤치, DecideRAG)에서 잰 값, **[제안]** 은 아직 구현·측정하지 않은 설계, **[확인 필요]** 는 구현 전에 사실 확인이 필요한 항목이다.

---

## 1. 목표와 범위

### 1.1 목표
1. 회사 문서(docx · pptx · xlsx · hwp · hwpx · doc · pdf · html · md · 그림)에 질문하면 **근거(문서 · 쪽 · 절)를 붙여** 답한다.
2. 검색 결과를 곧바로 답변에 넣지 않는다. **분석(Analyze) → 요약(Summarize) → 통합(Aggregate) → 추론(Reason) → 생성(Generate)** 단계를 거쳐 정보의 질을 높인다.
3. 모든 단계를 매번 돌리지 않는다. 질문의 난이도와 검색 결과의 양에 따라 **단계를 고르고 묶는 Adaptive 구조**로 만든다. 판단은 작은 판단 모델(Jev)이 맡고, 생성 모델(Qwen)은 꼭 필요한 곳에서만 부른다.
4. 근거가 부족하면 다시 검색한다(Reason → Retrieve 되돌이). 문서에 없는 내용은 지어내지 않고 "찾을 수 없습니다"로 답한다.
5. 서로 어긋나는 근거(예: 공유 기간 30일 ↔ 7일)는 하나로 뭉개지 않고 **둘 다 보존해 조건과 함께** 답한다.
6. 멀티턴 대화와 사용자·부서별 문서 권한(ACL)을 지원한다.

### 1.2 범위 밖 (이번 판)
- 웹 UI (HTTP API · CLI 만 만든다)
- 외부 웹 검색 도구, 코드 실행 샌드박스(계산 도구는 13장 열린 질문)
- 모델 미세조정(Jev · Qwen 모두 그대로 쓴다)

---

## 2. 참조 구조 해설 — 왜 5단계인가

### 2.1 기존 RAG(Retrieve → Generate)의 문제
| 문제 | 예 |
|---|---|
| 불필요한 정보가 섞인다 | "외부 공유 보안" 질문에 "서버 백업 운영" 문서가 함께 들어감 |
| 문서 사이 중복 | 같은 조항이 개정 전·후 문서, 사본에 반복 |
| 서로 어긋나는 내용 | 문서 A는 공유 30일, 문서 B는 보안 정책상 7일 |
| 무엇이 중요한지 LLM이 못 가림 | 긴 문서 10개(문서당 5,000~10,000자)를 통째로 넣으면 핵심이 묻힘 |
| 여러 문서를 조합해야 하는 질문 | "협력업체에 중요 문서를 줄 때 어떤 설정이 좋은가?" — 기능 나열이 아니라 상황 판단이 필요 |

### 2.2 단계별 역할
| 단계 | 하는 일 | 대상 | 이 설계의 담당 |
|---|---|---|---|
| Retrieve | 관련 청크 검색 | 질의 | MongoDB 혼합 검색 (LLM 없음) |
| **Analyze** | 검색 결과가 질문에 맞는지, 정보 가치, 버릴 것, 추가 검색 필요 여부 판정 | 청크·절 하나하나 | **Jev** (확률 판정) |
| **Summarize** | 각 문서(절)에서 질문에 필요한 핵심만 뽑아 압축. **출처·숫자·조건 보존** | 문서(절) 하나하나 | **Qwen3.5-4B** (A30, 조건부, 4.6) |
| **Aggregate** | 문서별 요약을 주제·논점별로 통합, 문서 간 중복 제거, **상충 정보 보존** | 여러 요약 | 규칙(해시) + **Jev**(상충 판정) + **Qwen3.5-4B**(주제 묶기만, 조건부) |
| **Reason** | 통합 정보로 답변 가능 여부·부족한 정보·답변 방향 판단, 필요 시 재검색 지시 | 통합 노트 | **Jev**(충분성) + **Qwen thinking**(복잡한 질문만) |
| Generate | 최종 답변 + 근거 | 추론 결과 + 근거 | **Qwen** |

### 2.3 이 설계의 핵심 원칙
1. **Analyze는 검색 점수와 다르다.** BM25·벡터 점수는 단어·의미 유사도일 뿐이다. Analyze는 "이 조각에 답이 들어 있는가"를 판단 모델이 내용과 의도로 판정한다. DecideRAG [측정]: decide 재정렬·충분성 판단을 더하면 "답이 있는데 거절" 6.7% → 0.0%.
2. **Summarize와 Aggregate를 분리한다.** 문서마다 핵심이 다르고, 한꺼번에 넣으면 특정 문서의 핵심이 묻힌다. 문서별로 먼저 뽑고, 그다음 합친다.
3. **요약은 정보를 잃을 수 있다.** 숫자·날짜·예외 조건·적용 범위는 요약에서 빠지기 쉽다. 그래서 요약 노트는 **원문 청크 번호·쪽·절 경로를 반드시 달고**, 숫자·조건은 원문 그대로 옮기게 한다. Generate는 요약만이 아니라 **원문 근거도 함께** 본다(6.6).
4. **Adaptive.** 짧고 단순한 질문은 `Retrieve → Analyze → Generate` 로 끝낸다. 요약·통합·추론은 문서가 길거나 많거나, 여러 문서를 조합하거나, 계산·조건 판단이 필요할 때만 켠다. 어느 경로로 갈지는 Jev가 정한다(5장).

---

## 3. 전체 구조

> [bong][2026-12-10] 처음 판(11-30) 뒤에 **온톨로지 그래프**(12-02)와 **OKF 번들**(12-09)이 붙었다. 둘 다 **선택 구성요소**이고 기본 설정에서는 쓰지 않는다 — 기본 흐름(아래 실선)은 처음 판과 같다.
> 흐름도에서 **글이 붙은 점선**과 그 끝의 상자(OKF 번들 · kg · GraphExpand · okf_nav)가 선택 구성요소다. 무엇을 켜면 어디가 바뀌는지는 3.2 에 있다. OKF 번들은 Rust DLL(`OKF-WikiBuilder`) 하나로 **만들고(okfb_build) 읽는다(okfb_read_bundle)** — 3.3. 질문 하나가 OKF 로 지나가는 흐름은 `report/질문흐름도_예시_20261201.md` 6장(코드 기준 흐름, 실측 값은 LLM 연결 뒤 `tools/trace/trace_nav.py` 로 채움).

```mermaid
flowchart TD
    subgraph 색인["색인 (오프라인)"]
        F[문서 폴더 / 업로드] --> P[1. 파싱 + 청킹<br>struct_docparse sdp_parse chunk]
        P --> H{hash 로<br>임베딩 캐시 확인}
        H -->|새 청크| E[2. 임베딩<br>BGE-m3-ko 1024차원]
        H -->|있음| M
        E --> M[(MongoDB<br>documents · sections · chunks<br>Vector Search + Search 인덱스)]
        P --> DS[문서 요약 카드<br>제목·헤딩·절 목록]
        DS --> M
        F -.->|"build-okf (OKF-WikiBuilder DLL okfb_build)<br>sdp 파싱 → LLM 계획 · 요약 → 인용 검사<br>(LLM 없으면 규칙 — 원문 구조만)"| OB[(OKF 번들<br>규정 · 조항 · 지원 제도 · 용어 …<br>.md + 링크)]
        OB -.->|"index-okf<br>DLL okfb_read_bundle 로 읽기"| ST[펼친 개념 .md<br>dataset/_okf_stage<br>doc_id = k_번들:개념 id]
        ST -.->|"같은 증분 색인기 (OkfIndexer)"| P
        F -.->|"onto build<br>LLM 추출 → 엔티티 · 관계"| KG[(MongoDB<br>kg_entities · kg_relations)]
    end

    subgraph 질의["질의 (온라인)"]
        Q[질문 + 이전 대화 + 사용자 ACL] --> A0[0. Analyze-Query<br>Jev: 검색 필요? 질문 유형?]
        A0 -->|잡담/검색 불필요| GD[바로 답변]
        A0 --> R[1. Retrieve<br>$vectorSearch + $search → $rankFusion<br>→ 리랭커 top 10]
        R --> AN[2. Analyze<br>Jev: 청크별 관련성<br>→ 버리기 / 남기기]
        AN --> EX[부모 절로 넓히기<br>section_id]
        EX --> RT{Jev: 경로 선택<br>simple / complex}
        EX -.->|"graph.enabled (기본 끔)"| GX[GraphExpand<br>입구 엔티티 → 구조화 사실<br>+ 출처 청크 근거 추가]
        GX -.-> RT
        Q -.->|"okf_nav (평가 전용, 검색 없음)"| NV[목차 보고 파일 고르기<br>→ 링크 따라 더 열기 ≤ 3왕복<br>Qwen 만 사용]
        NV -.-> G
        RT -->|simple| G[6. Generate<br>Qwen]
        RT -->|complex| S[3. Summarize<br>Qwen: 절별 근거 노트<br>병렬]
        S --> AG[4. Aggregate<br>body_hash 중복 제거<br>Jev: 상충 판정<br>Qwen: 주제별 통합]
        AG --> RS[5. Reason<br>Jev: 충분성<br>Qwen thinking: 판단·계획]
        RS -->|부족 · 라운드 < 3| PL[재검색 계획<br>부족한 항목 → 하위 질의]
        PL --> R
        RS -->|충분 or 상한| G
        G --> V[7. Verify<br>Jev: 문장별 근거 지지]
        V -->|지지 안 됨| G2[1회 재생성 / 문장 삭제]
        V --> OUT[답변 + 근거 + trace]
        G2 --> OUT
    end
    M -.-> R
    KG -.-> GX
    OB -.->|"DLL okfb_read_bundle"| NV
```

### 3.1 배치

| 구성요소 | 실행 위치 | 비고 |
|---|---|---|
| API 서버 · 에이전트 루프 (Python 3.11+, FastAPI) | Mac (Apple Silicon) | 단일 프로세스, asyncio |
| struct_docparse | 색인 워커 | macOS용 `libstruct_docparse.dylib` 릴리스 빌드 필요 (4.1) |
| 임베딩 · 리랭커 | A30 서버 vLLM (DecideRAG와 같은 컨테이너) 또는 Mac | 13장 열린 질문 |
| Jev-Style 2B v4 Q4_K_M | **A30 서버 도커 (`agentic-jev:cu124`)** — 2026-11-30 결정 | `jev-score-v2` 를 감싼 HTTP 서버 (4.4.2) |
| Qwen3.8-27B-MTP-4bit | Mac (MLX 서버, OpenAI 호환) | 4.5 — Reason · Generate · 질의 재작성 |
| Qwen3.5-4B W4A16 (4비트) | A30 서버 vLLM 도커 (`decide-vllm:0.32b`) | 4.6 — Summarize · Aggregate (2026-11-30 검토 반영) |
| MongoDB 8.x + mongot | Mac 개발 / Linux 운영 | 4.3 |
| [bong][2026-12-10] OKF 빌더 · 읽기 (`okf_builder` DLL, Rust — `libokf_builder.dylib` · `.so` · `okf_builder.dll`) | AgenticRAG 프로세스 안 (ctypes, Mac · Linux · Windows) | 별도 저장소 `OKF-WikiBuilder` 0.1.1+. `build-okf` · `index-okf` · `eval nav` 가 부름 (3.3). 계획 · 요약 LLM 은 Mac qwen4(8085), 없으면 규칙 |
| [bong][2026-12-10] 온톨로지 추출 (`onto build`) | 색인 워커 (오프라인) | 27B 또는 4B 로 엔티티 · 관계 추출 → MongoDB `kg_*` |

### 3.2 선택 구성요소 — OKF 번들 · 온톨로지 그래프 [bong][2026-12-10]

**둘 다 기본 흐름을 바꾸지 않는 덧붙임**이다. 처음 판의 5단계(Analyze → Summarize → Aggregate → Reason → Generate)는 그대로이고, 아래는 **근거를 어디서 가져오느냐**만 바꾼다.

| 구성요소 | 붙는 자리 | 켜는 법 | 상태 (2026-12-10) | v2 AC (기준 q4p2 0.833) | 자세한 문서 |
|---|---|---|---|---|---|
| **OKF 색인 — okf** | 색인. 원본 파일 대신 번들 개념(조항 · 지원 제도 · 용어 …)을 청크로 | `build-okf` → `index-okf --mode okf` 로 따로 만든 DB 를 씀 (`index-okf --build` 로 한 번에) | 평가 끝, 운영 미적용 | **0.848** (2차) | `OKF/report/OKF_1차평가_보고서_20261209.md` |
| OKF 색인 — okf_hy | 색인. 원본 파일 청크 + LLM 정리 개념 | `index-okf --mode hybrid` | 평가 끝 | 0.825 | 같음 |
| **OKF 탐색 — okf_nav** | 질의. 검색 대신 목차 · 링크를 따라 파일을 엶 (Retrieve ~ Reason 을 건너뜀) | `eval nav` (아직 `ask` · API 없음) | 평가 전용 | 0.714 (옛 번들), Rust 번들 측정 중 | `OKF/plan/OKF_nav_설계서_20261209.md` |
| OKF 질의 기능 | 질의. 링크 확장 · 신뢰 가산 | `[okf] enabled` | **구현 안 됨** (자리만) | — | — |
| **온톨로지 그래프** | 질의. Analyze 뒤 · 경로 결정 앞에서 그래프 사실 + 출처 청크를 근거에 더함 | `[graph] enabled = true` + `onto build` 로 만든 `kg_*` | 보류 (기본 끔) | −0.001 (gate 켬), 온톨로지 26문항 +0.025, p90 +5초 | `Plan/AgenticRAG_온톨로지통합_설계서_20261201.md`, `doc/온톨로지_3단계_평가결정_20261202.md` |

- **OKF 번들은 두 가지로 쓴다.**
  - **색인(okf)**: 번들을 평범한 .md 로 펼쳐(`dataset/_okf_stage`) 기존 색인기에 넣는다. 질의 쪽 코드는 전혀 바뀌지 않는다. 청크가 "파일 중간 조각" 대신 "제목 붙은 조항 하나" 가 되어 검색이 깨끗해진다.
  - **탐색(okf_nav)**: 벡터 · BM25 · 리랭커 · Jev 를 쓰지 않는다. qwen4 가 목차(규정 · 지원 제도 · 절차 · 용어 …)를 보고 파일을 고르고, 연 파일의 링크를 따라 조항까지 연 뒤 같은 q2 프롬프트로 답한다. 검증(Verify) · 거절 재시도는 없다.
- **번들을 만드는 · 읽는 도구**: 처음에는 Python 패키지(`OKF/okf_gen` 로 만들고 `okf.model` 로 읽음), **12-10 부터 Rust DLL 하나(`OKF-WikiBuilder`)** 가 둘 다 한다. AgenticRAG 는 더 이상 `../OKF` 를 설치하지 않는다 (3.3).
  탐색기 · 색인기는 `x-arag-*` 확장 키를 읽으므로 `build-okf` 는 `host.extension_prefix = "x-arag-"` 를 기본으로 넣는다. 예전 Python 번들(`../OKF/bundles/company`)도 같은 OKF 0.3 이라 DLL 로 그대로 읽힌다.

### 3.3 OKF 연동 — OKF-WikiBuilder DLL [bong][2026-12-10]

OKF 번들을 **만들기(okfb_build)** 와 **읽기(okfb_read_bundle)** 를 모두 Rust DLL `okf_builder` 에 맡긴다. AgenticRAG 쪽은 ctypes 바인딩(`OKF-WikiBuilder/bindings/python/okf_builder`)을 부르는 얇은 층(`arag_okf/okfdll.py`)과, DLL 이 준 JSON 을 담는 객체(`arag_okf/model.py`)만 갖는다.

```mermaid
flowchart LR
    subgraph AR["AgenticRAG (Python)"]
        C1["build-okf<br>(arag_app/cli.py run_build_okf)"]
        C2["index-okf<br>(run_index_okf)"]
        C3["eval nav · trace_nav.py<br>(evaluate.make_navigator)"]
        OD["arag_okf/okfdll.py<br>configure_from_config · build_bundle · read_bundle"]
        MD["arag_okf/model.py<br>Bundle · Concept<br>(status · trust_tier · resolve_link)"]
        EX["arag_okf/export.py<br>export_bundle → dataset/_okf_stage"]
        NV["arag_okf/navigate.py<br>OkfNavigator (목차 · 링크 · 쪽)"]
        IX["arag_okf/indexer.py<br>OkfIndexer → MongoDB"]
    end
    subgraph DLL["OKF-WikiBuilder DLL (Rust, C ABI 1)"]
        B["okfb_build<br>sdp 파싱 → 구조 계획(LLM|규칙) → 구조 개념<br>→ 판 잇기 → 요약 개념(LLM+인용 검사)<br>→ 쓰기(증분) → OKF 검사"]
        RB["okfb_read_bundle<br>앞머리(내부 이름) · 본문 · 상태 · 신뢰 등급<br>· 본문 링크 → 번들 안 경로"]
    end
    SRC[(원본 문서<br>dataset/회사문서 …)] --> B
    B --> BUN[(OKF 번들<br>dataset/_okf_bundle/company<br>okf.lock.json · .okf-cache)]
    BUN --> RB
    C1 --> OD
    C2 -->|"--build 면 먼저"| C1
    C2 --> EX
    C3 --> NV
    OD -->|ctypes| B
    OD -->|ctypes| RB
    EX --> MD
    NV --> MD
    MD --> OD
    EX --> IX
    SDP["struct_docparse DLL<br>([parser].lib_path)"] -.-> B
    LLM["qwen4 (8085)<br>([llm])"] -.->|"없으면 규칙 (--no-llm)"| B
```

**무엇이 바뀌었나 (Python OKF → DLL)**

| 예전 (Python `okf` · `okf_gen`) | 지금 | 하는 곳 |
|---|---|---|
| `okf.model.load_bundle` · `Concept` · `Bundle.concept_at` | `arag_okf.model.load_bundle` → DLL `okfb_read_bundle` | DLL 이 파일 훑기 · 앞머리(YAML) · 판 이름 바꾸기 |
| `okf.io.resolve_bundle_path` (링크 경로 풀기) | `Concept.resolve_link` — DLL 이 읽을 때 본문 링크마다 푼 표(`links`) | DLL |
| `Concept.status()` · `trust_tier()` | DLL 결과의 `status` · `trust` (`verified[].by` 가 `human:` · `team:` 이면 human-reviewed, 다른 확인은 machine-confirmed) | DLL |
| `okf_gen` 번들 생성 (별도 저장소 명령) | `build-okf` → DLL `okfb_build` (증분 · LLM 캐시 · `okf.lock.json`) | DLL |
| `okf.io.nfc` · `write_text` · `okf_gen.parse_json_content` | `arag_okf.model` 안의 작은 글자 처리 함수 (DLL 을 부를 필요 없음) | Python |

**설정 (`config.toml`)**

```toml
[okf]
bundles = ["dataset/_okf_bundle/company"]   # build-okf 가 만들고 index-okf · eval nav 가 읽는 번들

[okf.dll]
binding_dir = "../OKF-WikiBuilder/bindings/python"   # 빈 값 = 이 기본값
lib_path = ""                  # 비우면 환경변수 OKFB_LIB → OKF-WikiBuilder/target/release

[okf.build]
sources = ["dataset/회사문서", "dataset/회사문서_새판"]
source_root = "dataset"        # x-arag-src.path = '회사문서/…' (src_prefixes · 평가 경로와 맞춤)
[okf.build.options]            # DLL 열기 옵션 그대로 — sdp.lib 은 [parser].lib_path, llm 은 [llm] 로 채움
kinds = "company-v1"
host = {extension_prefix = "x-arag-"}
llm = {label = "qwen4", required = false}
```

**실행**

```bash
cd OKF-WikiBuilder && cargo build --release -p okfb-ffi          # DLL (한 번)
cd AgenticRAG
.venv/bin/python -m arag_app build-okf --no-llm                   # LLM 없이 원문 구조만 (규정 · 조항 · 매뉴얼 · 절)
.venv/bin/python -m arag_app build-okf                            # qwen4 로 구조 계획 + 요약 개념 (지원 제도 · 용어 · 절차 · 역할)
.venv/bin/python -m arag_app --db agentic_rag_okf index-okf --mode okf [--build]
.venv/bin/python -m arag_app eval nav --set v2 --name okfnav_v2
```

- **LLM 이 없을 때**: `--no-llm` 이면 DLL 이 규칙 판정기로 구조만 만든다(요약 개념 없음 → `hybrid` 모드는 색인할 개념이 거의 없음). `llm.required = false` 라 LLM 서버가 안 닿아도 빌드는 규칙으로 물러서서 끝난다.
- **시험**: `tests/test_okf_dll.py` — OKF-WikiBuilder 의 시험 원본 + 가짜 파싱 캐시로 sdp · LLM 없이 빌드 → 읽기 → 펼치기 → 탐색(가짜 LLM)까지. DLL 이 없으면 건너뜀. `tests/test_okf_nav.py` 도 DLL 로 번들을 읽는다.
- **[bong][2026-12-16] 번들 점검 (AR-002)**: `build-okf` 뒤 `lint-okf` 로 번들을 점검한다. 규칙(끊긴 링크 · 고아 · 출처 없음 · 제목 중복 · 빈 본문 …) · 끊긴 링크 수정 제안 · 오류장부 회차 비교(new/open/closed)는 모두 **WikiBuilder 0.1.2 DLL `okfb_validate_ex`** 가 하고, AgenticRAG 는 `okfdll.validate_bundle` 로 불러 요약 표와 `--fail-on`(코드 목록 · error · warn · never) 종료 코드만 정한다 — 같은 규칙을 파이썬으로 두 번 만들지 않는다. 번들 파일은 고치지 않고 `<번들>/.okf-lint/errorbook.yaml` 만 쓴다. 설정 `[okf.lint]`, 사용법 `report/OKF_번들점검_사용설명서_20261216.md`.

```bash
.venv/bin/python -m arag_app build-okf --no-llm
.venv/bin/python -m arag_app lint-okf                   # 실패하면 종료 코드 1 → 원본 · 규칙 고치고 다시 build-okf → lint-okf 로 closed 확인
.venv/bin/python -m arag_app --db agentic_rag_okf index-okf --mode okf
```

- **온톨로지 그래프**: 규정 문서에서 엔티티(제도 · 대상 · 금액 · 기간 …)와 관계를 뽑아 MongoDB 에 둔다. 질문에서 입구 엔티티를 찾아 사실을 모으고, 그 출처 청크를 근거 번호(E)로 더한다. `gate` 가 켜져 있으면 규정 2개 이상 · 판 비교 · 상충 같은 신호가 있을 때만 붙인다.

---

## 4. 구성요소 설계

### 4.1 문서 파서 — struct-docparse-ocr-rust

**판:** `dist/v0.5.0` (Windows · Linux · macOS 배포본, GitHub 릴리스 v0.5.0) — 청킹(0.3.0~), 지문 `hash`·`body_hash`(0.3.1~), 청킹 다듬기 옵션(0.4.0~), **MD 청크(0.5.0~)** 를 쓴다. 최소 요구 판은 **0.5.0** (`blocks_version` 8 · `chunk_version` 2).

**연동:** Python ctypes 바인딩 `bindings/python/struct_docparse.py` 의 `DocParser`.

```python
SDP_OPEN = {
    "ocr":   {"enabled": True, "mode": "inline", "threads": 4, "max_pages": 300,
              "layout": True, "orient": True},
    "pdf":   {"tables": True, "infer_headings": True},
    "extra_text": True,
    "chunk": {"tokenizer": "/abs/models/bge-m3-ko/tokenizer.json",
              "unit": "tokens", "mode": "structured",
              "tokens": 256, "overlap": 32, "min_tokens": 16,
              "table_whole": 384, "hard_max": 1024,
              "prefix": True, "prefix_max_chars": 80,
              "heading_level_by_number": True, "demote_sentence_headings": True,
              "short": "merge", "sentence_endings": "ko",
              "format": "md"},           # 청크 text 를 마크다운으로 (0.5.0~, 아래 "청크 출력 형식")
    "log": {"level": "warn"},
}
with DocParser(LIB_PATH, SDP_OPEN) as p:
    assert p.abi_version() == 1 and "chunk=" in p.version()
    doc = p.parse(path, chunk=True)      # blocks + chunks (청크 text = MD, doc["chunking"]["format"] == "md")
```

**청크 출력 형식 — MD (2026-11-30 결정):** 청크 `text` 를 마크다운으로 받는다(`chunk.format = "md"`). 저장 · 임베딩 · 전문 검색 · Analyze · Summarize · Generate 모두 이 MD 청크 하나를 쓴다.
- **왜:** 회사 규정 문서는 표(직급별 한도 · 경조금 표 등)와 조 · 항 · 목 목록이 답의 핵심인 경우가 많다. MD 로 받으면
  - 표가 `| 머리 | … |` + 구분 줄 + 값 행으로 남아, 큰 표를 쪼개도 조각마다 머리글이 다시 붙는다 → LLM 이 "어느 열의 값인지"를 잃지 않는다(DecideRAG [측정] 실패 유형 "부장 한도를 차장에게 적용" 대책).
  - 제목이 `#` 수준, 목록이 `- ` 들여쓰기로 남아 Summarize · Generate 가 조항 구조를 읽기 쉽다.
  - 부모 절 넓히기(4.2.4)로 형제 청크를 이어 붙여도 MD 구조가 그대로 이어진다.
- **파서가 지키는 것:** 자르는 기준은 MD 글이 아니라 블록이다 — 쪽 번호(`page`) · `section_id` · 접두 `[문서 > 절]` 은 text 판과 같다. 머리말 · 꼬리말 · 쪽 번호 · 목차는 내지 않는다.
- **주의:**
  - 크기(`tokens`)는 MD 글로 잰다 — `#` · `- ` · `|---|` 만큼 본문이 조금 덜 들어간다(시험 문서 128자 기준 16건 중 2건이 청크 1개 더).
  - `hash` 는 MD 글의 지문이라 text 판과 다르다 → 임베딩 캐시 키는 `모델:hash` 그대로 쓰되, 형식을 바꾸면 전부 다시 임베딩한다. `body_hash` 는 접두 줄을 떼고 계산하므로 중복 합치기(6.2)는 그대로 된다.
  - 평문 폴백 형식(hwp · ppt · xls · txt)은 블록이 없어 MD 가 아니라 평문 청크다.
  - PDF 제목 수준은 글자 크기로 **추론**한 것이라 `#` 개수가 틀릴 수 있다. 굵게 · 링크 · 그림은 MD 에 없다.
  - 파서 설명서는 "임베딩 · 검색에는 text(기호가 검색을 거의 돕지 않고 토큰만 씀), LLM 에는 md" 를 권한다. 이 설계는 하나로 맞춰 단순하게 가고, **11.3-7 에서 md 와 text 임베딩의 검색 차이를 잰다.** 차이가 크면 `sdp_chunk` 로 같은 청크 경계의 text 판을 만들어(파싱 없이 빠름) 임베딩 · 전문 검색에만 text 를, LLM 에는 md 를 쓴다.

**규칙 (연동 설명서 3장):**
- `lib/` 폴더를 통째로 둔다(pdfium · onnxruntime ≥ 1.22 · `models/ocr/`).
- 문자열은 UTF-8. 결과는 바인딩이 `sdp_free` 로 해제한다.
- 반환 코드가 0이 아니면 `sdp_last_error()` 를 trace에 남기고 다음 문서로 넘어간다. `-4`(미지원) · `-5`(OCR 실패)는 `documents.status = "failed"` 로 기록해 재시도 대상에 둔다.
- legacy 형식(hwp · ppt · xls 등 평문 폴백)은 `blocks` 가 비고 `raw_text` 가 온다. 청크의 `section_id = null` → 부모 넓히기 대신 `no` 앞뒤로 넓힌다.
- 저장할 때 `blocks_version` · `chunk_version` 을 함께 적는다. 둘 중 하나가 바뀌면 다시 자른다(`sdp_chunk` 로 파싱 없이 재청킹 가능).

**청크 크기 결정 [제안]:**
- 검색은 작은 청크(256토큰), LLM에는 부모 절(최대 1,200토큰)을 넘긴다(부모-자식, 4.2.4).
- 토크나이저는 임베딩 모델의 것(BGE-m3-ko `tokenizer.json`)을 쓴다. `hard_max` 는 안전장치일 뿐이며 BGE-m3 입력 한계(8192) 아래면 된다.
- DecideRAG [측정]은 700자(≈ 370토큰) 청크였다. 256토큰은 Summarize가 절 단위로 다시 묶어 주므로 검색 정밀도를 우선한 값이다 → 11장 평가에서 128/256/384 비교.

**macOS (2026-11-30 적용):** 파서가 macOS 에서도 `libpdfium.so` 를 찾던 것을 `libpdfium.dylib` 를 찾도록 고쳤다(`crates/sdp-core/src/config.rs`). pdfium 은 Windows 와 같은 빌드(pdfium-binaries chromium/7999, PyPI `pypdfium2` 5.13.0 macOS arm64 휠)를 `third_party/pdfium/macos-arm64/libpdfium.dylib` 에 두었다. 릴리스 빌드 `target/release/{sdp, libstruct_docparse.dylib}` 옆에 복사해 두었고, 평가 PDF 3개(D03 · D14 · D15, 49~213쪽)가 0.2~0.75초에 읽혔으며 평가셋 인용문 58개가 모두 들어 있었다.
- **OCR (2026-11-30 적용):** 같은 방식으로 macOS 에서 `libonnxruntime.dylib` 를 찾게 고치고, ONNX Runtime 1.29.0(Windows 와 같은 판, PyPI `onnxruntime` macOS arm64 휠)을 `third_party/onnxruntime/macos-arm64/` 에 두었다. `target/release/` 옆에 런타임과 `models/ocr/` 를 복사해 두었고, 한글 그림 파일과 그림만 든 PDF 모두 OCR 로 정확히 읽혔다(그림 1장 0.65초).
- **macOS 배포 묶음 (2026-11-30 적용):** `scripts/package.py macos-arm64 …` → `struct_docparse-<버전>-macos-arm64.tgz`(약 27MB). 묶음 안 dylib 설치 이름은 `@rpath/…` 로 바꾸고 다시 서명한다. 시험 묶음으로 CLI(PDF · OCR) · Python 바인딩 · C 링크 예제가 모두 동작했다. Mac 에서 AgenticRAG 색인 워커는 이 묶음의 `lib/` 를 쓴다.

**문서 ID:** `doc_id = sha256(정규화한 절대경로)[:16]`. 내용 변경 감지는 파일 `sha256` (`documents.content_hash`).

### 4.2 색인 — `indexer`

#### 4.2.1 흐름
1. 폴더 스캔 → `content_hash` 가 같으면 건너뛴다(증분 색인).
2. `sdp_parse(chunk=True)` → `blocks`, `chunks`.
3. 청크마다 `hash` 로 `embedding_cache` 조회 → 없을 때만 임베딩(배치 32). 문서를 다시 색인해도 안 바뀐 청크는 임베딩을 다시 하지 않는다.
4. `sections` 를 만든다: (`doc_id`, `section_id`)별로 청크를 `no` 순서로 모아 절 글·토큰 합·쪽 범위를 저장(부모 넓히기용).
5. 문서 요약 카드: 제목 + 헤딩 목록 앞 300자 → 문서 라우팅용 임베딩 1개.
6. 트랜잭션으로 `chunks`·`sections`·`documents` 를 교체(이전 판 청크 삭제 후 새 판 삽입). 검색 인덱스는 mongot가 비동기로 따라온다.

**구현 (2026-12-01, 1단계 — `packages/arag_parse/indexer.py`, 기록 `doc/색인_1단계_20261201.md`):**
- 다시 색인하는 조건은 `content_hash` 외에 **지난번 실패 · 청킹 옵션 지문 · 임베딩 모델**이 바뀐 경우도 더했다(`documents.chunk_options_hash` · `embed_model`).
- 파싱 실패 · 청크 0개는 상태만 `failed` 로 적고 이전 판 청크는 둔다. 임베딩 서버 연결 실패면 색인을 그 자리에서 멈춘다(사라진 문서 지우기도 안 함).
- 폴더에서 사라진 문서는 지운다(스캔한 폴더 아래만).
- 실행: `.venv/bin/python -m arag_app index [--force] [--root …] [--no-prune]`, 현황 `… status`.

#### 4.2.2 임베딩 [제안]
- 기본: `dragonkue/BGE-m3-ko` (1024차원, cosine). DecideRAG [측정]: 단어 불일치 질문의 근거 포함률 e5-small-ko 대비 +0.128.
- 질의 임베딩은 질문마다 1회(+ 재검색 하위 질의마다 1회).

#### 4.2.3 리랭커 [제안]
- `dragonkue/bge-reranker-v2-m3-ko`. 후보 30 → 상위 10. DecideRAG [측정]: 후보 20개 0.3초 안팎, 영어 위주 리랭커는 정답률 0.688로 가장 나빴다 → 한국어 리랭커 필수.

#### 4.2.4 부모-자식
- 검색 단위 = 청크(자식). Analyze 이후 남은 청크는 같은 (`doc_id`, `section_id`) 형제를 `no` 순서로 붙여 **부모 절**로 넓힌다. 검색된 청크를 가운데 두고 앞뒤 번갈아, `parent_max_tokens`(1,200) 직전까지. 같은 절이 두 번 나오면 한 번만.
- 접두 `[문서 > 절]` 은 맨 앞 한 줄만 남긴다(연동 설명서 "부모-자식으로 쓰기").

### 4.3 벡터 DB — MongoDB

#### 4.3.1 버전·배포 (2026-11-30 개발 환경 확인 — 4.3.5)
- **운영:** MongoDB 8.2+ Community + `mongot` (자체 설치형 Search/Vector Search) 또는 MongoDB Atlas. 개발: `mongodb/mongodb-atlas-local` 도커 이미지.
- 혼합 검색은 `$rankFusion`(RRF) 단계를 쓴다. 쓸 수 없는 판이면 `$vectorSearch` · `$search` 를 따로 돌려 앱에서 RRF(k=60)로 합친다 — 결과는 같다.
- 한국어 전문 검색 분석기: `lucene.korean` (Nori). 형태소 품질이 DecideRAG의 Kiwi보다 떨어질 수 있다 → 11장 평가에서 비교, 필요하면 색인 시 Kiwi 형태소를 `text_morph` 필드에 공백으로 이어 저장하고 `lucene.whitespace` 로 검색한다.
  - **[2026-12-16 AR-009] 비교 끝 → Nori 유지.** Kiwi · 바이그램 · Nori+바이그램을 시험 DB 에서 비교했다(4.3.5). 변형은 `[mongo].text_variant` 로 고를 수 있게 남겼다(기본 `nori`).

#### 4.3.2 컬렉션

```js
// documents — 문서 하나
{ _id: "d_3f2a…", path: "/docs/인사규정.docx", title: "인사규정", format: "docx",
  content_hash: "…", pages: 12, status: "ok" | "failed" | "partial",
  parser: "struct_docparse 0.5.0", blocks_version: 8, chunk_version: 2, chunk_format: "md",
  acl: { groups: ["hr", "all"], users: [] }, card: "인사규정 — 제1장 총칙 · 제2장 채용 …",
  card_embedding: [/* 1024 */], indexed_at: ISODate(), updated_at: ISODate(),
  // [2026-12-16 AR-003] 판 메타 — 제목(규정 이름 · 시행일)으로 같은 규정의 판을 묶어 색인 끝에 계산
  // 판이 2개 이상인 규정만 값이 있고, 나머지는 모두 null (필드는 늘 있어야 한다 — 없으면 판 필터에서 빠짐)
  version_group: "동호회규정" | null, valid_from: "2011-06-01" | null,
  valid_to: "2025-03-31" | null /* 다음 판 시행일 전날 */, superseded_by: "d_…" | null,
  // [2026-12-18 AR-004] 개정 요지 — 판 2개 이상 묶음의 두 번째 판부터, `versions --summarize --apply` 가 쓸 때만 (없으면 필드 없음)
  revision_summary: { prev_id: "d_…", prev_valid_from: "2011-06-01", added: ["제7조의2(…)"], removed: [], changed: ["제5조(지원금)"],
                      summary: "제5조 지원금 월 3만원 → 5만원", summary_source: "llm" | "articles" | "bulk" | "none",
                      addendum_date: "2025-04-01", addendum_source: "addendum" | "valid_from" | "none",
                      text_sha256: { prev: "…", cur: "…" }, model: "…", made_at: "…", version: "rev/0" } }

// chunks — 검색 단위(자식)
{ _id: "d_3f2a…:12", doc_id: "d_3f2a…", no: 12, section_id: 9,
  path: ["제2장 복무", "제9조 안전사고 예방조치"], page: 4, page_from: 4, page_to: 5,
  tokens: 241, source: "parser" | "ocr" | "legacy" | "",
  hash: "ea50b474b940ba6c", body_hash: "1c4466a6c270a853",
  text: "[인사규정 > 제9조 …]\n③ …",            // 임베딩·LLM 입력 그대로
  text_morph: "인사 규정 제 9 조 안전 사고 …",     // [선택] Kiwi 형태소
  embedding: [/* 1024 float32 */],
  acl_groups: ["hr", "all"], format: "docx", doc_title: "인사규정", updated_at: ISODate(),
  version_group, valid_from, valid_to, superseded_by }   // [2026-12-16 AR-003] 문서 판 메타 복사 (검색 필터용)

// sections — 부모 절 (doc_id, section_id)
{ _id: "d_3f2a…:9", doc_id: "d_3f2a…", section_id: 9, path: [...], nos: [11, 12, 13],
  tokens: 310, page_from: 4, page_to: 5, text: "…" }

// embedding_cache — hash → 벡터 (모델 이름 포함)
{ _id: "bge-m3-ko:ea50b474b940ba6c", embedding: [...], created_at: ISODate() }

// conversations — 멀티턴
{ _id: "c_…", user: "u123", turns: [{ q, a, citations, at }], summary: "…" }

// 실행 기록(runs · spans · stage_metrics · index_jobs …)은 별도 DB agentic_rag_obs 에 둔다 → 15장
```

#### 4.3.3 인덱스

```js
// Vector Search 인덱스 (chunks)
{ name: "chunks_vec", type: "vectorSearch",
  definition: { fields: [
    { type: "vector", path: "embedding", numDimensions: 1024, similarity: "cosine",
      quantization: "scalar" },                           // [제안] 100만 청크 이상에서 메모리 1/4
    { type: "filter", path: "acl_groups" },
    { type: "filter", path: "doc_id" },
    { type: "filter", path: "format" },
    { type: "filter", path: "valid_from" },               // [2026-12-16 AR-003] 판 필터
    { type: "filter", path: "valid_to" } ] } }

// 전문 검색 인덱스 (chunks)
{ name: "chunks_text", type: "search",
  definition: { mappings: { dynamic: false, fields: {
    text:       { type: "string", analyzer: "lucene.korean" },
    doc_title:  { type: "string", analyzer: "lucene.korean" },
    acl_groups: { type: "token" }, doc_id: { type: "token" },
    valid_from: { type: "token" }, valid_to: { type: "token" } } } } }   // [2026-12-16 AR-003] 'YYYY-MM-DD' 사전순 = 날짜순

// 일반 인덱스
db.chunks.createIndex({ doc_id: 1, section_id: 1, no: 1 })
db.chunks.createIndex({ body_hash: 1 })
db.documents.createIndex({ content_hash: 1 })
```

#### 4.3.4 혼합 검색 질의

```js
db.chunks.aggregate([
  { $rankFusion: {
      input: { pipelines: {
        vec: [ { $vectorSearch: { index: "chunks_vec", path: "embedding",
                   queryVector: qv, numCandidates: 300, limit: 30,
                   filter: { acl_groups: { $in: userGroups } } } } ],
        txt: [ { $search: { index: "chunks_text",
                   compound: { must:   [{ text: { query: q, path: ["text", "doc_title"] } }],
                               filter: [{ in: { path: "acl_groups", value: userGroups } }] } } },
               { $limit: 30 } ] } },
      combination: { weights: { vec: 1.0, txt: 1.0 } } } },
  { $limit: 30 },
  { $project: { embedding: 0, text_morph: 0 } }
])
```
- **ACL은 검색 단계에서 거른다.** 권한 없는 청크는 Analyze · Summarize · Generate 어디에도 들어가지 않는다.
- 재검색에서 문서를 좁힐 때는 `filter` 에 `doc_id: { $in: [...] }` 를 더한다.
- **[2026-12-16 AR-003] 판 필터도 검색 단계에서 건다** (옛 판이 상위 K 자리를 차지하지 않게). 기준일 d 에 대해
  `$or: [{valid_from: null}, {$and: [{valid_from: {$lte: d}}, {$or: [{valid_to: null}, {valid_to: {$gte: d}}]}]}]`,
  전문 쪽은 같은 뜻의 `compound`(`equals null` · `range`). 판 묶음 밖 청크(null)는 늘 통과한다.
  기존 DB 는 `versions --apply` 가 인덱스 정의에 두 필드를 더하고(데이터 그대로, mongot 재구축) 판 메타를 채운다.
  판 메타가 덜 채워진 DB 에서는 조립기가 필터를 저절로 끈다(빈 결과 방지).

#### 4.3.5 개발 0단계 확인 결과 [측정 2026-11-30]
- **환경:** Mac(Apple Silicon) · colima(4CPU · 6GB) 위 `mongodb/mongodb-atlas-local:latest` → **MongoDB 9.0.8** (mongot 포함). 시험 도구 `tools/mongo_check/mongo_check.py` (`load` · `search`).
- **데이터:** 평가 문서 18개 → struct_docparse 0.5.0 MD 청크(BGE-m3-ko 토크나이저 256) **810개**(토큰 p50 240 · p90 254 · 최대 411), 파싱 4.3초 · 임베딩(A30 BGE-m3-ko) 29.8초.
- **기능 확인:** `$vectorSearch`(1024 cosine) · `$search` + `lucene.korean` · `$rankFusion` · `$percentile` 모두 동작. 검색 인덱스 3개 준비 2초.
- **검색 결과** (질의 = 이전 사용자 질문 2개 + 현재 질문, 상위 10, 답할 수 있는 문항만):

| 방식 | v2 정답문서@10 | v2 MRR | v2 근거포함@10 | 불일치 정답문서@10 | 불일치 MRR | 평균 ms |
|---|---|---|---|---|---|---|
| 전문 `lucene.korean` | 1.000 | 0.928 | 0.875 | 0.627 | 0.442 | 4~10 |
| 전문 `lucene.standard` (비교) | 0.944 | 0.845 | 0.731 | 0.453 | 0.256 | 4~6 |
| 벡터 BGE-m3-ko | 1.000 | 0.986 | **0.969** | **0.973** | **0.873** | 5~6 |
| 혼합 `$rankFusion` (1:1) | 1.000 | 0.987 | 0.925 | 0.960 | 0.668 | 11~13 |
| 벡터 30 → 리랭커 → 10 | 1.000 | 0.993 | 0.950 | 0.947 | 0.840 | ~350 |
| 혼합 30 → 리랭커 → 10 | 1.000 | 0.993 | 0.950 | 0.960 | 0.846 | ~350 |

- **읽기:**
  - `lucene.korean` 은 표준 분석기보다 확실히 낫다(근거 포함 +0.144, 불일치 정답문서 +0.174) → 한국어 분석기로 간다. Kiwi 필드 비교는 그대로 11.3-5.
  - **[2026-12-16 AR-009] 분석기 변형 비교** (혼합+리랭커, `report/리랭커생략_BM25분석기_평가보고서_20261216.md`): v2 · gov · spacing 근거@10 은 다섯 변형(nori · nori+bigram 0.3/0.5 · bigram · kiwi) 모두 같다. kiwi 만 불일치 MRR +0.028 (0.820 → 0.848), 인덱스 0.63배로 검색 기준을 맞췄지만 전체 평가 AC 가 v2 0.833 (기준 0.843, −0.010) · gov 0.758 (기준 0.740, +0.018)으로 엇갈려 **Nori 유지**(1회 측정, 재측정 뒤 다시 본다). 바이그램은 전문 단독에서만 띄어쓰기 질문 +0.05, 긴 공문(gov)에서는 전문 단독 근거 0.765 → 0.609 로 나빠진다. mongot 은 사용자 정의 nGram · multi 분석기를 지원한다.
  - 이 작은 세트(18문서 · 810청크)에서는 **벡터 단독이 가장 좋고**, 1:1 혼합은 단어 불일치 질문에서 전문 검색이 순위를 끌어내렸다(MRR 0.873 → 0.668). 리랭커가 대부분 되돌린다(0.846).
  - 리랭커는 질의당 약 0.35초(A30, 후보 30)가 든다. 정답 문서는 이미 거의 다 10위 안이라 이 세트에서는 이득이 작다.
  - **설계는 그대로 둔다**(혼합 + 리랭커): DecideRAG 는 더 큰 문서 세트에서 혼합 + 리랭커가 가장 좋았고(2.1), 문서가 많아지면 벡터만으로는 같은 주제 문서가 섞인다. 대신 11.3 에 ① 벡터 단독 ② 혼합 가중치(벡터 2 : 전문 1 등) ③ 리랭커 유무를 넣어 운영 규모 문서로 정한다.
  - 18문서는 정답 문서가 거의 늘 10위 안에 드는 쉬운 세트다. 방해 문서를 더해 다시 재야 한다(11.1).

### 4.4 판단 모델 — Jev-Style 2B v4 (4비트)

#### 4.4.1 선택 근거 [측정] (Decide 벤치, A30, batch=1)
| 모델 | yes/no 정확도 | 다중선택 정확도 | 지연(ms) | 가중치 |
|---|---|---|---|---|
| Jev-Style 2B v4 BF16 | 0.892 | 0.780 | 18.3 | 4.43GB |
| **Jev-Style 2B v4 Q4_K_M** | **0.887** | 0.757 | 28.0 | **1.22GB** |
| Qwen3.6-35B-A3B logits (Mac) | 0.953 | 0.814 (calib) | 270~300 | – |

- 4비트로도 yes/no 정확도 손실은 0.005로 거의 없다. 다중선택은 −0.023.
- Jev는 보기마다 자기 슬롯에서 yes/no 점수를 매기고 순서 불변·온도 보정을 학습했다 → 위치 쏠림이 적다(카드: 보기 순서 뒤집어도 같은 답 94%).
- 생성 모델 로짓 판단보다 **건당 10배 이상 빠르다**. Analyze는 청크마다 부르므로 이 차이가 전체 지연을 정한다.

#### 4.4.2 서빙
**배치 결정 (2026-11-30): A30 서버(10.10.4.10)에서 도커로 돌린다.** 벤치를 잰 장비·빌드 그대로라 [측정] 값(yes/no 0.887, 건당 28ms)을 그대로 믿을 수 있고, Mac Metal 빌드 검증이 필요 없다. Mac 은 27B 생성 전용이 된다.

- 런타임: llama.cpp (카드 검증 커밋 `441df11f`) + `jev-score-v2`, CUDA 12.4 · sm_80. 바이너리는 이미 빌드된 `/data12/decide-bench/build/jev-score-v2` (`run_gguf.sh` 가 `decide-llama:cu124` 안에서 만든 것). [2026-12-01 바뀜] 서버에 `decide-llama` 이미지가 남아 있지 않아, 운영 이미지 `agentic-jev:cu124` 는 `nvidia/cuda:12.4.1-runtime-ubuntu22.04` 위에 python3 · tokenizers · numpy · fastapi · uvicorn 만 얹는다(`src/agentic_rag/jev_server/Dockerfile`). 바이너리 · `libllama.so` 는 볼륨으로 붙인다.
- 모델: `chaoliangUNSW/Jev-Style-2B-Decision-v4-GGUF` 의 Q4_K_M (1.22GB), 서버 경로 `/data12/decide-bench/models/jev-v4-2b-gguf` (이미 받아 둠).
- 호출은 모델 폴더의 `jev_style_decision_gguf.JevStyleDecisionGGUF(quant="Q4_K_M").decide(state, question, options=None)` → `{"probabilities": …}` (Decide `bench/run_bench.py` 와 같은 방식). 이것을 FastAPI 로 감싼 `jev_server` 를 같은 컨테이너 안에서 띄운다.
- GPU 메모리 [측정 2026-12-01]: `jev-score-v2` **2,416MiB** (추정 ~2GB). 4개 상주 합 17.6GB / 24.6GB (4.6.2 표).
- 네트워크: Mac API 서버 → A30 왕복이 판단마다 붙는다(사내 LAN, 1~2ms 수준 [추정]). 질문당 판단이 20~40회라 `/v1/decide/batch` 로 한 번에 묶어 보낸다.
- **[측정 2026-12-01] (`doc/A30_컨테이너_측정_20261201.md`)**
  - 정확도: 서버 경유 yes/no **0.8875** · 다중선택 **0.7571** — Decide 벤치(0.887 · 0.757)와 출처별까지 같다.
  - 지연(서버 계산 중앙값): 벤치 짧은 문장 38ms (벤치 28ms 보다 6~10ms 느림 — 같은 GPU 의 임베딩·리랭커와 공유 [추정]). **실제 J2 입력(질문 + 청크, 평균 316토큰) 66ms**.
  - 네트워크: Mac → A30 **ping 27ms** (가정 1~2ms 보다 큼). 한 건씩 보내면 건당 왕복 101ms, `/batch` 40건은 왕복 **2.57초**(건당 64ms).
  - 따라서 질문당 판단 40회 ≈ **2.4~2.6초** (아래 "약 1.1초" 는 짧은 문장 기준이라 틀림). 묶음은 왕복만 줄이고 계산은 줄이지 못한다 → 줄이는 방법(Jev 2벌, 청크 축소, 같은 state 는 `score_many`)은 측정 문서 6장.

**실행 명령:**
```bash
# A30 서버 (10.10.4.10) — jev_server 코드는 이 저장소 src/agentic_rag/jev_server/ 를 /data12/agentic-rag/jev_server 에 복사
# 이미지: cd /data12/agentic-rag/jev_server && docker build -t agentic-jev:cu124 .
B=/data12/decide-bench
docker run -d --name agentic-jev --restart unless-stopped \
  --gpus all --network host \
  -v $B:/bench:ro -v /data12/agentic-rag/jev_server:/app \
  -e JEV_SCORE_V2_BIN=/bench/build/jev-score-v2 -e JEV_MODEL_DIR=/bench/models/jev-v4-2b-gguf -e JEV_QUANT=Q4_K_M \
  agentic-jev:cu124
curl -s 10.10.4.10:18012/health
```
- [2026-12-01 바뀜] `jev-score-v2` 는 벤치 컨테이너 안에서 빌드되어 `libllama.so` 경로(rpath)가 `/bench/llama-jev/build/bin` 으로 박혀 있다 → `$B/build:/build` 만 붙이면 실행이 안 된다. `$B` 를 `/bench` 에 통째로(읽기 전용) 붙인다. 자세한 순서·확인·문제 해결은 `doc/A30_컨테이너_실행_20261201.md`.
- 워커는 1개(모델 한 벌). 요청은 서버 안 큐로 순서대로 처리한다 — ~~건당 28ms 라 질문당 40회도 약 1.1초~~ → [측정] J2 입력 건당 66ms, 40회 약 2.4초 (위 측정 참고).
- 운영 이미지는 `fastapi`·`uvicorn` 을 넣은 `agentic-jev:cu124` 로 따로 빌드한다(시작할 때 pip 설치하지 않도록).

이 프로젝트는 얇은 HTTP 래퍼 `jev_server` 를 둔다:

```
POST /v1/decide
{ "state": "질문: …\n\n문서 조각:\n…",
  "question": "이 문서 조각에 질문에 대한 답이 들어 있는가?",
  "options": null | {"A": "…", "B": "…"} }
→ { "probabilities": {"true": 0.93, "false": 0.07} | {"A": 0.6, "B": 0.4},
    "input_tokens": 812, "ms": 31 }
POST /v1/decide/batch   { "items": [ … ] }    // 같은 질문·다른 state 여러 건
```
- 판단은 모두 **확률 + 문턱값**으로 쓴다. 문턱값은 설정 파일에 두고 평가셋 일부(보정용)로 정한다(11장).
- 입력 길이 상한 [제안] 2,048토큰: 청크는 1,200자, 절 요약 판정은 요약 노트만 넣는다.

#### 4.4.3 판단 목록 (Jev가 맡는 모든 결정)

| ID | 단계 | Jev 질문 | 형식 | 입력 state | 문턱/사용 | 호출 수 |
|---|---|---|---|---|---|---|
| J0 | Analyze-Query | "문서 검색 없이 답할 수 있는 인사·잡담인가?" | yes/no | 질문 + 최근 대화 | p ≥ 0.8 → 바로 답변 | 1 |
| J1 | Analyze-Query | 질문 유형 | choice: 단일사실 / 여러 문서 조합 / 계산·조건 판단 / 비교·상충 확인 / 절차·방법 | 질문 | 경로 결정(5장) | 1 |
| J2 | Analyze | ~~"이 문서 조각에 질문에 대한 답(또는 답의 일부)이 들어 있는가?"~~ → **"이 문서 조각이 질문과 관련된 규정이나 내용을 담고 있는가?"** [5단계 보정] | yes/no | 질문 + 청크 | p < 0.2 버림 · 상위 rel 순 정렬 | 청크마다 (새 청크만) |
| J3 | Analyze | "이 조각은 질문의 핵심 대상과 같은 대상(직급·제도·기간)을 다루는가?" | yes/no | 질문 + 청크 | J2 ≥ 0.5 인 청크만, p < 0.3 감점 | ≤ 5 |
| J4 | 경로 | "남은 근거를 그대로 주면 짧게 정확히 답할 수 있는가?" | yes/no | 질문 + 상위 근거 제목·길이 | p ≥ 0.6 & 근거 ≤ 3절 & 총 ≤ 2,000토큰 → simple | 1 |
| J5 | Aggregate | "두 근거가 같은 항목에 대해 서로 다른 값·조건을 말하는가?" | yes/no | 질문 + 노트 쌍 | p ≥ 0.6 → 상충 목록 | 같은 주제 노트 쌍만, ≤ 6 |
| J6 | Reason | "제시된 근거만으로 질문에 정확하게 답할 수 있는가?" | yes/no | 질문 + 통합 노트 | p ≥ 0.5 → Generate | 라운드마다 1 |
| J7 | Reason | 부족한 항목별 "이 항목은 근거에서 확인되는가?" | yes/no | 항목 + 통합 노트 | p < 0.5 → 재검색 하위 질의 | 항목마다, ≤ 4 |
| J8 | 재검색 | "어느 문서를 찾아봐야 하는가?" | choice (후보 문서 ≤ 8) | 질문 + 문서 카드 | 상위 2개(2위 p ≥ 0.05) | 재검색 때 1 |
| J9 | Verify | "이 문장은 근거로 뒷받침되는가?" | yes/no | 문장 + 인용한 근거 | p < 0.4 → 재생성 대상 | 답변 문장마다 (≤ 8) |

- DecideRAG [측정]: 판단 질문을 한 요청에 여러 개 넣는 것보다 **청크마다 따로** 보내는 편이 빠르고 점수 차이도 뚜렷했다(10개 1.0초 vs 3.5초). `/v1/decide/batch` 는 서버 안에서 건별로 계산하되 HTTP 왕복만 줄인다.
- 프롬프트 앞부분(질문·지시)을 같게 두어 llama.cpp 접두 캐시가 맞도록 state = `질문 → 문서 조각` 순서를 지킨다.
- **확률 보정과 문턱의 뜻 [AR-008, 2026-12-18]:** 위 표의 문턱은 Jev 가 낸 원래 확률 기준이다. `[jev.calibration].enabled = true` 로 보정을 켜면 J2 · J9 는 보정된 확률(맞을 확률에 가깝게 고친 값)로 비교하므로 문턱의 뜻이 "몇 % 확신이면 통과" 라는 정책 값으로 바뀐다 → 켜는 것과 문턱 재확정은 같은 릴리스에서 한다(11.4). 지금은 보정을 끈 상태이고 문턱은 보정 전 [제안] 값 그대로다. 판정 질문 문구(예: `[analyze].j2_question`)를 바꾸면 그 판정의 보정표는 자동으로 무효가 되어 경고가 뜬다.

### 4.5 생성 모델 — mlx-community/Qwen3.8-27B-MTP-4bit

#### 4.5.1 서빙 (2026-12-01 측정 반영 — `doc/Qwen생성속도_20261201.md`)
- **실제 구성:** `mlx_vlm.server`(mlx_vlm 0.8.0, mlx 0.32.4) — 본 모델 `mlx-community/Qwen3.8-27B-4bit` + MTP 보조 모델 `mlx-community/Qwen3.8-27B-MTP-4bit` (`--draft-model … --draft-kind mtp`), `--kv-bits 8 --prefill-step-size 2048`, 접두 캐시(APC) 켬. 실행 스크립트 `~/mlx/start-server-qwen38.sh`(포트 8080). 장비 M5 Pro 48GB.
- **MTP(다중 토큰 예측) 추측 디코딩:** MTP 보조 모델이 다음 토큰 여러 개를 미리 제안하고 본 모델이 한 번에 검증한다. 출력은 같고 생성이 빨라진다. [측정] 생성 속도 17.1~17.6 → **25.5~33.7 tok/s (1.5~1.9배)**. 최대 메모리 17.0GB → 19.7GB.
- [측정] **입력 처리(prefill)는 약 450~480 tok/s** — 근거 2,500토큰이면 입력 처리만 약 5.4초. 응답 시간에서 생성보다 입력 처리가 더 큰 경우가 많다(4.5.3).
- **주의 [측정]: MTP 를 켜면 `response_format`(JSON 형식 강제)을 쓸 수 없다** — 500 "Structured response_format is not supported with speculative decoding." 27B 에 JSON 을 받는 단계(Reason)는 프롬프트로만 JSON 을 요구하고, 앱에서 JSON 을 꺼내 검증 · 실패 시 1회 재요청한다. (JSON 강제가 필요한 Summarize · Aggregate 는 vLLM 4B 라 문제없음, 4.6.)
- 공통 요청:
```json
{"model": "mlx-community/Qwen3.8-27B-4bit", "messages": [...],
 "temperature": 0, "max_tokens": 600,
 "chat_template_kwargs": {"enable_thinking": false}}
```
- 서버 기본값이 thinking 켬(`--enable-thinking`)이므로 **요청마다 `enable_thinking` 을 반드시 명시**한다.
- **thinking 은 기본으로 끈다.** [측정] Reason 에 thinking 을 켜면 2,048토큰 상한까지 생각하며 67~72초가 걸렸고, 요청 `thinking_budget: 512` 로 줄여도 45초(출력 1,057토큰)였다 → complex 목표(25초)를 혼자 넘는다. Reason 은 thinking 끔 + 계산은 앱이 재계산(6.6)으로 가고, thinking 은 계산 · 조건 판단 유형에서만 `thinking_budget` 256 으로 켜는 것을 11.3 에서 비교한다.
- 동시성: 서버는 요청을 순서대로 처리한다고 보고 앱에서 세마포어(기본 2)로 묶는다. Summarize 병렬 요청도 이 세마포어를 지난다.

#### 4.5.2 Qwen 호출 위치와 횟수

| 단계 | 언제 | 호출 수 | thinking | max_tokens |
|---|---|---|---|---|
| Analyze-Query: 질의 재작성 | 멀티턴에서 대명사·생략이 있을 때(J1 결과와 함께 규칙으로 판단) | 0~1 | off | 80 |
| ~~Summarize~~ → **Qwen3.5-4B (4.6)** | complex 경로, 절마다 (≤ 6) | 0 (4B로 0~6) | off | 250 |
| ~~Aggregate~~ → **Qwen3.5-4B (4.6)** | complex 경로, fact > 6 | 0 (4B로 0~1) | off | 400 |
| Reason | complex 경로, 유형이 계산·조건·비교일 때 | 0~1 (라운드마다) | **on** | 2,048 |
| Generate | 항상 | 1 (+ Verify 실패 시 1) | off | 600 |

- simple 경로: 27B **1회**(Generate). complex 경로: 27B 2~4회 + 4B 1~7회.

### 4.6 요약·통합 모델 — Qwen3.5-4B 4비트 (A30) [검토 2026-11-30]

**결론: 채택 권장(조건부).** Summarize 는 4B로 옮긴다. Aggregate 는 4B에게 **주제 묶기(fact 번호 분류)만** 맡기고 글을 다시 쓰게 하지 않는다. Reason · Generate 는 27B 그대로.

#### 4.6.1 왜 옮기나
| 항목 | 27B (Mac) 그대로 | 4B W4A16 (A30) |
|---|---|---|
| 작업 성격 | Summarize = 질문 기준 사실 뽑기 + 원문 인용, Aggregate = 묶기. 깊은 추론이 아니다 | 작은 모델로 충분한 종류 |
| 지연 [추정, 미측정] | 27B 4비트 ≈ 15GB 가중치 → Mac 디코딩 대략 수십 tok/s. 노트 250토큰 × 6개를 동시 2로 처리하면 **수십 초** — complex 목표 20초를 혼자 넘을 수 있다 | A30 대역폭 933GB/s, 4B 4비트 가중치 ≈ 3GB → 시퀀스당 대략 100+ tok/s. vLLM 연속 배칭으로 6개를 한 번에 → **2~4초** |
| 자원 경합 | Summarize 가 Generate · Reason 과 같은 Mac 서버를 다툰다 (동시 사용자 늘면 바로 병목) | Mac은 Reason · Generate 만. 27B 호출이 질문당 2~4회로 준다 |
| JSON 형식 | 프롬프트로만 강제 | vLLM 구조화 출력(`response_format: json_schema`)으로 형식 보장 |
| 품질 | 높음 | 한국어 요약 품질 **미측정**. 조건·예외 빠뜨림 위험이 더 크다 (4.6.4) |

- 4비트 손실 (RedHatAI 카드, 원본 대비 회복률): GSM8k 100.1% · MMLU-Pro 97.8% · IFEval prompt 97.6% / instruction 98.8% · AIME 89.2% · GPQA 91.8%. **지시 따르기(IFEval)는 거의 그대로, 어려운 추론만 떨어진다** — Summarize·Aggregate 에는 맞고 Reason 에는 맞지 않는다는 뜻이다.
- 같은 모델의 판단 실력 [측정] (Decide 벤치, FP8): yes/no 0.897 (Jev v4 수준) — 문서 이해력이 이 작업에 모자라지 않다는 간접 근거. 다중선택 0.580 은 판단(J1·J8)에 쓰지 않는 이유.

#### 4.6.2 A30 도커로 띄울 수 있나 — **가능**
1. **선례 [측정]:** `Decide/bench/run_qwen4b.sh` 가 이 A30에서 `Qwen/Qwen3.5-4B` 를 도커로 띄워 벤치를 돌렸다 — 이미지 `decide-vllm:0.32b` (vLLM 0.32.0 cu129 휠, 드라이버 550 / CUDA 12.4 에서 minor-version 호환), FP8 온라인 양자화, 텍스트만, 로드 4.71GB.
2. **4비트 형식:** A30 은 Ampere(sm80)라 FP4(NVFP4/MXFP4)는 안 된다. **INT4 W4A16(GPTQ/AWQ, compressed-tensors)** 은 Marlin 커널로 된다.
3. **체크포인트 [제안]:** `RedHatAI/Qwen3.5-4B-quantized.w4a16` (Apache-2.0, LLM Compressor, vLLM 용으로 배포, MTP 가중치 `model_mtp.safetensors` 포함, 받는 크기 5.54GB — 비전 인코더 포함). 대안 `cyankiwi/Qwen3.5-4B-AWQ-4bit` (4.06GB).
   - 임베딩(248,320 × 2,560)과 linear attention 층은 양자화하지 않았다 → 로드 메모리는 FP8(4.71GB)보다 조금 작은 **약 3~3.5GB [추정]**. 절감 폭이 크지 않으므로 FP8(이미 검증) 도 대안으로 둔다.
4. **KV 캐시가 작다:** Qwen3.5-4B 는 32층 중 8층만 full attention(KV 헤드 4 × 256차원), 나머지는 linear attention(고정 크기 상태). KV ≈ 8층 × 2 × 4 × 256 × 2바이트 = **약 32KB/토큰** → 8K 문맥 시퀀스 하나 ≈ 256MB. 동시 8개도 2GB 남짓.
5. **GPU 메모리 예산 (A30 24GB):**

| 상주 | 몫 | 출처 |
|---|---|---|
| 임베딩 BGE-m3-ko (`--gpu-memory-utilization 0.20`) | 4.8GB | DecideRAG 5.3 |
| 리랭커 bge-reranker-v2-m3-ko (0.15) | 3.6GB | DecideRAG 5.4 |
| kanana decide (DecideRAG 서비스 운영 중일 때만 — AgenticRAG 는 쓰지 않음, 지금 안 띄움) | 약 7.5GB | DecideRAG 3장 [측정] |
| ~~Qwen3.5-4B W4A16 (0.25) 6.0GB~~ → **Qwen3.5-4B W4A16 (0.40)** | **8.6GB** (가중치 4.41GiB + KV 2.37GiB + 활성·그래프) | [측정 2026-12-01] 0.25 는 KV 몫이 없어 시작 실패 |
| Jev Q4_K_M (`jev-score-v2`) | 2.4GB | [측정 2026-12-01] |
| 합 | 21.9GB / 24GB | |

   - DecideRAG decide 를 계속 띄우면 여유 약 2GB → **Jev 는 Mac 에 둔다** (4.4.2 기본안 그대로). DecideRAG 를 내리면 Jev(Q4_K_M ~2GB)까지 A30 에 둘 수 있다.
   - vLLM 은 시작할 때 `utilization × 24GB` 만큼 빈 메모리가 있어야 뜬다 → 다른 컨테이너를 먼저 띄우고 마지막에 띄운다.
   - **[측정] 2026-11-30 16:44 `nvidia-smi` (devgpu, 드라이버 550.90.07 / CUDA 12.4):** 사용 **5,639MiB / 24,576MiB**, GPU 사용률 0%. 프로세스 2개 — python3 PID 96165 **4,230MiB**, PID 233575 **1,394MiB**. 위 표의 kanana decide(7.5GB)는 떠 있지 않다. 두 프로세스가 무엇인지는 `docker ps` 로 확인한다 (4,230MiB 는 임베딩 vLLM 몫과 비슷하다).
   - ~~따라서 빈 메모리 약 18.9GB → 4B(6.0GB) + Jev(~2GB) 를 띄워도 약 10.9GB 가 남고, DecideRAG decide 도 들어간다.~~
   - **[측정 2026-12-01 09:55 `nvidia-smi`]** 임베딩 4,230MiB · 리랭커 2,316MiB (11-30 보다 0.9GB 늘음) · Jev 2,416MiB · 4B 8,614MiB = **17,602MiB / 24,576MiB**, 남은 약 6.8GB 는 AgenticRAG 여유분(예: Jev 2벌). AgenticRAG 는 DecideRAG decide(kanana)를 쓰지 않으므로 위 표의 kanana 줄은 DecideRAG 서비스를 같은 GPU 에서 따로 운영할 때만 해당한다 — 지금은 띄우지 않는다.
   - 띄우는 순서: Jev(llama.cpp, 필요한 만큼만 잡음) → 4B vLLM(시작할 때 6GB 를 미리 잡음).
6. **기존 컨테이너 이미지 주의:** DecideRAG 임베딩·리랭커가 쓰는 `vllm/vllm-openai:v0.8.5.post1` 은 Qwen3.5 를 모른다 → 반드시 `decide-vllm:0.32b`(또는 더 새 vLLM) 를 쓴다.

**실행 명령 [제안]:**
```bash
# A30 서버 (10.10.4.10)
M=/data12/models; mkdir -p $M
HF_HOME=$M/hf_home hf download RedHatAI/Qwen3.5-4B-quantized.w4a16 --local-dir $M/Qwen3.5-4B-w4a16
docker run -d --name agentic-q35-4b --restart unless-stopped \
  --gpus all --network host --ipc host -v $M:/models -e VLLM_USE_FLASHINFER_SAMPLER=0 decide-vllm:0.32b \
  vllm serve /models/Qwen3.5-4B-w4a16 --served-model-name qwen3.5-4b-w4a16 \
    --host 0.0.0.0 --port 18011 \
    --gpu-memory-utilization 0.40 --max-model-len 8192 --max-num-seqs 8 \
    --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}'
curl -s 10.10.4.10:18011/v1/models
```
- **[측정 2026-12-01] (`doc/A30_컨테이너_측정_20261201.md` 5장)**
  - 띄우기: `--gpu-memory-utilization` **0.40 필요** (0.25 는 `No available memory for the cache blocks`). 가중치 로드 **4.41GiB** — 위 3번의 "약 3~3.5GB" 추정보다 크고 FP8(4.71GB)과 거의 같다 → **W4A16 의 메모리 이점은 없다** (비전 인코더 · 양자화 안 한 임베딩 · linear attention 층 [추정]). KV 캐시 2.37GiB = 54,365토큰.
  - 기능: `enable_thinking=false` · `response_format` json_schema 동작. 근거 없는 일반 질문에는 틀린 내용을 지어낸다 → 근거 추출 · 묶기 전용.
  - 속도 (6.4 프롬프트, 입력 ~450토큰, Mac 왕복 포함): 1건 TTFT 약 210ms · 디코딩 **130 tok/s** · 노트 1건 1.1~1.7초. **6건 동시 전체 2.49초** (건별 113 tok/s, 합산 465 tok/s) — 4.6.1 추정 2~4초 안.
  - 근거 노트: 8건 중 1건이 `max_tokens` 250 에서 잘려 JSON 이 깨짐 → **400 으로 올리거나 공백 없는 JSON**(`--structured-outputs-config '{"disable_any_whitespace": true}'`). quote 대조 통과 fact 6/8 (표 두 행을 이어 붙인 인용이 떨어짐).
  - W4A16 과 FP8 중 무엇을 쓸지는 FP8 로 같은 측정을 한 번 더 해서 정한다 (메모리 차이가 없으므로 품질 · 속도로 고른다).
- [2026-12-01] `-e VLLM_USE_FLASHINFER_SAMPLER=0` 필수: `decide-vllm` 은 nvcc 가 없는 slim 이미지라 FlashInfer 샘플러 즉석 컴파일이 실패해 엔진이 죽는다(Qwen3.5 기본 `top_k=20` 이 이 경로를 탄다).
- `--limit-mm-per-prompt` 는 벤치에서 쓴 방식(텍스트만). 카드의 `--language-model-only` 는 vLLM 0.32 에 있는지 [확인 필요] — 있으면 비전 인코더 메모리까지 아낀다.
- MTP 추측 디코딩(`--speculative-config`)은 1차에서 끈다. 4B 는 이미 빠르고, 배칭과 함께 쓸 때의 이득은 따로 잰다.
- 요청 본문: `chat_template_kwargs.enable_thinking = false`, `temperature 0`, `response_format = {"type": "json_schema", ...}`.

#### 4.6.3 바뀌는 단계 설계
- **Summarize (6.4):** 프롬프트·quote 검증 그대로, 모델만 4B. 6개 근거를 **한꺼번에 비동기로** 보낸다 (세마포어는 4B 서버 몫으로 따로, 기본 8).
- **Aggregate (6.5):** 4B 에게 글을 새로 쓰게 하지 않는다. fact 마다 번호(`F1…`)를 붙여 주고 **주제 이름 + fact 번호 목록만** 받는다. claim 글은 코드가 노트에서 그대로 옮긴다 → 통합 중 사실 왜곡이 구조적으로 생기지 않는다. 상충 판정은 그대로 Jev(J5).

```json
{"topics": [{"name": "공유 기간", "facts": ["F1", "F4"]}, {"name": "다운로드 통제", "facts": ["F2"]}]}
```
  - 검증(규칙): 모든 fact 가 정확히 한 주제에 들어갔는지, 없는 번호가 없는지. 어긋나면 빠진 fact 를 "기타" 주제에 넣는다.

#### 4.6.4 위험과 대책
| 위험 | 대책 |
|---|---|
| 조건·예외를 빠뜨림 (문자열 검증으로 못 잡음) | Generate 에 **원문 근거도 함께** 넣는다(6.7, 이미 설계됨). Reason 도 숫자·조건 근거는 원문을 본다 |
| 숫자를 바꿔 씀 | quote · numbers 원문 대조(6.4) — 어긋난 fact 는 버린다 |
| 한국어 품질 미검증 | 11.3 에 비교 실험 추가: 같은 complex 문항을 4B / 27B Summarize 로 돌려 ① quote 원문 일치율 ② 숫자 보존율 ③ 조건 누락률(판정자 채점) ④ 최종 정답률 ⑤ complex 경로 p90. **정답률 차이 95% 구간이 −0.02 를 넘지 않으면 4B 채택** |
| A30 서버 장애·과부하 | 4B 없으면 Summarize 를 건너뛰고 원문 근거로 Reason · Generate (`degraded: "no_summarizer"`). 27B 로 대체하지 않는다(지연 폭증) |
| A30 메모리 부족 | utilization 0.20 · `max-model-len 4096` · `max-num-seqs 4` 로 줄인다 (근거 노트 입력은 절 1,200토큰 + 지시 < 2K) |

---

## 5. 적응형 경로 (Adaptive Routing)

참조 해설의 권고 — "모든 단계를 매번 독립 LLM 호출로 하지 말고, 문서 양과 질문 난이도에 따라 묶어라" — 를 Jev 판정으로 구현한다.

| 경로 | 조건 | 단계 | Qwen 호출 |
|---|---|---|---|
| **direct** | J0 ≥ 0.8 (인사·잡담·사용법) | Generate(근거 없음) | 1 |
| **simple** | J1 = 단일사실 또는 절차, J4 ≥ 0.6, 남은 근거 ≤ 3절 & ≤ 2,000토큰 | Retrieve → Analyze → **Generate(Analyze+Aggregate+Generate 한 프롬프트)** → Verify | 1~2 |
| **complex** | 그 밖 (여러 문서 조합 · 계산·조건 · 비교·상충 · 근거 많음) | Retrieve → Analyze → Summarize → Aggregate → Reason ↺ → Generate → Verify | 4~9 |

- **경로는 라운드 중에 올라갈 수 있다.** simple로 시작했는데 J6(충분성)이 부족하면 complex로 바꿔 재검색한다. 내려가지는 않는다.
- 사용자가 API에서 `mode: "simple" | "complex" | "auto"` 로 강제할 수 있다(평가용).
- **[결정 2026-12-01, 5단계 뒤]** 27B 추론은 **계산 유형(J1 = 계산·조건)만** 부른다(`[routing] reason_types = ["calc"]`). 전부 켬 대비 정답률 같음(0.765 대 0.766) · p90 26.7 → 20.6초, 전부 끔 대비 추론 유형 +0.045. 전부 끄면 조건을 합쳐 계산하는 질문을 거절한다(`doc/보정_5단계_20261201.md` 4.4).
- **[측정 2026-12-01, 4단계]** J4 는 중앙값 0.41 로 낮게 나와 문턱 0.6 이면 거의 다 complex 가 된다 → 보정용 30% 로 **0.3**. simple 근거 조건은 2단계에서 고른 ≤ 4절 · ≤ 3,000토큰. complex 의 27B 추론은 J1 이 계산·조건 · 비교일 때만. 결과: 100문항 중 simple 39 · complex 61, 올림 8.

---

## 6. 단계별 상세 설계

### 6.0 에이전트 상태 (`AgentState`)

> `AgentState` 는 **조립기(arag_app)만** 가진다. 각 단계 블록은 이 상태를 보지 않고 자기 입력 · 출력 계약(16.3)만 다룬다. `Evidence` · `Note` 는 `arag_core.contracts` 에 둔다.

```python
@dataclass
class Evidence:                     # Analyze를 통과한 근거(부모 절)
    eid: str                        # "E1", "E2" … 답변 인용 번호
    doc_id: str; doc_title: str; section_id: int | None
    path: list[str]; page_from: int; page_to: int
    child_nos: list[int]            # 검색된 자식 청크
    text: str                       # 부모 절 글 (≤ 1,200토큰)
    rel: float                      # J2 확률
    body_hashes: set[str]

@dataclass
class Note:                         # Summarize 결과
    eid: str                        # 출처 근거
    facts: list[dict]               # [{"claim": "...", "quote": "원문 그대로", "page": 4}]
    conditions: list[str]           # 예외·적용 범위·기간
    numbers: list[str]              # 원문 숫자·단위 그대로

@dataclass
class AgentState:
    question: str; history: list[Turn]; user: User
    qtype: str; route: str          # direct | simple | complex
    queries: list[str]              # 이번 라운드 검색 질의 (하위 질의 포함)
    seen_chunks: set[str]           # 이미 판정한 청크 (재판정하지 않음)
    evidence: list[Evidence]
    notes: list[Note]
    aggregate: dict | None          # {"topics": [...], "conflicts": [...]}
    reasoning: dict | None          # {"answerable", "missing", "plan", "conclusions"}
    rounds: int; jev_calls: int; qwen_calls: int
    budget: Budget                  # 시간·호출 상한
    trace: list[dict]
```

### 6.1 Analyze-Query (질문 분석)
1. **J0** 잡담 판정 → direct.
2. **J1** 질문 유형(choice 5개).
3. **질의 만들기:**
   - 기본: 현재 질문 + 최근 사용자 질문 2개를 이어 붙인다(DecideRAG 규칙, [측정] 멀티턴 Context Recall 1.000).
   - 대명사·생략("그럼 배우자 부모님은?")이 규칙으로 잡히면 Qwen으로 독립 질문 한 줄로 다시 쓴다(80토큰).
   - J1 = 여러 문서 조합 · 비교면 Qwen 없이 규칙으로 하위 질의를 만들지 않는다. 하위 질의는 Reason에서 "부족한 항목"이 나왔을 때만 만든다(헛검색 방지).

### 6.2 Retrieve
- 4.3.4 혼합 검색: 벡터 30 + 전문 30 → RRF → 상위 30 → 리랭커 → 상위 10.
- 재검색 라운드는 질의마다 상위 5, 새 청크 최대 10(이미 `seen_chunks` 인 것 제외).
- **[2026-12-16 AR-009] 리랭커 적응형 생략** (`[retrieve.adaptive_rerank]`, **기본 끔**). 주 질의의 벡터 1·2위 점수 차 ≥ 문턱 **그리고** 벡터 1위가 전문 상위 k 안에 있으면 리랭커를 건너뛰고 RRF 순위를 쓴다(`vec_gap_and_agree`, 0.01 · k=1 · m=1). 생략 여부 · 사유는 retrieve span 에 남는다. 측정: 리랭커를 아예 끄면 v2 AC −0.021, 생략 규칙은 v2 생략 38% · AC −0.001 이지만 gov 는 생략 15% · AC −0.019(손실 문항은 모두 리랭커를 쓴 문항, 흔들림)로 채택 조건(SC-002) 미달 → 끈 채로 둔다. 외부 자료의 RRF 점수 차(0.15)는 이 구성에서 v2 · gov 에서 한 번도 생략하지 않는다.
- `body_hash` 가 같은 청크는 검색 결과에서 하나만 남긴다(사본·개정 전후 문서, 연동 설명서 "중복 청크 알아보기"). 남기는 쪽은 `updated_at` 이 최신인 문서. 버린 쪽 문서명은 Evidence에 `also_in` 으로 남긴다.
- **[2026-12-16 AR-003] 판 필터** (`[retrieve].version_filter = "current"` 기본, `"all"` = 끔). 조립기가 질문마다 정한다.
  - 기준일 = 질문 속 기준일(`resolve_as_of`, 예: "2020년 기준" → 2020-12-31) > `[retrieve].version_today` > `[graph].today` > 오늘.
  - 방식 = 판 비교 질문("예전과 뭐가 바뀌었어?", 또는 날짜 + `때도 · 당시에도 · 그때도`) → `all`(두 판 모두), 질문에 날짜 → `as_of`, 그 밖 → `current`. DB 에 판 메타가 없으면 `off`.
  - 근거 줄에 판 표시: `[E1] 07.동호회규정_25.04.01 (2025-04-01 시행 · 현행) > …` (판 묶음 문서만, 상태 글은 그래프 `STATUS_LABEL`).
  - 실행 기록 retrieve 단계 `version` span · 평가 행 `version` 에 방식 · 기준일 · 출처(question | retrieve | graph | today) · 걸러진 문서를 남긴다.
  - 평가는 `[eval.version_today]`(onto = 2026-12-01)로 기준일을 고정해 실행 날짜와 상관없이 같은 판이 걸러진다.
  - 판 규칙(묶기 · 잇기 · 상태)은 `arag_extract/versions.py` 하나 — 그래프 구축(kgbuild)과 일반 색인이 같이 쓴다.
  - 백로그 AR-004 "규정 개정 타임라인" 은 이 기능에 합쳤다 (근거 판 표시가 "어느 것이 언제부터 유효한지" 를 보여 줌). OKF 부분 재빌드 · 문서중앙화 판 이벤트는 범위 밖.
- **[2026-12-17 · 18 AR-004] 개정 요지 · 판 간 상충 시점 안내** (`[versions]` 절 — `conflict_note` 는 운영 설정에서 켬, 절이 없으면 끔. 개정 요지 쓰기 `summary_in_conflict` · `summary_evidence` 는 **기본 끔**). 새 `timeline` 컬렉션 없이 위 판 사슬을 넓힌다 (spec `specs/AR-004-revision-summary/`).
  - 판 간 상충(US1): Aggregate 가 낸 상충(J5) 두 사실의 근거가 같은 판 묶음의 다른 판이면 `Conflict.version_note` 에 두 판의 시행일 · 상태("2011-06-01 시행 · 대체된 이전 판(~2025-03-31) ↔ 2025-04-01 시행 · 현행")를 붙이고, Generate `[상충]` 줄에 넣는다. `conflict_policy = "current_first"` 면 "현행 판 값으로 답하고 다른 판 값은 '이전 기준' 으로" 지시 한 줄. 조립기 규칙(`version_policy.conflict_version_note`) — Aggregate 블록은 판을 모른다.
  - 개정 요지(US2): `versions --summarize [--apply] [--force]` 가 판 사슬의 바로 앞 판(`previous_version_map` = `superseded_by` 역방향)과 조문 단위로 비교한다. 조문 나누기 · 추가/삭제/변경 조 · 부칙 시행일은 규칙(`arag_extract/revisions.py`), 바뀐 조 본문 쌍만 LLM 으로 한 줄 요약하고 요약 속 숫자가 본문에 없으면 조 목록만 저장. 두 판 본문 해시 · 앞 판 id 가 같으면 재실행 LLM 0회. `summary_in_conflict` 면 상충 안내 끝에 "/ 개정: …" 한 줄.
  - 판 비교 근거(US3): 판 필터가 `all` 로 정해진 질문에서 `summary_evidence = true` 면 근거 판 묶음의 현행(기준일) 판 요지를 `[개정 요지]` 근거 1개로 더한다(`version_policy.revision_evidence`).
  - 질의 시점에는 메모리(판 메타 + 요지)만 본다 — LLM · DB 추가 호출 없음.

### 6.3 Analyze (검색 결과 분석)
1. 새 청크마다 **J2**(관련성). `p < 0.2` 는 버린다. — 해설의 "문서 D(서버 백업)는 관련이 적다"를 확률로 가린다.
2. J2 ≥ 0.5 인 상위 5개에 **J3**(대상 일치) — DecideRAG [측정] 실패 유형 "부장 숙박 한도를 차장에게 적용" 같은 대상 혼동을 줄인다. `p < 0.3` 이면 rel × 0.5.
3. 정렬: rel 내림차순, 동점은 리랭커 순서.
4. 상위 청크를 부모 절로 넓혀(4.2.4) `Evidence` 를 만든다. 같은 절은 하나로.
5. **J4**로 경로를 정한다(5장).
- 출력: `evidence` (simple ≤ ~~3~~ **4**, complex ≤ 6)
- **[측정 2026-12-01, 2단계] (`doc/기본선_2단계_20261201.md`):** 정답 인용문을 담은 청크의 J2 중앙값 0.63, 나머지 0.08 — 잘 가르지만 정답 청크의 13% 가 0.2 아래라 버려진다. 단어 불일치 질문에서는 최종 근거 포함률이 검색 상위 10 의 0.863 → 0.673 으로 떨어진다. simple 근거 수는 보정용 30% 로 3 → 4 (근거 합 ≤ 3,000토큰)로 바꿨다. J2 문턱 · 문구 · 리랭커 점수와 섞기는 5단계 보정에서.

### 6.4 Summarize (문서·절별 근거 노트) — complex만
- **요약이 아니라 "질문 기준 근거 추출"** 이다. 문서 전체 요약을 만들지 않는다.
- Evidence마다 Qwen 1회, 세마포어 안에서 병렬. 절이 400토큰 이하이고 J2 ≥ 0.8 이면 **요약하지 않고 원문을 그대로 노트로** 쓴다(호출 절약, 정보 손실 0).
- 프롬프트:
```
너는 회사 문서에서 질문에 필요한 사실만 뽑는 도우미다.
[질문] {question}
[근거 {eid}] {doc_title} > {path} (p.{page_from}-{page_to})
{text}

아래 JSON 하나로만 답하라. 근거에 없는 내용은 쓰지 마라.
- facts: 질문과 관련된 사실. claim(한 문장), quote(근거 원문 그대로, 40자 이내), page
- conditions: 예외·적용 대상·기간·승인 조건 (원문 표현 유지)
- numbers: 금액·일수·비율 등 숫자는 단위까지 원문 그대로
- 관련 사실이 없으면 {"facts": []}
```
- 검증(규칙): `quote` 가 근거 `text` 안에 실제로 있는지 문자열로 확인. 근거가 MD 청크이므로 비교 전에 양쪽에서 MD 기호(`|` · `#` · `- ` · `>` · `---` 구분 줄)와 공백을 지우고 맞춘다(모델이 표 칸을 `|` 없이 인용해도 통과하도록). 없으면 그 fact를 버린다. `numbers` 의 각 숫자가 원문에 있는지도 확인. — 요약 단계의 숫자·조건 손실·왜곡을 막는 장치.

### 6.5 Aggregate (통합) — complex만
1. **규칙 단계:** `quote` 가 같거나 claim의 정규화 문자열이 같은 fact를 합친다(출처 eid는 모두 보존).
2. **주제 묶기:** fact가 6개 이하면 Qwen 없이 근거 순서대로 둔다. 많으면 Qwen 1회로 주제별 통합:
```
[질문] {question}
[근거 노트] (eid·claim·conditions·numbers 목록)
주제별로 묶어 JSON으로 답하라: {"topics":[{"name":"…","facts":[{"claim":"…","eids":["E1","E3"]}]}]}
- 서로 다른 값·조건은 합치지 말고 각각 남겨라.
- 새 사실을 만들지 마라. eids 는 반드시 노트에 있는 번호만.
```
3. **상충 판정:** 같은 주제 안에서 숫자·조건이 다른 fact 쌍에만 **J5**. `p ≥ 0.6` 이면 `conflicts: [{topic, a: E1, b: E4, note}]` 로 보존한다. — 해설의 "30일 vs 7일을 하나로 합치면 안 된다".
4. 상충이 개정 전·후 문서 사이면(같은 `body_hash` 계열 또는 제목 유사) 최신 문서를 우선으로 표시하되 둘 다 남긴다.
- **[측정 2026-12-01, 3단계]** 사실 6개 이하를 한 주제로 모으면 J5 가 관계없는 숫자 쌍까지 보게 되어 상충 5건 중 대부분이 잘못 잡혔다(경조금 ↔ 청탁금지법 한도 등). J5 후보를 같은 문서 계열 · 비슷한 제목 사이로 좁히거나 적은 사실에도 주제 묶기를 쓰는 것을 비교한다.

### 6.6 Reason (추론·판단)
1. **J6**(충분성): state = 질문 + 통합 노트(complex) 또는 근거(simple). `p ≥ 0.5` → 충분.
2. **Qwen thinking** (complex이고 유형이 계산·조건 판단·비교일 때만):
```
[질문] {question}
[통합 근거] {aggregate topics + conflicts}
[원문 근거] {숫자·조건이 걸린 근거의 원문 일부}

다음 JSON으로 답하라.
{"answerable": true|false,
 "conclusions": [{"claim": "…", "because": ["E1", "E3"], "calc": "15+3=18 (근속 3년 가산)"}],
 "missing": ["확인되지 않은 항목"],
 "plan": "답변 구성 방향 한 줄",
 "conflict_policy": "상충이 있으면 어떻게 안내할지"}
```
   - 계산이 있으면 `calc` 에 식을 남긴다. 앱이 간단한 사칙연산 식을 다시 계산해 다르면 trace에 경고를 남기고 Generate에 "식: … = 정답" 을 넘긴다. DecideRAG [측정]: reasoning 유형 정답률 0.638로 가장 낮았고 계산 실수가 주원인이었다.
3. **되돌이 판단:**
   - J6 < 0.5 또는 `missing` 이 있으면, `missing` 항목마다 **J7**로 정말 빠졌는지 확인한다.
   - 빠진 항목 → 하위 질의 = `원 질의 + 항목`. **J8**로 문서를 좁혀 그 문서 안에서도 검색한다. → 6.2로.
   - 상한(7장)에 걸리면 지금 근거로 Generate. trace에 `sufficient: false`.
4. **[2026-12-16] 클레임 단위 충분성 판정 (AR-001, `[agent].claim_mode = "facts"`, 기본 off)** — `specs/AR-001-claim-sufficiency-replan/`
   - J7 다음에 한다. 클레임은 새로 분해하지 않고 Aggregate 사실(`Fact.claim`)과 질문 열거 항목에서 얻는다(`arag_reason/claims.py`, 규칙만).
   - 사실 클레임 → **J6C** "제시된 근거가 다음 주장을 그대로 뒷받침하는가?" (state = `주장: … + 그 사실의 근거`).
   - 질문 열거 항목("A와 B, C" · "A·B" · "A 및 B") 중 낱말이 모두 들어 있는 사실이 없는 것 → **J7** (state = `항목: … + 근거 전체`).
   - "…근거에 명시되어 있지 않음" 같은 '없음' 사실은 클레임 · 항목 대응에서 뺀다 (긴 문장이 재검색 질의가 되는 것을 막음).
   - 한 번의 batch 로 판정(≤ `max_claims` 6개). `p < claim_threshold`(0.5) 인 클레임만 `missing` 앞쪽에 넣는다 → Replan 이 그 항목만 다시 찾는다.
   - 사실이 없으면(`use_summarize = false` 등) 판정하지 않고 예전 판정 그대로. Jev 상한(`max_jev_calls`)이 남은 만큼만 판정하고 나머지는 미판정(재검색 안 함).
   - reason span output · trace(`rounds_trace[].claims`) · 결과(`claims`)에 클레임마다 `text · source · eids · p · sufficient · judged` 를 남긴다.

### 6.7 Generate (답변 생성)
- simple 경로는 Analyze+Aggregate+Generate를 한 프롬프트로 처리한다:
```
너는 회사 문서 기반 질의응답 도우미다. 아래 [근거]만 사용해 [질문]에 한국어로 답하라.
- 질문과 관련 없는 근거는 무시하라.
- 근거에 있는 숫자·조건·기간·적용 대상을 정확히 옮기고, 문장 끝에 근거 번호를 [E1]처럼 붙여라.
- 근거끼리 내용이 다르면 둘 다 조건과 함께 밝혀라.
- 근거에 답이 없으면 추측하지 말고 정확히 "제공된 문서에서 해당 내용을 찾을 수 없습니다." 라고만 답하라.
- 5문장 이내, 필요하면 번호 목록.
[이전 대화] …
[근거] [E1] {문서 > 절 (p.)} … [E2] …
[질문] …
```
- complex 경로는 위 지시에 `[추론 결과]`(conclusions · plan · conflict_policy)와 `[통합 근거]` 를 더하고, **원문 근거도 함께** 넣는다(요약 손실 대비, 근거 합 ≤ 3,000토큰). 추론 결과의 결론이 원문과 어긋나면 원문을 따르라고 지시한다.
- 출력 후처리: 인용 번호 `[E\d+]` 가 실제 Evidence에 있는지 확인, 없는 번호는 지운다. 중국어 문자가 섞이면(DecideRAG [측정] 실패 유형) 1회 재생성.

### 6.8 Verify (답변 검증)
- 답변을 문장으로 나눠(≤ 8문장) 문장마다 인용한 근거와 함께 **J9**.
- `p < 0.4` 인 문장이 있으면: 그 문장을 빼라는 지시와 함께 Generate 1회 재시도. 재시도도 실패하면 해당 문장을 지우고 "일부 내용은 문서에서 확인되지 않았습니다"를 덧붙인다.
- "찾을 수 없습니다" 답변은 검증하지 않는다. 대신 J6 이 0.8 이상이었는데 거절했다면(답이 있는데 거절) simple → complex로 1회 재시도한다(DecideRAG A3 재시도와 같은 장치).
- **[측정 2026-12-01, 4단계]** J9 에 걸린 답은 실제로 F1 이 낮지만(0.731 대 0.822), F1 ≥ 0.9 인 맞는 답의 문장도 6% 를 걸러 낸다. 다시 생성 · 지우기를 켜면 맞는 내용을 잃을 수 있어 **기본은 표시만(`[verify].action = "mark"`)** 으로 두고 5단계에서 mark · regenerate · delete 를 비교한다. 거절 재시도는 100문항 중 1건 일어났다.

---

## 7. 에이전트 루프와 상한

```text
state = analyze_query(q, history, user)                 # J0, J1, 질의 재작성
if state.route == "direct": return generate_direct(state)
state.queries = [state.query]
for r in range(MAX_ROUNDS):                              # 3
    hits  = retrieve(state.queries, user, exclude=state.seen_chunks)
    state = analyze(state, hits)                         # J2, J3, 부모 넓히기, J4 → route
    if state.route == "complex":
        state = summarize(state)                         # 새 근거만
        state = aggregate(state)                         # 규칙 + J5 (+ Qwen)
    state = reason(state)                                # J6 (+ J7) (+ Qwen thinking)
    if state.sufficient or over_budget(state): break
    state.route = "complex"                              # 부족하면 경로 올림
    state.queries = replan(state)                        # missing → 하위 질의, J8 문서 좁히기
answer = generate(state)
answer = verify(state, answer)                           # J9, 1회 재생성
save_trace(state, answer)
```

| 상한 | 값 | 근거 |
|---|---|---|
| `max_rounds` | 3 (첫 검색 + 재검색 2) | DecideRAG [측정]: 3라운드까지 간 12건 중 9건은 문서에 답이 없는 질문 |
| `research_new_max` | 새 청크 10 / 라운드 | DecideRAG 값 |
| `max_evidence` | simple 3 · complex 6 절 | Generate 근거 ≤ 3,000토큰 |
| `max_jev_calls` | 60 / 질문 | 10청크×2판정 ×3라운드 + 여유 |
| `max_qwen_calls` | 12 / 질문 | Summarize 6 + Aggregate 1 + Reason 2 + Generate 2 + 재작성 1 |
| `time_budget_sec` | simple 6초 · complex 25초 | 라운드 시작 전 확인. 넘으면 바로 Generate |

---

## 8. 외부 인터페이스

### 8.1 이 서비스의 HTTP API
```
POST /v1/ask
{ "question": "...", "conversation_id": "c_…" | null, "mode": "auto",
  "stream": false, "debug": false }
→ { "answer": "...", "citations": [{"eid":"E1","doc_id":"…","title":"인사규정",
      "path":["제9조 …"],"page_from":4,"page_to":5}],
    "route": "complex", "rounds": 2, "sufficient": true,
    "conflicts": [...], "timings": {...}, "trace_id": "t_…" }

POST /v1/index        { "paths": ["/docs/…"], "acl": {"groups": ["hr"]} }   # 비동기 작업
GET  /v1/index/{job}  진행률
DELETE /v1/documents/{doc_id}
GET  /v1/health       파서·Jev·Qwen·임베딩·리랭커·MongoDB 상태, 기록 큐 길이·버린 건수
POST /v1/runs/{run_id}/feedback   사용자 피드백
GET  /v1/admin/...    실행 기록·통계·색인 기록 조회 (15.7, 관리자만)
```
- 인증: 사내 SSO 토큰 → `user`, `groups`. 스트리밍은 Generate 단계만 SSE로 내보낸다(앞 단계 진행 상황은 `event: stage`).

### 8.2 내부 서비스 주소 (config)
| 서비스 | 기본 주소 |
|---|---|
| Jev (`jev_server`, A30) | `http://10.10.4.10:18012/v1/decide` |
| Qwen (MLX) | `http://127.0.0.1:8080/v1/chat/completions` (`~/mlx/start-server-qwen38.sh`) |
| Qwen3.5-4B W4A16 (요약·통합) | `http://10.10.4.10:18011/v1/chat/completions` |
| 임베딩 | `http://10.10.4.10:18002/v1/embeddings` (bge-m3-ko) |
| 리랭커 | `http://10.10.4.10:18003/v1/rerank` (bge-reranker-v2-m3-ko) |
| MongoDB | `mongodb://127.0.0.1:27017/agentic_rag` |

- 비밀값(API 키, DB 비밀번호)은 환경변수로만 받는다. 설정 파일·로그·저장소에 쓰지 않는다.

### 8.3 MCP 서버 (AR-007 1단계, 2026-12-16)
HTTP API(8.1)보다 먼저, Claude Desktop·Claude Code 같은 MCP 클라이언트가 바로 쓰도록 **stdio MCP 서버**를 연다 (`arag_app/mcp_server.py`, `python -m arag_app mcp`).
```
ask(question, history?, mode?)       → {answer, refused, evidence[{eid,doc_id,title,page,section_id,section_path,text}],
                                        citations, status{state,groups,acl_degraded,route,fallback}, run_id}
search(query, top_k?)                → {results[{id,doc_id,title,page,section_id,section_path,score,text}], status, run_id}
get_source(doc_id, section_id?, page?) → {doc_id,title,path,section_path,text,truncated, status{state: ok|forbidden|not_found|error}}
```
- 이름·모양은 사내 mpower_rag MCP(spec 024 search·fetch)에 맞춤: `results[]`, `status`, 권한 밖은 `forbidden` + "권한 없음".
- ACL: 서버 그룹(`--groups` > `ARAG_MCP_GROUPS` > `[mcp].groups`, 공개 `all` 자동 추가)을 모든 도구에 적용. 그룹이 `["all"]`이 아니면 ACL 미지원 경로(`[retrieve.okf]`·`[okf]`·`[graph]`·모르는 enabled 절)를 끄고 벡터+BM25로만 검색, `status.acl_degraded`에 표시. `[mcp].strict_acl=true`면 시작 거부.
- 1단계 그룹은 실행자가 정하는 **보기 범위 설정**이지 보안 경계가 아니다. 사용자별 권한(토큰→그룹)은 2단계 streamable HTTP + OAuth에서.
- 실행 기록: run `kind="mcp"`, `tool` 필드(ask·search·get_source).

---

## 9. 설정 — `config.toml`

```toml
[parser]
lib_path   = "/opt/struct_docparse/lib/libstruct_docparse.so"   # macOS: .dylib, Windows: .dll
min_version = "0.5.0"          # MD 청크(chunk.format) 가 0.5.0 부터
ocr_mode   = "inline"
[parser.chunk]
tokenizer = "/opt/models/bge-m3-ko/tokenizer.json"
tokens = 256
overlap = 32
hard_max = 1024
table_whole = 384
heading_level_by_number = true
demote_sentence_headings = true
short = "merge"
format = "md"                  # 청크 text 를 마크다운으로 (4.1 "청크 출력 형식")

[mongo]
uri = "env:MONGO_URI"
db  = "agentic_rag"
vector_index = "chunks_vec"
text_index   = "chunks_text"
fusion = "rankFusion"          # rankFusion | app_rrf

[retrieve]
vec_candidates = 300
vec_limit = 30
text_limit = 30
rerank_top = 10
research_top = 5
parent_max_tokens = 1200

[jev]
url = "http://10.10.4.10:18012/v1/decide"   # A30 (4.4.2)
model = "jev-style-2b-v4-q4_k_m"
timeout_sec = 5
[jev.thresholds]
chitchat = 0.8       # J0
drop     = 0.2       # J2
target   = 0.3       # J3
simple   = 0.6       # J4
conflict = 0.6       # J5
sufficient = 0.5     # J6
missing  = 0.5       # J7
route_second = 0.05  # J8
verify   = 0.4       # J9

[llm]
url = "http://127.0.0.1:8080/v1/chat/completions"   # ~/mlx/start-server-qwen38.sh
model = "mlx-community/Qwen3.8-27B-4bit"            # + MTP 보조 모델 (서버 쪽 --draft-model, 4.5.1)
concurrency = 2
temperature = 0
[llm.max_tokens]
rewrite = 80
reason = 2048
generate = 600

[llm_small]                    # Summarize · Aggregate (4.6)
url = "http://10.10.4.10:18011/v1/chat/completions"
model = "qwen3.5-4b-w4a16"
concurrency = 8
temperature = 0
json_schema = true
fallback = "skip"              # skip = 원문 근거로 진행 | large = 27B 로 대체
[llm_small.max_tokens]
summarize = 250
aggregate = 400

[agent]
max_rounds = 3
max_jev_calls = 60
max_qwen_calls = 12
time_budget_simple = 6
time_budget_complex = 25
summarize_passthrough_tokens = 400
history_queries = 2

[obs]                          # 15장
uri = "env:MONGO_OBS_URI"      # 비우면 [mongo].uri
db = "agentic_rag_obs"
level = "summary"              # off | summary | full
sample_full = 0.02             # summary 중 full 로 남길 비율 (오류·timeout·Verify 실패는 항상 full)
retention_days = 180           # runs · spans
payload_retention_days = 14    # span_payloads
metrics_retention_days = 400   # stage_metrics
flush_sec = 1
flush_batch = 200
queue_max = 10000              # 넘으면 level 을 off 로 낮춤
spool_dir = "logs"             # MongoDB 장애 시 obs-YYYYMMDD.jsonl
mask_pii = true
hash_user_id = false
```

- [bong][2026-12-10] OKF 번들 설정(`[okf]` · `[okf.nav]` · `[okf.dll]` · `[okf.build]`)은 3.3 에 있다.

---

## 10. 폴더·모듈 구조

> **2026-11-30 바뀜:** 단계를 레고처럼 떼어 쓸 수 있게 `packages/` 아래 블록 패키지로 나눈다(16장, 16.5 가 새 구조). 아래 트리는 처음 구상이며, `agent/*.py` 는 블록 패키지로, `models/` · `store/` 는 `arag_adapters` 로, `loop.py` · `api/` · `cli.py` · `obs/` 는 `arag_app` 으로 옮긴다.

```
AgenticRAG/
├─ Plan/
│  └─ AgenticRAG_설계서_20261130.md      ← 이 문서
├─ config.toml
├─ acl.toml                              # 폴더 → 그룹 매핑
├─ src/agentic_rag/
│  ├─ parse/
│  │  ├─ docparse.py                     # struct_docparse 바인딩 래퍼, 판 확인, 오류 코드
│  │  └─ normalize.py                    # blocks/chunks → 저장 모델, sections 생성
│  ├─ index/
│  │  ├─ indexer.py                      # 증분 색인, hash 임베딩 캐시
│  │  └─ embed.py                        # 임베딩 클라이언트
│  ├─ store/
│  │  ├─ mongo.py                        # 컬렉션·인덱스 생성, 트랜잭션 교체
│  │  └─ search.py                       # $rankFusion / 앱 RRF, ACL 필터
│  ├─ models/
│  │  ├─ jev.py                          # JevClient.decide / batch, 문턱값
│  │  ├─ qwen.py                         # QwenClient.chat (thinking on/off, 세마포어)
│  │  └─ rerank.py
│  ├─ agent/
│  │  ├─ state.py                        # AgentState, Evidence, Note
│  │  ├─ analyze_query.py                # J0, J1, 질의 재작성
│  │  ├─ retrieve.py                     # 혼합 검색 + 리랭크 + body_hash 중복 제거
│  │  ├─ analyze.py                      # J2, J3, 부모 넓히기, J4 경로
│  │  ├─ summarize.py                    # 근거 노트 + quote 검증
│  │  ├─ aggregate.py                    # 규칙 병합, 주제 묶기, J5 상충
│  │  ├─ reason.py                       # J6, J7, thinking 추론, 계산 재확인
│  │  ├─ replan.py                       # 하위 질의, J8 문서 좁히기
│  │  ├─ generate.py                     # simple/complex 프롬프트, 인용 후처리
│  │  ├─ verify.py                       # J9, 재생성
│  │  ├─ loop.py                         # 7장 루프, 상한
│  │  └─ prompts/                        # 프롬프트 템플릿 (.txt)
│  ├─ api/server.py                      # FastAPI, SSE
│  ├─ jev_server/                        # llama.cpp jev-score 래퍼 HTTP 서버
│  ├─ obs/                              # 15장 실행 기록
│  │  ├─ recorder.py                     # run/span 컨텍스트(contextvars), 시간 재기, wait/service 분리
│  │  ├─ writer.py                       # 비동기 큐 → insert_many, JSONL 예비, TTL·인덱스 생성
│  │  ├─ query.py                        # 목록·상세·통계($percentile) 조회
│  │  ├─ mask.py                         # 개인정보 가리기
│  │  └─ report.py                       # 정적 HTML 보고서
│  └─ cli.py                             # index / ask / eval
├─ eval/
│  ├─ evalset.jsonl                      # DecideRAG evalset_v2 + 복합 질문
│  ├─ run_eval.py
│  └─ compare_routes.py                  # simple 강제 / complex 강제 / auto 비교
└─ tests/
```

---

## 11. 평가 계획

### 11.1 평가셋
- DecideRAG `eval/evalset_v2.jsonl`(100문항: single · multi · reasoning · 일상어 · 정형어 + 문서에 없는 질문 10) + 단어 불일치 75문항을 그대로 쓴다 → DecideRAG와 직접 비교.
- 새로 더하는 문항 [제안] 40개: **여러 문서 조합**(10), **상충 근거**(10: 개정 전·후, 부서별 다른 규정), **계산·조건 판단**(10), **상황 판단형**("협력업체에 중요 문서를 줄 때 어떤 설정이 좋은가", 10).
- 문턱값 보정용 30% / 측정용 70%로 나눈다(같은 문항으로 정하고 재지 않는다).

**평가 문서 세트 (2026-11-30 확인)**
- 원본: DecideRAG 의 문서 폴더 `D:\Project\Q&A\dataset\doc` (Windows PC, DecideRAG `config.toml` `[paths] doc_dir`). **이 Mac(`/Volumes/데이터`)에는 없다** — 복사해 와야 한다.
- 평가셋 175문항(v2 100 + 단어 불일치 75)이 가리키는 문서는 **18개(D01~D18)** 다. D 번호는 프로토타입이 파일 이름 순서로 붙인 번호라 실제 파일 이름과의 대응표가 필요하다. 청크 id(`D01#000`)도 옛 청커 기준이라 쓸 수 없다 — DecideRAG 처럼 **근거 인용문(`quote`)이 문맥에 들어갔는지**로 채점한다(`DecideRAG/eval/run_eval.py` `evidence_ratio`).
- **완료 (2026-11-30):** ① 문서 18개를 `project/dataset/doc/` 에 둠 ② 평가셋을 `project/dataset/eval/` 로 복사(`evalset_v2.jsonl` 100 · `evalset_mismatch.jsonl` 75). 원래 필드는 그대로 두고 문항에 `doc_paths`, 근거마다 `doc_id` · `doc_path` 를 더함(경로는 `dataset/` 기준, 예: `doc/03.경조사지원규정_12.01.01.doc`) ③ `dataset/eval/docs_manifest.json` 에 `D번호 → 파일 이름 · 경로 · 형식 · 크기 · sha256 · 문항 수`.
  - 대응 확인 방법: v2 근거 인용문 174개를 각 문서 글(doc·docx·pptx 는 struct_docparse 0.4.0, PDF 는 macOS PDFKit)과 대조. **D 번호 = 파일 이름 정렬 순서와 1:1로 일치**했고, D15 의 3개만 PDF 줄바꿈 때문에 통째 일치가 안 됐으나 앞뒤 부분이 같은 문서에서 확인됨.
  - 남은 일: 평가 전에 이 18개(+ 방해 문서)만 별도 색인 이름으로 색인. PDF 3개(D03 · D14 · D15)는 macOS 용 pdfium 을 넣은 뒤 Mac 에서도 읽힌다(4.1, 2026-11-30).
- 새 40문항용 문서: 상충 근거 문항은 struct_docparse 시험에서 확인된 사본·개정 쌍(`14.유형자산관리지침_19.03.29` ↔ `58_유형자산 관리 지침-2019.03.29-변경안`, `36_연구소안전관리규정_모코엠시스` ↔ `연구소안전관리규정`)을 쓴다. 이 문서들이 위 폴더에 있는지 확인하고, 없으면 SimpleRAG 샘플에서 가져온다.

**방해 문서 세트 (2026-12-01 확인)** — `project/dataset/doc1/` 9개, 26MB. 평가 문서(사내 규정)와 다른 공공기관 문서라 정답은 없고, 색인에 섞어 검색을 실제처럼 어렵게 만든다.
- 구성: hwp 3 (제안요청서 2 · 개인정보보호법 보도자료) · hwpx 2 (개인정보 보도자료) · pdf 4 (보안 솔루션 · XR · 디지털콘텐츠 품목보고서, AI 브리프).
- struct_docparse 0.5.0 (Mac) 로 9/9 파싱 성공, 15.7초. **hwp 는 구조 파서가 없어 `format: "legacy"` 평문**(제목 경로는 붙음), hwpx · pdf 는 블록. PDF 글에 공백 두 칸이 섞인다 → 정리하면 청크 글이 바뀌어 파서 `hash`(임베딩 캐시 키)와 어긋나므로 1단계에서는 그대로 두고, 2단계 검색 비교에서 영향을 보고 정한다.
- **색인 완료 (2026-12-01, 1단계):** 27개 → 청크 2,290(평가 810 + 방해 1,480) · 절 323, 76초 — `doc/색인_1단계_20261201.md`.
- 주제가 가장 가까운 것은 보안 솔루션 보고서 · 개인정보 문서 ↔ 평가 문서의 보안 · 문서중앙화 계열(ISM 매뉴얼, Mpower 암호화, 문서중앙화 MS 연동)이다. 나머지(인사 · 복리 규정)와는 거의 겹치지 않아 방해 효과는 크지 않다 [추정] — 검색 비교에서 `doc1` 청크가 상위 10 에 몇 개 들어오는지로 확인한다.
- 평가 색인 = `doc/`(18) + `doc1/`(9). 상충 근거 쌍 문서는 아직 없다.

### 11.2 지표
| 지표 | 목표 [제안] |
|---|---|
| Answer Correctness (90문항) | DecideRAG 채택 구성 0.796 이상 |
| reasoning 유형 정답률 | 0.638 → 0.75 |
| 상충 문항에서 양쪽 다 밝힌 비율 | ≥ 0.8 |
| 답이 있는데 거절 | ≤ 2% |
| 문서에 없는 질문 거절 | 100% |
| Faithfulness · 인용 정확도 (J9 + 사람 검수) | ≥ 0.95 |
| 응답 시간 p90 | simple ≤ 5초 · complex ≤ 20초 |
| 질문당 Qwen 호출 평균 | ≤ 3 (경로 분포 포함) |

- **[측정 2026-12-01, 5단계 auto5]** AC 0.766 · 추론 0.706 · 답 있는데 거절 7.8% · 없는 질문 거절 100% · J9 통과 0.89 · p90 simple 13.7초 / complex 27.5초 · Qwen 호출 2.64 → 충족 2개 (없는 질문 거절 · Qwen 호출). 자세히는 `doc/보정_5단계_20261201.md` 5장.

### 11.3 비교 실험
1. **경로 비교:** 모든 문항을 simple 강제 / complex 강제 / auto로 돌려 정답률·시간 차이를 95% 구간과 함께 본다. auto가 complex와 정답률이 같고 시간이 짧아야 Adaptive가 의미 있다.
2. **단계 제거(ablation):** Summarize 끔(원문만), Aggregate 끔, Reason 끔, Verify 끔.
3. **Jev 정밀도:** Q4_K_M vs BF16(A30) — 판단 일치율과 최종 정답률.
4. **청크 크기:** 128 / 256 / 384 토큰.
5. **전문 검색 분석기:** `lucene.korean` vs Kiwi 형태소 필드. (`lucene.korean` 은 `lucene.standard` 보다 낫다는 것까지 확인 — 4.3.5) — **완료 2026-12-16 (AR-009): Nori 유지**, kiwi · 바이그램 비교는 4.3.5
5-1. **검색 조합 (4.3.5 에서 추가):** 벡터 단독 / 혼합 1:1 / 혼합 2:1 / 각각 리랭커 유무 — 18문서 + 방해 문서 세트로. 18문서만으로는 벡터 단독이 가장 좋았다.
6. **요약 모델:** Summarize · Aggregate 를 Qwen3.5-4B W4A16 (A30) vs 27B (Mac) — 지표와 채택 기준은 4.6.4.
7. **청크 형식:** 임베딩 · 전문 검색을 md 청크(기본) vs 같은 경계의 text 청크(`sdp_chunk`)로 — 근거 포함률 · 단어 불일치 75문항 근거 포함률 · 정답률. LLM 에 넣는 글은 둘 다 md. 근거 포함률이 0.02 넘게 떨어지면 검색만 text 로 나눈다(4.1).

### 11.4 Jev 확률 보정 · 분포 감시 (AR-008, 2026-12-16)
- **원칙:** 문턱을 모델마다 다시 고르지 않고 판정별 확률을 보정한다(온도 스케일링 계수 1개, 표본 ≥ 300 이면 Platt 계수 2개 중 NLL 이 낮은 쪽). 보정된 확률 위의 문턱은 "몇 % 확신이면 통과" 라는 정책 값이라 Jev 모델 판이 바뀌어도 그대로 둔다.
- **측정 시점:** Jev 모델 출시 때 한 번 — 새 모델로 v2 · gov 평가(obs summary) → `eval jev-calib --fit` → 확인용 70% · gov 에서 ECE 전 · 후 확인 → `config/jev_calibration/<모델>.json` · `[jev.calibration].file` 갱신.
- **언제 다시 재는가 [AR-008, 2026-12-18]:**

| 바뀌는 것 | 다시 측정 | 하는 일 |
|---|---|---|
| Jev 모델 판(v4 → v5) | 예 | 출시 절차에서 `eval jev-calib --fit` → 새 보정표 |
| 판정 질문 문구(예: `[analyze].j2_question`) | 예(그 판정만) | 보정표 키에 질문 문구 지문이 있어 자동으로 "보정표 없음" 경고 |
| 문서 데이터 · 고객사 | 아니오 | 분포 감시가 경보를 낼 때만 |
| 문턱 정책 값 | 아니오 | 사람이 정책으로 정함(보정된 확률 기준) |

- **분할:** v2 는 12-01 보정 때의 `eval/runs/split.json`(보정용 30 · 측정용 70 문항), gov 는 확인 전용, 그 밖의 평가셋은 고정 시드 7 해시 30/70. 같은 문항의 청크 · 라운드 · 반복 run 은 늘 같은 쪽.
- **보정 채택 조건:** 보정용 표본 ≥ 30(맞음 · 틀림 각 ≥ 5), 문항 단위 부트스트랩 200회에서 원래 확률이 95% 구간 밖인 분위수 지점이 하나 이상(우연 수준이 아님) · 구간 폭 ≤ 0.5, 보정용 ECE 감소, 확인용 ECE 가 늘지 않음 — 아니면 `method: none`(원래 확률).
- **적용:** Jev 클라이언트(`arag_adapters/jev.py`)가 질문 글로 판정 id 를 찾아 보정한다(블록 호출 모양은 그대로). 보정표 모델 이름이 `[jev].model` 과 다르면 전체를, 질문 문구 지문(sha256 앞 12자)이 다르면 그 판정만 보정하지 않고 경고한다. Jev span 에 `judges.<J>.p_raw` · `p_cal` 를 함께 남긴다.
- **분포 감시:** `eval jev-drift --days 7` — 판정별 PSI(10구간, 기준 = 보정표의 `baseline_hist`), 0.1 이상 주의 · 0.2 이상 경보(재보정 검토 신호일 뿐 보정표를 바꾸지 않음), 표본 200 미만은 판단하지 않음.
- **[측정 2026-12-16, jev-v4-q4_k_m · scout08bq4_r2 v2 3회 + gov 3회]** J2 Platt(a 1.05 · b −1.37) ECE 확인용 0.132 → 0.031 · gov 0.226 → 0.089, J9 온도(T 2.0) 확인용 0.206 → 0.076 · gov 0.292 → 0.230, J6 · J7 은 보정 안 함(우연 수준 · 표본 부족). AUROC 는 보정 전후 같음. 자세한 것은 `report/Jev보정_평가보고서_20261216.md`.
- **경보가 났을 때:** PSI 경보는 보정표를 자동으로 바꾸지 않는다. 사람이 `eval jev-calib` 성적표로 ECE 가 실제로 나빠졌는지 확인한 뒤, 나빠졌을 때만 위 "모델 판이 바뀔 때" 와 같은 절차로 다시 만든다. 정기 점검은 주 1회 `eval jev-drift --days 7`.
- **아직:** 문턱 정책 값 확정(한 번에 하나씩 J9 → J2 → J6 → J7, 확인용 70% · gov 재평가)은 하지 않음 → `[jev.calibration].enabled = false`, `[jev.thresholds]` 주석은 "[제안]" 그대로.

---

## 12. 성능·운영

### 12.1 예상 지연 [27B 는 2026-12-01 측정값으로 다시 계산, 나머지는 제안]
> **[측정 2026-12-01, 3단계 complex 강제]** 평균 19.2초 · p90 30.0초 = Retrieve 0.55 + Analyze 1.0 + Summarize 2.3 (4B) + Reason 9.5 (27B, thinking 끔) + Generate 5.7. 라운드 1 이 84%. 아래 표의 complex 예측(≈ 25초)보다 짧다.
>
> **[측정 2026-12-01, 2단계 simple 고정]** 평균 6.4초 · p90 11.2초 = Retrieve 0.48 + Analyze 0.89 (Jev 11회, 묶음 2번) + Generate 5.1 (27B 입력 평균 1,447토큰 · 출력 70토큰). 아래 표의 simple 11초 예측보다 짧은 것은 근거가 평균 1,100토큰으로 적고 답이 짧아서다. 목표 p90 5초는 넘는다.

27B [측정]: 입력 처리 약 460 tok/s, 생성(MTP) 약 26~31 tok/s, 접두 캐시가 맞으면 입력 처리는 거의 0.

| 단계 | simple | complex |
|---|---|---|
| Analyze-Query (J0, J1) | 0.1초 | 0.1초 |
| Retrieve (임베딩 + MongoDB + 리랭크) | 0.4초 ([측정] 리랭커 ~0.35초, MongoDB 수 ms) | 0.4초 × 라운드 |
| Analyze (J2·J3 ~15회) | 0.5~1.0초 | 0.5~1.0초 × 라운드 |
| Summarize (절 ≤ 6, A30 4B 한 번에 배칭) | – | 2~4초 (27B 로 하면 노트 하나 8초 [측정]) |
| Aggregate (4B, 주제 묶기만) | – | 0~1초 |
| Reason (27B, thinking 끔, JSON ~300토큰) | – | 입력 2,000토큰 4.3초 + 출력 10초 ≈ **14초** (thinking 켜면 45~72초 [측정]) |
| Generate (27B, 근거 ≤ 3,000토큰 · 답 ~150토큰) | 입력 5~6초 + 출력 6초 ≈ **11초** | ≈ 12초 |
| Verify (J9 ≤ 8회) | 0.3초 | 0.3초 |

- **27B 의 입력 처리가 가장 크다.** simple 목표(p90 5초)는 근거 2,500토큰으로는 입력 처리만으로 넘는다. 줄이는 방법: ① simple 근거를 1,200토큰 이하로(입력 처리 ~2.6초) ② 지시문 · 이전 대화를 앞에 고정해 접두 캐시가 맞게 ③ 답 길이 상한 300토큰 ④ 9장 목표를 simple p90 8초 · complex p90 30초로 다시 정하는 것을 검토.
- Reason 은 thinking 을 끄고 계산은 앱이 다시 계산한다(4.5.1). Summarize · Aggregate 는 4B(A30)로 옮긴 것이 맞았다(27B 노트 하나 8초).

### 12.2 동시성
- Qwen 세마포어 2, Jev 서버는 배치 큐 하나. 동시 사용자 늘면 Qwen이 병목 → complex 경로 비율과 Summarize 호출이 용량을 정한다. 부하 시험(1·4·8명)으로 확인.

### 12.3 장애 처리 (degraded)
| 장애 | 동작 |
|---|---|
| Jev 다운 | 판단 없이 리랭커 상위 5 → simple 경로로 Generate (`degraded: "no_judge"`) |
| 리랭커 다운 | RRF 순서 그대로 |
| 임베딩 다운 | 전문 검색만 |
| MongoDB Search 인덱스 지연 | 막 색인한 문서는 `status: "indexing"` 표시 |
| Qwen 다운 | 503 + "답변 서버 점검 중" (판단만으로는 답하지 않음) |
| Qwen3.5-4B(A30) 다운 | Summarize · Aggregate 건너뛰고 원문 근거로 Reason · Generate (`degraded: "no_summarizer"`) |
| 파서 실패 | 문서 `failed`, 다음 문서 진행, 재시도 큐 |

### 12.4 보안
- ACL은 검색 필터로 강제(4.3.4). trace·로그에 근거 원문은 남기되 접근은 관리자만.
- 비밀값은 환경변수. 문서 원문은 외부로 나가지 않는다(모든 모델이 사내 장비).
- 실행 기록의 권한·개인정보 처리는 15.8.

---

## 13. 열린 질문
1. **임베딩·리랭커 위치:** A30 서버를 계속 쓸지, Mac에 올릴지(MLX 임베딩). 사용자 지정 목록에 없어 DecideRAG 구성(BGE-m3-ko · bge-reranker-v2-m3-ko)을 [제안]으로 넣었다.
2. **MongoDB 판:** 개발 환경(Atlas Local, MongoDB 9.0.8)에서 `$vectorSearch` · `lucene.korean` · `$rankFusion` · `$percentile` 동작 확인함(4.3.5). 남은 것: 운영(리눅스) 자체 설치 Community + mongot 구성과 안정성, 100만 청크 규모 메모리(스칼라 양자화 시 약 1GB+, HNSW 그래프 별도), 혼합 가중치 · 리랭커 유무(11.3).
3. ~~Jev Metal 빌드~~ → 2026-11-30 A30 배치로 결정해 필요 없어졌다. 남은 확인: Mac → A30 왕복을 포함한 질문당 판단 시간, Jev · 4B · 임베딩 · 리랭커가 한 GPU 를 함께 쓸 때 서로 느려지는 정도(부하 시험).
4. ~~Qwen3.8-27B-MTP 서빙~~ → 2026-12-01 확인: mlx_vlm 0.8.0 이 MTP 를 지원하고(`--draft-kind mtp`) 생성 1.5~1.9배, 입력 처리 ~460 tok/s, MTP 와 `response_format` 은 함께 못 씀(4.5.1). 남은 것: thinking 끔/짧은 예산의 Reason 품질 비교(11.3), 동시 요청 시 속도.
5. ~~struct_docparse macOS 릴리스~~ → pdfium · onnxruntime(OCR) · 배포 묶음 모두 2026-11-30 적용함(4.1). 남은 것은 파서 저장소 커밋과 정식 릴리스 묶음 만들기.
6. **계산 도구:** Reason의 `calc` 재확인을 넘어 안전한 계산 도구(사칙연산·날짜 계산 전용)를 도구 호출로 줄지.
7. **A30 메모리·4B 품질 (4.6):** 2026-11-30 사용량 5.6GB/24GB 확인함 — 지금 떠 있는 프로세스 2개의 정체 확인, Jev 를 Mac/A30 중 어디에 둘지, DecideRAG decide 를 다시 띄울지, W4A16 과 FP8 중 무엇을 쓸지, 4B 한국어 요약 품질(4.6.4 비교 실험).
8. **문턱값:** 9장 값은 DecideRAG(decide 모델) 경험치다. Jev 확률 분포에 맞게 보정용 30%로 다시 정한다.

---

## 14. 개발 단계 [제안]

| 단계 | 내용 | 끝났다고 볼 기준 |
|---|---|---|
| 0 | 환경: MongoDB(+mongot), A30 도커(Jev `agentic-jev` :18012 · Qwen3.5-4B `agentic-q35-4b` :18011), Qwen 27B MLX 서버, struct_docparse 라이브러리(macOS 빌드 또는 Linux 워커) | `/v1/health` 모두 정상, 각 모델 단건 지연 측정 — **완료 2026-12-01** (`doc/` MongoDB · Qwen · A30 측정 문서) |
| 1 | 색인: 파싱·청킹·임베딩 캐시·MongoDB 인덱스, 증분 색인 | DecideRAG 문서 세트 색인, 재색인 시 임베딩 0건 재계산 — **완료 2026-12-01**: 27문서 · 청크 2,290, 재색인 0.5초 · `--force` 임베딩 0건 (`doc/색인_1단계_20261201.md`) |
| 2 | 기본선: Retrieve → Analyze(J2) → Generate (= simple 경로) | 90문항 평가, DecideRAG 채택 구성과 비교 — **완료 2026-12-01**: AC **0.744** (DecideRAG 0.796), 답 있는데 거절 10%, 평균 6.4초 · p90 11.2초 (`doc/기본선_2단계_20261201.md`) |
| 3 | complex 경로: Summarize · Aggregate(J5) · Reason(J6, thinking) · 되돌이 | 11.3-1 경로 비교 — **완료 2026-12-01**: complex 강제 AC 0.735 vs simple 0.744 (차이 없음, 추론은 +0.068 [−0.015, +0.160]), 평균 19.2초 · p90 30.0초 (`doc/complex_3단계_20261201.md`) |
| 4 | Adaptive 라우팅(J0, J1, J4) + Verify(J9) | auto가 complex와 정답률 같고 p90 단축 — **완료 2026-12-01**: auto AC **0.756** (complex 0.735 · simple 0.744), p90 23.5초 (complex 29.9초), 거절 7.8% (`doc/adaptive_4단계_20261201.md`) |
| 5 | 문턱값 보정, ablation(11.3-2~5) | 11.2 목표 대비 보고 — **완료 2026-12-01**: J2 문구 보정으로 auto AC **0.766**, 단어 불일치 최종 근거 0.741. 단계 제거 실험에서 어느 단계도 정답률 0.01 넘게 기여하지 않음, 27B 추론을 빼면 p90 26.7 → 16.2초. 11.2 목표 8개 중 2개 충족 (`doc/보정_5단계_20261201.md`) |
| 6 | API·스트리밍·ACL·부하 시험·장애 시험 | 12장 항목 확인 |
| 6+ | 기록 조회 API · CLI · HTML 보고서 · 보존 기간 · 개인정보 가리기 (15장) | 관리자 조회·통계 확인, MongoDB 장애 시 JSONL 예비 후 재적재 |

- **블록 구조(16장)는 1단계부터 적용한다.** 1단계에 `arag_core`(계약 · 포트)와 어댑터를 먼저 만들고, 2단계부터 블록을 하나씩 더한다. 계약은 4단계 끝에 `/1` 로 고정한다(16.8).
- **기록(15장)의 Recorder · Writer 는 1단계부터 함께 만든다.** 2~5단계의 측정과 비교 실험이 모두 이 기록에서 나오기 때문이다. 조회 API·화면만 6단계 뒤로 둔다.

---

## 15. 실행 기록과 조회 (관측성) [검토 2026-11-30]

### 15.1 왜 필요한가 — 무엇에 쓰나
| 쓰임 | 필요한 기록 |
|---|---|
| 느린 질문 찾기 · 병목 단계 찾기 | 단계·모델 호출마다 처리시간, **대기시간(세마포어·서버 큐)과 실제 처리시간을 따로** |
| 틀린 답의 원인 찾기 | 검색된 청크 · Jev 확률 · 버린 근거 · 요약 노트 · 추론 JSON · 최종 프롬프트에 들어간 근거 |
| 문턱값·경로 보정 (11장) | J0~J9 확률과 그 결과(경로, 충분 판정)를 질문별로 |
| 운영 통계 | 날짜·경로·단계별 p50/p90/p99, 호출 수, 토큰, 오류·degraded 비율 |
| "문서에 없음" 질문 수집 · 평가셋 보강 | `sufficient: false` · 거절 답변 · 사용자 피드백 |
| 설정 바꾼 뒤 비교 · 재현 | 질문 당시 설정 해시 · 모델 이름 · 파서 판 · 프롬프트 판 |
| 색인 문제 찾기 | 문서별 파싱 반환 코드 · OCR 쪽수 · 청크 수 · 단계별 시간 |

DecideRAG 는 날짜별 JSONL 파일(`tracelog.py`)에 질문 단위로 남겼다. 파일은 grep 은 쉬워도 "지난주 complex 경로의 Summarize p90" 같은 조회가 어렵다. **AgenticRAG 는 MongoDB 에 구조화해 저장하고, JSONL 은 예비(장애 시)로만 쓴다.** 이미 MongoDB 를 운영하므로 새 시스템이 늘지 않는다.

### 15.2 구조 — run · span

```text
run  (질문 1건)
 ├─ span analyze_query          12ms
 │   ├─ span jev.J0              4ms
 │   └─ span jev.J1              5ms
 ├─ span round[0]
 │   ├─ span retrieve           410ms
 │   │   ├─ span embed.query     35ms
 │   │   ├─ span mongo.search   120ms
 │   │   └─ span rerank         240ms
 │   ├─ span analyze            620ms   (jev.J2 ×10, jev.J3 ×5, expand)
 │   ├─ span summarize         2.4s     (qwen_small ×5, 병렬)
 │   ├─ span aggregate          0.6s
 │   └─ span reason             6.1s    (jev.J6, qwen_large thinking)
 ├─ span generate              3.2s
 └─ span verify                 0.3s
```
- OpenTelemetry 의 trace/span 모양을 따른다(`run_id` = trace id). 나중에 Jaeger · Tempo 로 보내고 싶으면 내보내기만 붙이면 된다.
- 시간은 `time.perf_counter_ns()` 로 잰다(시계 보정에 흔들리지 않음). 시작 시각은 UTC `datetime`.
- 모델 호출 span 은 **`wait_ms`(세마포어·큐 대기) · `service_ms`(요청~응답) · 서버가 알려 준 값(`usage` 토큰, vLLM/MLX `timings`)** 을 함께 남긴다. A30 한 장을 Jev·4B·임베딩·리랭커가 함께 쓰므로 "느린 이유가 대기인지 계산인지" 를 가려야 한다.
- 모델 서버로 보내는 요청에 헤더 `X-Run-Id` 를 붙여 서버 로그와 맞춰 볼 수 있게 한다.

### 15.3 저장소 — MongoDB 별도 DB `agentic_rag_obs`
서비스 데이터(`agentic_rag`)와 DB 를 나눈다. 기록이 많이 쌓여도 검색 인덱스·백업에 영향이 없고, 보존 기간·권한을 따로 준다.

```js
// runs — 질문 1건
{ _id: "r_20261130_8f3a…",          // run_id (ULID: 시간순 정렬됨)
  created_at: ISODate(), finished_at: ISODate(), status: "ok" | "error" | "timeout",
  conv_id: "c_…", turn: 3,
  user: { id: "u123", groups: ["hr", "all"] },
  question: "부장이 출장 갈 때 숙박비 한도는?", query: "…", rewritten: null,
  mode: "auto", qtype: "단일사실", route: "simple", route_upgraded: false,
  rounds: 1, sufficient: true, refused: false, degraded: [],
  answer: "…", citations: [{ eid: "E1", doc_id, chunk_ids: ["…:12"], page_from, page_to }],
  conflicts: [],
  timings_ms: { total: 4120, analyze_query: 12, retrieve: 410, analyze: 620, summarize: 0,
                aggregate: 0, reason: 85, generate: 2900, verify: 290 },
  counts: { jev: 18, qwen_large: 1, qwen_small: 0, embed: 1, rerank: 1, mongo: 1,
            tokens_in_large: 2410, tokens_out_large: 160, tokens_in_small: 0, tokens_out_small: 0 },
  versions: { app: "0.1.0", config_hash: "a91c…", prompts: "p3",
              models: { jev: "jev-v4-q4_k_m", large: "Qwen3.8-27B-4bit+MTP",
                        small: "qwen3.5-4b-w4a16", embed: "bge-m3-ko", rerank: "bge-reranker-v2-m3-ko" },
              parser: "struct_docparse 0.5.0", chunk_version: 2, chunk_format: "md" },
  feedback: null,                    // { score: -1|1, comment, at }
  level: "summary" }                 // 이 run 을 기록한 수준 (15.4)

// spans — 단계·호출 1건
{ _id: "s_…", run_id: "r_…", parent_id: "s_…" | null, round: 0,
  stage: "analyze", name: "jev.J2", kind: "model" | "db" | "stage" | "rule",
  started_at: ISODate(), duration_ms: 31.4, wait_ms: 2.0, service_ms: 29.4,
  status: "ok" | "error" | "timeout" | "skipped", error: null, retries: 0,
  target: { service: "jev", url: "10.10.4.10:18012", model: "jev-v4-q4_k_m" },
  input:  { chunk_id: "d_3f2a…:12", chunk_hash: "ea50b4…", tokens: 812 },
  output: { p_true: 0.93, decision: "keep" } }

// span_payloads — 전체 프롬프트·응답 (level = "full" 일 때만, 짧게 보존)
{ _id: "s_…", run_id: "r_…", created_at: ISODate(),
  request: { messages: [...] } , response: { text: "…", raw: {...} } }

// stage_metrics — 시계열 컬렉션 (통계·대시보드용, span 에서 같이 씀)
db.createCollection("stage_metrics", { timeseries: { timeField: "ts", metaField: "m", granularity: "minutes" },
                                       expireAfterSeconds: 34560000 })   // 400일
{ ts: ISODate(), m: { stage: "summarize", name: "qwen_small.summarize", route: "complex", status: "ok" },
  duration_ms: 1830, wait_ms: 40, tokens_in: 1210, tokens_out: 190 }

// index_jobs / index_events — 색인 기록
{ _id: "j_…", started_at, finished_at, paths: 1520, ok: 1490, failed: 12, skipped: 18,
  timings_ms: { parse: …, embed: …, write: … }, embed_cache_hits: 40210, embed_new: 3120 }
{ job_id: "j_…", doc_id: "d_…", path: "…", status: "ok" | "failed" | "partial" | "skipped",
  sdp_rc: 0, sdp_error: null, format: "pdf", pages: 42, ocr_pages: 7, blocks: 830, chunks: 191,
  timings_ms: { parse: 5210, ocr: 3900, chunk: 40, embed: 2100, write: 180 }, at: ISODate() }
```

**단계별로 남기는 내용 (`summary` 수준)**

| 단계 | output 에 남기는 것 |
|---|---|
| analyze_query | J0·J1 확률, 정한 유형, 재작성 질의 |
| retrieve | 질의별 후보 청크 id · RRF 순위 · 리랭커 점수 상위 30, `body_hash` 로 합친 청크 |
| analyze | 청크별 J2·J3 확률과 keep/drop, 부모 절로 넓힌 결과(eid → chunk id 목록, 토큰), J4 → 경로 |
| summarize | 근거별 노트 JSON 전체, quote · 숫자 검증에서 버린 fact 와 이유 |
| aggregate | 주제 묶기 결과(fact 번호), J5 쌍별 확률, 상충 목록 |
| reason | J6·J7 확률, 추론 JSON(결론·missing·plan, `calc` 재계산 결과), thinking 글은 `full` 수준에서만 |
| replan | 하위 질의, J8 문서 확률 |
| generate | 근거 eid 목록·토큰 수, 답변, 지운 인용 번호, 재생성 여부 |
| verify | 문장별 J9 확률, 지운 문장 |

- 근거 원문은 span 에 복사하지 않는다. **청크 id + `hash`** 만 남긴다(재색인해도 `hash` 로 당시 글과 같은지 알 수 있다). 조회 화면은 지금 `chunks` 에서 글을 끌어와 보여 주고, `hash` 가 다르면 "그 뒤 문서가 바뀜" 으로 표시한다.

### 15.4 기록 수준 · 보존 기간 · 크기

| 수준 | 남기는 것 | 기본 보존 | 질문당 크기 [추정] |
|---|---|---|---|
| `off` | runs 만 (답변·시간·호출 수) | 180일 | ~3KB |
| **`summary` (기본)** | runs + spans (15.3 표) + stage_metrics | runs·spans 180일, metrics 400일 | simple ~15KB · complex ~60KB |
| `full` | + span_payloads (전체 프롬프트·응답·thinking) | 14일 | + 50~200KB |

- 보존은 `created_at` TTL 인덱스로 MongoDB 가 알아서 지운다. `feedback` 이 달린 run 과 평가 실행(`mode` 를 강제한 run)은 `keep: true` 로 TTL 대상에서 뺀다(TTL 인덱스에 `partialFilterExpression: {keep: {$ne: true}}`).
- `full` 은 설정으로 전체를 켜거나, **요청마다** `debug: true`(관리자만) 또는 **표본 비율** `sample_full = 0.02` 로 켠다. 오류·timeout·Verify 실패 run 은 자동으로 `full`.
- 크기 예: 하루 1,000질문, complex 30% → 약 30MB/일 → 180일 약 5.4GB(+ 인덱스). 질문 수가 10배면 54GB 이므로 그때는 spans 보존을 90일로 줄이거나 `summary` 의 retrieve 후보를 상위 10으로 줄인다.

### 15.5 쓰기 방식 — 답변을 느리게 하지 않는다
1. 요청 처리 중에는 메모리의 `Recorder` 에 span 을 쌓기만 한다(`contextvars` 로 run 을 따라감).
2. 답변을 돌려준 뒤 비동기 큐에 넘긴다. 별도 작업자가 **1초마다 또는 200건마다 `insert_many(ordered=False)`**, 쓰기 확인 `w=1`.
3. MongoDB 가 안 되면 `logs/obs-YYYYMMDD.jsonl` 에 같은 문서를 줄 단위로 쓰고, 다시 연결되면 `agentic-rag obs replay-spool` 로 넣는다. 큐가 1만 건을 넘으면 `summary` → `off` 로 낮춰 메모리를 지킨다.
4. 서비스 표준 출력에는 run 하나당 **한 줄 JSON 요약**(run_id · route · total_ms · status)을 남긴다. 컨테이너 로그 수집기와 맞추기 위해서다.
5. 기록 실패가 답변 실패가 되지 않는다(모든 예외를 삼키고 카운터만 올림, `/v1/health` 에 `obs_dropped` 표시).

### 15.6 인덱스

```js
db.runs.createIndex({ created_at: -1 })
db.runs.createIndex({ created_at: 1 }, { expireAfterSeconds: 15552000,               // 180일
                                         partialFilterExpression: { keep: { $ne: true } } })
db.runs.createIndex({ "user.id": 1, created_at: -1 })
db.runs.createIndex({ conv_id: 1, turn: 1 })
db.runs.createIndex({ route: 1, status: 1, created_at: -1 })
db.runs.createIndex({ sufficient: 1, refused: 1, created_at: -1 })
db.runs.createIndex({ "timings_ms.total": -1, created_at: -1 })
db.runs.createIndex({ question: "text" })                                            // 질문 글 검색
db.spans.createIndex({ run_id: 1, started_at: 1 })
db.spans.createIndex({ stage: 1, name: 1, started_at: -1 })
db.spans.createIndex({ started_at: 1 }, { expireAfterSeconds: 15552000 })
db.span_payloads.createIndex({ created_at: 1 }, { expireAfterSeconds: 1209600 })     // 14일
db.index_events.createIndex({ job_id: 1, status: 1 })
db.index_events.createIndex({ doc_id: 1, at: -1 })
```
- `$text` 대신 한국어 검색이 필요하면 `runs` 에도 Atlas Search 인덱스(`lucene.korean`)를 둔다 [선택].

### 15.7 조회

**HTTP API (관리자 권한 `obs:read`)**
```
GET  /v1/admin/runs?from=&to=&route=&status=&user=&min_ms=&sufficient=false&refused=true&q=숙박비&limit=50&after=
GET  /v1/admin/runs/{run_id}                 # run + span 트리(폭포 그림용 시작·길이) + 근거 청크 글
GET  /v1/admin/runs/{run_id}/payloads        # full 수준일 때 프롬프트·응답 (권한 obs:payload)
GET  /v1/admin/stats?from=&to=&group_by=stage|name|route|day&metric=duration_ms|wait_ms|tokens_in
                                             # 건수 · 평균 · p50/p90/p99 · 오류율
GET  /v1/admin/index-jobs?from=&to=          # 색인 작업 목록
GET  /v1/admin/index-jobs/{job_id}/events?status=failed
POST /v1/runs/{run_id}/feedback  { "score": -1, "comment": "금액이 틀림" }   # 사용자 본인 run 만
```
- 통계는 `stage_metrics` 를 `$group` + `$percentile`(MongoDB 7.0+, `method: "approximate"`)로 계산한다.

```js
db.stage_metrics.aggregate([
  { $match: { ts: { $gte: from, $lt: to }, "m.route": "complex" } },
  { $group: { _id: { stage: "$m.stage", name: "$m.name" }, n: { $sum: 1 },
              avg: { $avg: "$duration_ms" }, wait_avg: { $avg: "$wait_ms" },
              p: { $percentile: { input: "$duration_ms", p: [0.5, 0.9, 0.99], method: "approximate" } } } },
  { $sort: { "p.1": -1 } }
])
```

**CLI**
```bash
agentic-rag obs show r_20261130_8f3a…            # 단계별 시간 표 + 판단 확률 + 근거
agentic-rag obs slow --since 7d --top 20         # 가장 느린 run
agentic-rag obs stats --since 7d --by stage      # 단계별 p50/p90/p99
agentic-rag obs export --since 30d --where 'sufficient=false' --out unanswered.jsonl   # 평가셋 후보
agentic-rag obs replay r_… --config config.new.toml   # 같은 질문을 새 설정으로 다시 돌려 나란히 비교
```

**화면:** 웹 UI 는 1.2 범위 밖이라 1차에는 만들지 않는다. 대신 `obs stats` 결과로 Decide 벤치처럼 **정적 HTML 보고서**(`report.html`)를 만들고, 필요해지면 Grafana(MongoDB 데이터 소스)나 run 상세 화면을 붙인다.

### 15.8 보안·개인정보
- 질문·답변·근거에는 회사 문서 내용과 개인정보가 들어간다. 관측 DB 는 서비스 계정과 **관리자만** 읽는다. `obs:payload`(전체 프롬프트)는 더 좁게 준다.
- 관리자 화면에서 근거 글을 보여 줄 때도 **조회하는 관리자의 ACL** 로 다시 거른다. 권한 없는 문서는 id·제목만 보인다.
- 저장 전에 질문·답변의 주민등록번호 · 휴대전화 · 카드번호 모양을 정규식으로 가린다(`mask_pii = true`).
- 사용자 id 는 그대로 남긴다(본인 피드백·감사 추적에 필요). 익명화가 필요하면 `user_hash = sha256(salt + id)` 로 바꾸는 설정을 둔다.
- 비밀값(API 키·토큰)은 어떤 수준에서도 기록하지 않는다(요청 헤더는 남기지 않음).

### 15.9 평가와의 연결 (11장)
- 평가 실행도 같은 기록을 쓴다(`runs.eval = {set: "evalset_v2", item: 37, config: "…"}`, `keep: true`). 11.3 비교 실험의 단계별 시간·호출 수를 따로 재지 않아도 `obs stats --where eval.config=…` 로 바로 나온다.
- 문턱값 보정(11.1): 보정용 30% 문항의 J2·J4·J6 확률을 spans 에서 꺼내 정답 여부와 맞춰 곡선을 그린다.

### 15.10 표준 관측 내보내기 — OpenTelemetry [추가 2026-12-16, AR-005]
- **방식**: 기록기 포트에 사본을 덧붙인다. `TeeRecorder(primary=MongoRecorder, otel=OtelRecorder)` — MongoDB 기록(15.2~15.7)은 그대로이고, 같은 run · span 을 OTLP HTTP 로 내보낸다(`arag_adapters/otel.py`). 블록 코드는 바꾸지 않는다.
- **대응**: run 1건 = trace 1개(뿌리 span `arag.<kind>`), 단계 · 모델 호출 span = 자식 span(이름 · 부모 관계 · 시간이 spans 와 같음). 모든 span 에 `arag.run_id` 를 넣어 `runs._id` 와 교차 조회한다.
- **속성**: `span.set(**fields)` 를 `arag.<키>` 로 펼친다(dict 는 한 단계, 목록은 개수). 원문(질문 · 답 · 프롬프트 · 질의 · 문장 목록)은 `[obs].level = "full"` 일 때만, 값마다 4KB 로 자른다(15.8). `level = "off"` 면 뿌리 span 만.
- **쓰기**: BatchSpanProcessor(별도 스레드, 대기 상한 16384) — 답변 경로는 큐에 넣기만 한다(15.5 와 같은 원칙). 수신기가 죽으면 경고 한 줄 + 실패 카운터, 닫을 때 남은 것은 버린다. 측정: 질문당 기록 부담 p50 0.10 → 0.46ms.
- **설정**: `[obs.otel] enabled · endpoint · service_name · headers`(기본 끔, 외부 기본 주소 없음). 꺼져 있으면 opentelemetry 를 import 하지 않는다(선택 설치).
- **화면**: 만들지 않는다. 개발용 `docker/otel/` 의 Jaeger 올인원(화면 16686 · OTLP 4318)과 선택 Collector(4319 → debug 로그 + Jaeger), 운영은 고객사 추적 도구(Langfuse 는 OTLP 주소 + Basic 인증 머리글). 자체 화면은 AR-006.
- **RAGAS(11장 참고 지표)**: `eval run` 이 결과 줄에 근거 글을 저장하고, 평가 뒤 `eval ragas` 가 답변 모델과 다른 로컬 채점 모델로 context precision · recall · faithfulness 를 계산한다(`arag_app/ragas_eval.py`). 채점 중에는 채점 서버 · `[embed]` 밖 연결을 소켓 단계에서 막는다.

---

## 16. 단계 블록화 — 레고처럼 떼어 쓰기 [검토 2026-11-30]

### 16.1 결론
**가능하고, 처음부터 이렇게 만드는 것을 권한다.** 파서처럼 DLL(C ABI)까지 갈 필요는 없고, 같은 원리 — **입출력 계약은 고정하고 안쪽은 숨긴다** — 를 파이썬 패키지 단위로 적용한다.
- 단계마다 **독립 패키지**(`arag_analyze`, `arag_summarize` …)로 만든다. 블록끼리는 서로 import 하지 않는다.
- 블록 사이는 **JSON 으로 직렬화되는 계약(스키마)** 만 오간다. 모델 · DB 는 블록이 직접 부르지 않고 **포트(인터페이스)** 로 주입받는다.
- 그래서 한 블록만 떼어 다른 프로젝트(DecideRAG · SimpleRAG · 문서 요약 도구 등)에 붙이거나, 다른 언어에서 CLI · HTTP 로 부를 수 있다.
- 비용: 처음 개발량이 약 15~20% 늘어난다 [추정](계약 정의 · 어댑터 · 블록별 시험). 실행 부담은 JSON 변환 정도라 LLM 호출 시간에 비하면 무시할 만하다.

### 16.2 지금 설계에서 블록끼리 묶여 있는 곳과 푸는 방법
| 묶임 | 지금 (6 · 7 · 10장) | 푸는 방법 |
|---|---|---|
| 공유 상태 | 모든 단계가 `AgentState` 하나를 읽고 쓴다 | 블록은 **자기 입력 → 자기 출력** 만 다루는 순수 함수. `AgentState` 는 조립기(orchestrator)만 가진다 |
| 모델 직접 호출 | 단계 안에서 `JevClient` · `QwenClient` 를 만든다 | `Decider` · `LLM` · `Embedder` · `Reranker` · `SearchStore` · `ChunkStore` **포트**로 받는다. Jev 대신 decide · Qwen 로짓, Qwen 대신 Claude · vLLM 등으로 바꿔 끼울 수 있다 |
| 전역 설정 | 단계가 `config.toml` 을 읽는다 | 블록마다 자기 설정 클래스(기본값 내장). 파일을 읽는 것은 조립기 |
| 전역 기록 | `obs.recorder` 를 직접 쓴다 | `Recorder` 포트. 기본은 아무것도 안 하는 `NoopRecorder` — 떼어 가도 MongoDB 가 없어도 된다 |
| 프롬프트 | `agent/prompts/` 한 폴더 | 블록 패키지 안에 넣고, 설정으로 바꿔 끼울 수 있게 |
| 근거 번호(eid) | 상태 안에서 암묵적으로 이어짐 | 계약 필드로 명시(`Evidence.eid`, `Note.eid`, `Citation.eid`) |

### 16.3 블록 목록과 계약

| 블록 | 입력 | 출력 | 필요한 포트 (없으면) |
|---|---|---|---|
| **QueryAnalyze** | `question`, `history` | `qtype`, `chitchat_p`, `query`, `rewritten` | Decider (규칙만), LLM (재작성 생략) |
| **Retrieve** | `queries[]`, `filters`(ACL · doc_id), `top_k` | `hits[]: ChunkRef`(id · text · 점수 · hash) | Embedder · SearchStore (필수), Reranker (RRF 순서) |
| **Analyze** | `question`, `hits[]` | `kept[]`, `dropped[]`(+확률 · 이유), `evidence[]: Evidence`, `route_hint` | Decider (필수), ChunkStore (부모 넓히기 생략) |
| **Summarize** | `question`, `evidence[]` | `notes[]: Note`(facts · quote · conditions · numbers), `rejected[]` | LLM (필수) — quote · 숫자 검증은 블록 안 규칙 |
| **Aggregate** | `question`, `notes[]` | `topics[]`, `conflicts[]` | Decider (상충 판정 생략), LLM (규칙 묶기만) |
| **Reason** | `question`, `evidence[]` 또는 `aggregate` | `sufficient`, `p`, `conclusions[]`, `missing[]`, `plan` | Decider (필수), LLM (thinking 추론 생략) |
| **Generate** | `question`, `history`, `evidence[]`, `reasoning?` | `answer`, `citations[]`, `removed_citations[]` | LLM (필수) |
| **Verify** | `answer`, `citations[]`, `evidence[]` | `sentences[]`(문장 · p · 통과), `verdict` | Decider (필수) |
| **Replan** | `question`, `missing[]`, `doc_cards[]` | `queries[]`, `doc_filter[]` | Decider (문서 좁히기 생략) |

- **"없으면" 열이 중요하다.** 포트가 빠져도 그 기능만 줄어들 뿐 블록은 돈다. 예: Aggregate 를 LLM 없이 쓰면 규칙 병합만 한다.
- 모든 계약은 `schema` 필드에 이름과 판을 단다(예: `"arag.evidence/1"`). 필드를 더하는 것은 같은 판, 빼거나 뜻을 바꾸면 판을 올린다 — 파서의 `blocks_version` · `chunk_version` 과 같은 규칙.

```python
# arag_core/contracts.py — 모든 블록이 공유하는 유일한 의존
class Evidence(BaseModel):            # pydantic v2, JSON 직렬화
    schema_: Literal["arag.evidence/1"] = Field("arag.evidence/1", alias="schema")
    eid: str; doc_id: str; doc_title: str; section_id: int | None
    path: list[str]; page_from: int | None; page_to: int | None
    chunk_ids: list[str]; text: str; text_format: Literal["md", "text"] = "md"
    rel: float | None = None

# arag_core/ports.py — 블록이 바깥과 이야기하는 유일한 길
class Decider(Protocol):
    async def yesno(self, state: str, question: str) -> float: ...
    async def choice(self, state: str, question: str, options: dict[str, str]) -> dict[str, float]: ...
class LLM(Protocol):
    async def chat(self, messages: list[dict], *, max_tokens: int, json_schema: dict | None = None,
                   thinking: bool = False) -> LLMResult: ...

# arag_summarize/block.py — 블록 하나의 모양 (다른 블록도 같다)
class Summarize:
    def __init__(self, llm: LLM, cfg: SummarizeConfig = SummarizeConfig(), recorder: Recorder = NOOP): ...
    async def run(self, inp: SummarizeInput) -> SummarizeOutput: ...
    def run_sync(self, inp): ...          # asyncio 를 안 쓰는 쪽을 위해
```

### 16.4 블록 하나가 갖추는 것 (파서 DLL 과 맞대어)
| 파서 DLL 에서 | 블록에서 |
|---|---|
| C ABI (`sdp_parse`) | `Block.run(Input) -> Output` + JSON 계약 |
| `struct_docparse.h` | `arag_core.contracts` 의 pydantic 모델 + 내보낸 JSON Schema(`schemas/*.json`) |
| `sdp` 시험 CLI | `python -m arag_summarize --in in.json --out out.json [--config x.toml]` |
| 언어별 바인딩 | 파이썬은 import, 다른 언어는 **블록 HTTP 서버** `arag-serve summarize --port 18101`(FastAPI, `POST /run`) |
| 반환 코드 · `sdp_last_error` | 출력의 `status`(`ok` · `degraded` · `error`) · `error` · `degraded[]`. 잘못된 입력만 예외(`ContractError`) |
| `sdp_version` · ABI 확인 | `Block.info()` → 블록 판 · 계약 판 · 필요한 포트 |
| 기본값 옵션 JSON | 블록 설정 클래스(기본값 내장, 모르는 키는 거절) |

### 16.5 패키지 구성
```
AgenticRAG/
├─ packages/
│  ├─ arag_core/          # 계약(contracts) · 포트(ports) · 오류 · NoopRecorder · JSON Schema 내보내기 — 의존: pydantic 만
│  ├─ arag_query/         # QueryAnalyze 블록
│  ├─ arag_retrieve/      # Retrieve 블록
│  ├─ arag_analyze/       # Analyze 블록 (+ 부모 넓히기)
│  ├─ arag_summarize/     # Summarize 블록 (+ quote · 숫자 검증)
│  ├─ arag_aggregate/     # Aggregate 블록
│  ├─ arag_reason/        # Reason 블록 (+ 계산 재확인)
│  ├─ arag_generate/      # Generate 블록 (+ 인용 후처리)
│  ├─ arag_verify/        # Verify 블록
│  ├─ arag_replan/        # Replan 블록
│  ├─ arag_adapters/      # 포트 구현: JevHttpDecider · OpenAICompatLLM(MLX · vLLM) · BgeEmbedder · VllmReranker
│  │                      #           MongoSearchStore · MongoChunkStore · MongoRecorder(15장)
│  ├─ arag_parse/         # struct_docparse 래퍼 · 색인 (4.1 · 4.2)
│  ├─ arag_okf/           # [bong][2026-12-10] OKF 번들 — okfdll(DLL 연결) · model(Bundle · Concept) · export(펼치기)
│  │                      #           · indexer(OkfIndexer) · navigate(okf_nav). 번들 읽기 · 만들기는 OKF-WikiBuilder DLL (3.3)
│  └─ arag_app/           # 조립기(loop · 경로 선택 · 상한) · API 서버 · CLI · 평가
└─ ...
```
- 각 블록 패키지는 `arag_core` **하나에만** 의존한다(시험으로 강제: 블록 import 그래프 검사).
- `arag_adapters` 만 httpx · pymongo 등 바깥 라이브러리를 안다. 블록을 떼어 갈 때는 블록 + `arag_core` + 필요한 어댑터만 가져간다.
- 같은 저장소(모노레포)에서 `pip install -e packages/arag_summarize` 처럼 따로 설치된다. 버전은 블록마다 따로 매긴다.
- 지금 10장의 `src/agentic_rag/agent/*.py` 는 이 구조로 바뀐다(10장 참고).

### 16.6 조립 — 같은 블록, 다른 조합
조립기는 블록을 이어 붙이는 얇은 코드다. 7장 루프도 하나의 조립 예일 뿐이다.

```python
# arag_app/recipes.py
async def simple(q, ports):            # 5장 simple 경로
    r  = await Retrieve(ports.embed, ports.search, ports.rerank).run(RetrieveInput(queries=[q.query], filters=q.acl))
    a  = await Analyze(ports.jev, ports.chunks).run(AnalyzeInput(question=q.text, hits=r.hits))
    return await Generate(ports.qwen_large).run(GenerateInput(question=q.text, evidence=a.evidence))

async def complex_(q, ports):          # 5장 complex 경로 (되돌이는 조립기가 돈다)
    ...
```

**떼어 쓰는 예**
| 쓰는 곳 | 가져가는 블록 | 포트 |
|---|---|---|
| DecideRAG 에 근거 검증 붙이기 | Verify | Decider = 기존 kanana decide 어댑터 |
| SimpleRAG 검색 결과 거르기 | Analyze (부모 넓히기 없이) | Decider = Jev |
| 문서 여러 개 요약 · 비교 도구 (검색 없음) | Summarize → Aggregate | LLM = Qwen3.5-4B, Decider = Jev(상충) |
| 다른 에이전트 프레임워크(LangGraph 등) | 블록마다 노드 하나로 감싸기 | 그대로 |
| 사내 Java 시스템 | 블록 HTTP 서버(`arag-serve`) | JSON 으로 호출 |

### 16.7 시험
- **블록 단위 시험:** 가짜 포트(`FakeDecider` 는 정해 둔 확률, `FakeLLM` 은 정해 둔 응답)로 블록만 돌린다. 모델 서버 없이 CI 에서 돈다.
- **계약 시험:** 블록 출력이 JSON Schema 를 지키는지, 이전 판 입력 예시(`tests/contracts/*.json`)를 여전히 받는지.
- **독립성 시험:** 블록 패키지가 `arag_core` 밖을 import 하지 않는지(import 그래프 검사).
- **골든 시험:** 평가셋 일부 문항의 블록 입력 · 출력을 저장해 두고 프롬프트 · 모델을 바꿨을 때 차이를 본다. 15장 기록(spans)의 `input` · `output` 이 곧 블록 계약이므로 운영 기록에서 바로 골든 데이터를 뽑을 수 있다.

### 16.8 주의
- **계약을 너무 일찍 굳히지 않는다.** 1~3단계 동안은 `/0` 판(바뀔 수 있음)으로 두고, 4단계 끝에 `/1` 로 고정한다.
- **블록을 너무 잘게 나누지 않는다.** 판단 하나(J2 등)마다 블록을 만들면 조립이 오히려 복잡해진다. 단위는 16.3 의 9개.
- **성능:** 블록 사이를 HTTP 로 잇는 것은 다른 언어에서 쓸 때만이다. AgenticRAG 안에서는 같은 프로세스 안 함수 호출로 잇는다(직렬화 없음).
- **조립기에만 있는 규칙**(경로 선택 5장, 상한 7장, 경로 올리기)은 블록에 넣지 않는다. 블록은 "무엇을 할지" 가 아니라 "주어진 것을 어떻게 할지" 만 안다.
