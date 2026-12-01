# AgenticRAG 온톨로지 통합 설계서

- 작성일: 2026-12-01
- 앞선 문서
  - `Plan/AgenticRAG_설계서_20261130.md`: 본 설계. 3장 구조, 6장 단계, 11장 평가, 16장 블록을 따른다.
  - `Plan/AgenticRAG_정답률개선_설계서_20261201.md`: 4장 실험 절차와 채택 규칙을 그대로 쓴다.
  - `Plan/온톨로지RAG_PoC_설계_20261201.md`: 규정 온톨로지 스키마의 근거와 평가셋 설명.
  - `Plan/ontology/regulation_schema.yaml`: 클래스 10개, 관계 20개.
- 지금 운영 기준선: `r5base`(auto 경로). AC 0.797, 답 있는데 거절 3.3%, p90 21.0초 (`doc/정답률개선_5회차_20261201.md` 6.2).
- 표기: **[측정]**은 잰 값, **[제안]**은 아직 만들지 않은 설계, **[추정]**은 근거가 약한 예상이다.

---

## 1. 목표와 범위

### 1.1 목표
1. 사내 규정에서 **온톨로지(지식 그래프)를 자동으로 만들고**, MongoDB에 저장한다.
2. 질의 때 그래프에서 찾은 **구조화 사실과 그 출처 원문**을 지금의 근거(Evidence)에 더한다.
3. 지금 구조가 약한 질문 유형의 정답률을 올린다: 다중 홉, 열거, 버전·시점, 규정 상충, 계산.
4. 위 효과를 **같은 조건의 기준선과 비교해서** 잰다. 기준선을 먼저 잰다(9장).

### 1.2 원칙
- **기존 경로를 바꾸지 않는다.** 그래프는 `[graph] enabled = false`가 기본이고, 켜면 근거가 늘어나는 방식으로만 끼어든다. 꺼 두면 지금 결과와 같아야 한다.
- **블록 구조를 지킨다**(본 설계서 16장). 새 블록 2개(`arag_extract`, `arag_graph`)는 `arag_core`에만 의존하고, DB는 새 포트(`GraphStore`)로 받는다.
- **LLM이 쿼리를 쓰지 않는다.** Text2Cypher 같은 자유 쿼리 생성은 하지 않는다. 그래프 조회는 정해진 몇 가지 탐색 틀로만 한다(6.3).
- **모든 사실에는 원문 인용이 붙는다.** 인용문이 원문 청크에 없으면 그 사실은 저장하지 않는다. 질의 때도 사실과 함께 출처 원문을 근거로 넣는다. 원문과 다르면 원문을 따른다.

### 1.3 범위 밖 (이번 판)
- 방해 문서(`dataset/doc1`, 공공기관 문서)와 PDF·PPTX 매뉴얼(D03, D14~D18)에서는 추출하지 않는다. 사내 규정 16개만 대상이다.
- OWL 추론과 RDF 저장소. 그래프는 MongoDB 컬렉션 2개로 충분하다(PoC 설계 문서의 검토 결과).
- 사용자가 그래프를 직접 고치는 화면. 검수는 파일(JSONL)로 한다.

---

## 2. 전체 구조

```mermaid
flowchart TD
    subgraph 색인["색인 (오프라인)"]
        F[문서 폴더] --> P[파싱 + 청킹]
        P --> M[(MongoDB<br>documents · sections · chunks)]
        M --> X["[새] onto build<br>절 단위 추출 (Extract 블록)"]
        X --> QV[인용문 검증<br>원문에 없으면 버림]
        QV --> NM[별칭 정규화 · 엔티티 병합]
        NM --> VL[스키마 검증 · 버전 연결<br>SUPERSEDES · CORRESPONDS_TO]
        VL --> CF[상충 찾기<br>OVERLAPS_WITH 끼리 값 비교 → CONFLICTS_WITH]
        CF --> KG[(MongoDB<br>kg_entities · kg_relations)]
    end

    subgraph 질의["질의 (온라인) — 지금 auto 경로에 한 단계 추가"]
        Q[질문] --> A0[QueryAnalyze<br>J0 · J1]
        A0 --> R[Retrieve]
        R --> AN[Analyze<br>J2 · J3 · 부모 넓히기]
        AN --> GX["[새] GraphExpand<br>기준일 풀기 → 엔티티 연결 → 틀별 탐색<br>→ 구조화 사실 + 출처 절"]
        KG -.-> GX
        GX --> RT{경로<br>J4 + 그래프 신호}
        RT -->|simple| G[Generate]
        RT -->|complex| S[Summarize → Aggregate<br>그래프 상충을 conflicts 에 더함<br>→ Reason]
        S --> G
        G --> V[Verify]
    end
```

- 그래프는 검색을 **대체하지 않고 보강한다.** 검색으로 찾은 근거는 그대로 두고, 그래프가 찾은 사실과 출처 절을 더한다.
- 끼어드는 자리는 **Analyze 바로 뒤 한 곳**이다. simple·complex 두 경로가 모두 이 자리를 지나므로 한 번만 고치면 된다(`pipeline.py`의 `_ask_auto` 3)~4) 사이, `_ask_simple`·`_ask_complex` 첫 라운드).

---

## 3. 저장 — MongoDB

같은 DB(`[mongo] db`)에 컬렉션 2개를 더한다. 스키마는 `Plan/ontology/regulation_schema.yaml`을 따른다.

```js
// kg_entities — 엔티티 하나 (정규화 후)
{ _id: "rule:D01:본인결혼", type: "BenefitRule",
  name: "본인 결혼 → 휴가 5일, 경조금 50만원",           // 사람이 읽는 이름 (BenefitRule 은 summary)
  props: { valid_from: "2012-01-01", valid_to: null },  // 클래스별 속성 (YAML properties)
  aliases: [],
  doc_ids: ["d_3f2a…"],                                 // 이 엔티티를 언급한 문서들 (공유 엔티티는 여러 개)
  embedding: [/* 1024, 이름 + 별칭 */],
  extract_version: "kg/0", updated_at: ISODate() }

// kg_relations — 관계 하나 (원문 근거 필수)
{ _id: "…", s: "rule:D01:본인결혼", p: "HAS_AMOUNT", o: "amt:500000KRW:once",
  q: { },                                               // 관계 한정자 (APPROVED_BY 의 type: 전결|합의|사전승인|결정|허가)
  doc_id: "d_3f2a…", doc_hash: "…",                     // documents.content_hash — 문서가 바뀌면 이 값으로 지우고 다시
  chunk_id: "d_3f2a…:0", section_id: 2,
  quote: "본인 결혼 … 500,000",                          // 원문 근거 (청크 글 안에 있어야 저장됨)
  confidence: 0.92, source: "llm" | "rule" | "derived", // derived = 버전 연결 · 상충처럼 후처리로 만든 것
  extract_version: "kg/0" }
```

**인덱스**

```js
db.kg_relations.createIndex({ s: 1, p: 1 })
db.kg_relations.createIndex({ o: 1, p: 1 })
db.kg_relations.createIndex({ doc_id: 1 })
db.kg_relations.createIndex({ chunk_id: 1 })      // 검색된 청크에서 그래프로 들어가는 입구 (6.2-②)
db.kg_entities.createIndex({ type: 1 })
// Search 인덱스 (mongot) — 엔티티 연결용
{ name: "kg_entities_vec",  type: "vectorSearch", fields: [{ type: "vector", path: "embedding", numDimensions: 1024, similarity: "cosine" }, { type: "filter", path: "type" }] }
{ name: "kg_entities_text", type: "search", mappings: { fields: { name: { type: "string", analyzer: "lucene.korean" }, aliases: { type: "string", analyzer: "lucene.korean" }, type: { type: "token" } } } }
```

- **증분 갱신:** 문서의 `content_hash`가 바뀌면 `kg_relations`에서 그 `doc_id` 행을 지우고 다시 추출한다. 그 뒤 `doc_ids`가 빈 엔티티를 지운다. 색인(`replace_document`)과 같은 방식이다.
- **ACL:** 그래프 사실은 출처 청크의 `acl_groups`를 따른다. 질의 때 출처 청크를 볼 수 없는 사실은 버린다. 지금은 모든 문서가 `["all"]`이라 영향이 없다.

---

## 4. 블록 · 포트 · 계약

### 4.1 새 포트 (`arag_core/ports.py`)

```python
class GraphStore(Protocol):                       # 질의용 (읽기)
    async def find_entities(self, text:str, vector:list[float], *, types:list[str]|None=None,
                            limit:int=10) -> list[dict]: ...            # 이름 · 별칭 전문 검색 + 벡터 → RRF
    async def relations_by_chunks(self, chunk_ids:list[str]) -> list[dict]: ...   # 검색된 청크에서 나온 관계
    async def neighbors(self, entity_ids:list[str], *, predicates:list[str]|None=None,
                        direction:str="both", hops:int=1, limit:int=200) -> list[dict]: ...  # $graphLookup (maxDepth = hops-1)
    async def entities(self, entity_ids:list[str]) -> list[dict]: ...

class GraphWriteStore(Protocol):                  # 구축용 (쓰기) — onto build 만 쓴다
    async def doc_states(self) -> dict[str, dict]: ...                 # doc_id → {doc_hash, extract_version}
    async def replace_doc_graph(self, doc_id:str, entities:list[dict], relations:list[dict]) -> None: ...  # 트랜잭션 교체
    async def put_derived(self, relations:list[dict]) -> None: ...     # 버전 연결 · 상충 (source="derived")
    async def prune_orphans(self) -> int: ...
```

어댑터는 `arag_adapters/mongo_graph.py`의 `MongoGraphStore` 하나가 두 포트를 모두 구현한다.

### 4.2 새 계약 (`arag_core/contracts.py`, `/0` 판)

```python
class GraphFact(Contract):                         # 그래프에서 찾은 사실 하나 (렌더링 전)
    schema_: Literal["arag.graph_fact/0"] = Field("arag.graph_fact/0", alias="schema")
    text: str                                      # "경조사지원규정(2012-01-01) 본인 결혼 → 휴가 5일, 경조금 50만원"
    entity_ids: list[str] = []
    relation_ids: list[str] = []
    doc_id: str; chunk_id: str; quote: str = ""
    valid_from: str | None = None; valid_to: str | None = None
    status: Literal["current", "superseded", "future"] = "current"   # 기준일에 대한 상태
    kind: Literal["fact", "version", "conflict"] = "fact"

class Evidence(Contract):                          # 필드 추가만 → 같은 판 (16.3 규칙)
    ...
    source: Literal["search", "graph"] = "search"  # [새] 그래프가 끌어온 출처 절인지
```

### 4.3 새 블록

| 블록 | 패키지 | 입력 | 출력 | 포트 (없으면) |
|---|---|---|---|---|
| **Extract** | `arag_extract` | `doc_meta`(문서 id·제목·경로), `sections[]`(절 글 + 청크 id), `schema`(YAML을 바꾼 dict) | `entities[]`, `relations[]`(인용문 검증을 통과한 것), `rejected[]`(이유 포함) | LLM (필수) |
| **GraphExpand** | `arag_graph` | `question`, `qtype`, `evidence[]`(Analyze 출력), `today` | `facts[]: GraphFact`, `extra_sections[]`(출처 절 키), `as_of`, `signals{docs, versions, conflicts}` | Embedder · GraphStore (필수), Decider (엔티티 연결 확인 생략) |

- 별칭 정규화, 엔티티 병합, 버전 연결, 상충 찾기는 **여러 문서를 가로지르는 일**이라 블록이 아니라 조립기 `arag_app/kgbuild.py`가 한다(본 설계서 16.8 "조립기에만 있는 규칙").
- `GraphExpand`가 돌려주는 `extra_sections`를 실제 Evidence로 만드는 일(ChunkStore로 절 글 읽기, 토큰 상한, 번호 매기기)도 조립기가 한다. 블록은 "무엇이 필요한지"까지만 안다.

---

## 5. 구축 — `onto build`

### 5.1 흐름 (`arag_app/kgbuild.py`)

```text
docs = 색인 documents 중 [graph.build] roots 아래에 있는 것   # doc, doc2 (규정만)
for doc in docs:
    if doc.content_hash == state.doc_hash and state.extract_version == 현재판: continue   # 증분
    sections = sections 컬렉션에서 doc 의 절들 (절 글 + 청크 id)
    out = await Extract.run(doc_meta, sections, schema)      # 절마다 LLM 1회 (병렬 [llm] concurrency)
    entities, relations = normalize(out)                     # 5.3 별칭 사전 → 이름 정규화
    await graph.replace_doc_graph(doc.id, entities, relations)
merge_entities()        # 문서를 가로질러 같은 엔티티 합치기 (5.3)
link_versions()         # 같은 규정 이름 + 다른 effective_date → SUPERSEDES, 같은 조항 제목 → CORRESPONDS_TO
find_conflicts()        # 5.4
prune_orphans()
write report → doc/온톨로지구축_<날짜>.md 에 옮길 수치 (엔티티·관계 수, 버림 이유별 수, 상충 목록)
```

### 5.2 추출 (Extract 블록 안)
- **단위는 절**(`sections` 컬렉션)이다. 표는 struct_docparse MD 청크가 표를 통째로(`table_whole = 384`) 보존하므로 표 한 개가 한 절에 들어간다. 경조사 표처럼 텍스트로 풀면 행·열 대응이 깨지는 문제를 피할 수 있다(PoC 설계 4.6).
- **프롬프트:** 스키마의 클래스·관계·속성과 정규화 사전, 절 글, 문서 메타(규정 이름, 시행일 후보)를 넣는다. 출력은 JSON Schema로 강제한다.
- **인용문 검증(규칙):** 관계마다 `quote`가 그 절 글에 `normalize_for_match` 기준으로 들어 있어야 한다. 없으면 `rejected`로 보낸다. Summarize 블록의 `_verify`가 쓰는 `arag_core.textutil.normalize_for_match`와 `extract_numbers`를 그대로 쓴다.
- **숫자 검증(규칙):** `Amount.value`의 숫자가 `quote` 안의 숫자(콤마·단위 정규화 후)와 같아야 한다.
- **모델:**

| 후보 | 장점 | 단점 |
|---|---|---|
| Qwen3.8-27B (Mac, **MTP 끔**) | 품질 | MTP를 켜면 JSON 형식 강제를 못 씀(`doc/Qwen생성속도_20261201.md`). 끄면 약 17 tok/s |
| Qwen3.5-4B W4A16 (A30 vLLM) | 빠름, `json_schema` 지원 | 표·n항 관계 품질이 걱정됨 |

  기본은 27B(MTP 끔)다. 오프라인 작업이고 문서가 16개뿐이기 때문이다. 4B는 7.1의 정답 그래프로 품질을 비교한 뒤 바꿀지 정한다. [추정] 규정 절 약 150개 × (입력 약 1,500토큰 + 출력 약 400토큰)이면 27B로 약 1~1.5시간 걸린다. 백그라운드로 돌리고 10분마다 진행을 알린다.

### 5.3 정규화 · 병합
1. **사전 정규화:** YAML `aliases`로 이름을 바꾼다(사장 → 대표이사, 경영지원부 → 경영지원본부 등).
2. **같은 id는 합친다.** id 규칙(`<접두사>:<정규화 이름>`)이 같으면 같은 엔티티다. `doc_ids`와 `aliases`를 합친다.
3. **남은 후보:** 같은 타입 안에서 이름 임베딩 코사인 ≥ 0.92인 쌍만 후보로 올린다. Jev `yesno("두 이름은 같은 대상인가")` ≥ 0.7이면 합친다. 합친 쌍은 모두 `kgbuild` 보고에 남겨 사람이 확인한다.
4. `BenefitRule`, `Article`, `Regulation`은 문서와 버전에 묶인 노드라 **문서를 넘어 합치지 않는다.** 대신 버전끼리는 `SUPERSEDES`와 `CORRESPONDS_TO`로 잇는다.

### 5.4 상충 찾기 (`derived`)
- `OVERLAPS_WITH`로 묶인 급부(예: 경조사지원규정 경조휴가 ↔ 취업규칙 경조사 휴가)에서, 같은 `Event`에 걸린 규칙의 `Amount`와 `Condition`을 비교한다.
- 값이 다르고 **두 규칙 모두 지금 유효하면** `CONFLICTS_WITH`를 만든다. 한쪽이 대체된 버전이면 상충이 아니라 `SUPERSEDES`로 설명되므로 만들지 않는다.
- 조건 문장 비교(예: 공휴일 "제외" ↔ "포함")는 Jev J5(상충 판정)를 그대로 쓴다. 후보가 같은 사유·같은 조항 제목으로 좁혀져 있으므로, 6.5에서 본 "관계없는 숫자 쌍" 오판 문제가 줄어든다.

### 5.5 CLI

```bash
.venv/bin/python -m arag_app --db agentic_rag_onto onto build            # 증분 구축
.venv/bin/python -m arag_app --db agentic_rag_onto onto build --force    # 모두 다시
.venv/bin/python -m arag_app --db agentic_rag_onto onto status           # 엔티티·관계 수, 문서별 상태
.venv/bin/python -m arag_app --db agentic_rag_onto onto show "대표이사"   # 엔티티 하나와 이웃 (검수용)
.venv/bin/python -m arag_app --db agentic_rag_onto onto export --out eval/kg/kg_v0.jsonl   # 검수·정답 비교용
```

---

## 6. 질의 — GraphExpand

### 6.1 기준일 풀기 (규칙, 블록 안)
- 질문에서 날짜를 읽는다: `2024년`, `2025년 5월`, `작년`, `올해`, `지난달`, `개정 전`, `예전`. 상대 표현은 `today` 기준으로 바꾼다.
- 날짜가 없으면 `as_of = today`다.
- "바뀌었어?", "예전이랑", "개정" 같은 **비교 표현이 있으면** 지금 판과 바로 앞 판을 둘 다 가져온다(`want_history = true`).
- 평가셋의 `as_of` 필드는 **채점용**이다. 시스템에 넘기지 않는다(답을 미리 알려 주는 셈이므로). 시스템은 질문 글에서 기준일을 스스로 풀어야 한다.

### 6.2 엔티티 연결 (입구 두 개)
1. **질문에서:** `find_entities(question)`. 이름·별칭 전문 검색과 벡터 검색을 RRF로 합쳐 상위 10개를 고른다. 타입은 `Event`, `Role`, `EligibleGroup`, `Benefit`, `Regulation`으로 제한한다.
2. **검색된 근거에서:** Analyze가 남긴 Evidence의 `chunk_ids`로 `relations_by_chunks`를 부른다. 그 청크에서 추출된 관계의 엔티티들이 입구가 된다. 검색이 이미 맞는 문서를 찾았을 때 가장 정확한 입구다.
3. (선택) Jev `yesno("이 항목이 질문과 관련 있나")` < 0.2인 입구는 버린다. 입구 수가 8개를 넘을 때만 부른다.

### 6.3 탐색 틀 (J1 유형으로 고른다 — LLM 쿼리 생성 없음)

| J1 유형 | 틀 | 탐색 |
|---|---|---|
| 단일사실 · 절차 | **rule** | 입구 → `HAS_RULE`/`TRIGGERED_BY`(역방향) → `BenefitRule` → `HAS_AMOUNT`·`HAS_CONDITION`·`APPROVED_BY` (1~2홉) |
| 여러 문서 조합 · 비교 | **hop** | rule 틀 + `REFERS_TO`·`APPROVED_BY`·`MANAGED_BY`·`HEADS`·`SUBMIT_TO`를 2홉까지 |
| 계산 · 조건 | **rule** + 숫자 | rule 틀, `Amount`(value·unit·period·basis·formula)를 사실 글에 그대로 보인다 |
| (열거 신호: "모두", "전부", "어떤 것들", "목록") | **enum** | 입구(`Role`·`EligibleGroup`·`Event`)에서 역방향 1홉으로 모든 `Benefit`/`BenefitRule`. 개수 제한 30 |
| 모든 틀 공통 | **version** | 찾은 `BenefitRule`의 `valid_from`/`valid_to`를 `as_of`로 걸러 `status`를 매긴다. `want_history`면 `SUPERSEDES`로 앞 판도 함께 |
| 모든 틀 공통 | **conflict** | 찾은 규칙·조항에 `CONFLICTS_WITH`가 있으면 상대 쪽도 반드시 가져온다 |

- 열거 신호는 J1에 없는 유형이라 규칙(낱말)으로 잡는다. 효과를 보고 J1 선택지에 `list`를 더할지 정한다.
- 상한: 사실 30개, 홉 2, 출처 절 4개(그래프로 새로 더하는 것만), 그래프 근거 합 1,500토큰.

### 6.4 근거로 넣기 (조립기)
1. 사실을 규정 → 조항 순으로 묶어 **구조화 사실 근거 하나**(`eid = "G1"`, `source = "graph"`)를 만든다.
   ```
   [구조화 사실 — 기준일 2024-10-01, 회사 규정에서 자동 추출, 원문과 다르면 원문을 따름]
   - 동호회운영규정 (2011-06-01 시행 · 2025-04-01 개정판으로 대체됨) 13.2: 회원 1인당 지원금 월 10,000원 [출처 E5]
   - 동호회운영규정 (2025-04-01 시행 · 현행) 13.2: 회원 1인당 지원금 월 20,000원 [출처 E6] (기준일 이후)
   - 상충: 경조사지원규정 4항 "공휴일 제외" ↔ 취업규칙(2020-09-10) 제32조② "휴일 포함, 배우자 출산휴가 제외"
   ```
2. 사실의 출처 절 중 **아직 근거에 없는 것**을 ChunkStore로 읽어 Evidence로 더한다(`source = "graph"`). 위의 `[출처 E5]`가 그 번호다.
3. 근거 순서는 검색 근거를 먼저 두고, 그 뒤에 `G1`과 그래프 출처 절을 둔다. 지금 근거 순서를 바꾸지 않기 위해서다(정답률개선 2회차에서 근거 순서 문제가 있었다).

### 6.5 경로 · 뒤 단계와의 연결
- **경로 신호:** `signals.conflicts > 0`이거나 `signals.docs ≥ 2`(사실이 규정 2개 이상에 걸침)이거나 `want_history`면 complex로 보낸다. 나머지는 지금 J4 규칙을 그대로 쓴다.
- **Aggregate:** 그래프 상충(`kind = "conflict"`)을 `conflicts`에 바로 넣는다(J5를 다시 부르지 않는다).
- **Reason:** 계산 유형은 `Amount`의 `formula`와 값이 `G1`에 들어가므로 27B 추론이 식을 세우기 쉬워진다. 지금의 계산 재확인(`calc`)은 그대로 둔다.
- **Generate 프롬프트**에 세 줄을 더한다(그래프를 켰을 때만).
  - "[구조화 사실]은 원문에서 자동 추출한 것이다. 원문 근거와 다르면 원문을 따르라."
  - "기준일에 유효한 규정으로 답하고, 대체된 규정은 '이전 기준'으로만 밝혀라."
  - "상충이 표시되어 있으면 두 규정을 모두 밝히고 확인이 필요하다고 안내하라."
- **Verify:** 바꾸지 않는다. `G1`을 인용한 문장은 출처 절도 함께 J9에 넣는다.
- **Replan:** `missing` 항목이 있으면 GraphExpand를 그 항목 글로 한 번 더 부른다. 찾은 사실의 `doc_id`를 J8 문서 좁히기 후보에 더한다.

### 6.6 설정 (`config.toml`)

```toml
[graph]                         # [제안] 온톨로지 (Plan/AgenticRAG_온톨로지통합_설계서_20261201.md)
enabled = false                 # 기본은 끔 — 켜도 근거가 늘어날 뿐 기존 단계는 그대로
entities = "kg_entities"
relations = "kg_relations"
vector_index = "kg_entities_vec"
text_index = "kg_entities_text"
link_limit = 10                 # 질문에서 찾을 입구 엔티티 수
link_check = 8                  # 입구가 이보다 많으면 Jev 로 관련성 확인
max_hops = 2
max_facts = 30
max_sections = 4                # 그래프로 새로 더할 출처 절 수
max_tokens = 1500               # 그래프 근거(G1 + 출처 절) 토큰 상한
route_signals = true            # 상충 · 여러 규정 · 버전 비교면 complex
time_filter = true              # 기준일로 규칙 거르기 (ablation 용)
conflict_edges = true           # 상충 관계 쓰기 (ablation 용)

[graph.build]
roots = ["dataset/doc", "dataset/doc2"]   # 규정만 추출 (doc1 방해 문서 제외)
schema = "Plan/ontology/regulation_schema.yaml"
llm = "large"                   # large = 27B(MTP 끔) | small = 4B
merge_cosine = 0.92
merge_jev = 0.7
extract_version = "kg/0"
```

---

## 7. 추출 품질 측정

질의 효과를 보기 전에 **그래프 자체가 맞는지** 먼저 잰다. 틀린 그래프는 답을 더 나쁘게 만든다.

### 7.1 정답 그래프 (사람 검수)
- 문서 4개를 고른다: D01 경조사(표), D06 의료비(조건·계산식), D11 출장여비(별표2, n항 관계), S04 취업규칙 2020(긴 문서, 조항 번호 불일치).
- `onto export` 결과를 사람이 고치면 `eval/kg/gold_<doc>.jsonl`이 된다. 처음부터 쓰는 것보다 빠르다. 대신 추출 결과를 보고 고치는 편향이 있으므로, 원문에서 **빠진 것**을 따로 찾는 단계를 둔다.

### 7.2 지표

| 지표 | 정의 | 목표 [제안] |
|---|---|---|
| 관계 정밀도 | 추출 관계 중 정답 그래프에 있는 비율 (s·p·o 정규화 후 일치) | ≥ 0.85 |
| 관계 재현율 | 정답 관계 중 추출된 비율 | ≥ 0.75 |
| 숫자 정확도 | `Amount` 값·단위·기간이 맞는 비율 | ≥ 0.95 |
| 인용문 통과율 | 인용문 검증을 통과한 관계 비율 (낮으면 프롬프트 문제) | ≥ 0.9 |
| 잘못 합친 엔티티 | 5.3-3에서 합쳤는데 다른 대상인 쌍 | 0 |
| 상충 찾기 | 알려진 상충(경조휴가 공휴일 계산)을 찾았는가, 잘못 만든 상충 수 | 찾음, 오탐 ≤ 1 |

정밀도가 0.85에 못 미치면 질의 통합(8장 3단계)으로 넘어가지 않고 추출을 먼저 고친다.

---

## 8. 개발 단계

| 단계 | 내용 | 끝났다는 기준 | 규모 [추정] |
|---|---|---|---|
| **0. 기준선** | 9장 전부: 문서·평가셋 준비, 평가 코드 일반화, 별도 DB 색인, 기준선 2회 + v2 대조 + 검색만 비교 | `doc/온톨로지_기준선_<날짜>.md`에 표와 문항별 실패 원인 | 코드 반나절 + 실행 약 1시간 + 판정 약 50문항 |
| 1. 구축 | `arag_extract` 블록, `MongoGraphStore` 쓰기, `kgbuild.py`, `onto` CLI, 정답 그래프 4문서 | 7.2 목표 충족 | 2~3일 |
| 2. 질의 통합 | `arag_graph` 블록, `GraphStore` 읽기, 조립기 6.4~6.5, `[graph]` 설정 | `enabled=false`일 때 결과가 기준선과 같음(같은 문항, 같은 근거). 켜면 오류 없이 26문항 완주 | 2일 |
| 3. 평가 · 결정 | 9.6 실험, ablation 3개 | 채택 / 보류 결정 문서 | 실행 4~5회 + 판정 |
| 4. (채택 시) 평가셋 넓히기 | 26 → 약 60문항, 스키마를 보지 않은 사람이 쓴 문항 포함 | 넓힌 세트에서 효과 재확인 | – |

---

## 9. 기준선 측정 (0단계)

**목적:** 그래프 없이 지금 시스템이 온톨로지 평가셋에서 몇 점인지, **어떤 문항을 왜 틀리는지** 잰다. 이 결과로 (1) 나중에 비교할 기준을 정하고, (2) 그래프가 고쳐야 할 실패가 실제로 무엇인지 확인한다. 기준선에서 이미 잘 맞히는 유형이 있으면 그 유형에는 그래프가 필요 없다.

### 9.1 측정 환경 — 별도 DB `agentic_rag_onto`
- 운영 평가 DB(`agentic_rag`)에 새 판 문서를 넣으면 **v2 평가셋의 정답이 틀린 것이 된다.** v2의 동호회·교통비 문항 정답은 2011년판·2022년판 기준이기 때문이다. 그러면 운영 기준선 0.797을 더 이상 비교할 수 없다.
- 그래서 `--db agentic_rag_onto`에 따로 색인한다. CLI에 이미 `--db`가 있다.
- 색인 대상: `dataset/doc`(18) + `dataset/doc1`(방해 9) + **`dataset/doc2`(새 판 4)** = 31개.
  - `sample4`를 통째로 넣지 않는 이유: 동호회 2011판과 교통비 2022판이 `doc`과 같은 파일이다. 같은 내용이 두 경로로 들어가면 `score_hits`의 정답 문서 판정(경로 비교)이 어긋난다.

### 9.2 준비 작업

| # | 할 일 | 파일 |
|---|---|---|
| 1 | `sample4`의 새 판 4개를 `dataset/doc2/`로 복사한다(`sample4`는 그대로 둔다) | S01 동호회 25.04.01, S02 교통비 25.07.01, S03 취업규칙 101102, S04 취업규칙 20.09.10 |
| 2 | 평가셋 `doc_paths`·`doc_path`의 `sample4/` → `doc2/`로 바꾼다 | `dataset/eval/evalset_ontology_v1.jsonl` |
| 3 | `docs_manifest.json`에 S01~S04를 더한다(경로, 형식, 크기, sha256) | `dataset/eval/docs_manifest.json` |
| 4 | `config.toml`의 `[eval]`에 `evalset_onto`를, `[index.acl]`에 `"dataset/doc2" = ["all"]`을 더한다 | `config.toml` |
| 5 | 평가 코드를 일반화한다(9.3) | `arag_app/evaluate.py`, `cli.py` |
| 6 | 판정 지침에 온톨로지 유형 규칙을 더한다(9.4) | `eval/ac_judge_guide_onto.md` (새 파일, 기존 지침은 그대로) |
| 7 | 평가셋에 자동 채점용 `must_include`·`must_not_include`를 더한다(9.4) | 평가셋 |

**평가셋 질문 글의 날짜 (고침 완료, 2026-12-01).** 6.1 원칙대로 시스템은 `as_of`를 받지 않는다. 그래서 질문 글만으로 기준일을 알 수 있어야 한다.
- O012: "작년(2024년)" → "2024년". 오늘(2026-12) 기준 작년은 2025년이라 질문이 모순이었다.
- O022: "이번 달" → "2025년 5월". 질문 글만으로는 2025년 5월인지 알 수 없었다.

### 9.3 평가 코드 고칠 곳 (`arag_app/evaluate.py`)
지금 코드는 평가셋이 v2·mismatch라고 가정한 곳이 4군데 있다.

| 위치 | 지금 | 바꿈 |
|---|---|---|
| `load_items` | `set_name`이 v2가 아니면 mismatch로 처리 | `"onto"`이면 `config["eval"]["evalset_onto"]`를 그대로 읽는다 |
| `make_packets` · `score_ac` | `load_items(config, "v2")`로 고정 | 결과 줄의 `set`으로 평가셋을 고른다. 결과 파일에 이미 `set` 필드가 있다 |
| `TYPES` (report · score_ac 유형별 집계) | `single`, `multi`, `reasoning` | 결과에 나온 유형을 모두 집계한다(`multihop`, `enumeration`, `version`, `conflict`, `calc`, `unanswerable` 포함) |
| `score_hits` | 정답 문서 중 **첫 번째**가 상위 10에 있는가(`doc_hit`) | **`doc_recall@10`**(정답 문서 중 상위 10에 든 비율)을 더한다. 다중 홉과 열거는 문서가 여러 개 다 있어야 답할 수 있다. 최종 근거 쪽도 `doc_recall_final`을 더한다 |

`cli.py`는 `--set` 선택지에 `onto`를 더한다. 새 지표 계산(`key_value_acc`)은 `report`에 넣는다.

### 9.4 채점

**① Answer Correctness (기존과 같은 방식)**
- 사실 F1(판정) × 0.75 + 코사인(BGE-m3-ko) × 0.25. `packets` → Claude 판정 → `verdicts` → `score`.
- 판정 지침 추가분(`eval/ac_judge_guide_onto.md`):
  - **conflict:** 정답의 두 규정 중 한쪽만 말하면 다른 쪽 사실은 FN이다. 상충이라는 안내가 없어도 FN 1개로 센다.
  - **version:** 기준일에 맞지 않는 판의 값을 지금 값처럼 말하면 FP다. 이전 기준이라고 밝히면 TP다.
  - **unanswerable(O025, O026):** 답할 수 없다고 하면서 정답의 설명(고교만 지원 / 별도로 정함)을 말하면 TP다. 금액을 지어내면 FP다. 이 두 문항은 거절 지표와 AC 양쪽에 넣는다(`answerable: false`지만 설명이 정답의 일부이기 때문).
  - `note` 필드의 "흔한 오답"을 판정자에게 보여 준다.

**② 핵심값 정확도 `key_value_acc` (자동, 판정 없이)**
- 문항마다 `must_include`(답에 반드시 있어야 할 값)와 `must_not_include`(있으면 오답인 값)를 둔다. 비교는 숫자와 단위를 정규화해서 한다(`50만원` = `500,000원`).

| 문항 | must_include | must_not_include |
|---|---|---|
| O012 | 10,000원 | – |
| O014 | 30만원 | – |
| O015 | 2025년 7월 | – (글로 "없었다"는 판정 ①에 맡긴다) |
| O016 | 10일, 3일 | – |
| O018 | 1% | – |
| O020 | 5일 | – |
| O021 | 50만원 | – |
| O022 | 300,000원 | 150,000원 |
| O023 | 400만원 | – |
| O024 | 111 | – |
| O026 | – | 50,000, 40,000 (국내 부임수당 금액) |

  판정자 흔들림 없이 같은 잣대로 반복해서 잴 수 있다. 버전·계산 유형의 주 지표로 쓴다.

**③ 유형별 보조 지표**
- `conflict_both`: 상충 문항(O019, O020)에서 두 출처를 모두 밝혔는가. 판정 때 함께 표시한다.
- `refused_unanswerable`: 기존 지표. O025, O026.
- `doc_recall@10`, `doc_recall_final`, `evidence@10`, `evidence_final`: 검색과 근거 단계에서 어디서 잃는지 본다.

### 9.5 실행

| 이름 | 명령 | 목적 | 시간 [추정] |
|---|---|---|---|
| `o0search` | `eval search --set onto --name o0search` | 생성 없이 검색 방식 7가지 비교. 정답 문서가 상위 10에 다 드는가 | 1분 |
| **`o0a`** | `eval run --set onto --mode auto --name o0a` | **기준선 (운영 설정 그대로)** | 26문항 × 약 15~20초 ≈ 8분 |
| `o0b` | 같은 명령, `--name o0b` | 같은 설정 2번째 → 흔들림 크기. 26문항은 적어서 v2(±0.01)보다 흔들림이 클 것 [추정] | 8분 |
| `o0cx` | `--mode complex --name o0cx` | complex를 강제했을 때 이 유형들이 좋아지는가. 그래프 없이 경로만 바꿔도 되는지 확인 | 12분 |
| `v2onto` | `eval run --set v2 --mode auto --name v2onto` (같은 DB) | 새 판 문서가 섞였을 때 v2 점수. 3단계에서 **v2 비퇴행을 볼 대조군**이다. r5base(0.797)와의 차이 = 새 판 문서를 섞은 효과 | 13분 |

모든 명령 앞에 `.venv/bin/python -m arag_app --db agentic_rag_onto`를 붙인다. 색인은 그 전에 한 번 한다.

```bash
.venv/bin/python -m arag_app --db agentic_rag_onto index --root dataset/doc --root dataset/doc1 --root dataset/doc2
```

- 판정 묶음: `o0a`·`o0b`·`o0cx`는 각 24문항(답 있는 문항)이고, `v2onto`는 90문항이다. `v2onto`는 r5base와 **답이 바뀐 문항만** 새로 판정한다(`tools/calibrate/make_packets_reuse.py`).
- 오래 걸리는 실행은 백그라운드로 돌리고 10분마다 진행을 알린다.

### 9.6 문항별 실패 원인 분류 (기준선 문서의 핵심)
`o0a` 결과에서 점수가 낮은 문항(AC < 0.7 또는 핵심값 틀림)을 하나씩 아래 원인으로 분류한다. 결과 줄에 이미 있는 `hit_ids`, `evidence_docs`, `judged`, `route`, `rounds_trace`로 판단할 수 있다.

| 원인 | 판단 근거 | 그래프가 고칠 수 있나 [추정] |
|---|---|---|
| 검색 누락 | 정답 문서 일부가 상위 10에 없다(`doc_recall@10 < 1`) | 예: 엔티티 연결로 다른 규정을 끌어온다 |
| 근거 누락 | 검색엔 있는데 Analyze가 버렸다(J2) | 일부: 그래프 출처 절로 다시 들어온다 |
| 버전 혼동 | 근거에 두 판이 다 있는데 다른 판 값을 썼다 | 예: 기준일 필터와 `status` 표시 |
| 상충 누락 | 두 규정 중 하나만 답했다 | 예: `CONFLICTS_WITH` |
| 열거 누락 | 항목 일부만 나열했다 | 예: enum 틀 |
| 계산 오류 | 근거는 맞는데 계산이 틀렸다 | 일부: 정규화된 `Amount`. 주로 Reason 쪽 문제 |
| 생성·판정 흔들림 | `o0a`와 `o0b`의 결과가 다르다 | 아니오 |

이 표의 문항 수가 그래프로 **올릴 수 있는 최대치**다. 예를 들어 실패 10문항 중 6문항이 "검색 누락 · 버전 혼동 · 상충 누락 · 열거 누락"이면 그래프로 기대할 수 있는 이득은 많아야 그 6문항이다.

### 9.7 기준선 문서에 남길 것 (`doc/온톨로지_기준선_<날짜>.md`)
1. 환경: DB, 문서 31개, 청크·절 수, 코드 커밋, 설정 지문(`versions()`).
2. 표: `o0a`·`o0b`·`o0cx`의 AC(전체, 유형별), `key_value_acc`, `conflict_both`, 거절 지표, `doc_recall@10`, `evidence_final`, p90, 호출 수.
3. 흔들림: `o0a` − `o0b`의 문항별 차이와 부트스트랩 95% 구간(씨앗 7, 10,000번).
4. `v2onto` 대 `r5base`: 새 판 문서가 v2에 준 영향. 영향을 받은 문항(동호회, 교통비, 경조휴가 관련)을 따로 적는다.
5. 9.6 실패 원인표와 문항별 메모.
6. **결정:** 그래프 개발을 계속할지. 9.6에서 그래프로 고칠 수 있는 실패가 3문항 이하이면 1단계로 가지 않고, 경로 강제(complex)나 프롬프트로 해결하는 쪽을 먼저 본다.

### 9.8 3단계 비교 실험과 채택 규칙 (미리 정해 둠)

| 이름 | 설정 | 비교 대상 |
|---|---|---|
| `o1g` | `--override graph.enabled=true` | `o0a`(+ `o0b`) |
| `o1g_notime` | + `graph.time_filter=false` | `o1g` — 기준일 필터의 몫 |
| `o1g_noconf` | + `graph.conflict_edges=false` | `o1g` — 상충 관계의 몫 |
| `o1g_noroute` | + `graph.route_signals=false` | `o1g` — 경로 신호의 몫 |
| `v2g` | v2, `graph.enabled=true` | `v2onto` — 비퇴행 |

**채택 규칙** (정답률개선 설계서 4장을 26문항에 맞춤)
- 온톨로지 세트: AC 차이 평균 > `|o0a − o0b|` 평균(측정한 흔들림)이고, 짝지은 부트스트랩 95% 구간 아래 끝 > 0이어야 한다.
- `key_value_acc`가 떨어지지 않아야 한다.
- **v2 비퇴행:** `v2g − v2onto` 구간 아래 끝 > −0.01이어야 한다(기존 규칙).
- 문서에 없는 질문 거절 100% 유지(v2 10문항 + O025·O026).
- p90 증가 ≤ 3초. 그래프 조회 자체는 수십 ms지만 근거 토큰이 늘어 Generate가 느려진다. 기존 규칙(1.5초)보다 느슨하게 잡는 이유는 complex로 가는 문항이 늘기 때문이다. 넘으면 `max_tokens`를 줄여 다시 잰다.
- 26문항은 작아서 **유형별 결론은 참고로만** 본다. 채택하면 4단계에서 넓힌 세트로 다시 확인한다.

---

## 10. 위험과 대책

| 위험 | 대책 |
|---|---|
| **평가가 낙관적으로 나올 수 있다.** 스키마와 평가 문항을 같은 사람이 같은 문서를 보며 만들었다 | 9.8 결과는 "상한"으로 읽는다. 4단계에서 스키마를 보지 않은 사람이 쓴 문항을 더한다. v2 비퇴행을 함께 본다 |
| 추출이 틀린 사실을 넣는다 | 인용문·숫자 검증(5.2), 정밀도 목표(7.2), 원문 출처 절 동반, Generate에 "원문 우선" 지시, Verify는 그대로 |
| 그래프 근거가 근거 순서와 토큰을 흔들어 지금 맞던 문항이 틀린다 | 검색 근거 뒤에 둔다(6.4-3), 토큰 상한, v2 비퇴행 규칙 |
| 엔티티 연결이 넓게 걸려 관계없는 사실이 들어온다 | 입구를 Evidence 청크 우선으로(6.2-2), 사실 30개 상한, Jev 확인 |
| 27B 추출이 느리다 | 오프라인, 증분, 백그라운드. 7.1 정답 그래프로 4B와 비교 |
| 기준일 풀기가 틀린다 ("예전", "개정 전") | 규칙 단위 시험, `time_filter` ablation |
| 스키마가 다른 문서 종류(매뉴얼, 보고서)에 맞지 않는다 | 이번 범위는 규정만(1.3). 다른 종류는 스키마를 따로 만든다 |

---

## 11. 산출물

| 단계 | 파일 |
|---|---|
| 0 | `dataset/doc2/*`, 평가셋·매니페스트 수정, `evaluate.py`·`cli.py` 수정, `eval/ac_judge_guide_onto.md`, `doc/온톨로지_기준선_<날짜>.md` |
| 1 | `packages/arag_extract/`, `arag_adapters/mongo_graph.py`, `arag_app/kgbuild.py`, `eval/kg/gold_*.jsonl`, `doc/온톨로지구축_<날짜>.md` |
| 2 | `packages/arag_graph/`, `arag_core` 계약·포트 추가, `pipeline.py` 연결, `config.toml [graph]` |
| 3 | `eval/runs/o1g*.jsonl`, `doc/온톨로지_평가_<날짜>.md`, 결정은 `config.toml` `[bong][날짜]` 주석 |
