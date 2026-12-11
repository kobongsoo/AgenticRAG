#----------------------------------------------------------------------
# 위키 nav 를 검색 갈래 하나로 쓰기 — 세 갈래 검색(원본 BM25 + 원본 벡터 + 위키 nav)의 세 번째 갈래
# - NavSearchStore : 질문으로 OkfNavigator.navigate() 를 돌려, 연 개념 파일(쪽)을 연 순서대로 ChunkRef 로 돌려준다
#                    (SearchStore.search 와 같은 모양이라 arag_adapters.MultiSearchStore 의 okf 자리에 그대로 끼운다)
# - NavChunkStore  : nav 청크의 부모 넓히기 · 이웃 · 문서 카드 — 파일 하나가 통째로 근거이므로 넓히지 않고 그 청크를 돌려준다
#                    (arag_adapters.MultiChunkStore 의 okf 자리에 끼운다 — doc_id 가 'k_' 로 시작하면 이쪽으로 옴)
# - nav 의 답 쓰기는 쓰지 않는다 — 답은 원래 파이프라인(Analyze → … → Generate)이 쓴다
# - 같은 질의는 한 번만 탐색 (질의 글 → 결과 기억) — 재검색 · 문서 좁히기에서 다시 부르지 않게
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_okf.nav_search import NavSearchStore, NavChunkStore
# nav_search = NavSearchStore(navigator=navigator, llm=llm, max_hits=12)
# hits = await nav_search.search("결혼하면 경조금 얼마야?", [], ["all"])
# hits[0].chunk_id  => 'k_nav:regulations/경조사지원규정@2012-01-01/경조사-지원기준:0'
#--------------------------------------------------------------------------------

import asyncio
import time

from arag_core import ChunkRef

__all__ = ["NavSearchStore", "NavChunkStore", "NAV_PREFIX"]

#----------------------------------------------------------------------
# 전역 상수
#----------------------------------------------------------------------
NAV_PREFIX = "k_nav:"          # nav 청크 doc_id 앞머리 — 'k_' 로 시작해야 MultiSearchStore · MultiChunkStore 가 OKF 쪽으로 보냄
EID_PLACEHOLDER = "NAV"        # render_for_answer 에 줄 임시 근거 번호 (머리 줄에서 지움)


#----------------------------------------------------------------------
# nav 가 연 파일(쪽) id → 청크 하나
# => 글은 nav 가 답 쓸 때 쓰는 render_for_answer 그대로 (링크 문법 없음), 머리 줄 '[NAV] 규정 > 조항' 만
#    원본 청크와 같은 '[규정 > 조항]' 꼴로 바꾼다
# -in : navigator = OkfNavigator, file_id = 'regulations/경조사지원규정@2012-01-01/경조사-지원기준' | '…#p2'
# -in : rank = nav 가 연 순서 (1부터)
# -out: chunk:ChunkRef
#----------------------------------------------------------------------
def nav_chunk(navigator, file_id:str, rank:int)->ChunkRef:
    assert file_id, f'file_id is empty'

    # 1) 답 근거용 글 — 첫 줄이 '[NAV] 머리'
    rendered = navigator.render_for_answer(eid=EID_PLACEHOLDER, file_id=file_id)
    first_line, _, body = rendered.partition("\n")
    header = first_line[len(f'[{EID_PLACEHOLDER}] '):]         # '경조사지원규정 > 경조사 지원기준 (2012-01-01)'
    text = f'[{header}]\n{body}'

    # 2) 개념 제목 (쪽 id 면 개념 id 로)
    concept_id, _ = navigator.split_file_id(file_id)
    concept = navigator.visible[concept_id]

    doc_id = f'{NAV_PREFIX}{file_id}'                            # 쪽마다 다른 문서로 둔다 — 넓히기 · 카드가 쪽 단위로 돌게
    chunk = ChunkRef(chunk_id=f'{doc_id}:0', doc_id=doc_id, doc_title=concept.title, no=0,
                     section_id=None,                            # None => Analyze 가 이웃 넓히기(neighbor_chunks)로 부름 → 자기 자신만 돌아옴
                     path=[header], tokens=len(text) // 2,       # 토큰 수는 대략 (한글 2글자 ≈ 1토큰)
                     hash=f'nav:{file_id}', body_hash=f'nav:{file_id}',   # 원본 청크와 body_hash 가 겹치지 않게 → 같은 조항이어도 둘 다 남음
                     text=text, score=1.0 / rank, rank=rank)
    return chunk


#######################################################################################################
# nav 검색 갈래
#######################################################################################################
class NavSearchStore:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : navigator = arag_okf.navigate.OkfNavigator (번들 · 목차 · LLM 을 이미 가짐)
    # -option : llm = navigator 가 쓰는 LLM 클라이언트 — aclose 때 닫음 (default=None, 닫지 않음)
    # -option : max_hits = 돌려줄 최대 파일(쪽) 수 (default=12, [okf.nav].max_files 와 같게)
    #------------------------------------------------------------------
    def __init__(self, navigator, llm=None, max_hits:int=12):
        assert navigator is not None, f'navigator is empty'
        assert max_hits > 0, f'max_hits is wrong:{max_hits}'
        self.navigator = navigator              # 위키 목차 · 링크 탐색기
        self.llm = llm                          # 닫을 LLM 클라이언트
        self.max_hits = max_hits                # 갈래 결과 최대 수
        self.mode = "nav"                       # MultiSearchStore 가 읽는 방식 이름 (표시용)
        self.results_by_query:dict = {}         # 질의 글 → [ChunkRef] (같은 질의는 한 번만 탐색)
        self.locks_by_query:dict = {}           # 질의 글 → asyncio.Lock (같은 질의가 동시에 와도 한 번만)
        self.chunks_by_doc_id:dict = {}         # doc_id → ChunkRef (NavChunkStore 가 읽음)
        self.traces:list = []                   # 탐색 기록 [{"query","opened","rounds","ms","tokens_in","tokens_out"}] (디버그 · 평가용)

    #------------------------------------------------------------------
    # 질의 하나 탐색 (같은 질의는 기억한 결과)
    # -in : query_text = '결혼하면 경조금 얼마야?'
    # -out: hits:list[ChunkRef] (연 순서)
    #------------------------------------------------------------------
    async def navigate_once(self, query_text:str)->list:
        if query_text not in self.locks_by_query:
            self.locks_by_query[query_text] = asyncio.Lock()
        async with self.locks_by_query[query_text]:
            if query_text in self.results_by_query:
                return self.results_by_query[query_text]

            # 1) 탐색 — 이전 대화는 넣지 않는다 (후속 질문은 파이프라인이 이미 앞 질문을 붙인 질의로 옴)
            start_time = time.perf_counter()
            hits:list = []
            try:
                opened, trace, stats = await self.navigator.navigate(question=query_text, history=[])
            except Exception as e:
                print(f'[error][NavSearchStore]navigate=>{e}')
                opened, trace, stats = [], [], {"tokens_in": 0, "tokens_out": 0}
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

            # 2) 연 순서대로 청크 (같은 파일을 두 번 열었으면 한 번만)
            seen_ids:set = set()
            for file_id in opened:
                if file_id in seen_ids:
                    continue
                seen_ids.add(file_id)
                chunk = nav_chunk(navigator=self.navigator, file_id=file_id, rank=len(hits) + 1)
                hits.append(chunk)
                self.chunks_by_doc_id[chunk.doc_id] = chunk
                if len(hits) >= self.max_hits:
                    break

            self.traces.append({"query": query_text, "opened": [hit.doc_id for hit in hits],
                                "rounds": len([step for step in trace if step.get("round", 0) > 0]), "ms": elapsed_ms,
                                "tokens_in": stats.get("tokens_in", 0), "tokens_out": stats.get("tokens_out", 0)})
            self.results_by_query[query_text] = hits
            return hits

    #------------------------------------------------------------------
    # 검색 (SearchStore.search 와 같은 모양)
    # => query_vector · groups · mode 는 쓰지 않는다 (nav 는 목차 · 링크만 봄)
    # -in : query_text, query_vector, groups
    # -option : doc_ids = 문서 좁히기 — 주면 탐색하지 않고 이미 연 nav 청크 중 그 문서만 (default=None)
    # -option : limit = 최대 개수 (default=30)
    # -out: hits:list[ChunkRef] (사본, rank 1부터)
    #------------------------------------------------------------------
    async def search(self, query_text:str, query_vector:list, groups:list, *, doc_ids:list|None=None,
                     limit:int=30, mode:str|None=None)->list:
        assert query_text, f'query_text is empty'

        # 1) 문서 좁히기 재검색 => 새로 탐색하지 않음 (nav 는 LLM 왕복이 비싸서)
        if doc_ids is not None:
            narrowed:list = []
            for doc_id in doc_ids:
                if doc_id in self.chunks_by_doc_id:
                    narrowed.append(self.chunks_by_doc_id[doc_id].model_copy())
            return narrowed[:limit]

        # 2) 탐색
        hits = await self.navigate_once(query_text=query_text)
        copies:list = []
        for hit in hits[:limit]:
            copies.append(hit.model_copy())
        return copies

    #------------------------------------------------------------------
    # 닫기
    #------------------------------------------------------------------
    async def aclose(self):
        if self.llm is not None and hasattr(self.llm, "aclose"):
            await self.llm.aclose()


#######################################################################################################
# nav 청크 저장소 — 넓히지 않고 그 청크만
#######################################################################################################
class NavChunkStore:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : nav_search = NavSearchStore (연 청크를 기억하고 있음)
    #------------------------------------------------------------------
    def __init__(self, nav_search:NavSearchStore):
        assert nav_search is not None, f'nav_search is empty'
        self.nav_search = nav_search

    #------------------------------------------------------------------
    # doc_id 의 청크 (없으면 빈 목록)
    #------------------------------------------------------------------
    def chunks_of(self, doc_id:str)->list:
        chunk = self.nav_search.chunks_by_doc_id.get(doc_id)
        if chunk is None:
            return []
        return [chunk.model_copy()]

    async def section_chunks(self, doc_id:str, section_id:int)->list:
        return self.chunks_of(doc_id)

    async def neighbor_chunks(self, doc_id:str, no:int, before:int, after:int)->list:
        return self.chunks_of(doc_id)

    #------------------------------------------------------------------
    # 문서 카드 — 재계획(replan)이 후보 문서로 보여 줄 제목 · 요약
    # -in : doc_ids = ['k_nav:…']
    # -out: cards:list[dict] = [{"doc_id","title","card"}]
    #------------------------------------------------------------------
    async def doc_cards(self, doc_ids:list)->list:
        cards:list = []
        for doc_id in doc_ids:
            chunk = self.nav_search.chunks_by_doc_id.get(doc_id)
            if chunk is None:
                continue
            card_text = chunk.text[:300]                              # 첫 300자를 카드로
            cards.append({"doc_id": doc_id, "title": chunk.doc_title, "card": card_text})
        return cards

    async def aclose(self):
        pass
