#----------------------------------------------------------------------
# OKF 개념 색인기 (OKF 설계서 5.2 · 5.3) — arag_parse 증분 색인기를 이어받아 문서 id · 제목 · 추가 필드만 바꾼다
# - 펼친 개념 파일 : doc_id = 'k_<번들>:<개념 id>' (경로 해시가 아니라서 다시 색인해도 바뀌지 않음)
#                    title = 표시 제목, documents.path = 원본 경로 (평가 · 인용을 원본 문서 단위로)
#                    documents.okf = {type, status, trust, concept_id, …}, documents.stage_path = 펼친 파일 경로
# - 그 밖의 파일(방해 문서 · hybrid 모드의 원본 파일)은 예전 색인과 똑같이 다룬다
# - 지우기 : 번들에서 사라진 개념 문서(k_<번들>:…)는 원본 경로가 스캔 폴더 밖이어도 지운다
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# indexer = OkfIndexer(parser=parser, embedder=embedder, store=store, config=indexer_config,
#                      staged=staged, bundle_names=["company"], recorder=recorder)
# summary = await indexer.run()
#--------------------------------------------------------------------------------

import os

from arag_core.contracts import IndexDocResult
from arag_core.recorder import NOOP_RECORDER
from arag_parse.indexer import Indexer


#######################################################################################################
# OKF 개념 색인기
#######################################################################################################
class OkfIndexer(Indexer):

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : staged = export_bundle() 결과를 합친 dict {펼친 파일 절대경로: {"doc_id","title","path","okf"}}
    # -in : bundle_names = ['company'] — 이 번들의 개념 문서만 지우기 대상
    # -in : (나머지는 Indexer 와 같음)
    #------------------------------------------------------------------
    def __init__(self, parser, embedder, store, config, staged:dict, bundle_names:list, recorder=NOOP_RECORDER):
        super().__init__(parser=parser, embedder=embedder, store=store, config=config, recorder=recorder)
        self.staged = staged                    # 펼친 파일 → 개념 정보
        self.bundle_names = list(bundle_names)  # 다루는 번들 이름들

    #------------------------------------------------------------------
    # 펼친 파일이면 그 개념 정보 (아니면 None)
    #------------------------------------------------------------------
    def staged_info(self, abs_path:str):
        return self.staged.get(os.path.abspath(abs_path))

    #------------------------------------------------------------------
    # 문서 id — 개념은 'k_<번들>:<개념 id>'
    #------------------------------------------------------------------
    def doc_id_for(self, abs_path:str, rel_path:str)->str:
        info = self.staged_info(abs_path)
        if info is None:
            return super().doc_id_for(abs_path=abs_path, rel_path=rel_path)
        return info["doc_id"]

    #------------------------------------------------------------------
    # 제목 — 개념은 표시 제목 ('경조사지원규정(2012-01-01) 2 경조사 지원기준')
    #------------------------------------------------------------------
    def title_for(self, abs_path:str, rel_path:str)->str:
        info = self.staged_info(abs_path)
        if info is None:
            return super().title_for(abs_path=abs_path, rel_path=rel_path)
        return info["title"]

    #------------------------------------------------------------------
    # 추가 필드 — 원본 경로 · OKF 정보 · 펼친 파일 경로
    #------------------------------------------------------------------
    def document_extra(self, abs_path:str, rel_path:str)->dict:
        info = self.staged_info(abs_path)
        if info is None:
            return {}
        extra = {"okf": dict(info["okf"]), "stage_path": rel_path}
        if info["path"]:
            extra["path"] = info["path"]          # 평가 · 인용은 원본 문서 경로로
        return extra

    #------------------------------------------------------------------
    # 사라진 문서 지우기 => 예전 규칙(스캔 폴더 아래 경로) + 이 번들의 개념 문서(k_<번들>:…)
    #------------------------------------------------------------------
    async def prune_missing(self, existing_docs:dict, seen_doc_ids:set, job_id:str)->list:
        results = await super().prune_missing(existing_docs=existing_docs, seen_doc_ids=seen_doc_ids, job_id=job_id)
        already_removed = {result.doc_id for result in results}    # 위에서 이미 지운 id 모음

        bundle_prefixes = [f'k_{name}:' for name in self.bundle_names]
        for doc_id, existing in existing_docs.items():
            if doc_id in seen_doc_ids or doc_id in already_removed:
                continue
            is_our_concept = False
            for prefix in bundle_prefixes:
                if doc_id.startswith(prefix):
                    is_our_concept = True
                    break
            if not is_our_concept:
                continue
            await self.store.remove_document(doc_id=doc_id)
            result = IndexDocResult(doc_id=doc_id, path=existing.get("path", ""), status="removed")
            self._record_event(job_id=job_id, result=result, reason="okf_missing")
            results.append(result)
            print(f'\t[지움] {doc_id}')
        return results
