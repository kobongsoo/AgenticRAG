#----------------------------------------------------------------------
# [bong][2026-12-01] 계약 → 프롬프트 글 (여러 블록이 같은 모양으로 쓰도록)
# - 블록끼리는 서로 import 하지 않으므로(16.5) 공용 서식은 여기에 둔다
#----------------------------------------------------------------------
from .contracts import Evidence, Fact

__all__ = ["format_facts", "format_evidence"]


#----------------------------------------------------------------------
# 사실 목록을 글로 => 'F1 [E1] 경조휴가는 5일이다 (원문: "…")' — Reason · Generate 에 넣는 모양
# -in : facts = [Fact], topics = [Topic] (주어지면 주제별로)
# -out: text:str
#----------------------------------------------------------------------
def format_facts(facts:list, topics:list|None=None)->str:
    fact_by_id = {fact.fid: fact for fact in facts}         # fid → Fact
    lines:list = []

    def fact_line(fact:Fact)->str:
        eid_text = ",".join(fact.eids)
        return f'- {fact.fid} [{eid_text}] {fact.claim} (원문: "{fact.quote}")'

    if not topics:
        for fact in facts:
            lines.append(fact_line(fact))
        return "\n".join(lines)

    for topic in topics:
        lines.append(f'## {topic.name}')
        for fact_id in topic.fact_ids:
            if fact_id in fact_by_id:
                lines.append(fact_line(fact_by_id[fact_id]))
    return "\n".join(lines)


#----------------------------------------------------------------------
# 근거 하나 → '[E1] 문서 > 절 (p.3-4)\n본문'
#   [bong][2026-12-16] AR-003 판 묶음 문서면 '[E1] 문서 (2025-04-01 시행 · 현행) > 절' — 상충 근거가 어느 판인지 보이게
# -in : item = Evidence
# -out: text:str
#----------------------------------------------------------------------
def format_evidence(item:Evidence)->str:
    doc_part = item.doc_title
    if item.version:
        doc_part = f'{item.doc_title} ({item.version})'     # [bong][2026-12-16] 판 표시 (판 묶음 밖 문서는 그대로)
    title_parts = [doc_part] + list(item.path)
    header = " > ".join(title_parts)
    #-------------------------------------------------------------------
    if item.page_from is not None and item.page_to is not None and item.page_from != item.page_to:
        header += f' (p.{item.page_from}-{item.page_to})'
    #-------------------------------------------------------------------
    elif item.page_from is not None:
        header += f' (p.{item.page_from})'
    return f'[{item.eid}] {header}\n{item.text}'
