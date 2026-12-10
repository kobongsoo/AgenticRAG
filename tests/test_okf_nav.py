#----------------------------------------------------------------------
# [bong][2026-12-09] okf_nav 탐색기 시험 (OKF/plan/OKF_nav_설계서_20261209.md)
# - 작은 번들을 임시 폴더에 만들고, 정해진 답을 돌려주는 가짜 LLM 으로 탐색 흐름을 확인한다
#   (목차 · 링크 바꾸기 · 없는 id 버리기 · ready 에서 멈춤 · 왕복 상한 · 근거 없으면 거절)
#----------------------------------------------------------------------
import asyncio
import os

from arag_core.contracts import LLMResult
from arag_okf.navigate import NavConfig, OkfNavigator

SRC = 'x-arag-src: {path: "회사문서/03.경조사지원규정_12.01.01.doc", sha256: "0"}'


#----------------------------------------------------------------------
# 시험용 번들 파일 쓰기
#----------------------------------------------------------------------
def write_file(root:str, rel_path:str, text:str):
    path = os.path.join(root, rel_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def make_bundle(root:str):
    write_file(root, "index.md", "---\nokf_version: '0.3'\ntitle: t\ndescription: d\n---\n\n# 하위 폴더\n\n"
               "* [benefits](<benefits/index.md>) - 지원 제도\n* [regulations](<regulations/index.md>) - 규정\n")
    write_file(root, "regulations/경조@2012-01-01.md",
               f"---\ntype: Regulation\ntitle: 경조사지원규정\ndescription: 경조 규정\nstatus: stable\n"
               f"x-arag-effective-date: '2012-01-01'\n{SRC}\n---\n# 조항\n\n"
               "* [2 지원기준](<경조@2012-01-01/지원기준.md>)\n* [원본](</sources/경조.md>)\n")
    write_file(root, "regulations/경조@2012-01-01/지원기준.md",
               f"---\ntype: Article\ntitle: 지원기준\nstatus: stable\nx-arag-regulation: /regulations/경조@2012-01-01.md\n{SRC}\n---\n"
               "# 본문\n\n| 본인 결혼 | 5 | 500,000 |[^s1]\n\n[^s1]: 원문\n")
    write_file(root, "benefits/경조금.md",
               "---\ntype: Benefit\ntitle: 경조금\ndescription: 경조사 때 주는 돈\nstatus: draft\n"
               "x-arag-regulations: [/regulations/경조@2012-01-01.md]\n---\n# 지급 기준\n\n- 본인 결혼 500,000원[^a1]\n\n"
               "# 근거\n\n* [지원기준](</regulations/경조@2012-01-01/지원기준.md>)\n\n[^a1]: 지원기준.\n")
    write_file(root, "sources/경조.md", f"---\ntype: Reference\ntitle: 원본\n{SRC}\n---\n원본 파일\n")
    write_file(root, "regulations/새판@2025-01-01.md",
               '---\ntype: Regulation\ntitle: 새판규정\nstatus: stable\nx-arag-src: {path: "회사문서_새판/x.doc"}\n---\n본문\n')


#######################################################################################################
# 가짜 LLM — 정해 둔 답을 차례로 돌려주고, 받은 메시지를 기록
#######################################################################################################
class FakeLLM:
    def __init__(self, replies:list):
        self.replies = list(replies)
        self.calls:list = []

    async def chat(self, messages:list, *, max_tokens:int, json_schema=None, thinking:bool=False)->LLMResult:
        self.calls.append(messages)
        text = self.replies.pop(0) if self.replies else '{"open": [], "ready": true}'
        return LLMResult(text=text, tokens_in=10, tokens_out=5)


def make_navigator(root:str, replies:list, **config_values):
    llm = FakeLLM(replies)
    nav_config = NavConfig(src_prefixes=["회사문서/"], **config_values)
    navigator = OkfNavigator(bundle_root=root, bundle_name="t", llm=llm, answer_system_prompt="답하라",
                             nav_config=nav_config)
    return navigator, llm


#----------------------------------------------------------------------
# 목차 · 보이는 범위 · 링크 바꾸기
#----------------------------------------------------------------------
def test_catalog_and_links(tmp_path):
    root = str(tmp_path)
    make_bundle(root)
    navigator, _ = make_navigator(root, [])

    assert "regulations/새판@2025-01-01" not in navigator.visible           # 새판 폴더 원본은 숨김
    assert "benefits/경조금" in navigator.visible                            # LLM 개념은 기여 규정의 원본으로 판단
    catalog = navigator.catalog_text
    assert "## benefits — 지원 제도" in catalog
    assert "- regulations/경조@2012-01-01 | Regulation | 경조사지원규정(2012-01-01) — 경조 규정" in catalog
    assert "지원기준" not in catalog                                        # 조항은 목차에 없음
    assert "sources/" not in catalog                                        # Reference 도 없음

    shown = navigator.render_for_nav("regulations/경조@2012-01-01")
    assert "[2 지원기준](regulations/경조@2012-01-01/지원기준)" in shown     # 상대 링크 → 개념 id
    assert "[원본](" not in shown and "원본" in shown                        # 원본 파일 링크는 글만

    evidence = navigator.render_for_answer("E1", "regulations/경조@2012-01-01/지원기준")
    assert evidence.startswith("[E1] 경조사지원규정 > 지원기준 (2012-01-01)")
    assert "[^s1]" not in evidence and "원문" not in evidence               # 각주 지움


#----------------------------------------------------------------------
# 탐색 흐름 — 규정 → 조항 링크 → ready, 없는 id 는 버림
#----------------------------------------------------------------------
def test_navigate_follow_link(tmp_path):
    root = str(tmp_path)
    make_bundle(root)
    replies = ['{"open": ["regulations/경조@2012-01-01.md", "benefits/없는것"], "ready": false}',
               '```json\n{"open": ["regulations/경조@2012-01-01/지원기준"], "ready": false}\n```',
               '{"open": [], "ready": true}',
               "본인 결혼 시 500,000원 [E2]"]
    navigator, llm = make_navigator(root, replies)
    result = asyncio.run(navigator.ask(question="결혼하면 얼마?"))

    assert result["nav"]["opened"] == ["regulations/경조@2012-01-01", "regulations/경조@2012-01-01/지원기준"]
    assert result["nav"]["rejected_ids"] == 1
    assert result["answer"] == "본인 결혼 시 500,000원 [E2]"
    assert result["refused"] is False
    assert result["counts"]["qwen_large"] == 4 and result["counts"]["nav_calls"] == 3
    assert result["evidence"][1]["path"] == "dataset/회사문서/03.경조사지원규정_12.01.01.doc"
    answer_user = llm.calls[-1][1]["content"]
    assert answer_user.startswith("[근거]\n[E1] 경조사지원규정") and answer_user.endswith("[질문] 결혼하면 얼마?")


#----------------------------------------------------------------------
# 왕복 상한 — max_rounds=1 이면 처음 고른 파일만 보여 주고 더 묻지 않음
#----------------------------------------------------------------------
def test_round_limit(tmp_path):
    root = str(tmp_path)
    make_bundle(root)
    navigator, llm = make_navigator(root, ['{"open": ["benefits/경조금"], "ready": false}', "답 [E1]"], max_rounds=1)
    result = asyncio.run(navigator.ask(question="경조금?"))
    assert result["nav"]["opened"] == ["benefits/경조금"]
    assert result["counts"]["nav_calls"] == 1


#----------------------------------------------------------------------
# 근거가 없으면 답 쓰기를 부르지 않고 거절
#----------------------------------------------------------------------
def test_no_evidence_refuses(tmp_path):
    root = str(tmp_path)
    make_bundle(root)
    navigator, llm = make_navigator(root, ['{"open": ["없는/파일"], "ready": false}'])
    result = asyncio.run(navigator.ask(question="주차비?"))
    assert result["refused"] is True
    assert result["counts"]["qwen_large"] == 1


#----------------------------------------------------------------------
# 긴 파일은 쪽으로 — 'id#p2' 로 다음 쪽을 열고, 없는 쪽은 버림
#----------------------------------------------------------------------
def test_long_file_pages(tmp_path):
    root = str(tmp_path)
    make_bundle(root)
    long_body = "\n".join(f'{number}번 줄 내용 가나다라마바사' for number in range(300))   # 약 6천 자
    write_file(root, "regulations/경조@2012-01-01/긴조항.md",
               f"---\ntype: Article\ntitle: 긴조항\nstatus: stable\nx-arag-regulation: /regulations/경조@2012-01-01.md\n{SRC}\n---\n"
               + long_body + "\n돌잔치는 경조사가 아니다\n")
    replies = ['{"open": ["regulations/경조@2012-01-01/긴조항"], "ready": false}',
               '{"open": ["regulations/경조@2012-01-01/긴조항#p2", "regulations/경조@2012-01-01/긴조항#p9"], "ready": false}',
               '{"open": [], "ready": true}', "답 [E2]"]
    navigator, _ = make_navigator(root, replies, file_chars=4000)
    assert navigator.page_count("regulations/경조@2012-01-01/긴조항") == 2
    assert "긴조항#p2 를 열면" in navigator.render_for_nav("regulations/경조@2012-01-01/긴조항")

    result = asyncio.run(navigator.ask(question="돌잔치?"))
    assert result["nav"]["opened"] == ["regulations/경조@2012-01-01/긴조항", "regulations/경조@2012-01-01/긴조항#p2"]
    assert result["nav"]["rejected_ids"] == 1                              # 없는 9쪽
    assert "돌잔치는 경조사가 아니다" in result["evidence"][1]["text"]
    assert result["evidence"][1]["path"] == "dataset/회사문서/03.경조사지원규정_12.01.01.doc"


#----------------------------------------------------------------------
# [bong][2026-12-09] 새 판이 범위 밖이면 옛 판 표시를 떼기
#----------------------------------------------------------------------
def test_status_in_scope():
    from arag_okf.export import status_in_scope

    class FakeConcept:
        def __init__(self, concept_id, meta, src):
            self.concept_id = concept_id
            self.meta = meta
            self.meta.setdefault("x-arag-src", {"path": src})
        def status(self):
            return self.meta.get("status", "stable")

    class FakeBundle:
        def __init__(self, concepts):
            self.concepts = {concept.concept_id: concept for concept in concepts}

    old = FakeConcept("regulations/동호회@2011", {"status": "deprecated", "superseded_by": "/regulations/동호회@2025.md"}, "회사문서/a.doc")
    new = FakeConcept("regulations/동호회@2025", {}, "회사문서_새판/b.doc")
    term = FakeConcept("terms/회원", {"status": "deprecated", "x-arag-regulations": ["/regulations/동호회@2011.md"]}, "")
    bundle = FakeBundle([old, new, term])

    assert status_in_scope(concept=old, bundle=bundle, src_prefixes=["회사문서/"]) == ("stable", "")
    assert status_in_scope(concept=old, bundle=bundle, src_prefixes=[]) == ("deprecated", "regulations/동호회@2025")
    assert status_in_scope(concept=term, bundle=bundle, src_prefixes=["회사문서/"])[0] == "stable"
