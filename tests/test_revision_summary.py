#----------------------------------------------------------------------
# AR-004 US2 판마다 '개정 요지' — 단위 시험 (모델 서버 없이 가짜 LLM, DB 는 가짜 저장소 · 시험 DB)
# - 무엇
#   T017 split_articles — '제5조(지원금)' · '제7조의2' · '부 칙' 경계 · 조문 0개 문서
#   T018 diff_articles — 추가 · 삭제 · 변경 조, 공백만 다른 조는 변경 아님
#   T019 요지 캐시 — 본문 해시 같으면 LLM 0회, --force 면 다시, 요약 숫자가 본문에 없으면 조 목록만
#   T020 부칙 시행일 — '이 규정은 2025년 4월 1일부터 시행한다' · 없으면 valid_from
#   versions --summarize 흐름 (보기 · --apply · 재실행 LLM 0 · 첫 판 · 시행일 미상 · 조문 구분 실패)
#   실제 MongoDB(있을 때만) — document_text · set_revision_summary · list_version_docs projection
# - 실행 : .venv/bin/python -m pytest tests/test_revision_summary.py -q
# - 시험 DB : agentic_rag_revision_test (끝나면 지움 — 운영 DB 는 건드리지 않음)
#----------------------------------------------------------------------
import asyncio
from types import SimpleNamespace

import pytest
from pymongo import MongoClient

from arag_adapters import MongoIndexStore
from arag_app.versions_cmd import run_versions
from arag_core.contracts import LLMResult
from arag_extract.revisions import (NO_CHANGE_SUMMARY, REVISION_VERSION, addendum_date, article_list_text,
                                    build_revision_summary, diff_articles, numbers_supported, revision_is_fresh,
                                    split_articles, summarize_revision)

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
MONGO_URI = "mongodb://127.0.0.1:27017/?directConnection=true"
TEST_DB = "agentic_rag_revision_test"

# 동호회규정 2011 판 (앞 판) — 목차 줄 · 제목 · 부칙(제1조(시행일) 포함)
CLUB_2011 = """동호회 규정
목차
제1조(목적)
제5조(지원금)

제1조(목적) 이 규정은 사내 동호회 운영에 필요한 사항을 정한다.
제2조(정의) 동호회란 회원 5인 이상의 모임을 말한다.
제5조(지원금) ① 회사는 동호회에 월 3만원을 지원한다.
② 지원금은 분기마다 정산한다.
제9조(폐지 예정) 이 조는 다음 개정 때 삭제한다.
부 칙
제1조(시행일) 이 규정은 2011년 6월 1일부터 시행한다.
"""

# 동호회규정 2025 판 (새 판) — 제2조는 공백만 다름, 제5조 금액 변경, 제7조의2 신설, 제9조 삭제, 부칙 2개
CLUB_2025 = """동호회 규정
제1조(목적) 이 규정은 사내 동호회 운영에 필요한 사항을 정한다.
제2조(정의)  동호회란   회원 5인 이상의
모임을 말한다.
제5조(지원금) ① 회사는 동호회에 월 5만원을 지원한다.
② 지원금은 분기마다 정산한다.
제7조의2(온라인 동호회) 온라인으로만 활동하는 동호회도 지원한다.
부 칙
제1조(시행일) 이 규정은 2011년 6월 1일부터 시행한다.
부칙 (2025.4.1)
이 규정은 2025년 4월 1일부터 시행한다.
"""


#######################################################################################################
# 가짜 LLM — 호출 수 · 받은 프롬프트를 기록하고 정해 둔 답을 낸다
#######################################################################################################
class FakeLLM:
    def __init__(self, answer:str="제5조 지원금 월 3만원 → 5만원, 제7조의2 온라인 동호회 조항 신설", fail:bool=False):
        self.answer = answer          # 돌려줄 요약 글
        self.fail = fail              # True 면 예외 (LLM 실패 흉내)
        self.calls:list = []          # 받은 프롬프트
        self.model_name = "fake-llm"

    async def chat(self, messages:list, *, max_tokens:int, json_schema=None, thinking:bool=False):
        self.calls.append(messages[0]["content"])
        if self.fail:
            raise RuntimeError("서버 없음")
        return LLMResult(text=self.answer)


#======================================================================
# T017 split_articles
#======================================================================
def test_split_articles_boundaries():
    parts = split_articles(CLUB_2025)
    keys = [article["key"] for article in parts["articles"]]        # 조 번호 순
    assert keys == ["제1조", "제2조", "제5조", "제7조의2"]           # 부칙 안 '제1조(시행일)' 은 본칙에 안 섞임
    titles = [article["title"] for article in parts["articles"]]
    assert titles[2] == "제5조(지원금)"
    assert titles[3] == "제7조의2(온라인 동호회)"
    assert "월 5만원" in parts["articles"][2]["body"]
    assert "분기마다" in parts["articles"][2]["body"]              # 다음 줄(②)도 같은 조
    assert len(parts["addenda"]) == 2                               # '부 칙' · '부칙 (2025.4.1)'
    assert "2025년 4월 1일" in parts["addenda"][1]


def test_split_articles_toc_and_reference_lines():
    # 목차 줄 '제5조(지원금)' 과 본문 '제5조(지원금) …' → 본문이 긴 쪽, '제5조에 따라' 는 제목 아님
    text = "제5조(지원금)\n제5조(지원금) 월 3만원.\n제5조에 따라 정산한다.\n제 6 조 의 2 (특례) 예외."
    parts = split_articles(text)
    assert [article["key"] for article in parts["articles"]] == ["제5조", "제6조의2"]
    assert "제5조에 따라 정산한다." in parts["articles"][0]["body"]
    assert parts["articles"][1]["title"] == "제6조의2(특례)"


def test_split_articles_markdown_heading():
    text = "## 제3조 (적용 범위)\n전 직원에게 적용한다.\n**제4조** 휴가\n연 15일."
    parts = split_articles(text)
    assert [article["title"] for article in parts["articles"]] == ["제3조(적용 범위)", "제4조"]


def test_split_articles_no_articles():
    # [bong][2026-12-18] 구분 없는 짧은 문서는 본문 통째로 한 단위, 비었거나 너무 길면 실패
    parts = split_articles("복리후생 안내\n동호회 지원금은 월 4만원입니다.")
    assert parts["mode"] == "whole" and [article["key"] for article in parts["articles"]] == ["본문"]
    assert split_articles("") == {"articles": [], "addenda": [], "mode": "none"}
    assert split_articles(LONG_PLAIN)["mode"] == "none"


# [bong][2026-12-18] 실제 동호회규정 형식 — MD 번호 제목, 시행일 줄은 부칙 제목 없이 본문 끝에
CLUB_HEADINGS_2011 = """동 호 회 운 영 규 정
# 1. 목적
이 규정은 임직원 상호간의 친목도모 향상을 목적으로 한다.
# 13. 동호회 지원금 지급
13.1 각 동호회 지원금은 매월 급여일에 신고된 동호회 계좌로 입금한다.
13.2 각 동호회의 지원금은 최종 신고된 보유 회원수 * 1인당 지원금(10,000원/월)으로 한다.
# 15. 기타
- 이 규정은 2011년 6월 1일부터 시행한다.
"""
CLUB_HEADINGS_2025 = CLUB_HEADINGS_2011.replace("10,000원/월", "20,000원/월") + "- 이 규정은 2025년 4월 1일부터 개정 시행한다.\n"

# [bong][2026-12-18] 실제 교통비 규정 형식 — 제목 없이 글머리만, 끝에 적용일 · 개정 시행일
BUS_2022 = """프로젝트 교통비 지원 규정
- 목적
본 규정은 프로젝트로 파견되어 업무를 수행하는 경우 교통비를 지원하는 것을 목적으로 한다.
- 지원비 내역
  - 자차를 이용할 경우, 사전에 본부장 전결로 승인을 득하여야 한다.
- 본 규정은 2016년 4월 1일부터 적용한다.
본 규정은 2022년 2월 1일부터 개정시행한다.
"""
BUS_2025 = BUS_2022.replace("본 규정은 2022년 2월 1일부터 개정시행한다.\n",
                            "- 한도 금액은 최대 30만원까지로 한다.\n본 규정은 2025년 7월 1일부터 개정시행한다.\n")
LONG_PLAIN = "교통비 안내문 조문 없음 긴 글. " * 600          # 8,000자 넘는 구분 없는 글 → 조문 구분 실패


def test_split_headings_moves_date_lines():
    prev = split_articles(CLUB_HEADINGS_2011)
    cur = split_articles(CLUB_HEADINGS_2025)
    assert cur["mode"] == "headings"
    assert [article["title"] for article in cur["articles"]] == ["1. 목적", "13. 동호회 지원금 지급", "15. 기타"]
    diff = diff_articles(prev["articles"], cur["articles"])
    assert diff["changed"] == ["13. 동호회 지원금 지급"]                # 시행일 줄은 비교에서 빠짐 (15. 기타 는 그대로)
    assert addendum_date(cur["addenda"], fallback="2025-04-01") == ("2025-04-01", "addendum")


def test_split_whole_document_and_last_date():
    prev = split_articles(BUS_2022)
    cur = split_articles(BUS_2025)
    assert prev["mode"] == "whole" and cur["mode"] == "whole"
    assert "개정시행" not in cur["articles"][0]["body"]
    diff = diff_articles(prev["articles"], cur["articles"])
    assert diff["changed"] == ["본문(조문 구분 없음)"]
    # 적용일(2016) · 개정 시행일(2022) 이 한 글에 있으면 뒤의 것
    assert addendum_date(prev["addenda"], fallback="2022-01-25") == ("2022-02-01", "addendum")
    assert addendum_date(cur["addenda"], fallback="2025-07-01") == ("2025-07-01", "addendum")
    # 같은 본문 (시행일 줄만 다름) → 변경 없음
    same = split_articles(BUS_2022.replace("2022년 2월 1일", "2023년 3월 1일"))
    assert diff_articles(prev["articles"], same["articles"])["changed"] == []


def test_addendum_date_older_than_version_is_enactment():
    # 취업규칙 2020 판 부칙엔 최초 시행일(2007)만 → 판 시행일로
    assert addendum_date(["부 칙\n제3조(시행일) 본 규칙은 2007 년 9월 14일부터 시행한다."], fallback="2020-09-10") == \
        ("2020-09-10", "valid_from")


#======================================================================
# T018 diff_articles
#======================================================================
def test_diff_articles_added_removed_changed():
    prev = split_articles(CLUB_2011)["articles"]
    cur = split_articles(CLUB_2025)["articles"]
    diff = diff_articles(prev, cur)
    assert diff["changed"] == ["제5조(지원금)"]                     # 제2조는 공백만 달라 변경 아님
    assert diff["added"] == ["제7조의2(온라인 동호회)"]
    assert diff["removed"] == ["제9조(폐지 예정)"]
    kinds = [(pair["key"], pair["kind"]) for pair in diff["pairs"]]
    assert kinds == [("제5조", "changed"), ("제7조의2", "added"), ("제9조", "removed")]
    assert article_list_text(diff) == ("변경: 제5조(지원금) · 신설: 제7조의2(온라인 동호회) · "
                                       "삭제: 제9조(폐지 예정)")


def test_diff_articles_whitespace_only_is_same():
    prev = split_articles("제1조(목적) 이 규정은\n사내 동호회를 정한다.")["articles"]
    cur = split_articles("제1조(목적)   이 규정은 사내   동호회를 정한다.")["articles"]
    diff = diff_articles(prev, cur)
    assert diff == {"added": [], "removed": [], "changed": [], "pairs": []}
    assert article_list_text(diff) == NO_CHANGE_SUMMARY


#======================================================================
# T020 부칙 시행일
#======================================================================
def test_addendum_date_latest_addendum():
    addenda = split_articles(CLUB_2025)["addenda"]
    assert addendum_date(addenda, fallback="2025-04-01") == ("2025-04-01", "addendum")    # 마지막 부칙
    addenda_2011 = split_articles(CLUB_2011)["addenda"]
    assert addendum_date(addenda_2011) == ("2011-06-01", "addendum")


def test_addendum_date_dot_format_and_fallback():
    assert addendum_date(["부칙\n이 규정은 2022. 1. 25.부터 시행한다."]) == ("2022-01-25", "addendum")
    assert addendum_date(["부칙\n이 규정은 공포한 날부터 시행한다."], fallback="2022-01-25") == ("2022-01-25", "valid_from")
    assert addendum_date([], fallback=None) == (None, "none")
    assert addendum_date(["이 규정은 2025년 2월 30일부터 시행한다."], fallback="2025-03-01") == ("2025-03-01", "valid_from")


#======================================================================
# T019 요약 · 캐시
#======================================================================
def test_summarize_revision_llm_and_number_check():
    diff = diff_articles(split_articles(CLUB_2011)["articles"], split_articles(CLUB_2025)["articles"])

    # 1) 숫자가 본문에 다 있음 → LLM 요약 채택, LLM 에는 바뀐 조만 들어감 (제1조 · 제2조 본문 없음)
    llm = FakeLLM()
    result = asyncio.run(summarize_revision(llm=llm, diff=diff))
    assert result["source"] == "llm" and result["llm_calls"] == 1
    assert result["summary"].startswith("제5조 지원금 월 3만원 → 5만원")
    assert "월 3만원" in llm.calls[0] and "월 5만원" in llm.calls[0]
    assert "사내 동호회 운영에 필요한" not in llm.calls[0]

    # 2) 본문에 없는 숫자(8만원 — 7 은 제7조의2 에 있어 통과하므로 8) → 요약 버리고 조 목록
    bad_llm = FakeLLM(answer="제5조 지원금 월 8만원으로 인상")
    result = asyncio.run(summarize_revision(llm=bad_llm, diff=diff))
    assert result["source"] == "articles"
    assert result["summary"] == article_list_text(diff)
    assert "8" in result["note"]

    # 3) LLM 실패 → 조 목록 (예외 안 냄)
    result = asyncio.run(summarize_revision(llm=FakeLLM(fail=True), diff=diff))
    assert result["source"] == "articles" and "LLM 실패" in result["note"]

    # 4) 바뀐 조가 상한보다 많음 → 전면 개정, LLM 호출 없음
    bulk_llm = FakeLLM()
    result = asyncio.run(summarize_revision(llm=bulk_llm, diff=diff, max_articles=2))
    assert result["source"] == "bulk" and bulk_llm.calls == []
    assert result["summary"].startswith("전면 개정")
    assert result["summary"].endswith("(신설: 제7조의2(온라인 동호회))")          # 신설 조 제목


def test_summarize_revision_no_change_no_llm():
    llm = FakeLLM()
    diff = {"added": [], "removed": [], "changed": [], "pairs": []}
    result = asyncio.run(summarize_revision(llm=llm, diff=diff))
    assert result == {"summary": NO_CHANGE_SUMMARY, "source": "none", "llm_calls": 0, "note": ""}
    assert llm.calls == []


def test_numbers_supported():
    assert numbers_supported("월 30,000원 → 50000원", "30000원 50,000원") == (True, [])
    assert numbers_supported("12일", "10일") == (False, ["12"])


def test_build_revision_summary_record_and_freshness():
    llm = FakeLLM()
    record, info = asyncio.run(build_revision_summary(llm=llm, prev_id="d_club11", prev_valid_from="2011-06-01",
                                                      prev_text=CLUB_2011, cur_text=CLUB_2025,
                                                      cur_valid_from="2025-04-01", model="fake-llm",
                                                      now="2026-12-18T00:00:00+00:00"))
    assert info == {"llm_calls": 1, "reason": ""}
    assert record["prev_id"] == "d_club11" and record["prev_valid_from"] == "2011-06-01"
    assert record["changed"] == ["제5조(지원금)"] and record["added"] == ["제7조의2(온라인 동호회)"]
    assert record["addendum_date"] == "2025-04-01" and record["addendum_source"] == "addendum"
    assert record["summary_source"] == "llm" and record["model"] == "fake-llm"
    assert record["split_mode"] == "articles"                       # [bong][2026-12-18] 나눈 방식 기록
    assert record["version"] == REVISION_VERSION

    # 캐시 판단 — 같으면 fresh, 앞 판 · 본문 · 형식 판이 바뀌면 다시
    assert revision_is_fresh(record, "d_club11", CLUB_2011, CLUB_2025) == (True, "")
    assert revision_is_fresh(record, "d_club11", CLUB_2011 + "\n  ", CLUB_2025) == (True, "")   # 공백만 더함
    assert revision_is_fresh(record, "d_club18", CLUB_2011, CLUB_2025) == (False, "앞 판 바뀜")
    assert revision_is_fresh(record, "d_club11", CLUB_2011, CLUB_2025 + "제8조(신설) 새 조.") == (False, "본문 바뀜")
    assert revision_is_fresh(dict(record, version="rev/-1"), "d_club11", CLUB_2011, CLUB_2025) == (False, "형식 판 바뀜")
    assert revision_is_fresh(None, "d_club11", CLUB_2011, CLUB_2025) == (False, "요지 없음")


def test_build_revision_summary_without_articles():
    llm = FakeLLM()
    record, info = asyncio.run(build_revision_summary(llm=llm, prev_id="d_a", prev_valid_from="2020-01-01",
                                                      prev_text=LONG_PLAIN, cur_text=CLUB_2025,
                                                      cur_valid_from="2025-04-01"))
    assert record is None and info == {"llm_calls": 0, "reason": "조문 구분 실패"}
    assert llm.calls == []


#======================================================================
# versions --summarize 흐름 (가짜 저장소 · 가짜 LLM)
#======================================================================
class FakeCollection:
    async def count_documents(self, query):
        return 0


class FakeRevisionStore:
    def __init__(self, docs:list, texts:dict):
        self.docs = docs                        # documents 행 (revision_summary 를 여기에 씀)
        self.texts = texts                      # {doc_id: 본문}
        self.text_reads:list = []
        self.db = SimpleNamespace(chunks=FakeCollection())

    async def list_version_docs(self):
        rows:list = []
        for doc in self.docs:
            rows.append(dict(doc))
        return rows

    async def document_text(self, doc_id:str):
        self.text_reads.append(doc_id)
        return self.texts[doc_id]

    async def set_revision_summary(self, doc_id:str, summary:dict):
        for doc in self.docs:
            if doc["_id"] == doc_id:
                doc["revision_summary"] = summary
                return True
        return False


def make_store()->FakeRevisionStore:
    docs = [{"_id": "d_club11", "title": "07.동호회규정_11.06.01"},
            {"_id": "d_club25", "title": "07.동호회규정_25.04.01"},
            {"_id": "d_club_x", "title": "07.동호회규정"},                    # 시행일 미상 — 사슬 밖
            {"_id": "d_bus22", "title": "27.프로젝트 교통비 지원_22.01.25"},
            {"_id": "d_bus25", "title": "27.프로젝트 교통비 지원_25.07.01"},
            {"_id": "d_misc", "title": "복리후생 안내"}]
    texts = {"d_club11": CLUB_2011, "d_club25": CLUB_2025, "d_club_x": "", "d_misc": "",
             "d_bus22": LONG_PLAIN, "d_bus25": LONG_PLAIN + "개정"}     # 구분 없는 긴 글 → 조문 구분 실패
    return FakeRevisionStore(docs=docs, texts=texts)


def run_summarize(store, llm, apply:bool=False, force:bool=False)->str:
    config = {"mongo": {"db": "fake"}, "versions": {"summary_max_articles": 12}}
    args = SimpleNamespace(apply=apply, as_of="2026-12-01", summarize=True, force=force)
    return asyncio.run(run_versions(config=config, args=args, store=store, llm=llm))


def test_versions_summarize_view_apply_rerun(capsys):
    store = make_store()

    # 1) 보기만 — LLM 1회, 저장 안 함
    llm = FakeLLM()
    assert run_summarize(store, llm) == 0
    output = capsys.readouterr().out
    assert len(llm.calls) == 1
    assert "revision_summary" not in store.docs[1]
    assert "첫 판 (요지 없음)" in output                               # 동호회 2011 · 교통비 2022
    assert "시행일 미상 (사슬 밖, 요지 없음)" in output                 # 07.동호회규정 (날짜 없음)
    assert "조문 구분 실패" in output                                  # 교통비 — 조문 없음
    assert "개정: 제5조 지원금 월 3만원 → 5만원" in output
    assert "부칙 시행일: 2025-04-01 (addendum)" in output

    # 2) --apply — 저장
    llm = FakeLLM()
    run_summarize(store, llm, apply=True)
    capsys.readouterr()
    assert len(llm.calls) == 1
    saved = store.docs[1]["revision_summary"]
    assert saved["prev_id"] == "d_club11" and saved["summary_source"] == "llm"

    # 3) 다시 실행 — 본문 그대로라 LLM 0회 (SC-005)
    llm = FakeLLM()
    run_summarize(store, llm, apply=True)
    output = capsys.readouterr().out
    assert llm.calls == []
    assert "저장된 요지 그대로 (건너뜀)" in output

    # 4) --force — 해시가 같아도 다시
    llm = FakeLLM(answer="제5조 지원금 3만원에서 5만원으로")
    run_summarize(store, llm, apply=True, force=True)
    capsys.readouterr()
    assert len(llm.calls) == 1
    assert store.docs[1]["revision_summary"]["summary"] == "제5조 지원금 3만원에서 5만원으로"

    # 5) 판 메타 보기(--summarize 없이)에도 저장된 요지 한 줄
    args = SimpleNamespace(apply=False, as_of="2026-12-01")              # 옛 인자 (summarize · force 없음)
    asyncio.run(run_versions(config={"mongo": {"db": "fake"}}, args=args, store=store, llm=None))
    output = capsys.readouterr().out
    assert "개정: 제5조 지원금 3만원에서 5만원으로" in output


#======================================================================
# 실제 MongoDB (있을 때만) — document_text · set_revision_summary · list_version_docs
#======================================================================
def mongo_ready()->str:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        client.close()
    except Exception as e:
        return f'MongoDB 없음: {e}'
    return ""


@pytest.mark.skipif(mongo_ready() != "", reason=mongo_ready())
def test_mongo_document_text_and_revision_summary():
    client = MongoClient(MONGO_URI)
    client.drop_database(TEST_DB)
    db = client[TEST_DB]
    db.documents.insert_one({"_id": "d_club25", "title": "07.동호회규정_25.04.01", "status": "ok"})
    # 청크 순서를 섞어 넣음 — no 순서로 이어 붙여야 하고 접두 줄 '[문서 > 절]' 은 떼야 한다
    db.chunks.insert_many([
        {"_id": "d_club25:1", "doc_id": "d_club25", "no": 1, "doc_title": "07.동호회규정_25.04.01",
         "text": "[07.동호회규정_25.04.01 > 제5조]\n제5조(지원금) 월 5만원.\n\n[07.동호회규정_25.04.01 > 제6조]"},   # 중간 접두 줄도 뗌
        {"_id": "d_club25:0", "doc_id": "d_club25", "no": 0, "text": "[07.동호회규정 > 제1조]\n제1조(목적) 동호회."},
        {"_id": "d_other:0", "doc_id": "d_other", "no": 0, "text": "다른 문서"}])

    async def scenario():
        store = MongoIndexStore(uri=MONGO_URI, db=TEST_DB)
        try:
            text = await store.document_text("d_club25")
            saved = await store.set_revision_summary("d_club25", {"summary": "제5조 지원금 변경", "prev_id": "d_club11"})
            missing = await store.set_revision_summary("d_none", {"summary": "x"})
            rows = await store.list_version_docs()
        finally:
            await store.aclose()
        return text, saved, missing, rows

    try:
        text, saved, missing, rows = asyncio.run(scenario())
    finally:
        client.drop_database(TEST_DB)
        client.close()

    assert text == "제1조(목적) 동호회.\n제5조(지원금) 월 5만원.\n"
    assert [article["key"] for article in split_articles(text)["articles"]] == ["제1조", "제5조"]
    assert saved is True and missing is False
    assert rows[0]["revision_summary"]["summary"] == "제5조 지원금 변경"


#======================================================================
# [bong][2026-12-18] 새 조가 끼어들어 뒤 조 번호가 밀려도 같은 조끼리 짝 (취업규칙 2020 판 제19조 신설)
#======================================================================
def test_diff_articles_renumbered_by_name():
    prev = split_articles("## 제18조 (육아휴직)\n육아휴직 1년.\n## 제19조 (복직)\n휴직 끝나면 복직한다.\n"
                          "## 제20조 (근무형태)\n주 5일.")["articles"]
    cur = split_articles("## 제18조 (육아휴직)\n육아휴직 1년.\n## 제19조 (가족돌봄휴직)\n연간 90일.\n"
                         "## 제20조 (복직)\n휴직 끝나면 복직한다.\n## 제21조 (근무형태)\n주 5일 · 시차출근.")["articles"]
    diff = diff_articles(prev, cur)
    assert diff["added"] == ["제19조(가족돌봄휴직)"]
    assert diff["changed"] == ["제21조(근무형태)"]             # 번호만 밀린 제20조(복직)는 변경 아님
    assert diff["removed"] == []
