#----------------------------------------------------------------------
# AR-005 RAGAS 채점 단위 시험 — 모델 서버 없이 돈다 (가짜 채점 LLM · 가짜 임베딩)
# - 대상 : arag_app.ragas_eval (자기 채점 거부 · 옛 결과 거부 · 설치 안 됨 · 외부 주소 차단 · 채점 · 저장 형식)
#          arag_app.evaluate (결과 줄에 근거 글 저장 · report 에 RAGAS)
# - 근거 : specs/AR-005-otel-ragas-export/spec.md US2 · FR-005~006, tasks T009
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_evaluate_ragas.py -q
# - ragas 가 필요한 시험만 ragas 가 없으면 건너뜀
#----------------------------------------------------------------------
import asyncio
import json
import os
import socket
import sys
import threading

import httpx
import pytest

from arag_app import evaluate
from arag_app.evaluate import report, save_evidence_text_enabled
from arag_app.ragas_eval import (BlockedHostError, allow_only_hosts, build_samples, check_self_judge,
                                 extract_json_object, judge_short_name, run_ragas)

ANSWER_LLM = {"url": "http://127.0.0.1:8085/v1/chat/completions", "model": "/Volumes/데이터/model/qwen4-35b-a3b-reap25-ssd"}
OTHER_JUDGE = {"url": "http://127.0.0.1:8090/v1/chat/completions", "model": "mlx-community/Qwen3.8-27B-4bit"}

# 평가 문항 — 답 있음 2 · 답 없음 1
ITEMS = [
    {"id": "A001", "type": "single", "history": [], "question": "결혼하면 경조금 얼마?",
     "reference": "본인 결혼 시 경조금 50만원과 휴가 5일.", "answerable": True, "doc_paths": []},
    {"id": "A002", "type": "multi", "history": [{"q": "출산 휴가는?", "a": "10일"}], "question": "그럼 경조금은?",
     "reference": "배우자 출산 경조금은 없음.", "answerable": True, "doc_paths": []},
    {"id": "U001", "type": "unanswerable", "history": [], "question": "암호화 키 갱신 주기는?",
     "reference": "문서에 해당 내용이 없음", "answerable": False, "doc_paths": []},
]


#----------------------------------------------------------------------
# 결과 줄 만들기 (eval run 이 쓰는 모양의 필요한 칸만)
#----------------------------------------------------------------------
def make_rows(with_text:bool=True)->list:
    rows = [
        {"id": "A001", "set": "v2", "type": "single", "answerable": True, "refused": False,
         "answer": "경조금 50만원과 휴가 5일입니다.", "evidence_texts": ["본인 결혼 5일 500,000 화환", "기타 규정"]},
        {"id": "A002", "set": "v2", "type": "multi", "answerable": True, "refused": True,
         "answer": "문서에서 찾지 못했습니다.", "evidence_texts": ["배우자 출산 휴가 10일"]},
        {"id": "U001", "set": "v2", "type": "unanswerable", "answerable": False, "refused": True,
         "answer": "문서에서 찾지 못했습니다.", "evidence_texts": ["암호화 모듈 설명"]},
        {"id": "E001", "set": "v2", "type": "single", "answerable": True, "error": "TimeoutError"},   # 오류 줄은 빠짐
    ]
    if not with_text:
        for row in rows:
            row.pop("evidence_texts", None)
    return rows


#----------------------------------------------------------------------
# 임시 폴더에 평가셋 · 결과 파일을 쓰고 설정 dict 를 돌려줌
#----------------------------------------------------------------------
def make_config(tmp_path, rows:list, judge:dict|None=None, allow_self:bool=False)->dict:
    evalset_path = tmp_path / "evalset_v2.jsonl"
    with open(evalset_path, "w", encoding="utf-8") as f:
        for item in ITEMS:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    with open(runs_dir / "r1.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    judge_section = dict(judge or OTHER_JUDGE)
    judge_section["allow_self_judge"] = allow_self
    return {
        "_root": str(tmp_path),
        "llm": dict(ANSWER_LLM),
        "embed": {"url": "http://10.10.4.10:18002/v1/embeddings", "model": "bge-m3-ko"},
        "eval": {"runs_dir": str(runs_dir), "evalset_v2": str(evalset_path), "doc_prefix": "dataset/",
                 "distractor_prefix": "dataset/방해/", "ragas": {"judge": judge_section}},
    }


#######################################################################################################
# 자기 채점 · 설정 · 옛 결과 · 설치 검사 — ragas 없이도 도는 시험
#######################################################################################################

#----------------------------------------------------------------------
# 주소 또는 모델이 같으면 자기 채점 (localhost = 127.0.0.1, 끝 / 무시)
#----------------------------------------------------------------------
def test_check_self_judge():
    assert check_self_judge(dict(ANSWER_LLM), ANSWER_LLM)
    assert check_self_judge({"url": "http://localhost:8085/v1/chat/completions/", "model": "x"}, ANSWER_LLM)
    assert check_self_judge({"url": "http://127.0.0.1:9999/v1/chat/completions", "model": ANSWER_LLM["model"]}, ANSWER_LLM)
    assert not check_self_judge(OTHER_JUDGE, ANSWER_LLM)


def test_self_judge_is_refused(tmp_path):
    config = make_config(tmp_path, make_rows(), judge=ANSWER_LLM)
    summary, exit_code = asyncio.run(run_ragas(config=config, name="r1"))
    assert exit_code == 2
    assert summary["error"] == "self_judge"


def test_missing_judge_is_refused(tmp_path):
    config = make_config(tmp_path, make_rows(), judge={"url": "", "model": ""})
    summary, exit_code = asyncio.run(run_ragas(config=config, name="r1"))
    assert exit_code == 2
    assert summary["error"] == "no_judge"


def test_old_result_without_evidence_text_is_refused(tmp_path):
    config = make_config(tmp_path, make_rows(with_text=False))
    summary, exit_code = asyncio.run(run_ragas(config=config, name="r1"))
    assert exit_code == 2
    assert summary["error"] == "no_evidence_text"


def test_ragas_not_installed(tmp_path, monkeypatch):
    # sys.modules 에 None 을 넣으면 import 가 ImportError 를 냄 — 설치 안 된 환경 흉내 (spec US2-2)
    monkeypatch.setitem(sys.modules, "ragas.metrics.collections", None)
    config = make_config(tmp_path, make_rows())
    summary, exit_code = asyncio.run(run_ragas(config=config, name="r1"))
    assert exit_code == 2
    assert summary["error"] == "ragas_not_installed"
    assert os.path.isfile(os.path.join(config["eval"]["runs_dir"], "r1.jsonl"))     # 평가 결과는 그대로


#----------------------------------------------------------------------
# 표본 — 답 없음은 precision · recall 빼고, 거절은 faithfulness 빼고, 오류 줄은 없음, 멀티턴은 앞 질문 포함
#----------------------------------------------------------------------
def test_build_samples_skip_rules(tmp_path):
    config = make_config(tmp_path, make_rows())
    rows = evaluate.read_jsonl(os.path.join(config["eval"]["runs_dir"], "r1.jsonl"))
    items_by_id = {item["id"]: item for item in ITEMS}
    samples = {sample["id"]: sample for sample in build_samples(rows=rows, items_by_id=items_by_id)}

    assert set(samples) == {"A001", "A002", "U001"}
    assert samples["A001"]["skip"] == {}
    assert samples["A002"]["skip"] == {"faithfulness": "refused"}
    assert "이전 질문: 출산 휴가는?" in samples["A002"]["user_input"]
    assert samples["U001"]["skip"] == {"context_precision": "unanswerable", "context_recall": "unanswerable",
                                       "faithfulness": "refused"}

    old_rows = [{"id": "A001", "answerable": True, "refused": False, "answer": "x"}]
    old_samples = build_samples(rows=old_rows, items_by_id=items_by_id)
    assert set(old_samples[0]["skip"].values()) == {"no_evidence_text"}


def test_judge_short_name_and_json_extract():
    assert judge_short_name("mlx-community/Qwen3.8-27B-4bit") == "qwen3.8-27b-4bit"
    assert judge_short_name("/Volumes/데이터/model/qwen4-35b-a3b-ssd/") == "qwen4-35b-a3b-ssd"
    assert extract_json_object('<think>음</think>```json\n{"verdict": 1, "reason": "r"}\n```') == {"verdict": 1, "reason": "r"}


#######################################################################################################
# 외부 주소 차단 (FR-005c · SC-004)
#######################################################################################################

#----------------------------------------------------------------------
# 허용 목록 밖 주소는 이름 찾기 · 연결 모두 막히고 기록됨, 허용 주소는 됨, 끝나면 원래대로
#----------------------------------------------------------------------
def test_allow_only_hosts_blocks_outside():
    # 허용 주소용 작은 서버 (127.0.0.1, 응답 한 번)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]

    def serve_once():
        connection, _ = server.accept()
        connection.recv(1024)
        connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
        connection.close()

    thread = threading.Thread(target=serve_once, daemon=True)
    thread.start()

    original_getaddrinfo = socket.getaddrinfo
    with allow_only_hosts(["localhost"]) as blocked:
        # 1) 허용 — localhost 는 127.0.0.1 과 같은 것으로 봄
        response = httpx.get(f"http://127.0.0.1:{port}/", trust_env=False)
        assert response.text == "ok"
        # 2) 외부 이름 — 이름 찾기에서 막힘 (요청이 밖으로 나가지 않음)
        with pytest.raises(httpx.ConnectError):
            httpx.get("https://api.openai.com/v1/embeddings", trust_env=False)
        # 3) 외부 IP 직접 — 연결에서 막힘
        with pytest.raises(BlockedHostError):
            raw = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                raw.connect(("8.8.8.8", 443))
            finally:
                raw.close()
    hosts = [attempt["host"] for attempt in blocked]
    assert "api.openai.com" in hosts
    assert "8.8.8.8" in hosts
    assert socket.getaddrinfo is original_getaddrinfo                # 끝나면 원래대로
    server.close()


#######################################################################################################
# 채점 · 저장 형식 — 가짜 채점 LLM (ragas 필요)
#######################################################################################################

#----------------------------------------------------------------------
# 가짜 채점기 만들기 => 응답 모델 이름을 보고 정해진 판정을 돌려줌
#   ContextPrecision 은 첫 근거만 '쓸모 있음', Recall 은 문장 2개 중 1개 근거 있음, 충실도는 문장 2개 모두 근거 있음
# -option : fail_on = 이 응답 모델이면 형식 오류를 냄 (그 지표만 null 이 되는지 보려고)
#----------------------------------------------------------------------
def make_fake_judge(fail_on:str=""):
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms.base import InstructorBaseRagasLLM

    class FakeJudge(InstructorBaseRagasLLM):
        def __init__(self):
            self.calls = 0
            self.precision_calls = 0

        async def agenerate(self, prompt, response_model):
            self.calls += 1
            model_name = response_model.__name__
            if model_name == fail_on:
                raise ValueError("채점 응답 형식 오류")
            if model_name == "ContextPrecisionOutput":
                self.precision_calls += 1
                verdict = 1 if "500,000" in prompt else 0       # 첫 근거(500,000 이 든 글)만 쓸모 있음
                return response_model(reason="r", verdict=verdict)
            if model_name == "ContextRecallOutput":
                return response_model(classifications=[
                    {"statement": "경조금 50만원", "reason": "r", "attributed": 1},
                    {"statement": "휴가 5일", "reason": "r", "attributed": 0}])
            if model_name == "StatementGeneratorOutput":
                return response_model(statements=["경조금은 50만원이다.", "휴가는 5일이다."])
            if model_name == "NLIStatementOutput":
                return response_model(statements=[
                    {"statement": "경조금은 50만원이다.", "reason": "r", "verdict": 1},
                    {"statement": "휴가는 5일이다.", "reason": "r", "verdict": 1}])
            raise ValueError(f"모르는 응답 모델:{model_name}")

        def generate(self, prompt, response_model):
            return asyncio.run(self.agenerate(prompt, response_model))

    class FakeEmbeddings(BaseRagasEmbedding):
        def __init__(self):
            super().__init__(cache=None)
            self.calls = 0

        def embed_text(self, text, **kwargs):
            self.calls += 1
            return [0.1, 0.2, 0.3]

        async def aembed_text(self, text, **kwargs):
            self.calls += 1
            return [0.1, 0.2, 0.3]

    return FakeJudge(), FakeEmbeddings()


def test_run_ragas_scores_and_files(tmp_path):
    pytest.importorskip("ragas")
    config = make_config(tmp_path, make_rows())
    judge, embeddings = make_fake_judge()
    summary, exit_code = asyncio.run(run_ragas(config=config, name="r1", judge_llm=judge, embeddings=embeddings))
    assert exit_code == 0
    assert embeddings.calls == 1                                         # 채점 전 임베딩 연결 확인 1회

    runs_dir = config["eval"]["runs_dir"]
    rows_path = os.path.join(runs_dir, "r1.ragas.qwen3.8-27b-4bit.jsonl")
    summary_path = os.path.join(runs_dir, "r1.ragas.qwen3.8-27b-4bit.json")
    assert os.path.isfile(rows_path) and os.path.isfile(summary_path)   # 채점 모델 이름이 파일에 남음 (US2-6)

    score_rows = {row["id"]: row for row in evaluate.read_jsonl(rows_path)}
    assert set(score_rows) == {"A001", "A002", "U001"}
    assert score_rows["A001"]["context_recall"] == 0.5
    assert score_rows["A001"]["faithfulness"] == 1.0
    assert score_rows["A002"]["faithfulness"] is None                    # 거절 — 뺌
    assert score_rows["U001"]["context_recall"] is None                  # 답 없음 — 뺌
    assert score_rows["A001"]["judge_model"] == OTHER_JUDGE["model"]

    with open(summary_path, encoding="utf-8") as f:
        ragas_run = json.load(f)
    assert ragas_run["self_judge"] is False
    assert ragas_run["judge"]["model"] == OTHER_JUDGE["model"]
    assert ragas_run["embed"]["model"] == "bge-m3-ko"
    assert ragas_run["item_count"] == 3
    assert ragas_run["blocked"] == []                                    # 가짜라 밖으로 나간 시도 없음
    assert summary["faithfulness.n"] == 1
    assert summary["faithfulness.skipped"] == {"refused": 2}
    assert summary["context_recall.skipped"] == {"unanswerable": 1}
    assert summary["context_recall"] == 0.5
    assert summary["context_precision"] == 0.5                          # A001 [1, 0] → 1.0, A002 [0] → 0.0 의 평균
    assert summary["null_count"] == 0

    # eval report 에 AC 옆 RAGAS 로 보임 (FR-006) — report 는 timings 등 다른 칸도 읽으므로 그 칸만 채운 결과로
    full_rows:list = []
    for row in make_rows():
        if "error" in row:
            continue
        row.update({"timings_ms": {"total": 1000}, "counts": {"jev": 1, "qwen_large": 1, "evidence_tokens": 10,
                                                              "tokens_in_large": 1, "tokens_out_large": 1}})
        full_rows.append(row)
    with open(os.path.join(runs_dir, "r1.jsonl"), "w", encoding="utf-8") as f:
        for row in full_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report_summary = report(config=config, name="r1")
    assert report_summary["ragas"]["qwen3.8-27b-4bit"]["context_recall"] == 0.5
    assert report_summary["ragas"]["qwen3.8-27b-4bit"]["judge_model"] == OTHER_JUDGE["model"]


#----------------------------------------------------------------------
# 채점 형식 오류는 그 지표만 null, 비운 수를 셈 / 다시 돌리면 꼬리표로 구분 + 안정성 비교 / 자기 채점 허용 표시
#----------------------------------------------------------------------
def test_run_ragas_null_tag_and_self_judge(tmp_path):
    pytest.importorskip("ragas")
    config = make_config(tmp_path, make_rows())
    judge, embeddings = make_fake_judge(fail_on="ContextRecallOutput")
    summary, exit_code = asyncio.run(run_ragas(config=config, name="r1", judge_llm=judge, embeddings=embeddings))
    assert exit_code == 0
    assert summary["context_recall"] is None
    assert summary["context_recall.null"] == 2                         # A001 · A002 (U001 은 뺌)
    assert summary["null_count"] == 2

    judge2, embeddings2 = make_fake_judge()
    summary2, _ = asyncio.run(run_ragas(config=config, name="r1", tag="t2", judge_llm=judge2, embeddings=embeddings2))
    assert os.path.isfile(os.path.join(config["eval"]["runs_dir"], "r1.ragas.qwen3.8-27b-4bit.t2.json"))
    assert "stability_max_diff" in summary2                            # 같은 채점 모델 결과와 비교 (SC-005)

    self_dir = tmp_path / "self"
    self_dir.mkdir()
    self_config = make_config(self_dir, make_rows(), judge=ANSWER_LLM, allow_self=True)
    judge3, embeddings3 = make_fake_judge()
    summary3, exit_code3 = asyncio.run(run_ragas(config=self_config, name="r1", judge_llm=judge3, embeddings=embeddings3))
    assert exit_code3 == 0
    assert summary3["self_judge"] is True                              # 보고서에 '자기 채점' 표시


#######################################################################################################
# eval run 결과 줄에 근거 글 저장 (FR-005b · T010)
#######################################################################################################

#----------------------------------------------------------------------
# 가짜 파이프라인 — ask 결과 모양만 흉내
#----------------------------------------------------------------------
class FakePipeline:
    async def ask(self, question, history=None, kind="ask", mode="simple", run_fields=None, generate=True):
        return {
            "run_id": "r_test", "query": question, "answer": "50만원입니다.", "refused": False,
            "hits": [], "citations": [], "judged": [],
            "evidence": [{"text": "본인 결혼 5일 500,000", "doc_id": "D01", "chunk_ids": ["D01#000"]}],
            "timings_ms": {"total": 10}, "counts": {}, "degraded": [],
        }


def test_evaluate_item_saves_evidence_texts():
    config = {"eval": {"doc_prefix": "dataset/", "distractor_prefix": "dataset/방해/"}}
    assert save_evidence_text_enabled(config)                          # 설정에 키가 없으면 켬 (코드 기본값)
    row = asyncio.run(evaluate.evaluate_item(pipeline=FakePipeline(), item=ITEMS[0], set_name="v2", name="r1",
                                             generate=True, path_by_doc_id={}, config=config))
    assert row["evidence_texts"] == ["본인 결혼 5일 500,000"]

    config["eval"]["save_evidence_text"] = False
    row_off = asyncio.run(evaluate.evaluate_item(pipeline=FakePipeline(), item=ITEMS[0], set_name="v2", name="r1",
                                                 generate=True, path_by_doc_id={}, config=config))
    assert "evidence_texts" not in row_off


#----------------------------------------------------------------------
# 채점 서버가 죽으면(500 이 계속) 3문항 연달아 서버 오류 뒤 멈추고 종료 코드 1, 나머지는 'aborted'
# => 실측에서 27B 서버가 GPU 메모리 부족으로 죽은 뒤 남은 문항이 빈 값으로 쌓였던 것을 막는 시험
#----------------------------------------------------------------------
def test_run_ragas_stops_when_server_dies(tmp_path):
    pytest.importorskip("ragas")
    rows = make_rows()
    for number in range(5):     # 정답 없는 추가 문항 5개 — faithfulness 만 계산 대상
        rows.append({"id": f"X{number}", "set": "v2", "type": "single", "answerable": True, "refused": False,
                     "query": "질문", "answer": "답", "evidence_texts": ["근거"]})   # query = 평가셋에 없는 문항의 질문
    config = make_config(tmp_path, rows)
    judge, embeddings = make_fake_judge()

    async def dead_server(prompt, response_model):
        request = httpx.Request("POST", OTHER_JUDGE["url"])
        response = httpx.Response(500, request=request)
        raise httpx.HTTPStatusError("Server error '500 Internal Server Error'", request=request, response=response)

    judge.agenerate = dead_server
    summary, exit_code = asyncio.run(run_ragas(config=config, name="r1", judge_llm=judge, embeddings=embeddings))
    assert exit_code == 1
    assert summary["aborted"] is True
    score_rows = evaluate.read_jsonl(os.path.join(config["eval"]["runs_dir"], "r1.ragas.qwen3.8-27b-4bit.jsonl"))
    aborted_ids = [row["id"] for row in score_rows if row.get("aborted")]
    assert len(aborted_ids) >= 3                                       # 8문항 중 앞 3문항(서버 오류) 뒤는 부르지 않음
