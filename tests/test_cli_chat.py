#----------------------------------------------------------------------
# 대화형 chat 명령 단위 시험 — 서버 · DB 없이 돈다 (가짜 파이프라인 · 가짜 입력)
# - 대상 : arag_app.cli 의 run_chat (앞 대화 넘기기 · /new · /quit · 오류 뒤 계속) · 인자 정의
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests -q
#----------------------------------------------------------------------
import argparse
import asyncio
import builtins

from arag_app import cli


#######################################################################################################
# 가짜 파이프라인 => ask 가 받은 질문 · 앞 대화를 적어 두고, 정해진 모양의 결과를 돌려준다
#######################################################################################################
class FakePipeline:
    #------------------------------------------------------------------
    # 클래스 초기화
    # -option : fail_on = 이 질문이 오면 예외를 낸다 (오류 뒤에도 대화가 이어지는지 보려고)
    #------------------------------------------------------------------
    def __init__(self, fail_on:str="", new_topics:list|None=None):
        self.new_topics = new_topics or []   # [bong][2026-12-07] 이 질문들은 history_used=False (주제 바뀜) 로 돌려줌
        self.calls:list = []        # [(질문, 그때 받은 앞 대화 복사본)]
        self.fail_on = fail_on      # 예외를 낼 질문
        self.closed = False         # aclose 가 불렸는지

    #------------------------------------------------------------------
    # pipeline.ask 흉내 => 답은 "답:질문"
    #------------------------------------------------------------------
    async def ask(self, question:str, history:list|None=None, mode:str="simple"):
        history_copy = list(history)            # 넘겨받은 그 순간의 앞 대화 (뒤에서 바뀌어도 기록은 그대로)
        self.calls.append((question, history_copy))
        if question == self.fail_on:
            raise RuntimeError("서버 끊김")
        result = {"answer": f'답:{question}', "evidence": [], "timings_ms": {"total": 1000.0},
                  "counts": {}, "degraded": [], "route": "simple"}
        if len(history) > 0:                                     # 앞 대화가 있을 때만 판정 결과가 있음
            result["history_used"] = question not in self.new_topics
        return result

    #------------------------------------------------------------------
    # 연결 정리 흉내
    #------------------------------------------------------------------
    async def aclose(self):
        self.closed = True


#######################################################################################################
# 가짜 기록기 => close 만 있으면 됨
#######################################################################################################
class FakeRecorder:
    def close(self):
        pass


#----------------------------------------------------------------------
# run_chat 을 가짜 입력 줄들로 돌린다
# -in : lines = ['질문1', '/new', '/quit'] — 다 쓰면 EOF(Ctrl+D) 처럼 끝
# -in : pipeline = FakePipeline
# -in : monkeypatch = pytest 의 monkeypatch
# -out: exit_code:int
#----------------------------------------------------------------------
def run_chat_with_lines(lines:list, pipeline:FakePipeline, monkeypatch)->int:
    remaining_lines = list(lines)       # 아직 안 넣은 입력 줄

    # input() 흉내 — 줄이 다 떨어지면 EOFError (Ctrl+D 와 같음)
    def fake_input(prompt:str="")->str:
        if len(remaining_lines) == 0:
            raise EOFError
        return remaining_lines.pop(0)

    monkeypatch.setattr(builtins, "input", fake_input)
    monkeypatch.setattr(cli.Pipeline, "from_config", lambda config, recorder: pipeline)
    monkeypatch.setattr(cli, "make_recorder", lambda config, enabled: FakeRecorder())

    config = {"mongo": {"db": "agentic_rag_test"}}                       # run_chat 이 읽는 설정만
    # [bong][2026-12-17] AR-010 스트리밍이 기본 켬이 됨 — 이 시험들은 한 번에 찍는 경로를 보므로 --no-stream 과 같게 끔
    #   => 스트리밍 chat 은 tests/test_streaming.py 에서 따로 시험
    args = argparse.Namespace(mode="auto", no_obs=True, detail=False, stream=False)
    return asyncio.run(cli.run_chat(config=config, args=args))


#----------------------------------------------------------------------
# 두 번째 질문에는 첫 질문 · 답이 앞 대화로 넘어간다
#----------------------------------------------------------------------
def test_chat_passes_history(monkeypatch):
    pipeline = FakePipeline()
    exit_code = run_chat_with_lines(lines=["경조사 휴가는?", "그럼 결혼은?", "/quit"], pipeline=pipeline,
                                    monkeypatch=monkeypatch)

    assert exit_code == 0
    assert pipeline.calls[0] == ("경조사 휴가는?", [])
    # [bong][2026-12-07] 첫 질문은 새 주제(topic_start True)
    assert pipeline.calls[1] == ("그럼 결혼은?", [{"q": "경조사 휴가는?", "a": "답:경조사 휴가는?", "topic_start": True}])
    assert pipeline.closed


#----------------------------------------------------------------------
# /new 는 앞 대화를 지우고, 빈 줄 · 명령어는 질문으로 보내지 않는다
#----------------------------------------------------------------------
def test_chat_new_and_commands(monkeypatch):
    pipeline = FakePipeline()
    run_chat_with_lines(lines=["첫 질문", "", "/detail", "/history", "/help", "/없는명령", "/new", "새 질문"],
                        pipeline=pipeline, monkeypatch=monkeypatch)

    questions = [call[0] for call in pipeline.calls]     # 파이프라인에 간 질문만
    assert questions == ["첫 질문", "새 질문"]
    assert pipeline.calls[1][1] == []                    # /new 뒤라 앞 대화 없음
    assert pipeline.closed                               # 입력이 끝나도(EOF) 연결 정리


#----------------------------------------------------------------------
# 한 질문에서 오류가 나도 대화는 이어지고, 실패한 질문은 앞 대화에 넣지 않는다
#----------------------------------------------------------------------
def test_chat_continues_after_error(monkeypatch):
    pipeline = FakePipeline(fail_on="깨지는 질문")
    run_chat_with_lines(lines=["깨지는 질문", "다음 질문", "/quit"], pipeline=pipeline, monkeypatch=monkeypatch)

    assert [call[0] for call in pipeline.calls] == ["깨지는 질문", "다음 질문"]
    assert pipeline.calls[1][1] == []


#----------------------------------------------------------------------
# chat 인자 — 경로 기본값은 운영과 같은 auto
#----------------------------------------------------------------------
def test_chat_arguments():
    arg_parser = cli.build_arg_parser()
    args = arg_parser.parse_args(["chat"])
    assert args.command == "chat"
    assert args.mode == "auto"
    assert args.detail is False
    assert args.no_obs is False


#----------------------------------------------------------------------
# [bong][2026-12-07] 주제가 바뀐 질문(history_used=False)은 topic_start 로 적어 둔다
#----------------------------------------------------------------------
def test_chat_marks_topic_start(monkeypatch):
    pipeline = FakePipeline(new_topics=["Mpower 암호화는?"])
    run_chat_with_lines(lines=["동호회 인원은?", "동호회 지원금은?", "Mpower 암호화는?", "그럼 그 키는?", "/quit"],
                        pipeline=pipeline, monkeypatch=monkeypatch)

    last_history = pipeline.calls[3][1]                          # "그럼 그 키는?" 때 받은 앞 대화
    topic_starts = [turn["topic_start"] for turn in last_history]
    assert topic_starts == [True, False, True]                   # 첫 질문 · Mpower 질문만 새 주제
