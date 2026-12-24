#----------------------------------------------------------------------
# 답변 스트리밍 화면 (AR-010 spec US1~US3, plan 6장)
# - Pipeline.ask(on_event=…) 이 내는 사건(stage · evidence · token · reset · done)을 받아 터미널에 찍는다
#   · stage    → 진행 줄 '· 검색 (후보 30)' (터미널이면 '\r' 로 한 줄을 덮어쓰고, 답이 시작되면 지움)
#   · evidence → 근거 목록 (print_result 와 같은 줄 모양)
#   · token    → StreamFilter 로 정리해서 답 글자를 바로 찍음
#   · reset    → 사유별 구분선 '── 표기를 고친 답 ──' 뒤에 새 답
#   · done     → 남은 꼬리를 최종 답에 맞추고(finish) 상세(시간 · 경로 · 검증)를 찍음
# - StreamCheck : 평가(eval run --stream-check)용 — 화면 대신 목록에 모아 "화면 답 = 저장 답" 을 센다
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# view = StreamView(question="경조휴가 며칠?", detail=False, evidence_line=False)
# result = await pipeline.ask("경조휴가 며칠?", on_event=view.on_event)
# view.timing()   # {"first_char_ms": 812.3, "done_ms": 3120.4, …}
#--------------------------------------------------------------------------------
import sys
import time

from arag_core.stream_filter import StreamFilter

__all__ = ["StreamView", "StreamCheck", "stage_message", "evidence_line_text"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
ANSWER_HEAD = "*답:"                         # 답 앞머리 (print_result 와 같음)
TRUNCATED_NOTE = "(길이 제한으로 잘림)"       # 생성이 max_tokens 로 잘렸을 때 답 끝에
CLEAR_LINE = "\r\033[K"                      # 터미널 줄 지우기 (커서를 줄 처음으로 + 줄 끝까지 지움)


#----------------------------------------------------------------------
# 근거 한 줄 글 => print_result 의 근거 줄과 같은 모양
# -in : evidence = {"eid":"E1","doc_title" 또는 "doc_name":…,"rel":0.91,"chunk_ids":[…],"version":"…"}
# -out: line:str = '\t[E1] 경조사지원규정 rel=0.91 청크 [...]'
#----------------------------------------------------------------------
def evidence_line_text(evidence:dict)->str:
    rel = evidence.get("rel")
    rel_text = '-'
    if rel is not None:
        rel_text = f'{rel:.2f}'
    doc_title = evidence.get("doc_title")
    if doc_title is None:
        doc_title = evidence.get("doc_name", "")             # evidence 사건은 doc_name 으로 옴
    version_text = ''
    if evidence.get("version"):
        version_text = f' ({evidence["version"]})'           # AR-003 판 표시
    return f'\t[{evidence["eid"]}] {doc_title}{version_text} rel={rel_text} 청크 {evidence.get("chunk_ids", [])}'


#----------------------------------------------------------------------
# 단계 사건 → 진행 줄 글
# -in : event = {"type":"stage","name":"retrieve","status":"end","info":{"hits":30}}
# -out: message:str = '검색 (후보 30)' ('' = 보여 주지 않는 사건)
#----------------------------------------------------------------------
def stage_message(event:dict)->str:
    name = event.get("name", "")
    status = event.get("status", "")
    info = event.get("info") or {}

    #-------------------------------------------------------------------
    if name == "route" and status == "start":
        return "질문 살피는 중"
    #-------------------------------------------------------------------
    elif name == "route" and status == "end":
        message = f'경로: {info.get("path")}'
        if info.get("upgraded"):
            message += f' (올림: {info["upgraded"]})'
        return message
    #-------------------------------------------------------------------
    elif name == "retrieve" and status == "start":
        return "검색 중"
    #-------------------------------------------------------------------
    elif name == "retrieve" and status == "end":
        return f'검색 (후보 {info.get("hits", 0)})'
    #-------------------------------------------------------------------
    elif name == "reason" and status == "start":
        round_no = info.get("round", 1)
        if round_no <= 1:
            return "1라운드 근거 모으는 중"
        return f'{round_no}라운드 재검색'
    #-------------------------------------------------------------------
    elif name == "generate" and status == "start":
        return "답 쓰는 중"
    #-------------------------------------------------------------------
    elif name == "retry_refusal" and status == "start":
        return "다시 찾는 중…"
    #-------------------------------------------------------------------
    # [bong][2026-12-18] AR-015 멀티턴 거절이면 이번 질문만으로 다시 찾음
    elif name == "history_free_retry" and status == "start":
        return "앞 대화 없이 다시 찾는 중…"
    #-------------------------------------------------------------------
    # [bong][2026-12-24] AR-018 답에 필요한데 근거에 없는 단계를 물어 다시 찾음
    elif name == "next_question" and status == "start":
        return f'빠진 내용 찾는 중: {info.get("question", "")}'
    #-------------------------------------------------------------------
    elif name == "verify" and status == "start":
        return "근거 확인 중"
    #-------------------------------------------------------------------
    return ""


#######################################################################################################
# CLI 화면 — 사건을 받아 터미널에 찍음
#######################################################################################################
class StreamView:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : question = '경조휴가 며칠?'
    # -option : detail = 자세히 보기 (진행 줄을 시간과 함께 남김) (default=False)
    # -option : evidence_line = [generate].evidence_line (첫 줄 '근거:' 떼기) (default=False)
    # -option : out = 쓸 곳 (default=sys.stdout)
    # -option : is_tty = 터미널인지 (None 이면 out.isatty() 로 판단) — 아니면 '\r' 덮어쓰기 안 함
    #------------------------------------------------------------------
    def __init__(self, question:str, detail:bool=False, evidence_line:bool=False, out=None, is_tty:bool|None=None):
        assert question, f'question is empty'
        if out is None:
            out = sys.stdout
        if is_tty is None:
            is_tty = bool(getattr(out, "isatty", lambda: False)())
        self.question = question
        self.detail = detail
        self.out = out
        self.is_tty = is_tty
        self.filter = StreamFilter(write=self._write_answer, evidence_line=evidence_line)
        self.start_time = time.perf_counter()       # 질문 시작 시각 (첫 글자 · 끝 시각을 여기서부터 잼)
        self.first_char_ms = None                    # 첫 답 글자를 찍은 시각(ms)
        self.done_ms = None                          # done 을 받은 시각(ms)
        self.answer_open:bool = False                # 이번 답의 '*답:' 을 찍었는지
        self.progress_shown:bool = False             # 덮어쓰기 진행 줄이 화면에 있는지
        self.mid_line:bool = False                   # 커서가 답 글 중간(줄바꿈 전)에 있는지
        self.shown_evidence_keys:list = []           # 찍은 근거 목록 (끝에 최종 근거와 비교)
        self.result = None                           # done 의 결과
        self.stream_info:dict = {}                   # done 의 스트리밍 기록

        # 머리 — print_result 와 같은 시작
        self._print('=' * 80)
        self._print(f'*질문:{question}')

    #------------------------------------------------------------------
    # 지금까지 걸린 시간(ms)
    #------------------------------------------------------------------
    def _elapsed_ms(self)->float:
        return round((time.perf_counter() - self.start_time) * 1000, 1)

    #------------------------------------------------------------------
    # 한 줄 찍기 (진행 줄 · 답 중간이면 먼저 정리)
    # -in : text = '*근거:'
    #------------------------------------------------------------------
    def _print(self, text:str):
        self._clear_progress()
        if self.mid_line:
            self.out.write("\n")
            self.mid_line = False
        self.out.write(text + "\n")
        self.out.flush()

    #------------------------------------------------------------------
    # 덮어쓰기 진행 줄 지우기
    #------------------------------------------------------------------
    def _clear_progress(self):
        if self.progress_shown:
            self.out.write(CLEAR_LINE)
            self.progress_shown = False

    #------------------------------------------------------------------
    # 진행 줄 보여 주기 => 터미널이면 한 줄 덮어쓰기, 자세히 보기면 시간과 함께 남김, 둘 다 아니면 안 보임
    # -in : message = '검색 (후보 30)'
    #------------------------------------------------------------------
    def _show_progress(self, message:str):
        if message == "":
            return
        #-------------------------------------------------------------------
        if self.detail:
            seconds = self._elapsed_ms() / 1000
            self._print(f'· [{seconds:.1f}초] {message}')
        #-------------------------------------------------------------------
        elif self.is_tty:
            if self.mid_line:
                self.out.write("\n")
                self.mid_line = False
            self.out.write(CLEAR_LINE + f'· {message}')
            self.out.flush()
            self.progress_shown = True
        #-------------------------------------------------------------------
        # 파이프(| tee)이고 자세히 보기도 아니면 진행 줄을 안 씀 (덮어쓰기가 파일에 쌓이지 않게)

    #------------------------------------------------------------------
    # StreamFilter 가 부르는 답 쓰기 => 이번 답의 첫 글자면 '*답:' 을 먼저
    # -in : text = '경조휴가는'
    #------------------------------------------------------------------
    def _write_answer(self, text:str):
        if text == "":
            return
        self._clear_progress()
        # 구분선 같은 줄바꿈 글은 그대로 (StreamFilter.reset · finish 가 보냄)
        if not self.answer_open and not text.startswith("\n"):
            if self.mid_line:
                self.out.write("\n")
            self.out.write(ANSWER_HEAD)
            self.answer_open = True
        if self.first_char_ms is None and text.strip() != "" and not text.startswith("\n──"):
            self.first_char_ms = self._elapsed_ms()
        self.out.write(text)
        self.out.flush()
        self.mid_line = not text.endswith("\n")

    #------------------------------------------------------------------
    # 사건 하나 받기 (Pipeline.ask 의 on_event)
    # -in : event = {"type": "token", "text": "…", "attempt": 1}
    #------------------------------------------------------------------
    async def on_event(self, event:dict):
        event_type = event.get("type")

        #-------------------------------------------------------------------
        if event_type == "stage":
            self._show_progress(stage_message(event))
        #-------------------------------------------------------------------
        elif event_type == "evidence":
            self._on_evidence(event)
        #-------------------------------------------------------------------
        elif event_type == "token":
            self.filter.write_token(event.get("text", ""), attempt=event.get("attempt", 1))
        #-------------------------------------------------------------------
        elif event_type == "reset":
            self._on_reset(event)
        #-------------------------------------------------------------------
        elif event_type == "done":
            self._on_done(event)

    #------------------------------------------------------------------
    # 근거 목록 => 인용 번호 범위를 정하고 근거 줄을 찍음 (잡담이면 안 찍음)
    #------------------------------------------------------------------
    def _on_evidence(self, event:dict):
        items = event.get("items") or []
        eids = [item["eid"] for item in items]          # 근거 번호 목록 ['E1','E2']
        self.filter.set_evidence(evidence_ids=eids)
        if event.get("direct"):
            return
        self._show_progress(f'근거 {len(items)}개 고름')
        # 이미 같은 근거를 찍었으면 다시 안 찍음 (다시 생성할 때)
        evidence_key = [f'{item["eid"]}:{item.get("doc_name")}' for item in items]   # 근거 번호 + 문서 이름
        if evidence_key == self.shown_evidence_keys:
            return
        title = '*근거:'
        if len(self.shown_evidence_keys) > 0:
            title = '*근거(다시 고름):'
        self._print(title)
        for item in items:
            self._print(evidence_line_text(item))
        self.shown_evidence_keys = evidence_key

    #------------------------------------------------------------------
    # 답을 통째로 다시 만들기 => 구분선(화면에 답이 나갔을 때만) + 새 답 기다림
    #------------------------------------------------------------------
    def _on_reset(self, event:dict):
        divider = self.filter.reset(reason=event.get("reason", "regenerate"), attempt=event.get("attempt", 1))
        if divider != "":
            self.mid_line = False                 # 구분선 끝에 줄바꿈이 있음
        else:
            # 화면에 답이 안 나갔으면 '*답:' 을 새로 찍게
            if not self.filter.started:
                self.answer_open = False

    #------------------------------------------------------------------
    # 끝 => 남은 꼬리를 최종 답에 맞추고, 잘림 표시 · 상세 꼬리를 찍음
    #------------------------------------------------------------------
    def _on_done(self, event:dict):
        result = event.get("result") or {}
        self.result = result
        self.stream_info = event.get("stream") or {}
        self.done_ms = self._elapsed_ms()

        # 1) 최종 답과 맞춤 — 앞부분이 같으면 남은 것만, 다르면 '── 정리된 답 ──' 뒤 통째로
        self._clear_progress()
        self.filter.finish(final_answer=result.get("answer", ""))
        if self.stream_info.get("truncated"):
            self.out.write(" " + TRUNCATED_NOTE)
        if self.mid_line or self.answer_open:
            self.out.write("\n")
            self.mid_line = False
        self.out.flush()

    #------------------------------------------------------------------
    # 시간 기록 (SC-001 측정용 --timing-log)
    # -out: timing:dict = {"first_char_ms","done_ms","resets","mismatch"}
    #------------------------------------------------------------------
    def timing(self)->dict:
        return {"first_char_ms": self.first_char_ms, "done_ms": self.done_ms,
                "resets": list(self.filter.resets), "mismatch": self.filter.mismatch,
                "dropped_tokens": self.filter.dropped_tokens}

    #------------------------------------------------------------------
    # 화면에 찍은 근거가 최종 근거와 같은지 => 다르면 꼬리에서 최종 근거를 다시 찍는다
    # -in : final_evidence = result["evidence"]
    #------------------------------------------------------------------
    def evidence_changed(self, final_evidence:list)->bool:
        final_key = [f'{item["eid"]}:{item.get("doc_title")}' for item in final_evidence]   # 근거 번호 + 문서 이름
        return final_key != self.shown_evidence_keys


#######################################################################################################
# 평가용 확인기 — 화면 대신 목록에 모아 "화면 마지막 답 = 저장된 답" 을 센다 (eval run --stream-check, SC-002)
#######################################################################################################
class StreamCheck:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -option : evidence_line = [generate].evidence_line (default=False)
    #------------------------------------------------------------------
    def __init__(self, evidence_line:bool=False):
        self.parts:list = []                         # 화면에 썼을 글 조각
        self.filter = StreamFilter(write=self.parts.append, evidence_line=evidence_line)
        self.start_time = time.perf_counter()
        self.first_token_ms = None                   # 첫 token 사건 시각(ms)
        self.first_char_ms = None                    # 첫 화면 글자 시각(ms)
        self.events:dict = {}                        # 사건 종류별 수
        self.stream_info:dict = {}
        self.screen_answer = None                    # 끝에 화면에 남은 답

    #------------------------------------------------------------------
    # 사건 하나 받기
    #------------------------------------------------------------------
    async def on_event(self, event:dict):
        event_type = event.get("type")
        self.events[event_type] = self.events.get(event_type, 0) + 1
        elapsed_ms = round((time.perf_counter() - self.start_time) * 1000, 1)

        #-------------------------------------------------------------------
        if event_type == "evidence":
            eids = [item["eid"] for item in event.get("items") or []]    # 근거 번호 목록
            self.filter.set_evidence(evidence_ids=eids)
        #-------------------------------------------------------------------
        elif event_type == "token":
            if self.first_token_ms is None:
                self.first_token_ms = elapsed_ms
            written = self.filter.write_token(event.get("text", ""), attempt=event.get("attempt", 1))
            if written.strip() != "" and self.first_char_ms is None:
                self.first_char_ms = elapsed_ms
        #-------------------------------------------------------------------
        elif event_type == "reset":
            self.filter.reset(reason=event.get("reason", "regenerate"), attempt=event.get("attempt", 1))
        #-------------------------------------------------------------------
        elif event_type == "done":
            final_answer = (event.get("result") or {}).get("answer", "")
            self.stream_info = event.get("stream") or {}
            self.screen_answer = self.filter.finish(final_answer=final_answer)

    #------------------------------------------------------------------
    # 결과 줄에 넣을 요약
    # -out: summary:dict = {"mismatch":0,"screen_equals":True,"resets":[…],…}
    #------------------------------------------------------------------
    def summary(self, final_answer:str)->dict:
        return {"mismatch": self.filter.mismatch,
                "screen_equals": self.screen_answer == final_answer,
                "resets": list(self.filter.resets),
                "dropped_tokens": self.filter.dropped_tokens,
                "first_token_ms": self.first_token_ms,
                "first_char_ms": self.first_char_ms,
                "events": dict(self.events),
                "degraded": list(self.stream_info.get("degraded") or []),
                "truncated": bool(self.stream_info.get("truncated"))}
