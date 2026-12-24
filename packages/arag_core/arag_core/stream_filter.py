#----------------------------------------------------------------------
# StreamFilter — 흘러오는 답 조각을 화면에 내보내기 전에 정리 (AR-010 spec FR-005 · FR-007, plan 5장)
# - SimpleRAG StreamWriter(짧은 꼬리 붙들기 + 끝에 맞추기) 방식을 옮기고 AgenticRAG 용으로 셋을 더했다
#   1) 근거 줄   : evidence_line 켬이면 첫 줄바꿈까지 붙들고 '근거:' 로 시작하면 버림
#   2) 인용 번호 : '[' 를 보면 ']' 까지 붙들고, 근거 수를 넘는 [E숫자] 는 지움 (Generate._clean_citations 와 같은 규칙)
#   3) 거절 앞머리 : 답이 거절 문장의 앞부분과 같은 동안은 안 보임 (거절이면 다시 찾아 답할 수 있으므로)
# - reset(reason, attempt) : 답을 통째로 다시 만들 때 — 사유별 구분선을 찍고 처음부터
# - finish(final_answer)   : 끝에 저장된 답과 맞추기 — 앞부분이 같으면 남은 것만, 다르면 '── 정리된 답 ──' 뒤에 통째로
# - 화면에 쓰는 함수(write)를 받아서 쓰므로 CLI(sys.stdout) · 평가 확인기(목록에 모음) · 나중 HTTP 가 같이 쓴다
# - 정리는 "보기만" 바꾼다 — 저장 · 평가되는 답은 Generate 의 후처리 함수로 만든다 (plan 결정 2)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_core.stream_filter import StreamFilter
# stream_filter = StreamFilter(write=print_part, evidence_count=3, evidence_line=False)
# stream_filter.write_token("경조휴가는 5일입니다 [E", attempt=1)
# stream_filter.write_token("5].", attempt=1)     # → 화면에는 '경조휴가는 5일입니다 .' ([E5] 는 근거 3개라 지움)
# stream_filter.finish(final_answer="경조휴가는 5일입니다 .")
#--------------------------------------------------------------------------------
import re

__all__ = ["StreamFilter", "RESET_DIVIDERS", "STREAM_REFUSAL_TEXT"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# 거절 문장 — arag_generate.REFUSAL_TEXT 와 글자까지 같아야 함 (arag_core 는 블록 패키지를 가져오지 않아서 여기 따로 둠)
STREAM_REFUSAL_TEXT = "제공된 문서에서 해당 내용을 찾을 수 없습니다."

# 인용 [E1] · [E1, E7] — Generate 의 CITATION_PATTERN 과 같은 모양
CITATION_PATTERN = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")
# 아직 닫히지 않은 인용의 앞부분 '[' · '[E' · '[E1' · '[E1, ' · '[E1, E' … (이 모양이면 ']' 가 올 때까지 붙든다)
PARTIAL_CITATION_PATTERN = re.compile(r"\[(?:E\d*(?:\s*,\s*(?:E\d*)?)*)?$")
MAX_CITATION_HOLD = 40          # 인용 앞부분을 붙들 최대 글자 수 — 넘으면 인용이 아니라고 보고 내보냄
# 첫 줄 '근거: E2, E4' — textutil.EVIDENCE_LINE_PATTERN 과 같은 모양
EVIDENCE_LINE_PATTERN = re.compile(r"^\s*근거\s*[:：]\s*(.*)$")
EVIDENCE_LINE_HEAD = "근거"     # 첫 줄이 이 말의 앞부분인 동안은 근거 줄일 수 있어 붙듦

# reset 사유별 화면 구분선 (spec US2) — refusal_retry 는 앞 답이 화면에 안 나갔으면 구분선 없이 (진행 줄만)
RESET_DIVIDERS = {
    "cjk": "── 표기를 고친 답 ──",
    "next_question": "── 빠진 내용을 더 찾아 다시 쓴 답 ──",   # [bong][2026-12-24] AR-018
    "search_error": "── 검색 서버 오류 ──",                    # [bong][2026-12-24] 거절 답 대신 검색 오류 안내
    "verify": "── 근거로 다시 쓴 답 ──",
    "fallback": "── 다시 받은 답 ──",
    "refusal_retry": "── 다시 찾아 쓴 답 ──",
    "regenerate": "── 다시 쓴 답 ──",
    "history_free": "── 앞 대화 없이 다시 쓴 답 ──",     # [bong][2026-12-18] AR-015 거절이면 앞 대화 없이 1회 더
}
FINISH_DIVIDER = "── 정리된 답 ──"      # 끝에 맞추다가 앞부분이 달라 통째로 다시 찍을 때


#######################################################################################################
# 화면용 흘림 정리기
#######################################################################################################
class StreamFilter:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : write = 화면에 글을 쓰는 함수 write(text:str) (예: sys.stdout.write)
    # -option : evidence_count = 근거 수 (default=0 — 0 이면 evidence 사건에서 set_evidence 로 정함)
    # -option : evidence_ids = 있는 근거 번호 ['E1','E2'] (주면 evidence_count 대신 이것으로 판단)
    # -option : evidence_line = 첫 줄 '근거: …' 를 뗄지 ([generate].evidence_line, default=False)
    # -option : hold_refusal = 거절 앞머리를 붙들지 (default=True)
    # -option : refusal_text = 거절 문장 (default=STREAM_REFUSAL_TEXT)
    #------------------------------------------------------------------
    def __init__(self, write, evidence_count:int=0, evidence_ids:list|None=None, evidence_line:bool=False,
                 hold_refusal:bool=True, refusal_text:str=STREAM_REFUSAL_TEXT):
        assert write is not None, f'write is empty'
        self.write = write                          # 화면에 쓰는 함수
        self.evidence_line = evidence_line          # 근거 줄 떼기 여부
        self.hold_refusal = hold_refusal            # 거절 앞머리 붙들기 여부
        self.refusal_text = refusal_text            # 거절 문장
        self.valid_ids:set = set()                  # 있는 근거 번호 {'E1','E2','E3'}
        self.set_evidence(evidence_count=evidence_count, evidence_ids=evidence_ids)

        self.attempt:int = 1                        # 지금 받는 답 번호 (reset 마다 바뀜)
        self.raw:str = ""                           # 지금 답의 받은 조각 원문 전체 (정리 전)
        self.shown:str = ""                         # 지금 답에서 화면에 내보낸 글 (정리 후)
        self.resets:list = []                       # 받은 reset 사유 목록
        self.dropped_tokens:int = 0                 # attempt 가 달라 버린 조각 수
        self.mismatch:int = 0                       # finish 에서 앞부분이 달라 통째로 다시 찍은 횟수 (SC-002 에서 0 이어야 함)
        self.started:bool = False                   # 화면에 답 글자를 하나라도 찍었는지 (CLI 진행 줄 지우기용)

    #------------------------------------------------------------------
    # 근거 번호 범위 정하기 => evidence 사건을 받으면 부름
    # -option : evidence_count = 3 → E1~E3
    # -option : evidence_ids = ['E1','E2'] (있으면 이것이 우선)
    #------------------------------------------------------------------
    def set_evidence(self, evidence_count:int=0, evidence_ids:list|None=None):
        valid_ids:set = set()
        if evidence_ids:
            for eid in evidence_ids:
                valid_ids.add(eid)
        else:
            for number in range(1, evidence_count + 1):
                valid_ids.add(f'E{number}')        # 근거 번호는 E1 부터 차례 (Analyze 가 매김)
        self.valid_ids = valid_ids

    #------------------------------------------------------------------
    # 인용 정리 => 없는 근거 번호 지우기 (Generate._clean_citations 와 같은 규칙)
    # -in : text = '… [E1][E7]'
    # -out: cleaned:str = '… [E1]'
    #------------------------------------------------------------------
    def _clean_citations(self, text:str)->str:
        valid_ids = self.valid_ids

        # 괄호 하나 안의 번호를 하나씩 보고 있는 것만 남김 → 하나도 없으면 괄호째 지움
        def replace_group(match):
            ids = [part.strip() for part in match.group(1).split(",")]   # 'E1, E7' → ['E1','E7']
            kept:list = []
            for eid in ids:
                if eid in valid_ids:
                    kept.append(eid)
            if len(kept) == 0:
                return ""
            return "[" + ", ".join(kept) + "]"

        return CITATION_PATTERN.sub(replace_group, text)

    #------------------------------------------------------------------
    # 받은 원문에서 "이제 바뀌지 않을" 앞부분의 끝 위치 찾기
    # => 끝에 닫히지 않은 인용 '[E1, E' 가 있으면 그 앞까지, 끝의 공백 · 줄바꿈도 붙듦 (최종 답은 strip 하므로)
    # -in : raw = '경조휴가는 5일 [E'
    # -out: cut:int = '[' 의 위치 (붙든 꼬리 시작)
    #------------------------------------------------------------------
    @staticmethod
    def _stable_cut(raw:str)->int:
        cut = len(raw)

        # 1) 닫히지 않은 인용 앞부분 붙들기
        bracket_pos = raw.rfind("[")
        if bracket_pos >= 0:
            tail = raw[bracket_pos:]
            is_partial = PARTIAL_CITATION_PATTERN.match(tail) is not None   # '[E1, E' 처럼 아직 인용일 수 있는지
            is_short = len(tail) <= MAX_CITATION_HOLD
            if is_partial and is_short:
                cut = bracket_pos

        # 2) 끝 공백 붙들기 — 다음 글자가 오기 전까지는 답 끝인지 모름
        stable_text = raw[:cut].rstrip()
        return len(stable_text)

    #------------------------------------------------------------------
    # 첫 줄 '근거: …' 처리 => (본문 시작 위치, 붙들어야 하는지)
    # -in : raw = '근거: E2\n자녀 결혼은 …'
    # -out: (body_start:int, hold:bool) — hold=True 면 아직 근거 줄인지 몰라 전부 붙듦
    #------------------------------------------------------------------
    def _body_start(self, raw:str):
        if not self.evidence_line:
            return 0, False

        stripped = raw.lstrip()
        lead = len(raw) - len(stripped)                 # 앞 공백 길이
        newline_pos = stripped.find("\n")

        #-------------------------------------------------------------------
        # 첫 줄이 아직 안 끝남 → '근거' 의 앞부분이거나 '근거:' 로 시작하면 붙듦
        if newline_pos < 0:
            head = stripped[:len(EVIDENCE_LINE_HEAD)]
            could_be_line = EVIDENCE_LINE_HEAD.startswith(head) or EVIDENCE_LINE_PATTERN.match(stripped) is not None
            if could_be_line:
                return 0, True
            return 0, False
        #-------------------------------------------------------------------
        # 첫 줄이 끝남 → 근거 줄이면 그 다음부터가 본문
        first_line = stripped[:newline_pos]
        if EVIDENCE_LINE_PATTERN.match(first_line) is not None:
            return lead + newline_pos + 1, False
        return 0, False

    #------------------------------------------------------------------
    # 지금 받은 원문으로 "화면에 보여도 되는 글" 만들기
    # -out: display:str (정리 후), hold_all:bool (거절 앞머리 · 근거 줄 때문에 아무것도 안 보여야 하면 True)
    #------------------------------------------------------------------
    def _display_text(self):
        # 1) 근거 줄
        body_start, hold_line = self._body_start(self.raw)
        if hold_line:
            return "", True
        body = self.raw[body_start:]

        # 2) 바뀌지 않을 앞부분만 정리 (앞 공백은 최종 답처럼 지움)
        cut = self._stable_cut(body)
        stable_body = body[:cut].lstrip()
        display = self._clean_citations(stable_body)

        # 3) 거절 앞머리 — 거절 문장의 앞부분이거나 거절 문장으로 시작하면 아직 안 보임
        if self.hold_refusal and display != "":
            is_refusal_prefix = self.refusal_text.startswith(display)
            starts_with_refusal = display.startswith(self.refusal_text)
            if is_refusal_prefix or starts_with_refusal:
                return display, True
        return display, False

    #------------------------------------------------------------------
    # 조각 하나 받기 => 정리해서 새로 보여도 되는 부분만 화면에
    # -in : text = '경조', attempt = 1 (지금 attempt 와 다르면 늦게 온 옛 조각이라 버림)
    # -out: written:str = 이번에 화면에 쓴 글
    #------------------------------------------------------------------
    def write_token(self, text:str, attempt:int=1)->str:
        if attempt != self.attempt:
            self.dropped_tokens += 1
            return ""
        self.raw += text

        display, hold_all = self._display_text()
        if hold_all:
            return ""
        # 지금까지 내보낸 글 뒤에 이어지는 부분만 새로 찍음 (앞부분이 달라지면 finish 에서 맞춤)
        if not display.startswith(self.shown):
            return ""
        new_part = display[len(self.shown):]
        if new_part == "":
            return ""
        self._emit(new_part)
        return new_part

    #------------------------------------------------------------------
    # 화면에 쓰기 (내보낸 글 기록)
    # -in : text = '경조휴가는'
    #------------------------------------------------------------------
    def _emit(self, text:str):
        self.write(text)
        self.shown += text
        self.started = True

    #------------------------------------------------------------------
    # 답을 통째로 다시 만들기 => 사유별 구분선을 찍고 상태를 비움
    # -in : reason = 'cjk' | 'verify' | 'refusal_retry' | 'fallback' | 'regenerate' | 'history_free'
    # -in : attempt = 새 답 번호 (이 번호가 붙은 조각만 받음)
    # -out: divider:str = 찍은 구분선 ('' = 안 찍음)
    #------------------------------------------------------------------
    def reset(self, reason:str, attempt:int)->str:
        self.resets.append(reason)
        divider:str = ""
        # 앞 답이 화면에 나갔을 때만 구분선 — 안 나갔으면(거절 붙듦 등) 그냥 새로 시작
        if self.shown != "":
            divider = RESET_DIVIDERS.get(reason, RESET_DIVIDERS["regenerate"])
            self.write("\n" + divider + "\n")
        self.attempt = attempt
        self.raw = ""
        self.shown = ""
        return divider

    #------------------------------------------------------------------
    # 끝 — 저장된 최종 답과 화면을 맞춤 (spec FR-007)
    # => 화면 글이 최종 답의 앞부분이면 남은 것만 찍고, 아니면 구분선 뒤에 최종 답을 통째로 (mismatch +1)
    # -in : final_answer = result["answer"]
    # -out: screen_answer:str = 화면에 마지막으로 남은 답 (늘 final_answer 와 같아야 함)
    #------------------------------------------------------------------
    def finish(self, final_answer:str)->str:
        final_answer = final_answer or ""

        #-------------------------------------------------------------------
        # 1) 앞부분이 같음 → 붙든 꼬리(인용 · 공백 · 거절 문장)만 마저 찍음
        if final_answer.startswith(self.shown):
            rest = final_answer[len(self.shown):]
            if rest != "":
                self._emit(rest)
        #-------------------------------------------------------------------
        # 2) 다름 → 구분선 뒤에 최종 답 통째로 (흘린 글과 저장된 답이 달라진 경우 — 늘 0 이어야 정상)
        else:
            self.mismatch += 1
            self.write("\n" + FINISH_DIVIDER + "\n")
            self.shown = ""
            self._emit(final_answer)
        #-------------------------------------------------------------------
        return self.shown
