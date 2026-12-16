#----------------------------------------------------------------------
# arag_core — AgenticRAG 공통 계약 · 포트 · 오류 · NoopRecorder (설계서 16.3 · 16.5)
# - 블록 패키지는 이 패키지 하나에만 의존한다.
#----------------------------------------------------------------------
from .contracts import *
from .errors import *
from .formatting import *
from .ports import *
from .recorder import *
from .stream_filter import *   # [bong][2026-12-16] AR-010 화면용 흘림 정리기
from .textutil import *

__version__ = "0.1.0"
