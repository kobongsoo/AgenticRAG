#----------------------------------------------------------------------
# arag_parse — struct_docparse 래퍼 · 저장 모양 · 증분 색인기 (설계서 4.1 · 4.2)
#----------------------------------------------------------------------
from .docparse import *
from .figure_ocr import *     # [bong][2026-12-18] AR-017 그림 · 표 쪽 OCR 채움
from .indexer import *
from .normalize import *

__version__ = "0.1.0"
