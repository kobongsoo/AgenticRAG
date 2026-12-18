#----------------------------------------------------------------------
# struct_docparse 래퍼 — 바인딩 불러오기 · 판 확인 · 청킹 옵션 · 오류 코드 정리 (설계서 4.1)
# - 파서 : struct-docparse-ocr-rust 0.5.0+ (MD 청크 chunk.format="md" 가 0.5.0 부터)
# - 바인딩 : 파서 저장소의 bindings/python/struct_docparse.py (ctypes) 를 경로로 불러온다
#            => pip 패키지가 아니라서 파일 경로로 import 한다
# - 라이브러리 : macOS libstruct_docparse.dylib · Linux .so · Windows .dll (옆에 pdfium · onnxruntime · models/ocr)
# - 출처 : Struct-DocParse-OCR-rust/docs 연동설명서 3장
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# parser = DocParserWrapper(lib_path=".../libstruct_docparse.dylib", binding_dir=".../bindings/python",
#                           min_version="0.5.0", chunk_options={"tokenizer": ".../tokenizer.json", "tokens": 256, …})
# result, error = parser.parse("dataset/doc/03.경조사지원규정_12.01.01.doc")
# parser.close()
#--------------------------------------------------------------------------------
import hashlib
import importlib.util
import json
import os
import time

__all__ = ["DocParserWrapper", "ParseOutcome", "chunk_options_hash", "RETRYABLE_CODES"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# 다시 시도할 만한 파서 반환 코드 (설계서 4.1 규칙) — -4 미지원, -5 OCR 실패
RETRYABLE_CODES = [-4, -5]

# 청킹 옵션 중 "어느 컴퓨터에서 돌았는지" 에 따라 달라지는 키 => 옵션 지문에서 뺀다 (경로만 다른 것은 같은 옵션)
MACHINE_DEPENDENT_KEYS = ["tokenizer"]


#----------------------------------------------------------------------
# 청킹 옵션 지문 => 옵션이 바뀌면 문서를 다시 잘라야 하므로 documents 에 같이 적어 둔다
# -in : chunk_options = {"tokens": 256, "format": "md", "tokenizer": "/abs/…/tokenizer.json", …}
# -out: hash:str = 'a91c3e…' (12자)
#----------------------------------------------------------------------
def chunk_options_hash(chunk_options:dict)->str:
    portable_options:dict = {}
    for key, value in chunk_options.items():
        if key in MACHINE_DEPENDENT_KEYS:
            portable_options[key] = os.path.basename(str(value))    # 토크나이저는 파일 이름만
        else:
            portable_options[key] = value

    text = json.dumps(portable_options, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


#----------------------------------------------------------------------
# 판 문자열 비교 => '0.5.0 blocks=8 chunk=2 …' 의 앞 숫자가 min_version 이상인지
# -in : version_text = '0.5.0 blocks=8 chunk=2 ocr=…'
# -in : min_version = '0.5.0'
# -out: ok:bool
#----------------------------------------------------------------------
def is_version_at_least(version_text:str, min_version:str)->bool:
    first_word = version_text.split()[0]            # '0.5.0'

    current_numbers:list = []
    for part in first_word.split("."):
        current_numbers.append(int(part))

    minimum_numbers:list = []
    for part in min_version.split("."):
        minimum_numbers.append(int(part))

    return current_numbers >= minimum_numbers       # 리스트 비교 = 앞자리부터 차례로 비교


#######################################################################################################
# 파싱 결과 하나 (성공이든 실패든 같은 모양으로 돌려준다)
#######################################################################################################
class ParseOutcome:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : result = 파서 결과 dict (실패면 None)
    # -in : rc = 파서 반환 코드 (0=성공, 음수=실패 종류)
    # -in : error = 실패 내용
    # -in : parse_ms = 걸린 시간
    #------------------------------------------------------------------
    def __init__(self, result:dict|None, rc:int, error:str|None, parse_ms:float):
        self.result = result        # 파서 결과 dict (blocks · chunks · chunking …)
        self.rc = rc                # 반환 코드
        self.error = error          # 실패 내용
        self.parse_ms = parse_ms    # 파싱 시간(ms)

    # 성공했는지
    @property
    def ok(self)->bool:
        return self.rc == 0 and self.result is not None

    # 다시 시도할 만한 실패인지 (-4 미지원 · -5 OCR 실패)
    @property
    def retryable(self)->bool:
        return self.rc in RETRYABLE_CODES


#######################################################################################################
# struct_docparse 래퍼
#######################################################################################################
class DocParserWrapper:

    #------------------------------------------------------------------
    # 클래스 초기화 => 바인딩을 불러오고 라이브러리를 연다 (OCR 모델 적재는 첫 OCR 때)
    # -in : lib_path = '/…/libstruct_docparse.dylib'
    # -in : binding_dir = '/…/Struct-DocParse-OCR-rust/bindings/python'
    # -in : min_version = '0.5.0'
    # -in : chunk_options = 청킹 옵션 (설계서 4.1 SDP_OPEN.chunk) — tokenizer 는 절대경로
    # -option : ocr_options = OCR 옵션 (default={"enabled":True, "mode":"inline"})
    # -option : call_ocr_options = 파싱 때마다 넘길 OCR 호출 옵션 (default=None → 안 넘김)
    #           예: {"force_when": "missing_digits"} = 글자층에 숫자 빠짐 흔적("제 조제 항")이 있는 쪽을 OCR 해 채움
    #           ([bong][2026-12-17] AR-013 2차 — 파서 0.4.0+ 호출 옵션, 0.7.0 README)
    # -option : figure_ocr_options = [bong][2026-12-18] AR-017 그림 · 표 쪽 OCR 채움 옵션 (default=None → 끔)
    #           예: figure_hash_options(FigureOcrSettings) = {"mode": "missing_numbers", "max_pages": 50, …}
    #           => 청크 글을 바꾸므로 지문(options_hash)에만 넣는다. 실제 채움은 색인기(FigureOcrFiller)가 한다
    #------------------------------------------------------------------
    def __init__(self, lib_path:str, binding_dir:str, min_version:str, chunk_options:dict,
                 ocr_options:dict|None=None, call_ocr_options:dict|None=None, figure_ocr_options:dict|None=None):
        assert os.path.isfile(lib_path), f'lib_path not found:{lib_path}'
        assert os.path.isfile(os.path.join(binding_dir, "struct_docparse.py")), f'binding not found:{binding_dir}'
        assert "tokenizer" in chunk_options, f'chunk_options.tokenizer is empty'
        assert os.path.isfile(chunk_options["tokenizer"]), f'tokenizer not found:{chunk_options["tokenizer"]}'

        # 1) 바인딩 파일을 경로로 불러오기
        binding = self._load_binding(binding_dir=binding_dir)
        self.DocParseError = binding.DocParseError     # 파서 오류 종류 (rc 를 code 로 가짐)

        # 2) 열 때 옵션 — 청킹 기본값을 여기서 정해 두면 parse(chunk=True) 만으로 같은 옵션이 쓰인다
        if ocr_options is None:
            ocr_options = {"enabled": True, "mode": "inline"}
        open_options = {
            "ocr": ocr_options,
            "chunk": dict(chunk_options),
            "log": {"level": "warn"},
        }
        self.parser = binding.DocParser(lib_path, open_options)

        # 3) 판 확인 — MD 청크가 없는 옛 판이면 여기서 멈춘다
        self.version_text = self.parser.version()          # '0.5.0 blocks=8 chunk=2 ocr=…'
        if not is_version_at_least(self.version_text, min_version):
            self.parser.close()
            raise RuntimeError(f'파서 판이 낮음: {self.version_text} (최소 {min_version})')

        self.chunk_options = dict(chunk_options)
        self.options_hash = chunk_options_hash(chunk_options)

        #==============================================================
        # [bong][2026-12-17] AR-013 2차 — 파싱 때마다 넘길 OCR 호출 옵션 (missing_digits 등)
        # => 켜면 청크 글이 바뀌므로 지문(options_hash)에 넣어, 켜고 끌 때 문서가 다시 색인되게 한다
        #    (비어 있으면 지문은 예전과 같음 → 운영 DB 는 다시 색인되지 않음)
        #==============================================================
        #   [bong][2026-12-18] AR-017 — 그림 OCR 옵션도 같은 방식으로 더한다. 둘 다 비면 지문은 청킹 옵션만으로 낸
        #   예전 값 그대로, 호출 OCR 만 있으면 AR-013 때 값 그대로 (그때 색인한 DB 도 다시 색인되지 않음)
        #==============================================================
        self.call_ocr_options:dict = {}
        self.figure_ocr_options:dict = {}
        hash_input = dict(chunk_options)
        has_extra_options = False
        if call_ocr_options:
            self.call_ocr_options = dict(call_ocr_options)
            hash_input["_call_ocr"] = self.call_ocr_options     # 청킹 옵션 + 호출 OCR 옵션을 함께 지문으로
            has_extra_options = True
        if figure_ocr_options:
            self.figure_ocr_options = dict(figure_ocr_options)
            hash_input["_figure_ocr"] = self.figure_ocr_options # [bong][2026-12-18] AR-017 그림 OCR 옵션도 지문으로
            has_extra_options = True
        if has_extra_options:
            self.options_hash = chunk_options_hash(hash_input)
        #==============================================================
        self.parser_name = f'struct_docparse {self.version_text.split()[0]}'   # 'struct_docparse 0.5.0'

    #------------------------------------------------------------------
    # 바인딩 파일(struct_docparse.py)을 모듈로 불러오기
    # -in : binding_dir = '/…/bindings/python'
    # -out: module = struct_docparse 모듈
    #------------------------------------------------------------------
    @staticmethod
    def _load_binding(binding_dir:str):
        binding_path = os.path.join(binding_dir, "struct_docparse.py")
        spec = importlib.util.spec_from_file_location("struct_docparse", binding_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    #------------------------------------------------------------------
    # 문서 하나 파싱 + 청킹
    # -in : file_path = '/abs/dataset/doc/03.경조사지원규정_12.01.01.doc'
    # -option : title = 문서 제목 (default=None → 파일 이름)
    # -out: ParseOutcome (실패해도 예외 대신 rc · error 로)
    #------------------------------------------------------------------
    def parse(self, file_path:str, title:str|None=None)->ParseOutcome:
        assert file_path, f'file_path is empty'
        start_time = time.perf_counter()

        try:
            # chunk=True : 열 때 정한 청킹 옵션 그대로
            #==============================================================
            # [bong][2026-12-17] AR-013 2차 — 호출 OCR 옵션이 있으면 함께 넘김 (없으면 예전 호출 그대로)
            #==============================================================
            if self.call_ocr_options:
                result = self.parser.parse(file_path, title=title, chunk=True, ocr=self.call_ocr_options)
            else:
                result = self.parser.parse(file_path, title=title, chunk=True)
            #==============================================================
            parse_ms = (time.perf_counter() - start_time) * 1000
            return ParseOutcome(result=result, rc=0, error=None, parse_ms=parse_ms)

        except self.DocParseError as e:
            # 파서가 알려 준 실패 — 반환 코드와 sdp_last_error 를 그대로 남긴다
            parse_ms = (time.perf_counter() - start_time) * 1000
            rc = getattr(e, "code", -1)
            print(f'[error]DocParserWrapper.parse=>{os.path.basename(file_path)} rc={rc}:{e}')
            return ParseOutcome(result=None, rc=rc, error=str(e)[:1000], parse_ms=parse_ms)

        except Exception as e:
            # 그 밖의 실패 (파일 읽기 등)
            parse_ms = (time.perf_counter() - start_time) * 1000
            print(f'[error]DocParserWrapper.parse=>{os.path.basename(file_path)}:{e}')
            return ParseOutcome(result=None, rc=-99, error=f'{type(e).__name__}: {e}'[:1000], parse_ms=parse_ms)

    #------------------------------------------------------------------
    # [bong][2026-12-18] AR-017 그림 파일(PNG) 하나를 OCR 해 글만 돌려주기 => FigureOcrFiller 의 ocr_text_fn
    #   => 그림 파일은 글자층이 없어 열 때 정한 OCR(inline)로 읽힌다. 청킹은 하지 않는다 (chunk 를 안 넘김)
    #   => 파서 OCR 은 CPU(onnxruntime CPUExecutionProvider) — GPU 를 쓰지 않는다
    # -in : image_path = '/tmp/arag_figocr_…/page_3.png'
    # -out: text:str = 블록 글을 줄바꿈으로 이은 것 (실패면 예외 — 부르는 쪽이 그 쪽만 건너뜀)
    #------------------------------------------------------------------
    def ocr_image_text(self, image_path:str)->str:
        assert os.path.isfile(image_path), f'image not found:{image_path}'
        result = self.parser.parse(image_path)
        block_texts:list = []
        for block in result.get("blocks") or []:
            block_text = str(block.get("text", "") or "").strip()
            if block_text:
                block_texts.append(block_text)
        return "\n".join(block_texts)

    #------------------------------------------------------------------
    # 닫기 (OCR 엔진도 내림)
    #------------------------------------------------------------------
    def close(self):
        self.parser.close()
