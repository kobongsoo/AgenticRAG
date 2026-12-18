#----------------------------------------------------------------------
# AR-017 시험 PDF 만들기 — 그림 안에만 숫자가 있는 쪽 1 + 보통 글 쪽 1 (원문 없음, 지어낸 값)
#   1쪽 : 글자층 = 그림 제목 한 줄(2자리 이상 숫자 없음) + 막대그래프 그림(PNG) — 그림 안에만 '2,345억' 등 숫자
#   2쪽 : 글자층 = 보통 문단 (그림 없음)
# - 설치 : reportlab · pillow (이미 있음)
# - 실행 : .venv/bin/python tests/samples/figure_ocr/make_samples.py <출력 폴더>
#          => <출력 폴더>/figure_numbers.pdf
# - 주의 : 시험 때마다 임시 폴더에 새로 만든다 (바이너리 파일을 저장소에 두지 않으려고)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from make_samples import make_figure_pdf, FIGURE_NUMBERS
# pdf_path = make_figure_pdf(out_dir="/tmp/x")
#--------------------------------------------------------------------------------
import os
import sys

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
SAMPLE_NAME = "figure_numbers.pdf"                  # 만들 파일 이름
FIGURE_TITLE = "그림 1. 국방 R&D 예산 추이 (단위: 억 원)"   # 1쪽 글자층 (2자리 이상 숫자 없음)
FIGURE_BARS = [("2021년", "1,987억", 0.62), ("2022년", "2,108억", 0.74), ("2023년", "2,345억", 0.95)]   # (라벨, 값, 막대 높이 비율)
FIGURE_NUMBERS = ["2,345억", "2,108억", "1,987억"]   # 그림 안에만 있는 숫자 (시험이 찾는 값)
PLAIN_TEXT = ("제2장 운영 원칙\n연구 과제는 분기마다 점검하고, 결과는 담당 부서가 정리해 보고한다. "
              "예산 집행 현황은 별도 표로 관리하며 이 문서에는 싣지 않는다.")
FONT_CANDIDATES = [                                 # 한글 글꼴 (그림 글 · 글자층 모두)
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/Library/Fonts/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]
IMAGE_WIDTH = 1200                                  # 그림 픽셀 폭
IMAGE_HEIGHT = 800                                  # 그림 픽셀 높이


#----------------------------------------------------------------------
# 한글 글꼴 찾기
# -out: path:str (없으면 FileNotFoundError)
#----------------------------------------------------------------------
def find_korean_font()->str:
    for candidate in FONT_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f'한글 글꼴 없음:{FONT_CANDIDATES}')


#----------------------------------------------------------------------
# 막대그래프 PNG 만들기 (숫자는 그림 안에만)
# -in : png_path = '/tmp/x/bar.png', font_path
# -out: png_path:str
#----------------------------------------------------------------------
def make_bar_chart_png(png_path:str, font_path:str)->str:
    from PIL import Image, ImageDraw, ImageFont     # pip install pillow

    image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    label_font = ImageFont.truetype(font_path, 44)  # 크게 써야 OCR 이 잘 읽음
    base_y = IMAGE_HEIGHT - 120                     # 막대 바닥 줄
    bar_width = 220
    for index, (label, value, ratio) in enumerate(FIGURE_BARS):
        left = 140 + index * 360
        top = base_y - int((base_y - 120) * ratio)
        draw.rectangle([left, top, left + bar_width, base_y], fill=(70, 110, 180))     # 막대
        draw.text((left + 10, top - 60), value, fill="black", font=label_font)          # 값 (막대 위)
        draw.text((left + 40, base_y + 20), label, fill="black", font=label_font)       # 연도 (막대 아래)
    draw.line([100, base_y, IMAGE_WIDTH - 60, base_y], fill="black", width=4)            # 가로축
    image.save(png_path, format="PNG")
    return png_path


#----------------------------------------------------------------------
# 시험 PDF 만들기
# -in : out_dir = 출력 폴더
# -out: pdf_path:str
#----------------------------------------------------------------------
def make_figure_pdf(out_dir:str)->str:
    from reportlab.pdfbase import pdfmetrics        # pip install reportlab
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    os.makedirs(out_dir, exist_ok=True)
    font_path = find_korean_font()
    font_name = "SampleKorean"
    if font_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(font_name, font_path))

    png_path = make_bar_chart_png(png_path=os.path.join(out_dir, "bar_chart.png"), font_path=font_path)
    pdf_path = os.path.join(out_dir, SAMPLE_NAME)
    pdf = canvas.Canvas(pdf_path, pagesize=(595, 842), invariant=1)   # invariant=1 : 같은 입력이면 같은 파일

    # 1쪽 — 제목 줄 + 그림
    pdf.setFont(font_name, 14)
    pdf.drawString(60, 780, FIGURE_TITLE)
    pdf.drawImage(png_path, 60, 380, width=475, height=316)
    pdf.showPage()

    # 2쪽 — 보통 문단
    pdf.setFont(font_name, 11)
    y_position = 780
    for line in PLAIN_TEXT.split("\n"):
        pdf.drawString(60, y_position, line[:60])
        y_position -= 18
        if len(line) > 60:
            pdf.drawString(60, y_position, line[60:])
            y_position -= 18
    pdf.showPage()
    pdf.save()
    return pdf_path


if __name__ == "__main__":
    output_dir = "."
    if len(sys.argv) > 1:
        output_dir = sys.argv[1]
    print(make_figure_pdf(out_dir=output_dir))
