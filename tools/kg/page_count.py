#----------------------------------------------------------------------
# 문서 쪽수 읽기 (온톨로지 구축 속도를 "쪽당 시간" 으로 보고하려고)
# - .docx : docProps/app.xml 의 <Pages> (Word 가 저장할 때 적어 둔 값)
# - .doc  : OLE(복합 문서) 안 "\x05SummaryInformation" 스트림의 PIDSI_PAGECOUNT(속성 14)
#           => 바깥 패키지(olefile) 없이 읽으려고 복합 문서 형식(CFB)을 직접 조금만 푼다
# - .pdf · 그 밖 : 색인 documents.pages 를 쓰고, 없으면 None
# - 주의 : Word 가 마지막으로 저장할 때의 쪽수다 (글꼴 · 용지에 따라 실제 인쇄 쪽수와 다를 수 있음)
# - 실행 : python3 tools/kg/page_count.py <파일> [<파일> …]
#----------------------------------------------------------------------
import re
import struct
import sys
import zipfile

ENDOFCHAIN = 0xFFFFFFFE           # CFB 섹터 사슬 끝
PIDSI_PAGECOUNT = 14              # SummaryInformation 의 쪽수 속성 번호
VT_I4 = 3                         # 4바이트 정수 형식


#----------------------------------------------------------------------
# .docx 쪽수
# -in : path = '/…/x.docx'
# -out: pages:int 또는 None
#----------------------------------------------------------------------
def docx_pages(path:str):
    try:
        with zipfile.ZipFile(path) as package:
            app_xml = package.read("docProps/app.xml").decode("utf-8", "ignore")
    except (KeyError, zipfile.BadZipFile):
        return None
    match = re.search(r"<Pages>(\d+)</Pages>", app_xml)
    if match:
        return int(match.group(1))
    return None


#----------------------------------------------------------------------
# .doc 쪽수 => CFB 머리 → FAT → 디렉터리 → SummaryInformation 스트림 → 속성 14
# -in : path = '/…/x.doc'
# -out: pages:int 또는 None (형식이 다르면)
#----------------------------------------------------------------------
def doc_pages(path:str):
    data = open(path, "rb").read()
    if data[:8] != bytes.fromhex("D0CF11E0A1B11AE1"):
        return None

    # 1) 머리 (512바이트)
    sector_size = 1 << struct.unpack_from("<H", data, 30)[0]          # 보통 512
    mini_sector_size = 1 << struct.unpack_from("<H", data, 32)[0]     # 보통 64
    dir_start = struct.unpack_from("<I", data, 48)[0]
    mini_cutoff = struct.unpack_from("<I", data, 56)[0]               # 이보다 작은 스트림은 미니 스트림에
    minifat_start = struct.unpack_from("<I", data, 60)[0]
    difat = list(struct.unpack_from("<109I", data, 76))               # FAT 섹터 번호 (앞 109개 — 작은 문서는 이것으로 충분)

    def sector_bytes(sector_no:int)->bytes:
        offset = (sector_no + 1) * sector_size
        return data[offset:offset + sector_size]

    # 2) FAT (섹터 → 다음 섹터)
    fat:list = []
    for fat_sector in difat:
        if fat_sector >= ENDOFCHAIN - 1:
            continue
        fat.extend(struct.unpack(f"<{sector_size // 4}I", sector_bytes(fat_sector)))

    def read_chain(start:int)->bytes:
        parts:list = []
        sector_no = start
        guard = 0
        while sector_no < len(fat) and sector_no != ENDOFCHAIN and guard < 100000:
            parts.append(sector_bytes(sector_no))
            sector_no = fat[sector_no]
            guard += 1
        return b"".join(parts)

    # 3) 디렉터리 (항목 128바이트) — 이름 · 시작 섹터 · 크기
    directory = read_chain(dir_start)
    entries:list = []
    for offset in range(0, len(directory), 128):
        entry = directory[offset:offset + 128]
        if len(entry) < 128:
            break
        name_length = struct.unpack_from("<H", entry, 64)[0]
        name = entry[:max(name_length - 2, 0)].decode("utf-16-le", "ignore")
        start = struct.unpack_from("<I", entry, 116)[0]
        size = struct.unpack_from("<I", entry, 120)[0]
        entries.append((name, start, size))
    if len(entries) == 0:
        return None
    root_start, root_size = entries[0][1], entries[0][2]             # 첫 항목 = 루트 (미니 스트림 보관 장소)

    # 4) SummaryInformation 스트림 읽기 (작으면 미니 스트림에서)
    stream = None
    for name, start, size in entries:
        if name != "\x05SummaryInformation":
            continue
        if size >= mini_cutoff:
            stream = read_chain(start)[:size]
        else:
            mini_stream = read_chain(root_start)[:root_size]
            minifat = struct.unpack(f"<{len(read_chain(minifat_start)) // 4}I", read_chain(minifat_start))
            parts:list = []
            mini_no = start
            guard = 0
            while mini_no < len(minifat) and mini_no != ENDOFCHAIN and guard < 100000:
                parts.append(mini_stream[mini_no * mini_sector_size:(mini_no + 1) * mini_sector_size])
                mini_no = minifat[mini_no]
                guard += 1
            stream = b"".join(parts)[:size]
    if stream is None or len(stream) < 48:
        return None

    # 5) 속성 집합 → 속성 14 (쪽수)
    section_offset = struct.unpack_from("<I", stream, 44)[0]
    property_count = struct.unpack_from("<I", stream, section_offset + 4)[0]
    for property_no in range(property_count):
        property_id, value_offset = struct.unpack_from("<II", stream, section_offset + 8 + property_no * 8)
        if property_id != PIDSI_PAGECOUNT:
            continue
        value_type = struct.unpack_from("<I", stream, section_offset + value_offset)[0]
        if value_type == VT_I4:
            return struct.unpack_from("<i", stream, section_offset + value_offset + 4)[0]
    return None


#----------------------------------------------------------------------
# 파일 하나의 쪽수 (형식에 따라)
# -in : path
# -out: pages:int 또는 None
#----------------------------------------------------------------------
def page_count(path:str):
    lower_path = path.lower()
    if lower_path.endswith(".docx"):
        return docx_pages(path)
    if lower_path.endswith(".doc"):
        return doc_pages(path)
    return None


if __name__ == "__main__":
    for file_path in sys.argv[1:]:
        print(f'{page_count(file_path)}\t{file_path}')
