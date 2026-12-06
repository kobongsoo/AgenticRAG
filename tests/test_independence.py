#----------------------------------------------------------------------
# 독립성 시험 (설계서 16.7) — arag_core 는 pydantic · 표준 라이브러리 밖을 import 하지 않는다
# - 블록 패키지(2단계부터)도 여기에 더해 "arag_core 밖을 import 하지 않음" 을 검사한다
#----------------------------------------------------------------------
import ast
import os
import sys

PACKAGES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "packages")

# 패키지 → import 해도 되는 바깥 최상위 모듈
ALLOWED_IMPORTS = {
    "arag_core": {"pydantic"},
    # [bong][2026-12-01] 2단계 블록 — arag_core(+ 계약용 pydantic) 밖을 import 하면 안 된다
    "arag_retrieve": {"pydantic", "arag_core"},
    "arag_analyze": {"pydantic", "arag_core"},
    "arag_generate": {"pydantic", "arag_core"},
    # [bong][2026-12-01] 3단계 블록
    "arag_summarize": {"pydantic", "arag_core"},
    "arag_aggregate": {"pydantic", "arag_core"},
    "arag_reason": {"pydantic", "arag_core"},
    "arag_replan": {"pydantic", "arag_core"},
    # [bong][2026-12-01] 4단계 블록
    "arag_query": {"pydantic", "arag_core"},
    "arag_verify": {"pydantic", "arag_core"},
    # [bong][2026-12-02] 온톨로지 1단계 블록
    "arag_extract": {"pydantic", "arag_core"},
    # [bong][2026-12-02] 온톨로지 2단계 블록
    "arag_graph": {"pydantic", "arag_core"},
}


#----------------------------------------------------------------------
# 패키지 안 .py 파일들이 import 하는 최상위 모듈 이름 모으기
# -in : package_name = 'arag_core'
# -out: names:set = {'pydantic', 'typing', …}
#----------------------------------------------------------------------
def collect_imports(package_name:str)->set:
    names:set = set()
    package_dir = os.path.join(PACKAGES_DIR, package_name, package_name)
    for file_name in os.listdir(package_dir):
        if not file_name.endswith(".py"):
            continue
        with open(os.path.join(package_dir, file_name), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            #-------------------------------------------------------------------
            if isinstance(node, ast.Import):
                for alias in node.names:
                    names.add(alias.name.split(".")[0])
            #-------------------------------------------------------------------
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names


# 표준 라이브러리 + 허용 목록 밖 import 가 없어야 한다 (블록끼리 서로 import 하는 것도 걸린다)
def test_blocks_import_only_core():
    for package_name, allowed in ALLOWED_IMPORTS.items():
        imported = collect_imports(package_name)
        outside:list = []
        for name in sorted(imported):
            is_stdlib = name in sys.stdlib_module_names
            if not is_stdlib and name not in allowed and name != package_name:
                outside.append(name)
        assert outside == [], f'{package_name} 가 바깥 모듈을 import 함: {outside}'
