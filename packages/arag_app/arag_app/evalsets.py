#----------------------------------------------------------------------
# AR-016 평가셋 · conformal 보정용 셋 분할 검사 — 문항 겹침 · 문서군별 문항 수
# - 겹침 : 평가셋과 보정용 셋 사이에 문항 id 가 같거나, 질문 문장이 (띄어쓰기 · 문장부호 · 대소문자를 빼고) 같으면 겹침
#          => 보정용 질문이 평가셋에 섞이면 conformal 문턱을 평가셋에서 재는 꼴이 되어 α 보장이 깨짐 (spec SC-002)
# - 문서군 : 문항의 group 필드 (예: "인사규정"), 없으면 첫 문서 id("doc:G1"), 그것도 없으면 "(미지정)"
# - 목표 : 평가셋 100문항 이상(SC-003) · 보정용 30문항 이상(SC-002) · 문서군마다 최소 문항 수
# - 실행 : .venv/bin/python -m arag_app eval split-check
#          .venv/bin/python -m arag_app eval split-check --evalset dataset/eval/evalset_gov_v2.jsonl --calibset dataset/eval/calibset_gov_v1.jsonl
#          (기본 = [eval].evalset_gov_v2 + evalset_gov(v1) 대 [eval].calibset_gov — 없는 파일은 "없음" 만 알림)
# - 질문 · 정답 원문이 들어 있어 결과 파일은 쓰지 않고 화면에만 (문항 id · 문서군 이름만 보여 줌)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.evalsets import split_check, group_counts, run_split_check
# result = split_check(eval_sets={"gov_v2": eval_rows}, calib_rows=calib_rows)   # → overlap_ids · overlap_questions
# counts = group_counts(eval_rows)                                               # → {"인사규정": 12, …}
# outcome = run_split_check(config)                                              # 설정 경로로 검사 + 화면 표
#--------------------------------------------------------------------------------
import json
import os
import re
import unicodedata

__all__ = ["GROUP_UNKNOWN", "normalize_question", "group_of", "group_counts", "read_items", "split_check",
           "run_split_check"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
GROUP_UNKNOWN = "(미지정)"          # group · doc_ids 가 모두 없는 문항의 문서군 이름
DEFAULT_MIN_GROUP_ITEMS = 5         # 문서군마다 최소 문항 수 (이보다 적으면 "부족" 표시 — 층화가 한쪽으로 쏠렸는지)
TARGET_EVALSET_ITEMS = 100          # spec SC-003 : gov 평가셋 100문항 이상
TARGET_CALIB_ITEMS = 30             # spec SC-002 : 보정용 질문 30개 이상 (AR-012 최소 보정용 수와 같음)
NON_WORD_PATTERN = re.compile(r'[\W_]+')     # 글자 · 숫자가 아닌 것 (공백 · 문장부호 · 기호) — 한글은 \w 에 들어감


#----------------------------------------------------------------------
# 질문 비교용 정규화 => NFKC(전각 → 반각) · 소문자 · 공백 · 문장부호 · 기호 제거
# -in : question = ' 출장비 한도는 얼마인가요? '
# -out: normalized:str = '출장비한도는얼마인가요'
#----------------------------------------------------------------------
def normalize_question(question:str)->str:
    if not question:
        return ""
    nfkc_text = unicodedata.normalize("NFKC", question)     # 'ＫＴＸ' → 'KTX'
    lower_text = nfkc_text.lower()                          # 'KTX' → 'ktx'
    return NON_WORD_PATTERN.sub("", lower_text)


#----------------------------------------------------------------------
# 문항의 문서군 => group 필드 → 첫 문서 id → (미지정)
# -in : item = {"id": "G101", "group": "인사규정", "doc_ids": ["G1"]}
# -out: group_name:str = '인사규정' | 'doc:G1' | '(미지정)'
#----------------------------------------------------------------------
def group_of(item:dict)->str:
    group_value = item.get("group")
    if group_value:
        return str(group_value)
    doc_ids = item.get("doc_ids") or []
    if len(doc_ids) > 0:
        return f'doc:{doc_ids[0]}'
    return GROUP_UNKNOWN


#----------------------------------------------------------------------
# 문서군별 문항 수 (spec FR-007) => 많은 순, 같으면 이름 순
# -in : rows = 평가 문항 목록
# -out: counts:dict = {"인사규정": 12, "보안규정": 8}
#----------------------------------------------------------------------
def group_counts(rows:list)->dict:
    counts:dict = {}
    for row in rows:
        group_name = group_of(row)
        counts[group_name] = counts.get(group_name, 0) + 1
    sorted_names = sorted(counts.keys(), key=lambda name: (-counts[name], name))     # 많은 순 → 이름 순
    sorted_counts:dict = {}
    for name in sorted_names:
        sorted_counts[name] = counts[name]
    return sorted_counts


#----------------------------------------------------------------------
# 평가 문항 파일 읽기 (빈 줄 · '#' 주석 줄은 건너뜀)
# -in : path = 'dataset/eval/evalset_gov_v2.jsonl'
# -out: rows:list
#----------------------------------------------------------------------
def read_items(path:str)->list:
    assert os.path.isfile(path), f'evalset not found:{path}'
    rows:list = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            rows.append(json.loads(text))
    return rows


#----------------------------------------------------------------------
# 한 셋 안의 같은 질문 묶음 (정규화 질문이 같은 id 들)
# -in : rows
# -out: duplicates:list = [["A", "B"], …] (2개 이상인 묶음만)
#----------------------------------------------------------------------
def duplicate_questions(rows:list)->list:
    ids_by_question:dict = {}
    for row in rows:
        normalized = normalize_question(row.get("question", ""))
        if not normalized:
            continue
        ids_by_question.setdefault(normalized, []).append(str(row.get("id", "")))
    duplicates:list = []
    for id_list in ids_by_question.values():
        if len(id_list) > 1:
            duplicates.append(id_list)
    return duplicates


#----------------------------------------------------------------------
# 평가셋 · 보정용 셋 겹침 검사 (spec FR-006)
#   1) id 겹침 : 보정용 문항 id 가 평가셋 어디에든 있으면
#   2) 질문 겹침 : 정규화 질문이 같으면 (id 가 달라도)
#   3) 각 셋 안의 같은 질문 묶음 (참고)
# -in : eval_sets = {"gov_v2": [문항, …], "gov_v1": […]}, calib_rows = 보정용 문항 목록 (None 이면 겹침 검사 안 함)
# -out: result:dict = {"n_eval": {셋: 수}, "n_calib", "overlap_ids": [{"set","eval_id","calib_id"}],
#                      "overlap_questions": [{"set","eval_id","calib_id"}], "overlap_total", "duplicates": {셋: [[id,…]]}}
#----------------------------------------------------------------------
def split_check(eval_sets:dict, calib_rows:list|None)->dict:
    result:dict = {"n_eval": {}, "n_calib": 0, "overlap_ids": [], "overlap_questions": [], "overlap_total": 0,
                   "duplicates": {}}

    # 1) 평가셋 쪽 찾아보기 표 (id → 셋, 정규화 질문 → (셋, id))
    eval_id_index:dict = {}
    eval_question_index:dict = {}
    for set_name, rows in eval_sets.items():
        result["n_eval"][set_name] = len(rows)
        result["duplicates"][set_name] = duplicate_questions(rows)
        for row in rows:
            row_id = str(row.get("id", ""))
            eval_id_index.setdefault(row_id, set_name)
            normalized = normalize_question(row.get("question", ""))
            if normalized:
                eval_question_index.setdefault(normalized, (set_name, row_id))

    if calib_rows is None:
        return result

    # 2) 보정용 문항마다 겹침 확인
    result["n_calib"] = len(calib_rows)
    result["duplicates"]["calib"] = duplicate_questions(calib_rows)
    for row in calib_rows:
        calib_id = str(row.get("id", ""))
        #-------------------------------------------------------------------
        if calib_id in eval_id_index:                          # id 가 같음
            result["overlap_ids"].append({"set": eval_id_index[calib_id], "eval_id": calib_id, "calib_id": calib_id})
            continue                                           # 같은 문항을 두 번 세지 않음
        #-------------------------------------------------------------------
        normalized = normalize_question(row.get("question", ""))
        if normalized and normalized in eval_question_index:  # 질문 문장이 같음
            set_name, eval_id = eval_question_index[normalized]
            result["overlap_questions"].append({"set": set_name, "eval_id": eval_id, "calib_id": calib_id})
    result["overlap_total"] = len(result["overlap_ids"]) + len(result["overlap_questions"])
    return result


#----------------------------------------------------------------------
# 프로젝트 폴더 기준 경로
# -in : config, path = 'dataset/eval/evalset_gov_v2.jsonl'
# -out: absolute_path:str
#----------------------------------------------------------------------
def project_path(config:dict, path:str)->str:
    if not path or os.path.isabs(path):
        return path
    return os.path.join(config.get("_root", os.getcwd()), path)


#----------------------------------------------------------------------
# 파일 이름 → 셋 이름 ('dataset/eval/evalset_gov_v2.jsonl' → 'evalset_gov_v2')
#----------------------------------------------------------------------
def set_name_of(path:str)->str:
    file_name = os.path.basename(path)
    stem, _extension = os.path.splitext(file_name)
    return stem


#----------------------------------------------------------------------
# 검사 명령 (eval split-check) — 문서군 표 · 겹침 · 목표 확인을 화면에
# -in : config
# -option : evalset_paths = 평가셋 경로 목록 (default=[eval].evalset_gov_v2 + [eval].evalset_gov)
#           calibset_path = 보정용 셋 경로 (default=[eval].calibset_gov)
#           min_group_items = 문서군 최소 문항 수 (default=5)
# -out: result:dict = {"exit_code","groups","short_groups","check","targets","missing"}
#       exit_code : 0 = 겹침 없음, 1 = 겹침 있음, 2 = 평가셋 파일이 하나도 없음
#----------------------------------------------------------------------
def run_split_check(config:dict, evalset_paths:list|None=None, calibset_path:str="",
                    min_group_items:int=DEFAULT_MIN_GROUP_ITEMS)->dict:
    eval_config = config.get("eval", {})
    result:dict = {"exit_code": 0, "groups": {}, "short_groups": {}, "check": None, "targets": {}, "missing": []}

    # 1) 경로 정하기
    if evalset_paths is None or len(evalset_paths) == 0:
        evalset_paths = []
        for key in ["evalset_gov_v2", "evalset_gov"]:          # 확장셋 + 기존 gov(보정용과 겹치면 안 됨)
            if eval_config.get(key):
                evalset_paths.append(eval_config[key])
    if not calibset_path:
        calibset_path = eval_config.get("calibset_gov", "")

    # 2) 평가셋 읽기 + 문서군 표
    print("=" * 80)
    eval_sets:dict = {}
    for path in evalset_paths:
        full_path = project_path(config, path)
        if not os.path.isfile(full_path):
            result["missing"].append(path)
            print(f'*평가셋 없음:{path}')
            continue
        set_name = set_name_of(full_path)
        rows = read_items(full_path)
        eval_sets[set_name] = rows
        counts = group_counts(rows)
        result["groups"][set_name] = counts
        short_names:list = []
        for group_name, count in counts.items():
            if count < min_group_items:
                short_names.append(group_name)
        result["short_groups"][set_name] = short_names
        print(f'*평가셋:{set_name} 문항:{len(rows)} 문서군:{len(counts)} (최소 {min_group_items}문항 미만:{len(short_names)})')
        for group_name, count in counts.items():
            mark = ""
            if count < min_group_items:
                mark = "  ← 부족"
            print(f'\t{group_name}\t{count}{mark}')
    if len(eval_sets) == 0:
        print('[error]split-check=>평가셋 파일이 하나도 없음 — [eval].evalset_gov_v2 를 만들거나 --evalset 으로 지정')
        result["exit_code"] = 2
        return result

    # 3) 보정용 셋 읽기 + 겹침
    calib_rows = None
    full_calib_path = project_path(config, calibset_path)
    if calibset_path and os.path.isfile(full_calib_path):
        calib_rows = read_items(full_calib_path)
        calib_counts = group_counts(calib_rows)
        result["groups"][set_name_of(full_calib_path)] = calib_counts
        print(f'*보정용 셋:{set_name_of(full_calib_path)} 문항:{len(calib_rows)} 문서군:{len(calib_counts)}')
        for group_name, count in calib_counts.items():
            print(f'\t{group_name}\t{count}')
    else:
        if calibset_path:
            result["missing"].append(calibset_path)
        print(f'*보정용 셋 없음:{calibset_path or "(경로 없음)"} — 겹침 검사는 건너뜀')

    if calib_rows is not None:
        check = split_check(eval_sets=eval_sets, calib_rows=calib_rows)
        result["check"] = check
        print(f'*겹침:{check["overlap_total"]} (id {len(check["overlap_ids"])} · 질문 {len(check["overlap_questions"])})')
        for entry in check["overlap_ids"]:
            print(f'\tid 겹침\t{entry["set"]}:{entry["eval_id"]} = 보정용:{entry["calib_id"]}')
        for entry in check["overlap_questions"]:
            print(f'\t질문 겹침\t{entry["set"]}:{entry["eval_id"]} = 보정용:{entry["calib_id"]}')
        for set_name, groups_of_ids in check["duplicates"].items():
            for id_list in groups_of_ids:
                print(f'\t같은 질문(셋 안)\t{set_name}:{",".join(id_list)}')
        if check["overlap_total"] > 0:
            result["exit_code"] = 1

    # 4) 목표 (SC-002 · SC-003) — 첫 평가셋(기본 = gov 확장셋) 기준
    first_set_name = list(eval_sets.keys())[0]
    eval_count = len(eval_sets[first_set_name])
    result["targets"]["evalset_items"] = {"set": first_set_name, "n": eval_count, "target": TARGET_EVALSET_ITEMS,
                                          "ok": eval_count >= TARGET_EVALSET_ITEMS}
    calib_count = 0
    if calib_rows is not None:
        calib_count = len(calib_rows)
    result["targets"]["calib_items"] = {"n": calib_count, "target": TARGET_CALIB_ITEMS,
                                        "ok": calib_count >= TARGET_CALIB_ITEMS}
    for target_name, target in result["targets"].items():
        state = "충족" if target["ok"] else "미달"
        print(f'*목표 {target_name}:{target["n"]}/{target["target"]} {state}')
    return result
