#----------------------------------------------------------------------
# 설정 읽기 — config.toml (+ config.local.toml 덮어쓰기) (설계서 9장)
# - [bong][2026-12-16] 설정 파일들은 이제 config/ 폴더 안에 둔다 (config/config.toml, config/config.*.toml)
# - 상대경로 → 프로젝트 폴더 기준 절대경로 (설정 파일이 config/ 안에 있으면 그 위 폴더)
# - "env:이름" → 환경변수 값
# - 설정 지문(config_hash) → 실행 기록 versions.config_hash (15.3)
# - tomllib 은 파이썬 3.11+ 표준 라이브러리 (설치 필요 없음)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# config = load_config("/Volumes/데이터/project/AgenticRAG/config/config.toml")
# config = load_config("config.qwen38.toml")   # 예전처럼 이름만 줘도 config/ 폴더에서 찾음
# config["mongo"]["uri"], config["_root"], config["_hash"]
#--------------------------------------------------------------------------------
import copy
import hashlib
import json
import os
import tomllib

__all__ = ["load_config", "resolve_config_path", "DEFAULT_CONFIG_NAME", "CONFIG_DIR_NAME"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
DEFAULT_CONFIG_NAME = "config.toml"
# [bong][2026-12-16] 설정 파일을 모아 두는 폴더 이름 => 이 폴더 안의 설정은 그 위 폴더를 프로젝트 폴더로 본다
CONFIG_DIR_NAME = "config"
LOCAL_CONFIG_NAME = "config.local.toml"     # 이 컴퓨터에서만 바꿀 값 (git 제외)
ENV_PREFIX = "env:"

# 경로로 바꿀 값들 (절 이름, 키)
PATH_KEYS = [
    ("parser", "lib_path"),
    ("parser", "binding_dir"),
    ("obs", "spool_dir"),
    ("eval", "evalset_v2"),         # [bong][2026-12-01] 평가 경로
    ("eval", "evalset_mismatch"),
    ("eval", "runs_dir"),
]


#----------------------------------------------------------------------
# 두 dict 겹치기 => override 의 값이 base 를 덮는다 (안쪽 dict 도 차례로)
# -in : base = {"mongo": {"uri": "a", "db": "x"}}
# -in : override = {"mongo": {"db": "y"}}
# -out: merged = {"mongo": {"uri": "a", "db": "y"}}
#----------------------------------------------------------------------
def deep_merge(base:dict, override:dict)->dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        both_dicts = isinstance(value, dict) and isinstance(merged.get(key), dict)
        if both_dicts:
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


#----------------------------------------------------------------------
# "env:이름" 값을 환경변수로 바꾸기 (안쪽까지)
# -in : value = "env:MONGO_URI"
# -out: 바꾼 값 (환경변수가 없으면 오류)
#----------------------------------------------------------------------
def resolve_env(value):
    #-------------------------------------------------------------------
    if isinstance(value, dict):
        resolved:dict = {}
        for key, inner_value in value.items():
            resolved[key] = resolve_env(inner_value)
        return resolved
    #-------------------------------------------------------------------
    if isinstance(value, list):
        resolved_list:list = []
        for item in value:
            resolved_list.append(resolve_env(item))
        return resolved_list
    #-------------------------------------------------------------------
    if isinstance(value, str) and value.startswith(ENV_PREFIX):
        env_name = value[len(ENV_PREFIX):]
        env_value = os.environ.get(env_name)
        assert env_value is not None, f'환경변수 없음:{env_name}'
        return env_value
    return value


#----------------------------------------------------------------------
# [bong][2026-12-16] 설정 파일 경로 찾기 — 설정 파일을 config/ 폴더로 옮겨서 예전 경로도 받아 줌
# => 주어진 경로에 파일이 있으면 그대로, 없으면 같은 폴더의 config/ 안에서 같은 이름을 찾는다
# => 그래서 셸 스크립트의 --config config.qwen38.toml, 도구의 AGENTIC_ROOT/config.toml 도 그대로 동작
# -in : path = 'config.qwen38.toml' 또는 '/Volumes/데이터/project/AgenticRAG/config.toml'
# -out: found_path:str = 실제 있는 파일 경로 (못 찾으면 받은 경로 그대로 => load_config 의 assert 가 알림)
#----------------------------------------------------------------------
def resolve_config_path(path:str)->str:
    assert path, f'path is empty'

    # 1) 주어진 경로에 파일이 있으면 그대로 사용
    if os.path.isfile(path):
        return path

    # 2) 같은 폴더의 config/ 안에서 같은 이름 찾기
    parent_dir = os.path.dirname(path)                       # 'config.qwen38.toml' 이면 '' (지금 폴더)
    file_name = os.path.basename(path)
    moved_path = os.path.join(parent_dir, CONFIG_DIR_NAME, file_name)
    if os.path.isfile(moved_path):
        return moved_path

    # 3) 못 찾음 => 받은 경로 그대로 돌려줌
    return path


#----------------------------------------------------------------------
# 설정 파일 위치로 프로젝트 폴더 정하기
# [bong][2026-12-16] 설정을 config/ 폴더로 옮겨서 추가 => 설정 안의 상대경로(파서 lib · 평가 · 색인 폴더)는 프로젝트 폴더 기준
# -in : config_path = '/Volumes/데이터/project/AgenticRAG/config/config.toml'
# -out: project_root:str = '/Volumes/데이터/project/AgenticRAG' (config/ 안이 아니면 설정 파일 폴더 그대로)
#----------------------------------------------------------------------
def find_project_root(config_path:str)->str:
    config_dir = os.path.dirname(os.path.abspath(config_path))     # 설정 파일이 있는 폴더
    is_in_config_dir = os.path.basename(config_dir) == CONFIG_DIR_NAME
    if is_in_config_dir:                                            # config/ 안 => 그 위 폴더가 프로젝트 폴더
        return os.path.dirname(config_dir)
    return config_dir                                               # 예전처럼 프로젝트 폴더에 바로 있는 경우


#----------------------------------------------------------------------
# 설정 읽기
# [bong][2026-12-16] config/ 폴더로 옮김 — 경로 찾기(resolve_config_path) · 프로젝트 폴더(find_project_root) 추가
# -in : path = '/Volumes/데이터/project/AgenticRAG/config/config.toml'
# -out: config:dict = 설정 + "_root"(프로젝트 폴더) + "_hash"(설정 지문 12자) + "_config_path"(읽은 설정 파일)
#----------------------------------------------------------------------
def load_config(path:str)->dict:
    path = resolve_config_path(path=path)                   # [bong][2026-12-16] 예전 경로면 config/ 안에서 찾음
    assert os.path.isfile(path), f'config not found:{path}'
    config_dir = os.path.dirname(os.path.abspath(path))     # 설정 파일 폴더 (config.local.toml 도 여기)
    root = find_project_root(config_path=path)              # 상대경로 기준 폴더

    # 1) 기본 설정 + 이 컴퓨터 설정 겹치기
    with open(path, "rb") as f:
        config = tomllib.load(f)
    local_path = os.path.join(config_dir, LOCAL_CONFIG_NAME)     # [bong][2026-12-16] 설정 파일 옆 (config/config.local.toml)
    if os.path.isfile(local_path):
        with open(local_path, "rb") as f:
            local_config = tomllib.load(f)
        config = deep_merge(config, local_config)

    # 2) 설정 지문 — 환경변수를 풀기 전 값으로 (비밀값이 지문에 섞이지 않게)
    config_text = json.dumps(config, sort_keys=True, ensure_ascii=False)
    config_hash = hashlib.sha256(config_text.encode("utf-8")).hexdigest()[:12]

    # 3) 환경변수 풀기
    config = resolve_env(config)

    # 4) 상대경로 → 절대경로
    for section_name, key in PATH_KEYS:
        section = config.get(section_name, {})
        if key in section and section[key]:
            section[key] = os.path.normpath(os.path.join(root, section[key]))
    chunk_section = config.get("parser", {}).get("chunk", {})
    if chunk_section.get("tokenizer"):
        chunk_section["tokenizer"] = os.path.normpath(os.path.join(root, chunk_section["tokenizer"]))

    # 5) 비어 있으면 앞 절 값을 쓰는 것들
    if config.get("obs", {}).get("uri", "") == "":
        config.setdefault("obs", {})["uri"] = config["mongo"]["uri"]

    config["_root"] = root
    config["_hash"] = config_hash
    config["_config_path"] = os.path.abspath(path)          # [bong][2026-12-16] 실제로 읽은 설정 파일 (로그 확인용)
    return config
