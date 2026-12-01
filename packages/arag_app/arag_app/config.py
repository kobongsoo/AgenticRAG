#----------------------------------------------------------------------
# 설정 읽기 — config.toml (+ config.local.toml 덮어쓰기) (설계서 9장)
# - 상대경로 → config.toml 폴더 기준 절대경로
# - "env:이름" → 환경변수 값
# - 설정 지문(config_hash) → 실행 기록 versions.config_hash (15.3)
# - tomllib 은 파이썬 3.11+ 표준 라이브러리 (설치 필요 없음)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# config = load_config("/Volumes/데이터/project/AgenticRAG/config.toml")
# config["mongo"]["uri"], config["_root"], config["_hash"]
#--------------------------------------------------------------------------------
import copy
import hashlib
import json
import os
import tomllib

__all__ = ["load_config", "DEFAULT_CONFIG_NAME"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
DEFAULT_CONFIG_NAME = "config.toml"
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
# 설정 읽기
# -in : path = '/Volumes/데이터/project/AgenticRAG/config.toml'
# -out: config:dict = 설정 + "_root"(설정 폴더) + "_hash"(설정 지문 12자)
#----------------------------------------------------------------------
def load_config(path:str)->dict:
    assert os.path.isfile(path), f'config not found:{path}'
    root = os.path.dirname(os.path.abspath(path))

    # 1) 기본 설정 + 이 컴퓨터 설정 겹치기
    with open(path, "rb") as f:
        config = tomllib.load(f)
    local_path = os.path.join(root, LOCAL_CONFIG_NAME)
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
    return config
