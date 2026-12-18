#----------------------------------------------------------------------
# 운영 콘솔 1단계 (AR-006) — obs 실행 기록 읽기 화면
# - 설치 : uv pip install -e "packages/arag_app[console]"   (fastapi · uvicorn 선택 설치)
# - 실행 : python -m arag_app console [--host 127.0.0.1] [--port 8090]  → 브라우저 http://127.0.0.1:8090/
# - 이 파일은 fastapi 없이도 import 된다 => 설정 읽기 · 바인딩 주소 확인만 둠 (CLI 가 설치 전에도 거부 · 안내를 할 수 있게)
#   서버(라우트)는 server.py, 화면은 static/index.html · console.js
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.console import console_settings, check_bind_host
# settings = console_settings(config=config, cli_host=None, cli_port=None)
# allowed, message = check_bind_host(host=settings["host"], allow_remote=settings["allow_remote"])
#--------------------------------------------------------------------------------

__all__ = ["console_settings", "check_bind_host", "run_console", "LOCAL_HOSTS", "DEFAULT_CONSOLE"]   # 내보낼 이름

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# 이 컴퓨터 안에서만 열리는 주소 (인증이 없으므로 기본은 여기만, FR-005)
LOCAL_HOSTS = ["127.0.0.1", "localhost", "::1"]

# [console] 절이 없는 설정 파일(config.okf3.toml 등)을 쓸 때의 기본값 — config.toml [console] 과 같게
DEFAULT_CONSOLE = {
    "host": "127.0.0.1",        # 열 주소
    "port": 8090,               # 열 포트
    "page_size": 50,            # 목록 한 쪽 줄 수 기본값
    "allow_remote": False,      # 바깥 주소 허용 여부
    "mongo_uri": "",            # 비면 [obs].uri → [mongo].uri
    "stage_days": 7,            # 단계 지표 기본 기간(일)
}


#----------------------------------------------------------------------
# 콘솔 설정 정리 => [console] + 기본값 + 명령줄 값(우선) + 읽을 obs DB 주소 · 이름
# -in : config = load_config 결과
# -option : cli_host = '--host' 값 (None 이면 설정값), cli_port = '--port' 값 (None 이면 설정값)
# -out: settings:dict = {"host","port","page_size","allow_remote","stage_days","mongo_uri"(실제 쓸 주소),"obs_db"}
#----------------------------------------------------------------------
def console_settings(config:dict, cli_host:str|None=None, cli_port:int|None=None)->dict:
    assert config, f'config is empty'

    # 1) 기본값 위에 [console] 겹치기
    settings = dict(DEFAULT_CONSOLE)
    console_section = config.get("console") or {}
    for key, value in console_section.items():
        settings[key] = value

    # 2) 명령줄 값이 있으면 그것이 우선
    if cli_host is not None and cli_host != "":
        settings["host"] = cli_host
    if cli_port is not None:
        settings["port"] = int(cli_port)

    # 3) 읽을 MongoDB 주소 — [console].mongo_uri > [obs].uri (load_config 가 비면 [mongo].uri 로 채워 둠)
    obs_section = config.get("obs") or {}
    mongo_uri = settings.get("mongo_uri") or ""
    if mongo_uri == "":
        mongo_uri = obs_section.get("uri") or ""
    if mongo_uri == "":
        mongo_uri = (config.get("mongo") or {}).get("uri", "")
    settings["mongo_uri"] = mongo_uri
    settings["obs_db"] = obs_section.get("db") or "agentic_rag_obs"

    # 4) 값 바로잡기
    settings["allow_remote"] = bool(settings["allow_remote"])
    settings["page_size"] = int(settings["page_size"])
    settings["stage_days"] = int(settings["stage_days"])
    return settings


#----------------------------------------------------------------------
# 열 주소가 허용되는지 (FR-005)
#   => 127.0.0.1 · localhost · ::1 은 늘 허용
#   => 그 밖(0.0.0.0 · 사내 IP)은 allow_remote = true 일 때만, 그때도 경고 문구를 돌려줌
# -in : host = '0.0.0.0', allow_remote = False
# -out: (allowed:bool, message:str) = 허용 여부, 거부 이유 또는 경고 문구 ('' 이면 할 말 없음)
#----------------------------------------------------------------------
def check_bind_host(host:str, allow_remote:bool)->tuple:
    assert host, f'host is empty'

    #-------------------------------------------------------------------
    if host in LOCAL_HOSTS:                 # 이 컴퓨터만 — 그대로 허용
        return True, ""
    #-------------------------------------------------------------------
    if not allow_remote:                    # 바깥 주소인데 설정이 막혀 있음 → 거부
        message = (f'[error]콘솔 시작 거부: {host} 는 다른 컴퓨터에서도 접속되는 주소입니다. '
                   f'콘솔에는 인증이 없어 기본은 127.0.0.1 만 허용합니다. '
                   f'꼭 열어야 하면 설정 [console].allow_remote = true 로 바꾸세요 (고객 PC · 외부망 공개 금지).')
        return False, message
    #-------------------------------------------------------------------
    message = (f'[경고]콘솔을 {host} 로 엽니다 (allow_remote = true). 인증이 없어 이 주소에 닿는 누구나 '
               f'질문 · 답 · 근거 기록을 볼 수 있습니다. 시연이 끝나면 바로 끄세요.')
    return True, message


#----------------------------------------------------------------------
# console 명령 본체 => 주소 확인 → 선택 설치 확인 → 서버 띄우기 (Ctrl+C 로 끝)
# -in : config = load_config 결과
# -option : cli_host = '--host' 값, cli_port = '--port' 값 (None 이면 [console] 설정값)
# -option : serve = False 면 확인만 하고 서버는 안 띄움 (시험용, default=True)
# -out: exit_code:int = 0=정상 종료, 1=선택 설치 없음, 2=바깥 주소 거부
#----------------------------------------------------------------------
def run_console(config:dict, cli_host:str|None=None, cli_port:int|None=None, serve:bool=True)->int:
    import sys

    # 1) 설정 정리 · 열 주소 확인 (FR-005) — fastapi 를 가져오기 전에 해서 설치 전에도 거부가 됨
    settings = console_settings(config=config, cli_host=cli_host, cli_port=cli_port)
    allowed, message = check_bind_host(host=settings["host"], allow_remote=settings["allow_remote"])
    if not allowed:
        print(message, file=sys.stderr)
        return 2
    if message != "":
        print(message, file=sys.stderr)         # 바깥 주소 경고 (allow_remote = true)

    # 2) 선택 설치 확인 — 없으면 설치 명령 안내
    try:
        import uvicorn                          # pip install uvicorn==0.55.0
        from .server import create_app
    except ImportError as e:
        print(f'[error]콘솔 선택 설치가 없습니다 ({e.name}). 설치 : uv pip install -e "packages/arag_app[console]"',
              file=sys.stderr)
        return 1

    # 3) 서버 띄우기
    app = create_app(settings=settings)
    # flush=True : uvicorn 로그(stderr)보다 먼저 보이게 바로 내보냄 (안 하면 파일로 돌릴 때 순서가 뒤바뀜)
    print('=' * 80, flush=True)
    print(f'*운영 콘솔 : http://{settings["host"]}:{settings["port"]}/  (읽기 전용, Ctrl+C 로 끝)', flush=True)
    print(f'*obs DB    : {settings["obs_db"]}', flush=True)
    print('=' * 80, flush=True)
    if not serve:
        return 0
    uvicorn.run(app, host=settings["host"], port=settings["port"], log_level="info")   # 접속 로그는 stderr
    return 0
