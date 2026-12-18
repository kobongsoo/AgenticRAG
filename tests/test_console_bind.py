#----------------------------------------------------------------------
# AR-006 운영 콘솔 시작 확인 시험 — 설정 정리 · 열 주소 거부/경고 (FR-005)
# - 확인 : 1) [console] 없음 → 기본값, CLI --host · --port 가 설정보다 우선, mongo_uri 비면 [obs].uri
#          2) 127.0.0.1 · localhost 는 허용, 0.0.0.0 은 allow_remote=false 면 거부(종료 코드 2), true 면 경고 후 허용
#          3) CLI 인자 'console --host --port' 파싱
# - fastapi · MongoDB 가 없어도 돈다 (거부는 선택 설치를 가져오기 전에 하므로)
# - 실행 : cd AgenticRAG && .venv/bin/python -m pytest tests/test_console_bind.py -q
#----------------------------------------------------------------------
from arag_app.cli import build_arg_parser
from arag_app.console import check_bind_host, console_settings, run_console

#----------------------------------------------------------------------
# 시험용 최소 설정 (load_config 결과 모양)
#----------------------------------------------------------------------
BASE_CONFIG = {
    "mongo": {"uri": "mongodb://mongo-index:27017"},
    "obs": {"uri": "mongodb://mongo-obs:27017", "db": "agentic_rag_obs"},
}


#==============================================================
# 1) 설정 정리
#==============================================================
def test_settings_defaults_without_console_section():
    settings = console_settings(config=BASE_CONFIG)
    assert settings["host"] == "127.0.0.1"
    assert settings["port"] == 8090
    assert settings["page_size"] == 50
    assert settings["allow_remote"] is False
    assert settings["mongo_uri"] == "mongodb://mongo-obs:27017"      # [obs].uri
    assert settings["obs_db"] == "agentic_rag_obs"


def test_settings_cli_overrides_and_console_uri():
    config = dict(BASE_CONFIG)
    config["console"] = {"host": "127.0.0.1", "port": 9000, "mongo_uri": "mongodb://readonly@mongo-obs:27017"}
    settings = console_settings(config=config, cli_host="localhost", cli_port=8191)
    assert settings["host"] == "localhost"                           # CLI 가 우선
    assert settings["port"] == 8191
    assert settings["mongo_uri"] == "mongodb://readonly@mongo-obs:27017"   # 읽기 전용 사용자 URI 가 우선


#==============================================================
# 2) 열 주소
#==============================================================
def test_local_hosts_allowed():
    for host in ["127.0.0.1", "localhost", "::1"]:
        allowed, message = check_bind_host(host=host, allow_remote=False)
        assert allowed is True and message == ""


def test_remote_refused_without_allow():
    allowed, message = check_bind_host(host="0.0.0.0", allow_remote=False)
    assert allowed is False
    assert "allow_remote" in message


def test_remote_warned_with_allow():
    allowed, message = check_bind_host(host="0.0.0.0", allow_remote=True)
    assert allowed is True
    assert "경고" in message


def test_run_console_refuses_remote(capsys):
    exit_code = run_console(config=BASE_CONFIG, cli_host="0.0.0.0", cli_port=8090, serve=False)
    assert exit_code == 2
    assert "콘솔 시작 거부" in capsys.readouterr().err


#==============================================================
# 3) CLI 인자
#==============================================================
def test_cli_console_args():
    args = build_arg_parser().parse_args(["console", "--host", "127.0.0.1", "--port", "8191"])
    assert args.command == "console"
    assert args.host == "127.0.0.1"
    assert args.port == 8191

    default_args = build_arg_parser().parse_args(["console"])
    assert default_args.host is None and default_args.port is None     # 없으면 [console] 설정값
