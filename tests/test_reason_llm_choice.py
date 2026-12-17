#----------------------------------------------------------------------
# [reason] llm 설정으로 Reason 단계 모델을 고르는지 시험
# - 실행 : .venv/bin/python -m pytest tests/test_reason_llm_choice.py -q
# - 배경 : 소형 답 모델 SFT 평가(2026-12-13)에서 [llm] 은 답 쓰기만 맡기고,
#          계산 · 비교 따지기(Reason)는 [llm_small] 서버에 남기려고 추가한 설정
# - 서버에 연결하지 않음 — 파이프라인 객체만 만들고 어느 LLM 이 붙었는지 본다
#----------------------------------------------------------------------
from pathlib import Path

from arag_app.config import load_config
from arag_app.pipeline import Pipeline

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.toml"   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김 — 운영 설정 (서버 주소만 읽고 연결은 안 함)


#----------------------------------------------------------------------
# 설정이 없으면 예전처럼 qwen_large ([llm]) 를 쓴다
#----------------------------------------------------------------------
def test_reason_uses_large_by_default():
    config = load_config(str(CONFIG_PATH))
    config.get("reason", {}).pop("llm", None)          # 혹시 운영 설정에 들어 있어도 빼고 기본 동작을 본다
    pipeline = Pipeline.from_config(config)
    assert pipeline.reason.llm.name == "qwen_large", f'reason llm is wrong'


#----------------------------------------------------------------------
# [reason] llm = "small" 이면 qwen_small ([llm_small]) 을 쓴다
#----------------------------------------------------------------------
def test_reason_uses_small_when_set():
    config = load_config(str(CONFIG_PATH))
    pipeline = Pipeline.from_config(config, overrides={"reason": {"llm": "small"}})
    assert pipeline.reason.llm.name == "qwen_small", f'reason llm is wrong'
    assert pipeline.generate.llm.name == "qwen_large", f'generate llm is wrong'   # 답 쓰기는 그대로 [llm]
