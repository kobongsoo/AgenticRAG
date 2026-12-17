#----------------------------------------------------------------------
# "근거 먼저 고르기" 답 첫 줄 떼기 시험 (소형 RAG SFT 3차)
# - 실행 : cd AgenticRAG; .venv/bin/python -m pytest -q tests/test_evidence_line.py
# - 무엇 : arag_core.textutil.split_evidence_line, Generate(cfg.evidence_line=True), 설정 연결
#----------------------------------------------------------------------
import asyncio

from arag_core.textutil import split_evidence_line
from arag_generate import REFUSAL_TEXT, Generate, GenerateConfig, GenerateInput

from test_blocks import FakeLLM, make_evidence     # 기존 시험의 가짜 LLM · 근거 만들기 그대로


#----------------------------------------------------------------------
# split_evidence_line — 근거 줄이 있을 때 · '없음' 일 때 · 없을 때
#----------------------------------------------------------------------
def test_split_evidence_line_picks_ids_and_body():
    selected, body = split_evidence_line("근거: E2, E4\n휴가는 5일이다 [E2].")
    assert selected == ["E2", "E4"] and body == "휴가는 5일이다 [E2]."


def test_split_evidence_line_none_means_empty_list():
    selected, body = split_evidence_line("근거: 없음\n" + REFUSAL_TEXT)
    assert selected == [] and body == REFUSAL_TEXT


def test_split_evidence_line_without_line_keeps_text():
    selected, body = split_evidence_line("휴가는 5일이다 [E1].")
    assert selected is None and body == "휴가는 5일이다 [E1]."


#----------------------------------------------------------------------
# Generate — 켜면 첫 줄을 떼고 고른 번호를 남김, 거절도 거절로 셈
#----------------------------------------------------------------------
def test_generate_strips_evidence_line_when_on():
    llm = FakeLLM(["근거: E1\n휴가는 5일이다 [E1]."])
    generator = Generate(llm=llm, cfg=GenerateConfig(evidence_line=True))
    output = asyncio.run(generator.run(GenerateInput(question="q", evidence=[make_evidence("E1")])))
    assert output.answer == "휴가는 5일이다 [E1]."
    assert output.selected_evidence == ["E1"] and not output.refused


def test_generate_evidence_line_refusal_counts_as_refusal():
    llm = FakeLLM(["근거: 없음\n" + REFUSAL_TEXT])
    generator = Generate(llm=llm, cfg=GenerateConfig(evidence_line=True))
    output = asyncio.run(generator.run(GenerateInput(question="q", evidence=[make_evidence("E1")])))
    assert output.answer == REFUSAL_TEXT and output.refused and output.selected_evidence == []


# 끄면(기본) 예전 그대로 — 첫 줄도 답에 남음
def test_generate_keeps_line_when_off():
    llm = FakeLLM(["근거: E1\n휴가는 5일이다 [E1]."])
    output = asyncio.run(Generate(llm=llm).run(GenerateInput(question="q", evidence=[make_evidence("E1")])))
    assert output.answer.startswith("근거: E1") and output.selected_evidence is None


#----------------------------------------------------------------------
# 설정 연결 — [generate] evidence_line = true 가 블록 설정으로 들어가는지
#----------------------------------------------------------------------
def test_pipeline_reads_evidence_line_setting():
    from arag_app.config import load_config
    from arag_app.pipeline import Pipeline
    config = load_config("config/config.toml")   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
    default_pipeline = Pipeline.from_config(config)
    on_pipeline = Pipeline.from_config(config, overrides={"generate": {"evidence_line": True}})
    assert default_pipeline.generate.cfg.evidence_line is False
    assert on_pipeline.generate.cfg.evidence_line is True
