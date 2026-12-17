#----------------------------------------------------------------------
# AR-008 Jev 판정 id ↔ 질문 문구 표, 보정표 설정 읽기
# - 판정 id(J2 · J6 · J7 · J9 …)마다 지금 설정에서 실제로 쓰는 질문 글을 모은다
#   => Jev 클라이언트가 질문 글로 판정을 알아내 보정표를 적용하고(jev.py), 보정표 맞춤 때 질문 지문을 남긴다(calibrate.py)
# - J2 문구는 설정([analyze].j2_question)으로 바뀌므로 설정에서 읽는다 — 나머지는 블록 상수
# - 실행 : 직접 실행하지 않음 (pipeline.py · calibrate.py 가 가져다 씀)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.jev_judges import judge_questions, calibration_settings
# questions = judge_questions(config)        # {"J2": "이 문서 조각이 …?", "J9": "이 문장은 …?", …}
# enabled, file_path = calibration_settings(config)
#--------------------------------------------------------------------------------
import os

from arag_aggregate.block import J5_QUESTION
from arag_analyze.block import J2_QUESTION, J3_QUESTION
from arag_query.block import J0_QUESTION, J_FOLLOW_QUESTION, J_META_QUESTION, J_SELF_QUESTION
from arag_reason.block import J6_QUESTION, J6C_QUESTION, J7_QUESTION
from arag_verify.block import J9_QUESTION
from arag_verify.block import J9C_QUESTION        # [bong][2026-12-17] AR-011 모순 판정

__all__ = ["judge_questions", "calibration_settings", "J4_QUESTION_TEXT"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# J4 는 pipeline.py 상수인데 pipeline 이 이 파일을 가져다 쓰므로(순환 import 방지) 글을 그대로 둔다
#   => pipeline.J4_QUESTION 과 같아야 함 (tests/test_calibrate.py 가 확인)
J4_QUESTION_TEXT = "남은 근거를 그대로 주면 짧게 정확히 답할 수 있는가?"


#----------------------------------------------------------------------
# 판정 id → 지금 설정에서 쓰는 질문 글
# -in : config = load_config 결과 (없는 절은 블록 기본 문구)
# -out: questions:dict = {"J0": …, "J2": …, "J3": …, "J4": …, "J5": …, "J6": …, "J6C": …, "J7": …, "J9": …,
#                         "J9C": …, "J_SELF": …, "J_META": …, "J_FOLLOW": …}   ([bong][2026-12-17] AR-011 J9C)
#----------------------------------------------------------------------
def judge_questions(config:dict)->dict:
    # J2 문구는 설정에서 (5단계 보정으로 바뀐 문구 — 바뀌면 지문이 달라져 보정표가 자동으로 꺼짐)
    analyze_config = config.get("analyze", {})
    j2_question = analyze_config.get("j2_question", J2_QUESTION)

    questions:dict = {
        "J0": J0_QUESTION,              # 잡담인가 (QueryAnalyze)
        "J_SELF": J_SELF_QUESTION,      # 도우미 자신에 대한 질문인가
        "J_META": J_META_QUESTION,      # 챗봇 · 인사 · 잡담에 관한 것인가
        "J_FOLLOW": J_FOLLOW_QUESTION,  # 앞 대화를 잇는 질문인가
        "J2": j2_question,              # 청크가 질문과 관련 있나 (Analyze)
        "J3": J3_QUESTION,              # 같은 대상을 다루나 (Analyze)
        "J4": J4_QUESTION_TEXT,         # 짧게 답할 수 있나 (경로 선택)
        "J5": J5_QUESTION,              # 두 근거가 상충하나 (Aggregate)
        "J6": J6_QUESTION,              # 근거가 충분한가 (Reason)
        "J6C": J6C_QUESTION,            # 근거가 주장을 뒷받침하나 (Reason 클레임, AR-001)
        "J7": J7_QUESTION,              # 항목이 근거에서 확인되나 (Reason)
        "J9": J9_QUESTION,              # 답 문장이 근거로 뒷받침되나 (Verify)
        "J9C": J9C_QUESTION,            # [bong][2026-12-17] AR-011 걸린 답 문장이 근거와 모순되나 (Verify polarity)
    }
    return questions


#----------------------------------------------------------------------
# [jev.calibration] 설정 읽기 => 절이 없으면 끔 (코드 기본값만으로 예전과 같게 동작)
# -in : config
# -out: enabled:bool = 보정 적용 여부 (default=False)
# -out: file_path:str = 보정표 경로 (상대경로면 프로젝트 폴더 기준, 없으면 '')
#----------------------------------------------------------------------
def calibration_settings(config:dict):
    calibration_config = config.get("jev", {}).get("calibration", {})
    enabled = bool(calibration_config.get("enabled", False))
    file_path = str(calibration_config.get("file", "") or "")

    # 상대경로 → 프로젝트 폴더 기준
    if file_path and not os.path.isabs(file_path):
        project_root = config.get("_root", os.getcwd())
        file_path = os.path.join(project_root, file_path)
    return enabled, file_path
