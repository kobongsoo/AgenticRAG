#----------------------------------------------------------------------
# AR-012 2 · 3단계 — verify 에서 conformal 문턱으로 답 문장 거르기 (조립기 pipeline._apply_verify 가 씀)
# - conformal_settings : [verify] · [verify.conformal] 설정 + 보정 적용 여부 → 실제로 적용할지 · 문턱 · 경고
#     => 적용 조건 4가지를 모두 만족할 때만 적용 (하나라도 어긋나면 경고만 남기고 예전처럼 동작)
#        1) [verify].action = "conformal"
#        2) [verify.conformal].basis = "cal" (문턱은 보정 확률 기준만 허용 — spec FR-008)
#        3) [verify.conformal].threshold > 0 (0 이면 아직 문턱을 안 정한 것)
#        4) Jev 보정표가 실제로 적용됨 ([jev.calibration].enabled = true 이고 보정표 모델이 [jev].model 과 같음)
# - filter_answer : 문턱 못 넘은 문장을 답에서 지우고 안내 문구(UNVERIFIED_NOTE)를 붙임 → 빈 답인지도 알려 줌
# - 계산(α별 문턱 · 거래표)은 arag_app/conformal.py (1단계, 평가 쪽)
# - 출처 : specs/AR-012-conformal-selective-answer/spec.md (US2 · US3), plan.md 설정 계약
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from arag_app.conformal_apply import conformal_settings, filter_answer
# settings = conformal_settings(verify_section=config["verify"], calibration_active=True)
# if settings["active"]: VerifyConfig(conformal_threshold=settings["threshold"])
# new_answer, is_empty = filter_answer(answer=answer, sentences=verify_output.sentences)
#--------------------------------------------------------------------------------
from arag_verify.block import split_sentences

__all__ = ["CONFORMAL_ACTION", "UNVERIFIED_NOTE", "conformal_settings", "filter_answer"]

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# 답에서 문장을 지웠을 때 붙이는 안내 — pipeline.UNVERIFIED_NOTE 와 같은 글 (delete 경로와 같은 문구)
#   => pipeline 이 이 파일을 가져다 쓰므로(순환 import 방지) 여기 두고 pipeline 이 이 값을 씀
UNVERIFIED_NOTE = "일부 내용은 문서에서 확인되지 않았습니다."
CONFORMAL_ACTION = "conformal"          # [verify].action 값
ALLOWED_BASIS = "cal"                   # 적용은 보정 확률 기준 문턱만 (원래 확률 기준 문턱은 평가 표에서 참고만)
DEFAULT_ALPHA = 0.10                    # 목표 미지지 비율 기본값 (설정에 없을 때)


#----------------------------------------------------------------------
# conformal 거르기를 실제로 적용할지 정하기 => 시작할 때 한 번 (from_config)
# -in : verify_section = {"action": "conformal", "conformal": {"alpha": 0.1, "threshold": 0.55, "basis": "cal",
#                                                             "refuse_when_empty": False}}
# -in : calibration_active = Jev 보정표가 실제로 적용되는지 (보정 켬 + 보정표 읽기 성공)
# -out: settings:dict = {"active": bool, "alpha": float, "threshold": float|None, "basis": str,
#                        "refuse_when_empty": bool, "warning": str}
#       => active=False 면 threshold=None (Verify 에 문턱을 안 넘김 → 예전과 똑같이 동작)
#       => warning 은 action 이 conformal 인데 적용 못 할 때만 사유 (action 이 다른 값이면 늘 "")
#----------------------------------------------------------------------
def conformal_settings(verify_section:dict, calibration_active:bool)->dict:
    # 1) 설정 읽기 (없는 값은 기본)
    action = str(verify_section.get("action", "mark"))
    conformal_section = dict(verify_section.get("conformal", {}) or {})
    # --override verify.conformal.threshold=0.55 는 cli.parse_overrides 가 {"verify": {"conformal.threshold": 0.55}}
    # 처럼 점 붙은 키로 넘기므로 그것도 [verify.conformal] 값으로 받음 (덮어쓰기가 설정 파일 값보다 우선)
    override_prefix = "conformal."
    for key, value in verify_section.items():
        if key.startswith(override_prefix):
            sub_key = key[len(override_prefix):]                # 'conformal.threshold' → 'threshold'
            conformal_section[sub_key] = value
    alpha = float(conformal_section.get("alpha", DEFAULT_ALPHA))
    threshold = float(conformal_section.get("threshold", 0.0) or 0.0)
    basis = str(conformal_section.get("basis", ALLOWED_BASIS))
    refuse_when_empty = bool(conformal_section.get("refuse_when_empty", False))

    settings:dict = {"active": False, "alpha": alpha, "threshold": None, "basis": basis,
                     "refuse_when_empty": refuse_when_empty, "warning": ""}

    # 2) action 이 conformal 이 아니면 아무것도 안 함 (기본 — 경고도 없음)
    if action != CONFORMAL_ACTION:
        return settings

    # 3) 적용 조건 검사 — 어긋나면 경고만 남기고 끔
    if basis != ALLOWED_BASIS:
        settings["warning"] = f'[verify.conformal].basis 는 "{ALLOWED_BASIS}" 만 적용함:{basis}'
        return settings
    if threshold <= 0.0:
        settings["warning"] = "[verify.conformal].threshold 가 0 — eval jev-calib --conformal 로 문턱을 정한 뒤 넣어야 함"
        return settings
    if not calibration_active:
        # => 보정 확률 기준 문턱을 원래 확률에 쓰면 보장이 깨짐 (spec US2-3 · FR-008)
        settings["warning"] = "Jev 보정이 적용되지 않음([jev.calibration] 끔 또는 보정표 모델 불일치) — conformal 거르기 안 함"
        return settings

    # 4) 모두 만족 → 적용
    settings["active"] = True
    settings["threshold"] = threshold
    return settings


#----------------------------------------------------------------------
# 문턱 못 넘은 문장을 답에서 지우기 => (고친 답, 빈 답인지)
#   => 기존 delete 경로와 같은 방식: 문장 글을 answer 에서 replace 로 지우고 끝에 UNVERIFIED_NOTE
#   => 빈 답 = 지운 뒤 남은 글에 문장(split_sentences 기준 5자 이상 조각)이 하나도 없음
#      (max_sentences 를 넘어 검사 안 한 문장이 남아 있으면 빈 답 아님)
# -in : answer = '경조휴가는 5일입니다 [E1]. 회사가 축하금을 줍니다 [E1].'
# -in : sentences = Verify 결과 문장 목록 [{"text": …, "conformal_ok": True/False, …}]
# -out: new_answer:str = 지운 문장이 없으면 answer 그대로, 있으면 '남은 글\n' + UNVERIFIED_NOTE
# -out: is_empty:bool = 지운 뒤 남은 문장이 없는지
#----------------------------------------------------------------------
def filter_answer(answer:str, sentences:list)->tuple:
    # 1) 지울 문장 모으기
    removed_texts:list = []
    for sentence_row in sentences:
        if sentence_row.get("conformal_ok", True) is False:
            removed_texts.append(sentence_row["text"])

    # 2) 지울 게 없으면 답 그대로 (안내 문구도 안 붙임)
    if len(removed_texts) == 0:
        return answer, False

    # 3) 답에서 지우기
    remaining_answer = answer
    for sentence_text in removed_texts:
        remaining_answer = remaining_answer.replace(sentence_text, "").strip()

    # 4) 남은 문장이 있는지
    remaining_sentences = split_sentences(remaining_answer)
    is_empty = len(remaining_sentences) == 0

    # 5) 안내 문구 붙이기 — 빈 답이면 남은 조각(인용 번호 등)은 버리고 안내만
    if is_empty:
        new_answer = UNVERIFIED_NOTE
    else:
        new_answer = (remaining_answer + "\n" + UNVERIFIED_NOTE).strip()
    return new_answer, is_empty
