#----------------------------------------------------------------------
# J_FOLLOW 가 이어진 질문 · 새 주제를 가르는지 — 입력 모양별 비교
# - 양성 : v2 의 history 문항 25개 (진짜 후속)
# - 음성 : 같은 질문에 다른 문서 문항의 앞 턴을 붙임 (주제 바뀜) 25개 + 사용자 사례
# - 실행 : cd AgenticRAG && .venv/bin/python <이 파일>
#----------------------------------------------------------------------
import asyncio
import json
import random

from arag_app.config import load_config
from arag_app.pipeline import Pipeline
from arag_query.block import J_FOLLOW_QUESTION

QUESTION_VARIANTS = {
    "q_only": J_FOLLOW_QUESTION,
    "q_only_v2": "이 질문은 앞 대화의 주제(같은 제도·대상)에 대해 이어서 묻는 질문인가?",
}


def state_questions(previous:list, question:str)->str:
    lines = [f'사용자: {turn["q"]}' for turn in previous]
    return "최근 대화:\n" + "\n".join(lines) + f'\n\n질문: {question}'


def state_with_answers(previous:list, question:str)->str:
    lines:list = []
    for turn in previous:
        lines.append(f'사용자: {turn["q"]}')
        lines.append(f'도우미: {turn["a"][:200]}')
    return "최근 대화:\n" + "\n".join(lines) + f'\n\n질문: {question}'


def auc(positive:list, negative:list)->float:
    wins = 0.0
    for p in positive:
        for n in negative:
            if p > n:
                wins += 1
            elif p == n:
                wins += 0.5
    return wins / (len(positive) * len(negative))


async def main():
    config = load_config("config/config.toml")
    pipeline = Pipeline.from_config(config)
    decider = pipeline.query.decider
    rows = [json.loads(line) for line in open("dataset/eval/evalset_v2.jsonl")]
    follow_rows = [row for row in rows if row.get("history")]
    single_rows = [row for row in rows if not row.get("history") and row.get("answerable", True)]
    random.seed(0)

    cases:list = []      # (label, previous, question)
    for row in follow_rows:
        cases.append((1, row["history"], row["question"]))
        # 다른 문서의 단일 문항 하나를 앞 턴으로 (주제 바뀜)
        candidates = [other for other in single_rows if set(other["doc_ids"]).isdisjoint(row["doc_ids"])]
        other = random.choice(candidates)
        cases.append((0, [{"q": other["question"], "a": other["reference"]}], row["question"]))
    # 사용자 사례
    tuition = [{"q": "혹시 대학생 입학시 지원금이 있나?", "a": "제공된 문서에서 대학생 입학 시 지원금에 해당하는 내용은 찾을 수 없습니다. 학자금 지원 제도는 고등학교에 재학 중인 자녀의 학자금을 대상으로 합니다."}]
    cases.append((1, tuition, "유치원은 지원하나?"))
    cases.append((0, tuition + [{"q": "유치원은 지원하나?", "a": "제공된 문서에서 해당 내용을 찾을 수 없습니다."}],
                  "할아버지 돌아가시면 유급휴가는 며칠"))

    try:
        for state_name, make_state in [("questions", state_questions), ("answers", state_with_answers)]:
            for question_name, judge_question in QUESTION_VARIANTS.items():
                items = [(make_state(previous[-2:], question), judge_question) for _, previous, question in cases]
                decisions = await decider.yesno_many(items)
                probs = [decision.p_true for decision in decisions]
                positive = [p for (label, _, _), p in zip(cases, probs) if label == 1]
                negative = [p for (label, _, _), p in zip(cases, probs) if label == 0]
                hits_02 = sum(1 for p in positive if p >= 0.2)
                false_02 = sum(1 for p in negative if p >= 0.2)
                print(f'{state_name:9s} {question_name:9s} AUC={auc(positive, negative):.3f} '
                      f'후속 잡음(≥0.2) {hits_02}/{len(positive)} 오탐 {false_02}/{len(negative)} '
                      f'사용자사례 유치원={probs[-2]:.2f} 할아버지={probs[-1]:.2f}')
                # 최적 문턱
                best = None
                for threshold in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]:
                    tp = sum(1 for p in positive if p >= threshold)
                    fp = sum(1 for p in negative if p >= threshold)
                    score = tp - fp
                    if best is None or score > best[0]:
                        best = (score, threshold, tp, fp)
                print(f'          최적 문턱 {best[1]} → 후속 {best[2]}/{len(positive)} 오탐 {best[3]}/{len(negative)}')
    finally:
        await pipeline.aclose()


asyncio.run(main())
