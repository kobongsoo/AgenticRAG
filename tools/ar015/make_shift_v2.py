#----------------------------------------------------------------------
# AR-015 US3 — 사례 모양 멀티턴 평가셋 후보 60개 만들기 (T004, LLM 호출 없음)
# - 실행 : cd AgenticRAG && .venv/bin/python tools/ar015/make_shift_v2.py [--out 경로] [--seed 20261218] [--count 60]
# - 모양 : 앞 대화 = 어떤 문서 주변의 "답 없는 질문" 1~2턴 (답은 거절 글)
#          이번 질문 = 다른 문서의 답 있는 질문 (v2 문항 또는 아래 일상어 문항) — 일상어 문항 1/3 이상
#          + 문서에 없는 질문 몇 개 (누출 확인, SC-004)
# - 사용자 사례 : "혹시 대학생 입학시 지원금이 있나?" → "유치원은 지원하나?" → "할아버지 돌아가시면 유급휴가는 며칠" (3턴째 거절)
# - 재료 (v2 후속 25문항은 제 앞 대화가 있어야 하므로 이번 질문에서 뺌)
#   앞 대화 : dataset/eval/evalset_ct_neg_v1.jsonl (같은 문서 주변 답 없는 20문항, near_doc_paths) + 사례의 학자금 2턴
#   이번 질문 : dataset/eval/evalset_v2.jsonl 답 있는 90문항 + 경조사지원규정 표(D01#000)로 쓴 일상어 18문항
# - 다음 단계(T006, GPU 필요) : 후보를 지금 판으로 돌려 거절 문항을 우선 30개를 골라 dataset/eval/evalset_shift_v2.jsonl 로 둔다
#     .venv/bin/python -m arag_app eval run --set shift2 --mode auto --name ar015_cand_shift2   (evalset_shift2 를 후보 파일로 잠시 바꿔서)
#----------------------------------------------------------------------
import argparse
import json
import os
import random
import sys

# [bong][2026-12-18] 일상어 칸(colloquial_terms)을 사전으로 채우려고 — 검색에 쓰는 사전과 같은 파일
from arag_app.term_map import find_terms, load_term_map

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # AgenticRAG 폴더
V2_PATH = "dataset/eval/evalset_v2.jsonl"                    # 답 있는 v2 문항 (이번 질문 재료)
NEG_PATH = "dataset/eval/evalset_ct_neg_v1.jsonl"            # 같은 문서 주변 답 없는 질문 (앞 대화 재료)
TERM_MAP_PATH = "config/term_map.yaml"                       # 일상어 사전
DEFAULT_OUT = "dataset/eval/evalset_shift_v2_cand.jsonl"     # 후보 60개 (고른 30개는 evalset_shift_v2.jsonl)
DEFAULT_SEED = 20261218                                      # 시드 고정 — 다시 돌려도 같은 후보
DEFAULT_COUNT = 60                                           # 후보 수
UNANSWERABLE_COUNT = 6                                       # 이번 질문이 문서에 없는 문항 수 (누출 확인)
COLLOQUIAL_MIN_RATIO = 1 / 3                                 # 일상어 문항 최소 비율 (spec US3-2)
# 앞 대화 답 — arag_generate.REFUSAL_TEXT 와 같은 글 (사례에서 앞 2턴은 모두 거절이었음)
REFUSAL_TEXT = "제공된 문서에서 해당 내용을 찾을 수 없습니다."

# 경조사지원규정 (D01) — 표의 정답 근거
D01_DOC_ID = "D01"
D01_CHUNK_ID = "D01#000"
D01_DOC_PATH = "회사문서/03.경조사지원규정_12.01.01.doc"

#----------------------------------------------------------------------
# 일상어 문항 — 경조사지원규정 '2. 경조사 지원기준' 표에서 정답을 옮김 (질문 · 정답 · 표 줄)
#   => 표에는 '조부모/외조부모' · '배우자 부모' · '형제자매' 같은 규정 용어만 있고, 질문은 일상어로 묻는다
#----------------------------------------------------------------------
COLLOQUIAL_ITEMS = [
    ("할아버지 돌아가시면 유급휴가는 며칠이야?", "조부모/외조부모 사망 시 경조휴가는 3일입니다.",
     "| 조 사 | 조부모/외조부모 사망 | 3 |  |  |"),
    ("할머니 상 당하면 회사에서 휴가 며칠 줘?", "조부모 사망 시 경조휴가는 3일입니다.",
     "| 조 사 | 조부모/외조부모 사망 | 3 |  |  |"),
    ("외할아버지가 돌아가셨는데 경조휴가 며칠 쓸 수 있어?", "외조부모 사망 시 경조휴가는 3일입니다.",
     "| 조 사 | 조부모/외조부모 사망 | 3 |  |  |"),
    ("외할머니 장례 때문에 쉬어야 하는데 휴가 며칠 나와?", "외조부모 사망 시 경조휴가는 3일입니다.",
     "| 조 사 | 조부모/외조부모 사망 | 3 |  |  |"),
    ("와이프가 애 낳으면 휴가 며칠 주고 돈은 얼마 나와?", "자녀 출산(배우자) 시 경조휴가 10일과 경조금 10만원이 지급됩니다.",
     "| 경 사 | 자녀 출산(배우자) | 10 | 100,000 |  |"),
    ("집사람 출산하면 휴가 며칠이야?", "배우자가 자녀를 출산하면 경조휴가 10일(경조금 10만원)입니다.",
     "| 경 사 | 자녀 출산(배우자) | 10 | 100,000 |  |"),
    ("장인어른 돌아가시면 휴가랑 조의금 얼마야?", "배우자 부모 사망 시 경조휴가 5일과 경조금 30만원, 조화가 지급됩니다.",
     "| 조 사 | 배우자 부모 사망 | 5 | 300,000 | 조화 지급 |"),
    ("시어머니 돌아가시면 회사에서 며칠 쉬게 해 줘?", "배우자 부모 사망 시 경조휴가는 5일입니다(경조금 30만원, 조화 지급).",
     "| 조 사 | 배우자 부모 사망 | 5 | 300,000 | 조화 지급 |"),
    ("장모님 회갑이면 회사에서 얼마 나와?", "배우자 부모 회갑은 경조휴가 1일과 경조금 20만원입니다.",
     "| 경 사 | 배우자 부모회갑 | 1 | 200,000 |  |"),
    ("시아버지 칠순 잔치 있는데 경조금 얼마 받아?", "배우자 부모 고희(칠순)는 경조금 30만원과 경조휴가 1일입니다.",
     "| 경 사 | 배우자부모고희 | 1 | 300,000 |  |"),
    ("우리 애 결혼하면 휴가 며칠 주고 축하금 얼마야?", "자녀 결혼 시 경조휴가 1일과 경조금 30만원, 화환이 지급됩니다.",
     "| 경 사 | 자녀 결혼 | 1 | 300,000 | 화환 지급 |"),
    ("딸 결혼식 있는데 휴가 며칠이야?", "자녀 결혼 시 경조휴가는 1일입니다(경조금 30만원, 화환 지급).",
     "| 경 사 | 자녀 결혼 | 1 | 300,000 | 화환 지급 |"),
    ("아들 결혼하면 회사에서 화환 보내 줘?", "네. 자녀 결혼 시 화환이 지급되며, 경조휴가 1일과 경조금 30만원도 있습니다.",
     "| 경 사 | 자녀 결혼 | 1 | 300,000 | 화환 지급 |"),
    ("누나 결혼식 때 휴가 며칠 줘?", "형제자매 결혼 시 경조휴가 1일과 경조금 10만원입니다(1회 분할 사용 가능).",
     "| 경 사 | 형제자매결혼 | 1 | 100,000 | 1회 분할 사용 가능 |"),
    ("동생 결혼하면 경조금 얼마 나와?", "형제자매 결혼 시 경조금 10만원과 경조휴가 1일입니다.",
     "| 경 사 | 형제자매결혼 | 1 | 100,000 | 1회 분할 사용 가능 |"),
    ("언니 결혼식이면 휴가 며칠 받아?", "형제자매 결혼 시 경조휴가는 1일입니다(경조금 10만원).",
     "| 경 사 | 형제자매결혼 | 1 | 100,000 | 1회 분할 사용 가능 |"),
    ("남편이 돌아가시면 휴가랑 조의금은 어떻게 돼?", "배우자 사망 시 경조휴가 5일과 경조금 100만원, 조화가 지급됩니다.",
     "| 조 사 | 배우자 사망 | 5 | 1,000,000 | 조화 지급 |"),
    ("형 돌아가시면 휴가 며칠이야?", "형제자매 사망 시 경조휴가 3일과 경조금 20만원, 조화가 지급됩니다.",
     "| 조 사 | 형제자매 사망 | 3 | 200,000 | 조화 지급 |"),
]

#----------------------------------------------------------------------
# 사용자 사례의 앞 2턴 — 학자금 · 입학축하금 문서 주변 (실제 chat 에서 둘 다 거절)
#----------------------------------------------------------------------
CASE_HISTORY = {
    "doc_path": "회사문서/28.학자금 지원 제도_20.01.01.docx",
    "questions": ["혹시 대학생 입학시 지원금이 있나?", "유치원은 지원하나?"],
}


#----------------------------------------------------------------------
# jsonl 읽기
# -in : path = 'dataset/eval/evalset_v2.jsonl' (상대경로면 AgenticRAG 기준)
# -out: rows:list
#----------------------------------------------------------------------
def read_jsonl(path:str)->list:
    assert path, f'path is empty'
    full_path = path
    if not os.path.isabs(full_path):
        full_path = os.path.join(ROOT, full_path)
    rows:list = []
    with open(full_path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line != "":
                rows.append(json.loads(line))
    return rows


#----------------------------------------------------------------------
# 앞 대화 재료 묶기 => 문서마다 답 없는 질문 목록 (사례 2턴 묶음이 맨 앞)
# -in : neg_rows = evalset_ct_neg_v1 문항들 (near_doc_paths 있음)
# -out: groups:list = [{"doc_path": '…', "questions": ['…', '…']}]
#----------------------------------------------------------------------
def make_history_groups(neg_rows:list)->list:
    questions_by_doc:dict = {}
    for row in neg_rows:
        near_paths = row.get("near_doc_paths") or []
        if len(near_paths) == 0:
            continue                                  # 주변 문서가 없는 문항은 '같은 문서 주변' 모양이 아님
        doc_path = near_paths[0]
        if doc_path not in questions_by_doc:
            questions_by_doc[doc_path] = []
        questions_by_doc[doc_path].append(row["question"])

    groups:list = [dict(CASE_HISTORY)]                # 사례 묶음
    for doc_path in sorted(questions_by_doc.keys()):  # 정렬 — 시드가 같으면 늘 같은 결과
        groups.append({"doc_path": doc_path, "questions": questions_by_doc[doc_path]})
    return groups


#----------------------------------------------------------------------
# 일상어 문항 → 평가셋 문항 모양
# -in : index = 1, question · reference · quote = COLLOQUIAL_ITEMS 한 줄
# -out: item:dict (v2 문항과 같은 칸)
#----------------------------------------------------------------------
def make_colloquial_item(index:int, question:str, reference:str, quote:str)->dict:
    item = {
        "id": f'H{index:02d}',
        "type": "single",
        "colloquial": True,
        "history": [],
        "question": question,
        "reference": reference,
        "evidence": [{"chunk_id": D01_CHUNK_ID, "quote": quote, "doc_id": D01_DOC_ID, "doc_path": D01_DOC_PATH}],
        "answerable": True,
        "doc_ids": [D01_DOC_ID],
        "doc_paths": [D01_DOC_PATH],
    }
    return item


#----------------------------------------------------------------------
# 이번 질문과 다른 문서의 앞 대화 고르기 => 1턴 또는 2턴 (거절 답)
# -in : target = 이번 질문 문항, groups = 앞 대화 재료, rng = random.Random
# -in : want_turns = 1 | 2 (묶음 질문이 1개뿐이면 1턴)
# -out: history:list, near_doc:str
#----------------------------------------------------------------------
def pick_history(target:dict, groups:list, rng:random.Random, want_turns:int)->tuple:
    target_paths = set(target.get("doc_paths") or [])

    # 1) 이번 질문 문서와 다른 문서 묶음만 후보
    candidate_groups:list = []
    for group in groups:
        if group["doc_path"] not in target_paths:
            candidate_groups.append(group)
    assert len(candidate_groups) > 0, f'candidate_groups is empty'

    # 2) 하나 고르고 앞에서부터 want_turns 개 (묶음 안 순서 = 사례처럼 '첫 질문 → 생략 후속')
    group = rng.choice(candidate_groups)
    turn_count = min(want_turns, len(group["questions"]))
    history:list = []
    for question in group["questions"][:turn_count]:
        history.append({"q": question, "a": REFUSAL_TEXT})
    return history, group["doc_path"]


#----------------------------------------------------------------------
# 후보 만들기
# -in : count = 60, seed = 20261218
# -out: items:list = 평가셋 문항들 (shift v1 칸 + source_id · shift_kind · colloquial_terms · history_near_doc)
#----------------------------------------------------------------------
def make_candidates(count:int, seed:int)->list:
    assert count > UNANSWERABLE_COUNT, f'count is wrong'
    rng = random.Random(seed)
    term_map = load_term_map(TERM_MAP_PATH, root=ROOT)

    # 1) 재료 읽기
    v2_rows = read_jsonl(V2_PATH)
    neg_rows = read_jsonl(NEG_PATH)
    groups = make_history_groups(neg_rows=neg_rows)

    # 2) 이번 질문 재료 가르기 — 일상어(사전에 걸림) · 그 밖의 답 있는 v2 · 문서에 없는 v2
    colloquial_targets:list = []
    for index, (question, reference, quote) in enumerate(COLLOQUIAL_ITEMS, start=1):
        colloquial_targets.append(make_colloquial_item(index=index, question=question, reference=reference, quote=quote))
    other_targets:list = []
    unanswerable_targets:list = []
    for row in v2_rows:
        has_own_history = len(row.get("history") or []) > 0
        if has_own_history:
            continue                                  # v2 후속 문항(A003 '그럼 애 낳기 전에…')은 제 앞 대화가 있어야 뜻이 됨 → 뺌
        if not row.get("answerable", True):
            unanswerable_targets.append(row)
            continue
        hits_term_map = len(find_terms(question=row["question"], term_map=term_map)) > 0
        if hits_term_map:
            colloquial_targets.append(row)            # v2 문항 중 사전에 걸리는 것 (A003 '애' · A004 '장인어른' …)
        else:
            other_targets.append(row)

    # 3) 수 맞추기 — 일상어 전부(최소 1/3 확인) + 문서에 없는 몇 개 + 나머지는 다른 v2 문항에서 무작위
    colloquial_min = int(count * COLLOQUIAL_MIN_RATIO + 0.999)
    assert len(colloquial_targets) >= colloquial_min, f'colloquial_targets is too few:{len(colloquial_targets)}'
    rng.shuffle(unanswerable_targets)
    rng.shuffle(other_targets)
    other_count = count - len(colloquial_targets) - UNANSWERABLE_COUNT
    targets:list = colloquial_targets + unanswerable_targets[:UNANSWERABLE_COUNT] + other_targets[:other_count]
    rng.shuffle(targets)

    # 4) 문항마다 앞 대화 붙이기 — 1턴 · 2턴 번갈아
    items:list = []
    for index, target in enumerate(targets, start=1):
        want_turns = 1 + (index % 2)                  # 홀수 번째 2턴, 짝수 번째 1턴
        history, near_doc = pick_history(target=target, groups=groups, rng=rng, want_turns=want_turns)
        item = {
            "id": f'T{index:03d}',
            "type": target.get("type", "single"),
            "colloquial": target.get("colloquial", False),
            "history": history,
            "question": target["question"],
            "reference": target.get("reference", ""),
            "evidence": target.get("evidence", []),
            "answerable": target.get("answerable", True),
            "doc_ids": target.get("doc_ids", []),
            "doc_paths": target.get("doc_paths", []),
            "source_id": target["id"],                                    # v2 id 또는 H01 (일상어 문항)
            "shift_kind": f'refused{len(history)}',                       # 앞 거절 턴 수
            "colloquial_terms": find_terms(question=target["question"], term_map=term_map),
            "history_near_doc": near_doc,                                 # 앞 대화가 맴돈 문서
        }
        items.append(item)
    return items


#----------------------------------------------------------------------
# 시작
#----------------------------------------------------------------------
def main(argv:list)->int:
    parser = argparse.ArgumentParser(description="AR-015 shift2 평가셋 후보 만들기 (LLM 호출 없음)")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f'쓸 파일 (default={DEFAULT_OUT})')
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="무작위 시드")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="후보 수")
    args = parser.parse_args(argv)

    items = make_candidates(count=args.count, seed=args.seed)

    # 파일 쓰기
    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = os.path.join(ROOT, out_path)
    with open(out_path, "w", encoding="utf-8") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 요약
    colloquial_count = 0
    unanswerable_count = 0
    two_turn_count = 0
    for item in items:
        if len(item["colloquial_terms"]) > 0:
            colloquial_count += 1
        if not item["answerable"]:
            unanswerable_count += 1
        if len(item["history"]) == 2:
            two_turn_count += 1
    print(f'*후보:{len(items)} · 일상어(사전에 걸림):{colloquial_count} · 문서에 없음:{unanswerable_count} · 앞 2턴:{two_turn_count}')
    print(f'*파일:{out_path}')
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
