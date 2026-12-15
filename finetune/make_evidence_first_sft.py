#----------------------------------------------------------------------
# 소형 RAG SFT 3차 — "근거 먼저 고르고 답하기" 형식 학습 데이터 만들기
# - 하는 일 : 1차 학습 데이터(out-s2b)의 정답 앞에 '근거: E2, E4' 한 줄을 붙이고,
#             시스템 프롬프트(g2) 끝에 그 줄을 먼저 쓰라는 지시 한 줄을 더한다.
#   => 작은 모델이 "어느 근거에서 답할지" 를 먼저 정하고, 다음 줄부터는 그 근거만 옮겨 쓰게 하려고
#   => 거절 샘플은 '근거: 없음' 다음 줄에 거절 문장
#   => 근거 번호는 정답에 실제로 인용된 [E번호]를 처음 나온 순서대로 씀 (답과 어긋나지 않게)
# - 실행 : cd AgenticRAG; python3 finetune/make_evidence_first_sft.py
# - 결과 : finetune/out-s2b-ev/{train,valid,test}.jsonl + meta_*.jsonl (뺀 샘플 빼고 줄 맞춤) + system_prompt.txt
# - 운영 : config 의 [generate] system_prompt 에 system_prompt.txt 글을 넣고, evidence_line = true 로
#          Generate 가 답에서 첫 줄을 떼어 낸다 (arag_generate [bong][2026-12-14])
#----------------------------------------------------------------------
import argparse
import json
import os
import re

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
REFUSAL_TEXT = "제공된 문서에서 해당 내용을 찾을 수 없습니다."           # g2 거절 문장 (arag_generate 와 같음)
CITATION_PATTERN = re.compile(r"\[E(\d+)\]")                          # 답 안의 [E1] 인용
EVIDENCE_LINE_PREFIX = "근거: "                                       # 답 첫 줄 머리
EVIDENCE_NONE = "없음"                                                # 답할 근거가 없을 때
# 시스템 프롬프트에 덧붙이는 지시 (g2 끝에 한 줄)
EVIDENCE_INSTRUCTION = ("- 답의 첫 줄에는 답에 쓸 근거 번호를 '근거: E1, E3' 처럼 먼저 쓰고, 다음 줄부터 답하라. "
                        "답할 근거가 없으면 첫 줄에 '근거: 없음' 이라고 쓰고 다음 줄에 거절 문장을 써라.")
SPLITS = ["train", "valid", "test"]


#----------------------------------------------------------------------
# jsonl 읽기 / 쓰기
#----------------------------------------------------------------------
def read_jsonl(path:str)->list:
    rows:list = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path:str, rows:list):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


#----------------------------------------------------------------------
# 정답에서 근거 줄 만들기
# -in : answer = '자녀가 결혼하면 1일 [E1]. … [E3]'
# -out: line:str = '근거: E1, E3' (거절이면 '근거: 없음'), eids:list = ['E1', 'E3']
#----------------------------------------------------------------------
def make_evidence_line(answer:str):
    # 1) 거절 답이면 '없음'
    if answer.strip() == REFUSAL_TEXT:
        return EVIDENCE_LINE_PREFIX + EVIDENCE_NONE, []

    # 2) 인용 번호를 처음 나온 순서대로 (같은 번호는 한 번만)
    eids:list = []
    for match in CITATION_PATTERN.finditer(answer):
        eid = "E" + match.group(1)
        if eid not in eids:
            eids.append(eid)

    # 3) 인용이 하나도 없는 답은 드묾 — 그대로 '없음' 으로 두지 않고 표시만 해 둠 (호출한 쪽에서 셈)
    if len(eids) == 0:
        return "", []
    return EVIDENCE_LINE_PREFIX + ", ".join(eids), eids


#----------------------------------------------------------------------
# 한 split 바꾸기
# -in : rows = messages 샘플들, metas = meta 줄들
# -out: new_rows:list, kept_metas:list = 남긴 샘플의 meta (줄 순서 같음), stats:dict
#----------------------------------------------------------------------
def convert_split(rows:list, metas:list):
    new_rows:list = []
    kept_metas:list = []
    stats = {"total": 0, "refuse": 0, "no_cite_skipped": 0, "same_as_gold": 0, "answer": 0}
    for index, row in enumerate(rows):
        system_message, user_message, assistant_message = row["messages"]
        answer = assistant_message["content"]
        line, eids = make_evidence_line(answer)

        # 인용 없는 정답은 근거 줄을 만들 수 없어 뺌 (학습 · 검증만, test 는 원래 수를 지킴)
        if line == "":
            stats["no_cite_skipped"] += 1
            continue

        # 통계 — 정답 인용 번호가 meta 의 정답 근거(gold_eids)와 같은지
        stats["total"] += 1
        if eids == []:
            stats["refuse"] += 1
        else:
            stats["answer"] += 1
            gold = sorted(metas[index].get("gold_eids") or [])
            if sorted(eids) == gold:
                stats["same_as_gold"] += 1

        new_system = system_message["content"].rstrip() + "\n" + EVIDENCE_INSTRUCTION
        new_rows.append({"messages": [
            {"role": "system", "content": new_system},
            user_message,
            {"role": "assistant", "content": line + "\n" + answer},
        ]})
        kept_metas.append(metas[index])
    return new_rows, kept_metas, stats


#----------------------------------------------------------------------
# 시작
#----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="근거 먼저 고르기 형식 SFT 데이터 만들기")
    parser.add_argument("--data", default="finetune/out-s2b", help="1차 학습 데이터 폴더")
    parser.add_argument("--out", default="finetune/out-s2b-ev", help="저장 폴더")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    system_prompt = ""
    for split in SPLITS:
        rows = read_jsonl(os.path.join(args.data, f'{split}.jsonl'))
        metas = read_jsonl(os.path.join(args.data, f'meta_{split}.jsonl'))
        assert len(rows) == len(metas), f'{split} rows and metas differ'
        new_rows, kept_metas, stats = convert_split(rows=rows, metas=metas)
        # test 는 meta 와 줄을 맞춰야 해서 하나도 빠지면 안 됨
        if split == "test":
            assert len(new_rows) == len(rows), f'test lost rows'
        write_jsonl(os.path.join(args.out, f'{split}.jsonl'), new_rows)
        write_jsonl(os.path.join(args.out, f'meta_{split}.jsonl'), kept_metas)   # 뺀 샘플을 빼고 줄을 맞춘 meta
        print(f'*{split}: {stats}')
        system_prompt = new_rows[0]["messages"][0]["content"]

    # 운영 config 에 넣을 시스템 프롬프트 글
    with open(os.path.join(args.out, "system_prompt.txt"), "w", encoding="utf-8") as f:
        f.write(system_prompt)
    print(f'*시스템 프롬프트 → {os.path.join(args.out, "system_prompt.txt")}')


if __name__ == "__main__":
    main()
