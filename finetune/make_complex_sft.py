#----------------------------------------------------------------------
# 소형 RAG SFT — complex 경로 형식 학습 샘플 만들기
# - 하는 일 : 기존 학습 샘플(out-s2b)의 근거를 그대로 되살려 운영 파이프라인 블록
#             Summarize → Aggregate → Reason (qwen4 · jev) 을 돌리고,
#             Generate 가 실제로 보낼 messages([통합 근거] · [상충] · [추론 결과] · complex 지시 포함)를 가로채 저장한다.
#   => 정답은 Claude 가 이미 쓴 답(같은 근거 번호)을 그대로 쓴다
#   => 시범 평가(2026-12-13)에서 학습본이 처음 보는 complex 형식에서 과하게 거절한 문제를 고치려고
# - 실행 : cd AgenticRAG
#          .venv/bin/python -u finetune/make_complex_sft.py --split train --count 1500 --out finetune/out-s2b-cx
#          .venv/bin/python -u finetune/make_complex_sft.py --split valid --count 90   --out finetune/out-s2b-cx
# - 전제 : 8085 qwen4 ([llm] · [llm_small]) · A30 jev 가 떠 있어야 함 (config.toml 그대로 읽음)
# - 결과 : <out>/<split>_cx.jsonl (messages), <out>/meta_<split>_cx.jsonl
#          이미 만든 qid 는 건너뛰므로 끊겨도 같은 명령으로 이어 할 수 있다
# - 설계 : /Volumes/데이터/project/SFT/report/소형RAG_SFT_시범평가_보고서_20261213.md 7장
#----------------------------------------------------------------------
import argparse
import asyncio
import json
import os
import random
import time
from types import SimpleNamespace

from arag_app.config import load_config
from arag_app.pipeline import Pipeline
from arag_aggregate import AggregateInput
from arag_core.contracts import Evidence
from arag_generate import GenerateInput
from arag_reason import ReasonInput
from arag_summarize import SummarizeInput

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
# 근거 단위 id 앞 글자 → 근거 단위 파일이 있는 작업 폴더
UNIT_DIR_BY_PREFIX = {"S": "finetune/work_s2b_lh", "X": "finetune/work_s2b_x", "T": "finetune/work", "L": "finetune/work_lh"}

# 유형마다 몇 개를 complex 형식으로 바꿀지 (비율 — --count 에 곱함)
# => 운영에서 complex 로 가는 계산 · 비교 · 여러 사실 문항을 다 넣고, 단일 · 목록 · 절차는 일부만
# => 거절은 원래 비율(약 10%)을 맞춤 — 답이 있는 complex 입력을 충분히 넣어 과한 거절을 막는 것이 목적
TYPE_SHARE = {"calc": 0.165, "compare": 0.16, "multi": 0.175, "procedure": 0.13, "list": 0.12, "single": 0.15,
              "refuse": 0.10}
REASON_TYPES = ["calc"]              # 운영 [routing] reason_types 와 같게 — 계산 유형만 Reason 에서 LLM 을 부름
CONCURRENCY = 3                      # 동시에 처리할 샘플 수 (8085 concurrency 2 + jev)


#----------------------------------------------------------------------
# jsonl 읽기
# -in : path = 'finetune/out-s2b/train.jsonl'
# -out: rows:list
#----------------------------------------------------------------------
def read_jsonl(path:str)->list:
    rows:list = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


#----------------------------------------------------------------------
# 근거 단위 모두 읽기 => {unit_id: unit}
#----------------------------------------------------------------------
def load_units()->dict:
    unit_by_id:dict = {}
    for prefix, work_dir in UNIT_DIR_BY_PREFIX.items():
        for unit in read_jsonl(os.path.join(work_dir, "units.jsonl")):
            unit_by_id[unit["unit_id"]] = unit
    print(f'*근거 단위 {len(unit_by_id)}개')
    return unit_by_id


#----------------------------------------------------------------------
# 근거 단위 → 운영 Evidence (rag_sft.unit_to_evidence 와 같음)
#----------------------------------------------------------------------
def unit_to_evidence(eid:str, unit:dict)->Evidence:
    return Evidence(eid=eid, doc_id=unit["doc_id"], doc_title=unit["doc_title"], section_id=unit["section_id"],
                    path=unit["path"], page_from=unit["page_from"], page_to=unit["page_to"],
                    chunk_ids=[f'{unit["doc_id"]}:{no}' for no in unit["chunk_nos"]],
                    text=unit["text"], tokens=unit["tokens"])


#----------------------------------------------------------------------
# 바꿀 샘플 고르기 => 유형별 몫만큼 무작위로 (여러 턴 대화 샘플은 질문 · 이전 대화를 되살리기 어려워 뺌)
# -in : metas = meta_<split>.jsonl 줄들, count = 1500, seed = 20261213
# -out: picked:list = 고른 줄 번호
#----------------------------------------------------------------------
def pick_indexes(metas:list, count:int, seed:int)->list:
    rng = random.Random(seed)

    # 1) 유형별 후보 모으기 (거절은 한 묶음)
    candidates_by_group:dict = {}
    for index, meta in enumerate(metas):
        if meta.get("multi_turn"):
            continue
        group = meta["type"]
        if meta["kind"] != "answer":
            group = "refuse"
        candidates_by_group.setdefault(group, []).append(index)

    # 2) 유형마다 몫만큼 뽑기 (후보가 모자라면 있는 만큼)
    picked:list = []
    for group, share in TYPE_SHARE.items():
        candidates = candidates_by_group.get(group, [])
        rng.shuffle(candidates)
        want = int(round(count * share))
        picked.extend(candidates[:want])
        print(f'\t{group}: 후보 {len(candidates)} → {min(want, len(candidates))}')

    rng.shuffle(picked)
    return picked


#----------------------------------------------------------------------
# 질문 꺼내기 => 사용자 메시지 맨 끝 '[질문] …'
#----------------------------------------------------------------------
def question_of(user_content:str)->str:
    marker = "[질문] "
    position = user_content.rfind(marker)
    assert position >= 0, f'question marker is missing'
    return user_content[position + len(marker):]


#######################################################################################################
# 운영 블록을 돌려 complex messages 를 만드는 도구
#######################################################################################################
class ComplexMaker:
    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : config_path = 'config.toml' (운영 설정 — 8085 qwen4 · A30 jev)
    #------------------------------------------------------------------
    def __init__(self, config_path:str):
        assert os.path.exists(config_path), f'config_path is wrong'
        config = load_config(config_path)
        # Generate 는 g2 프롬프트(학습 데이터와 같은 판)로 — 설정 글을 비우면 코드 g2 를 씀
        overrides = {"generate": {"system_prompt": "", "complex_prompt": ""}}
        self.pipeline = Pipeline.from_config(config, overrides=overrides)
        self.pipeline.generate.cfg.retry_on_cjk = False         # 가짜 답이라 고쳐 쓰기 호출이 생기지 않게
        self.captured:dict = {}                                 # qid → Generate 가 보내려던 messages

    #------------------------------------------------------------------
    # Generate 의 LLM 대신 messages 만 받아 두는 가짜 LLM 만들기
    # -in : qid = 'S36-075'
    #------------------------------------------------------------------
    def _capture_llm(self, qid:str):
        captured = self.captured

        async def chat(messages, max_tokens=None, thinking=None):
            captured[qid] = messages
            return SimpleNamespace(text="", tokens_in=0, tokens_out=0, cached_tokens=0, service_ms=0.0,
                                   ttft_ms=0.0, tps=0.0)
        return SimpleNamespace(chat=chat, name="capture")

    #------------------------------------------------------------------
    # 샘플 하나 → complex messages
    # -in : sample = {"messages":[system, user, assistant]}, meta = meta 한 줄, unit_by_id
    # -out: (new_sample:dict|None, info:dict)
    #------------------------------------------------------------------
    async def make(self, sample:dict, meta:dict, unit_by_id:dict):
        qid = meta["qid"]
        user_content = sample["messages"][1]["content"]
        answer_content = sample["messages"][2]["content"]
        question = question_of(user_content)

        # 1) 근거 되살리기 — meta 의 {unit_id: eid} 를 번호 순서로
        pairs = sorted(meta["evidence_units"].items(), key=lambda pair: int(pair[1][1:]))
        evidence:list = []
        for unit_id, eid in pairs:
            evidence.append(unit_to_evidence(eid=eid, unit=unit_by_id[unit_id]))

        # 2) 되살린 근거로 만든 평범한 사용자 메시지가 원래와 같은지 확인 (다르면 근거를 잘못 되살린 것)
        plain = self.pipeline.generate._make_user_content(GenerateInput(question=question, history=[], evidence=evidence))
        if plain != user_content:
            return None, {"qid": qid, "status": "mismatch"}

        # 3) Summarize → Aggregate → Reason (운영 complex 경로와 같은 순서 · 입력)
        summarize_output = await self.pipeline.summarize.run(SummarizeInput(question=question, evidence=evidence))
        notes = list(summarize_output.notes)
        aggregate_output = await self.pipeline.aggregate.run(AggregateInput(question=question, notes=notes))
        use_llm = meta["type"] in REASON_TYPES
        reason_output = await self.pipeline.reason.run(ReasonInput(
            question=question, evidence=evidence, notes=notes, facts=aggregate_output.facts,
            topics=aggregate_output.topics, conflicts=aggregate_output.conflicts, use_llm=use_llm))

        # 4) Generate 가 보낼 messages 가로채기 — 운영 Generate.run 그대로 (프롬프트 고르기 · 계산 지시 포함)
        generate_input = GenerateInput(question=question, history=[], evidence=evidence)
        generate_input.facts = aggregate_output.facts
        generate_input.topics = aggregate_output.topics
        generate_input.conflicts = aggregate_output.conflicts
        generate_input.reasoning = reason_output.reasoning
        generator = self.pipeline.generate
        original_llm = generator.llm
        generator.llm = self._capture_llm(qid)
        try:
            await generator.run(generate_input)
        finally:
            generator.llm = original_llm
        messages = self.captured.pop(qid, None)
        if messages is None:
            return None, {"qid": qid, "status": "no_capture"}

        # 5) 정답은 원래 Claude 답 그대로
        new_sample = {"messages": [messages[0], messages[1], {"role": "assistant", "content": answer_content}]}
        has_reasoning = len(reason_output.reasoning.conclusions) > 0
        info = {"qid": qid, "status": "ok", "kind": meta["kind"], "type": meta["type"],
                "facts": len(aggregate_output.facts), "conflicts": len(aggregate_output.conflicts),
                "reasoning": has_reasoning, "degraded": list(summarize_output.degraded) + list(reason_output.degraded)}
        return new_sample, info


#----------------------------------------------------------------------
# 시작
#----------------------------------------------------------------------
async def run(args):
    start_time = time.time()
    samples = read_jsonl(os.path.join(args.data, f'{args.split}.jsonl'))
    metas = read_jsonl(os.path.join(args.data, f'meta_{args.split}.jsonl'))
    assert len(samples) == len(metas), f'samples and metas differ'
    unit_by_id = load_units()

    # 1) 고르기 — 이미 만든 qid 는 건너뜀 (이어 하기)
    print(f'*{args.split} {len(samples)}개 중 고르기')
    picked = pick_indexes(metas=metas, count=args.count, seed=args.seed)
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f'{args.split}_cx.jsonl')
    meta_path = os.path.join(args.out, f'meta_{args.split}_cx.jsonl')
    done_qids:set = set()
    for row in read_jsonl(meta_path):
        done_qids.add(row["qid"])
    todo:list = []
    for index in picked:
        if metas[index]["qid"] not in done_qids:
            todo.append(index)
    print(f'*고름 {len(picked)}개, 이미 {len(done_qids)}개, 할 것 {len(todo)}개')

    # 2) 동시에 CONCURRENCY 개씩 처리하며 한 줄씩 바로 저장
    maker = ComplexMaker(config_path=args.config)
    semaphore = asyncio.Semaphore(CONCURRENCY)
    counter = {"ok": 0, "skip": 0}

    async def one(index:int):
        async with semaphore:
            meta = metas[index]
            try:
                new_sample, info = await maker.make(sample=samples[index], meta=meta, unit_by_id=unit_by_id)
            except Exception as e:
                print(f'[error]make=>{meta["qid"]} {e}')
                counter["skip"] += 1
                return
            if new_sample is None:
                print(f'[info] 건너뜀 {info}')
                counter["skip"] += 1
                return
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(new_sample, ensure_ascii=False) + "\n")
            with open(meta_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(info, ensure_ascii=False) + "\n")
            counter["ok"] += 1
            done_count = counter["ok"] + counter["skip"]
            if done_count % 25 == 0:
                elapsed = time.time() - start_time
                print(f'[info] {done_count}/{len(todo)} (성공 {counter["ok"]} · 건너뜀 {counter["skip"]}) '
                      f'경과 {elapsed/60:.1f}분, 남은 {elapsed/done_count*(len(todo)-done_count)/60:.1f}분')

    await asyncio.gather(*[one(index) for index in todo])
    print(f'*끝: 성공 {counter["ok"]} · 건너뜀 {counter["skip"]}, {(time.time()-start_time)/60:.1f}분 → {out_path}')


def main():
    parser = argparse.ArgumentParser(description="complex 경로 형식 SFT 샘플 만들기")
    parser.add_argument("--config", default="config/config.toml", help="운영 설정 (8085 qwen4 · A30)")   # [bong][2026-12-16] 설정을 config/ 폴더로 옮김
    parser.add_argument("--data", default="finetune/out-s2b", help="원래 학습 데이터 폴더")
    parser.add_argument("--split", default="train", help="train | valid")
    parser.add_argument("--count", type=int, default=1500, help="바꿀 샘플 수 (유형별 몫으로 나눔)")
    parser.add_argument("--out", default="finetune/out-s2b-cx", help="저장 폴더")
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
