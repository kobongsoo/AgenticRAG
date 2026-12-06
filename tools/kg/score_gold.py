#----------------------------------------------------------------------
# 온톨로지 추출 품질 채점 (온톨로지통합 설계서 7장) — 추출 그래프 vs 정답 그래프(eval/kg/gold_<문서>.jsonl)
# - 정답 한 줄 = 사실 하나. 종류 4개
#     rule : 사유 · 급부 · 값 · 단위 (표 한 칸 = 한 줄), formula 가 있으면 산식
#     rel  : 이름 있는 것끼리의 관계 (APPROVED_BY · REQUIRES_DOCUMENT · …)
#     cond : 급부에 붙은 조건 · 제외 · 기한
# - 이름 맞추기는 느슨하게 : 공백 · 기호를 뺀 뒤 한쪽이 다른 쪽을 품거나 글자 유사도 ≥ NAME_RATIO
#   (추출기와 정답이 같은 대상을 '경조휴가' · '경조사 휴가' 처럼 다르게 부르는 것은 틀림으로 보지 않는다)
# - 지표 (설계서 7.2)
#     관계 정밀도 = 추출 사실 중 정답에 있는 비율 · 관계 재현율 = 정답 사실 중 추출된 비율 (rule · rel · cond 합)
#     숫자 정확도 = 사유 · 급부가 맞는 금액 사실 중 값 · 단위까지 맞는 비율
# - 실행 : cd AgenticRAG && PYTHONPATH=… .venv/bin/python ../AgenticRAG-onto/tools/kg/score_gold.py [--db agentic_rag_onto]
# - 결과 : 화면 표 + eval/kg/score_<시각>.json (문서별 · 종류별 수, 놓친 정답 · 틀린 추출 목록)
#----------------------------------------------------------------------
import argparse
import difflib
import json
import os
import re
import time

from pymongo import MongoClient   # pip install pymongo

ONTO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOLD_DIR = os.path.join(ONTO_ROOT, "eval", "kg")
MONGO_URI = "mongodb://127.0.0.1:27017/?directConnection=true"

# 정답 문서 코드 → 색인 path 에 들어 있는 글 (설계서 7.1 의 4문서)
DOC_PATTERNS = {"D01": "경조사지원규정", "D06": "의료비 지원", "D11": "출장여비규정", "S04": "20.09.10"}
NAME_RATIO = 0.6          # 이름 유사도 문턱 (difflib, 공백 · 기호 뺀 글)
COND_RATIO = 0.5          # 조건 문장 유사도 문턱
REL_PREDICATES = ["APPROVED_BY", "REQUIRES_DOCUMENT", "MANAGED_BY", "SUBMIT_TO", "APPLIES_TO", "REFERS_TO", "PROVIDES"]
COND_PREDICATES = ["HAS_CONDITION", "EXCLUDES"]


#----------------------------------------------------------------------
# 비교용 이름 정리 => 공백 · 기호 · 괄호를 뺀다
# -in : text = '자녀 출산(배우자)'
# -out: '자녀출산배우자'
#----------------------------------------------------------------------
def norm(text)->str:
    return re.sub(r"[\s\(\)\[\]·,./\-_:'\"]", "", str(text or ""))


#----------------------------------------------------------------------
# 이름 둘이 같은 대상인지 (느슨하게)
# -in : name_a, name_b = 이름 (또는 이름 목록 — 하나라도 맞으면)
# -option : ratio = 유사도 문턱 (default=NAME_RATIO)
# -out: bool
#----------------------------------------------------------------------
def names_match(name_a, name_b, ratio:float=NAME_RATIO)->bool:
    list_a = name_a if isinstance(name_a, list) else [name_a]
    list_b = name_b if isinstance(name_b, list) else [name_b]
    for text_a in list_a:
        for text_b in list_b:
            normalized_a = norm(text_a)
            normalized_b = norm(text_b)
            if normalized_a == "" or normalized_b == "":
                continue
            one_contains_other = normalized_a in normalized_b or normalized_b in normalized_a
            similarity = difflib.SequenceMatcher(None, normalized_a, normalized_b).ratio()
            if one_contains_other or similarity >= ratio:
                return True
    return False


#----------------------------------------------------------------------
# 값 둘이 같은지 (금액 · 일수)
#----------------------------------------------------------------------
def values_match(value_a, value_b)->bool:
    if value_a is None or value_b is None:
        return False
    return abs(float(value_a) - float(value_b)) < 1e-6


#######################################################################################################
# 추출 그래프에서 문서 하나의 사실 뽑기
#######################################################################################################
#----------------------------------------------------------------------
# 문서 하나 → 정답과 같은 모양의 추출 사실 목록
# -in : db = MongoDB, doc_id = 색인 문서 id
# -out: facts:list = [{"kind": "rule", "event": [...], "benefit": [...], "group": [...], "value", "unit", "formula"}, …]
#----------------------------------------------------------------------
def extracted_facts(db, doc_id:str, prefix:str="kg")->list:     # [bong][2026-12-02] prefix = 컬렉션 앞글자 (kg27 = 27B 결과 보관본)
    relations = list(db[f'{prefix}_relations'].find({"doc_id": doc_id}))
    entity_ids:set = set()
    for relation in relations:
        entity_ids.add(relation["s"])
        entity_ids.add(relation["o"])
    entity_by_id:dict = {}
    for entity in db[f'{prefix}_entities'].find({"_id": {"$in": list(entity_ids)}}):
        entity_by_id[entity["_id"]] = entity

    # 이름 목록 (이름 + 별칭) — 엔티티가 없으면 id 뒷부분
    def names_of(entity_id:str)->list:
        entity = entity_by_id.get(entity_id)
        if entity is None:
            return [entity_id.split(":", 1)[-1]]
        names = [entity.get("name", "")] + list(entity.get("aliases") or [])
        summary = (entity.get("props") or {}).get("summary")
        if summary:
            names.append(summary)
        return names

    facts:list = []

    # 1) 지급기준(BenefitRule) — 사유 · 급부 · 대상 · 금액
    rule_ids:set = set()
    for relation in relations:
        if relation["p"] in ["HAS_AMOUNT", "HAS_LIMIT", "TRIGGERED_BY", "HAS_RULE"]:
            for entity_id in [relation["s"], relation["o"]]:
                entity = entity_by_id.get(entity_id)
                if entity is not None and entity.get("type") == "BenefitRule":
                    rule_ids.add(entity_id)
    for rule_id in rule_ids:
        rule_names = names_of(rule_id)
        events:list = []
        benefits:list = []
        groups:list = []
        amounts:list = []
        for relation in relations:
            if relation["s"] == rule_id and relation["p"] == "TRIGGERED_BY":
                events.extend(names_of(relation["o"]))
            if relation["o"] == rule_id and relation["p"] == "HAS_RULE":
                benefits.extend(names_of(relation["s"]))
            if relation["s"] == rule_id and relation["p"] == "APPLIES_TO":
                groups.extend(names_of(relation["o"]))
            if relation["s"] == rule_id and relation["p"] in ["HAS_AMOUNT", "HAS_LIMIT"]:
                amounts.append(entity_by_id.get(relation["o"]) or {})
        for amount in amounts:
            props = amount.get("props") or {}
            facts.append({"kind": "rule", "event": events + rule_names, "benefit": benefits + rule_names,
                          "group": groups + rule_names, "value": props.get("value"), "unit": props.get("unit"),
                          "formula": props.get("formula"), "id": rule_id})

    # 2) 급부에 바로 붙은 한도 (Benefit -HAS_LIMIT-> Amount)
    for relation in relations:
        subject = entity_by_id.get(relation["s"]) or {}
        if relation["p"] == "HAS_LIMIT" and subject.get("type") == "Benefit":
            props = (entity_by_id.get(relation["o"]) or {}).get("props") or {}
            names = names_of(relation["s"])
            facts.append({"kind": "rule", "event": names, "benefit": names, "group": names,
                          "value": props.get("value"), "unit": props.get("unit"), "formula": props.get("formula"),
                          "id": relation["s"]})

    # 3) 이름 있는 관계 · 조건
    for relation in relations:
        #-------------------------------------------------------------------
        if relation["p"] in REL_PREDICATES:
            subject_names = names_of(relation["s"])
            if (entity_by_id.get(relation["s"]) or {}).get("type") == "Regulation":
                subject_names = ["REG"] + subject_names
            facts.append({"kind": "rel", "p": relation["p"], "s": subject_names, "o": names_of(relation["o"]),
                          "id": f'{relation["s"]}-{relation["p"]}->{relation["o"]}'})
        #-------------------------------------------------------------------
        elif relation["p"] in COND_PREDICATES:
            condition = entity_by_id.get(relation["o"]) or {}
            condition_text = (condition.get("props") or {}).get("text") or condition.get("name", "")
            facts.append({"kind": "cond", "p": relation["p"], "s": names_of(relation["s"]), "text": condition_text,
                          "id": f'{relation["s"]}-{relation["p"]}->{relation["o"]}'})
    return facts


#######################################################################################################
# 맞추기
#######################################################################################################
#----------------------------------------------------------------------
# 추출 사실 하나와 정답 사실 하나가 같은지
# -in : fact = 추출 사실, gold = 정답 사실
# -option : ignore_value = True 면 금액 값은 보지 않음 (숫자 정확도 계산용)
# -out: bool
#----------------------------------------------------------------------
def facts_match(fact:dict, gold:dict, ignore_value:bool=False)->bool:
    if fact["kind"] != gold["kind"]:
        return False
    #-------------------------------------------------------------------
    if gold["kind"] == "rule":
        # 산식 정답은 산식 글이 비슷하면 맞음
        if gold.get("formula") and gold.get("value") is None:
            return bool(fact.get("formula")) and names_match(fact["formula"], gold["formula"], ratio=COND_RATIO)
        event_ok = names_match(fact["event"], gold.get("event") or gold.get("benefit"))
        benefit_ok = not gold.get("benefit") or names_match(fact["benefit"], gold["benefit"])
        group_ok = not gold.get("group") or names_match(fact["group"], gold["group"])
        if not (event_ok and benefit_ok and group_ok):
            return False
        if ignore_value:
            return True
        if gold.get("actual_cost"):
            return True
        return values_match(fact.get("value"), gold.get("value")) and fact.get("unit") == gold.get("unit")
    #-------------------------------------------------------------------
    if gold["kind"] == "rel":
        return fact["p"] == gold["p"] and names_match(fact["s"], gold["s"]) and names_match(fact["o"], gold["o"])
    #-------------------------------------------------------------------
    if gold["kind"] == "cond":
        # HAS_CONDITION ↔ EXCLUDES 는 같은 조건을 어느 쪽으로 볼지 갈릴 수 있어 둘 다 받는다
        return names_match(fact["text"], gold["text"], ratio=COND_RATIO)
    return False


#----------------------------------------------------------------------
# 문서 하나 채점
# -in : facts = 추출 사실, golds = 정답 사실
# -out: result:dict = 종류별 {extracted, matched_extracted, gold, matched_gold}, 숫자 정확도, 놓친 · 틀린 목록
#----------------------------------------------------------------------
def score_doc(facts:list, golds:list)->dict:
    result:dict = {"by_kind": {}, "missed": [], "wrong": []}
    for kind in ["rule", "rel", "cond"]:
        kind_facts = [fact for fact in facts if fact["kind"] == kind]          # 이 종류 추출 사실
        kind_golds = [gold for gold in golds if gold["kind"] == kind]          # 이 종류 정답 사실
        matched_extracted = 0
        for fact in kind_facts:
            is_matched = False
            for gold in kind_golds:
                if facts_match(fact, gold):
                    is_matched = True
                    break
            if is_matched:
                matched_extracted += 1
            else:
                result["wrong"].append(fact)
        matched_gold = 0
        for gold in kind_golds:
            is_matched = False
            for fact in kind_facts:
                if facts_match(fact, gold):
                    is_matched = True
                    break
            if is_matched:
                matched_gold += 1
            else:
                result["missed"].append(gold)
        result["by_kind"][kind] = {"extracted": len(kind_facts), "matched_extracted": matched_extracted,
                                   "gold": len(kind_golds), "matched_gold": matched_gold}

    # 숫자 정확도 : 사유 · 급부가 맞는 금액 사실 중 값 · 단위까지 맞는 비율
    value_golds = [gold for gold in golds if gold["kind"] == "rule" and gold.get("value") is not None]
    same_target = 0
    same_value = 0
    for fact in facts:
        if fact["kind"] != "rule" or fact.get("value") is None:
            continue
        target_golds = [gold for gold in value_golds if facts_match(fact, gold, ignore_value=True)]
        if len(target_golds) == 0:
            continue
        same_target += 1
        for gold in target_golds:
            if facts_match(fact, gold):
                same_value += 1
                break
    result["number"] = {"same_target": same_target, "same_value": same_value}
    return result


#----------------------------------------------------------------------
# 비율 (분모가 0 이면 None)
#----------------------------------------------------------------------
def ratio(part:int, whole:int):
    if whole == 0:
        return None
    return round(part / whole, 3)


#----------------------------------------------------------------------
# 실행
#----------------------------------------------------------------------
def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--db", default="agentic_rag_onto")
    arg_parser.add_argument("--prefix", default="kg", help="그래프 컬렉션 앞글자 (kg | kg27)")
    args = arg_parser.parse_args()
    db = MongoClient(MONGO_URI)[args.db]

    report:dict = {"db": args.db, "prefix": args.prefix, "docs": {}}
    totals = {"extracted": 0, "matched_extracted": 0, "gold": 0, "matched_gold": 0, "same_target": 0, "same_value": 0}
    print('=' * 80)
    for code, pattern in DOC_PATTERNS.items():
        gold_path = os.path.join(GOLD_DIR, f'gold_{code}.jsonl')
        if not os.path.isfile(gold_path):
            print(f'*{code}: 정답 없음 ({gold_path})')
            continue
        golds:list = []
        for line in open(gold_path, encoding="utf-8"):
            if line.strip():
                golds.append(json.loads(line))
        document = db.documents.find_one({"path": {"$regex": re.escape(pattern)}})
        facts = extracted_facts(db=db, doc_id=document["_id"], prefix=args.prefix)
        result = score_doc(facts=facts, golds=golds)
        report["docs"][code] = result

        # 문서 합계 · 화면
        line_parts:list = []
        for kind, counts in result["by_kind"].items():
            for key in ["extracted", "matched_extracted", "gold", "matched_gold"]:
                totals[key] += counts[key]
            line_parts.append(f'{kind} P {ratio(counts["matched_extracted"], counts["extracted"])} '
                              f'R {ratio(counts["matched_gold"], counts["gold"])} ({counts["extracted"]}/{counts["gold"]})')
        totals["same_target"] += result["number"]["same_target"]
        totals["same_value"] += result["number"]["same_value"]
        number_accuracy = ratio(result["number"]["same_value"], result["number"]["same_target"])
        print(f'*{code}: ' + ' · '.join(line_parts) + f' · 숫자 {number_accuracy}')

    precision = ratio(totals["matched_extracted"], totals["extracted"])
    recall = ratio(totals["matched_gold"], totals["gold"])
    number_accuracy = ratio(totals["same_value"], totals["same_target"])
    report["total"] = {"precision": precision, "recall": recall, "number_accuracy": number_accuracy, **totals}
    print(f'*합계: 정밀도 {precision} · 재현율 {recall} · 숫자 정확도 {number_accuracy} '
          f'(추출 {totals["extracted"]} · 정답 {totals["gold"]})')

    out_path = os.path.join(GOLD_DIR, f'score_{time.strftime("%Y%m%d_%H%M%S")}.json')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=str)
    print(f'*저장:{out_path}')
    print('=' * 80)


if __name__ == "__main__":
    main()
