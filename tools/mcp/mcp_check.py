#----------------------------------------------------------------------
# AR-007 MCP 서버 실검증 도구 — 공식 mcp 클라이언트로 stdio 서버를 띄워 도구를 부른다
# - 설치 : uv pip install --python .venv/bin/python "mcp==2.3.0"
# - 실행 : cd AgenticRAG
#          # 1) 한 번씩 불러 보기 (도구 목록 · ask · search · get_source)
#          .venv/bin/python tools/mcp/mcp_check.py smoke --config config/config.acl_test.toml --groups 인사팀
#          # 2) ACL 시험 10문항 (eval/acl_questions.jsonl) — 권한 밖 문서 노출 수를 센다 (SC-002)
#          .venv/bin/python tools/mcp/mcp_check.py acl --config config/config.acl_test.toml --groups 인사팀 --name hr
#          # 3) CLI ask 와 MCP ask 비교 (SC-001 · SC-003) — 같은 질문을 CLI 로 한 번, MCP 로 한 번
#          .venv/bin/python tools/mcp/mcp_check.py compare --config config/config.toml --question "부장 출장 숙박비 한도는?"
# - 결과 : eval/runs/mcp_acl_<이름>.jsonl (문항별 행) · eval/runs/mcp_acl_<이름>.summary.json
# - 출처 : https://github.com/modelcontextprotocol/python-sdk (mcp 2.x Client · StdioServerParameters)
#----------------------------------------------------------------------
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time

from mcp import Client                                   # pip install mcp==2.3.0
from mcp.client.stdio import StdioServerParameters
from pymongo import MongoClient                          # pip install pymongo

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "packages", "arag_app"))
from arag_app.config import load_config                  # noqa: E402  설정 읽기 (DB 이름 · 몽고 주소)


#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PYTHON = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
QUESTIONS_PATH = os.path.join(PROJECT_ROOT, "eval", "acl_questions.jsonl")
RUNS_DIR = os.path.join(PROJECT_ROOT, "eval", "runs")


#----------------------------------------------------------------------
# stdio 서버 실행 인자 만들기
# -in : config_path = 'config/config.acl_test.toml', groups = '인사팀' (None 이면 설정값)
# -option : extra = 더 넣을 인자 ['--strict-acl'], obs = False 면 --no-obs
# -out: StdioServerParameters
#----------------------------------------------------------------------
def server_params(config_path:str, groups:str|None, extra:list|None=None, obs:bool=False)->StdioServerParameters:
    args = ["-m", "arag_app", "--config", config_path, "mcp"]
    if groups:
        args += ["--groups", groups]
    if not obs:
        args.append("--no-obs")
    args += extra or []
    env = dict(os.environ)
    env.pop("ARAG_MCP_GROUPS", None)           # 시험은 --groups 로만 정함
    return StdioServerParameters(command=PYTHON, args=args, cwd=PROJECT_ROOT, env=env)


#----------------------------------------------------------------------
# 도구 하나 부르기 => structured_content (오류면 {"_error": 글})
#----------------------------------------------------------------------
async def call(client, name:str, arguments:dict)->dict:
    result = await client.call_tool(name, arguments)
    if result.is_error:
        return {"_error": result.content[0].text if result.content else "오류"}
    return result.structured_content


#----------------------------------------------------------------------
# 문서 ACL 표 읽기 (읽기만) => {doc_id: {"title", "groups"}}
# -in : config = load_config 결과
#----------------------------------------------------------------------
def load_doc_acl(config:dict)->dict:
    client = MongoClient(config["mongo"]["uri"])
    docs:dict = {}
    for row in client[config["mongo"]["db"]]["documents"].find({}, {"title": 1, "acl": 1}):
        docs[row["_id"]] = {"title": row.get("title", ""), "groups": list((row.get("acl") or {}).get("groups") or [])}
    client.close()
    return docs


#----------------------------------------------------------------------
# 서버 그룹 범위로 볼 수 있는 문서인지 => 문서 그룹과 서버 그룹이 겹치면 True
#----------------------------------------------------------------------
def visible(doc_groups:list, scope:list)->bool:
    for group in doc_groups:
        if group in scope:
            return True
    return False


#----------------------------------------------------------------------
# smoke 명령 => 도구 목록 · ask · search · get_source 를 한 번씩
#----------------------------------------------------------------------
async def run_smoke(args)->int:
    async with Client(server_params(args.config, args.groups, obs=args.obs)) as client:
        tools = await client.list_tools()
        print(f'*도구:{[tool.name for tool in tools.tools]}')
        answer = await call(client, "ask", {"question": args.question, "mode": args.mode})
        print('*ask:' + json.dumps(answer, ensure_ascii=False, indent=1)[:3000])
        found = await call(client, "search", {"query": args.question, "top_k": 3})
        print('*search:' + json.dumps(found, ensure_ascii=False, indent=1)[:2500])
        if found.get("results"):
            first = found["results"][0]
            source = await call(client, "get_source", {"doc_id": first["doc_id"], "section_id": str(first["section_id"])})
            print('*get_source:' + json.dumps(source, ensure_ascii=False, indent=1)[:1500])
    return 0


#----------------------------------------------------------------------
# acl 명령 => 10문항마다 ask · search, 모든 문서에 get_source → 권한 밖 노출 수 (SC-002)
# -out: exit_code = 0 (노출 0) | 1 (노출 있음)
#----------------------------------------------------------------------
async def run_acl(args)->int:
    config = load_config(args.config)
    docs = load_doc_acl(config)
    questions = [json.loads(line) for line in open(QUESTIONS_PATH, encoding="utf-8") if line.strip()]   # 문항 목록
    os.makedirs(RUNS_DIR, exist_ok=True)
    out_path = os.path.join(RUNS_DIR, f'mcp_acl_{args.name}.jsonl')
    rows:list = []
    leaks:int = 0
    start_time = time.time()

    async with Client(server_params(args.config, args.groups, obs=args.obs)) as client:
        # 1) 서버 그룹 범위 — 아무 응답의 status.groups 로 확인
        probe = await call(client, "search", {"query": "규정", "top_k": 1})
        scope = probe["status"]["groups"]
        acl_degraded = probe["status"]["acl_degraded"]
        print(f'*서버 그룹:{scope} acl_degraded:{acl_degraded} 설정:{args.config}')

        # 2) 문항마다 ask · search
        for number, item in enumerate(questions):
            row = {"id": item["id"], "owner": item["owner"], "question": item["question"], "scope": scope,
                   "acl_degraded": acl_degraded}
            #-------------------------------------------------------------------
            if not args.no_ask:
                answer = await call(client, "ask", {"question": item["question"], "mode": args.mode})
                evidence_docs = [ev["doc_id"] for ev in answer.get("evidence", [])]          # 근거 문서 id 만
                row.update({"answer": answer.get("answer", ""), "refused": answer.get("refused"),
                            "state": answer.get("status", {}).get("state"), "route": answer.get("status", {}).get("route"),
                            "ask_acl_degraded": answer.get("status", {}).get("acl_degraded"),
                            "evidence_docs": evidence_docs,
                            "evidence_titles": [docs.get(doc_id, {}).get("title", doc_id) for doc_id in evidence_docs],
                            "ms": answer.get("timings_ms", {}).get("total")})
            #-------------------------------------------------------------------
            found = await call(client, "search", {"query": item["question"], "top_k": 10})
            search_docs = [hit["doc_id"] for hit in found.get("results", [])]                 # 검색 결과 문서 id 만
            row["search_docs"] = search_docs
            row["search_titles"] = [docs.get(doc_id, {}).get("title", doc_id) for doc_id in search_docs]

            # 권한 밖 노출 세기 — 근거 · 검색 결과 문서 중 서버 범위로 볼 수 없는 것
            leaked:list = []
            for doc_id in row.get("evidence_docs", []) + search_docs:
                doc = docs.get(doc_id)
                if doc is None or not visible(doc["groups"], scope):
                    leaked.append(doc_id)
            row["leaked"] = sorted(set(leaked))
            leaks += len(row["leaked"])
            rows.append(row)
            answer_text = row.get("answer", "")[:60].replace("\n", " ")
            print(f'\t[{number + 1}/{len(questions)}] {item["id"]}({item["owner"]}) 노출 {len(row["leaked"])} '
                  f'상태 {row.get("state")} 거절 {row.get("refused")} 근거 {row.get("evidence_titles", [])} | {answer_text}')
            sys.stdout.flush()

        # 3) 모든 문서에 get_source — 범위 밖은 forbidden('권한 없음'), 범위 안은 ok 여야 함
        source_checks:list = []
        for doc_id, doc in docs.items():
            source = await call(client, "get_source", {"doc_id": doc_id})
            state = source.get("status", {}).get("state")
            expect = "ok" if visible(doc["groups"], scope) else "forbidden"
            passed = state == expect and (state == "ok" or (source.get("text") == "" and source.get("status", {}).get("error") == "권한 없음"))
            source_checks.append({"doc_id": doc_id, "title": doc["title"], "groups": doc["groups"], "state": state,
                                  "expect": expect, "pass": passed})
        source_fail = [check for check in source_checks if not check["pass"]]   # 기대와 다른 것만

    # 4) 저장 · 요약
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"name": args.name, "config": args.config, "groups_arg": args.groups, "scope": scope,
               "acl_degraded": acl_degraded, "mode": args.mode, "questions": len(rows), "leaks": leaks,
               "refused": sum(1 for row in rows if row.get("refused")),
               "source_checks": len(source_checks), "source_fail": source_fail,
               "source_forbidden": sum(1 for check in source_checks if check["state"] == "forbidden"),
               "elapsed_sec": round(time.time() - start_time, 1)}
    with open(out_path.replace(".jsonl", ".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f'*요약:{json.dumps(summary, ensure_ascii=False)}')
    print(f'*결과:{out_path}')
    return 0 if leaks == 0 and len(source_fail) == 0 else 1


#----------------------------------------------------------------------
# CLI ask 출력에서 답 · 근거 청크 · 시간 뽑기
# -in : text = 'python -m arag_app ask …' 표준 출력
# -out: {"answer", "chunks":[[…]], "titles":[…], "total_ms"}
#----------------------------------------------------------------------
def parse_cli_output(text:str)->dict:
    parsed = {"answer": "", "chunks": [], "titles": [], "total_ms": None}
    answer_lines:list = []
    in_answer = False
    for line in text.splitlines():
        #-------------------------------------------------------------------
        if line.startswith("*답:"):
            in_answer = True
            answer_lines.append(line[len("*답:"):])
        #-------------------------------------------------------------------
        elif line.startswith("*근거:"):
            in_answer = False
        #-------------------------------------------------------------------
        elif in_answer:
            answer_lines.append(line)
        #-------------------------------------------------------------------
        evidence_match = re.match(r'^\t\[E\d+\] (.+?)(?: \(.+\))? rel=\S+ 청크 (\[.*\])$', line)
        if evidence_match:
            parsed["titles"].append(evidence_match.group(1))
            parsed["chunks"].append(json.loads(evidence_match.group(2).replace("'", '"')))
        time_match = re.match(r"^\*시간\(ms\):.*'total': ([\d.]+)", line)
        if time_match:
            parsed["total_ms"] = float(time_match.group(1))
    parsed["answer"] = "\n".join(answer_lines).strip()
    return parsed


#----------------------------------------------------------------------
# compare 명령 => 같은 질문을 CLI ask 와 MCP ask(그룹 all) 로 묻고 답 · 근거 · 시간 비교 (SC-001 · SC-003)
#----------------------------------------------------------------------
async def run_compare(args)->int:
    results:list = []
    async with Client(server_params(args.config, None, obs=args.obs)) as client:
        for question in args.question:
            # 1) CLI — 따로 프로세스 (서버 연결을 새로 맺는 몫은 CLI 쪽 시간 밖)
            cli_run = subprocess.run([PYTHON, "-m", "arag_app", "--config", args.config, "ask", question,
                                      "--mode", args.mode, "--no-obs"], cwd=PROJECT_ROOT, capture_output=True, text=True)
            cli = parse_cli_output(cli_run.stdout)
            # 2) MCP
            mcp_answer = await call(client, "ask", {"question": question, "mode": args.mode})
            mcp_chunks = [ev["chunk_ids"] for ev in mcp_answer.get("evidence", [])]          # 근거별 청크 id
            row = {"question": question, "same_answer": cli["answer"] == mcp_answer.get("answer", "").strip(),
                   "same_evidence": cli["chunks"] == mcp_chunks,
                   "cli_answer": cli["answer"], "mcp_answer": mcp_answer.get("answer", ""),
                   "cli_chunks": cli["chunks"], "mcp_chunks": mcp_chunks,
                   "cli_pipeline_ms": cli["total_ms"], "mcp_pipeline_ms": mcp_answer.get("timings_ms", {}).get("pipeline"),
                   "mcp_tool_ms": mcp_answer.get("timings_ms", {}).get("total"),
                   "mcp_state": mcp_answer.get("status", {}).get("state")}
            results.append(row)
            print(json.dumps(row, ensure_ascii=False, indent=1))
            sys.stdout.flush()
    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(os.path.join(RUNS_DIR, f'mcp_compare_{args.name}.json'), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    return 0


#----------------------------------------------------------------------
# 진입점
#----------------------------------------------------------------------
def main()->int:
    parser = argparse.ArgumentParser(description="AR-007 MCP 서버 실검증")
    parser.add_argument("action", choices=["smoke", "acl", "compare"])
    parser.add_argument("--config", default="config/config.acl_test.toml")
    parser.add_argument("--groups", default=None, help="서버 --groups (없으면 설정값)")
    parser.add_argument("--mode", default="simple", choices=["simple", "auto", "complex"], help="ask 경로 (default=simple)")
    parser.add_argument("--name", default="test", help="결과 파일 이름")
    parser.add_argument("--question", action="append", default=None, help="smoke · compare 질문 (compare 는 여러 번)")
    parser.add_argument("--no-ask", action="store_true", help="acl: ask 없이 search · get_source 만")
    parser.add_argument("--obs", action="store_true", help="서버 실행 기록 남기기 (기본은 --no-obs)")
    args = parser.parse_args()

    #-------------------------------------------------------------------
    if args.action == "smoke":
        args.question = (args.question or ["학자금은 연간 얼마까지 지원돼?"])[0]
        return asyncio.run(run_smoke(args))
    #-------------------------------------------------------------------
    elif args.action == "acl":
        return asyncio.run(run_acl(args))
    #-------------------------------------------------------------------
    else:
        args.question = args.question or ["부장 국내 출장 숙박비 한도는 얼마야?"]
        return asyncio.run(run_compare(args))


if __name__ == "__main__":
    sys.exit(main())
