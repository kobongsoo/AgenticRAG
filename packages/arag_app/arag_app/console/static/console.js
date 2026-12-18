//----------------------------------------------------------------------
// AgenticRAG 운영 콘솔 1단계 (AR-006) 화면 동작 — 순수 JS, 빌드 없음
// - 하는 일 : /api/* 를 fetch 해서 목록 · run 상세 · 단계 지표를 그린다
// - 안전 : 기록 값(질문 · 답 · 근거 원문 · span 필드)은 모두 textContent 로만 넣는다 → 원문에 <script> 가 있어도 글자로 보임
//          innerHTML · insertAdjacentHTML · eval 을 쓰지 않는다 (서버 CSP 도 인라인 스크립트를 막음)
// - 화면 전환 : 주소 # 으로 — #runs(목록) · #run/<run_id>(상세) · #stages(단계 지표)
//----------------------------------------------------------------------
"use strict";

//----------------------------------------------------------------------
// 전역 변수들 선언
//----------------------------------------------------------------------
const EVIDENCE_HEAD_CHARS = 300;     // 근거 원문 앞부분 글자 수 (서버도 300 자로 잘라 줌)
const state = {
  page: 1,                  // 지금 목록 쪽 번호
  total: 0,                 // 목록 전체 건수
  size: 50,                 // 한 쪽 줄 수
  detail: null,             // 지금 보는 run 상세 (API 응답)
  activeTab: "answer",      // 상세 아래 탭
  payloadCache: {},         // run_id → payload 응답 (탭을 다시 눌러도 다시 안 부름)
  stageDays: 7,             // 단계 지표 기본 기간(일)
};


//----------------------------------------------------------------------
// 요소 만들기 => 글자는 textContent 로만
// -in : tag = 'td', options = {className:'num', text:'12.3'}, children = [요소, …]
// -out: element:HTMLElement
//----------------------------------------------------------------------
function el(tag, options, children) {
  const element = document.createElement(tag);
  if (options) {
    if (options.className) {
      element.className = options.className;
    }
    if (options.text !== undefined && options.text !== null) {
      element.textContent = String(options.text);     // 글자로만 넣음 (HTML 해석 안 함)
    }
    if (options.title) {
      element.title = String(options.title);
    }
  }
  if (children) {
    for (const child of children) {
      if (child) {
        element.appendChild(child);
      }
    }
  }
  return element;
}

//----------------------------------------------------------------------
// 요소 안 비우기
//----------------------------------------------------------------------
function clear(element) {
  while (element.firstChild) {
    element.removeChild(element.firstChild);
  }
}

//----------------------------------------------------------------------
// 오류 한 줄 보이기 / 숨기기
// -in : message = 'obs DB 연결 실패 …' ('' 이면 숨김)
//----------------------------------------------------------------------
function showError(message) {
  const line = document.getElementById("error-line");
  if (message) {
    line.textContent = message;
    line.hidden = false;
  } else {
    line.textContent = "";
    line.hidden = true;
  }
}

//----------------------------------------------------------------------
// API 부르기 (GET 만) => 실패하면 서버의 한국어 detail 을 오류로 던짐
// -in : path = '/api/runs', params = {route:'simple'} (빈 값은 뺌)
// -out: Promise<응답 JSON>
//----------------------------------------------------------------------
async function apiGet(path, params) {
  const query = new URLSearchParams();
  if (params) {
    for (const [key, value] of Object.entries(params)) {
      if (value !== undefined && value !== null && value !== "") {
        query.set(key, value);
      }
    }
  }
  const queryText = query.toString();
  let url = path;
  if (queryText) {
    url = path + "?" + queryText;
  }

  const response = await fetch(url, { method: "GET", headers: { "Accept": "application/json" } });
  let body = null;
  try {
    body = await response.json();
  } catch (error) {
    body = null;
  }
  if (!response.ok) {
    let detail = "HTTP " + response.status;
    if (body && body.detail) {
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    }
    throw new Error(detail);
  }
  return body;
}

//----------------------------------------------------------------------
// ISO 시각 → 이 컴퓨터 시간 글자 ('2026. 12. 18. 오후 6:00:01')
//----------------------------------------------------------------------
function formatTime(isoText) {
  if (!isoText) {
    return "-";
  }
  const date = new Date(isoText);
  if (isNaN(date.getTime())) {
    return String(isoText);
  }
  return date.toLocaleString("ko-KR");
}

//----------------------------------------------------------------------
// ms → 보기 좋은 글자 (1000 넘으면 초)
//----------------------------------------------------------------------
function formatMs(value) {
  if (value === undefined || value === null || value === "") {
    return "-";
  }
  const number = Number(value);
  if (isNaN(number)) {
    return String(value);
  }
  if (number >= 1000) {
    return (number / 1000).toFixed(2) + " 초";
  }
  return number.toFixed(1) + " ms";
}

//----------------------------------------------------------------------
// 숫자 → 소수 자리 고정 글자 (없으면 '-')
//----------------------------------------------------------------------
function formatNumber(value, digits) {
  if (value === undefined || value === null || value === "") {
    return "-";
  }
  const number = Number(value);
  if (isNaN(number)) {
    return String(value);
  }
  return number.toFixed(digits);
}

//----------------------------------------------------------------------
// 상태 글자 칸 (ok 초록 · error 빨강)
//----------------------------------------------------------------------
function statusCell(status) {
  return el("td", { className: "status-" + (status || "none"), text: status || "-" });
}

//----------------------------------------------------------------------
// '기록 안 됨' 흐린 글자
//----------------------------------------------------------------------
function notRecorded(message) {
  return el("span", { className: "not-recorded", text: message || "기록 안 됨" });
}


//======================================================================
// 0) 연결 상태
//======================================================================
async function loadHealth() {
  const status = document.getElementById("db-status");
  try {
    const health = await apiGet("/api/health");
    state.size = health.page_size || state.size;
    state.stageDays = health.stage_days || state.stageDays;
    if (health.ok) {
      status.textContent = "obs DB: " + health.db + " 연결됨";
      status.className = "db-status ok";
    } else {
      status.textContent = "obs DB: " + health.db + " 연결 안 됨";
      status.className = "db-status bad";
      showError("obs DB 연결 실패: " + health.error);
    }
  } catch (error) {
    status.textContent = "콘솔 서버 응답 없음";
    status.className = "db-status bad";
  }
}


//======================================================================
// 1) 실행 목록 (US1)
//======================================================================

//----------------------------------------------------------------------
// 거르기 칸 값 모으기
// -out: params:object = {route, status, kind, user, since, until, min_ms, sort, size, page}
//----------------------------------------------------------------------
function runFilterParams() {
  const form = document.getElementById("run-filter");
  const params = {};
  for (const name of ["route", "status", "kind", "user", "since", "until", "min_ms", "sort", "size"]) {
    params[name] = form.elements[name].value.trim();
  }
  params.page = state.page;
  return params;
}

//----------------------------------------------------------------------
// 목록 한 줄 만들기 => 누르면 상세(#run/<id>)
//----------------------------------------------------------------------
function makeRunRow(item) {
  const row = el("tr", { className: "clickable" });
  row.appendChild(el("td", { text: formatTime(item.created_at) }));
  row.appendChild(el("td", { text: item.kind || "-" }));
  row.appendChild(el("td", { text: item.route || "-" }));
  row.appendChild(statusCell(item.status));
  row.appendChild(el("td", { className: "num", text: formatMs(item.total_ms) }));
  row.appendChild(el("td", { text: item.user_id || "-" }));

  // 질문 — 기록돼 있을 때만 (없으면 '기록 안 됨')
  const questionCell = el("td", { className: "question" });
  if (typeof item.question === "string") {
    questionCell.textContent = item.question;
  } else {
    questionCell.appendChild(notRecorded());
  }
  if (item.refused) {
    questionCell.appendChild(el("span", { className: "badge no", text: "거절" }));
  }
  if (item.eval && item.eval.name) {
    questionCell.appendChild(el("span", { className: "badge", text: "평가 " + item.eval.name }));
  }
  row.appendChild(questionCell);

  row.addEventListener("click", function () {
    location.hash = "#run/" + encodeURIComponent(item.run_id);
  });
  return row;
}

//----------------------------------------------------------------------
// 목록 불러와서 그리기
//----------------------------------------------------------------------
async function loadRuns() {
  const tbody = document.querySelector("#run-table tbody");
  const pageInfo = document.getElementById("page-info");
  try {
    const result = await apiGet("/api/runs", runFilterParams());
    showError("");
    state.total = result.total;
    state.size = result.size;
    state.page = result.page;

    clear(tbody);
    if (result.items.length === 0) {
      const emptyRow = el("tr", null, [el("td", { className: "empty", text: "조건에 맞는 실행 기록이 없습니다." })]);
      emptyRow.firstChild.colSpan = 7;
      tbody.appendChild(emptyRow);
    }
    for (const item of result.items) {
      tbody.appendChild(makeRunRow(item));
    }

    // 쪽 정보 'n–m / 전체'
    const first = result.items.length === 0 ? 0 : (result.page - 1) * result.size + 1;
    const last = (result.page - 1) * result.size + result.items.length;
    pageInfo.textContent = first + "–" + last + " / " + result.total.toLocaleString("ko-KR") + "건";
    document.getElementById("page-prev").disabled = result.page <= 1;
    document.getElementById("page-next").disabled = last >= result.total;
  } catch (error) {
    showError(error.message);
  }
}


//======================================================================
// 2) run 상세 (US1 · US2)
//======================================================================

//----------------------------------------------------------------------
// 요약 칸 (dt · dd) 한 쌍 넣기
//----------------------------------------------------------------------
function addSummary(list, label, value) {
  list.appendChild(el("dt", { text: label }));
  const dd = el("dd");
  if (value === undefined || value === null || value === "") {
    dd.appendChild(notRecorded("-"));
  } else if (value instanceof Node) {
    dd.appendChild(value);
  } else {
    dd.textContent = String(value);
  }
  list.appendChild(dd);
}

//----------------------------------------------------------------------
// run 요약 그리기
//----------------------------------------------------------------------
function renderSummary(detail) {
  const run = detail.run;
  const list = document.getElementById("run-summary");
  clear(list);
  const timings = run.timings_ms || {};
  const user = run.user || {};

  addSummary(list, "run id", run.run_id);
  addSummary(list, "시각", formatTime(run.created_at));
  addSummary(list, "종류 · 경로", (run.kind || "-") + " · " + (run.route || "-"));
  addSummary(list, "상태", run.status + (run.error ? " (" + run.error + ")" : ""));
  addSummary(list, "기록 수준", detail.level || "-");
  addSummary(list, "총 시간", formatMs(timings.total));
  addSummary(list, "사용자", (user.id || "-") + (user.groups ? "  그룹: " + user.groups.join(", ") : ""));
  if (run.conv_id) {
    addSummary(list, "대화", run.conv_id + " · " + run.turn + "턴");
  }
  if (typeof run.question === "string") {
    addSummary(list, "질문", run.question);
  } else {
    addSummary(list, "질문", notRecorded());
  }
  if (run.eval) {
    addSummary(list, "평가", JSON.stringify(run.eval));
  }
}

//----------------------------------------------------------------------
// 단계 시간 막대 그리기 (FR-002) => 막대를 누르면 그 span 필드(JSON)가 펼쳐짐
//   => 가로 길이 = run 전체 시간 (span 끝 중 가장 늦은 것과 총 시간 중 큰 값)
//----------------------------------------------------------------------
function renderTimeline(detail) {
  const box = document.getElementById("timeline");
  clear(box);
  const spans = detail.spans || [];

  // 1) span 이 없음 — level=off 면 그 이유를 밝힘 (T010)
  if (spans.length === 0) {
    let message = "단계 기록 없음";
    if (detail.level === "off") {
      message = "단계 기록 없음(level=off) — 이 run 은 runs 요약만 기록됐습니다.";
    }
    box.appendChild(el("div", { className: "empty", text: message }));
    return;
  }

  // 2) 전체 가로 길이(ms)
  const timings = detail.run.timings_ms || {};
  let scaleMs = Number(timings.total) || 0;
  for (const span of spans) {
    const end = (Number(span.offset_ms) || 0) + (Number(span.duration_ms) || 0);
    if (end > scaleMs) {
      scaleMs = end;
    }
  }
  if (scaleMs <= 0) {
    scaleMs = 1;
  }

  // 3) span 마다 한 줄 : 이름(들여쓰기) · 막대 · 시간 · 상태
  for (const span of spans) {
    const labelText = (span.stage ? span.stage + " · " : "") + span.name;
    const row = el("div", { className: "span-row", title: "누르면 필드 펼침" });
    const label = el("div", { className: "span-label", text: labelText, title: labelText });
    label.style.paddingLeft = ((span.depth || 0) * 14) + "px";    // 부모 span 아래면 한 단계마다 14px 들여씀 (CSSOM)
    row.appendChild(label);

    const track = el("div", { className: "span-track" });
    const bar = el("div", { className: span.status === "error" ? "span-bar error" : "span-bar" });
    const left = Math.max(0, (Number(span.offset_ms) || 0) / scaleMs * 100);
    const width = Math.max(0.2, (Number(span.duration_ms) || 0) / scaleMs * 100);
    bar.style.left = Math.min(left, 99.8) + "%";       // CSSOM 으로 넣음 (CSP 가 막는 style 속성 글자가 아님)
    bar.style.width = Math.min(width, 100 - Math.min(left, 99.8)) + "%";
    track.appendChild(bar);
    row.appendChild(track);

    row.appendChild(el("div", { className: "span-ms", text: formatMs(span.duration_ms) }));
    row.appendChild(el("div", { className: "status-" + (span.status || "none"), text: span.status || "-" }));
    box.appendChild(row);

    // 누르면 아래에 JSON 펼치기 / 접기
    const jsonBox = el("pre", { className: "span-json", text: JSON.stringify(span, null, 2) });
    jsonBox.hidden = true;
    box.appendChild(jsonBox);
    row.addEventListener("click", function () {
      jsonBox.hidden = !jsonBox.hidden;
    });
  }
}

//----------------------------------------------------------------------
// 탭 : 답
//----------------------------------------------------------------------
function renderAnswerTab(body, detail) {
  const run = detail.run;
  if (typeof run.answer === "string" && run.answer !== "") {
    body.appendChild(el("div", { className: "answer-text", text: run.answer }));
  } else {
    body.appendChild(el("p", null, [notRecorded("답 없음 또는 기록 안 됨")]));
  }
  const flags = [];
  if (run.refused) { flags.push("거절 답"); }
  if (run.route_upgraded) { flags.push("complex 로 올라감"); }
  if (run.degraded && run.degraded.length) { flags.push("빠진 기능: " + run.degraded.join(", ")); }
  if (flags.length) {
    body.appendChild(el("p", { className: "note", text: flags.join(" · ") }));
  }

  // 인용
  const citations = run.citations || [];
  body.appendChild(el("h2", { text: "인용 " + citations.length + "건" }));
  if (citations.length === 0) {
    return;
  }
  const table = el("table", { className: "grid" });
  table.appendChild(el("thead", null, [el("tr", null, [
    el("th", { text: "eid" }), el("th", { text: "문서" }), el("th", { text: "쪽" }), el("th", { text: "청크" })])]));
  const tbody = el("tbody");
  for (const citation of citations) {
    let page = "-";
    if (citation.page_from !== undefined && citation.page_from !== null) {
      page = String(citation.page_from);
      if (citation.page_to && citation.page_to !== citation.page_from) {
        page += "–" + citation.page_to;
      }
    }
    tbody.appendChild(el("tr", null, [
      el("td", { text: citation.eid || "-" }),
      el("td", { text: (citation.doc_title || "") + " (" + (citation.doc_id || "-") + ")" }),
      el("td", { text: page }),
      el("td", { text: (citation.chunk_ids || []).join(", ") }),
    ]));
  }
  table.appendChild(tbody);
  body.appendChild(table);
}

//----------------------------------------------------------------------
// 탭 : 근거 (T013) => 순위 · doc · page · score · 글 앞 300자, 원문이 기록 안 됐으면 '기록 안 됨'
//----------------------------------------------------------------------
function renderEvidenceTab(body, detail) {
  const evidence = detail.evidence || { rows: [], raw_recorded: false };
  const rows = evidence.rows || [];

  // 1) 안내 한 줄
  if (rows.length === 0) {
    body.appendChild(el("p", { className: "empty", text: "근거 기록 없음" }));
    return;
  }
  if (evidence.raw_recorded) {
    body.appendChild(el("p", { className: "note", text: "근거 " + rows.length + "개 — 원문 앞 " + EVIDENCE_HEAD_CHARS + "자 (level=full 기록)" }));
  } else {
    const docIds = [];
    for (const row of rows) {
      if (row.doc_id && docIds.indexOf(row.doc_id) < 0) {
        docIds.push(row.doc_id);
      }
    }
    body.appendChild(el("p", { className: "note",
      text: "근거 " + rows.length + "개 · 문서 " + docIds.length + "개 — 원문 미기록(level=" + (detail.level || "-") +
            "). 원문은 [obs].level = full 일 때만 남습니다 (색인 DB 에서 끌어오지 않음)." }));
  }

  // 2) 표
  const table = el("table", { className: "grid" });
  table.appendChild(el("thead", null, [el("tr", null, [
    el("th", { className: "num", text: "순위" }), el("th", { text: "eid" }), el("th", { text: "문서" }),
    el("th", { className: "num", text: "쪽" }), el("th", { className: "num", text: "점수" }), el("th", { text: "남김 · 인용" }),
    el("th", { text: "글 앞부분" })])]));
  const tbody = el("tbody");
  for (const row of rows) {
    const keepCell = el("td");
    keepCell.appendChild(el("span", { className: row.keep ? "badge yes" : "badge no", text: row.keep ? "남김" : "버림" }));
    if (row.cited) {
      keepCell.appendChild(el("span", { className: "badge yes", text: "인용" }));
    }
    const textCell = el("td", { className: "text" });
    if (typeof row.text === "string") {
      textCell.textContent = row.text;                 // HTML 이 들어 있어도 글자로
    } else {
      textCell.appendChild(notRecorded());
    }
    let docText = row.doc_id || "-";
    if (row.doc_title) {
      docText = row.doc_title + " (" + docText + ")";
    }
    tbody.appendChild(el("tr", null, [
      el("td", { className: "num", text: row.rank }),
      el("td", { text: row.eid || "-" }),
      el("td", { text: docText, title: row.chunk_id }),
      el("td", { className: "num", text: row.page === null || row.page === undefined ? "-" : row.page }),
      el("td", { className: "num", text: formatNumber(row.score, 3) }),
      keepCell,
      textCell,
    ]));
  }
  table.appendChild(tbody);
  body.appendChild(table);
}

//----------------------------------------------------------------------
// 탭 : Verify (문장별 판정)
//----------------------------------------------------------------------
function renderVerifyTab(body, detail) {
  const verify = detail.verify || { recorded: false };
  if (!verify.recorded) {
    body.appendChild(el("p", { className: "empty", text: "Verify 기록 없음 (이 경로에서 Verify 를 안 했거나 level 이 span 을 남기지 않음)" }));
    return;
  }
  body.appendChild(el("p", { text: "판정: " + (verify.verdict || "-") }));
  const table = el("table", { className: "grid" });
  table.appendChild(el("thead", null, [el("tr", null, [
    el("th", { text: "문장" }), el("th", { text: "인용" }), el("th", { className: "num", text: "p" }), el("th", { text: "판정" })])]));
  const tbody = el("tbody");
  for (const sentence of verify.sentences) {
    const okCell = el("td");
    okCell.appendChild(el("span", { className: sentence.ok ? "badge yes" : "badge no", text: sentence.ok ? "통과" : "근거 부족" }));
    tbody.appendChild(el("tr", null, [
      el("td", { className: "text", text: sentence.text || "" }),
      el("td", { text: (sentence.cited || []).join(", ") || "-" }),
      el("td", { className: "num", text: formatNumber(sentence.p, 3) }),
      okCell,
    ]));
  }
  table.appendChild(tbody);
  body.appendChild(table);
}

//----------------------------------------------------------------------
// 탭 : 원문 payload (level=full 일 때만, 14일 보존) — 처음 누를 때 불러옴
//----------------------------------------------------------------------
async function renderPayloadTab(body, detail) {
  const runId = detail.run.run_id;
  let result = state.payloadCache[runId];
  if (!result) {
    body.appendChild(el("p", { className: "note", text: "불러오는 중…" }));
    try {
      result = await apiGet("/api/runs/" + encodeURIComponent(runId) + "/payloads");
      state.payloadCache[runId] = result;
    } catch (error) {
      clear(body);
      body.appendChild(el("p", { className: "empty", text: "원문을 못 불러옴: " + error.message }));
      return;
    }
    // 불러오는 사이 다른 탭이나 다른 run 으로 옮겼으면 그리지 않음 (다른 탭 내용과 섞이지 않게)
    const stillHere = state.activeTab === "payloads" && state.detail && state.detail.run.run_id === runId;
    if (!stillHere) {
      return;
    }
    clear(body);
  }

  // 1) 기록 안 됨 / 만료
  if (!result.recorded) {
    body.appendChild(el("p", { className: "empty",
      text: "기록 안 됨 — 이 run 은 level=" + (result.level || "-") + " 로 기록돼 프롬프트 · 응답 원문이 없습니다 (full 일 때만 남음)." }));
    return;
  }
  if (result.expired) {
    body.appendChild(el("p", { className: "empty", text: "만료됨 — 원문 payload 는 14일만 보존됩니다." }));
    return;
  }

  // 2) payload 마다 프롬프트 · 응답 · thinking
  for (const payload of result.items) {
    body.appendChild(el("h2", { text: (payload.name || "payload") + "  (" + (payload.span_id || "-") + ")" }));
    for (const field of ["prompt", "response", "thinking"]) {
      if (payload[field] === undefined || payload[field] === null || payload[field] === "") {
        continue;
      }
      body.appendChild(el("p", { className: "note", text: field }));
      const text = typeof payload[field] === "string" ? payload[field] : JSON.stringify(payload[field], null, 2);
      body.appendChild(el("pre", { className: "raw", text: text }));
    }
  }
}

//----------------------------------------------------------------------
// 탭 : run 전체 JSON (모르는 필드도 여기서 다 봄 — 스키마가 늘어도 화면을 안 고쳐도 됨)
//----------------------------------------------------------------------
function renderJsonTab(body, detail) {
  body.appendChild(el("pre", { className: "raw", text: JSON.stringify(detail.run, null, 2) }));
}

//----------------------------------------------------------------------
// 지금 탭 그리기
//----------------------------------------------------------------------
function renderTab() {
  const body = document.getElementById("tab-body");
  clear(body);
  for (const button of document.querySelectorAll("#detail-tabs button")) {
    button.classList.toggle("active", button.dataset.tab === state.activeTab);
  }
  const detail = state.detail;
  if (!detail) {
    return;
  }
  //---------------------------------------------------------------
  if (state.activeTab === "answer") {
    renderAnswerTab(body, detail);
  //---------------------------------------------------------------
  } else if (state.activeTab === "evidence") {
    renderEvidenceTab(body, detail);
  //---------------------------------------------------------------
  } else if (state.activeTab === "verify") {
    renderVerifyTab(body, detail);
  //---------------------------------------------------------------
  } else if (state.activeTab === "payloads") {
    renderPayloadTab(body, detail);
  //---------------------------------------------------------------
  } else {
    renderJsonTab(body, detail);
  }
}

//----------------------------------------------------------------------
// run 상세 불러와서 그리기
// -in : runId = 'r_20261218_…'
//----------------------------------------------------------------------
async function loadRun(runId) {
  state.detail = null;
  clear(document.getElementById("run-summary"));
  clear(document.getElementById("timeline"));
  clear(document.getElementById("tab-body"));
  try {
    const detail = await apiGet("/api/runs/" + encodeURIComponent(runId));
    showError("");
    state.detail = detail;
    renderSummary(detail);
    renderTimeline(detail);
    renderTab();
  } catch (error) {
    showError(error.message);
  }
}


//======================================================================
// 3) 단계 지표 (US3)
//======================================================================
async function loadStages() {
  const form = document.getElementById("stage-filter");
  const params = {
    days: form.elements.days.value,
    since: form.elements.since.value,
    until: form.elements.until.value,
  };
  const tbody = document.querySelector("#stage-table tbody");
  try {
    const result = await apiGet("/api/stages", params);
    showError("");
    document.getElementById("stage-range").textContent =
      "기간: " + formatTime(result.since) + " ~ " + formatTime(result.until);
    clear(tbody);
    if (result.rows.length === 0) {
      const emptyRow = el("tr", null, [el("td", { className: "empty", text: "이 기간에 단계 지표가 없습니다 (level=off 이거나 기록 없음)." })]);
      emptyRow.firstChild.colSpan = 7;
      tbody.appendChild(emptyRow);
    }
    for (const row of result.rows) {
      tbody.appendChild(el("tr", null, [
        el("td", { text: row.stage || "-" }),
        el("td", { text: row.name || "-" }),
        el("td", { className: "num", text: row.count.toLocaleString("ko-KR") }),
        el("td", { className: "num", text: formatNumber(row.p50_ms, 1) }),
        el("td", { className: "num", text: formatNumber(row.p95_ms, 1) }),
        el("td", { className: "num", text: formatNumber(row.avg_ms, 1) }),
        el("td", { className: row.errors > 0 ? "num status-error" : "num", text: row.errors }),
      ]));
    }
  } catch (error) {
    showError(error.message);
  }
}


//======================================================================
// 4) 화면 전환 (주소 #)
//======================================================================
function route() {
  const hash = location.hash || "#runs";
  const views = { runs: "view-runs", run: "view-run", stages: "view-stages" };
  let viewName = "runs";
  let runId = "";
  //---------------------------------------------------------------
  if (hash.indexOf("#run/") === 0) {
    viewName = "run";
    runId = decodeURIComponent(hash.substring("#run/".length));
  //---------------------------------------------------------------
  } else if (hash === "#stages") {
    viewName = "stages";
  }

  for (const [name, id] of Object.entries(views)) {
    document.getElementById(id).hidden = name !== viewName;
  }
  document.getElementById("nav-runs").classList.toggle("active", viewName !== "stages");
  document.getElementById("nav-stages").classList.toggle("active", viewName === "stages");

  //---------------------------------------------------------------
  if (viewName === "run") {
    loadRun(runId);
  //---------------------------------------------------------------
  } else if (viewName === "stages") {
    loadStages();
  //---------------------------------------------------------------
  } else {
    loadRuns();
  }
}

//----------------------------------------------------------------------
// 처음 한 번 — 이벤트 걸기 · 연결 확인 · 첫 화면
//----------------------------------------------------------------------
async function start() {
  // 목록 거르기
  document.getElementById("run-filter").addEventListener("submit", function (event) {
    event.preventDefault();
    state.page = 1;
    loadRuns();
  });
  document.getElementById("filter-reset").addEventListener("click", function () {
    document.getElementById("run-filter").reset();
    state.page = 1;
    loadRuns();
  });
  document.getElementById("page-prev").addEventListener("click", function () {
    if (state.page > 1) {
      state.page -= 1;
      loadRuns();
    }
  });
  document.getElementById("page-next").addEventListener("click", function () {
    state.page += 1;
    loadRuns();
  });

  // 상세 탭
  for (const button of document.querySelectorAll("#detail-tabs button")) {
    button.addEventListener("click", function () {
      state.activeTab = button.dataset.tab;
      renderTab();
    });
  }

  // 단계 지표
  document.getElementById("stage-filter").addEventListener("submit", function (event) {
    event.preventDefault();
    loadStages();
  });

  // 연결 상태 → 설정 기본값(줄 수 · 기간) 반영 → 첫 화면
  await loadHealth();
  const sizeSelect = document.getElementById("run-filter").elements.size;
  const sizeText = String(state.size);
  let hasSize = false;
  for (const option of sizeSelect.options) {
    if (option.value === sizeText) {
      hasSize = true;
    }
  }
  if (!hasSize) {
    sizeSelect.appendChild(el("option", { text: sizeText }));
    sizeSelect.lastChild.value = sizeText;
  }
  sizeSelect.value = sizeText;
  document.getElementById("stage-filter").elements.days.value = String(state.stageDays);

  window.addEventListener("hashchange", route);
  route();
}

document.addEventListener("DOMContentLoaded", start);
