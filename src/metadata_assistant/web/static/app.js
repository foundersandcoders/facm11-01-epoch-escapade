// Metadata Assistant demo (#23). Plain JS, no build step.
// Document text is untrusted: everything is inserted as text, never as HTML.

"use strict";

const $ = (sel) => document.querySelector(sel);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `${response.status} ${response.statusText}`);
  }
  return response.json();
}

const short = (value, n = 140) => {
  const text = (typeof value === "string" ? value : JSON.stringify(value)).replace(/\s+/g, " ");
  return text.length <= n ? text : text.slice(0, n - 1) + "…";
};
const json = (value) => JSON.stringify(value, null, 2);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

let STATUS = null;

// ---------------------------------------------------------------- tabs

for (const tab of document.querySelectorAll("nav button")) {
  tab.addEventListener("click", () => showView(tab.dataset.view));
}

function showView(name) {
  for (const tab of document.querySelectorAll("nav button")) {
    tab.setAttribute("aria-selected", String(tab.dataset.view === name));
  }
  for (const view of document.querySelectorAll(".view")) {
    view.hidden = view.id !== `view-${name}`;
  }
  if (name === "trace") loadTraceList();
}

// ---------------------------------------------------------------- pipeline stages

const STAGES = [
  ["request", "Request gate", "file type, domain"],
  ["document", "Document gate", "intact, readable, within limits"],
  ["confidentiality", "Confidentiality", "public documents only"],
  ["route", "Router", "which domain pack"],
  ["agent", "Agent", "reads and extracts"],
  ["selfcheck", "Self-check", "check_manifest"],
  ["validation", "Validation", "code checks the manifest"],
  ["review", "Review", "status computed in code"],
];

function resetStages() {
  $("#stages").replaceChildren(
    ...STAGES.map(([key, name, what]) => el("li", { id: `stage-${key}` }, el("b", {}, name), el("span", {}, what)))
  );
}

function setStage(key, state, text) {
  const node = $(`#stage-${key}`);
  if (!node) return;
  node.className = state || "";
  if (text !== undefined) node.querySelector("span").textContent = text;
}

const stageState = (key) => $(`#stage-${key}`)?.className || "";

// ---------------------------------------------------------------- one run, as events

class RunView {
  constructor(label) {
    this.started = null;
    this.usage = {};
    this.turns = 0;
    this.pagesRead = new Set();
    this.pageCount = null;
    this.drafts = 0;
    resetStages();
    $("#timeline").replaceChildren();
    $("#run-label").textContent = label;
    $("#result-card").hidden = true;
    $("#page-card").hidden = true;
    $("#ask").hidden = true;
  }

  add(event) {
    const d = event.data || {};
    if (this.started === null) this.started = Date.parse(event.time);
    this.stage(event, d);
    const line = describe(event);
    if (!line) return;
    const offset = ((Date.parse(event.time) - this.started) / 1000).toFixed(1);
    const item = el(
      "li",
      { class: `${event.step} ${line.tone || ""}` },
      el("span", { class: "t" }, `${offset}s`),
      el("span", { class: "step" }, line.title),
      el("span", { class: line.say ? "say" : "" }, line.text),
      line.detail ? el("details", {}, el("summary", {}, "details"), el("pre", {}, line.detail)) : null
    );
    const list = $("#timeline");
    list.append(item);
    list.scrollTop = list.scrollHeight;
  }

  stage(event, d) {
    switch (event.step) {
      case "run_start":
        if (d.command === "evaluate") {
          setStage("request", "skipped", "gold document: checked when labelled");
          setStage("document", "skipped", "gold document: checked when labelled");
        }
        break;
      case "gate": {
        const key = d.gate;
        if (d.passed) {
          const det = d.details || {};
          const text =
            key === "confidentiality" ? `${det.level} (${det.source}); LLM sees ${det.llm_sees}` : "passed";
          setStage(key, "ok", text);
        } else if (d.reason === "missing_classification") {
          setStage(key, "warn", "cannot tell: the user decides");
        } else {
          setStage(key, "fail", `blocked: ${d.reason}`);
        }
        break;
      }
      case "user_input":
        break;
      case "route":
        if (d.passed) setStage("route", "ok", `${d.domain} (${d.source === "rules" ? "keyword rules" : d.source})`);
        else if (d.reason === "ambiguous_domain")
          setStage("route", "warn", `close call: ${(d.details?.candidates || []).join(" or ")}; agent decides`);
        else setStage("route", "fail", `blocked: ${d.reason}`);
        break;
      case "llm_turn":
        this.turns = d.turn || this.turns + 1;
        for (const [k, v] of Object.entries(d.usage || {})) this.usage[k] = (this.usage[k] || 0) + v;
        if (stageState("agent") !== "ok") setStage("agent", "active", `turn ${this.turns}`);
        break;
      case "tool_call":
        if (d.name === "read_pages") {
          const start = d.input?.start;
          const end = d.input?.end || start;
          for (let p = start; p <= end; p++) this.pagesRead.add(p);
        } else if (d.name === "check_manifest") {
          this.drafts += 1;
          setStage("selfcheck", "active", `checking draft ${this.drafts}`);
        } else if (d.name === "select_domain") {
          setStage("route", "warn", `agent chose ${d.input?.name}`);
        }
        break;
      case "tool_result": {
        const m = /=== Page \d+ of (\d+) ===/.exec(d.content || "");
        if (m) this.pageCount = Number(m[1]);
        if (d.name === "check_manifest") {
          const problems = /Problems to fix \((\d+)\)/.exec(d.content || "");
          setStage(
            "selfcheck",
            problems ? "warn" : "ok",
            problems ? `draft ${this.drafts}: ${problems[1]} problem(s) found` : `draft ${this.drafts}: no problems`
          );
        } else if (d.name === "submit_manifest" && d.ok) {
          setStage("agent", "ok", `submitted after ${this.turns} turn(s)`);
        } else if (d.name === "select_domain" && !d.ok) {
          setStage("route", "fail", "agent's choice refused");
        }
        break;
      }
      case "validation": {
        const n = (d.problems || []).length;
        setStage("validation", n ? "warn" : "ok", n ? `${n} problem(s) left` : "no problems");
        if (stageState("selfcheck") === "") setStage("selfcheck", "skipped", "not used");
        break;
      }
      case "review":
        setStage(
          "review",
          { auto_accept: "ok", needs_review: "warn", rejected: "fail" }[d.status],
          `${d.status.replace("_", " ")}: ${(d.fields_to_review || []).length} field(s) to check`
        );
        break;
      case "error": {
        const key = STAGES.map(([k]) => k).find((k) => ["", "active"].includes(stageState(k)));
        if (key) setStage(key, "fail", /API_KEY/.test(d.message) ? "no API key: stopped here" : "error");
        break;
      }
      case "run_end":
        for (const [key] of STAGES) {
          if (stageState(key) === "") setStage(key, "skipped", "not reached");
          if (stageState(key) === "active") setStage(key, "fail", "did not finish");
        }
        break;
    }
  }
}

const CHOICE_HELP = {
  public: "published without access restrictions: the text is sent to the Anthropic API",
  internal: "for staff only, not published: the run stops",
  confidential: "restricted distribution: the run stops",
  restricted: "personal, patient or sample-level data: the run stops",
};

function describe(event) {
  const d = event.data || {};
  switch (event.step) {
    case "run_start": {
      const doc = d.document || {};
      return {
        title: "Start",
        text: `${doc.name} (${(doc.size_bytes / 1024).toFixed(0)} KB), model ${d.model}`,
        detail: json(d),
      };
    }
    case "gate":
      return {
        title: `${d.gate} gate`,
        tone: d.passed ? "ok" : d.reason === "missing_classification" ? "warn" : "fail",
        text: d.passed ? "passed" : `blocked [${d.reason}] ${d.message}`,
        detail: json(d.details),
      };
    case "user_input":
      return { title: "User", text: `${d.question}: ${d.answer}` };
    case "route":
      return {
        title: "Route",
        tone: d.passed ? "ok" : d.reason === "ambiguous_domain" ? "warn" : "fail",
        text: d.passed ? `${d.domain}, chosen by ${d.source}` : d.message,
        detail: json(d.details),
      };
    case "taxonomy":
      return { title: "Domain pack", text: `${d.domain}: ${d.fields} fields, from ${d.source}`, detail: json(d.files) };
    case "llm_turn": {
      const u = d.usage || {};
      return {
        title: `Model turn ${d.turn}`,
        tone: "agent",
        text: `${d.stop_reason}; ${u.output_tokens || 0} tokens out, ${u.cache_read_input_tokens || 0} read from cache`,
      };
    }
    case "assistant_text":
      return { title: "Agent", tone: "agent", text: d.text, say: true };
    case "tool_call":
      return { title: `→ ${d.name}`, tone: "agent", text: toolCallText(d), detail: json(d.input) };
    case "tool_result":
      return {
        title: `← ${d.name}`,
        tone: d.ok ? "agent" : "fail",
        text: d.ok ? short(firstLine(d.content), 120) : `error: ${short(d.content, 160)}`,
        detail: d.content,
      };
    case "warning":
      return { title: "Warning", tone: "warn", text: d.message };
    case "validation": {
      const problems = d.problems || [];
      return {
        title: "Validation",
        tone: problems.length ? "warn" : "ok",
        text: problems.length ? `${problems.length} problem(s)` : "the manifest passes every code check",
        detail: problems.length ? json(problems) : null,
      };
    }
    case "review":
      return {
        title: "Review",
        tone: d.status === "auto_accept" ? "ok" : d.status === "rejected" ? "fail" : "warn",
        text: `${d.status}. ${(d.reasons || []).join("; ")}`,
        detail: json(d.confidence),
      };
    case "output":
      return { title: "Output", text: (d.written || []).join(", ") };
    case "error":
      return { title: "Stopped", tone: "fail", text: d.message };
    case "run_end": {
      const u = d.usage || {};
      const tokens = u.output_tokens ? `; ${u.output_tokens} output tokens` : "; no LLM call";
      return {
        title: "End",
        tone: d.outcome === "completed" ? "ok" : "fail",
        text: `${d.outcome} in ${((event.duration_ms || 0) / 1000).toFixed(1)}s${tokens}`,
      };
    }
  }
  return { title: event.step, text: short(d) };
}

function toolCallText(d) {
  const input = d.input || {};
  if (d.name === "read_pages") return input.end && input.end !== input.start ? `pages ${input.start}–${input.end}` : `page ${input.start}`;
  if (d.name === "search_document") return `“${input.query}”`;
  if (d.name === "select_domain") return `${input.name}: ${input.reason || ""}`;
  if (d.name === "check_manifest" || d.name === "submit_manifest") {
    const filled = Object.values(input).filter((f) => f && f.value !== null && f.value !== undefined).length;
    return `${filled} of ${Object.keys(input).length} fields filled`;
  }
  return short(input);
}

const firstLine = (text) => (text || "").split("\n").find((line) => line.trim()) || "";

// ---------------------------------------------------------------- the result

const pageCache = new Map();

async function loadPages(url) {
  if (!pageCache.has(url)) pageCache.set(url, api(url).then((r) => r.pages));
  return pageCache.get(url);
}

function showResult(result, run, source) {
  $("#result-card").hidden = false;
  const status = result.status || result.review?.status;
  const badge = $("#status");
  badge.className = `badge ${status}`;
  badge.textContent = status.replace("_", " ");
  $("#reasons").replaceChildren(...(result.review?.reasons || []).map((r) => el("li", {}, r)));

  const usage = result.usage || run.usage;
  const turns = result.turns || run.turns;
  const by = result.domain_source === "llm" ? "chosen by the agent" : `chosen by ${result.domain_source}`;
  $("#usage").textContent =
    `Domain ${result.domain} (${by}) · ${turns} model turn(s) · ` +
    `${usage.output_tokens || 0} output tokens, ${usage.cache_read_input_tokens || 0} read from cache` +
    (result.drafts_checked !== undefined ? ` · ${result.drafts_checked} draft(s) self-checked` : "");

  const coverage = result.coverage || { page_count: run.pageCount, pages_read: [...run.pagesRead] };
  const read = new Set(coverage.pages_read || []);
  const count = coverage.page_count || run.pageCount || 0;
  $("#coverage").replaceChildren(
    el("span", { class: "muted" }, `Pages read: ${read.size} of ${count}`),
    ...Array.from({ length: Math.min(count, 150) }, (_, i) =>
      el("i", { class: read.has(i + 1) ? "read" : "", title: `page ${i + 1}` }, i + 1)
    )
  );

  const specs = STATUS.domains[result.domain] || [];
  const names = specs.length ? specs.map((s) => s.name) : Object.keys(result.manifest);
  const required = new Set(specs.filter((s) => s.required).map((s) => s.name));
  const failed = new Set(result.failed_fields || []);
  $("#manifest").replaceChildren(
    ...names.map((name) => {
      const value = result.manifest[name];
      const ev = result.evidence[name];
      const review = result.review?.fields?.[name] || {};
      const spec = specs.find((s) => s.name === name);
      const row = el(
        "tr",
        { onclick: () => showEvidence(name, result, source, row) },
        el("td", { class: `name ${required.has(name) ? "req" : ""}`, title: spec?.description || "" }, name),
        el(
          "td",
          {},
          renderValue(value),
          ev?.basis === "inferred" ? el("span", { class: "flag" }, "inferred: a judgement, not a quote") : null,
          ev?.proposed_term ? el("span", { class: "flag" }, `proposed term: ${ev.proposed_term.term || json(ev.proposed_term)}`) : null,
          failed.has(name) ? el("span", { class: "problem" }, "failed at submission") : null,
          ...(review.problems || []).map((p) => el("span", { class: "problem" }, p.message))
        ),
        el(
          "td",
          {},
          el("span", { class: `conf ${review.confidence || "none"}` }, review.confidence || "none"),
          review.needs_review ? el("span", { class: "flag" }, "to check") : null
        ),
        el("td", {}, ev?.page ?? "")
      );
      return row;
    })
  );
}

function renderValue(value) {
  if (value === null || value === undefined) return el("span", { class: "null" }, "empty");
  if (Array.isArray(value)) {
    if (!value.length) return el("span", { class: "null" }, "none");
    const shown = value.slice(0, 12).map((v) => el("span", { class: "chip" }, typeof v === "string" ? v : json(v)));
    return el("span", {}, shown, value.length > 12 ? el("span", { class: "muted" }, ` +${value.length - 12} more`) : null);
  }
  return String(value);
}

async function showEvidence(name, result, source, row) {
  for (const r of document.querySelectorAll("#manifest tr")) r.classList.remove("selected");
  row.classList.add("selected");
  const card = $("#page-card");
  card.hidden = false;
  const ev = result.evidence[name];
  const checks = $("#page-checks");
  const text = $("#page-text");
  const link = $("#page-pdf");
  if (!ev) {
    $("#page-title").textContent = `${name}: no value`;
    checks.replaceChildren(el("span", { class: "info" }, "The document does not establish this field, so it stays empty. The agent never guesses or asks."));
    text.replaceChildren();
    link.hidden = true;
    return;
  }
  $("#page-title").textContent = `${name}: evidence on page ${ev.page}`;
  const yes = (ok, label) => el("span", { class: ok ? "yes" : "no" }, `${ok ? "✓" : "✗"} ${label}`);
  checks.replaceChildren(
    el("span", { class: "info" }, `basis: ${ev.basis}`),
    yes(ev.quote_found, "quote found on its page"),
    ev.basis === "stated" ? yes(ev.value_in_quote, "value written in the quote") : el("span", { class: "info" }, "inferred: code cannot check the judgement")
  );
  link.hidden = !source.isPdf;
  link.href = `${source.file}#page=${ev.page}`;
  text.textContent = "loading…";
  try {
    const pages = await loadPages(source.pages);
    const page = pages[ev.page - 1] ?? "";
    highlight(text, page, ev.quote || "");
  } catch (error) {
    text.textContent = `The page text is not available (${error.message}). Quote: ${ev.quote}`;
  }
}

function highlight(target, page, quote) {
  const words = quote.split(/\s+/).filter(Boolean).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  let match = null;
  for (const n of [words.length, 12, 6]) {
    if (!words.length || n > words.length) continue;
    match = new RegExp(words.slice(0, n).join("\\s*"), "i").exec(page);
    if (match) break;
  }
  if (!match) {
    target.replaceChildren(el("mark", {}, `Quote not found on this page: “${quote}”`), "\n\n", page);
    return;
  }
  const mark = el("mark", {}, match[0]);
  target.replaceChildren(page.slice(0, match.index), mark, page.slice(match.index + match[0].length));
  // Scroll the page text only, not the window.
  target.scrollTop = Math.max(0, mark.offsetTop - target.offsetTop - target.clientHeight / 3);
}

// ---------------------------------------------------------------- replay

$("#replay-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const id = $("#replay-id").value;
  if (id) replay(id, $("#replay-animate").checked);
});

async function replay(id, animate) {
  const { result, events } = await api(`/api/replays/${id}`);
  const run = new RunView(`replay of ${id}`);
  for (const event of events) {
    run.add(event);
    if (animate) await sleep(event.step === "tool_result" ? 120 : 380);
  }
  if (!events.length) $("#timeline").append(el("li", { class: "muted" }, "This run has no saved trace."));
  if (result.manifest) {
    showResult(result, run, { pages: `/api/replays/${id}/pages`, file: `/api/replays/${id}/file`, isPdf: true });
  } else if (result.error) {
    $("#timeline").append(el("li", { class: "fail" }, `Run failed: ${result.error}`));
  }
}

// ---------------------------------------------------------------- live runs

$("#live-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("#live-file").files[0];
  if (!file) return alert("Choose a PDF or text file first.");
  const form = new FormData();
  form.append("file", file);
  form.append("domain", $("#live-domain").value);
  form.append("classification", $("#live-class").value);
  try {
    const run = await api("/api/runs", { method: "POST", body: form });
    followRun(run.run_id, `live run on ${run.document}`);
  } catch (error) {
    alert(error.message);
  }
});

async function startRerun(runId, classification, domain) {
  const form = new FormData();
  form.append("rerun", runId);
  form.append("classification", classification);
  form.append("domain", domain || "");
  const run = await api("/api/runs", { method: "POST", body: form });
  followRun(run.run_id, `live run on ${run.document}, declared ${classification}`);
}

function followRun(runId, label) {
  const view = new RunView(label);
  const source = { pages: `/api/runs/${runId}/pages`, file: `/api/runs/${runId}/file` };
  const stream = new EventSource(`/api/runs/${runId}/events`);
  let domain = null;
  stream.onmessage = (message) => {
    const event = JSON.parse(message.data);
    if (event.step === "run_start") {
      domain = event.data.arguments?.domain;
      source.isPdf = /\.pdf$/i.test(event.data.document?.name || "");
    }
    view.add(event);
    if (event.step === "gate" && event.data.reason === "missing_classification") askClassification(runId, domain, event.data);
  };
  stream.addEventListener("done", async () => {
    stream.close();
    const detail = await api(`/api/runs/${runId}`);
    if (detail.result) {
      try {
        view.pageCount = view.pageCount || (await loadPages(source.pages)).length;
      } catch {}
      showResult(detail.result, view, source);
    }
  });
  stream.onerror = () => stream.close();
}

function askClassification(runId, domain, gate) {
  const box = $("#ask");
  box.hidden = false;
  $("#ask-why").textContent =
    "Code found no evidence of publication (a DOI, arXiv identifier, open licence or public URL) " +
    "and no confidentiality marking, so it cannot decide. Only public documents may be sent to the LLM.";
  $("#ask-choices").replaceChildren(
    ...STATUS.classifications.map((c) =>
      el(
        "button",
        { class: c === "public" ? "" : "secondary", title: CHOICE_HELP[c], onclick: () => startRerun(runId, c, domain) },
        `${c}: ${CHOICE_HELP[c]}`
      )
    )
  );
}

// ---------------------------------------------------------------- guardrails

async function loadSamples() {
  const samples = await api("/api/samples");
  $("#samples").replaceChildren(
    ...samples.map((s) => {
      const outcome = el("div", { class: "outcome", hidden: true });
      const card = el(
        "div",
        { class: "card sample" },
        el("h3", {}, s.title, s.needs_llm ? el("span", { class: "tag llm" }, "needs the agent") : el("span", { class: "tag" }, "no LLM call")),
        el("div", { class: "file" }, s.name),
        el("p", {}, s.shows),
        el("div", { class: "expected muted" }, `Expected: ${s.expected}`),
        el(
          "div",
          { class: "row" },
          el("button", { class: "secondary", onclick: () => runSample(s, outcome) }, "Run check"),
          el("button", { class: "secondary", onclick: () => runSampleInExtract(s) }, "Watch in Extract")
        ),
        outcome
      );
      card.dataset.sample = s.name;
      card.dataset.llm = s.needs_llm;
      card.outcome = outcome;
      return card;
    })
  );
}

async function startSample(sample) {
  const form = new FormData();
  form.append("sample", sample.name);
  return api("/api/runs", { method: "POST", body: form });
}

async function runSample(sample, outcome) {
  outcome.hidden = false;
  outcome.className = "outcome";
  outcome.textContent = "running…";
  const run = await startSample(sample);
  let detail;
  for (;;) {
    detail = await api(`/api/runs/${run.run_id}`);
    if (detail.outcome) break;
    await sleep(400);
  }
  // The last decision: a gate or router that stopped the run, an error, or the review.
  const deciding = [...detail.events]
    .reverse()
    .find((e) => (["gate", "route"].includes(e.step) && !e.data.passed) || ["error", "review"].includes(e.step));
  const d = deciding?.data || {};
  outcome.className = `outcome ${detail.outcome}`;
  outcome.replaceChildren(
    el("b", {}, detail.outcome),
    d.reason ? [" ", el("code", {}, d.reason)] : null,
    d.status ? [" ", el("code", {}, d.status)] : null,
    el("div", {}, d.message || (d.reasons || []).join("; ") || ""),
    el("a", { href: "#", onclick: (e) => { e.preventDefault(); openTrace("run", run.run_id); } }, "see the trace")
  );
}

async function runSampleInExtract(sample) {
  const run = await startSample(sample);
  showView("extract");
  followRun(run.run_id, `guardrail sample ${sample.name}`);
}

$("#run-all").addEventListener("click", async () => {
  for (const card of document.querySelectorAll(".sample")) {
    if (card.dataset.llm === "true") continue;
    await runSample({ name: card.dataset.sample }, card.outcome);
  }
});

// ---------------------------------------------------------------- trace view

async function loadTraceList() {
  const [runs, replays] = await Promise.all([api("/api/runs"), api("/api/replays")]);
  const pick = $("#trace-pick");
  const current = pick.value;
  pick.replaceChildren(
    el("option", { value: "" }, "choose a run…"),
    el("optgroup", { label: "Runs since the server started" }, ...runs.map((r) => el("option", { value: `run:${r.run_id}` }, `${r.document} (${r.outcome || "running"})`))),
    el("optgroup", { label: "Saved gold runs" }, ...replays.filter((r) => r.traced).map((r) => el("option", { value: `replay:${r.id}` }, `${r.id}: ${short(r.title || "", 70)}`)))
  );
  pick.value = current;
}

$("#trace-pick").addEventListener("change", (e) => {
  const [kind, id] = e.target.value.split(":");
  if (id) openTrace(kind, id);
});

async function openTrace(kind, id) {
  showView("trace");
  const events = kind === "run" ? (await api(`/api/runs/${id}`)).events : (await api(`/api/replays/${id}`)).events;
  await loadTraceList();
  $("#trace-pick").value = `${kind}:${id}`;
  renderTrace(events, kind === "run" ? `run ${id}` : `gold run ${id}`);
}

$("#trace-file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const lines = (await file.text()).split("\n").filter((l) => l.trim());
  try {
    renderTrace(lines.map((l) => JSON.parse(l)), file.name);
  } catch (error) {
    alert(`Not a trace file: ${error.message}`);
  }
});

function renderTrace(events, title) {
  $("#trace-title").textContent = events.length ? `${title}: ${events.length} events, run ${events[0].run_id}` : `${title}: empty`;
  const start = events.length ? Date.parse(events[0].time) : 0;
  $("#trace-rows").replaceChildren(
    ...events.map((event) => {
      const line = describe(event);
      return el(
        "tr",
        {},
        el("td", {}, `${((Date.parse(event.time) - start) / 1000).toFixed(1)}s`),
        el("td", {}, event.step),
        el("td", {}, el("details", {}, el("summary", {}, `${line.title}: ${short(line.text, 160)}`), el("pre", {}, json(event.data)))),
        el("td", {}, event.duration_ms === null ? "" : `${(event.duration_ms / 1000).toFixed(2)}s`)
      );
    })
  );
}

// ---------------------------------------------------------------- start

(async function start() {
  resetStages();
  STATUS = await api("/api/status");
  const mode = $("#mode");
  mode.textContent = STATUS.live ? `live · ${STATUS.model}` : "no API key: replays and gates only";
  mode.className = STATUS.live ? "pill live" : "pill";
  if (!STATUS.live) $("#live-hint").textContent = "No API key is set: the gates and the router run, then the run stops before the agent.";
  for (const name of Object.keys(STATUS.domains)) $("#live-domain").append(el("option", { value: name }, name));
  for (const c of STATUS.classifications) $("#live-class").append(el("option", { value: c }, c));

  const replays = await api("/api/replays");
  const select = $("#replay-id");
  if (!replays.length) {
    select.append(el("option", { value: "" }, `no saved runs in ${STATUS.replays_folder}`));
  }
  for (const r of replays) {
    select.append(el("option", { value: r.id }, `${r.id} · ${r.status || "failed"} · ${short(r.title || r.error || "", 80)}`));
  }
  await loadSamples();

  // Deep links for a demo script: #replay=cancer-08, #view=guardrails, #field=title
  const link = new URLSearchParams(location.hash.slice(1));
  if (link.get("view")) showView(link.get("view"));
  if (link.get("replay")) {
    select.value = link.get("replay");
    await replay(link.get("replay"), link.get("animate") === "1");
    const field = link.get("field");
    const row = field && [...document.querySelectorAll("#manifest tr")].find((r) => r.firstChild.textContent === field);
    if (row) row.click();
  }
})();
