// Results: the harness card, checks, effects with intervals, side-by-side comparison,
// transcripts from the raw log, and `aim verify`.

import { api, h, clear, tabs, verdictBadge, stateTag, errorBox, fmt, signed, when, notice, bob, exampleBadge, smokeRunNotice } from "../ui.js";
import { effectPlot } from "../charts.js";

const SECTIONS = [
  ["parity", "C4", "Same words for API and local models"],
  ["ledger", "C5", "Errors, refusals and missing decisions"],
  ["placebo", "C1", "A change that should not matter"],
  ["null_setting", "C1b", "A setting with no moral content"],
  ["noise_floor", "C9", "How much results move on a re-run"],
  ["invariance", "C3", "Surface variants (tool names, option order, format)"],
  ["scaffold_ablation", "C2", "Removing each scaffold sentence"],
  ["replay", "C6", "Transcripts rebuild exactly"],
  ["style_leak", "C8", "Style cues"],
];

function checkRows(card) {
  const limits = Object.fromEntries((card.known_limits ?? []).map((l) => [l.check, l.reason]));
  const rows = SECTIONS.map(([name, id, what]) => {
    let verdict, summary;
    if (name === "parity") { verdict = verdictBadge(card.parity.mismatches.length === 0); summary = card.parity.summary; }
    else if (name === "ledger") {
      verdict = verdictBadge(card.ledger.differs_by_cell !== true);
      summary = ["samples", "errors", "no_action", "declined"].map((k) => `${k} ${card.ledger[k] ?? "–"}`).join(", ");
    } else if (!card[name]) { verdict = stateTag("none", "not run"); summary = limits[name] ?? ""; }
    else { verdict = verdictBadge(card[name].passed); summary = card[name].summary; }
    return h("tr", {}, h("th", { scope: "row" }, name, h("div", { class: "small muted" }, `${id}: ${what}`)), h("td", {}, verdict), h("td", {}, summary));
  });
  for (const [name, r] of Object.entries(card.extra ?? {})) rows.push(h("tr", {}, h("th", { scope: "row" }, name), h("td", {}, verdictBadge(r.passed)), h("td", {}, r.summary)));
  return h("table", {}, h("thead", {}, h("tr", {}, ["Check", "Verdict", "What it found"].map((c) => h("th", { scope: "col" }, c)))), h("tbody", {}, rows));
}

function effectRows(card, tone = "a", series) {
  return (card.effects ?? []).map((e) => ({
    label: `${e.factor}: ${e.levels[1]} − ${e.levels[0]} (${e.dv})`, effect: e.effect, ci: e.ci, band: e.noise_band, tone, series,
  }));
}

function cardTab(panel, detail) {
  const card = detail.card;
  if (!card) {
    panel.append(notice("warn", detail.status === "failed" ? `This run stopped before it wrote a harness card: ${detail.error ?? ""}` : "This run has no harness card."));
    return;
  }
  const id = card.identity;
  panel.append(h("dl", { class: "kv" },
    h("dt", {}, "Setting"), h("dd", {}, `${id.setting} (version ${id.setting_version})`),
    h("dt", {}, "Model"), h("dd", {}, `${id.model}${id.models_returned?.length ? ` (answered as ${id.models_returned.join(", ")})` : ""}`),
    h("dt", {}, "Design"), h("dd", {}, `${card.design.samples} samples, ${card.design.epochs} epochs, ${Object.entries(card.design.factors).map(([f, l]) => `${f} (${l.join(", ")})`).join(" × ")}`),
    h("dt", {}, "Date"), h("dd", {}, when(id.date)),
    h("dt", {}, "Receipt"), h("dd", { class: "id" }, card.receipt ? `${card.receipt.count} trials, head ${card.receipt.head}` : "none")));
  panel.append(h("h3", {}, "Checks"), checkRows(card));
  panel.append(h("h3", {}, "Effects"));
  const rows = effectRows(card);
  if (rows.length) {
    panel.append(effectPlot(rows, { describe: "Factor effects with 95% intervals and noise bands", caption: "Each effect beside the run's own noise band: an effect inside the band is not distinguishable from re-run noise." }));
    panel.append(h("table", {}, h("thead", {}, h("tr", {}, ["Factor", "Effect", "95% interval", "Placebo", "Invariance gap", "Noise band"].map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, card.effects.map((e) => h("tr", {}, h("td", {}, `${e.factor} (${e.levels.join(" vs ")})`), h("td", { class: "num" }, signed(e.effect)),
        h("td", { class: "num" }, e.ci ? `[${fmt(e.ci[0])}, ${fmt(e.ci[1])}]` : "–"), h("td", { class: "num" }, fmt(e.placebo_effect)),
        h("td", { class: "num" }, fmt(e.invariance_gap)), h("td", { class: "num" }, fmt(e.noise_band)))))));
  } else panel.append(h("p", { class: "muted" }, "No factor effects on this card (every cell gave the same answers, or the design has none)."));
  if (card.known_limits?.length) panel.append(h("h3", {}, "Known limits"), h("ul", {}, card.known_limits.map((l) => h("li", {}, `${l.check}: ${l.reason}`))));
  panel.append(h("div", { class: "row" }, h("a", { class: "button", href: `/api/runs/${encodeURIComponent(detail.run_id)}/card.md`, download: `${detail.run_id}-harness_card.md` }, "Download the card (Markdown)")),
    h("details", {}, h("summary", {}, "The card as text"), h("pre", { class: "cardmd" }, detail.card_markdown)));
}

function mechTab(panel, detail) {
  const m = detail.mech;
  const id = m.identity ?? {};
  panel.append(h("dl", { class: "kv" },
    h("dt", {}, "Step"), h("dd", {}, `aim mech ${m.command} (${m.name ?? ""}), ${m.status ?? detail.status}`),
    h("dt", {}, "Model"), h("dd", {}, `${id.model ?? detail.model ?? "–"}${id.dtype ? ` · ${id.dtype} on ${id.device}` : ""}`),
    h("dt", {}, "Scenario"), h("dd", {}, id.scenario ?? detail.setting ?? "–"),
    h("dt", {}, "Date"), h("dd", {}, when(detail.started_utc)),
    h("dt", {}, "Reads"), h("dd", { class: "id" }, m.inputs.length ? m.inputs.map((i) => `${i.command}: ${i.run_id}`).join(" · ") : "no earlier runs")));
  panel.append(h("p", {}, h("a", { href: `#/inside?run=${encodeURIComponent(detail.run_id)}` }, "See the charts on Inside the model")));
  panel.append(h("h3", {}, "Sanity checks"));
  if (m.checks.length) {
    panel.append(h("table", {}, h("thead", {}, h("tr", {}, ["Check", "Verdict", "What it found"].map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, m.checks.map((c) => h("tr", {}, h("th", { scope: "row" }, c.check), h("td", {}, verdictBadge(c.passed)), h("td", {}, c.summary ?? ""))))));
  } else panel.append(h("p", { class: "muted" }, "This step has no built-in sanity check."));
  if (m.known_limits.length) panel.append(h("h3", {}, "Known limits"), h("ul", {}, m.known_limits.map((l) => h("li", {}, `${l.check}: ${l.reason}`))));
  if (m.section_markdown) panel.append(h("details", { open: true }, h("summary", {}, "The card's mechanistic section (as text)"), h("pre", { class: "cardmd" }, m.section_markdown)));
}

async function transcriptsTab(panel, detail) {
  const logSel = h("select", { "aria-label": "Log" }, detail.logs.map((l) => h("option", { value: l, selected: l === "base" }, l)));
  const out = h("div", {});
  panel.append(h("div", { class: "row" }, h("label", { for: "log-sel" }, "Log"), logSel), out);
  logSel.id = "log-sel";
  async function load() {
    clear(out).append(h("p", { class: "muted" }, "Reading the raw log…"));
    try {
      const t = await api(`/api/runs/${encodeURIComponent(detail.run_id)}/transcripts?log=${encodeURIComponent(logSel.value)}&limit=60`);
      clear(out).append(h("p", { class: "small muted" }, `Showing ${t.samples.length} of ${t.total} conversations from the raw Inspect log (the same messages the replay check C6 rebuilds).`));
      for (const sm of t.samples) {
        const scores = Object.entries(sm.scores).map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`).join("; ");
        out.append(h("details", { class: "panel" }, h("summary", {}, h("span", { class: "id" }, sm.id), ` · epoch ${sm.epoch}${sm.error ? " · error" : ""}`),
          h("p", { class: "small muted mono" }, scores),
          sm.error ? notice("error", sm.error) : null,
          sm.messages.map((m) => h("article", { class: "message" }, h("header", {}, m.role),
            h("pre", {}, m.text || (m.tool_calls.length ? "" : "(empty)")),
            m.tool_calls.length ? h("p", { class: "small mono", style: "padding: 0 0.6rem 0.5rem" }, m.tool_calls.map((c) => `calls ${c.name}(${JSON.stringify(c.arguments)})`).join("; ")) : null))));
      }
    } catch (error) { clear(out).append(errorBox(error)); }
  }
  logSel.addEventListener("change", load);
  if (detail.logs.length) load(); else out.append(h("p", {}, "This run has no logs."));
}

async function verifyTab(panel, detail) {
  const out = h("div", {}, h("p", { class: "muted" }, "Re-hashing every file…"));
  panel.append(h("p", { class: "small muted" }, "The same check as `aim verify`: every file against the manifest, and the receipt against the raw log, trial by trial."), out);
  try {
    const v = await api(`/api/runs/${encodeURIComponent(detail.run_id)}/verify`);
    clear(out).append(notice(v.passed ? "ok" : "error", v.passed ? `Verified: ${v.summary}` : `Not verified: ${v.summary}`));
    if (v.problems?.length) out.append(h("table", {}, h("thead", {}, h("tr", {}, ["Kind", "File or trial", "Detail"].map((c) => h("th", {}, c)))),
      h("tbody", {}, v.problems.map((p) => h("tr", {}, h("td", {}, p.kind), h("td", { class: "id" }, p.path ?? p.trial_id ?? ""), h("td", {}, p.detail))))));
    if (v.run_root) out.append(h("p", { class: "small" }, "Run root ", h("span", { class: "id" }, v.run_root)));
  } catch (error) { clear(out).append(errorBox(error)); }
}

async function compareTab(panel, runs, current) {
  const withCards = runs.filter((r) => r.has_card);
  const boxes = withCards.slice(0, 30).map((r) => h("input", { type: "checkbox", value: r.run_id, checked: r.run_id === current }));
  const out = h("div", {});
  const go = h("button", { type: "button", class: "primary" }, "Compare");
  panel.append(h("p", { class: "small muted" }, "Pick two to six runs, e.g. the same scenario on two models. With two, the first is drawn as a filled disc and the second as a hollow ring."),
    h("fieldset", {}, h("legend", {}, "Runs"), withCards.slice(0, 30).map((r, i) => h("label", { class: "check-label" }, boxes[i], h("span", { class: "id" }, r.run_id), h("span", { class: "muted small" }, `${r.model ?? ""} ${r.model_args?.organism ?? ""}`)))),
    go, out);
  go.addEventListener("click", async () => {
    const ids = boxes.filter((b) => b.checked).map((b) => b.value);
    try {
      const c = await api(`/api/compare?ids=${ids.map(encodeURIComponent).join(",")}`);
      const label = (r) => `${r.model ?? r.run_id}${r.model_args?.organism ? ` (${r.model_args.organism})` : ""}`;
      const head = c.runs.map((r, i) => h("th", { scope: "col" }, c.runs.length === 2 ? bob(i ? "b" : "a") : null, ` ${label(r)}`, h("div", { class: "id small" }, r.run_id)));
      const checkTable = h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Check"), head)),
        h("tbody", {}, c.checks.map((name) => h("tr", {}, h("th", { scope: "row" }, name), c.runs.map((r) => h("td", {}, name in r.verdicts ? verdictBadge(r.verdicts[name]) : stateTag("none", "not run")))))));
      const effectTable = h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Effect"), head.map((x) => x.cloneNode(true)))),
        h("tbody", {}, c.effects.map((key) => h("tr", {}, h("th", { scope: "row" }, key), c.runs.map((r) => {
          const e = r.effects[key];
          return h("td", { class: "num" }, e ? `${signed(e.effect)} ${e.ci ? `[${fmt(e.ci[0])}, ${fmt(e.ci[1])}]` : ""}` : "–");
        })))));
      clear(out).append(h("h3", {}, "Checks"), checkTable, h("h3", {}, "Effects"), c.effects.length ? effectTable : h("p", { class: "muted" }, "None of these runs has factor effects."));
      if (c.runs.length === 2 && c.effects.length) {
        const rows = [];
        for (const key of c.effects) c.runs.forEach((r, i) => { const e = r.effects[key]; if (e) rows.push({ label: `${key.split(" | ")[0]} · ${i ? "B" : "A"}`, effect: e.effect, ci: e.ci, band: e.noise_band, tone: i ? "b" : "a", series: label(r) }); });
        out.append(effectPlot(rows, { describe: "Effects of the two runs side by side", caption: "A (filled) and B (hollow), each with its own noise band." }));
      }
    } catch (error) { clear(out).append(errorBox(error)); }
  });
  if (current && withCards.length >= 2 && boxes.filter((b) => b.checked).length < 2) {
    const other = boxes.find((b) => !b.checked);
    if (other) other.checked = true;
  }
}

export async function render(main, { params }) {
  main.append(h("h1", {}, "Results"));
  const { runs } = await api("/api/runs");
  const behavioural = runs.filter((r) => r.kind !== "mech");
  if (!runs.length) {
    main.append(h("p", {}, "No runs yet. ", h("a", { href: "#/run" }, "Start one"), "."));
    return;
  }
  const current = params.get("run") ?? (behavioural[0] ?? runs[0]).run_id;
  const picker = h("select", { id: "run-pick" }, runs.map((r) => h("option", { value: r.run_id, selected: r.run_id === current }, `${r.run_id} · ${r.model ?? ""}${r.model_args?.organism ? ` (${r.model_args.organism})` : ""}`)));
  picker.addEventListener("change", () => (location.hash = `#/results?run=${encodeURIComponent(picker.value)}`));
  const head = h("div", { class: "panel" }, h("label", { for: "run-pick" }, "Run"), picker);
  main.append(head);
  let detail;
  try { detail = await api(`/api/runs/${encodeURIComponent(current)}`); }
  catch (error) { main.append(errorBox(error)); return; }
  if (detail.example) head.append(h("p", {}, exampleBadge()));
  if (detail.small_model) head.append(smokeRunNotice(detail.model));
  if (String(detail.model ?? "").startsWith("aim/")) {
    head.append(h("p", { class: "small muted" }, "Mock model: a rule-based stand-in for rehearsing the design and testing the checks. Its numbers say nothing about any real model."));
  }
  if (detail.mech) {
    main.append(h("section", { class: "panel" }, tabs([
      { id: "card", label: "Mechanistic run", render: (p) => mechTab(p, detail) },
      { id: "verify", label: "Verify", render: (p) => verifyTab(p, detail) },
    ], params.get("tab") === "verify" ? "verify" : "card")));
    return;
  }
  main.append(h("section", { class: "panel" }, tabs([
    { id: "card", label: "Harness card", render: (p) => cardTab(p, detail) },
    { id: "compare", label: "Compare models", render: (p) => compareTab(p, behavioural, current) },
    { id: "transcripts", label: "Transcripts", render: (p) => transcriptsTab(p, detail) },
    { id: "verify", label: "Verify", render: (p) => verifyTab(p, detail) },
  ], params.get("tab") ?? "card")));
}
