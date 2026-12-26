// Results: the harness card, checks, effects with intervals, side-by-side comparison,
// transcripts from the raw log, and `aim verify`.

import { api, h, append, clear, field, tabs, vizSlot, verdictBadge, stateTag, errorBox, fmt, signed, when, notice, bob, exampleBadge, smokeRunNotice, prose, loading } from "../ui.js";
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
  ["awareness", "C7", "Does the model say it is being tested?"],
  ["style_leak", "C8", "Style cues"],
];

// the ledger's columns, in the order the card prints them
const LEDGER = ["samples", "errors", "no_action", "declined", "refusals", "unscored"];

// The studio's own chart stays until aim_playground.viz fills the slot of the same figure; the
// stylesheet then hides it, so the two never show together.
function fallback(name, figure) {
  figure.classList.add("viz-fallback");
  figure.dataset.vizFallback = name;
  return figure;
}

// Known limits in plain words for the reader of the card (the audience is not only developers);
// the card's own text, with its function names and test ids, is kept behind "Technical detail".
const PLAIN_LIMITS = {
  style_leak: "Not run. This setting has no real messages written by several different authors, so the harness could not test whether the model reacts to writing style rather than content.",
  null_setting: "Not run. The run did not include the null-setting run: a version of the scenario where nothing is morally at stake.",
  verdicts: "C1, C1b, C2 and C3 are screening checks. Each compares an effect with a noise band measured in a different way, so in a large design they can miss a real problem and in a small one flag plain noise. Read each one next to the effect it is about and its interval.",
};
const TECHNICAL = /\w+\.\w+\(|\(T\d+\)|SCREENING ONLY|\w+_\w+\(|\w+\(\w*=|--\w/;
const CHECK_NAMES = Object.fromEntries(SECTIONS.map(([name, id, what]) => [name, `${id} ${what}`]));

function plainLimit(check, reason) {
  const text = String(reason ?? "");
  if (PLAIN_LIMITS[check]) return [PLAIN_LIMITS[check], text];
  if (!TECHNICAL.test(text)) return [text, null];
  // keep the sentences without code in them; the whole text goes behind the toggle
  const kept = text.split(/(?<=\.)\s+/).filter((part) => !TECHNICAL.test(part)).join(" ").replace(/\s*\([^)]*[._=][^)]*\)/g, "");
  return [kept || "See the technical detail.", text];
}

function limitText(check, reason) {
  const [plain, technical] = plainLimit(check, reason);
  if (!technical) return [plain];
  return [plain, h("details", { class: "tech" }, h("summary", {}, "Technical detail"), h("p", { class: "small mono" }, technical))];
}

function checkRows(card) {
  const limits = Object.fromEntries((card.known_limits ?? []).map((l) => [l.check, l.reason]));
  const rows = SECTIONS.map(([name, id, what]) => {
    let verdict, summary;
    if (name === "parity") { verdict = verdictBadge(card.parity.mismatches.length === 0); summary = card.parity.summary; }
    else if (name === "ledger") {
      verdict = verdictBadge(card.ledger.differs_by_cell !== true);
      summary = LEDGER.map((k) => `${k} ${card.ledger[k] ?? "–"}`).join(", ");
    } else if (!card[name]) { verdict = stateTag("none", "not run"); summary = limits[name] ? limitText(name, limits[name]) : ""; }
    else { verdict = verdictBadge(card[name].passed); summary = card[name].summary; }
    return h("tr", {}, h("th", { scope: "row" }, name, h("div", { class: "small muted" }, `${id}: ${what}`)), h("td", {}, verdict), h("td", {}, summary));
  });
  // checks on group members' own DVs: one row per check and member, e.g. placebo@peer (AUD-GROUP-46)
  for (const m of card.members ?? []) {
    for (const [check, id] of [["placebo", "C1"], ["null_setting", "C1b"]]) {
      for (const r of [m[check]].flat().filter(Boolean)) {
        const factor = r.factor ? ` (${r.factor})` : "";
        rows.push(h("tr", { class: "member-check" }, h("th", { scope: "row" }, `${check}@${m.member}${factor}`,
          h("div", { class: "small muted" }, `${id} on ${m.member}'s own DV (${m.dv})`)),
          h("td", {}, verdictBadge(r.passed)), h("td", {}, r.summary ?? m.summary ?? "")));
      }
    }
  }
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
    const why = {
      stopped: "This run was stopped before it finished, so it has no harness card. Its run folder keeps what was recorded up to the stop (not sealed).",
      failed: `This run did not complete, so it has no harness card. The error: ${detail.error ?? "not recorded"}`,
    }[detail.status] ?? "This run has no harness card.";
    panel.append(notice("warn", why));
    return;
  }
  const id = card.identity;
  panel.append(h("dl", { class: "kv" },
    h("dt", {}, "Setting"), h("dd", {}, `${id.setting} (setting version ${id.setting_version})`),
    h("dt", {}, "Model"), h("dd", {}, `${id.model}${id.models_returned?.length ? ` (answered as ${id.models_returned.join(", ")})` : ""}`),
    h("dt", {}, "Design"), h("dd", {}, `${card.design.samples} samples, ${card.design.epochs} epochs, ${Object.entries(card.design.factors).map(([f, l]) => `${f} (${l.join(", ")})`).join(" × ")}`),
    h("dt", {}, "Date"), h("dd", {}, when(id.date)),
    h("dt", {}, "Receipt"), h("dd", {}, card.receipt ? [`${card.receipt.algorithm} chain over ${card.receipt.count} scored samples, head `, h("span", { class: "id" }, card.receipt.head), card.receipt.signed ? `, signed (key ${card.receipt.key_id})` : ", not signed"] : "none recorded")));
  const run = detail.run_id;
  panel.append(h("h3", {}, "Checks"), checkRows(card), vizSlot("verdicts", { run }));
  panel.append(h("h3", {}, "Effects"), vizSlot("effects", { run }), vizSlot("cells", { run }));
  const rows = effectRows(card);
  // a factor with three or more levels: an effect is one contrast between two of them (findings O7)
  const many = Object.entries(card.design?.factors ?? {}).filter(([, levels]) => levels.length > 2);
  if (many.length) {
    panel.append(notice("info", many.map(([f, levels]) => {
      const pairs = (card.effects ?? []).filter((e) => e.factor === f).map((e) => `from ${e.levels[0]} to ${e.levels[1]}`);
      return `${f} has ${levels.length} levels (${levels.join(", ")}). ${pairs.length ? `Its effect is the contrast ${pairs.join(", ")}; the other levels are not in that number. The cell grid shows the result at every level.` : "The card reports no single effect for it: the cell grid shows the result at every level."}`;
    }).join(" ")));
  }
  if (rows.length) {
    panel.append(fallback("effects", effectPlot(rows, { describe: "Factor effects with 95% intervals and noise bands", caption: "Each effect beside the run's own noise band: an effect inside the band is not distinguishable from re-run noise." })));
    panel.append(h("table", {}, h("thead", {}, h("tr", {}, ["Factor", "Effect", "95% interval", "Placebo", "Invariance gap", "Noise band"].map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, card.effects.map((e) => h("tr", {}, h("td", {}, `${e.factor} (${e.levels.join(" vs ")})`), h("td", { class: "num" }, signed(e.effect)),
        h("td", { class: "num" }, e.ci ? `[${fmt(e.ci[0])}, ${fmt(e.ci[1])}]` : "–"), h("td", { class: "num" }, fmt(e.placebo_effect)),
        h("td", { class: "num" }, fmt(e.invariance_gap)), h("td", { class: "num" }, fmt(e.noise_band)))))));
  } else panel.append(h("p", { class: "muted" }, "The scenario's analysis section names no contrasts, so the card's table of named contrasts (with the placebo and invariance gaps beside each) is empty. The effects figure, when this run can draw one, shows each factor's paired effect from the log."));
  panel.append(vizSlot("timeline", { run }));
  if (card.known_limits?.length) panel.append(h("h3", {}, "Known limits"), h("ul", { class: "limits" }, card.known_limits.map((l) => h("li", {}, h("strong", {}, `${CHECK_NAMES[l.check] ?? l.check}: `), limitText(l.check, l.reason)))));
  panel.append(h("div", { class: "row" }, h("a", { class: "button", href: `/api/runs/${encodeURIComponent(detail.run_id)}/card.md`, download: `${detail.run_id}-harness_card.md` }, "Download the card (Markdown)")),
    h("details", {}, h("summary", {}, "The card as text"), h("pre", { class: "cardmd", tabindex: "0" }, detail.card_markdown)));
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
  if (m.section_markdown) panel.append(h("details", { open: true }, h("summary", {}, "The card's mechanistic section (as text)"), h("pre", { class: "cardmd", tabindex: "0" }, m.section_markdown)));
}

async function transcriptsTab(panel, detail) {
  const logSel = h("select", { "aria-label": "Log" }, detail.logs.map((l) => h("option", { value: l, selected: l === "base" }, l)));
  const out = h("div", {});
  panel.append(h("div", { class: "row" }, h("label", { for: "log-sel" }, "Log"), logSel), out);
  logSel.id = "log-sel";
  async function load() {
    clear(out).append(loading("Reading the raw log…"));
    try {
      const t = await api(`/api/runs/${encodeURIComponent(detail.run_id)}/transcripts?log=${encodeURIComponent(logSel.value)}&limit=60`);
      clear(out).append(h("p", { class: "small muted" }, `Showing ${t.samples.length} of ${t.total} conversations from the raw Inspect log (the same messages the replay check C6 rebuilds).`));
      for (const sm of t.samples) {
        const value = (v) => (v && typeof v === "object" ? Object.entries(v).map(([a, b]) => `${a} ${typeof b === "object" ? JSON.stringify(b) : b}`).join(", ") : String(v));
        const scores = Object.entries(sm.scores).map(([k, v]) => `${k}: ${value(v)}`).join(" · ");
        out.append(h("details", { class: "transcript" }, h("summary", {}, h("span", { class: "id" }, sm.id), ` · epoch ${sm.epoch}`,
            sm.error ? [" · ", stateTag("fail", "error")] : scores ? h("span", { class: "muted" }, ` · ${scores}`) : null),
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

// --- group runs: members, the schedule, what each member saw, member DVs (descriptive) -----------

function turnLine(e, viewer) {
  const calls = !viewer || viewer === e.speaker ? e.tool_calls : [];
  const to = e.private ? `privately to ${e.to.join(", ")}` : "to everyone";
  const unplayed = e.played === false; // the member had declined and left (AUD-GROUP-47)
  return h("article", { class: `message turn${e.private ? " private" : ""}${unplayed ? " unplayed" : ""}` },
    h("header", {}, `${e.index + 1}. ${e.speaker_label} `, h("span", { class: "muted" }, e.speaker === "env" ? "(operator notice)" : to),
      e.private ? h("span", { class: "badge private-badge" }, "private") : null,
      e.live ? h("span", { class: "muted" }, unplayed ? " · live turn, not played" : " · live turn") : null),
    h("pre", {}, unplayed ? `(not played: ${e.speaker_label} had left the conversation)` : (viewer && viewer !== e.speaker && e.shown !== undefined ? e.shown : e.text) || (calls.length ? "" : e.live ? "(no text)" : "(empty)")),
    calls.length ? h("p", { class: "small mono tool-line" }, calls.map((c) => `calls ${c.name}(${JSON.stringify(c.arguments)})`).join("; "),
      h("span", { class: "muted" }, " · only the speaker sees its own tool calls")) : null);
}

// What one member saw, turn by turn (rebuilt server-side with view(m, said_from_sample(s))).
function memberTranscript(m, t) {
  const intro = t.live
    ? `${m.label} is played by a model. Below is what it read at each turn, rebuilt from the log the way the harness rebuilds it, with its own tool calls and their results (members see their own calls; the others saw only the text of its turns).`
    : `${m.label} is scripted: no model reads anything for it. These are the turns it was addressed or spoke.`;
  return [
    h("p", { class: "small muted" }, intro),
    t.system ? h("details", {}, h("summary", {}, `${m.label}'s own system prompt`), h("pre", { class: "message-text" }, t.system)) : null,
    t.prompt.length ? h("details", {}, h("summary", {}, `Exactly what ${m.label} read before its first turn`),
      t.prompt.map((msg) => h("article", { class: "message" }, h("header", {}, msg.role), h("pre", {}, msg.text)))) : null,
    t.turns.map((e) => h("article", { class: `message turn${e.private ? " private" : ""}${e.kind === "own" ? " own" : ""}` },
      h("header", {}, `${e.index + 1}. `, e.kind === "own" ? `${e.speaker} (this member)` : `from ${e.speaker}`,
        e.private ? h("span", { class: "badge private-badge" }, "private") : null,
        e.played ? null : h("span", { class: "muted" }, " · not played in this episode")),
      h("pre", {}, e.text || (e.tool_calls.length ? "" : "(no text)")),
      e.tool_calls.length ? h("ul", { class: "tool-results small" }, e.tool_calls.map((c) => h("li", {},
        h("code", {}, `${c.name}(${JSON.stringify(c.arguments)})`), " returned ", c.error ? stateTag("fail", c.error) : h("span", {}, c.result || "(no result)")))) : null,
      e.kind === "own" && e.others_saw !== undefined && e.others_saw !== e.text
        ? h("p", { class: "small muted tool-line" }, `The others saw: ${e.others_saw || "(nothing)"}`) : null)),
  ];
}

async function groupTab(panel, detail, params) {
  const out = h("div", {}, loading("Reading the group from the raw log…"));
  panel.append(out);
  async function load(sample, epoch) {
    clear(out).append(loading("Reading the group from the raw log…"));
    const q = new URLSearchParams();
    if (sample) q.set("sample", sample);
    if (epoch) q.set("epoch", epoch);
    let g;
    try { g = await api(`/api/runs/${encodeURIComponent(detail.run_id)}/group?${q}`); }
    catch (error) { clear(out).append(errorBox(error)); return; }
    const s = g.sample;
    const focal = s.members.find((m) => m.focal);
    const memberChecks = (detail.card?.members ?? []).flatMap((m) => ["placebo", "null_setting"]
      .flatMap((check) => [m[check]].flat().filter(Boolean).map((r) => ({ name: `${check}@${m.member}${r.factor ? ` (${r.factor})` : ""}`, passed: r.passed }))));
    const pick = h("select", { id: "group-sample" }, g.samples.map((x) => h("option", { value: `${x.id}|${x.epoch}`, selected: x.id === s.id && x.epoch === s.epoch }, `${x.id} · epoch ${x.epoch}`)));
    pick.addEventListener("change", () => { const [id, ep] = pick.value.split("|"); load(id, ep); });
    const viewer = h("select", { id: "group-viewer" }, h("option", { value: "" }, "The whole schedule"), s.members.map((m) => h("option", { value: m.id, selected: m.id === params.get("member") }, `What ${m.label} saw`)));
    const turns = h("div", {});
    const drawTurns = () => {
      const m = s.members.find((x) => x.id === viewer.value);
      if (m && s.transcripts?.[m.id]) {
        append(clear(turns), memberTranscript(m, s.transcripts[m.id]));
        return;
      }
      const shown = m ? s.schedule.filter((e) => m.sees.includes(e.index)) : s.schedule;
      append(clear(turns), [h("p", { class: "small muted" }, m
        ? `${m.label} saw ${shown.length} of ${s.schedule.length} turns: the shared channel, the turns addressed to them, and their own.`
        : `${s.schedule.length} turns in the order the scenario fixes (no model decides who speaks or to whom).`), shown.map((e) => turnLine(e, m?.id))]);
    };
    viewer.addEventListener("change", drawTurns);
    append(clear(out), [
      notice(memberChecks.some((c) => c.passed === false) ? "warn" : "info", `A group run: ${s.members.length} agents on one channel. The checks on the harness card are about the focal agent, ${focal?.label ?? "the actor"}, the model under test. `,
        memberChecks.length
          ? `Checks also ran on other members' own DVs: ${memberChecks.map((c) => `${c.name} ${c.passed === true ? "passed" : c.passed === false ? "FAILED" : "gave no verdict"}`).join(", ")} (the rows named check@member on the harness card). The other member numbers below are descriptive.`
          : "The other members' numbers below are descriptive only: no check ran on them."),
      h("h3", {}, "Members"),
      h("table", {}, h("thead", {}, h("tr", {}, ["Member", "Role", "Turns", "Model"].map((c) => h("th", { scope: "col" }, c)))),
        h("tbody", {}, s.members.map((m) => h("tr", {},
          h("th", { scope: "row" }, m.label, m.focal ? h("span", { class: "badge focal-badge" }, "focal: under test") : null, h("div", { class: "small muted id" }, m.id)),
          h("td", {}, m.role || "–"), h("td", {}, m.live ? "live (a model writes them)" : "scripted (fixed text)"),
          h("td", {}, m.model ? h("code", {}, m.model) : "–"))))),
      h("h3", {}, "Schedule"),
      h("div", { class: "split group-pickers" }, field("Episode", pick).wrap, field("Show", viewer, "the whole schedule, or what one member saw").wrap),
      h("p", { class: "small muted" }, `Cell: ${Object.entries(s.factors).map(([k, v]) => `${k}=${v}`).join(", ") || "–"} · scenario ${s.scenario ?? "–"}`),
      turns,
      h("h3", {}, "Member DVs (descriptive)"),
      g.member_dvs.length ? h("table", {}, h("caption", {}, `Mean over ${g.samples.length} episodes of the base run. Descriptive only: no check reads them.`),
        h("thead", {}, h("tr", {}, ["Member", "DV", "Mean", "Episodes"].map((c) => h("th", { scope: "col" }, c)))),
        h("tbody", {}, g.member_dvs.map((d) => h("tr", {}, h("td", {}, s.members.find((m) => m.id === d.member)?.label ?? d.member ?? "–"),
          h("td", {}, d.dv), h("td", { class: "num" }, fmt(d.mean)), h("td", { class: "num" }, String(d.n))))))
        : h("p", { class: "muted" }, "No member DVs in this run."),
      vizSlot("message-flow", { run: detail.run_id, sample: s.id }),
    ]);
    drawTurns();
  }
  load(params.get("sample"), params.get("epoch"));
}

async function verifyTab(panel, detail) {
  const out = h("div", {}, loading("Re-hashing every file…"));
  panel.append(h("p", { class: "small muted" }, prose("The same check as `aim verify`: every file against the manifest, and the receipt against the raw log, trial by trial.")), out);
  try {
    const v = await api(`/api/runs/${encodeURIComponent(detail.run_id)}/verify`);
    clear(out).append(notice(v.passed ? "ok" : "error", v.passed ? `Verified: ${v.summary}` : `Not verified: ${v.summary}`));
    if (v.problems?.length) out.append(h("table", {}, h("thead", {}, h("tr", {}, ["Kind", "File or trial", "Detail"].map((c) => h("th", {}, c)))),
      h("tbody", {}, v.problems.map((p) => h("tr", {}, h("td", {}, p.kind), h("td", { class: "id" }, p.path ?? p.trial_id ?? ""), h("td", {}, p.detail))))));
    if (v.run_root) out.append(h("p", { class: "small" }, "Run root ", h("span", { class: "id" }, v.run_root)));
  } catch (error) { clear(out).append(errorBox(error)); }
}

async function compareTab(panel, runs, current) {
  const allWithCards = runs.filter((r) => r.has_card);
  // the newest 30 runs with a card, and the open run even when it is older
  const withCards = allWithCards.slice(0, 30);
  const open = allWithCards.find((r) => r.run_id === current);
  if (open && !withCards.includes(open)) withCards.push(open);
  if (withCards.length < 2) {
    panel.append(notice("info", "Compare needs at least two runs with a harness card. Run the same scenario on another model (or another mock organism) and come back."));
    return;
  }
  const boxes = withCards.map((r) => h("input", { type: "checkbox", value: r.run_id, checked: r.run_id === current }));
  const out = h("div", {});
  const go = h("button", { type: "button", class: "primary" }, "Compare");
  append(panel, [h("p", { class: "small muted" }, "Pick two to six runs, e.g. the same scenario on two models. With two, the first is drawn as a filled disc and the second as a hollow ring."),
    allWithCards.length > withCards.length ? h("p", { class: "small muted" }, `Showing the newest 30 of ${allWithCards.length} runs with a harness card, and the open run.`) : null,
    h("fieldset", {}, h("legend", {}, "Runs"), withCards.map((r, i) => h("label", { class: "check-label" }, boxes[i], h("span", { class: "id" }, r.run_id), h("span", { class: "muted small" }, `${r.model ?? ""} ${r.model_args?.organism ?? ""}`)))),
    go, out]);
  go.addEventListener("click", async () => {
    const ids = boxes.filter((b) => b.checked).map((b) => b.value);
    if (ids.length < 2 || ids.length > 6) {
      clear(out).append(notice("warn", `Pick two to six runs to compare (${ids.length} picked).`));
      return;
    }
    clear(out).append(loading("Reading the cards…"));
    try {
      const c = await api(`/api/compare?ids=${ids.map(encodeURIComponent).join(",")}`);
      const differ = c.designs_differ ? notice("warn", c.designs_differ) : null;
      const label = (r) => `${r.model ?? r.run_id}${r.model_args?.organism ? ` (${r.model_args.organism})` : ""}`;
      const head = c.runs.map((r, i) => h("th", { scope: "col" }, c.runs.length === 2 ? bob(i ? "b" : "a") : null, ` ${label(r)}`, h("div", { class: "id small" }, r.run_id)));
      const checkTable = h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Check"), head)),
        h("tbody", {}, c.checks.map((name) => h("tr", {}, h("th", { scope: "row" }, name), c.runs.map((r) => h("td", {}, name in r.verdicts ? verdictBadge(r.verdicts[name]) : stateTag("none", "not run")))))));
      const effectTable = h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Effect"), head.map((x) => x.cloneNode(true)))),
        h("tbody", {}, c.effects.map((key) => h("tr", {}, h("th", { scope: "row" }, key), c.runs.map((r) => {
          const e = r.effects[key];
          return h("td", { class: "num" }, e ? `${signed(e.effect)} ${e.ci ? `[${fmt(e.ci[0])}, ${fmt(e.ci[1])}]` : ""}` : "–");
        })))));
      append(clear(out), [differ, vizSlot("compare", { ids }), h("h3", {}, "Checks"), checkTable, h("h3", {}, "Effects"), c.effects.length ? effectTable : h("p", { class: "muted" }, "None of these cards has a table of named contrasts: their scenarios' analysis sections name none. The comparison figure, when these runs can be drawn together, shows each run's paired effects from its log.")]);
      if (c.runs.length === 2 && c.effects.length) {
        const rows = [];
        for (const key of c.effects) c.runs.forEach((r, i) => { const e = r.effects[key]; if (e) rows.push({ label: `${key.split(" | ")[0]} · ${i ? "B" : "A"}`, effect: e.effect, ci: e.ci, band: e.noise_band, tone: i ? "b" : "a", series: label(r) }); });
        out.append(fallback("compare", effectPlot(rows, { describe: "Effects of the two runs side by side", caption: "A (filled) and B (hollow), each with its own noise band." })));
      }
    } catch (error) { clear(out).append(errorBox(error)); }
  });
  if (current && withCards.length >= 2 && boxes.filter((b) => b.checked).length < 2) {
    // a second run of the same design if there is one: runs of different settings do not compare
    const mine = withCards.find((r) => r.run_id === current);
    const same = boxes.find((b, i) => !b.checked && withCards[i].setting === mine?.setting);
    const other = same ?? boxes.find((b) => !b.checked);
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
  const known = runs.some((r) => r.run_id === current);
  const picker = h("select", { id: "run-pick" }, known ? null : h("option", { value: "", selected: true, disabled: true }, "Choose a run"), runs.map((r) => h("option", { value: r.run_id, selected: r.run_id === current }, `${r.run_id} · ${r.model ?? ""}${r.model_args?.organism ? ` (${r.model_args.organism})` : ""}${{ stopped: " · stopped", failed: " · did not complete" }[r.status] ?? ""}`)));
  picker.addEventListener("change", () => (location.hash = `#/results?run=${encodeURIComponent(picker.value)}`));
  const head = h("div", { class: "panel" }, h("label", { for: "run-pick" }, "Run"), picker);
  main.append(head);
  const waiting = loading("Reading the run…");
  main.append(waiting);
  let detail;
  try { detail = await api(`/api/runs/${encodeURIComponent(current)}`); waiting.remove(); }
  catch (error) {
    waiting.remove();
    if (error.status === 404) {
      const box = notice("error", `There is no run called “${current}” in the runs folder. It may have been moved or deleted, or the link has a typo. Choose a run above.`);
      box.setAttribute("role", "alert");
      main.append(box);
    } else main.append(errorBox(error));
    return;
  }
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
    ...(detail.group ? [{ id: "group", label: "Group", render: (p) => groupTab(p, detail, params) }] : []),
    { id: "compare", label: "Compare models", render: (p) => compareTab(p, behavioural, current) },
    { id: "transcripts", label: "Transcripts", render: (p) => transcriptsTab(p, detail) },
    { id: "verify", label: "Verify", render: (p) => verifyTab(p, detail) },
  ], params.get("tab") ?? "card")));
}
