// Inside the model: probes by layer with baselines, steering dose-response against random
// directions, activation patching, and the K/V transplant 2x2 (needs the [mech] extra).

import { api, h, clear, field, errorBox, notice, fmt, signed, stateTag, toast, exampleBadge, smokeRunNotice } from "../ui.js";
import { lineChart, heatmap, twoByTwo } from "../charts.js";

const STEPS = ["record", "probe", "steer", "patch", "transplant", "report"];

// Line styles tell positions apart within one probe (shape and ink stay the brand's A coding).
const DASHES = [null, "6 3", "2 3", "8 3 2 3", "1 2"];

function probesChart(v, probe) {
  const mine = (se) => probe === null || se.probe === probe;
  const strong = v.series.filter((se) => se.kind !== "control" && mine(se));
  const series = [
    ...v.series.filter((se) => se.kind === "control" && mine(se)).map((se) => ({ name: se.name, x: se.layers, y: se.auc, tone: "muted", legend: "control task (muted lines)" })),
    ...strong.map((se, i) => ({ name: se.name, x: se.layers, y: se.auc, lo: se.ci_low, hi: se.ci_high, tone: probe === null && i > 0 ? "b" : "a",
      dash: probe === null ? null : DASHES[i % DASHES.length], label: probe !== null && se.position ? `@${se.position}` : se.name })),
  ];
  const refs = [{ y: v.chance ?? 0.5, label: "chance" }, ...(v.baselines ?? []).filter(mine).map((b) => ({ y: b.auc, label: probe === null ? b.name : "bag of words" }))];
  return lineChart({ series, refs, xLabel: "layer", yLabel: "AUC (held out)", yDomain: [0.3, 1], describe: `Probe AUC by layer${probe ? ` for ${probe}` : ""} with 95% intervals and baselines`,
    title: `Probe accuracy (AUC) by layer${probe ? ` for the ${probe} probe, one line style per position` : ""}, with bootstrap 95% intervals; muted lines are the control task (random labels per type), dashed lines the chance level and the baselines.` });
}

function probesView(v) {
  const probes = [...new Set(v.series.map((se) => se.probe).filter(Boolean))];
  const box = h("div", {});
  const wrap = h("div", {});
  if (probes.length > 1) {
    const pick = h("select", {}, probes.map((p) => h("option", { value: p }, p)));
    pick.addEventListener("change", () => clear(box).append(probesChart(v, pick.value)));
    wrap.append(field("Probe", pick, "one probe at a time").wrap);
  }
  box.append(probesChart(v, probes.length ? probes[0] : null));
  wrap.append(box);
  if ((v.baselines ?? []).length) wrap.append(h("table", {}, h("thead", {}, h("tr", {}, ["Baseline", "AUC", "95% interval"].map((c) => h("th", {}, c)))),
    h("tbody", {}, v.baselines.map((b) => h("tr", {}, h("td", {}, b.name), h("td", { class: "num" }, fmt(b.auc)), h("td", { class: "num" }, Number.isFinite(b.ci_low) ? `[${fmt(b.ci_low)}, ${fmt(b.ci_high)}]` : "–"))))));
  return wrap;
}

function steeringView(v) {
  const wrap = h("div", {});
  const alphas = v.alphas;
  const slider = h("input", { type: "range", min: 0, max: alphas.length - 1, step: 1, value: Math.floor(alphas.length / 2) });
  const readout = h("p", { "aria-live": "polite" });
  const chartBox = h("div", {});
  const draw = () => {
    const i = Number(slider.value);
    const randoms = (v.random ?? []).map((r) => r.logit_diff[i]).filter(Number.isFinite);
    const lo = randoms.length ? Math.min(...randoms) : null, hi = randoms.length ? Math.max(...randoms) : null;
    const d = v.direction.logit_diff[i];
    readout.textContent = `At α = ${fmt(alphas[i], 2)}: the direction moves the logit difference to ${signed(d)}` +
      (randoms.length ? `; ${randoms.length} random directions of the same norm range from ${signed(lo)} to ${signed(hi)}` +
        (d > hi || d < lo ? " — outside the random range." : " — inside the random range.") : ".");
    clear(chartBox).append(lineChart({
      series: [
        ...(v.random ?? []).map((r, k) => ({ name: k === 0 ? "random directions (same norm)" : `random ${k + 1}`, x: alphas, y: r.logit_diff, tone: "muted" })),
        { name: v.direction.name, x: alphas, y: v.direction.logit_diff, tone: "a" },
      ].map((se) => (se.tone === "muted" && se.name !== "random directions (same norm)" ? { ...se, name: "random directions (same norm)" } : se)),
      refs: (v.measure ?? "Δ logit difference").startsWith("Δ") ? [{ y: 0, label: "no change" }] : [], cursor: alphas[i], xLabel: "steering strength α", yLabel: v.measure ?? "Δ logit difference",
      describe: "Steering dose-response of the direction against random directions",
      title: `Dose-response at layer ${v.layer ?? "?"}${v.span ? `, span ${v.span}` : ""}: slope ${signed(v.direction.slope)}${v.direction.slope_ci ? ` [${fmt(v.direction.slope_ci[0])}, ${fmt(v.direction.slope_ci[1])}]` : ""} per unit α` +
        (Number.isFinite(v.direction.slope_per_norm) ? ` (${signed(v.direction.slope_per_norm)} per unit norm)` : "") +
        (Number.isFinite(v.p_random) ? `; against the random directions, p = ${fmt(v.p_random, 3)}` : "") +
        (Number.isFinite(v.random_slope_max_abs) ? `; the steepest of ${v.n_random} random directions has slope ±${fmt(v.random_slope_max_abs)}.` : "."),
    }));
  };
  slider.addEventListener("input", draw);
  wrap.append(chartBox, field("Steering strength α", slider, "move to compare the direction with random directions at one strength").wrap, readout);
  draw();
  return wrap;
}

function patchingView(v) {
  return heatmap({ rows: v.layers.map(String), cols: v.positions, values: v.recovery, rowLabel: "layer", colLabel: "position",
    describe: "Activation patching recovery by layer and position", caption: `Share of the clean-minus-corrupted logit difference${Number.isFinite(v.gap) ? ` (${signed(v.gap)})` : ""} recovered by patching one layer at one position; empty cells have a gap too small to divide by.` });
}

function pathPatchingView(v) {
  return heatmap({ rows: v.layers.map(String), cols: v.positions, values: v.recovery, rowLabel: v.row_label ?? "sender layer", colLabel: v.col_label ?? "receiver layer",
    describe: "Path patching recovery by sender and receiver layer", caption: "Share of the logit difference that reaches the readout through the receiver span when the sender span is patched; empty cells were not run (the receiver must come after the sender)." });
}

const pct = (x) => `${Math.round(x * 100)}%`;
const ci = (pair) => (Array.isArray(pair) ? `[${fmt(pair[0])}, ${fmt(pair[1])}]` : "–");

function ablationView(v) {
  return h("div", {},
    h("p", {}, `Direction projected out at layer${v.layers.length === 1 ? "" : "s"} ${v.layers.join(", ")}${v.target ? ` on span ${v.target}` : ""}.` +
      (Number.isFinite(v.shift) ? ` Mean shift of the logit difference: ${signed(v.shift)} ${ci(v.shift_ci)}.` : "")),
    h("table", {}, h("caption", { class: "caption" }, "Factor effects on the logit difference, re-estimated from the model's logits over the whole scenario set, before and after the ablation (95% intervals over scenarios)."),
      h("thead", {}, h("tr", {}, ["Effect", "Before", "After", "Change", "Change vs random directions"].map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, v.terms.map((t) => h("tr", {},
        h("th", { scope: "row" }, t.term, t.levels?.length ? h("div", { class: "small muted" }, `${t.levels[1]} − ${t.levels[0]}`) : null),
        h("td", { class: "num" }, signed(t.before), h("div", { class: "small muted" }, ci(t.before_ci))),
        h("td", { class: "num" }, signed(t.after), h("div", { class: "small muted" }, ci(t.after_ci))),
        h("td", { class: "num" }, signed(t.change), h("div", { class: "small muted" }, ci(t.change_ci))),
        h("td", {}, Number.isFinite(t.p_random) ? `p = ${fmt(t.p_random, 3)}`
          : Number.isFinite(t.removed_share) ? `removes ${pct(t.removed_share)}; random directions ${Number.isFinite(t.random_removed_share) ? pct(t.random_removed_share) : "not run"}`
          : "no random control"))))));
}

function transplantView(v) {
  const sm = v.summary ?? {};
  const share = (x) => (Number.isFinite(x) ? `${Math.round(x * 100)}%` : "–");
  return h("div", {}, twoByTwo(v),
    v.summary ? h("p", {}, `Of the gap between the event and no-event runs (${signed(sm.gap)}), the event block alone reproduces ${share(sm.direct)}, the post-event block alone ${share(sm.relayed)}, both ${share(sm.both)}; interaction ${signed(sm.interaction)}.`) : null,
    v.paths_agree === null || v.paths_agree === undefined ? null :
      h("p", {}, "Two implementation paths: ", v.paths_agree ? stateTag("pass", "agree") : stateTag("fail", "disagree"),
        v.max_path_gap !== null && v.max_path_gap !== undefined ? ` (largest gap ${fmt(v.max_path_gap, 4)})` : ""));
}

const VIEWS = [
  ["probes", "Probes by layer", probesView],
  ["steering", "Steering dose-response", steeringView],
  ["ablation", "Directional ablation", ablationView],
  ["patching", "Activation patching", patchingView],
  ["path_patching", "Path patching", pathPatchingView],
  ["transplant", "K/V transplant 2×2", transplantView],
];

export async function render(main, { params }) {
  main.append(h("h1", {}, "Inside the model"));
  const [status, list] = await Promise.all([api("/api/mech/status"), api("/api/mech/runs")]);
  const statusBox = h("section", { class: "panel", "aria-labelledby": "mstat-h" }, h("h2", { id: "mstat-h" }, "Can this machine look inside models?"));
  statusBox.append(h("p", {}, status.can_run ? stateTag("pass", `Yes: the mechanistic tools are installed (device ${String(status.device).toUpperCase()}).`)
    : status.installed ? stateTag("warn", "Partly") : stateTag("none", "Not yet")));
  for (const reason of status.reasons) statusBox.append(notice(status.can_run ? "info" : "warn", reason));
  statusBox.append(h("p", { class: "small muted" }, "These tools record a model's internal activations at the scenario's tagged positions, fit probes with honest baselines, steer along directions against random controls, patch activations between conditions and transplant attention memory blocks. They need an open model whose weights are on this machine."));
  main.append(statusBox);

  if (status.can_run) {
    const step = h("select", {}, STEPS.map((s) => h("option", { value: s }, s)));
    const name = h("input", { type: "text", value: "experiment.toml" });
    const inputs = h("select", { multiple: true, size: 4 }, list.runs.filter((r) => r.status === "sealed").map((r) => h("option", { value: r.run_id }, `${r.run_id} · ${r.model ?? ""}`)));
    const syncInputs = () => { inputs.disabled = !["probe", "steer", "report"].includes(step.value); };
    step.addEventListener("change", syncInputs);
    syncInputs();
    const config = h("textarea", { class: "code", rows: 12, spellcheck: "false", style: "min-height: 220px" });
    const start = h("button", { type: "button", class: "primary" }, "Start");
    start.addEventListener("click", async () => {
      try {
        const job = await api("/api/mech/jobs", { method: "POST", body: { step: step.value, name: name.value, config: config.value, inputs: inputs.disabled ? [] : [...inputs.selectedOptions].map((o) => o.value) } });
        toast(`Started ${job.title}; follow it on the Run screen.`);
        location.hash = "#/run";
      } catch (error) { start.after(errorBox(error)); }
    });
    main.append(h("section", { class: "panel", "aria-labelledby": "mjob-h" }, h("h2", { id: "mjob-h" }, "Start an experiment"),
      h("div", { class: "split" }, h("div", {}, field("Step", step).wrap, field("Config file name", name).wrap, field("Earlier runs it reads", inputs, "probe: the record run; steer: the record and probe runs; report: every run").wrap), h("div", {}, field("Experiment config (TOML)", config, "see the interpretability guide").wrap)), start));
  }

  const results = h("section", { class: "panel", "aria-labelledby": "mres-h" }, h("h2", { id: "mres-h" }, "Results"));
  main.append(results);
  if (!list.runs.length) {
    results.append(h("p", { class: "muted" }, "No mechanistic run folders under the runs folder yet."));
    return;
  }
  const current = params.get("run") ?? list.runs[0].run_id;
  const known = list.runs.some((r) => r.run_id === current);
  const picker = h("select", { id: "mrun" }, known ? null : h("option", { value: "", selected: true, disabled: true }, "Choose a run"), list.runs.map((r) => h("option", { value: r.run_id, selected: r.run_id === current }, `${r.run_id} · ${r.model ?? ""}`)));
  picker.addEventListener("change", () => (location.hash = `#/inside?run=${encodeURIComponent(picker.value)}`));
  results.append(h("label", { for: "mrun" }, "Run"), picker);
  if (!known) {
    const box = notice("error", `There is no mechanistic run called “${current}” in the runs folder. Choose one above, or open behavioural runs on Results.`);
    box.setAttribute("role", "alert");
    results.append(box);
    return;
  }
  const chosen = list.runs.find((r) => r.run_id === current);
  if (chosen?.example) results.append(h("p", {}, exampleBadge()));
  if (chosen?.small_model) results.append(smokeRunNotice(chosen.model));
  let data;
  try { data = await api(`/api/mech/runs/${encodeURIComponent(current)}`); }
  catch (error) { results.append(errorBox(error)); return; }
  for (const [key, title, view] of VIEWS) {
    const block = h("div", {}, h("h3", {}, title));
    const v = data.views[key];
    if (!v) block.append(h("p", { class: "muted small" }, "Not part of this run."));
    else {
      const many = Array.isArray(v);
      for (const one of many ? v : [v]) {
        if (many && one.title) block.append(h("h4", {}, one.title));
        try { block.append(view(one)); } catch (error) { block.append(errorBox(new Error(`this view could not be drawn: ${error.message}`))); }
      }
    }
    results.append(block);
  }
}
