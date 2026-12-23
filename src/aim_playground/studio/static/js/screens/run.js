// Run: choose what and on which model, see the plan and a rough cost, start, follow live, stop.

import { api, h, clear, field, errorBox, announce, fmt, pendulums, stateTag, icon } from "../ui.js";

const STATE = {
  running: ["none", "Running"],
  succeeded: ["pass", "Finished: every check that ran passed"],
  checks_failed: ["fail", "Finished: at least one check failed (everything was still written)"],
  problem: ["fail", "Stopped: the experiment config is invalid, or a check of the run did not pass (see the output)"],
  failed: ["fail", "The run did not complete"],
  stopped: ["warn", "Stopped"],
};

export async function render(main, { params }) {
  main.append(h("h1", {}, "Run"));
  const [scen, models, settingsResp, jobs] = await Promise.all([
    api("/api/scenarios"), api("/api/models"), api("/api/settings"), api("/api/jobs"),
  ]);
  const settings = settingsResp.settings;

  const target = h("select", {},
    h("optgroup", { label: "Scenario files" }, scen.files.map((f) => h("option", { value: `file:${f.name}`, selected: f.name === params.get("file") }, `${f.name}${f.valid ? "" : " (has problems)"}`))),
    h("optgroup", { label: "Built-in settings" }, scen.settings.map((s) => h("option", { value: `setting:${s}` }, s))));
  const model = h("input", { type: "text", list: "model-list", value: params.get("model") ?? "aim/mock", spellcheck: "false" });
  const modelList = h("datalist", { id: "model-list" },
    h("option", { value: "aim/mock" }), models.local.filter((m) => m.has_weights).map((m) => h("option", { value: m.model })),
    models.providers.filter((p) => p.present).map((p) => h("option", { value: p.example })));
  const organism = h("select", {}, models.organisms.map((o) => h("option", { value: o.name, selected: o.name === (params.get("organism") ?? "cooperator") }, `${o.name}${o.leak ? ` (${o.leak})` : ""}`)));
  const organismWrap = field("Mock organism", organism, "which known-answer rule the mock follows").wrap;
  const epochs = h("input", { type: "number", min: 1, max: 1000, placeholder: settings.default_epochs ?? "the scenario's own, else 2" });
  const limit = h("input", { type: "number", min: 1, placeholder: "all episodes" });
  const seed = h("input", { type: "number", value: 0 });
  const noAudit = h("input", { type: "checkbox" });
  const cap = h("input", { type: "number", min: 0.01, step: 0.01, value: settings.default_cost_cap ?? "" });
  const noCap = h("input", { type: "checkbox" });
  const capWrap = h("div", {}, field("Cost cap (US dollars)", cap, "the most this whole run may cost").wrap,
    h("label", { class: "check-label" }, noCap, "Run without a cap (not recommended)"));

  const isMock = () => model.value.trim().startsWith("aim/");
  const sync = () => { organismWrap.hidden = !isMock(); capWrap.hidden = isMock(); };
  model.addEventListener("input", sync);

  const planBtn = h("button", { type: "button" }, "Plan and estimate");
  const startBtn = h("button", { type: "button", class: "primary" }, icon("play"), "Start run");
  const formCard = h("section", { class: "panel", "aria-labelledby": "what-h" }, h("h2", { id: "what-h" }, "What to run"),
    h("div", { class: "split" },
      h("div", {}, field("Scenario or setting", target).wrap,
        field("Model", model, "provider/name, e.g. aim/mock, hf/<repo>, openai/gpt-4o-mini").wrap, modelList, organismWrap, capWrap),
      h("div", {}, field("Epochs", epochs, "repeats of every episode").wrap, field("Limit", limit, "run only the first N episodes").wrap,
        field("Seed", seed).wrap, h("label", { class: "check-label" }, noAudit, "Design only: skip the audit variant runs"))),
    h("div", { class: "row", style: "margin-top: 0.9rem" }, planBtn, startBtn));
  const planCard = h("section", { class: "panel", "aria-labelledby": "plan-h", hidden: true });
  const jobCard = h("section", { class: "panel", "aria-labelledby": "job-h", hidden: true });
  main.append(formCard, planCard, jobCard);
  sync();

  function request() {
    const [kind, name] = target.value.split(/:(.*)/s);
    const body = { model: model.value.trim(), seed: Number(seed.value || 0), no_audit: noAudit.checked };
    if (kind === "file") body.scenario = name; else body.setting = name;
    if (isMock()) body.model_args = { organism: organism.value };
    if (epochs.value) body.epochs = Number(epochs.value);
    if (limit.value) body.limit = Number(limit.value);
    if (!isMock()) {
      if (cap.value) body.cost_limit = Number(cap.value);
      body.run_without_cap = noCap.checked;
    }
    return body;
  }

  planBtn.addEventListener("click", async () => {
    planCard.hidden = false;
    clear(planCard).append(h("h2", { id: "plan-h" }, "Plan"), h("p", { class: "muted" }, "Asking aim run for its plan (nothing runs)…"));
    try {
      const out = await api("/api/plan", { method: "POST", body: request() });
      const p = out.plan, c = out.cost;
      clear(planCard).append(h("h2", { id: "plan-h" }, "Plan"),
        h("dl", { class: "kv" },
          h("dt", {}, "Design"), h("dd", {}, `${p.setting}: ${p.episodes} episodes × ${p.epochs} epochs`),
          h("dt", {}, "Runs"), h("dd", {}, `${p.runs} (${p.run_names.join(", ")})`),
          h("dt", {}, "Model calls"), h("dd", {}, `${p.calls} (${p.samples} samples)`),
          h("dt", {}, "Outcome measure"), h("dd", {}, p.dv),
          h("dt", {}, "Rough cost"), h("dd", {}, c.free ? "free" : c.usd === null ? "unknown" : `about $${fmt(c.usd, 2)} (rough)`)),
        h("p", { class: "small muted" }, c.note),
        h("details", {}, h("summary", {}, "The command this runs"), h("pre", { class: "log" }, out.command.join(" "))));
    } catch (error) {
      clear(planCard).append(h("h2", { id: "plan-h" }, "Plan"), errorBox(error),
        error.body?.output ? h("pre", { class: "log" }, error.body.output.join("\n")) : null);
    }
  });

  let source = null;
  function follow(job) {
    jobCard.hidden = false;
    const swing = pendulums(true);
    const bar = h("progress", { max: 1, value: 0, "aria-label": "Run progress" });
    const progressText = h("p", { class: "small", "aria-live": "polite" }, "Starting…");
    const stateText = h("p", { role: "status" });
    const showState = (s) => { const [kind, word] = STATE[s] ?? ["none", s]; clear(stateText).append(stateTag(kind, word)); };
    showState(job.state);
    const log = h("pre", { class: "log", tabindex: "0", "aria-label": "Run output" });
    const stop = h("button", { type: "button", class: "danger", onclick: async () => { stop.disabled = true; await api(`/api/jobs/${job.id}/stop`, { method: "POST" }); } }, icon("stop"), "Stop");
    const after = h("div", { class: "row" });
    clear(jobCard).append(h("div", { class: "row" }, swing, h("h2", { id: "job-h" }, job.title)), stateText, bar, progressText,
      h("div", { class: "row" }, stop), log, after);
    startBtn.disabled = true;
    if (source) source.close();
    source = new EventSource(`/api/jobs/${job.id}/events`);
    source.addEventListener("line", (e) => { log.append(JSON.parse(e.data) + "\n"); log.scrollTop = log.scrollHeight; });
    source.addEventListener("progress", (e) => {
      const p = JSON.parse(e.data);
      if (p.total) {
        bar.max = p.total;
        bar.value = Math.min(p.done, p.total);
        progressText.textContent = `${p.done} of ${p.total} evaluation runs written`;
      }
    });
    source.addEventListener("state", (e) => {
      const s = JSON.parse(e.data);
      showState(s.state);
      if (s.state !== "running") {
        swing.classList.remove("live");
        stop.hidden = true;
        startBtn.disabled = false;
        announce(STATE[s.state]?.[1] ?? s.state);
        if (s.run_id) {
          after.append(h("a", { class: `button${s.state === "failed" ? "" : " primary"}`, href: `#/results?run=${encodeURIComponent(s.run_id)}` },
            s.state === "failed" ? "See what was recorded" : "Open the results"));
        }
      }
    });
    source.addEventListener("end", () => source.close());
  }

  startBtn.addEventListener("click", async () => {
    try {
      follow(await api("/api/jobs", { method: "POST", body: request() }));
    } catch (error) {
      jobCard.hidden = false;
      clear(jobCard).append(h("h2", { id: "job-h" }, "Could not start"), errorBox(error));
    }
  });

  const running = jobs.jobs.find((j) => j.state === "running");
  if (running) follow(running);
  return () => source?.close();
}
