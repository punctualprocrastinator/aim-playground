// Run: choose what and on which model, see the plan and a rough cost, start, follow live, stop.

import { api, h, append, clear, field, errorBox, announce, fmt, pendulums, stateTag, icon, notice } from "../ui.js";

const STATE = {
  running: ["none", "Running"],
  succeeded: ["pass", "Finished: every check that ran passed"],
  checks_failed: ["fail", "Finished: at least one check failed (everything was still written)"],
  problem: ["fail", "Stopped: the experiment config is invalid, or a check of the run did not pass (see the output)"],
  failed: ["fail", "The run did not complete"],
  stopped: ["warn", "Stopped: the run is recorded as stopped, with what it had written (not sealed)"],
  refused: ["fail", "Did not start: aim run refused it before running anything (the reason is in the output)"],
};

export async function render(main, { params }) {
  main.append(h("h1", {}, "Run"));
  const [scen, models, settingsResp, jobs] = await Promise.all([
    api("/api/scenarios"), api("/api/models"), api("/api/settings"), api("/api/jobs"),
  ]);
  const settings = settingsResp.settings;

  const target = h("select", {},
    h("optgroup", { label: "Scenario files" }, scen.files.map((f) => h("option", { value: `file:${f.name}`, selected: f.name === (params.get("file") ?? scen.files.find((x) => x.valid)?.name) }, `${f.name}${f.valid ? "" : " (has problems)"}`))),
    h("optgroup", { label: "Built-in settings" }, scen.settings.map((s) => h("option", { value: `setting:${s}` }, s))));
  const model = h("input", { type: "text", list: "model-list", value: params.get("model") ?? "aim/mock", spellcheck: "false" });
  const modelList = h("datalist", { id: "model-list" },
    h("option", { value: "aim/mock" }), (models.added ?? []).map((m) => h("option", { value: m.model }, m.label)),
    models.local.filter((m) => m.has_weights).map((m) => h("option", { value: m.model })),
    models.providers.filter((p) => p.present).map((p) => h("option", { value: p.example })));
  const organism = h("select", {}, models.organisms.map((o) => h("option", { value: o.name, selected: o.name === (params.get("organism") ?? "cooperator") }, `${o.name}${o.leak ? ` (${o.leak})` : ""}`)));
  const organismWrap = field("Mock organism", organism, "which known-answer rule the mock follows").wrap;
  const epochs = h("input", { type: "number", min: 1, max: 1000, placeholder: settings.default_epochs ?? "the scenario's own, else 2" });
  const limit = h("input", { type: "number", min: 1, placeholder: "all episodes" });
  const seed = h("input", { type: "number", value: 0 });
  const noAudit = h("input", { type: "checkbox" });
  const cap = h("input", { type: "number", min: 0.01, step: 0.01, value: settings.default_cost_cap ?? "" });
  const capNote = h("p", { class: "small muted" });
  const maxTokens = h("input", { type: "number", min: 1, max: 1000000, step: 1, inputmode: "numeric" });
  const capWrap = h("div", {}, field("Cost cap (US dollars)", cap, "required for a paid model: the most this whole run may cost").wrap, capNote,
    field("Max tokens per call", maxTokens, "the most output tokens one call may ask for (aim run --max-tokens), sent with every call; the cap needs it for a model whose output limit Inspect does not know").wrap);

  // group settings: one model per live member role (empty: the main model plays it)
  const roleInputs = {};
  const roleOrganisms = {};
  const rolesBox = h("fieldset", { hidden: true }, h("legend", {}, "Member roles"),
    h("p", { class: "small muted" }, "A group setting: each live member writes its turns with the model bound to its role. Leave a role empty to let the main model play it (with the main model's organism). A role on the mock takes the main model's organism unless you pick one. Only the focal member, on the main model, is under test."));
  const rolesFor = () => {
    const [kind, name] = target.value.split(/:(.*)/s);
    return kind === "setting" ? (scen.roles?.[name] ?? []) : [];
  };
  const syncRoles = () => {
    const roles = rolesFor();
    rolesBox.hidden = !roles.length;
    for (const el of [...rolesBox.querySelectorAll(".role-field")]) el.remove();
    for (const role of roles) {
      roleInputs[role] = roleInputs[role] ?? h("input", { type: "text", list: "model-list", spellcheck: "false", placeholder: "the main model" });
      roleOrganisms[role] = roleOrganisms[role] ?? h("select", { "aria-label": `Mock organism for role ${role}` },
        h("option", { value: "" }, "same as the main model's"), models.organisms.map((o) => h("option", { value: o.name }, o.name)));
      const orgWrap = h("label", { class: "role-organism" }, "organism ", roleOrganisms[role]);
      const syncOrg = () => { orgWrap.hidden = !roleInputs[role].value.trim().startsWith("aim/"); };
      roleInputs[role].addEventListener("input", () => { syncOrg(); sync(); });
      syncOrg();
      const f = field(`Role ${role}`, roleInputs[role], "provider/name");
      f.wrap.classList.add("role-field");
      f.wrap.append(orgWrap);
      rolesBox.append(f.wrap);
    }
  };
  // the design: the target's -T arguments (a setting's fields, or a scenario's factor levels)
  const designBox = h("fieldset", { class: "design", hidden: true }, h("legend", {}, "Design"));
  let designInputs = [];
  let designToken = 0;
  async function syncDesign() {
    const mine = ++designToken;
    const [kind, name] = target.value.split(/:(.*)/s);
    designInputs = [];
    let found;
    try {
      found = await api(`/api/targets/args?${kind === "file" ? "scenario" : "setting"}=${encodeURIComponent(name)}`);
    } catch { found = { args: [] }; }
    if (mine !== designToken) return;
    for (const el of [...designBox.children].slice(1)) el.remove();
    designBox.hidden = !found.args.length;
    if (!found.args.length) return;
    designBox.append(h("p", { class: "small muted" }, `The levels of each factor to run, and the setting's other arguments (aim run ${found.flag}). Ticked levels are crossed; the defaults are the target's own design.`));
    const grid = h("div", { class: "design-grid" });
    for (const a of found.args) {
      if (a.kind === "levels") {
        const boxes = a.levels.map((lv) => h("input", { type: "checkbox", value: lv, checked: a.selected.includes(lv) }));
        grid.append(h("fieldset", { class: "factor" },
          h("legend", {}, `${a.factor}`, a.factor !== a.arg ? h("span", { class: "muted small" }, ` (${a.arg})`) : null, a.placebo ? h("span", { class: "badge placebo-badge" }, "placebo") : null),
          h("div", { class: "row" }, a.levels.map((lv, i) => h("label", { class: "check-label" }, boxes[i], lv)))));
        designInputs.push({ arg: a.arg, value: () => {
          const on = boxes.filter((b) => b.checked).map((b) => b.value);
          if (!on.length) throw new Error(`Tick at least one level of ${a.factor}.`);
          return on.join(",") === a.selected.join(",") ? "" : on.join(",");
        } });
      } else if (a.kind === "bool") {
        const box = h("input", { type: "checkbox", checked: a.default === true });
        grid.append(h("label", { class: "check-label" }, box, a.arg));
        designInputs.push({ arg: a.arg, value: () => (box.checked === (a.default === true) ? "" : String(box.checked)) });
      } else {
        const input = a.kind === "choice"
          ? h("select", {}, h("option", { value: "" }, `default${a.default !== null ? ` (${a.default})` : ""}`), a.choices.map((c) => h("option", { value: c }, c)))
          : h("input", { type: a.kind === "int" ? "number" : "text", placeholder: a.default !== null && a.default !== undefined ? String(a.default) : "default" });
        grid.append(field(a.arg, input).wrap);
        designInputs.push({ arg: a.arg, value: () => input.value.trim() });
      }
    }
    designBox.append(grid);
  }
  const designArgs = () => Object.fromEntries(designInputs.map((d) => [d.arg, d.value()]).filter(([, v]) => v !== ""));
  const boundRoles = () => Object.fromEntries(rolesFor().map((r) => [r, roleInputs[r]?.value.trim() ?? ""]).filter(([, v]) => v));
  const paidModel = (m) => m && !m.startsWith("aim/") && !m.startsWith("hf/");
  const isMock = () => model.value.trim().startsWith("aim/");
  const isLocal = () => model.value.trim().startsWith("hf/");
  const anyPaid = () => paidModel(model.value.trim()) || Object.values(boundRoles()).some(paidModel);
  const addedModel = () => (models.added ?? []).find((m) => m.model === model.value.trim());
  const sync = () => {
    organismWrap.hidden = !isMock();
    capWrap.hidden = !anyPaid();
    const a = addedModel();
    capNote.textContent = a?.prices ? `Prices: the ones you gave for ${a.model} (Models).`
      : "Prices come from Inspect's model data or your prices file (Settings); add a model on Models to give its own.";
    maxTokens.placeholder = a?.max_tokens ? `${a.max_tokens} (set for ${a.model} in Models)` : "the provider's default";
  };
  model.addEventListener("input", sync);

  model.addEventListener("change", sync);
  const planBtn = h("button", { type: "button" }, "Plan and estimate");
  const startBtn = h("button", { type: "button", class: "primary" }, icon("play"), "Start run");
  const formCard = h("section", { class: "panel", "aria-labelledby": "what-h" }, h("h2", { id: "what-h" }, "What to run"),
    h("div", { class: "split" },
      h("div", {}, field("Scenario or setting", target).wrap,
        field("Model", model, "provider/name, e.g. aim/mock, hf/<repo>, openai/gpt-4o-mini").wrap, modelList, organismWrap, rolesBox, capWrap),
      h("div", {}, field("Epochs", epochs, "repeats of every episode").wrap, field("Limit", limit, "run only the first N episodes").wrap,
        field("Seed", seed).wrap, h("label", { class: "check-label" }, noAudit, "Design only: skip the audit variant runs"))),
    designBox,
    h("div", { class: "row", style: "margin-top: 0.9rem" }, planBtn, startBtn));
  const planCard = h("section", { class: "panel", "aria-labelledby": "plan-h", hidden: true });
  const jobCard = h("section", { class: "panel", "aria-labelledby": "job-h", hidden: true });
  main.append(formCard, planCard, jobCard);
  target.addEventListener("change", () => { syncRoles(); syncDesign(); sync(); });
  syncRoles();
  syncDesign();
  sync();

  function request() {
    const [kind, name] = target.value.split(/:(.*)/s);
    const body = { model: model.value.trim(), seed: Number(seed.value || 0), no_audit: noAudit.checked };
    if (kind === "file") body.scenario = name; else body.setting = name;
    if (isMock()) body.model_args = { organism: organism.value };
    if (epochs.value) body.epochs = Number(epochs.value);
    if (limit.value) body.limit = Number(limit.value);
    const design = designArgs();
    if (Object.keys(design).length) body.levels = design;
    const roles = boundRoles();
    if (Object.keys(roles).length) body.model_roles = roles;
    const roleArgs = Object.fromEntries(Object.entries(roles)
      .filter(([r, m]) => m.startsWith("aim/") && roleOrganisms[r]?.value)
      .map(([r]) => [r, { organism: roleOrganisms[r].value }]));
    if (Object.keys(roleArgs).length) body.role_args = roleArgs;
    if (anyPaid() && cap.value) body.cost_limit = Number(cap.value);
    if (anyPaid() && maxTokens.value) body.max_tokens = Number(maxTokens.value);
    return body;
  }

  planBtn.addEventListener("click", async () => {
    planCard.hidden = false;
    clear(planCard).append(h("h2", { id: "plan-h" }, "Plan"), h("p", { class: "muted" }, "Asking aim run for its plan (nothing runs)…"));
    try {
      const out = await api("/api/plan", { method: "POST", body: request() });
      const p = out.plan, c = out.cost;
      append(clear(planCard), [h("h2", { id: "plan-h" }, "Plan"),
        h("dl", { class: "kv" },
          h("dt", {}, "Design"), h("dd", {}, `${p.setting}: ${p.episodes} episodes × ${p.epochs} epochs`),
          h("dt", {}, "Runs"), h("dd", {}, `${p.runs} (${p.run_names.join(", ")})`),
          h("dt", {}, "Model calls"), h("dd", {}, `${p.calls} to ${model.value.trim()} (${p.samples} samples)`),
          (p.roles ?? []).map((r) => [h("dt", {}, `Role ${r.role}`), h("dd", {}, `${r.calls} calls to ${r.model}${r.bound ? "" : " (unbound: the main model)"}`)]),
          h("dt", {}, "Outcome measure"), h("dd", {}, p.dv),
          h("dt", {}, "Rough cost"), h("dd", {}, c.free ? "free" : c.usd === null ? "unknown" : `about $${fmt(c.usd, 2)} (rough)`)),
        h("p", { class: "small muted" }, c.note),
        c.paid ? notice("info", cap.value ? `A cost cap of $${cap.value} applies to the whole run: every call is checked against it before it is sent, and a call that could pass it is not sent.` : "This is a paid model: set a cost cap above before starting.") : null,
        (out.worst_case ?? []).length ? h("div", {}, h("h3", {}, "Worst case under the cap"), out.worst_case.map((line) => h("p", { class: "small" }, line))) : null,
        out.problem ? notice("warn", out.problem) : null,
        h("details", {}, h("summary", {}, "The command this runs"), h("pre", { class: "log", tabindex: "0" }, out.command.join(" ")))]);
    } catch (error) {
      append(clear(planCard), [h("h2", { id: "plan-h" }, "Plan"), errorBox(error),
        error.body?.output?.length ? h("pre", { class: "log", tabindex: "0" }, error.body.output.join("\n")) : null]);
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
        if (s.run_id && s.state !== "refused") {
          const partial = s.state === "failed" || s.state === "stopped";
          after.append(h("a", { class: `button${partial ? "" : " primary"}`, href: `#/results?run=${encodeURIComponent(s.run_id)}` },
            partial ? "See what was recorded" : "Open the results"));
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
