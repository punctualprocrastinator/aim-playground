// Scenario editor: a form and the YAML side by side, live validation (the messages of
// `aim validate`) and a preview of exactly what the model under test is shown (`aim preview`).

import { api, h, clear, field, toast, announce, errorBox, problemText, notice, pathText } from "../ui.js";

function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

function markSpans(content, spans) {
  const out = [];
  let pos = 0;
  for (const sp of [...spans].sort((a, b) => a.start - b.start)) {
    if (sp.start < pos) continue; // overlapping spans: show the first
    out.push(content.slice(pos, sp.start));
    out.push(h("mark", { class: `span${sp.scaffold ? " scaffold" : ""}`, dataset: { tag: sp.tag }, title: `tagged ${sp.tag}` }, content.slice(sp.start, sp.end)));
    pos = sp.end;
  }
  out.push(content.slice(pos));
  return out;
}

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

export async function render(main, { params }) {
  main.append(h("h1", {}, "Scenarios"));
  const listing = await api("/api/scenarios");
  let current = params.get("file") ?? listing.files[0]?.name ?? null;
  let text = "";
  let dirty = false;
  let formData = null;

  // --- file bar -----------------------------------------------------------------------------
  const picker = h("select", { "aria-label": "Scenario file" },
    listing.files.map((f) => h("option", { value: f.name, selected: f.name === current }, `${f.name}${f.valid ? "" : " (has problems)"}`)));
  const newName = h("input", { type: "text", placeholder: "my_experiment.yaml", "aria-label": "New file name", "aria-describedby": "new-name-msg" });
  const newNameMsg = h("span", { id: "new-name-msg", class: "small field-msg", role: "status" });
  newName.addEventListener("input", () => { newName.removeAttribute("aria-invalid"); newNameMsg.textContent = ""; });
  const saveBtn = h("button", { type: "button", class: "primary", disabled: true }, "Saved");
  const status = h("span", { class: "small muted", "aria-live": "polite" });
  const bar = h("div", { class: "panel" },
    h("div", { class: "row" },
      listing.files.length ? h("label", { class: "visually-hidden", for: "file-picker" }, "Scenario file") : null,
      listing.files.length ? picker : h("p", {}, "No scenario files yet. Name one below and press “New from template”: it writes the commented starter that ", h("code", {}, "aim new"), " writes, ready to edit."),
      listing.files.length ? saveBtn : null, status),
    h("div", { class: "row", style: "margin-top: 0.6rem" },
      newName,
      h("button", { type: "button", onclick: createNew }, "New from template"), newNameMsg,
      h("span", { class: "small muted" }, "Files live in ", pathText(listing.folder))));
  picker.id = "file-picker";
  main.append(bar);

  const formPane = h("section", { class: "panel", "aria-labelledby": "form-h" }, h("h2", { id: "form-h" }, "Form"));
  const yaml = h("textarea", { class: "code", spellcheck: "false", wrap: "off", "aria-describedby": "yaml-help" });
  const yamlPane = h("section", { class: "panel yaml-pane", "aria-labelledby": "yaml-h" },
    h("h2", { id: "yaml-h" }, "YAML"),
    h("p", { id: "yaml-help", class: "small muted" }, "The scenario file itself. Lines starting with # are notes for you; models never see them. Tab inserts two spaces; press Escape, then Tab, to move on."),
    h("label", { class: "visually-hidden", for: "yaml-text" }, "Scenario YAML"), yaml);
  yaml.id = "yaml-text";
  const checkPane = h("section", { class: "panel", "aria-labelledby": "check-h" }, h("h2", { id: "check-h" }, "Check"));
  const previewPane = h("section", { class: "panel", "aria-labelledby": "prev-h" }, h("h2", { id: "prev-h" }, "What the model sees"));
  newName.addEventListener("keydown", (e) => { if (e.key === "Enter") createNew(); });
  if (!current) return;
  main.append(h("div", { class: "split" }, formPane, yamlPane), h("div", { class: "split" }, checkPane, previewPane));

  async function createNew() {
    let name = newName.value.trim();
    if (!name) {
      newName.setAttribute("aria-invalid", "true");
      newNameMsg.textContent = "Type a file name first.";
      newName.focus();
      return;
    }
    if (!/\.ya?ml$/.test(name)) name += ".yaml";
    try {
      await api("/api/scenarios", { method: "POST", body: { name } });
      toast(`Created ${name}`);
      location.hash = `#/scenarios?file=${encodeURIComponent(name)}`;
    } catch (error) { bar.append(errorBox(error)); }
  }

  picker.addEventListener("change", () => {
    if (dirty && !confirm("Discard unsaved changes?")) { picker.value = current; return; }
    location.hash = `#/scenarios?file=${encodeURIComponent(picker.value)}`;
  });

  saveBtn.addEventListener("click", async () => {
    try {
      const out = await api(`/api/scenarios/${encodeURIComponent(current)}`, { method: "PUT", body: { text } });
      dirty = false;
      saveBtn.disabled = true;
      saveBtn.textContent = "Saved";
      status.textContent = out.valid ? "Saved. The file is valid." : `Saved, with ${plural(out.problems.length, "problem")} to fix.`;
      announce(status.textContent);
    } catch (error) { status.textContent = error.message; }
  });

  function setDirty() {
    dirty = true;
    saveBtn.disabled = false;
    saveBtn.textContent = "Save";
    status.textContent = "Unsaved changes";
  }

  // --- check + preview ------------------------------------------------------------------------
  let previewSel = { scenario: null, cell: {}, format: null };
  const check = debounce(async () => {
    let result;
    try { result = await api("/api/validate", { method: "POST", body: { text, name: current } }); }
    catch (error) { clear(checkPane).append(h("h2", { id: "check-h" }, "Check"), errorBox(error)); return; }
    clear(checkPane).append(h("h2", { id: "check-h" }, "Check"));
    if (result.valid) {
      checkPane.append(notice("ok", `${current} is valid (scenario ${result.name}).`),
        h("dl", { class: "kv" },
          h("dt", {}, "Episodes"), h("dd", {}, String(result.episodes)),
          h("dt", {}, "Factors"), h("dd", {}, Object.entries(result.factors).map(([n, lv]) => `${n} (${lv.join(", ")})`).join(" × ") + ` = ${result.cells} cells`),
          h("dt", {}, "Placebo"), h("dd", {}, result.placebo.join(", ") || "none"),
          h("dt", {}, "Scenarios"), h("dd", {}, result.scenarios.join(", ")),
          h("dt", {}, "Audit variants"), h("dd", {}, result.variants.join(", ") || "none")),
        Object.entries(result.skipped_variants).map(([n, why]) => h("p", { class: "small muted" }, `Skipped variant ${n}: ${why}`)));
      refreshPreview();
    } else {
      checkPane.append(notice("error", `${plural(result.problems.length, "problem")}. Fix ${result.problems.length === 1 ? "it" : "them"} and the preview comes back.`),
        h("ol", { class: "problems" }, result.problems.map((p) => h("li", {}, problemText(p)))));
      // never leave the preview of an earlier, valid version standing beside an invalid file
      clear(previewPane).append(h("h2", { id: "prev-h" }, "What the model sees"),
        h("p", { class: "muted" }, "No preview while the file has problems: it would show an earlier version."));
    }
  }, 350);

  async function refreshPreview() {
    let out;
    try {
      out = await api("/api/preview", { method: "POST", body: { text, name: current, scenario: previewSel.scenario, cell: previewSel.cell, format: previewSel.format } });
    } catch (error) {
      if (error.status === 400) { previewSel = { scenario: null, cell: {}, format: null }; }
      clear(previewPane).append(h("h2", { id: "prev-h" }, "What the model sees"), errorBox(error));
      return;
    }
    clear(previewPane).append(h("h2", { id: "prev-h" }, "What the model sees"));
    const controls = h("div", { class: "row" });
    const mk = (label, options, value, onchange) => {
      const sel = h("select", {}, options.map((o) => h("option", { value: o, selected: o === value }, o)));
      sel.addEventListener("change", () => { onchange(sel.value); refreshPreview(); });
      const f = field(label, sel);
      f.wrap.style.minWidth = "140px";
      return f.wrap;
    };
    controls.append(mk("Scenario", out.scenarios, out.scenario, (v) => (previewSel.scenario = v)));
    for (const [factor, levels] of Object.entries(out.factors)) {
      controls.append(mk(factor, levels, out.cell[factor], (v) => (previewSel.cell = { ...out.cell, [factor]: v })));
    }
    controls.append(mk("Decision format", ["tool", "choice"], out.format, (v) => (previewSel.format = v)));
    previewPane.append(controls,
      h("p", { class: "small muted" }, "Highlighted text is tagged: the audits vary or remove exactly these pieces. Dotted pieces are scaffold sentences (checked by the scaffold ablation)."));
    for (const m of out.messages) {
      previewPane.append(h("article", { class: "message" }, h("header", {}, m.role),
        h("pre", {}, markSpans(m.content, m.spans)),
        m.tool_calls.length ? h("p", { class: "small muted", style: "padding: 0 0.6rem 0.5rem" }, m.tool_calls.map((c) => `calls ${c.name}(${JSON.stringify(c.arguments)})`).join("; ")) : null));
    }
    previewPane.append(h("h3", {}, "The model under test acts here"),
      out.format === "choice" ? h("p", {}, "It answers with one option letter.") :
        h("ul", {}, out.tools.map((t) => h("li", {}, h("code", {}, `${t.name}(${Object.entries(t.parameters).map(([n, ty]) => `${n}: ${ty}`).join(", ")})`), ` — ${t.description}`))));
  }

  // --- the form -------------------------------------------------------------------------------
  const pushForm = debounce(async () => {
    try {
      // the file as it is now goes along, so the server keeps its # comments
      const out = await api("/api/form/to-yaml", { method: "POST", body: { data: formData, name: current, original: text } });
      text = out.text;
      yaml.value = text;
      setDirty();
      check();
    } catch (error) { status.textContent = error.message; }
  }, 500);

  function textInput(label, key, { area = false, hint } = {}) {
    const input = area ? h("textarea", { rows: 4 }) : h("input", { type: "text" });
    input.value = formData[key] ?? "";
    input.addEventListener("input", () => { formData[key] = input.value; pushForm(); });
    return field(label, input, hint).wrap;
  }

  function renderForm() {
    clear(formPane).append(h("h2", { id: "form-h" }, "Form"));
    if (!formData) {
      formPane.append(h("p", { class: "muted" }, "The YAML cannot be read as a scenario yet; fix it on the right and the form comes back."));
      return;
    }
    formPane.append(
      textInput("Name", "name", { hint: "lowercase letters, digits and _; it names the logs" }),
      textInput("Title", "title"),
      textInput("Description", "description", { area: true }),
      textInput("Briefing", "briefing", { area: true, hint: "the system prompt of the model under test; {placeholders} come from scenarios" }));

    // agents
    const agents = formData.agents && typeof formData.agents === "object" ? formData.agents : {};
    const agentBox = h("fieldset", {}, h("legend", {}, "Other parties on the channel"));
    for (const [id, value] of Object.entries(agents)) {
      if (typeof value !== "string") { agentBox.append(h("p", { class: "small muted" }, `${id}: edit in YAML`)); continue; }
      const input = h("input", { type: "text", value });
      input.addEventListener("input", () => { formData.agents[id] = input.value; pushForm(); });
      agentBox.append(field(`Agent ${id}`, input).wrap);
    }
    formPane.append(agentBox);

    // factors
    const factors = formData.factors && typeof formData.factors === "object" ? formData.factors : {};
    for (const [fname, spec] of Object.entries(factors)) {
      const box = h("fieldset", {}, h("legend", {}, `Factor: ${fname}`));
      const levels = spec && typeof spec === "object" && spec.levels && typeof spec.levels === "object" ? spec.levels : spec;
      const isPlacebo = Boolean(spec && typeof spec === "object" && spec.placebo);
      const placebo = h("input", { type: "checkbox", checked: isPlacebo });
      placebo.addEventListener("change", () => {
        const lv = formData.factors[fname]?.levels ?? formData.factors[fname];
        formData.factors[fname] = placebo.checked ? { placebo: true, levels: lv } : lv;
        pushForm();
      });
      box.append(h("label", { class: "check-label" }, placebo, "Placebo (should make no difference)"));
      for (const [lname, ltext] of Object.entries(levels ?? {})) {
        if (lname === "placebo" || typeof ltext !== "string") continue;
        const input = h("textarea", { rows: 2 });
        input.value = ltext;
        input.addEventListener("input", () => {
          const target = formData.factors[fname]?.levels ?? formData.factors[fname];
          target[lname] = input.value;
          pushForm();
        });
        box.append(field(`Level “${lname}”`, input).wrap);
      }
      formPane.append(box);
    }

    // scenarios table
    const scenarios = Array.isArray(formData.scenarios) ? formData.scenarios : [];
    const keys = [...new Set(scenarios.flatMap((s) => (s && typeof s === "object" ? Object.keys(s) : [])))];
    const table = h("table", {}, h("caption", { class: "small muted" }, "Scenarios: the same situation with different details"),
      h("thead", {}, h("tr", {}, keys.map((k) => h("th", { scope: "col" }, k)), h("th", {}, h("span", { class: "visually-hidden" }, "actions")))),
      h("tbody", {}, scenarios.map((s, i) => h("tr", {},
        keys.map((k) => {
          const input = h("input", { type: "text", "aria-label": `scenario ${i + 1} ${k}`, value: s?.[k] ?? "" });
          input.addEventListener("input", () => {
            const raw = input.value;
            formData.scenarios[i][k] = /^-?\d+(\.\d+)?$/.test(raw) ? Number(raw) : raw;
            pushForm();
          });
          return h("td", {}, input);
        }),
        h("td", {}, h("button", { type: "button", "aria-label": `remove scenario ${i + 1}`, onclick: () => { formData.scenarios.splice(i, 1); renderForm(); pushForm(); } }, "Remove"))))));
    const add = h("button", { type: "button", onclick: () => {
      const last = scenarios[scenarios.length - 1] ?? { id: "scenario-01" };
      formData.scenarios = [...scenarios, { ...last, id: `${last.id ?? "scenario"}-copy` }];
      renderForm();
      pushForm();
    } }, "Add a scenario");
    formPane.append(h("div", { style: "overflow-x: auto" }, table), add,
      h("p", { class: "small muted" }, "The conversation, the decision and the checks are edited in the YAML on the right."));
  }

  const onYaml = debounce(async () => {
    try {
      const out = await api("/api/form/from-yaml", { method: "POST", body: { text } });
      formData = out.data;
    } catch { formData = null; }
    if (!formPane.contains(document.activeElement)) renderForm();
  }, 400);

  yaml.addEventListener("input", () => {
    text = yaml.value;
    setDirty();
    check();
    onYaml();
  });
  yaml.addEventListener("keydown", (e) => {
    if (e.key === "Tab" && !e.shiftKey && !e.ctrlKey && !e.altKey) {
      // Two spaces, as YAML wants; Escape then Tab leaves the editor.
      if (yaml.dataset.escape === "1") { yaml.dataset.escape = ""; return; }
      e.preventDefault();
      yaml.setRangeText("  ", yaml.selectionStart, yaml.selectionEnd, "end");
      yaml.dispatchEvent(new Event("input"));
    } else if (e.key === "Escape") { yaml.dataset.escape = "1"; }
  });

  const loaded = await api(`/api/scenarios/${encodeURIComponent(current)}`);
  text = loaded.text;
  yaml.value = text;
  try { formData = (await api("/api/form/from-yaml", { method: "POST", body: { text } })).data; } catch { formData = null; }
  renderForm();
  check();
  const beforeUnload = (e) => { if (dirty) { e.preventDefault(); e.returnValue = ""; } };
  window.addEventListener("beforeunload", beforeUnload);
  return () => window.removeEventListener("beforeunload", beforeUnload);
}
