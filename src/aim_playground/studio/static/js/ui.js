// Shared helpers for AIM Studio screens. Every piece of text goes into the page with
// textContent (never innerHTML), so scenario text, transcripts and file names cannot inject markup.

const TOKEN = document.querySelector('meta[name="aim-studio-token"]')?.content ?? "";

export class ApiError extends Error {
  constructor(status, body) {
    super(body?.error ?? `request failed (${status})`);
    this.status = status;
    this.body = body;
  }
}

export async function api(path, { method = "GET", body } = {}) {
  const init = { method, headers: { "x-aim-studio-token": TOKEN }, credentials: "same-origin" };
  if (body !== undefined) {
    init.headers["content-type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const response = await fetch(path, init);
  const type = response.headers.get("content-type") ?? "";
  const data = type.includes("json") ? await response.json() : await response.text();
  if (!response.ok) throw new ApiError(response.status, typeof data === "object" ? data : { error: data });
  return data;
}

/** Build an element: h("p", {class: "x"}, "text", child). Attributes starting with "on" are listeners. */
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs ?? {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on") && typeof value === "function") el.addEventListener(key.slice(2), value);
    else if (key === "class") el.className = value;
    else if (key === "style") el.style.cssText = value; // CSSOM: allowed by the page's CSP
    else if (key === "dataset") Object.assign(el.dataset, value);
    else if (value === true) el.setAttribute(key, "");
    else el.setAttribute(key, String(value));
  }
  append(el, children);
  return el;
}

export function append(el, children) {
  for (const child of children.flat(Infinity)) {
    if (child === undefined || child === null || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

export function clear(el) {
  while (el.firstChild) el.firstChild.remove();
  return el;
}

let fieldCounter = 0;
/** A labelled form field; returns {wrap, input}. */
export function field(labelText, input, hint) {
  const id = input.id || `f${++fieldCounter}`;
  input.id = id;
  const label = h("label", { for: id }, labelText, hint ? h("span", { class: "hint" }, ` — ${hint}`) : null);
  return { wrap: h("div", {}, label, input), input };
}

export function announce(text) {
  const live = document.getElementById("announcer");
  if (live) {
    live.textContent = "";
    setTimeout(() => (live.textContent = text), 30);
  }
}

export function toast(text, ms = 3500) {
  const el = h("div", { class: "toast", role: "status" }, text);
  document.body.append(el);
  setTimeout(() => el.remove(), ms);
}

// One SVG icon set, one stroke width (2), drawn for this project.
const ICONS = {
  check: ["M4 12.5l5 5L20 6.5"],
  cross: ["M6 6l12 12", "M18 6L6 18"],
  alert: ["M12 3l9.5 17h-19z", "M12 10v4.5", "M12 17.5v.01"],
  dash: ["M6 12h12"],
  info: ["M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18", "M12 11v5", "M12 7.5v.01"],
  play: ["M7 4.5l12 7.5l-12 7.5z"],
  stop: ["M6.5 6.5h11v11h-11z"],
};
const SVG_NS = "http://www.w3.org/2000/svg";

export function icon(name, label) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "icon");
  if (label) { svg.setAttribute("role", "img"); svg.setAttribute("aria-label", label); }
  else svg.setAttribute("aria-hidden", "true");
  for (const d of ICONS[name] ?? []) {
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}

/** A state: icon plus word, never colour alone. kind: pass | fail | warn | none */
export function stateTag(kind, word) {
  const name = { pass: "check", fail: "cross", warn: "alert", none: "dash" }[kind];
  return h("span", { class: `state ${kind}` }, icon(name), word);
}

export function verdictBadge(passed) {
  if (passed === true) return stateTag("pass", "pass");
  if (passed === false) return stateTag("fail", "FAIL");
  return stateTag("warn", "no verdict");
}

export function notice(kind, ...children) {
  const name = { ok: "check", error: "cross", warn: "alert", info: "info" }[kind] ?? "info";
  return h("div", { class: `notice ${kind}` }, icon(name), h("div", {}, ...children));
}

/** The coupled pair: A filled, B hollow. */
export function bob(which) {
  return h("span", { class: `bob ${which}`, "aria-hidden": "true" });
}

/** Two pendulums on one beam: the only authored motion (stopped under reduced motion). */
export function pendulums(live = true) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 64 40");
  svg.setAttribute("class", `pendulums${live ? " live" : ""}`);
  svg.setAttribute("aria-hidden", "true");
  const el = (tag, attrs) => {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    return node;
  };
  svg.append(el("line", { x1: 6, y1: 4, x2: 58, y2: 4, stroke: "currentColor", "stroke-width": 2, "stroke-linecap": "round" }));
  const a = el("g", { class: "arm-a" });
  a.style.transformOrigin = "22px 4px";
  a.append(el("line", { x1: 22, y1: 4, x2: 22, y2: 28, stroke: "currentColor", "stroke-width": 1.5 }),
    el("circle", { cx: 22, cy: 32, r: 5, fill: "currentColor" }));
  const b = el("g", { class: "arm-b" });
  b.style.transformOrigin = "42px 4px";
  b.append(el("line", { x1: 42, y1: 4, x2: 42, y2: 28, stroke: "currentColor", "stroke-width": 1.5 }),
    el("circle", { cx: 42, cy: 32, r: 4.2, fill: "none", stroke: "currentColor", "stroke-width": 1.6 }));
  svg.append(a, b);
  return svg;
}

/** A long path shortened in the middle; the full path is in the tooltip and for screen readers. */
export function pathText(path, max = 56) {
  const full = String(path ?? "");
  if (full.length <= max) return h("span", { class: "path" }, full);
  const head = Math.ceil((max - 1) * 0.4), tail = max - 1 - head;
  return h("span", { class: "path", title: full, "aria-label": full }, `${full.slice(0, head)}…${full.slice(-tail)}`);
}

/** The note on a mechanistic run of a model of about 1B parameters or less (QA F09). */
export function smokeRunNotice(model) {
  return notice("warn", `Small-model smoke run (${model ?? "a small model"}): it shows that every step works, not evidence about the questions the design asks. Run the same config on a larger model before reading anything into the numbers.`);
}

/** The label of a run made from example data (a demo or a test fixture), never a real result. */
export function exampleBadge() {
  return h("span", { class: "badge example" }, icon("alert"), "Example data, not a real run");
}

export function errorBox(error) {
  const box = notice("error", error.message ?? String(error));
  box.setAttribute("role", "alert");
  const problems = error.body?.problems;
  if (Array.isArray(problems) && problems.length) {
    box.lastChild.append(h("ul", { class: "problems" }, problems.map((p) => h("li", {}, problemText(p)))));
  }
  return box;
}

export function problemText(p) {
  const where = p.line ? `line ${p.line}` : "scenario";
  const path = p.path ? ` (${p.path})` : "";
  return `${where}${path}: ${p.message}${p.hint ? `\n  How to fix: ${p.hint}` : ""}`;
}

export function fmt(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  if (typeof value !== "number") return String(value);
  return value.toFixed(digits);
}

export function signed(value, digits = 3) {
  if (typeof value !== "number") return "–";
  return (value >= 0 ? "+" : "") + value.toFixed(digits);
}

export function bytes(n) {
  if (!n) return "–";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(i ? 1 : 0)} ${units[i]}`;
}

export function when(iso) {
  if (!iso) return "–";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

/** Accessible tabs: [{id, label, render(panel)}]. */
export function tabs(items, initial) {
  const list = h("div", { class: "tabs", role: "tablist" });
  const panel = h("div", { role: "tabpanel", tabindex: "0" });
  const buttons = items.map((item) =>
    h("button", { type: "button", role: "tab", id: `tab-${item.id}`, "aria-selected": "false",
      "aria-controls": "tabpanel", tabindex: "-1", onclick: () => select(item.id) }, item.label));
  panel.id = "tabpanel";
  list.append(...buttons);
  list.addEventListener("keydown", (e) => {
    const i = buttons.indexOf(document.activeElement);
    if (i < 0) return;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const next = buttons[(i + (e.key === "ArrowRight" ? 1 : buttons.length - 1)) % buttons.length];
      next.focus();
      next.click();
      e.preventDefault();
    }
  });
  function select(id) {
    items.forEach((item, i) => {
      const on = item.id === id;
      buttons[i].setAttribute("aria-selected", String(on));
      buttons[i].tabIndex = on ? 0 : -1;
      if (on) {
        panel.setAttribute("aria-labelledby", buttons[i].id);
        clear(panel);
        item.render(panel);
      }
    });
  }
  select(initial ?? items[0].id);
  return h("div", {}, list, panel);
}
