// Fills the studio's figure slots with aim_playground.viz figures (the same SVGs `aim viz` writes).
// Screens emit <figure class="viz-slot" data-viz-figure="NAME" data-viz-run="RUN" hidden> (or
// data-viz-ids="a,b" for compare); this module fills each slot once, as an image (the page's CSP
// forbids the inline styles an inlined SVG would need), sets data-viz-done and unhides it. A
// figure the run cannot draw is never requested and its slot stays hidden. While a figure is
// being drawn (the server can take seconds) the slot shows a sized "Drawing figure…" placeholder
// (data-viz-loading); if drawing fails it says "Figure unavailable" and why (data-viz-failed),
// without data-viz-done, so the studio's fallback chart stays; the console stays quiet.

import { api } from "./ui.js";

const NAMES = {
  verdicts: "checks", effects: "effects", cells: "cells", timeline: "episode",
  "message-flow": "group", compare: "compare",
};
const lists = new Map();

function theme() {
  const set = document.documentElement.getAttribute("data-theme");
  if (set === "light" || set === "dark") return set;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function themed(src) {
  return `${src}${src.includes("?") ? "&" : "?"}theme=${theme()}`;
}

function figuresOf(run) {
  if (!lists.has(run)) {
    lists.set(run, api(`/api/runs/${encodeURIComponent(run)}/figures`).then((r) => r.figures, () => []));
  }
  return lists.get(run);
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

async function reason(src) {
  try {
    const response = await fetch(src, { credentials: "same-origin" });
    if (response.ok) return "the image could not be drawn in this browser.";
    let detail = "";
    try { detail = (await response.json()).error ?? ""; } catch { /* not JSON */ }
    return detail ? `${detail}.` : `the server answered ${response.status}.`;
  } catch {
    return "the studio server did not answer.";
  }
}

async function fill(slot) {
  // data-viz-done only once the figure is in: a fallback chart beside the slot hides on it
  slot.dataset.vizPending = "1";
  const name = NAMES[slot.dataset.vizFigure];
  if (!name) return;
  let src, title, caption = null;
  try {
    if (name === "compare") {
      const ids = (slot.dataset.vizIds ?? "").split(",").filter(Boolean);
      if (ids.length < 2 || ids.length > 6) return;
      src = `/api/compare/figure.svg?ids=${ids.map(encodeURIComponent).join(",")}`;
      title = "The same contrasts, model by model";
    } else {
      const run = slot.dataset.vizRun;
      if (!run) return;
      const found = (await figuresOf(run)).find((f) => f.name === name);
      if (!found) return; // this run cannot draw this figure: the slot stays hidden
      src = slot.dataset.vizSample ? `${found.url}?sample=${encodeURIComponent(slot.dataset.vizSample)}` : found.url;
      title = found.title;
      caption = el("figcaption", { class: "small" },
        el("p", {}, el("strong", {}, "What this shows. "), found.shows),
        el("p", {}, el("strong", {}, "What it does not show. "), found.does_not_show));
      if (name === "checks") {
        const id = encodeURIComponent(run);
        caption.append(el("p", {}, el("a", { href: `/api/runs/${id}/report.html`, download: `${run}-report.html` },
          "Download every figure as one report"), " (a single HTML file that opens offline)."));
      }
    }
  } catch {
    return; /* no list of figures: nothing is promised, so the slot stays hidden */
  }
  const holding = el("div", { class: "viz-loading", role: "status", "aria-busy": "true" }, `Drawing figure: ${title}…`);
  slot.dataset.vizLoading = "1";
  slot.append(holding);
  slot.hidden = false;
  try {
    const img = el("img", { alt: title, src: themed(src), "data-viz-src": src });
    img.style.cssText = "width: 100%; max-width: 880px; height: auto; display: block";
    await img.decode();
    holding.remove();
    slot.append(img);
    if (caption) slot.append(caption);
    slot.dataset.vizDone = "1";
  } catch {
    const why = await reason(themed(src));
    holding.remove();
    const fallback = slot.parentElement?.querySelector(`.viz-fallback[data-viz-fallback="${slot.dataset.vizFigure}"]`);
    slot.append(el("p", { class: "viz-failed small" }, el("strong", {}, `Figure unavailable: ${title}. `),
      `The reason: ${why}`, fallback ? " The studio's own chart below shows the same numbers." : ""));
    slot.dataset.vizFailed = "1";
  } finally {
    delete slot.dataset.vizLoading;
  }
}

function scan(root) {
  for (const slot of root.querySelectorAll("figure.viz-slot:not([data-viz-pending])")) fill(slot);
}

function start() {
  const main = document.getElementById("main");
  if (!main) return;
  scan(main);
  new MutationObserver(() => scan(main)).observe(main, { childList: true, subtree: true });
  // follow the studio's theme toggle (and the system setting under "auto")
  const retheme = () => {
    for (const img of document.querySelectorAll("figure.viz-slot img[data-viz-src]")) {
      img.src = themed(img.dataset.vizSrc);
    }
  };
  new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", retheme);
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
else start();
