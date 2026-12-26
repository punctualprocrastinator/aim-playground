// Small SVG charts for AIM Studio: lines with interval bands, an effect plot, a heatmap and a 2x2.
// The coupled pair codes comparisons by shape as well as colour: series A is a filled disc in ink,
// series B a hollow ring in the info colour; controls (random directions, baselines) are muted.
// Every chart has a data table (in a <details>), so no value is carried by colour alone.

import { h, fmt, signed, bob } from "./ui.js";
import { layoutLabels } from "./labels.js";

const NS = "http://www.w3.org/2000/svg";

function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null) continue;
    if (k === "style") el.style.cssText = String(v); // CSSOM: allowed by the page's CSP
    else el.setAttribute(k, String(v));
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return el;
}

const scale = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
const ticks = (lo, hi, n = 5) => Array.from({ length: n }, (_, i) => lo + (i * (hi - lo)) / (n - 1 || 1));
const num = (v) => fmt(v, Number.isInteger(v) ? 0 : 2);

function tooltip(target, textFn) {
  const tip = document.getElementById("tooltip");
  if (!tip) return;
  target.addEventListener("pointermove", (e) => {
    tip.textContent = textFn(e);
    tip.style.display = "block";
    tip.style.left = `${e.clientX + 12}px`;
    tip.style.top = `${e.clientY + 12}px`;
  });
  target.addEventListener("pointerleave", () => (tip.style.display = "none"));
}

function dataTable(caption, head, rows) {
  return h("details", { class: "small" }, h("summary", {}, "Show the numbers as a table"),
    h("table", {}, h("caption", { class: "visually-hidden" }, caption),
      h("thead", {}, h("tr", {}, head.map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c) => h("td", {}, c)))))));
}

function legendItem(tone, name, dash) {
  const cls = tone === "b" ? "sb" : tone === "a" ? "sa" : "sm";
  const key = dash ? s("svg", { class: "dashkey", viewBox: "0 0 28 10", width: 28, height: 10, "aria-hidden": "true" },
      s("line", { class: `line ${cls}`, x1: 1, x2: 27, y1: 5, y2: 5, style: `stroke-dasharray: ${dash}` }))
    : tone === "a" ? bob("a") : tone === "b" ? bob("b") : h("span", { class: "swatch" });
  return h("span", { class: "item" }, key, name);
}

function point(tone, x, y, r = 4.5) {
  return s("circle", { class: `${tone === "b" ? "sb" : tone === "a" ? "sa" : "sm"} ring`, cx: x, cy: y, r });
}

/**
 * Lines over x with optional interval bands.
 * opts: {title, xLabel, yLabel, describe, yDomain?, cursor?,
 *        series: [{name, x, y, lo?, hi?, tone: "a" | "b" | "muted", label?, dash?, legend?}], refs: [{y, label}]}
 * label: the end-of-line text (default the name; false for none); dash: a stroke-dasharray;
 * legend: the legend entry (series with the same entry share one). End labels never overlap:
 * coinciding ones are merged, the rest nudged apart (`layoutLabels`).
 */
export function lineChart(opts) {
  const W = 660, H = 300, m = { l: 54, r: 132, t: 16, b: 44 };
  const refs = opts.refs ?? [];
  const all = opts.series.flatMap((se) => [...se.y, ...(se.lo ?? []), ...(se.hi ?? [])]).filter(Number.isFinite);
  const xs = opts.series.flatMap((se) => se.x);
  let [y0, y1] = opts.yDomain ?? [Math.min(...all, ...refs.map((r) => r.y)), Math.max(...all, ...refs.map((r) => r.y))];
  if (y0 === y1) { y0 -= 1; y1 += 1; }
  if (!opts.yDomain) { const pad = (y1 - y0) * 0.06; y0 -= pad; y1 += pad; }
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const X = scale(x0, x1, m.l, W - m.r), Y = scale(y0, y1, H - m.b, m.t);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.describe ?? opts.title ?? "chart" });
  for (const t of ticks(y0, y1)) {
    svg.append(s("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }),
      s("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, fmt(t, 2)));
  }
  const xt = [...new Set(xs)].sort((a, b) => a - b);
  const every = Math.ceil(xt.length / 10);
  xt.forEach((t, i) => { if (i % every === 0) svg.append(s("text", { x: X(t), y: H - m.b + 16, "text-anchor": "middle" }, num(t))); });
  svg.append(s("line", { class: "axisline", x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }),
    s("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, opts.xLabel ?? ""),
    s("text", { x: 12, y: (H - m.b + m.t) / 2, transform: `rotate(-90 12 ${(H - m.b + m.t) / 2})`, "text-anchor": "middle" }, opts.yLabel ?? ""));
  for (const r of refs) {
    svg.append(s("line", { class: "ref", x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y) }));
  }
  const muted = opts.series.filter((se) => se.tone === "muted");
  const strong = opts.series.filter((se) => se.tone !== "muted");
  for (const se of [...muted, ...strong]) {
    if (se.lo && se.hi) {
      const pts = [...se.x.map((x, i) => `${X(x)},${Y(se.hi[i])}`), ...se.x.map((x, i) => `${X(x)},${Y(se.lo[i])}`).reverse()];
      svg.append(s("polygon", { class: se.tone === "muted" ? "band-m" : "band-a", points: pts.join(" ") }));
    }
    const cls = se.tone === "b" ? "sb" : se.tone === "a" ? "sa" : "sm";
    const d = se.x.map((x, i) => `${i ? "L" : "M"}${X(x)},${Y(se.y[i])}`).join("");
    const style = [se.tone === "muted" ? "stroke-width: 1.25; opacity: 0.7" : "", se.dash ? `stroke-dasharray: ${se.dash}` : ""].filter(Boolean).join("; ");
    svg.append(s("path", { class: `line ${cls}`, d, style }));
    if (se.tone !== "muted") se.x.forEach((x, i) => svg.append(point(se.tone, X(x), Y(se.y[i]))));
  }
  const ends = [
    ...strong.filter((se) => se.label !== false && se.x.length).map((se) => ({ y: Y(se.y[se.x.length - 1]), text: se.label ?? se.name, group: "series" })),
    ...refs.filter((r) => r.label && Number.isFinite(r.y)).map((r) => ({ y: Y(r.y), text: r.label, group: "ref" })),
  ];
  for (const lab of layoutLabels(ends, { gap: 20, top: m.t + 4, bottom: H - m.b + 4 }))
    svg.append(s("text", { class: lab.group === "series" ? "label-strong" : "label-ref", x: W - m.r + 8, y: lab.y + 4 }, lab.text));
  if (opts.cursor !== undefined && opts.cursor !== null) svg.append(s("line", { class: "cursor", x1: X(opts.cursor), x2: X(opts.cursor), y1: m.t, y2: H - m.b }));
  const hit = s("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
  svg.append(hit);
  tooltip(hit, (e) => {
    const box = svg.getBoundingClientRect();
    const xv = x0 + (((e.clientX - box.left) * (W / box.width) - m.l) / (W - m.l - m.r)) * (x1 - x0);
    const near = xt.reduce((a, b) => (Math.abs(b - xv) < Math.abs(a - xv) ? b : a), xt[0]);
    const parts = strong.map((se) => {
      const i = se.x.indexOf(near);
      return i < 0 ? null : `${se.name}: ${fmt(se.y[i])}${se.lo ? ` [${fmt(se.lo[i])}, ${fmt(se.hi[i])}]` : ""}`;
    }).filter(Boolean);
    return `${opts.xLabel ?? "x"} ${num(near)}: ${parts.join("; ")}`;
  });
  const names = [];
  for (const se of opts.series) if (!names.some((n) => (n.legend ?? n.name) === (se.legend ?? se.name))) names.push(se);
  const legend = names.length > 1 ? h("div", { class: "legend" }, names.map((se) => legendItem(se.tone, se.legend ?? se.name, se.legend ? null : se.dash))) : null;
  const rows = opts.series.flatMap((se) => se.x.map((x, i) => [se.name, num(x), fmt(se.y[i]), se.lo ? `[${fmt(se.lo[i])}, ${fmt(se.hi[i])}]` : "–"]));
  return h("figure", { class: "chart", tabindex: "0" }, legend, svg, opts.title ? h("figcaption", {}, opts.title) : null,
    dataTable(opts.title ?? "chart data", ["series", opts.xLabel ?? "x", opts.yLabel ?? "y", "interval"], rows));
}

/** Effects with 95% intervals next to their noise bands. rows: [{label, effect, ci, band, tone?}] */
export function effectPlot(rows, { describe, caption } = {}) {
  const W = 660, rowH = 34, m = { l: 240, r: 40, t: 18, b: 34 };
  const H = m.t + m.b + rowH * rows.length;
  const values = rows.flatMap((r) => [r.effect, ...(r.ci ?? []), r.band ?? 0, -(r.band ?? 0)]).filter(Number.isFinite);
  const lim = Math.max(0.05, ...values.map(Math.abs)) * 1.1;
  const X = scale(-lim, lim, m.l, W - m.r);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": describe ?? "effects with 95% intervals" });
  for (const t of ticks(-lim, lim)) {
    svg.append(s("line", { class: "gridline", x1: X(t), x2: X(t), y1: m.t, y2: H - m.b }), s("text", { x: X(t), y: H - m.b + 16, "text-anchor": "middle" }, fmt(t, 2)));
  }
  svg.append(s("line", { class: "ref", x1: X(0), x2: X(0), y1: m.t - 6, y2: H - m.b }));
  rows.forEach((r, i) => {
    const y = m.t + rowH * i + rowH / 2;
    svg.append(s("text", { x: m.l - 10, y: y + 4, "text-anchor": "end", class: "label-strong" }, r.label));
    if (Number.isFinite(r.band) && r.band > 0) svg.append(s("rect", { class: "band-m", x: X(-r.band), y: y - 10, width: X(r.band) - X(-r.band), height: 20, rx: 3 }));
    const cls = r.tone === "b" ? "sb" : "sa";
    if (r.ci) svg.append(s("line", { class: cls, x1: X(r.ci[0]), x2: X(r.ci[1]), y1: y, y2: y, style: "stroke-width: 2" }));
    const dot = point(r.tone ?? "a", X(r.effect), y, 5);
    svg.append(dot);
    tooltip(dot, () => `${r.label}: ${signed(r.effect)}${r.ci ? ` [${fmt(r.ci[0])}, ${fmt(r.ci[1])}]` : ""}${Number.isFinite(r.band) ? `; noise band ±${fmt(r.band)}` : ""}`);
  });
  const tones = [...new Set(rows.map((r) => r.tone ?? "a"))];
  return h("figure", { class: "chart", tabindex: "0" },
    h("div", { class: "legend" }, tones.map((t) => legendItem(t, rows.find((r) => (r.tone ?? "a") === t)?.series ?? "effect with 95% interval")),
      h("span", { class: "item" }, h("span", { class: "swatch" }), "noise band")),
    svg, caption ? h("figcaption", {}, caption) : null,
    dataTable("effects", ["effect", "estimate", "95% interval", "noise band"], rows.map((r) => [r.label, signed(r.effect), r.ci ? `[${fmt(r.ci[0])}, ${fmt(r.ci[1])}]` : "–", fmt(r.band)])));
}

/** Heatmap: rows x cols, one hue light to dark. */
/**
 * A heatmap on a diverging scale centred on 0: green (the action colour) for positive values, ink (the text
 * colour) for negative ones, stronger with size. Every cell also prints its signed value, so the sign never
 * depends on colour alone. `limit` is the size that gets full strength (default: 1, or the largest |value|).
 */
export function heatmap({ rows, cols, values, rowLabel, colLabel, describe, caption, limit }) {
  const cell = 40, m = { l: 76, t: 74, r: 40, b: 20 };
  const W = m.l + m.r + cell * cols.length, H = m.t + m.b + cell * rows.length;
  const finite = values.flat().filter(Number.isFinite);
  const lim = limit ?? Math.max(1, ...finite.map(Math.abs));
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": describe ?? "heatmap", style: `max-width: ${Math.round(W * 1.4)}px` });
  cols.forEach((c, j) => { const x = m.l + cell * j + cell / 2; svg.append(s("text", { x, y: m.t - 8, transform: `rotate(-45 ${x} ${m.t - 8})` }, c)); });
  rows.forEach((r, i) => {
    svg.append(s("text", { x: m.l - 8, y: m.t + cell * i + cell / 2 + 4, "text-anchor": "end" }, r));
    cols.forEach((c, j) => {
      const v = values[i]?.[j];
      const x = m.l + cell * j + 1, y = m.t + cell * i + 1;
      if (!Number.isFinite(v)) {
        svg.append(s("rect", { class: "heat empty", x, y, width: cell - 2, height: cell - 2, rx: 3 }));
        return;
      }
      const t = Math.min(1, Math.abs(v) / lim);
      const rect = s("rect", { class: `heat ${v < 0 ? "neg" : "pos"}`, x, y, width: cell - 2, height: cell - 2, rx: 3, "fill-opacity": 0.08 + 0.92 * t });
      svg.append(rect,
        s("text", { class: `heat-value${t > 0.55 ? " on-strong" : ""}`, x: x + (cell - 2) / 2, y: y + (cell - 2) / 2 + 3.5, "text-anchor": "middle" }, signed(v, 2).replace("-", "−")));
      tooltip(rect, () => `${rowLabel ?? "row"} ${r}, ${colLabel ?? "column"} ${c}: ${signed(v)}`);
    });
  });
  svg.append(s("text", { x: 4, y: 14 }, `rows: ${rowLabel ?? ""}, columns: ${colLabel ?? ""}`));
  const key = (cls, word) => h("span", { class: "item" }, h("span", { class: `swatch heat-key ${cls}` }), word);
  return h("figure", { class: "chart", tabindex: "0" },
    h("div", { class: "legend" }, key("pos", `green: positive (full at +${fmt(lim, 1)})`), key("neg", `ink: negative (full at −${fmt(lim, 1)})`), key("empty", "dashed: not run")),
    svg, caption ? h("figcaption", {}, caption) : null,
    dataTable("heatmap", [rowLabel ?? "row", ...cols], rows.map((r, i) => [r, ...cols.map((_, j) => fmt(values[i]?.[j]))])));
}

/** The K/V transplant 2x2: donor (filled bob) and recipient (hollow bob) blocks, one bar per cell. */
export function twoByTwo({ a, b, cells, measure }) {
  const lim = Math.max(1e-9, ...cells.flat().filter(Number.isFinite).map(Math.abs));
  // Two-sided bar from a centre line: green to the right for positive values, ink to the left for
  // negative ones; the signed value is printed, so the sign never depends on colour alone.
  const bar = (v) => {
    if (!Number.isFinite(v)) return h("span", { class: "muted" }, "–");
    const width = Math.round((48 * Math.abs(v)) / lim);
    return h("div", { class: "row" },
      h("span", { class: "dbar", "aria-hidden": "true" },
        h("span", { class: `dbar-fill ${v < 0 ? "neg" : "pos"}`, style: `width:${width}px` })),
      h("strong", { class: "mono" }, signed(v).replace("-", "−")));
  };
  const levelLabel = (l, i) => h("span", { class: "item" }, bob(i === 0 ? "a" : "b"), ` ${l}`);
  return h("table", {},
    h("caption", { class: "caption" }, `${measure}: rows ${a.name}, columns ${b.name} (`, bob("a"), " donor, ", bob("b"), " recipient)"),
    h("thead", {}, h("tr", {}, h("th", {}, `${a.name} \\ ${b.name}`), b.levels.map((l, j) => h("th", { scope: "col" }, levelLabel(l, j))))),
    h("tbody", {}, a.levels.map((l, i) => h("tr", {}, h("th", { scope: "row" }, levelLabel(l, i)), b.levels.map((_, j) => h("td", {}, bar(cells[i][j])))))));
}
