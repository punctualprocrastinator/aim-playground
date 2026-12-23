// End-of-line labels that never draw on top of each other (no DOM: unit-tested with node).

/**
 * Lay out labels at the right end of a line chart.
 * Labels of one group whose lines end at (nearly) the same height are merged into one
 * ("@p2, @p3, @p4"); labels of different groups (series, reference lines) never merge. The
 * rest are nudged apart, keeping their order, so that neighbours are at least `gap` apart and
 * all stay within [top, bottom].
 * items: [{y, text, group?}] (y in pixels) -> [{y, text, group}] sorted by y.
 */
export function layoutLabels(items, { gap = 12, top = -Infinity, bottom = Infinity, same = 1 } = {}) {
  const sorted = items.filter((it) => Number.isFinite(it.y)).map((it, i) => ({ y: it.y, text: String(it.text), group: it.group ?? "", i })).sort((a, b) => a.y - b.y);
  const merged = [];
  for (const it of sorted) {
    const last = merged.findLast((m) => m.group === it.group && Math.abs(it.y - m.y0) <= same);
    if (last) {
      if (!last.texts.some((t) => t.text === it.text)) last.texts.push(it);
    } else merged.push({ y0: it.y, y: it.y, texts: [it], group: it.group });
  }
  for (let i = 1; i < merged.length; i++) merged[i].y = Math.max(merged[i].y, merged[i - 1].y + gap);
  const over = merged.length ? merged[merged.length - 1].y - bottom : 0;
  if (over > 0) {
    merged[merged.length - 1].y -= over;
    for (let i = merged.length - 2; i >= 0; i--) merged[i].y = Math.min(merged[i].y, merged[i + 1].y - gap);
  }
  if (merged.length && merged[0].y < top) {
    merged[0].y = top;
    for (let i = 1; i < merged.length; i++) merged[i].y = Math.max(merged[i].y, merged[i - 1].y + gap);
  }
  return merged.map((m) => ({ y: m.y, text: m.texts.sort((a, b) => a.i - b.i).map((t) => t.text).join(", "), group: m.group }));
}
