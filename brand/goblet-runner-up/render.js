// PNG exports + contact sheet for the Goblet mark system.  Run after make_goblet.py:  node render.js
// Needs Playwright (chromium).  PNGs are rendered at device scale 1 at their exact pixel size; the sheet at scale 2.
const { chromium } = require('playwright');
const path = require('path'), fs = require('fs');
const D = __dirname, U = f => 'file://' + path.join(D, f);

const EXPORTS = [
  ['goblet-favicon16-paper.svg', 'favicon-16.png', 16, 16, true],
  ['goblet-favicon-paper.svg', 'favicon-32.png', 32, 32, true],
  ['goblet-favicon-paper.svg', 'favicon-48.png', 48, 48, true],
  ['goblet-icon-simple-paper.svg', 'apple-touch-icon-180.png', 180, 180, false],
  ['goblet-icon-detail-paper.svg', 'icon-512.png', 512, 512, false],
  ['social-preview.svg', 'social-preview-1280x640.png', 1280, 640, false],
];

const PAPER = '#F3EDE1', INK = '#1F1A15';
const img = (f, w, extra = '') => `<img src="${U(f)}" width="${w}" ${extra}>`;
const cell = (inner, cap, bg = 'transparent') =>
  `<figure style="margin:0;display:flex;flex-direction:column;align-items:center;gap:6px">
     <div style="background:${bg};padding:10px;display:flex;align-items:center;justify-content:center">${inner}</div>
     <figcaption>${cap}</figcaption></figure>`;
const row = (title, cells, bg = PAPER) =>
  `<section style="background:${bg};padding:18px 22px;margin:0 0 14px"><h2>${title}</h2>
   <div style="display:flex;gap:26px;align-items:flex-end;flex-wrap:wrap">${cells.join('')}</div></section>`;

function sheet() {
  const marks = row('Mark: optical sizes at actual pixel size', [
    cell(img('goblet-mark-paper.svg', 256), 'detailed, 256'),
    cell(img('goblet-mark-ink.svg', 160), 'detailed, 160'),
    cell(img('goblet-mark-medium-ink.svg', 160), 'medium, 160'),
    cell(img('goblet-mark-medium-ink.svg', 128), 'medium, 128'),
    cell(img('goblet-mark-ink.svg', 128), 'detailed, 128'),
    cell(img('goblet-mark-small-ink.svg', 96), 'simplified, 96'),
    cell(img('goblet-mark-small-ink.svg', 64), 'simplified, 64'),
    cell(img('goblet-mark-small-ink.svg', 48), 'simplified, 48'),
    cell(img('goblet-favicon-paper.svg', 32), 'favicon 32'),
    cell(img('goblet-favicon16-paper.svg', 16), 'favicon 16'),
    cell(img('goblet-favicon-ink.svg', 32), 'cut-out 32'),
    cell(img('goblet-favicon16-ink.svg', 16), 'cut-out 16'),
  ]);
  const wrong = row('Why three drawings: the detailed plate forced down to 48 and 32 (do not use)', [
    cell(img('goblet-mark-ink.svg', 48), 'detailed @48'), cell(img('goblet-mark-small-ink.svg', 48), 'simplified @48'),
    cell(img('goblet-mark-small-ink.svg', 32), 'simplified @32'), cell(img('goblet-favicon-paper.svg', 32), 'favicon @32'),
    cell(img('goblet-mark-noframe-paper.svg', 160), 'alternate: no frame, 160'),
    cell(img('goblet-mark-paper.svg', 160), 'with frame (chosen), 160'),
  ]);
  const colours = row('Colour variants', [
    cell(img('goblet-mark-paper.svg', 150), 'ink on paper'),
    cell(img('goblet-mark-white.svg', 150), 'ink on white', '#fff'),
    cell(img('goblet-mark-reversed.svg', 150), 'reversed'),
    cell(img('goblet-mark-black.svg', 150), 'pure black, print', '#fff'),
    cell(img('goblet-mark-small-reversed.svg', 72), 'reversed, small'),
    cell(img('goblet-favicon-reversed.svg', 32) + '&nbsp;' + img('goblet-favicon16-reversed.svg', 16), 'favicon on dark', INK),
    cell(img('goblet-mark-paper-grain.svg', 150), 'paper + grain (optional)'),
  ], '#E4DED2');
  const lockups = row('Lockups', [
    cell(img('goblet-lockup-h-paper.svg', 500), 'horizontal, 500 wide'),
    cell(img('goblet-lockup-stacked-paper.svg', 300), 'stacked, 300 wide'),
    cell(img('goblet-wordmark-paper.svg', 360), 'wordmark only'),
    cell(img('goblet-lockup-h-reversed.svg', 420), 'horizontal, reversed', INK),
    cell(img('goblet-lockup-h-white.svg', 320), 'horizontal, 320 wide, on white', '#fff'),
    cell(img('goblet-lockup-stacked-black.svg', 220), 'stacked, black', '#fff'),
  ]);
  const pngs = row('PNG exports at 1:1 (social preview shown at half size)', [
    cell(img('favicon-16.png', 16), '16'), cell(img('favicon-32.png', 32), '32'), cell(img('favicon-48.png', 48), '48'),
    cell(img('apple-touch-icon-180.png', 180, 'style="border-radius:40px"'), 'apple-touch 180 (iOS mask)'),
    cell(img('icon-512.png', 256), '512 (at half)'),
    cell(img('social-preview-1280x640.png', 640), 'GitHub social preview 1280×640'),
  ], '#E4DED2');
  // fake browser tab strip to judge the favicon in context
  const tab = (bg, fg, f = 'favicon-16.png') => `<div style="display:flex;align-items:center;gap:8px;background:${bg};color:${fg};padding:7px 14px;border-radius:8px 8px 0 0;font:13px system-ui;width:220px">
      ${img(f, 16)}<span>AIM Playground</span></div>`;
  const tabs = row('Favicon in a tab (16 px)', [cell(tab('#fff', '#222'), 'light'), cell(tab('#35363a', '#eee'), 'dark, PNG'), cell(tab('#35363a', '#eee', 'goblet-favicon16-reversed.svg'), 'dark, favicon.svg dark-mode swap')], '#ccc');
  return `<!doctype html><html><head><style>
    body{margin:0;padding:18px;background:#d9d4ca;font:12px/1.3 ui-sans-serif,system-ui,sans-serif;color:#3a342d}
    h1{font:600 18px system-ui;margin:0 0 12px} h2{font:600 13px system-ui;margin:0 0 12px;letter-spacing:.02em}
    figcaption{color:#6b6359;font-size:11px} img{display:block}
  </style></head><body><h1>AIM Playground · “The Goblet, Second State” · mark system</h1>
  ${marks}${wrong}${colours}${lockups}${pngs}${tabs}</body></html>`;
}

(async () => {
  const b = await chromium.launch();
  for (const [src, out, w, h, transparent] of EXPORTS) {
    const p = await b.newPage({ deviceScaleFactor: 1, viewport: { width: w, height: h } });
    await p.setContent('<html><body style="margin:0;background:transparent"></body></html>');
    await p.goto(U(src));   // the SVG document itself, sized to the viewport
    await p.setViewportSize({ width: w, height: h });
    await p.evaluate(([w, h]) => { const s = document.documentElement; s.setAttribute('width', w); s.setAttribute('height', h); }, [w, h]);
    await p.screenshot({ path: path.join(D, out), omitBackground: transparent, clip: { x: 0, y: 0, width: w, height: h } });
    await p.close();
  }
  fs.writeFileSync(path.join(D, '_sheet.html'), sheet());
  const p = await b.newPage({ deviceScaleFactor: 2, viewport: { width: 1400, height: 900 } });
  await p.goto(U('_sheet.html')); await p.waitForTimeout(300);
  await p.screenshot({ path: path.join(D, 'sheet-goblet.png'), fullPage: true });
  await b.close(); fs.unlinkSync(path.join(D, '_sheet.html'));
})();
