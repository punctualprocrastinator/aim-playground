// PNG exports + sheet-huygens.png for the Huygens mark system.
// usage: NODE_PATH=$(npm root -g) node render.js     (run make_huygens.py first)
const { chromium } = require('playwright');
const fs = require('fs');
const D = __dirname + '/';
const R = f => fs.readFileSync(D + f, 'utf8');
const PAPER = '#F3EDE1';

const exportsList = [
  // [out, svg, size w, h, background or null, padding fraction]
  ['favicon-16.png', 'favicon-16.svg', 16, 16, null, 0],
  ['favicon-32.png', 'favicon-32.svg', 32, 32, null, 0],
  ['favicon-48.png', 'favicon-48.svg', 48, 48, null, 0],
  ['apple-touch-icon-180.png', 'mark-simple.svg', 180, 180, PAPER, 0.12],
  ['icon-512.png', 'mark.svg', 512, 512, PAPER, 0.10],
  ['icon-512-transparent.png', 'mark.svg', 512, 512, null, 0.04],
  ['social-1280x640.png', 'social-1280x640.svg', 1280, 640, null, 0],
  ['hero-1600x600.png', 'hero-1600x600.svg', 1600, 600, null, 0],
];

(async () => {
  const b = await chromium.launch();
  for (const [out, src, w, h, bg, pad, dsf] of exportsList) {
    const p = await b.newPage({ deviceScaleFactor: dsf || 1, viewport: { width: w, height: h } });
    const inner = Math.round(w * (1 - 2 * pad));
    await p.setContent(`<html><body style="margin:0;width:${w}px;height:${h}px;display:flex;align-items:center;justify-content:center;background:${bg || 'transparent'}">
      <img src="data:image/svg+xml;base64,${Buffer.from(R(src)).toString('base64')}" style="width:${inner}px;height:${Math.round(h * (1 - 2 * pad))}px"></body></html>`);
    await p.waitForTimeout(80);
    await p.screenshot({ path: D + out, omitBackground: !bg, clip: { x: 0, y: 0, width: w, height: h } });
    await p.close();
  }
  // ---------------- sheet
  const img = (f, w, extra = '') => `<img src="${f}" ${w ? `width="${w}"` : ''} ${extra}>`;
  const cell = (inner, cap, bg = PAPER) => `<figure><div class="c" style="background:${bg}">${inner}</div><figcaption>${cap}</figcaption></figure>`;
  const html = `<!doctype html><html><head><style>
  body{margin:36px 40px;background:#E4E0D8;font:13px/1.35 Georgia,serif;color:#1F1A15;width:1320px}
  h1{font-weight:normal;font-size:22px;margin:0 0 4px} h2{font-weight:normal;font-size:15px;letter-spacing:.06em;text-transform:uppercase;margin:34px 0 10px;border-top:1px solid #bdb6aa;padding-top:12px}
  p.note{margin:0 0 4px;max-width:900px;color:#4a4238}
  .row{display:flex;gap:18px;align-items:flex-end;flex-wrap:wrap} figure{margin:0} .c{padding:14px;display:flex;align-items:center;justify-content:center}
  figcaption{font-size:11.5px;color:#5a5146;margin-top:5px}
  .tab{display:flex;align-items:center;gap:8px;background:#fff;border-radius:8px 8px 0 0;padding:7px 14px;font:12px system-ui,sans-serif;color:#333;width:200px}
  .bar{background:#DEE1E6;padding:8px 10px 0;display:inline-block;border-radius:6px}
  </style></head><body>
  <h1>AIM Playground · Huygens' Sympathy · mark system</h1>
  <p class="note">All images at real CSS size (sheet rendered at 2×). Ink #1F1A15, paper #F3EDE1. No filters in any mark; hand wobble is baked into the outlines.</p>

  <h2>1 · Composition study (188 px)</h2>
  <div class="row">
  ${cell(img('study-apart.svg', 188), '<b>A · apart (chosen)</b>: swung away from each other, arcs point apart')}
  ${cell(img('study-toward.svg', 188), 'B · toward: bobs nearly touch, reads as Newton’s cradle')}
  ${cell(img('study-ghost.svg', 188), 'C · ghosts: four circles, busy; cradle again')}
  </div>

  <h2>2 · Optical sizes on paper</h2>
  <div class="row">
  ${cell(img('mark.svg', 188), 'detailed · 188')}
  ${cell(img('mark.svg', 128), 'detailed · 128 (smallest)')}
  ${cell(img('mark-simple.svg', 96), 'simplified · 96')}
  ${cell(img('mark-simple.svg', 64), '64')}
  ${cell(img('mark-simple.svg', 48), '48 (too thin: use favicon-48)')}
  ${cell(img('favicon-48.svg', 48), 'favicon 48')}
  ${cell(img('favicon-32.svg', 32), 'favicon 32')}
  ${cell(img('favicon-16.svg', 16), '16')}
  <figure><div class="bar"><div class="tab">${img('favicon-16.svg', 16)} AIM Playground — docs</div></div><figcaption>16 px in a browser tab</figcaption></figure>
  </div>

  <h2>3 · Colour variants</h2>
  <div class="row">
  ${cell(img('mark-paper.svg', 128, 'style="display:block"'), 'ink on paper', 'transparent')}
  ${cell(img('mark.svg', 128), 'ink on white', '#fff')}
  ${cell(img('mark-reversed.svg', 128, 'style="display:block"'), 'reversed', 'transparent')}
  ${cell(img('mark-black.svg', 128), 'pure black', '#fff')}
  ${cell(img('mark-paper-grain.svg', 128, 'style="display:block"'), 'paper + grain (optional)', 'transparent')}
  ${cell(img('mark-simple-paper.svg', 48, 'style="display:block"') + '&nbsp;' + img('mark-simple-reversed.svg', 48, 'style="display:block"') + '&nbsp;' + img('mark-simple-black.svg', 48), 'simplified 48', '#fff')}
  ${cell(img('favicon-32-paper.svg', 32, 'style="display:block"') + '&nbsp;' + img('favicon-32-reversed.svg', 32, 'style="display:block"') + '&nbsp;' + img('favicon-32-black.svg', 32), 'favicon 32', '#fff')}
  </div>

  <h2>4 · Lockups</h2>
  <div class="row">
  ${cell(img('lockup-horizontal.svg', null), 'horizontal')}
  ${cell(img('lockup-horizontal-reversed.svg', null, 'style="display:block"'), 'horizontal · reversed', 'transparent')}
  </div><div class="row" style="margin-top:14px">
  ${cell(img('lockup-horizontal.svg', 220), 'horizontal at 220 px: tagline too small')}
  ${cell(img('lockup-horizontal-notag.svg', 200), 'no-tagline version at 200 px')}
  ${cell(img('lockup-integrated.svg', null), 'integrated: one beam over pendulums and words')}
  </div><div class="row" style="margin-top:14px">
  ${cell(img('lockup-stacked.svg', null), 'stacked')}
  ${cell(img('lockup-integrated-black.svg', 340), 'integrated · black at 340 px', '#fff')}
  </div>

  <h2>5 · Hero 1600×600 (shown at 50%) and social preview 1280×640 (shown at 50%)</h2>
  <div class="row">${img('hero-1600x600-paper-grain.svg', 800)}</div>
  <div class="row" style="margin-top:14px">${img('social-1280x640.svg', 640)} ${img('favicon-48.png', 48)} ${img('apple-touch-icon-180.png', 90)} </div>
  </body></html>`;
  fs.writeFileSync(D + '.sheet.html', html);
  const p = await b.newPage({ deviceScaleFactor: 2, viewport: { width: 1400, height: 800 } });
  await p.goto('file://' + D + '.sheet.html'); await p.waitForTimeout(400);
  await p.screenshot({ path: D + 'sheet-huygens.png', fullPage: true });
  fs.unlinkSync(D + '.sheet.html');
  await b.close();
})();
