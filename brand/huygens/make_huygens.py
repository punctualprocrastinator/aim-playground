"""AIM Playground -- 'Huygens' Sympathy' mark system (production polish of concept 13).

Every line is a filled, variable-width outline with its hand wobble baked into the geometry:
no SVG filters in any mark, lockup or favicon, one <path> per colour, so files are small,
render identically everywhere and recolour by changing one fill. Paper grain exists only in
the optional *-paper-grain variants (a filter on the background rectangle, never on the ink).

Run:  python make_huygens.py            -> writes all SVGs into this folder
      node render.js                    -> PNG exports + sheet-huygens.png
"""
import math, random, os, re
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

OUT = os.path.dirname(os.path.abspath(__file__)) + '/'
# EB Garamond woff2 files (OFL), e.g. from the @fontsource/eb-garamond npm package's `files/` folder.
FONTS = os.path.join(os.environ.get('AIM_BRAND_FONTS', 'fonts'), 'eb-garamond-latin-%s.woff2')
INK, PAPER, WHITE, BLACK = '#1F1A15', '#F3EDE1', '#FFFFFF', '#000000'

# =============================================================== numbers
def f1(v): s = f'{v:.1f}'; return '0' if s in ('0.0', '-0.0') else s.rstrip('0').rstrip('.')
def f2(v): s = f'{v:.2f}'; return s.rstrip('0').rstrip('.') if '.' in s else s

def smooth_noise(seed, n=3, lam=(38, 90)):
    """low-frequency 1-D noise in [-1, 1] as a function of arc length (units)"""
    r = random.Random(seed)
    comps = [(r.uniform(*lam), r.uniform(0, 6.283), r.uniform(.5, 1)) for _ in range(n)]
    tot = sum(c[2] for c in comps)
    return lambda s: sum(a * math.sin(6.283 * s / l + p) for l, p, a in comps) / tot

# =============================================================== geometry
def lerp(a, b, t): return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
def line_pts(a, b, step=3.0):
    n = max(2, int(math.dist(a, b) / step) + 1)
    return [lerp(a, b, i / (n - 1)) for i in range(n)]
def arc_pts(c, R, a0, a1, step=2.0):
    """angles in radians, 0 = straight down (pendulum convention), positive = toward -x"""
    n = max(3, int(abs(a1 - a0) * R / step) + 1)
    return [(c[0] - R * math.sin(a0 + (a1 - a0) * i / (n - 1)), c[1] + R * math.cos(a0 + (a1 - a0) * i / (n - 1))) for i in range(n)]
def circle_pts(c, R, a0, sweep, step=1.6):
    n = max(12, int(abs(sweep) * R / step) + 1)
    return [(c[0] + R * math.cos(a0 + sweep * i / (n - 1)), c[1] + R * math.sin(a0 + sweep * i / (n - 1))) for i in range(n)]
def lerp_at(pts, S, s):
    for j in range(len(S) - 1):
        if S[j + 1] >= s: return lerp(pts[j], pts[j + 1], (s - S[j]) / ((S[j + 1] - S[j]) or 1))
    return pts[-1]
def cumlen(pts):
    s = [0.0]
    for a, b in zip(pts, pts[1:]): s.append(s[-1] + math.dist(a, b))
    return s
def normals(pts):
    out = []
    for i in range(len(pts)):
        a = pts[max(i - 1, 0)]; b = pts[min(i + 1, len(pts) - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]; L = math.hypot(dx, dy) or 1
        out.append((-dy / L, dx / L))
    return out
def area(poly):
    return sum(poly[i - 1][0] * poly[i][1] - poly[i][0] * poly[i - 1][1] for i in range(len(poly))) / 2

# =============================================================== the pen
class Pen:
    """collects filled outlines; hand = 0 gives clean geometry (for tiny sizes)"""
    def __init__(self, hand=1.0, seed=1):
        self.polys = []; self.dots = []; self.hand = hand; self.seed = seed
    def _s(self): self.seed += 1; return self.seed

    def line(self, pts, w, wob=0.35, wvar=0.07, taper=0.82, cap=True, lam=(38, 90)):
        """variable-width stroke along a (dense) centreline; wobble perpendicular, baked."""
        h = self.hand; sd = self._s()
        S = cumlen(pts); L = S[-1] or 1; nz = smooth_noise(sd, 3, lam); wz = smooth_noise(sd + 99, 2, (30, 70))
        ns = normals(pts)
        c = []
        for (x, y), (nx, ny), s in zip(pts, ns, S):
            env = math.sin(math.pi * min(1, s / L)) ** 0.3 if L > 0 else 1   # wobble fades at the ends: joins stay true
            o = wob * h * nz(s) * env
            c.append((x + nx * o, y + ny * o))
        ns = normals(c)
        def width(s):
            t = s / L
            tp = 1 - (1 - taper) * (max(0, 1 - t / .12) ** 2 + max(0, 1 - (1 - t) / .12) ** 2) * h  # slight pressure taper
            return w * (1 + wvar * h * wz(s)) * tp
        left = [(x + nx * width(s) / 2, y + ny * width(s) / 2) for (x, y), (nx, ny), s in zip(c, ns, S)]
        right = [(x - nx * width(s) / 2, y - ny * width(s) / 2) for (x, y), (nx, ny), s in zip(c, ns, S)]
        # keep roughly even spacing (~2.6 units) so the closing spline has no overshoot
        keep = [0]
        for i in range(1, len(S) - 1):
            if S[i] - S[keep[-1]] >= min(5.5, L / 4) and L - S[i] >= min(2.5, L / 8): keep.append(i)
        keep.append(len(S) - 1)
        left = [left[i] for i in keep]; right = [right[i] for i in keep]
        self.polys.append(('stroke', left, right, width(L) / 2 if cap else 0, width(0) / 2 if cap else 0))
        return c

    def seg(self, a, b, w, **k): return self.line(line_pts(a, b), w, **k)

    def disc(self, c, R, irr=0.025):
        sd = self._s(); nz = smooth_noise(sd, 3, (8, 20)); n = max(24, int(R * 3.2))
        self.polys.append([(c[0] + R * (1 + irr * self.hand * nz(i * 6.283 * R / n)) * math.cos(6.283 * i / n),
                            c[1] + R * (1 + irr * self.hand * nz(i * 6.283 * R / n)) * math.sin(6.283 * i / n)) for i in range(n)])

    def ring(self, c, R, w, start=-2.2, over=0.32):
        """hand-closed circle: one stroke a little more than 360 degrees, ends overlapping"""
        if self.hand == 0:  # exact annulus as two circles of opposite winding (dropped into a separate evenodd-safe slot)
            n = max(28, int(R * 4))
            o = [(c[0] + (R + w / 2) * math.cos(6.283 * i / n), c[1] + (R + w / 2) * math.sin(6.283 * i / n)) for i in range(n)]
            i_ = [(c[0] + (R - w / 2) * math.cos(-6.283 * i / n), c[1] + (R - w / 2) * math.sin(-6.283 * i / n)) for i in range(n)]
            self.polys.append(o); self.polys.append(('hole', i_)); return
        pts = circle_pts(c, R, start, 6.283 + over, 1.0)
        self.line(pts, w, wob=0.25, wvar=0.10, taper=0.7, lam=(16, 40))

    def dotted(self, pts, r=0.8, gap=4.2, phase=0.5):
        S = cumlen(pts); L = S[-1]; n = max(1, int(L / gap)); g = L / n
        j = 0
        for k in range(n + 1):
            s = min(L, (k + phase * 0) * g)
            while j < len(S) - 2 and S[j + 1] < s: j += 1
            t = (s - S[j]) / ((S[j + 1] - S[j]) or 1)
            self.dots.append((lerp(pts[j], pts[j + 1], t), r))

    def dashed(self, pts, w, dash=5, gap=4):
        S = cumlen(pts); L = S[-1]; t = 0
        while t < L:
            seg_ = [q for q, sv in zip(pts, S) if t <= sv <= min(L, t + dash)]
            a = lerp_at(pts, S, t); b = lerp_at(pts, S, min(L, t + dash))
            if math.dist(a, b) > .3: self.line(line_pts(a, b, 1), w, wob=0, wvar=0, taper=1)
            t += dash + gap

    def chevron(self, tip, frm, w, L=4.2, spread=0.5):
        a = math.atan2(tip[1] - frm[1], tip[0] - frm[0])
        p1 = (tip[0] - L * math.cos(a - spread), tip[1] - L * math.sin(a - spread))
        p2 = (tip[0] - L * math.cos(a + spread), tip[1] - L * math.sin(a + spread))
        self.line(line_pts(p1, tip, .7), w, wob=0, wvar=0, taper=1); self.line(line_pts(p2, tip, .7), w, wob=0, wvar=0, taper=1)

    def text(self, d):  # outlined glyphs, as raw path data
        self.polys.append(('raw', d))

    # ---- output
    def d(self, prec=f1):
        out = []
        for p in self.polys:
            if isinstance(p, tuple) and p[0] == 'raw': out.append(p[1]); continue
            if isinstance(p, tuple) and p[0] == 'poly':
                q = p[1] if area(p[1]) > 0 else p[1][::-1]
                out.append('M' + 'L'.join(f'{prec(x)} {prec(y)}' for x, y in q) + 'Z'); continue
            if isinstance(p, tuple) and p[0] == 'stroke':
                out.append(stroke_path(*p[1:], prec)); continue
            hole = isinstance(p, tuple) and p[0] == 'hole'
            q = p[1] if hole else p
            if (area(q) < 0) != hole: q = q[::-1]   # one winding for ink, the other for holes: union is nonzero-safe
            out.append(smooth_closed(q, prec))
        for (x, y), r in self.dots:
            out.append(f'M{prec(x - r)} {prec(y)}a{prec(r)} {prec(r)} 0 1 0 {prec(2 * r)} 0a{prec(r)} {prec(r)} 0 1 0 {prec(-2 * r)} 0Z')
        return ''.join(out)

def cr_open(pts, prec):
    """open catmull-rom through pts as C commands (no initial M)"""
    d = ''; n = len(pts)
    for i in range(n - 1):
        p0 = pts[i - 1] if i > 0 else pts[i]; p1 = pts[i]; p2 = pts[i + 1]; p3 = pts[i + 2] if i + 2 < n else p2
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6); c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f'C{prec(c1[0])} {prec(c1[1])} {prec(c2[0])} {prec(c2[1])} {prec(p2[0])} {prec(p2[1])}'
    return d

def stroke_path(left, right, r1, r0, prec):
    """side, round cap (true SVG arc), other side, round cap. Winding normalised so overlaps never cancel."""
    sweep = 0
    if area(left + right[::-1]) < 0: left, right, sweep = right, left, 1
    d = f'M{prec(left[0][0])} {prec(left[0][1])}' + cr_open(left, prec)
    end = right[-1]
    d += f'A{prec(r1)} {prec(r1)} 0 0 {sweep} {prec(end[0])} {prec(end[1])}' if r1 > 0 else f'L{prec(end[0])} {prec(end[1])}'
    d += cr_open(right[::-1], prec)
    d += f'A{prec(r0)} {prec(r0)} 0 0 {sweep} {prec(left[0][0])} {prec(left[0][1])}Z' if r0 > 0 else 'Z'
    return d

def smooth_closed(pts, prec=f1, tol=0.10):
    """thin a dense closed outline, then draw it as a closed catmull-rom spline (cubic beziers)"""
    pts = thin(pts, tol)
    n = len(pts)
    if n < 3: return ''
    d = f'M{prec(pts[0][0])} {prec(pts[0][1])}'
    for i in range(n):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f'C{prec(c1[0])} {prec(c1[1])} {prec(c2[0])} {prec(c2[1])} {prec(p2[0])} {prec(p2[1])}'
    return d + 'Z'

def thin(pts, tol):
    """drop points that lie within tol of the chord of their neighbours (keeps curvature)"""
    if len(pts) < 8: return pts
    keep = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = keep[-1], pts[i], pts[i + 1]
        dx, dy = c[0] - a[0], c[1] - a[1]; L = math.hypot(dx, dy) or 1
        dev = abs((b[0] - a[0]) * dy - (b[1] - a[1]) * dx) / L
        if dev > tol or math.dist(a, b) > 9: keep.append(b)
    keep.append(pts[-1]); return keep

# =============================================================== type (outlined, GPOS-kerned)
_F = {}
def font(style):
    if style not in _F:
        f = TTFont(FONTS % style); _F[style] = (f, f.getGlyphSet(), f.getBestCmap(), read_kern(f))
    return _F[style]
def read_kern(f):
    """pair kerning from GPOS PairPos (formats 1 and 2, through extension lookups)"""
    kern = {}; cls = []
    g = f['GPOS'].table
    idx = [i for fr in g.FeatureList.FeatureRecord if fr.FeatureTag == 'kern' for i in fr.Feature.LookupListIndex]
    for li in idx:
        for st in g.LookupList.Lookup[li].SubTable:
            if hasattr(st, 'ExtSubTable'): st = st.ExtSubTable
            if getattr(st, 'LookupType', 2) != 2 and not hasattr(st, 'PairSet') and not hasattr(st, 'Class1Record'): continue
            cov = st.Coverage.glyphs
            if st.Format == 1:
                for g1, ps in zip(cov, st.PairSet):
                    for pvr in ps.PairValueRecord:
                        v = getattr(pvr.Value1, 'XAdvance', 0) if pvr.Value1 else 0
                        kern.setdefault((g1, pvr.SecondGlyph), v)
            elif st.Format == 2:
                cls.append((set(cov), st.ClassDef1.classDefs, st.ClassDef2.classDefs, st.Class1Record))
    def get(a, b):
        if (a, b) in kern: return kern[(a, b)]
        for cov, c1, c2, recs in cls:
            if a in cov:
                r = recs[c1.get(a, 0)].Class2Record[c2.get(b, 0)]
                return getattr(r.Value1, 'XAdvance', 0) or 0
        return 0
    return get

def type_path(s, style, size, x, y, anchor='start', track=0.0, extra=None, prec=None):
    """outline a string; track = em fraction; extra = {index: em} manual optical tweaks after glyph i"""
    f, gs, cm, kern = font(style); sc = size / f['head'].unitsPerEm
    names = [cm[ord(c)] for c in s]
    adv = []
    for i, n in enumerate(names):
        a = gs[n].width
        if i < len(names) - 1: a += kern(n, names[i + 1]) + track * 1000 + (extra or {}).get(i, 0) * 1000
        adv.append(a * sc)
    W = sum(adv)
    if anchor == 'middle': x -= W / 2
    elif anchor == 'end': x -= W
    d = ''; cx = x
    for n, a in zip(names, adv):
        pen = SVGPathPen(gs, ntos=prec or f2); gs[n].draw(TransformPen(pen, (sc, 0, 0, -sc, cx, y)))
        d += pen.getCommands(); cx += a
    return d, W

# =============================================================== the plate
# design space for the mark: 200 x 200, ground at y=178, beam top at y=40.
def plate(pen, v='apart', detail=2, wk=1.0, beam=(18, 182), piv=(71, 129), L=94, amp=10.5, legs=True, ground=True,
          ground_ext=(10, 190), arcs=True, beam_y=40.0, ground_y=178.0, crotch_in=10, spread=15, R=None, hatch_feet=True):
    """detail 2 = full treatise drawing (>=128px), 1 = simplified (48-96px).
    v: 'apart' (bobs swung away from each other), 'toward', 'ghost' (apart + dotted ghost at the far extreme)."""
    x0, x1 = beam
    bh = 6.0 if detail == 2 else 0          # plank depth (double line) / single heavy line
    W_main, W_sec, W_fine = 2.3 * wk, 1.7 * wk, 1.05 * wk
    by = beam_y
    # --- A-frame legs: crossed at the top like a real swing-frame crotch, feet splayed
    if legs:
        for cx in (x0 + crotch_in, x1 - crotch_in):
            apex = (cx, by - 2.5)
            for sgn, sd in ((-1, 0), (1, 1)):
                foot = (cx + sgn * spread, ground_y)
                ux, uy = apex[0] - foot[0], apex[1] - foot[1]; Lg = math.hypot(ux, uy)
                top = (apex[0] + ux / Lg * 3.4, apex[1] + uy / Lg * 3.4)   # overshoot past the crossing
                pen.seg(foot, top, W_sec * 1.05 if detail == 2 else 5.0 * wk, wob=0.45, lam=(50, 120))
    # --- beam
    if detail == 2:
        bow = 0.7
        top = [(x, by + bow * math.sin(math.pi * (x - x0) / (x1 - x0))) for x in [x0 + (x1 - x0) * i / 70 for i in range(71)]]
        bot = [(x, y + bh) for x, y in top]
        pen.line(top, W_main, wob=0.3, lam=(45, 110)); pen.line(bot, W_main, wob=0.3, lam=(45, 110))
        pen.seg((x0, by - .2), (x0 - .3, by + bh + .2), W_sec * 1.1, wob=0); pen.seg((x1, by - .2), (x1 + .3, by + bh + .2), W_sec * 1.1, wob=0)
        # wood grain: a few fine strokes, irregular, one longer run with a lift
        r = random.Random(7)
        gx = x0 + 9
        while gx < x1 - 18:
            ln = r.uniform(6, 15); gy = by + bh / 2 + r.uniform(-1.1, 1.1)
            if not any(abs(gx + ln / 2 - p) < 9 for p in piv):
                pen.seg((gx, gy), (gx + ln, gy + r.uniform(-.35, .35)), 0.62 * wk, wob=0.1, taper=.5)
            gx += ln + r.uniform(9, 20)
    else:
        bh = 0
        pen.seg((x0, by + 1.5), (x1, by + 1.5), 9.0 * wk, wob=0.35, lam=(60, 140), taper=.95)
    # --- ground
    if ground:
        gy = ground_y + 0.6
        if detail == 2:
            pen.seg((ground_ext[0], gy), (ground_ext[1], gy), W_fine * 1.1, wob=0.35, taper=.6)
            r = random.Random(5)
            for cx in ((x0 + crotch_in, x1 - crotch_in) if hatch_feet else ()):
                for fx in (cx - spread, cx + spread):
                    for k in range(4):
                        hx = fx - 6 + k * 4 + r.uniform(-.5, .5)
                        pen.seg((hx, gy + 2.2), (hx - 3.4 - r.uniform(0, .8), gy + 6.2 + r.uniform(-.6, .6)), 0.85 * wk, wob=0, taper=.6)
        else:
            pen.seg((ground_ext[0], gy + 1), (ground_ext[1], gy + 1), 4.6 * wk, wob=0.3, taper=.9)
    # --- pendulums
    R = R or (10.5 if detail == 2 else 17.0)
    angs = {'apart': (amp, -amp), 'toward': (-amp, amp), 'ghost': (amp, -amp)}[v]
    rod_w = W_sec if detail == 2 else 5.4 * wk
    hang = by + bh + (0.6 if detail == 2 else 4.5)
    out = []
    for i, (px, a) in enumerate(zip(piv, angs)):
        a = math.radians(a); p = (px, hang)
        b = (px - L * math.sin(a), hang + L * math.cos(a))
        e = (px - (L - R + .6) * math.sin(a), hang + (L - R + .6) * math.cos(a))
        pen.seg(p, e, rod_w, wob=0.25, taper=.95, lam=(40, 90))
        if detail == 2: pen.disc((px, hang + .4), 2.05 * wk)          # the hook
        if i == 0: pen.disc(b, R)
        else: pen.ring(b, R - (2.4 * wk if detail == 2 else 7.4 * wk) / 2, 2.4 * wk if detail == 2 else 7.4 * wk, start=-2.6)
        out.append((p, b, a))
        if not arcs: continue
        sgn = 1 if a > 0 else -1
        if v in ('apart', 'toward'):
            # swing path: a dotted arc just outside the bob's path over the whole swing, arrow at this bob's extreme
            Rt = L + R + 6.0
            a_end = a + sgn * math.radians(2.0)
            pts = arc_pts(p, Rt, -a * 0.95, a_end, 1.0)
            pen.dotted(pts, 0.8 * wk, 4.0)
            pen.chevron(pts[-1], pts[-4], W_fine * 1.2, 5.2, 0.52)
        else:
            # ghost: the bob's other extreme as a dotted outline + the swing path between the two extremes
            ga = -a; gb = (px - L * math.sin(ga), hang + L * math.cos(ga))
            pen.dotted(circle_pts(gb, R, 0, 6.283, .5), 0.62 * wk, 3.3)
            Rt = L + R + 6.5
            pts = arc_pts(p, Rt, ga, a, 1.0); pen.dotted(pts, 0.78 * wk, 3.9)
            tip = pts[-1]; pen.chevron(tip, pts[-3], W_fine, 4.0)
    return out

# =============================================================== favicons (clean geometry, pixel grid)
def fav32(legs=False):
    p = Pen(hand=0)
    p.polys.append(('poly', [(2.5, 5), (29.5, 5), (29.5, 8), (2.5, 8)]))                 # beam: 3px, on the grid
    if legs:
        for x in (4.5, 27.5): pass
    for (top, bot) in (((11.5, 8), (8.6, 19.6)), ((20.5, 8), (23.4, 19.6))):
        p.line(line_pts(top, bot, 1), 2.0, wob=0, wvar=0, taper=1, cap=False)
    p.disc((7.8, 23.6), 4.4)
    p.ring((24.2, 23.6), 3.45, 2.1)
    return p
def fav16():
    p = Pen(hand=0)
    p.polys.append(('poly', [(1, 2), (15, 2), (15, 4), (1, 4)]))
    for (top, bot) in (((5.5, 4), (4.3, 9.7)), ((10.5, 4), (11.7, 9.7))):
        p.line(line_pts(top, bot, .5), 1.3, wob=0, wvar=0, taper=1, cap=False)
    p.disc((3.6, 12.4), 3.0)
    p.ring((12.4, 12.4), 2.28, 1.5)
    return p
def fav48():
    """48 px: the 32 px drawing on a 1.5x grid (a frame with legs crowds the bobs at this size)"""
    p = Pen(hand=0)
    p.polys.append(('poly', [(3.5, 7.5), (44.5, 7.5), (44.5, 12), (3.5, 12)]))
    for (top, bot) in (((17.25, 12), (13, 29.6)), ((30.75, 12), (35, 29.6))):
        p.line(line_pts(top, bot, .5), 2.8, wob=0, wvar=0, taper=1, cap=False)
    p.disc((12, 35.5), 6.4)
    p.ring((36, 35.5), 5.0, 3.0)
    return p

# =============================================================== SVG writers
GRAIN = ('<filter id="g" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency=".85" numOctaves="2" seed="8"/>'
         '<feColorMatrix values="0 0 0 0 .12 0 0 0 0 .10 0 0 0 0 .08 0 0 0 .075 0"/></filter>')
SCHEMES = {   # name: (background or None, ink, tagline opacity)
    'ink': (None, INK, .72), 'paper': (PAPER, INK, .72), 'white': (WHITE, INK, .72),
    'reversed': (INK, PAPER, .74), 'black': (None, BLACK, 1.0), 'paper-grain': (PAPER, INK, .72)}

PREC = 1
def svg_doc(w, h, layers, scheme='ink', title='AIM Playground', vb=None, dec=1):
    """layers: list of (path-d, role) with role 'ink' or 'tag' (tagline tint)"""
    bg, ink, top = SCHEMES[scheme]
    s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb or f"0 0 {f2(w)} {f2(h)}"}" width="{f2(w)}" height="{f2(h)}" role="img" aria-label="{title}"><title>{title}</title>'
    if scheme == 'paper-grain': s += f'<defs>{GRAIN}</defs>'
    if bg:
        x, y, ww, hh = (vb.split() if vb else (0, 0, w, h))
        s += f'<rect x="{x}" y="{y}" width="{ww}" height="{hh}" fill="{bg}"/>'
        if scheme == 'paper-grain': s += f'<rect x="{x}" y="{y}" width="{ww}" height="{hh}" filter="url(#g)"/>'
    for d, role in layers:
        if not d: continue
        o = f' fill-opacity="{top}"' if role == 'tag' and top != 1 else (' fill-opacity=".42"' if role == 'faint' else '')
        s += f'<path d="{place(d, dec=dec)}" fill="{ink}"{o}/>'
    return s + '</svg>'

def write(name, w, h, layers, schemes=('ink', 'paper', 'white', 'reversed', 'black'), vb=None, title='AIM Playground', dec=1):
    for sc in schemes:
        fn = f'{name}.svg' if sc == 'ink' else f'{name}-{sc}.svg'
        open(OUT + fn, 'w').write(svg_doc(w, h, layers, sc, title, vb, dec))

# =============================================================== builds
def mark_detailed(v='apart', seed=11):
    p = Pen(1.0, seed); plate(p, v, detail=2); return p.d()
SIMPLE = dict(detail=1, piv=(72, 128), L=92, amp=9.5, beam=(12, 188), beam_y=34, ground_y=178, spread=17, crotch_in=12,
              ground_ext=(6, 194), arcs=False)
def mark_simple(seed=21):
    p = Pen(0.8, seed)
    plate(p, 'apart', **SIMPLE)
    return p.d()

WORD = 'AIM Playground'; TAG = 'how AI systems treat one another'
W_TRACK = 0.004; W_EXTRA = {0: 0.012, 1: 0.012, 2: 0.03}   # air between the caps, a touch more before the space
def wordmark(x, base, size, tsize, gap, anchor='start'):
    d1, w1 = type_path(WORD, '500-normal', size, x, base, anchor, W_TRACK, W_EXTRA)
    d2, w2 = type_path(TAG, '400-italic', tsize, x + (size * 0.03 if anchor == 'start' else 0), base + gap, anchor, 0.008)
    return d1, d2, w1, w2

NUM = re.compile(r'[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')
def place(d, tx=0.0, ty=0.0, s=1.0, dec=1):
    """bake translate+scale into path data and minify it to relative commands.
    Understands absolute M L H V C Q A Z and relative a (dots). Rounds absolute positions first, so no drift."""
    toks = NUM.findall(d); i = 0; out = []; cur = (0.0, 0.0); start = (0.0, 0.0); cmd = None
    R = lambda v: round(v, dec)
    X = lambda v: R(v * s + tx); Y = lambda v: R(v * s + ty)
    def num(v):
        v = round(v, dec); t = (f'{v:.{dec}f}').rstrip('0').rstrip('.') if dec else str(int(v))
        if t in ('-0', ''): t = '0'
        return t.replace('0.', '.', 1) if t.startswith('0.') else (('-' + t[2:]) if t.startswith('-0.') else t)
    def emit(c, vals):
        out.append(c + ''.join(((' ' if k and not num(v).startswith('-') else '') + num(v)) for k, v in enumerate(vals)))
    ic = (0.0, 0.0); istart = (0.0, 0.0)          # current point in input space
    while i < len(toks):
        t = toks[i]
        if t.isalpha(): cmd = t; i += 1
        if cmd in 'Zz':
            out.append('z'); cur = start; ic = istart; continue
        rel = cmd.islower(); C = cmd.upper()
        f = lambda k: float(toks[i + k])
        P = lambda k: (f(k) + ic[0], f(k + 1) + ic[1]) if rel else (f(k), f(k + 1))
        T = lambda q: (X(q[0]), Y(q[1]))
        if C == 'M':
            q = P(0); p = T(q); emit('m', [p[0] - cur[0], p[1] - cur[1]]); cur = start = p; ic = istart = q; i += 2; cmd = 'l' if rel else 'L'
        elif C == 'L':
            q = P(0); p = T(q); emit('l', [p[0] - cur[0], p[1] - cur[1]]); cur = p; ic = q; i += 2
        elif C == 'H':
            q = (f(0) + (ic[0] if rel else 0), ic[1]); p = T(q); emit('h', [p[0] - cur[0]]); cur = (p[0], cur[1]); ic = q; i += 1
        elif C == 'V':
            q = (ic[0], f(0) + (ic[1] if rel else 0)); p = T(q); emit('v', [p[1] - cur[1]]); cur = (cur[0], p[1]); ic = q; i += 1
        elif C in 'CQ':
            n = 3 if C == 'C' else 2
            qs = [P(2 * k) for k in range(n)]; ps = [T(q) for q in qs]
            emit(C.lower(), [v for pt in ps for v in (pt[0] - cur[0], pt[1] - cur[1])]); cur = ps[-1]; ic = qs[-1]; i += 2 * n
        elif C == 'A':
            rx, ry = R(f(0) * s), R(f(1) * s)
            q = P(5); p = T(q)
            dx, dy = num(p[0] - cur[0]), num(p[1] - cur[1])
            out.append('a' + num(rx) + ' ' + num(ry) + f' 0 {int(f(3))} {int(f(4))} ' + dx + ('' if dy.startswith('-') else ' ') + dy)
            cur = p; ic = q; i += 7
        else:
            raise ValueError('path command ' + str(cmd))
    return ''.join(out)

def build_lockups():
    size = 44; tsize = round(size * 0.43, 2); gap = size * 0.78; cap = size * 0.65
    # ---------------- horizontal: mark spans from just above the cap line to just below the tagline baseline
    pen = Pen(0.9, 31)
    plate(pen, 'apart', **SIMPLE)
    md = pen.d()
    mtop, mbot, mx0, mx1 = 34 - 2.5 - 3.4 - 1.8, 178 + 4.0, 4, 196          # outer ink bounds of the mark (design units)
    m = size * 0.42                                   # outer clear margin
    over = size * 0.10
    H = cap + gap + 2 * over
    s = H / (mbot - mtop)
    tx = m + (mx1 - mx0) * s + size * 0.52
    base = m + over + cap
    d1, d2, w1, w2 = wordmark(tx, base, size, tsize, gap)
    W = tx + max(w1, w2) + m; Hh = m + H + m
    write('lockup-horizontal', W, Hh, [(place(md, m - mx0 * s, m - mtop * s, s), 'ink'), (d1, 'ink'), (d2, 'tag')], schemes=tuple(SCHEMES))
    # ---------------- stacked
    pen = Pen(1.0, 41); plate(pen, 'apart', detail=2)
    md = pen.d()
    Ws = 400; cx = Ws / 2
    ty0 = 20
    base2 = ty0 + (186 - 32) + 22 + cap
    d1, d2, w1, w2 = wordmark(cx, base2, size, tsize, gap, anchor='middle')
    write('lockup-stacked', Ws, base2 + gap + 24, [(place(md, cx - 100, ty0 - 32, 1), 'ink'), (d1, 'ink'), (d2, 'tag')], schemes=tuple(SCHEMES))
    # ---------------- integrated: one beam spans pendulums and words; the words stand under it like a sign
    size_i = 40; tsize_i = round(size_i * .43, 2); gap_i = size_i * .78; cap_i = size_i * .65
    _, w1 = type_path(WORD, '500-normal', size_i, 0, 0, 'start', W_TRACK, W_EXTRA)
    _, w2 = type_path(TAG, '400-italic', tsize_i, 0, 0, 'start', 0.008)
    textw = max(w1, w2)
    by, gy = 26, 140
    x_left = 16; crotch = 10; spread = 13; L = 80; amp = 10.5; R = 10.5
    piv = (x_left + 54, x_left + 102)
    tx = piv[1] + L * math.sin(math.radians(amp)) + R + 30
    x_right = tx + textw + 30
    pen = Pen(0.95, 51)
    plate(pen, 'apart', detail=2, wk=1.0, beam=(x_left, x_right), piv=piv, L=L, amp=amp, beam_y=by, ground_y=gy,
          crotch_in=crotch, spread=spread, ground_ext=(x_left - 8, x_right + 8))
    mid = (by + 6 + gy) / 2 - 3
    base = mid - (cap_i + gap_i) / 2 + cap_i
    dd1, dd2, _, _ = wordmark(tx, base, size_i, tsize_i, gap_i)
    W = x_right + 24; Hh = gy + 16
    write('lockup-integrated', W, Hh, [(pen.d(), 'ink'), (dd1, 'ink'), (dd2, 'tag')], schemes=tuple(SCHEMES))

def build_marks():
    for v in ('apart', 'toward', 'ghost'):
        open(OUT + f'study-{v}.svg', 'w').write(svg_doc(200, 200, [(mark_detailed(v), 'ink')], 'paper'))
    d = mark_detailed('apart')
    write('mark', 188, 188, [(d, 'ink')], schemes=tuple(SCHEMES), vb='6 16 188 188')
    write('mark-simple', 196, 196, [(mark_simple(), 'ink')], schemes=tuple(SCHEMES), vb='2 7 196 196')
    f = fav32().d(f2); write('favicon-32', 32, 32, [(f, 'ink')], schemes=('ink', 'paper', 'reversed', 'black'), dec=2)
    f = fav48().d(f2); write('favicon-48', 48, 48, [(f, 'ink')], schemes=('ink', 'paper', 'reversed', 'black'), dec=2)
    f = fav16().d(f2); write('favicon-16', 16, 16, [(f, 'ink')], schemes=('ink', 'paper', 'reversed', 'black'), dec=2)

def build_hero():
    W, H = 1600, 600
    sc = 2.75; ox = W / 2 - 100 * sc; oy = 52 - 34 * sc           # design units -> px
    P = lambda x, y: (ox + x * sc, oy + y * sc)
    pen = Pen(1.0, 61)
    out = plate(pen, 'apart', detail=2, wk=0.62, ground_ext=(-150, 350), hatch_feet=True)
    ink = place(pen.d(), ox, oy, sc)
    # ground: a few extra hatch groups far out, like a plate's ground line fading into the margin
    g = Pen(1.0, 71)
    r = random.Random(3)
    for fx in ():
        for k in range(3):
            hx = fx + k * 4 + r.uniform(-.5, .5); g.seg((hx, 180.8), (hx - 3.4, 184.8 + r.uniform(-.5, .5)), 0.55, wob=0, taper=.6)
    faint = Pen(1.0, 81)
    for (p, b, a) in out:
        faint.dashed(line_pts((p[0], p[1] + 3), (p[0], 172), 1.0), 0.5, 3, 3)          # plumb lines
        sgn = 1 if a > 0 else -1
    # level line through the two bob centres
    by_ = out[0][1][1]
    faint.dashed(line_pts((out[0][1][0] + 16, by_), (out[1][1][0] - 16, by_), 1), 0.5, 3, 3)
    layers = [(ink, 'ink'), (place(g.d(), ox, oy, sc), 'ink'), (place(faint.d(), ox, oy, sc), 'faint')]
    # labels
    for (p, b, a), lab in zip(out, 'AB'):
        sgn = 1 if a > 0 else -1
        x, y = P(b[0] - sgn * 22, b[1] + 4)
        d, _ = type_path(lab, '400-italic', 30, x, y, 'middle'); layers.append((d, 'ink'))
    cap = 'Fig. 1.  Two pendulums hung from one beam fall into opposite step, each moved by the other through the beam they share.'
    d, w = type_path(cap, '400-italic', 21, W / 2, H - 38, 'middle', 0.004); layers.append((d, 'tag'))
    d, _ = type_path('after Huygens, 1665', '400-italic', 17, W / 2, H - 14, 'middle', 0.01); layers.append((d, 'tag'))
    for sc_ in ('paper', 'paper-grain', 'white', 'reversed'):
        open(OUT + f'hero-1600x600{"" if sc_ == "paper" else "-" + sc_}.svg', 'w').write(svg_doc(W, H, layers, sc_, 'AIM Playground: two pendulums on one beam'))

def build_social():
    W, H = 1280, 640
    sc = 2.2; size = 88; tsize = round(size * .43, 2); gap = size * .76; cap = size * .65
    _, w1 = type_path(WORD, '500-normal', size, 0, 0, 'start', W_TRACK, W_EXTRA)
    mw = (194 - 6) * sc; gutter = 64
    x0 = (W - (mw + gutter + w1)) / 2
    pen = Pen(1.0, 91); plate(pen, 'apart', detail=2, wk=0.78)
    layers = [(place(pen.d(), x0 - 6 * sc, H / 2 - 109.5 * sc, sc), 'ink')]
    tx = x0 + mw + gutter
    base = H / 2 - (cap + gap) / 2 + cap - 4
    d1, d2, _, _ = wordmark(tx, base, size, tsize, gap)
    layers += [(d1, 'ink'), (d2, 'tag')]
    for sc_ in ('paper', 'paper-grain'):
        open(OUT + f'social-1280x640{"" if sc_ == "paper" else "-" + sc_}.svg', 'w').write(svg_doc(W, H, layers, sc_))

def build_notag():
    """horizontal lockup without tagline, for headers under ~320 px wide where the tagline is illegible"""
    size = 44; cap = size * .65
    pen = Pen(0.9, 33)
    plate(pen, 'apart', **SIMPLE)
    mtop, mbot, mx0, mx1 = 34 - 2.5 - 3.4 - 1.8, 178 + 4.0, 4, 196
    H = cap * 1.8; s = H / (mbot - mtop); m = size * .3
    tx = m + (mx1 - mx0) * s + size * .36
    base = m + H - (H - cap) * 0.38     # optical: caps centred a touch low against the frame, baseline above ground
    d1, w1 = type_path(WORD, '500-normal', size, tx, base, 'start', W_TRACK, W_EXTRA)
    write('lockup-horizontal-notag', tx + w1 + m, H + 2 * m, [(place(pen.d(), m - mx0 * s, m - mtop * s, s), 'ink'), (d1, 'ink')], schemes=tuple(SCHEMES))

if __name__ == '__main__':
    build_marks(); build_lockups(); build_hero(); build_social(); build_notag()
    print('ok')
