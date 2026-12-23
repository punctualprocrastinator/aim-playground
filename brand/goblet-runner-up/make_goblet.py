"""AIM Playground: "The Goblet, Second State", production mark system.

Rubin's vase as an engraved plate: two hatched facing profiles (A, B), the goblet between them bare paper.
Everything is plain filled geometry: the hand wobble, the burin swell of each hatch line and the ruled
frame are baked into the paths. No SVG filters in any mark (paper grain only in the *-grain files).

Run:  harness-venv/bin/python make_goblet.py      (needs fontTools, uharfbuzz, numpy)
Then: node render.js                              (PNG exports + sheet, Playwright)
"""
import io, json, math, os, random
import numpy as np
import uharfbuzz as hb
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

OUT = os.path.dirname(os.path.abspath(__file__)) + '/'
# EB Garamond woff2 files (OFL), e.g. from the @fontsource/eb-garamond npm package's `files/` folder.
FONTS = os.path.join(os.environ.get('AIM_BRAND_FONTS', 'fonts'), 'eb-garamond-latin-%s.woff2')
INK, PAPER, WHITE, BLACK = '#1F1A15', '#F3EDE1', '#FFFFFF', '#000000'

def mix(a, b, t):
    """colour a over b at opacity t, as solid hex (no opacity in the files)"""
    a = [int(a[i:i+2], 16) for i in (1, 3, 5)]; b = [int(b[i:i+2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(x*t + y*(1-t)):02X}' for x, y in zip(a, b))

# colour schemes: ink = line colour, bg = plate ground (None = transparent), tag = tagline colour
SCHEMES = {
    'paper':    dict(ink=INK,   bg=PAPER, tag=mix(INK, PAPER, .74)),
    'ink':      dict(ink=INK,   bg=None,  tag=mix(INK, WHITE, .74)),
    'white':    dict(ink=INK,   bg=WHITE, tag=mix(INK, WHITE, .74)),
    'reversed': dict(ink=PAPER, bg=INK,   tag=mix(PAPER, INK, .78)),
    'black':    dict(ink=BLACK, bg=None,  tag=BLACK),
}

# ============================================================ geometry helpers
def catmull(pts, per=24, alpha=0.5):
    """centripetal Catmull-Rom through pts -> dense polyline (no overshoot loops at tight turns)"""
    P = np.array(pts, float); P = np.vstack([2*P[0]-P[1], P, 2*P[-1]-P[-2]]); out = []
    for i in range(1, len(P)-2):
        p0, p1, p2, p3 = P[i-1], P[i], P[i+1], P[i+2]
        t0 = 0; t1 = t0 + np.linalg.norm(p1-p0)**alpha; t2 = t1 + np.linalg.norm(p2-p1)**alpha; t3 = t2 + np.linalg.norm(p3-p2)**alpha
        for t in np.linspace(t1, t2, per, endpoint=False):
            a1 = (t1-t)/(t1-t0)*p0 + (t-t0)/(t1-t0)*p1; a2 = (t2-t)/(t2-t1)*p1 + (t-t1)/(t2-t1)*p2
            a3 = (t3-t)/(t3-t2)*p2 + (t-t2)/(t3-t2)*p3
            b1 = (t2-t)/(t2-t0)*a1 + (t-t0)/(t2-t0)*a2; b2 = (t3-t)/(t3-t1)*a2 + (t-t1)/(t3-t1)*a3
            out.append((t2-t)/(t2-t1)*b1 + (t-t1)/(t2-t1)*b2)
    out.append(P[-2]); return np.array(out)

def resample(P, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, d[-1], max(2, int(d[-1]/step)+1))
    return np.c_[np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])]

def normals(P):
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
    return np.c_[-T[:, 1], T[:, 0]]

class Wobble:
    """smooth 1-D noise: sum of a few sines with random phase (a steady hand, not jitter)"""
    def __init__(self, seed, amp, waves=(34, 15, 8), weights=(1, .4, .12)):
        r = random.Random(seed); self.c = [(amp*w, 2*math.pi/L, r.uniform(0, 6.3)) for L, w in zip(waves, weights)]
    def __call__(self, s): return sum(a*np.sin(k*s + ph) for a, k, ph in self.c)

def ribbon(P, W, cap0='round', cap1='round'):
    """closed outline of a variable-width stroke along polyline P with widths W"""
    N = normals(P); L = P + N*(W/2)[:, None]; R = P - N*(W/2)[:, None]
    T = np.c_[N[:, 1], -N[:, 0]]   # tangent (N = rot90(T))
    def cap(c, n, t, w, kind):
        # from c+n*w/2 round to c-n*w/2, bulging along t
        if kind != 'round': return []
        return [c + (n*math.cos(a) + t*math.sin(a))*w/2 for a in np.linspace(0, math.pi, 8)[1:-1]]
    pts = list(L) + cap(P[-1], N[-1], T[-1], W[-1], cap1) + list(R[::-1]) + cap(P[0], -N[0], -T[0], W[0], cap0)
    return np.array(pts)

def rdp(P, eps):
    if len(P) < 3: return P
    a, b = P[0], P[-1]; ab = b - a; L = np.hypot(*ab) or 1e-9
    d = np.abs(ab[0]*(P[:, 1]-a[1]) - ab[1]*(P[:, 0]-a[0]))/L
    i = int(np.argmax(d))
    if d[i] > eps: return np.vstack([rdp(P[:i+1], eps)[:-1], rdp(P[i:], eps)])
    return np.array([a, b])

def poly_d(P, eps=0.03, nd=2):
    m = int(np.argmax(np.hypot(P[:, 0]-P[0, 0], P[:, 1]-P[0, 1])))   # split closed ring at farthest point
    P = np.vstack([rdp(P[:m+1], eps)[:-1], rdp(np.vstack([P[m:], P[:1]]), eps)[:-1]])
    f = lambda v: (f'{v:.{nd}f}').rstrip('0').rstrip('.')
    return 'M' + 'L'.join(f'{f(x)} {f(y)}' for x, y in P) + 'Z'

# ============================================================ the two profiles
# Landmarks for a face looking right (the left face); B is drawn in the same frame and mirrored about x=100.
# y must increase monotonically (the face region is then simply x < X(y)).
PROFILE_A = [
    (64.8, 20.0), (70.0, 30.0), (74.8, 40.5), (78.2, 48.6),           # forehead, sloping back
    (79.3, 53.6), (78.3, 58.6),                                         # brow ridge, nasion
    (80.6, 63.6), (85.2, 70.4), (90.8, 76.4), (95.8, 80.4),            # nasal dorsum
    (97.7, 82.0), (98.4, 83.3), (97.7, 84.5), (95.6, 85.5), (92.2, 86.5), (89.3, 87.6), (88.0, 88.8),  # tip, columella, subnasale
    (88.1, 91.6), (90.4, 94.9), (91.5, 96.6), (89.5, 98.6),            # philtrum, upper lip, stomion
    (90.3, 100.6), (91.2, 103.2), (90.0, 106.1), (86.4, 109.5),        # lower lip, mentolabial sulcus
    (87.4, 113.6), (89.4, 117.8), (88.6, 121.4), (86.4, 124.0),        # chin, menton
    (82.6, 125.8), (78.6, 127.6), (76.0, 130.6),                       # under the chin, throat
    (75.0, 136.5), (74.6, 146.0), (72.4, 156.0), (66.6, 166.4), (57.6, 175.0), (50.0, 180.0),  # neck, foot
]
PROFILE_B = [  # more upright brow, nose 2 px lower, blunter and shorter, fuller lips, chin 2.5 px back
    (67.6, 20.0), (72.2, 30.0), (76.1, 40.0), (78.8, 48.4),
    (79.5, 53.2), (78.8, 59.4),
    (81.2, 65.4), (85.8, 72.4), (90.8, 78.3), (94.6, 81.9),
    (96.5, 83.9), (97.0, 85.8), (96.2, 87.5), (94.0, 88.5), (90.6, 89.3), (88.2, 90.4),
    (88.4, 93.4), (90.8, 96.6), (92.0, 98.5), (89.8, 100.7),
    (90.7, 102.7), (91.7, 105.5), (90.3, 108.5), (86.0, 111.7),
    (86.2, 115.4), (87.0, 119.2), (86.1, 122.6), (83.4, 125.0),
    (79.4, 127.0), (76.4, 129.8),
    (75.2, 134.4), (74.8, 141.0), (74.9, 148.0), (72.8, 158.0), (67.2, 167.6), (58.6, 175.8), (52.4, 180.0),
]
# small sizes: features exaggerated, nose gap opened, lips merged into one bump
PROFILE_A_S = [
    (64.0, 20.0), (70.5, 32.0), (75.5, 44.0), (78.0, 52.5), (77.4, 58.5), (82.5, 67.0), (89.5, 75.5),
    (95.0, 81.0), (96.2, 84.0), (93.6, 86.4), (88.2, 88.0), (87.0, 91.2), (90.6, 96.4), (89.0, 99.6),
    (90.8, 103.6), (88.0, 108.4), (85.6, 111.4), (87.6, 116.4), (87.8, 120.8), (84.8, 124.4), (78.8, 127.4),
    (75.4, 132.0), (74.2, 140.0), (74.0, 148.0), (71.0, 158.0), (64.0, 168.0), (55.0, 176.0), (48.0, 180.0),
]
PROFILE_B_S = [
    (66.6, 20.0), (72.6, 32.0), (76.8, 44.0), (78.8, 53.0), (78.2, 60.0), (83.4, 69.0), (89.8, 77.4),
    (94.2, 82.8), (95.0, 86.2), (92.6, 88.4), (87.6, 89.8), (86.8, 93.0), (90.8, 98.4), (89.2, 101.6),
    (91.0, 105.4), (88.0, 110.0), (85.0, 112.6), (86.2, 117.4), (86.4, 121.6), (83.4, 125.0), (78.0, 127.8),
    (75.0, 132.6), (74.0, 141.0), (74.2, 149.0), (71.4, 159.0), (64.6, 168.6), (56.0, 176.4), (50.0, 180.0),
]

def contour(lm, seed, amp=0.22, y0=20, y1=180):
    """dense, evenly spaced contour with a baked-in smooth wobble (normal offset)"""
    P = resample(catmull(lm), 0.35)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    w = Wobble(seed, amp)(s); w[:12] *= np.linspace(0, 1, 12); w[-12:] *= np.linspace(1, 0, 12)
    P = P + normals(P)*w[:, None]
    P[:, 1] = np.maximum.accumulate(P[:, 1] + np.arange(len(P))*1e-6)
    return P[(P[:, 1] >= y0-1e-6) & (P[:, 1] <= y1+1e-6)]

# ============================================================ one mark
PLATE = (24.0, 20.0, 176.0, 180.0)

SIZES = {
    # detailed: >=128 px
    'detail': dict(lm=(PROFILE_A, PROFILE_B), sp=3.85, hw=(0.8, 1.42), cw=(1.75, 2.15), gap=1.2,
                   fw=1.7, fgap=2.6, wob=0.22, labels=False, tilt=0.5),
    # medium: ~96-200 px, and the mark inside lockups at screen sizes
    'medium': dict(lm=(PROFILE_A, PROFILE_B), sp=5.3, hw=(1.15, 2.05), cw=(2.4, 2.8), gap=1.5,
                   fw=2.3, fgap=3.2, wob=0.18, labels=False, tilt=0.4),
    # simplified: 48-96 px
    'simple': dict(lm=(PROFILE_A_S, PROFILE_B_S), sp=10.2, hw=(2.7, 4.1), cw=(4.2, 4.8), gap=2.6,
                   fw=4.2, fgap=4.6, wob=0.12, labels=False, tilt=0.3),
}

def hatch_face(C, side, ang, P, frame, seed, sp, hw, gap, cw, holes=(), tilt=0.5, plate_inset=0.0):
    """burin hatching between plate edge and contour C. side=-1: region left of C; +1: right of C.
    Each line swells from a fine entry at the plate edge to full weight at the profile."""
    r = random.Random(seed); x0, y0, x1, y1 = P
    yy, xx = C[:, 1], C[:, 0]
    ex0, ex1 = x0 + plate_inset, x1 - plate_inset; ey0, ey1 = y0 + plate_inset, y1 - plate_inset
    th = math.radians(ang); u = np.array([math.cos(th), math.sin(th)]); n = np.array([-u[1], u[0]])
    cx, cy = (x0+x1)/2, (y0+y1)/2; R = math.hypot(x1-x0, y1-y0)/2 + 4
    t = np.arange(-R, R, 0.12); shapes = []
    k = -R + sp*r.uniform(0.2, 0.8)
    while k < R:
        a = th + math.radians(r.uniform(-tilt, tilt)); ua = np.array([math.cos(a), math.sin(a)])
        Q = np.array([cx, cy]) + n*k + t[:, None]*ua
        X, Y = Q[:, 0], Q[:, 1]
        m = (X >= ex0) & (X <= ex1) & (Y >= ey0) & (Y <= ey1)
        Xc = np.interp(Y, yy, xx)
        m &= (X < Xc) if side < 0 else (X > Xc)
        if m.any():
            idx = np.where(m)[0]
            # distance to contour, only for candidate points (chunked for memory)
            d = np.full(len(Q), 1e9)
            for c0 in range(0, len(idx), 400):
                ii = idx[c0:c0+400]
                d[ii] = np.min(np.hypot(X[ii, None]-C[None, :, 0], Y[ii, None]-C[None, :, 1]), axis=1)
            m &= d >= cw/2 + gap + r.uniform(-0.12, 0.12)
            for hx, hy, hr in holes:
                m &= np.hypot(X-hx, Y-hy) >= hr
            # runs
            e = np.diff(np.r_[0, m.astype(int), 0]); starts = np.where(e == 1)[0]; ends = np.where(e == -1)[0]-1
            for s0, s1 in zip(starts, ends):
                seg = Q[s0:s1+1]; dd = d[s0:s1+1]
                if len(seg) < 4: continue
                L = np.hypot(*(seg[-1]-seg[0]))
                if L < 2.6: continue
                if dd[0] < dd[-1]: seg = seg[::-1]; dd = dd[::-1]   # seg now runs plate -> contour
                near = dd[-1] < cw/2 + gap + 1.0          # ends at the profile
                s = np.r_[0, np.cumsum(np.hypot(*np.diff(seg, axis=0).T))]
                # tone: fine at plate edge, full near the profile (within ~42 units)
                tone = np.clip((s - s[-1] + 42)/42, 0, 1) if near else np.full(len(s), 0.35)
                tone = tone*tone*(3-2*tone)
                wv = hw[0] + (hw[1]-hw[0])*tone
                wv *= 1 + 0.07*np.sin(s/r.uniform(5, 9) + r.uniform(0, 6))
                ent = np.clip(s/1.8, 0, 1); wv *= 0.45 + 0.55*ent       # burin entry
                if not near:                                              # ends at a hole or plate: taper both
                    wv *= 0.45 + 0.55*np.clip((s[-1]-s)/1.8, 0, 1)
                bow = r.uniform(-0.18, 0.18)*np.sin(np.pi*s/max(s[-1], 1e-6))
                seg = seg + n*bow[:, None]
                seg = resample(seg, 0.9) if len(seg) > 3 else seg
                ss = np.linspace(0, 1, len(seg)); wv = np.interp(ss, np.linspace(0, 1, len(wv)), wv)
                shapes.append(ribbon(seg, wv, 'round', 'round'))
        k += sp*r.uniform(0.95, 1.05)
    return shapes

def ruled(a, b, w, seed, over=1.8):
    """a ruled line: slight bow and width breathing, corners overshooting"""
    r = random.Random(seed); a = np.array(a, float); b = np.array(b, float)
    u = (b-a)/np.linalg.norm(b-a); a2 = a - u*over*r.uniform(.6, 1.2); b2 = b + u*over*r.uniform(.6, 1.2)
    P = resample(np.array([a2, b2]), 1.0); s = np.linspace(0, 1, len(P))
    nrm = np.array([-u[1], u[0]]); P = P + nrm*(r.uniform(-.35, .35)*np.sin(np.pi*s))[:, None]
    W = w*(1 + 0.06*np.sin(s*r.uniform(5, 9)+r.uniform(0, 6))); W *= 0.8 + 0.2*np.clip(np.minimum(s, 1-s)*12, 0, 1)
    return ribbon(P, W)

def mark_shapes(size='detail', frame=True, hatch_angles=(-45, -135), seeds=(11, 12)):
    """returns list of polygons (all ink). Coordinates on a 200 x 200 canvas."""
    o = SIZES[size]; lmA, lmB = o['lm']
    CA = contour(lmA, seeds[0]+30, o['wob'])
    CB = contour(lmB, seeds[1]+30, o['wob']); CB[:, 0] = 200 - CB[:, 0]
    shapes = []
    inset = o['fgap'] if frame else 0.0
    holesA = [(37.5, 37.5, 9.6)] if o['labels'] else []
    holesB = [(162.5, 37.5, 9.6)] if o['labels'] else []
    for C, side, ang, sd, ho in ((CA, -1, hatch_angles[0], seeds[0], holesA), (CB, 1, hatch_angles[1], seeds[1], holesB)):
        shapes += hatch_face(C, side, ang, PLATE, frame, sd, o['sp'], o['hw'], o['gap'], o['cw'][1], ho, o['tilt'], inset)
        # profile line: an engraved contour, slightly fuller at the features
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]
        feat = np.exp(-((C[:, 1]-98)/22)**2)
        W = o['cw'][0] + (o['cw'][1]-o['cw'][0])*feat + 0.12*np.sin(s/7 + sd)
        shapes.append(ribbon(C, W, 'butt', 'butt'))
    if frame:
        x0, y0, x1, y1 = PLATE; fw = o['fw']
        for i, (a, b) in enumerate((((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)))):
            shapes.append(ruled(a, b, fw, 50+i, 1.8 if size == 'detail' else 0.9))
    return shapes

def label_shapes():
    return [glyph_path('A', '400-italic', 15.5, 37.5, 42.6, 'middle'), glyph_path('B', '400-italic', 15.5, 162.5, 42.6, 'middle')]

def mark_body(size='detail', frame=True, ink=INK, **kw):
    d = ''.join(poly_d(p) for p in mark_shapes(size, frame, **kw))
    out = f'<path fill="{ink}" d="{d}"/>'
    if SIZES[size]['labels']: out += f'<path fill="{ink}" d="{"".join(label_shapes())}"/>'
    return out

# ============================================================ favicon (solid faces, paper goblet)
FAV_A = [(6.0, 0), (9.6, 7.8), (11.0, 11.6), (14.0, 14.6), (15.15, 16.0), (14.7, 17.0), (13.0, 17.4),
         (13.4, 19.0), (14.3, 20.3), (13.3, 21.6), (13.9, 23.0), (12.4, 24.6), (11.4, 26.0), (10.8, 29.0), (6.0, 32)]
FAV_B = [(6.6, 0), (10.0, 7.8), (11.3, 11.8), (14.0, 15.0), (15.0, 16.5), (14.6, 17.5), (13.0, 17.9),
         (13.4, 19.4), (14.3, 20.8), (13.3, 22.0), (13.6, 23.4), (12.2, 24.9), (11.4, 26.2), (10.8, 29.2), (6.6, 32)]
FAV16_A = [(5.0, 0), (9.6, 9.0), (14.9, 15.8), (13.0, 17.6), (14.0, 20.4), (12.6, 23.4), (11.0, 25.6), (10.6, 29.0), (5.0, 32)]
FAV16_B = [(5.6, 0), (9.8, 9.0), (14.7, 16.4), (13.0, 18.2), (14.0, 21.0), (12.5, 23.8), (11.0, 26.0), (10.6, 29.2), (5.6, 32)]

def fav_svg(scheme, n=32, small=False):
    """32-unit favicon: ink square (the two faces), paper goblet. small=True: the 16 px drawing."""
    sc = SCHEMES[scheme]; ink = sc['ink']; gob = sc['bg'] or (WHITE if scheme != 'reversed' else INK)
    A, B = (FAV16_A, FAV16_B) if small else (FAV_A, FAV_B)
    L = catmull(A, 12); Rr = catmull(B, 12); Rr[:, 0] = 32 - Rr[:, 0]
    G = np.vstack([L, Rr[::-1]])
    plate = f'<rect width="32" height="32" rx="{2.6 if not small else 2.2}" fill="{ink}"/>'
    goblet = f'<path fill="{gob}" d="{poly_d(G, 0.02, 2)}"/>'
    if scheme in ('ink', 'black'):
        # transparent: the goblet is cut out of the plate (evenodd), so it shows whatever is behind
        body = f'<path fill="{ink}" fill-rule="evenodd" d="M0 2.6Q0 0 2.6 0H29.4Q32 0 32 2.6V29.4Q32 32 29.4 32H2.6Q0 32 0 29.4Z{poly_d(G, 0.02, 2)}"/>'
    else:
        body = plate + goblet
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="{n}" height="{n}">{body}</svg>'

# ============================================================ type
_FONTS = {}
def hbfont(style):
    if style not in _FONTS:
        f = TTFont(FONTS % style); f.flavor = None; b = io.BytesIO(); f.save(b)
        _FONTS[style] = (f, hb.Font(hb.Face(b.getvalue())))
    return _FONTS[style]

KERN_FIX = {('A', 'I'): -8, ('I', 'M'): 6, ('M', ' '): 0, (' ', 'P'): -14, ('P', 'l'): 4}  # 1/1000 em, optical

def shape(s, style, size, track=0.0, ox=0.0, oy=0.0):
    """kerned glyph run -> (svg path d at origin baseline, advance width). track in 1/1000 em."""
    f, font = hbfont(style); buf = hb.Buffer(); buf.add_str(s); buf.guess_segment_properties()
    hb.shape(font, buf, {'kern': True, 'liga': True})
    go = f.getGlyphOrder(); gs = f.getGlyphSet(); upm = f['head'].unitsPerEm; sc = size/upm
    x = 0; d = ''
    for i, (inf, pos) in enumerate(zip(buf.glyph_infos, buf.glyph_positions)):
        g = go[inf.codepoint]; pen = SVGPathPen(gs, lambda v: (f'{v:.1f}'.rstrip('0').rstrip('.') or '0'))
        gs[g].draw(TransformPen(pen, (sc, 0, 0, -sc, ox + x + pos.x_offset*sc, oy - pos.y_offset*sc)))
        d += pen.getCommands()
        adv = pos.x_advance + track
        if i+1 < len(s) and style.endswith('normal'): adv += KERN_FIX.get((s[i], s[i+1]), 0)
        x += adv*sc
    return d, x - track*sc

def glyph_path(s, style, size, x, y, anchor='start'):
    d, w = shape(s, style, size)
    dx = x - (w/2 if anchor == 'middle' else w if anchor == 'end' else 0)
    return shape(s, style, size, 0.0, dx, y)[0]

WORD = 'AIM Playground'; TAG = 'how AI systems treat one another'
CAP = 0.650; XH = 0.407; DESC = 0.27  # EB Garamond, em fractions

def text_el(s, style, size, x, y, fill, anchor='start', track=0.0):
    d, w = shape(s, style, size, track)
    dx = x - (w/2 if anchor == 'middle' else w if anchor == 'end' else 0)
    return f'<path fill="{fill}" d="{shape(s, style, size, track, dx, y)[0]}"/>', w

# ============================================================ files
GRAIN = ('<filter id="grain" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency="0.85" '
         'numOctaves="2" seed="8"/><feColorMatrix values="0 0 0 0 0.12  0 0 0 0 0.10  0 0 0 0 0.08  0 0 0 .075 0"/></filter>')

def svg_doc(w, h, body, bg=None, grain=False, vb=None):
    vb = vb or f'0 0 {w:g} {h:g}'; x, y, vw, vh = [float(v) for v in vb.split()]
    g = ''
    if bg: g += f'<rect x="{x:g}" y="{y:g}" width="{vw:g}" height="{vh:g}" fill="{bg}"/>'
    if grain: g = f'<defs>{GRAIN}</defs>' + g + f'<rect x="{x:g}" y="{y:g}" width="{vw:g}" height="{vh:g}" filter="url(#grain)"/>'
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="{w:g}" height="{h:g}">{g}{body}</svg>'

def scheme_adjust(size, scheme):
    """light lines on dark spread optically: thin them ~12% when reversed"""
    o = dict(SIZES[size])
    if scheme == 'reversed':
        o['hw'] = tuple(v*0.86 for v in o['hw']); o['cw'] = tuple(v*0.9 for v in o['cw']); o['fw'] *= 0.9
    return o

_CACHE = {}
def body_for(size, scheme, frame=True):
    key = (size, scheme == 'reversed', frame)
    if key not in _CACHE:
        saved = SIZES[size]; SIZES[size] = scheme_adjust(size, scheme)
        _CACHE[key] = mark_body(size, frame, ink='INKCOLOR')
        SIZES[size] = saved
    return _CACHE[key].replace('INKCOLOR', SCHEMES[scheme]['ink'])

MARK_VB = '14 10 172 180'   # plate 24..176 x 20..180 plus a 10 px margin

def lockup_h(scheme, size='medium', grain=False, H=120.0, fs=44.0, tag_fs=19.0):
    """horizontal: text block (cap top of 'AIM' .. tagline baseline) centred on the plate, a hair high"""
    sc = SCHEMES[scheme]; k = H/160.0
    lead = fs*0.74                                   # wordmark baseline -> tagline baseline
    block = fs*CAP + lead; top = (H - block)/2 - H*0.02
    base = top + fs*CAP; tbase = base + lead
    gap = 0.27*152*k; tx = 152*k + gap
    body = f'<g transform="translate({-24*k:.3f} {-20*k:.3f}) scale({k:.4f})">{body_for(size, scheme)}</g>'
    wm, ww = text_el(WORD, '500-normal', fs, tx - fs*0.035, base, sc['ink'])     # 'A' sidebearing optical fix
    tg, tw = text_el(TAG, '400-italic', tag_fs, tx, tbase, sc['tag'])
    W = tx + max(ww, tw); pad = 0.2*H
    return svg_doc(W + 2*pad, H + 2*pad, body + wm + tg, sc['bg'], grain, vb=f'{-pad:.1f} {-pad:.1f} {W+2*pad:.1f} {H+2*pad:.1f}')

def lockup_s(scheme, size='medium', grain=False):
    sc = SCHEMES[scheme]; Wm = 132.0; k = Wm/152.0; Hm = 160*k
    fs = 40.0; tag_fs = 17.0
    wm, ww = text_el(WORD, '500-normal', fs, 0, 0, sc['ink'], 'middle')
    tg, tw = text_el(TAG, '400-italic', tag_fs, 0, 0, sc['tag'], 'middle')
    W = max(ww, tw, Wm); base = Hm + 24 + fs*CAP; tbase = base + 27
    body = f'<g transform="translate({W/2 - 100*k:.3f} {-20*k:.3f}) scale({k:.4f})">{body_for(size, scheme)}</g>'
    wm, _ = text_el(WORD, '500-normal', fs, W/2, base, sc['ink'], 'middle')
    tg, _ = text_el(TAG, '400-italic', tag_fs, W/2, tbase, sc['tag'], 'middle')
    pad = 24; Ht = tbase + tag_fs*DESC
    return svg_doc(W + 2*pad, Ht + 2*pad, body + wm + tg, sc['bg'], grain, vb=f'{-pad} {-pad} {W+2*pad:.1f} {Ht+2*pad:.1f}')

def wordmark(scheme, grain=False):
    sc = SCHEMES[scheme]; fs = 50.0; tag_fs = 21.5
    base = fs*CAP; wm, ww = text_el(WORD, '500-normal', fs, 0, base, sc['ink'])
    tg, tw = text_el(TAG, '400-italic', tag_fs, 1.2, base + 31, sc['tag'])
    W = max(ww, tw + 1.2); H = base + 31 + tag_fs*DESC; pad = 18
    return svg_doc(W + 2*pad, H + 2*pad, wm + tg, sc['bg'], grain, vb=f'{-pad} {-pad} {W+2*pad:.1f} {H+2*pad:.1f}')

def social():
    """GitHub social preview 1280x640 on paper (with grain); mark + text block centred as a group"""
    sc = SCHEMES['paper']; W, Hh = 1280, 640
    H = 300.0; k = H/160.0; fs = 92; tfs = 38; lead = fs*0.74; gap = 0.27*152*k
    _, ww = text_el(WORD, '500-normal', fs, 0, 0, INK); _, tw = text_el(TAG, '400-italic', tfs, 0, 0, INK)
    gw = 152*k + gap + max(ww, tw); mx = (W - gw)/2; my = (Hh - H)/2
    block = fs*CAP + lead; base = my + (H - block)/2 - H*0.02 + fs*CAP
    body = f'<g transform="translate({mx - 24*k:.2f} {my - 20*k:.2f}) scale({k:.4f})">{body_for("detail", "paper")}</g>'
    tx = mx + 152*k + gap
    wm, _ = text_el(WORD, '500-normal', fs, tx - fs*0.035, base, sc['ink'])
    tg, _ = text_el(TAG, '400-italic', tfs, tx, base + lead, sc['tag'])
    return svg_doc(W, Hh, body + wm + tg, PAPER, True)

def fav_adaptive():
    """favicon.svg for modern browsers: ink plate + paper goblet; on dark UI, paper plate + ink goblet"""
    G = np.vstack([catmull(FAV_A, 12), (lambda R: np.c_[32-R[:, 0], R[:, 1]])(catmull(FAV_B, 12))[::-1]])
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><style>.p{fill:%s}.g{fill:%s}'
            '@media (prefers-color-scheme:dark){.p{fill:%s}.g{fill:%s}}</style>'
            '<rect class="p" width="32" height="32" rx="2.6"/><path class="g" d="%s"/></svg>') % (INK, PAPER, PAPER, INK, poly_d(G, 0.02, 2))

def write(name, s):
    open(OUT + name, 'w').write(s); return name

def build():
    files = []
    for scheme in SCHEMES:
        sc = SCHEMES[scheme]
        files.append(write(f'goblet-mark-{scheme}.svg', svg_doc(172, 180, body_for('detail', scheme), sc['bg'], vb=MARK_VB)))
        files.append(write(f'goblet-mark-medium-{scheme}.svg', svg_doc(172, 180, body_for('medium', scheme), sc['bg'], vb=MARK_VB)))
        files.append(write(f'goblet-mark-small-{scheme}.svg', svg_doc(172, 180, body_for('simple', scheme), sc['bg'], vb=MARK_VB)))
        files.append(write(f'goblet-favicon-{scheme}.svg', fav_svg(scheme)))
        files.append(write(f'goblet-favicon16-{scheme}.svg', fav_svg(scheme, 16, True)))
        files.append(write(f'goblet-lockup-h-{scheme}.svg', lockup_h(scheme)))
        files.append(write(f'goblet-lockup-stacked-{scheme}.svg', lockup_s(scheme)))
        files.append(write(f'goblet-wordmark-{scheme}.svg', wordmark(scheme)))
    files.append(write('goblet-mark-paper-grain.svg', svg_doc(172, 180, body_for('detail', 'paper'), PAPER, True, vb=MARK_VB)))
    files.append(write('goblet-lockup-h-paper-grain.svg', lockup_h('paper', grain=True)))
    files.append(write('goblet-mark-noframe-paper.svg', svg_doc(172, 180, mark_body('detail', False), PAPER, vb=MARK_VB)))
    files.append(write('social-preview.svg', social()))
    files.append(write('favicon.svg', fav_adaptive()))
    for size in ('detail', 'simple'):   # square app icons (apple-touch, 512): plate centred on paper
        k = 0.94; body = f'<g transform="translate({100-100*k:.2f} {100-100*k:.2f}) scale({k})">{body_for(size, "paper")}</g>'
        files.append(write(f'goblet-icon-{size}-paper.svg', svg_doc(200, 200, body, PAPER)))
    return files

if __name__ == '__main__':
    import sys
    fs = build(); print(len(fs), 'files')
