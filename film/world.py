"""Shots B, C, D: one continuous pull-back from a flower to a 40 km wide view.
Blender world frame = eye frame (lake at origin). Frame index f runs over the whole take."""
import numpy as np, math, sys, os
from common import *
import turtle_geo as TG, eye as EY
from scipy.interpolate import PchipInterpolator

FPS = 24
NB, NC, ND = 240, 288, 288            # B meadow->lake, C blink->head, D turtle
NW = NB + NC + ND
F0 = np.array([-83., -100.])          # the butterfly's flower, on the shore
_z = None
def flower_base():
    """ground point under the hero flower"""
    global _z
    if _z is None:
        u, s, up = EY.lid_uv_at(F0[0], F0[1], False); U, S = EY.lid_grid(520, 150); dt, _, _ = EY.lid_detail(U, S, False)
        P = EY.lid(U, S, False, 0., dt); d = (P[..., 0] - F0[0])**2 + (P[..., 1] - F0[1])**2; i = np.argsort(d.ravel())[:12]; _z = float(P[..., 2].ravel()[i].mean()) + .12
    return np.array([F0[0], F0[1], _z])
FLOWER_H = .60                        # top of the cone above ground

E2T = TG.eye2T; R = TG.EYE
def dirT(d): d = np.asarray(d, float); return R.T @ (d / np.linalg.norm(d))
TUP = R.T @ np.array([0, 0, 1.])

def camera_at(f):
    """-> eye, target, up, lens, focus, fstop   (eye frame, metres)"""
    t = min(f / FPS, 42.); top = flower_base() + [0, 0, FLOWER_H + .012]; L = np.array([0, 0, 0.])
    K = np.array([0., 1.5, 3.2, 5.0, 7.4, 10., 12.6, 15.2, 17.6, 20.0, 22.6, 26.2, 30., 34., 42.])      # seconds
    D = [.235, .50, 3.4, 27, 200, 610, 720, 760, 1150, 2500, 6200, 13500, 25000, 40000, 56000]
    ld = PchipInterpolator(K, np.log(D))(t); d = math.exp(ld)
    head = TG.T2eye(np.array([5600., 0, 60.])); body = TG.T2eye(np.array([1300., 0, 100.])); far = TG.T2eye(np.array([500., 0, -500.]))
    # view direction (target -> camera)
    dk = [(-.42, -.76, .50), (-.44, -.78, .44), (-.50, -.78, .36), (-.52, -.72, .46), (-.30, -.52, .80), (0, -.015, 1.), (0, -.02, 1.), (0, -.02, 1.), (-.05, -.03, 1.), None, None, None, None, None, None]
    tk = [(.30, .84, .45)] * 9 + [(.50, .80, .30), (.62, .75, .17), (.64, .75, .135), (.62, .77, .12), (.60, .79, .11), (.59, .80, .11)]
    DK = np.array([(np.array(a, float) / np.linalg.norm(a)) if a is not None else dirT(b) for a, b in zip(dk, tk)])
    v = PchipInterpolator(K, DK)(t); v /= np.linalg.norm(v)
    # target slides from the flower to the lake, then on to the animal, weighted by scale
    w1 = 1 - math.exp(-(d / 95)**2.0); w2 = smooth(ld, math.log(850.), math.log(3000.)); w3 = smooth(ld, math.log(4600.), math.log(15000.)); w4 = smooth(ld, math.log(15000), math.log(45000))
    tg = top * (1 - w1) + L * w1; tg = tg * (1 - w2) + head * w2; tg = tg * (1 - w3) + body * w3; tg = tg * (1 - w4) + far * w4
    tg = tg + np.array([0, 0, 1.]) * (.40 * d * float(smooth(ld, math.log(1.), math.log(9.)) * (1 - smooth(ld, math.log(45.), math.log(330.)))))
    uk = smooth(t, 5.0, 9.6); up = np.array([0, 0, 1.]) * (1 - uk) + np.array([0, 1., 0]) * uk; w = smooth(t, 16.0, 20.5); up = up * (1 - w) + TUP * w
    lens = float(PchipInterpolator(K, [50, 44, 30, 26, 32, 40, 44, 46, 44, 40, 36, 34, 34, 34, 34])(t))
    fst = float(np.interp(t, [0, 1.6, 3.2, 4.2], [4.5, 4.0, 2.2, 1.6])); return tg + v * d, tg, up, lens, d, (fst if t < 5.0 else None)

BL0 = NB / FPS + 2.4                   # blink start (s)
def eye_state(f):
    t = f / FPS; c = EY.blink(t - BL0); a = t - BL0
    pup = .40 - .17 * smooth(a, 2.2, 3.4) + .012 * math.sin(t * 2.1); g = smooth(a, 4.0, 4.5) * 9 * (1 - .4 * smooth(a, 6, 6.6))
    return c, pup, (-g, g * .25)
def flip_phase(f): return 2 * math.pi * (f / FPS) / 7.6 + 2.2
def exposure(f): t = f / FPS; return float(1.12 + .40 * smooth(t, -4.0, -1.0) * (1 - smooth(t, 1.8, 4.6)) + .33 * smooth(t, 7.5, 10) - .33 * smooth(t, 17, 22))      # f < 0: still on the wing
def steam_amount(f): t = f / FPS; return .72 * float(smooth(t, 3.0, 5.5) * (1 - .55 * smooth(t, BL0 - .6, BL0 + .8)) * (1 - smooth(t, 18, 23)))

def falls():
    """waterfall list from the drainage of the eroded shell"""
    d = np.load(os.environ.get('TURTLE', 'turtle.npz')); V, rv, rho = d['s_V'], d['s_river'], d['s_rho']; m = (rho > .90) & (rho < .965); V, rv = V[m], rv[m]
    a = np.arctan2(V[:, 1], V[:, 0] - TG.SHX); out = []; rng = np.random.default_rng(3); o = np.argsort(-rv); used = []
    for i in o:
        if rv[i] < .12 or len(out) >= 34: break
        if any(abs((a[i] - b + np.pi) % (2 * np.pi) - np.pi) < .085 for b in used) or abs(a[i]) < .22: continue
        used.append(a[i]); r = float(TG.shell_outline(np.array(a[i]))) * 1.004; c, s = math.cos(a[i]), math.sin(a[i])
        out.append((r * c + TG.SHX, r * s, -30., rng.uniform(20, 62) * (.6 + .7 * rv[i]), c, s, rng.uniform(1900, 3300)))
    return np.array(out)

# ------------------------------------------------------------------ scene assembly
MEADOW_END = int((BL0 + 1.36) * FPS)      # the closing lid has folded over the meadow by now; when it opens again only skin is left
def build(fr, npz, preview=False):
    import spring as SP, plants as PL, turtle as TT
    lo, hi = min(fr) / FPS, max(fr) / FPS; rng = np.random.default_rng(0)
    near = min(fr) < MEADOW_END; wide = hi > 17.0; ob = {}
    S = SP.Spring(npz, detail=1.0 if lo < 24 else .5, max_trees=60000); ob['S'] = S
    if near: old = set(bpy.data.objects); meadow(S, lo, preview); ob['meadow'] = [o for o in bpy.data.objects if o not in old]
    if lo < 21: ob['birds'] = birds()
    if wide:
        d = S.T.d; s = S.T; root = s.root
        sh = mesh('shell', d['s_V'], d['s_F'], TT.mat_land(), attrs=dict(edge=d['s_edge'], rho=d['s_rho'], river=d['s_river'])); sh.parent = root
        un = mesh('under', d['u_V'], d['u_F'], TT.mat_under()); un.parent = root; sk = TT.mat_skin(); s.fl = {}; s.nu, s.nv = 300, 220
        for k in ('front', 'rear'):
            for sd in (1, -1):
                V, F, A = TT.flipper_mesh(k, sd, 0, 300, 220); o = mesh('fl', V, F, sk, attrs=A); o.parent = root; s.fl[(k, sd)] = o
        shell_forest(d, root, 90000 if preview else 300000)
    return ob

def shell_forest(d, root, n):
    import plants as PL
    rng = np.random.default_rng(9); V, F = d['s_V'], d['s_F']; c = V[F].mean(1); a = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 0]]); ar = np.linalg.norm(a, axis=1); N = a / (ar[:, None] + 1e-9); N *= np.sign(N[:, 2:3] + 1e-9)
    f = fbm(c / 520, 5, seed=3); w = ar * smooth(N[:, 2] + f * .35, .58, .90) * (1 - smooth(c[:, 2] + f * 500, 1500, 1950)) * (1 - smooth(d['s_river'][F[:, 0]], .05, .15)) * smooth(f, -.5, .05)
    i = rng.choice(len(F), n, p=w / w.sum()); u = rng.random((n, 2)); v0, v1, v2, v3 = (V[F[i, k]] for k in range(4)); P = (v0 * (1 - u[:, :1]) + v1 * u[:, :1]) * (1 - u[:, 1:]) + (v3 * (1 - u[:, :1]) + v2 * u[:, :1]) * u[:, 1:]
    pr = PL.tree_protos(.22, 4, 2); D = np.tile([0, 0, 1.], (n, 1)) + N[i] * .15; con = rng.random(n) < smooth(c[i, 2] + f[i] * 700, -100, 900) * .8 + .2
    scatter('shf', P, align_z(D, rng.uniform(0, 6.28, n)), rng.uniform(22, 40, n), pr, np.where(con, rng.integers(0, 4, n), rng.integers(4, 6, n)), dict(rnd=rng.random(n), aut=(rng.random(n) < .05) * rng.random(n)), parent=root)

def ground(xy):
    """fine meadow relief (E frame)"""
    b = flower_base(); q = xy - F0
    U, S = EY.lid_grid(900, 260); dt, _, _ = EY.lid_detail(U, S, False); P = EY.lid(U, S, False, 0., dt).reshape(-1, 3); m = np.hypot(P[:, 0] - F0[0], P[:, 1] - F0[1]) < 60
    from scipy.interpolate import LinearNDInterpolator
    z = LinearNDInterpolator(P[m, :2], P[m, 2], fill_value=-30)(xy); r = np.hypot(*q.T); z = np.where(r < 3.5, b[2] * (1 - smooth(r, .4, 3.5)) + z * smooth(r, .4, 3.5), z)
    n = fbm(np.stack([xy[:, 0] / 3.1, xy[:, 1] / 3.1, xy[:, 0] * 0], -1), 5, seed=41) * .16 * smooth(r, .3, 3); return z + n + .22

def meadow(S, lo, preview):
    import plants as PL
    rng = np.random.default_rng(12); g = np.linspace(-34, 34, 420); X, Y = np.meshgrid(g, g, indexing='ij'); xy = np.stack([X.ravel(), Y.ravel()], 1) + F0; z = ground(xy); r = np.hypot(X.ravel(), Y.ravel())
    lake = np.hypot(xy[:, 0] / 126, xy[:, 1] / 108); z = z - smooth(r, 24, 34) * 2.5 - smooth(1.079 - lake, 0, .013) * 3.0      # a rounded bank, not a cut along the grid
    def soil(g):
        P = g.tc('Object'); n = g.noise(P, 1.3, 8, .65); e = g.vm('LENGTH', g.vm('MULTIPLY', P, (1 / 126, 1 / 108, 0))); q = g.m('ADD', e, g.m('MULTIPLY', g.m('SUBTRACT', g.noise(P, .55, 7, .6), .5), .035))
        crust = g.ramp(g.map(q, 1.03, 1.125), [(0, (.20, .055, .014)), (.25, (.46, .17, .035)), (.45, (.62, .42, .20)), (.68, (.46, .39, .28)), (.85, (.16, .13, .06))])
        crust = g.mix(1, crust, g.ramp(g.noise(P, 5.5, 6, .7), [(.3, .5), (.7, 1.25)]), 'MULTIPLY')
        g.out(g.bsdf(Base_Color=g.mix(g.map(q, 1.10, 1.13, 0, 1, True), crust, g.ramp(n, [(.3, (.022, .030, .008)), (.55, (.045, .062, .014)), (.75, (.09, .085, .035))])), Roughness=g.map(q, 1.05, 1.09, .25, 1.0), Normal=g.bump(g.noise(P, 7, 8, .7), .8, .05)))
    mesh('ground', np.column_stack([xy, z]), grid_faces(420, 420), material('soil', soil))
    mats = PL.flower_mats(); shore = lambda q: np.hypot(q[:, 0] / 126, q[:, 1] / 108)
    # grass: non-overlapping one-metre tiles of merged tufts
    tiles = []
    for k in range(4):
        rg = np.random.default_rng(60 + k); parts = []
        for j in range(26 if preview else 44):
            v, f, c = PL.grass_tuft(k * 100 + j, 44, rg.uniform(.16, .40), .075, 5, .0030); parts.append((v + [rg.uniform(-.5, .5), rg.uniform(-.5, .5), 0], f, c + rg.uniform(-.12, .15)))
        V, F, C = PL.merge(parts); tiles.append(mesh('gt', V, F, mats[2], attrs=dict(c=C), do_link=False))
    gx, gy = np.meshgrid(np.arange(-27, 28), np.arange(-27, 28)); q = np.stack([gx.ravel(), gy.ravel()], 1) * .97 + F0; e = shore(q) + fbm(np.column_stack([q / 5, q[:, 0] * 0]), 3, seed=2) * .03; ok = (e > 1.105) & (np.hypot(*(q - F0).T) < 27); q = q[ok]
    n = len(q); p = np.column_stack([q, ground(q) - .02]); e2 = .3
    hx = (ground(q + [e2, 0]) - ground(q - [e2, 0])) / (2 * e2); hy = (ground(q + [0, e2]) - ground(q - [0, e2])) / (2 * e2); N = np.column_stack([-hx, -hy, np.ones(n)])
    scatter('grass', p, align_z(N, rng.integers(0, 4, n) * np.pi / 2), rng.uniform(.92, 1.12, n), tiles, rng.integers(0, 4, n))
    # flowers
    fl = [PL.joined('ech%d' % i, PL.echinacea(mats, i + 1, False)[0]) for i in range(5)]; Hs = .5
    n = 1500; q = F0 + rng.normal(0, 9, (n, 2)); cl = fbm(np.column_stack([q / 4.2, q[:, 0] * 0]), 3, seed=8); ok = (shore(q) > 1.115) & (cl > -.12) & (np.hypot(*(q - F0).T) > .17); q = q[ok]; n = len(q)
    # keep the sight line to the lake open
    hh = rng.uniform(.40, .60, n); near = np.hypot(*(q - F0).T); hh = np.where(near < 1.2, np.minimum(hh, .47), hh); p = np.column_stack([q, ground(q) + hh]); D = np.tile([0, 0, 1.], (n, 1)) + rng.normal(0, .17, (n, 3))
    scatter('flowers', p, align_z(D, rng.uniform(0, 6.28, n)), rng.uniform(.8, 1.12, n), fl, rng.integers(0, 5, n))
    white(mats, rng)
    hero(mats)

def white(mats, rng):
    """small oxeye daisies and seed heads between the coneflowers"""
    import plants as PL
    wm = material('wpetal', lambda g: g.out(g.n('ShaderNodeMixShader', {0: .35, 1: g.bsdf(Base_Color=(.82, .82, .78), Roughness=.5), 2: g.n('ShaderNodeBsdfTranslucent', {0: (.8, .8, .7)})})))
    ym = material('ycen', lambda g: g.out(g.bsdf(Base_Color=(.75, .38, .015), Roughness=.7))); P = []
    for k in range(3):
        parts = []
        for i in range(20): v, f, t = PL.petal(.016, .0052, 7, 3, .25 + .2 * k, .1, .02, i, .02); parts.append((PL.rotz(v + [0, .004, 0], i / 20 * 6.283), f, t))
        V, F, c = PL.merge(parts); a = mesh('wp', V, F, wm, attrs=dict(c=c), do_link=False); v, f = PL.ell_mesh((0, 0, .001), (.0056, .0056, .003), 8, 12); b = mesh('yc', v, f, ym, attrs=dict(c=np.zeros(len(v))), do_link=False)
        v, f = tube(np.array([[0, 0, -.32 * x] for x in np.linspace(0, 1, 6)]), .0009, 5); s = mesh('ws', v, f, mats[2], attrs=dict(c=np.full(len(v), .5)), do_link=False); P.append(PL.joined('daisy%d' % k, [a, b, s]))
    n = 2600; q = F0 + rng.normal(0, 9, (n, 2)); cl = fbm(np.column_stack([q / 3.1, q[:, 0] * 0 + 7]), 3, seed=18); ok = (np.hypot(q[:, 0] / 126, q[:, 1] / 108) > 1.112) & (cl > -.05) & (np.hypot(*(q - F0).T) > .25); q = q[ok]; n = len(q)
    p = np.column_stack([q, ground(q) + rng.uniform(.20, .34, n)]); scatter('daisies', p, align_z(np.tile([0, 0, 1.], (n, 1)) + rng.normal(0, .25, (n, 3)), rng.uniform(0, 6.28, n)), rng.uniform(.8, 1.3, n), P, rng.integers(0, 3, n))

HERO = None
def hero(mats):
    """hero coneflower + butterfly, true scale"""
    global HERO
    import plants as PL, butterfly as BF
    root = link(bpy.data.objects.new('hero', None)); b = flower_base(); root.location = (b[0], b[1], b[2] + FLOWER_H)
    for o in PL.echinacea(mats, 0, True)[0]: link(o); o.parent = root
    bf = BF.Butterfly(.8, 26000, 1, 3); bf.root.parent = root; bf.root.scale = (.001,) * 3; place_butterfly(bf.root, .001); HERO = (root, bf)

BF_YAW = 2.62
def place_butterfly(o, u): o.location = np.array([0, 0, .0076]) * u / .001; o.rotation_mode = 'XYZ'; o.rotation_euler = (.20, .16, BF_YAW)
def wing_angle(f):
    """slow basking open-close; f counted from the start of shot B (negative inside shot A)"""
    t = f / FPS; return .42 + .26 * math.sin(t * 1.9 + .6) + .10 * math.sin(t * 4.3)

NBIRD = 46
def bird_verts(t):
    """a flock wheeling over the lake"""
    z = 1 - float(smooth(t, 11.6, 14.4)); rng = np.random.default_rng(77); i = np.arange(NBIRD); o = rng.normal(0, 1, (NBIRD, 3)) * [17, 11, 5]; ph = rng.uniform(0, 6.28, NBIRD); sp = rng.uniform(.96, 1.04, NBIRD)
    def pos(tt): a = -.55 + tt * .13 * sp; r = 74 + o[:, 0] + 9 * np.sin(tt * .5 + ph); return np.stack([r * np.cos(a + o[:, 1] / 74), r * np.sin(a + o[:, 1] / 74), 105 + o[:, 2] + 4 * np.sin(tt * .8 + ph) + 5.0 * tt], 1)
    p = pos(t); d = pos(t + .05) - p; d /= np.linalg.norm(d, axis=1, keepdims=True); s = np.cross(d, [0, 0, 1.]); s /= np.linalg.norm(s, axis=1, keepdims=True); u = np.cross(s, d)
    fl = np.sin(t * 9.5 * sp + ph); V = []
    for q in range(NBIRD):
        def w(x, y, h): return p[q] + (s[q] * x + d[q] * y + u[q] * h) * z      # lost to distance well before the flock leaves the scene
        V += [w(0, .95, 0), w(.12, 0, 0), w(0, -.9, 0), w(-.12, 0, 0)]
        for sg in (1, -1): e = .55 * fl[q]; V += [w(0, .28, .02), w(sg * .95, .34, e * .8), w(sg * 1.9, -.10, e * 1.35 - .25 * abs(fl[q])), w(sg * .85, -.22, e * .75)]
    return np.array(V)
def birds():
    m = material('bird', lambda g: g.out(g.bsdf(Base_Color=(.80, .78, .74), Roughness=.7))); return mesh('birds', bird_verts(0), np.arange(NBIRD * 12).reshape(-1, 4), m, smooth=False)

def pose(ob, f):
    import turtle as TT
    for o in ob.get('meadow', []): o.hide_render = f >= MEADOW_END
    if 'birds' in ob: ob['birds'].data.vertices.foreach_set('co', bird_verts(f / FPS - 6).astype(np.float32).ravel()); ob['birds'].data.update()
    S = ob['S']; S.water_t(f / FPS); c, p, g = eye_state(f); S.pose(c, p, g)
    if hasattr(S.T, 'fl') and S.T.fl: S.T.pose(flip_phase(f))
    if HERO: HERO[1].pose(wing_angle(f))
