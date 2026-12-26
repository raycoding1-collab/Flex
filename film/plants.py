"""Procedural vegetation: every leaf and needle is geometry."""
import numpy as np
from common import *

def cards(C, D, W, L, N=None, bend=0.0, rng=None):
    """little leaf quads: base C, direction D, width W, length L"""
    n = len(C); rng = rng or np.random.default_rng(0)
    if N is None: N = rng.normal(size=(n, 3))
    S = np.cross(D, N); S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-9
    W = np.broadcast_to(W, (n,))[:, None]; L = np.broadcast_to(L, (n,))[:, None]
    nn = np.cross(S, D); mid = C + D * L * .5 + nn * L * bend
    V = np.stack([C, mid - S * W / 2, C + D * L, mid + S * W / 2], 1).reshape(-1, 3)
    return V, np.arange(4 * n).reshape(-1, 4)

def merge(parts):
    """parts: (V,F,colour value) -> mesh arrays with 'c' attribute"""
    V, F = join([(p[0], p[1]) for p in parts]); c = np.concatenate([np.broadcast_to(p[2], (len(p[0]),)) for p in parts]); return V, F, c

def conifer(seed, whorls=30, detail=1.0):
    rng = np.random.default_rng(seed); parts = []
    z = np.linspace(0, 1, 14); lean = rng.normal(0, .012, 2)
    tr = np.stack([lean[0] * z**2 * 3 + .004 * np.sin(z * 9 + seed), lean[1] * z**2 * 3, z], 1); v, f = tube(tr, .0125 * (1 - z)**.8 + .0012, 7); parts.append((v, f, 0.0))
    slim = rng.uniform(.15, .22); C, D, W, L, N, cc = [], [], [], [], [], []
    for k, h in enumerate(np.linspace(.10, .985, whorls)):
        prof = (1 - h)**.82 * (1 if h > .22 else .65 + 1.6 * (h - .0)); nb = int(rng.integers(6, 10)); a0 = rng.uniform(0, 6.28)
        for b in range(nb):
            if rng.random() < .06: continue
            a = a0 + b / nb * 2 * np.pi + rng.normal(0, .18); Lb = slim * prof * rng.uniform(.72, 1.18) + .012
            d = np.array([np.cos(a), np.sin(a), 0]); droop = .55 * (1 - h) + .10; rise = .55 * h
            m = max(4, int(15 * detail * Lb / .16) + 3); t = np.linspace(.12, 1, m)
            sp = np.array([lean[0] * h * h * 3, lean[1] * h * h * 3, h + rng.normal(0, .008)]) + d * (t * Lb)[:, None] + np.array([0, 0, 1]) * (Lb * (rise * t - droop * t**1.6 + .25 * t**3 * droop))[:, None]
            tan = np.gradient(sp, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True); side = np.cross(tan, [0, 0, 1.]); side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
            for sg in (-1, 1, 0):
                ln = Lb * (.36 * (1 - t)**.7 + .10) * (1 if sg else .55)
                dd = tan * .75 + side * sg * .8 + np.array([0, 0, -.22 if sg else .28]) + rng.normal(0, .12, (m, 3)); dd /= np.linalg.norm(dd, axis=1, keepdims=True)
                C.append(sp); D.append(dd); L.append(ln); W.append(ln * .30 + .0022); N.append(np.tile([0, 0, 1.], (m, 1)) + rng.normal(0, .35, (m, 3))); cc.append(.35 + .6 * t + rng.normal(0, .08, m))
    v, f = cards(np.concatenate(C), np.concatenate(D), np.concatenate(W), np.concatenate(L), np.concatenate(N), .06, rng)
    parts.append((v, f, np.repeat(np.concatenate(cc), 4))); return merge(parts)

def broadleaf(seed, leaves=5200, spread=.40):
    rng = np.random.default_rng(seed); parts = []; tips = []
    def grow(p, d, L, r, lev):
        n = 6; t = np.linspace(0, 1, n); w = rng.normal(0, .12, 3)
        P = p + d * (L * t)[:, None] + w * (L * t**2)[:, None] * .5 + np.array([0, 0, .10 * L]) * (t**2)[:, None]
        v, f = tube(P, np.linspace(r, r * .62, n), 6 if lev < 2 else 4); parts.append((v, f, 0.0)); e = P[-1]
        if lev == 3: tips.append(e); return
        for i in range(int(rng.integers(3, 5))):
            q = d + rng.normal(0, .62, 3) + [0, 0, .15]; q /= np.linalg.norm(q); grow(P[rng.integers(3, n)], q, L * rng.uniform(.58, .80), r * .58, lev + 1)
    grow(np.zeros(3), np.array([rng.normal(0, .05), rng.normal(0, .05), 1.]), .36, .022, 0)
    T = np.array(tips); T = T[rng.integers(0, len(T), leaves)] + rng.normal(0, 1, (leaves, 3)) * [.052, .052, .036]
    c = T.mean(0); o = T - c; o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-9; d = o * .6 + rng.normal(0, .6, (leaves, 3)) + [0, 0, -.25]; d /= np.linalg.norm(d, axis=1, keepdims=True)
    v, f = cards(T, d, rng.uniform(.012, .02, leaves), rng.uniform(.022, .034, leaves), o + rng.normal(0, .5, (leaves, 3)) + [0, 0, .4], .08, rng)
    hv = smooth(np.linalg.norm((T - c) / [spread, spread, .3], axis=1), .2, 1.0)
    parts.append((v, f, np.repeat(.30 + .6 * hv + rng.normal(0, .08, leaves), 4))); V, F, C = merge(parts); return V / V[:, 2].max(), F, C

def grass_tuft(seed, n=70, h=.30, spread=.12, seg=5, width=.0042):
    rng = np.random.default_rng(seed); t = np.linspace(0, 1, seg); 
    b = rng.normal(0, spread, (n, 2)); a = rng.uniform(0, 2 * np.pi, n); H = h * rng.uniform(.45, 1.25, n); be = rng.uniform(.10, .75, n)
    d = np.stack([np.cos(a), np.sin(a)], 1); s = np.stack([-d[:, 1], d[:, 0]], 1)
    x = b[:, None] + d[:, None] * (H * be)[:, None, None] * (t**2.1)[None, :, None]; z = H[:, None] * (t - .30 * be[:, None] * t**2.4)
    w = width * rng.uniform(.7, 1.4, n)[:, None] * (1 - t**2.2)[None] + .0003
    lft = np.concatenate([x - s[:, None] * w[..., None], z[..., None]], -1); rgt = np.concatenate([x + s[:, None] * w[..., None], z[..., None]], -1)
    V = np.stack([lft, rgt], 2).reshape(-1, 3); i = (np.arange(n)[:, None] * seg * 2 + np.arange(seg - 1)[None] * 2).ravel()
    return V, np.stack([i, i + 1, i + 3, i + 2], 1), np.repeat(np.broadcast_to(t, (n, seg)).ravel() * .8 + np.repeat(rng.uniform(-.1, .2, n), seg), 2)

def petal(L, W, nu=16, nv=9, droop=.6, cup=.25, notch=.05, seed=0, ripple=.02):
    rng = np.random.default_rng(seed); t = np.linspace(0, 1, nu); u = np.linspace(-1, 1, nv); T, U = np.meshgrid(t, u, indexing='ij')
    w = W / 2 * (np.sin(np.pi * np.clip(T * .86 + .10, 0, 1))**.55); y = L * (T - notch * (1 - np.cos(U * np.pi * 1.5)) * T**6)
    ang = -droop * T**1.35; Y = np.cumsum(np.concatenate([np.zeros((1, nv)), np.diff(y, axis=0) * np.cos(ang[1:])]), 0); Z = np.cumsum(np.concatenate([np.zeros((1, nv)), np.diff(y, axis=0) * np.sin(ang[1:])]), 0)
    Z = Z - cup * W * U**2 * np.sin(np.pi * T) + ripple * L * np.sin(T * 7 + rng.uniform(0, 6)) * U * T + .010 * L * np.cos(U * np.pi * 3.0)
    return np.stack([U * w, Y, Z], -1).reshape(-1, 3), grid_faces(nu, nv), T.ravel()

def rotz(V, a): c, s = np.cos(a), np.sin(a); return np.column_stack([V[:, 0] * c - V[:, 1] * s, V[:, 0] * s + V[:, 1] * c, V[:, 2]])

def flower_mats():
    def pet(g):
        t = g.attr('c'); P = g.tc('Object'); r = g.n('ShaderNodeObjectInfo', out='Random')
        col = g.ramp(t, [(0, (.36, .02, .12)), (.35, (.68, .08, .30)), (.8, (.82, .19, .44)), (1, (.88, .36, .56))])
        st = g.noise(g.vm('MULTIPLY', g.n('ShaderNodeUVMap') if False else P, (1, 1, 1)), 900, 3)
        d = g.n('ShaderNodeBsdfDiffuse', {0: col}); tr = g.n('ShaderNodeBsdfTranslucent', {0: g.mix(1, col, (1, .75, .8), 'MULTIPLY')}); gl = g.bsdf(Base_Color=col, Roughness=.42, Specular_IOR_Level=.35, Normal=g.bump(st, .25, .0004), Sheen_Weight=.3)
        g.out(g.n('ShaderNodeMixShader', {0: .38, 1: gl, 2: tr}))
    def cone(g):
        t = g.attr('c'); col = g.ramp(t, [(0, (.05, .02, .006)), (.45, (.34, .055, .008)), (.75, (.85, .22, .012)), (1, (1.0, .52, .06))])
        g.out(g.bsdf(Base_Color=col, Roughness=.32, Specular_IOR_Level=.5, Coat_Weight=.15))
    def green(g):
        t = g.attr('c'); P = g.tc('Object'); col = g.ramp(g.m('ADD', t, g.m('MULTIPLY', g.m('SUBTRACT', g.noise(P, 60, 4), .5), .5)), [(0, (.020, .045, .010)), (.6, (.060, .125, .020)), (1, (.16, .24, .05))])
        gl = g.bsdf(Base_Color=col, Roughness=.45, Specular_IOR_Level=.4); tr = g.n('ShaderNodeBsdfTranslucent', {0: g.mix(1, col, (1.3, 1.5, .5), 'MULTIPLY')}); g.out(g.n('ShaderNodeMixShader', {0: .30, 1: gl, 2: tr}))
    return material('petal', pet), material('cone', cone), material('green', green)

def echinacea(mats, seed=0, hi=True):
    """Coneflower, head radius ~28 mm. Metres; origin = top centre of the cone, stem goes down. Returns objects."""
    rng = np.random.default_rng(seed); mp, mc, mg = mats; obs = []
    # phyllotaxis cone
    n = 420 if hi else 160; k = np.arange(n); a = k * np.pi * (3 - np.sqrt(5)); q = (k + .5) / n; th = np.sqrt(q) * 1.72
    R = np.array([.0165, .0165, .0150]); nrm = np.stack([np.sin(th) * np.cos(a), np.sin(th) * np.sin(a), np.cos(th)], 1); C = nrm * R + [0, 0, -.0150]
    parts = []; ln = .0060 * (.65 + .35 * q) ; up = nrm * .8 + np.array([0, 0, .55]); up /= np.linalg.norm(up, axis=1, keepdims=True)
    seg = 5; 
    for i in range(n):
        z = np.linspace(0, 1, 4); v, f = tube(C[i] - up[i] * .002 + up[i] * (ln[i] * z)[:, None], np.array([1.0, .82, .42, .06]) * .00072 * (1.15 if hi else 1.9), seg); parts.append((v, f, np.repeat(.15 + z * .75 + rng.normal(0, .05), seg)))
    v, f = ell_mesh((0, 0, -.0150), R * .97); parts.append((v, f, .05)); V, F, c = merge(parts); obs.append(mesh('cone', V, F, mc, attrs=dict(c=c), do_link=False))
    m = int(rng.integers(15, 19)); parts = []
    for i in range(m):
        v, f, t = petal(rng.uniform(.040, .048), rng.uniform(.0125, .0150), 18 if hi else 8, 11 if hi else 5, rng.uniform(.55, 1.05), .16, .05, seed * 50 + i, .012)
        v = v + [0, .0145, -.0225 - .0012 * (i % 2)]; parts.append((rotz(v, i / m * 2 * np.pi + rng.normal(0, .05)), f, t))
    V, F, c = merge(parts); obs.append(mesh('petals', V, F, mp, attrs=dict(c=c), do_link=False))
    H = rng.uniform(.42, .60); sw = rng.normal(0, .05, 2); z = np.linspace(0, 1, 26)
    st = np.stack([sw[0] * z**2, sw[1] * z**2, -.027 - H * z], 1); v, f = tube(st, .0021 + .0010 * z + .0035 * np.exp(-(z / .012)**2), 9); parts = [(v, f, .5)]
    for i in range(16):
        v2, f2, t2 = petal(.012, .0038, 6, 3, .8, .1, 0, i, 0); parts.append((rotz(v2 + [0, .005, -.0255], i / 16 * 6.283), f2, .4 + .3 * t2))
    for i in range(9):
        zz = rng.uniform(.35, .95); v2, f2, t2 = petal(rng.uniform(.09, .15), rng.uniform(.022, .034), 14, 5, rng.uniform(.5, 1.3), .25, 0, i + seed * 7, .03); an = rng.uniform(0, 6.283)
        v2 = v2 @ np.array([[1, 0, 0], [0, .78, .62], [0, -.62, .78]]); base = np.array([np.interp(zz, z, st[:, 0]), np.interp(zz, z, st[:, 1]), np.interp(zz, z, st[:, 2])]); parts.append((rotz(v2, an) + base, f2, .35 + .5 * t2))
    V, F, c = merge(parts); obs.append(mesh('stem', V, F, mg, attrs=dict(c=c), do_link=False)); return obs, H

def ell_mesh(c, r, nu=24, nv=32):
    a = np.linspace(0, np.pi, nu); b = np.linspace(0, 2 * np.pi, nv, endpoint=False); A, B = np.meshgrid(a, b, indexing='ij')
    return np.stack([r[0] * np.sin(A) * np.cos(B), r[1] * np.sin(A) * np.sin(B), r[2] * np.cos(A)], -1).reshape(-1, 3) + c, grid_faces(nu, nv, wrap_v=True)

def joined(name, obs):
    """merge several mesh objects (keeping materials) into one prototype"""
    V, F, C, M, mats, o = [], [], [], [], [], 0
    for i, ob in enumerate(obs):
        me = ob.data; v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); f = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', f)
        c = np.empty(len(me.vertices), np.float32); me.attributes['c'].data.foreach_get('value', c)
        V.append(v.reshape(-1, 3)); F.append(f.reshape(-1, 4) + o); C.append(c); M.append(np.full(len(f) // 4, i, np.int32)); mats.append(me.materials[0]); o += len(me.vertices)
    ob = mesh(name, np.concatenate(V), np.concatenate(F), None, attrs=dict(c=np.concatenate(C)), do_link=False)
    for m in mats: ob.data.materials.append(m)
    ob.data.polygons.foreach_set('material_index', np.concatenate(M)); return ob

def tree_mats():
    def f(lo, mid, hi):
        def q(g):
            c = g.attr('c'); r = g.attr('rnd', True); 
            leaf = g.ramp(g.m('ADD', c, g.m('MULTIPLY', g.m('SUBTRACT', r, .5), .55)), [(.15, lo), (.55, mid), (1, hi)])
            leaf = g.mix(g.map(g.attr('aut', True), .0, 1, 0, 1), leaf, (.30, .13, .012))
            bark = (.07, .05, .035); isl = g.map(c, .02, .04, 0, 1)
            s = g.bsdf(Base_Color=g.mix(isl, bark, leaf), Roughness=.6, Specular_IOR_Level=.25); t = g.n('ShaderNodeBsdfTranslucent', {0: g.mix(1, leaf, (1.4, 1.5, .5), 'MULTIPLY')})
            g.out(g.n('ShaderNodeMixShader', {0: g.m('MULTIPLY', isl, .28), 1: s, 2: t}))
        return q
    return material('needle', f((.009, .022, .008), (.028, .058, .016), (.085, .130, .034))), material('leaf', f((.017, .040, .007), (.058, .105, .016), (.150, .195, .036)))

def tree_protos(detail=1.0, nc=5, nb=3):
    mn, ml = tree_mats(); P = []
    for i in range(nc): V, F, c = conifer(i, int(30 * detail**.5), detail); P.append(mesh('con', V, F, mn, attrs=dict(c=c), do_link=False))
    for i in range(nb): V, F, c = broadleaf(100 + i, int(5200 * detail)); P.append(mesh('brd', V, F, ml, attrs=dict(c=c), do_link=False))
    return P
