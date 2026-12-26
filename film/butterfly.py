"""Blue morpho, built scale by scale. Units: millimetres. Body along +Y, wings in +-X, up +Z."""
import numpy as np, bpy, math
from common import *
from matplotlib_path import contains, dist_poly

# wing outlines (right side), millimetres
FORE = smoothpath([(1.5, 5), (14, 17), (30, 28), (46, 36.5), (57, 40), (62.5, 38.5), (63, 33), (59, 24), (55.5, 13), (54, 3), (51.5, -4), (44, -7.5), (30, -7), (15, -4), (3, -1), (1.2, 2), (1.5, 5)], 260)[:-1]
HIND = smoothpath([(1.5, 1), (12, 5), (28, 6), (42, 2), (49, -8), (50.5, -20), (46.5, -31), (39, -39), (30, -44.5), (21, -46), (14, -42), (9, -32), (5, -18), (2, -6), (1.5, 1)], 260)[:-1]

def veins(which):
    if which == 0:
        r = (2, 3); cell = (29, 14)
        ends = [(52, 38.8), (60, 39.5), (62.8, 34), (59.5, 25), (56.5, 16), (54.5, 6), (51.5, -3.5), (42, -7.4)]
        starts = [(20, 17), (27, 19), (31, 18), (32, 15.5), (31, 12.5), (28, 9), (22, 6.5), (3, 1)]
        base = [[r, (15, 15), (28, 20)], [r, (14, 6.5), (24, 7.5), (31, 12)], [(28, 20), (31.5, 17), (31, 12)]]
    else:
        r = (2, -1)
        ends = [(44, 0), (49.5, -10), (50, -21), (46, -31.5), (39, -39), (30, -44.4), (21, -45.8), (13, -40)]
        starts = [(17, 1), (22, -3), (25, -7), (25, -11), (23, -14), (20, -16), (12, -13), (4, -8)]
        base = [[r, (12, 0), (22, -3)], [r, (9, -9), (18, -15), (23, -14)], [(22, -3), (25.5, -8), (23, -14)]]
    V = [smoothpath(b, 30) for b in base]
    for s, e in zip(starts, ends):
        s = np.array(s, float); e = np.array(e, float); d = e - s
        n = np.array([-d[1], d[0]]); V.append(smoothpath([s, s + d * .35 + n * .05, s + d * .7 + n * .05, e], 40))
    return V

def surf(p2, which):
    """Gentle 3D relief of the wing membrane: camber + pleats along the veins."""
    x, y = p2[:, 0], p2[:, 1]
    z = 1.6 * np.sin(np.clip(x / 62, 0, 1) * 2.6) - .0009 * (y - 5)**2 * np.clip(x / 40, 0, 1)
    return z

def pattern(p2, which, rng):
    """Per-scale pigment: returns (blue 0..1, white 0..1, tone)"""
    out = FORE if which == 0 else HIND
    d = dist_poly(p2, out)
    x, y = p2[:, 0], p2[:, 1]
    n = fbm(np.stack([x * .25, y * .25, np.full_like(x, which * 9.)], -1), 4, seed=3)
    r = np.hypot(x - 2, y - 2)
    # black margin is wide on the outer edge, narrow on costa/inner edge
    if which == 0:
        outer = smooth(x + .25 * y, 38, 58); marg = 2.0 + 11.5 * outer
    else:
        outer = smooth(np.hypot(x - 6, y + 4), 26, 43); marg = 1.6 + 7.5 * outer
    blue = smooth(d + n * 2.2, marg - .8, marg + 1.3)
    blue *= smooth(r + n * 3, 3, 11)
    white = np.zeros_like(x)
    # marginal white spots, two rows between the veins
    ce = np.array([v[-1] for v in veins(which)[3:]]); mids = (ce[1:] + ce[:-1]) / 2
    cen = np.array([20, 8.]) if which == 0 else np.array([18, -14.])
    for k, m in enumerate(mids[1:] if which == 0 else mids):
        dr = (cen - m); dr /= np.linalg.norm(dr)
        for off, s in ((2.2, .95), (6.3, .75 if which == 0 else .5)):
            c = m + dr * off; q = p2 - c; a = q @ dr; b = q @ np.array([-dr[1], dr[0]])
            white = np.maximum(white, 1 - smooth(np.hypot(a * 1.15, b * .85) + n * .35, s * .75, s * 1.15))
    if which == 0:   # costal white dashes near the apex
        for c, s in (((45, 31.5), 1.5), ((49.5, 30), 1.15)):
            q = p2 - np.array(c); white = np.maximum(white, 1 - smooth(np.hypot(q[:, 0] * .55 + q[:, 1] * .45, q[:, 0] * .8 - q[:, 1] * .8) + n * .4, s * .7, s * 1.1))
    fringe = (d < .55) & (rng.random(len(x)) < .22) & (x > 25)
    white = np.maximum(white, fringe * .55)
    vd = np.full(len(x), 9.)
    for v in veins(which):
        for i in range(0, len(v) - 1, 1):
            a, b = v[i], v[i + 1]; ab = b - a; t = np.clip(((p2 - a) @ ab) / (ab @ ab), 0, 1)
            vd = np.minimum(vd, np.hypot(*(p2 - a - t[:, None] * ab).T))
    blue *= .25 + .75 * smooth(vd, .08, .30)
    return blue, white, vd

def scale_proto(name, mat, seed, teeth, L=.30, W=.165, detail=1):
    """One wing scale: a curved spatula with real longitudinal ridges and cross-ribs."""
    rng = np.random.default_rng(seed)
    nu, nv = (14 * detail + 1, 26 * detail + 1)
    u = np.linspace(-1, 1, nv); t = np.linspace(0, 1, nu)
    T, U = np.meshgrid(t, u, indexing='ij')
    w = W / 2 * (np.minimum(1, (T / .32 + .16))**.75) * (1 - .22 * smooth(T, .72, 1.0) )
    tip = L * (1 - .10 * np.abs(U)**2.4 + .035 * np.cos(U * np.pi * teeth) * (1 - U * U * .4))
    X = U * w; Y = T * tip
    ridge = .0022 * np.abs(np.sin(U * np.pi * 6.5)) if detail > 1 else 0 * U
    Z = .030 * np.sin(T * 1.9) - .018 * U**2 * (T + .2) - .03 * T**3 + ridge + .004 * rng.normal() * T * U
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    uv = np.stack([(U + 1) / 2, T], -1).reshape(-1, 2)
    return mesh(name, V, grid_faces(nu, nv), mat, uv=uv, do_link=False)

def scale_material():
    def f(g):
        uv = g.n('ShaderNodeUVMap'); s = g.n('ShaderNodeSeparateXYZ', {0: uv}, out=None); u, v = s.outputs[0], s.outputs[1]
        blue = g.attr('blue', True); white = g.attr('white', True); rnd = g.attr('rnd', True)
        # nano-ridges: ~22 per scale + crossribs, as bump
        r1 = g.m('ABSOLUTE', g.m('SINE', g.m('MULTIPLY', u, 3.14159 * 22)))
        r2 = g.m('ABSOLUTE', g.m('SINE', g.m('MULTIPLY', v, 3.14159 * 60)))
        h = g.m('ADD', r1, g.m('MULTIPLY', r2, .22))
        bump = g.bump(h, .55, .0035)
        facing = g.n('ShaderNodeLayerWeight', {'Blend': .5, 'Normal': bump}, out=1)
        # structural colour: electric blue head-on, violet at grazing, cyan glints
        col = g.ramp(facing, [(0, (.003, .165, .74)), (.35, (.003, .090, .68)), (.65, (.015, .035, .55)), (1, (.14, .02, .40))])
        jitter = g.map(rnd, 0, 1, .72, 1.22)
        col = g.mix(1.0, col, g.n('ShaderNodeCombineColor', {0: jitter, 1: jitter, 2: jitter}), 'MULTIPLY')
        gl = g.n('ShaderNodeBsdfAnisotropic', {'Color': col, 'Roughness': .40, 'Anisotropy': .62, 'Rotation': .25, 'Normal': bump})
        gl2 = g.n('ShaderNodeBsdfAnisotropic', {'Color': g.ramp(facing, [(0, (.05, .55, 1)), (.5, (.03, .25, 1)), (1, (.3, .1, .8))]), 'Roughness': .15, 'Anisotropy': .5, 'Rotation': .25, 'Normal': bump})
        irid = g.n('ShaderNodeMixShader', {0: .12, 1: gl, 2: gl2})
        base = g.bsdf(Base_Color=(.012, .008, .008), Roughness=.45, Normal=bump, Specular_IOR_Level=.35, Sheen_Weight=.15)
        wh = g.bsdf(Base_Color=(.80, .80, .84), Roughness=.6, Normal=bump)
        a = g.n('ShaderNodeMixShader', {0: blue, 1: base, 2: irid})
        b = g.n('ShaderNodeMixShader', {0: white, 1: a, 2: wh})
        g.out(b)
    return material('scale', f)

def build_wing(which, mat, protos, density=1.0, seed=0, side=1):
    """Rows of overlapping scales on both faces of one wing. Returns the scatter object."""
    rng = np.random.default_rng(seed + which)
    out = FORE if which == 0 else HIND
    root = np.array([1.5, 2.5 if which == 0 else 0.])
    lo, hi = out.min(0), out.max(0)
    # rows follow arcs around the wing root, like the real animal
    pr, pc = .165 / density, .118 / density
    rmax = np.hypot(*(out - root).T).max()
    P = []; D = []
    for k, r in enumerate(np.arange(.6, rmax, pr)):
        n = max(3, int(r * np.pi * 1.25 / pc)); a = (np.arange(n) + .5 * (k % 2) + rng.uniform(-.12, .12, n)) / n * np.pi * 1.25 - np.pi * .72
        rr = r + rng.normal(0, .014, n)
        P.append(np.stack([root[0] + rr * np.cos(a), root[1] + rr * np.sin(a)], 1)); D.append(np.stack([np.cos(a), np.sin(a)], 1))
    P = np.concatenate(P); D = np.concatenate(D)
    ok = contains(P, out); P, D = P[ok], D[ok]
    blue, white, vd = pattern(P, which, rng)
    n = len(P)
    # membrane normal from relief
    e = .05; z0 = surf(P, which); zx = (surf(P + [e, 0], which) - z0) / e; zy = (surf(P + [0, e], which) - z0) / e
    N = np.stack([-zx, -zy, np.ones(n)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True)
    obs = []
    for face in (1, -1):
        jit = rng.normal(0, .07, n); c, s = np.cos(jit), np.sin(jit)
        Dj = np.stack([D[:, 0] * c - D[:, 1] * s, D[:, 0] * s + D[:, 1] * c, 0 * jit], 1)
        Nn = N * face + rng.normal(0, .045, (n, 3))
        Y = Dj - Nn * (Dj * Nn).sum(1, keepdims=True) / (Nn * Nn).sum(1, keepdims=True); Y /= np.linalg.norm(Y, axis=1, keepdims=True)
        # scales are hinged at the base and lifted at the tip so they shingle
        Zv = Nn / np.linalg.norm(Nn, axis=1, keepdims=True); lift = .11 + rng.uniform(0, .07, n)
        Y2 = Y * np.cos(lift)[:, None] + Zv * np.sin(lift)[:, None]; Z2 = Zv * np.cos(lift)[:, None] - Y * np.sin(lift)[:, None]
        q = quat_from_axes(np.cross(Y2, Z2), Y2, Z2)
        pos = np.stack([P[:, 0], P[:, 1], z0 + face * .02], 1)
        if side < 0:   # mirror: x -> -x, reflect rotation
            pos[:, 0] *= -1; X2 = np.cross(Y2, Z2); m = np.array([-1, 1, 1.]); Y3 = Y2 * m; Z3 = Z2 * m; q = quat_from_axes(np.cross(Y3, Z3), Y3, Z3)
        under = face < 0
        b = blue * (0.0 if under else 1); w = np.where(under, np.clip(white * .7 + .10, 0, 1), white)
        obs.append(scatter('wing%d_%d_%d' % (which, face, side), pos, q, rng.uniform(.88, 1.14, n) / density, protos, rng.integers(0, len(protos), n), {'blue': b, 'white': w, 'rnd': rng.random(n)}))
    # membrane + veins
    M = []
    g = 90; gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], g), np.linspace(lo[1], hi[1], g), indexing='ij'); q2 = np.stack([gx.ravel(), gy.ravel()], 1)
    inside = contains(q2, out) & (dist_poly(q2, out) > .35)
    F = grid_faces(g, g); F = F[inside[F].all(1)]
    m = material('membrane', lambda G: G.out(G.bsdf(Base_Color=(.01, .008, .01), Roughness=.6))) if 'membrane' not in bpy.data.materials else bpy.data.materials['membrane']
    v3 = np.column_stack([q2[:, 0] * side, q2[:, 1], surf(q2, which)])
    obs.append(mesh('memb', v3, F, m))
    parts = []
    for v in veins(which):
        vv = np.column_stack([v[:, 0] * side, v[:, 1], surf(v, which) + .015]); L = np.linspace(1, .45, len(v))
        parts.append(tube(vv, .095 * L * (1.3 - .7 * np.clip(v[:, 0] / 60, 0, 1)), 8))
    V, Fv = join(parts); obs.append(mesh('veins', V, Fv, m))
    return obs

def body(parent, hair_n=26000, seed=5):
    rng = np.random.default_rng(seed)
    skin = material('bskin', lambda g: g.out(g.bsdf(Base_Color=(.012, .010, .012), Roughness=.42)))
    def furm(g):
        t = g.n('ShaderNodeHairInfo', out='Intercept') if False else g.n('ShaderNodeHairInfo', out=1)
        r = g.n('ShaderNodeHairInfo', out='Random') if True else None
        c = g.mix(g.map(r, 0, 1, 0, 1), (.020, .017, .018), (.09, .085, .10)); c = g.mix(g.map(t, .3, 1, 0, .7), c, (.13, .15, .22))
        g.out(g.bsdf(Base_Color=c, Roughness=.38, Specular_IOR_Level=.6, Sheen_Weight=.2))
    fur = material('fur', furm)
    def ell(c, r, tilt=0, nu=40, nv=48, seg=0):
        a = np.linspace(0, np.pi, nu); b = np.linspace(0, 2 * np.pi, nv, endpoint=False); A, B = np.meshgrid(a, b, indexing='ij')
        rr = 1 + (seg and .05 * np.abs(np.sin(A * seg)))
        P = np.stack([r[0] * np.sin(A) * np.cos(B) * rr, r[1] * np.cos(A), r[2] * np.sin(A) * np.sin(B) * rr], -1).reshape(-1, 3)
        c_, s_ = math.cos(tilt), math.sin(tilt); P = np.column_stack([P[:, 0], P[:, 1] * c_ - P[:, 2] * s_, P[:, 1] * s_ + P[:, 2] * c_]) + c
        return P, grid_faces(nu, nv, wrap_v=True)
    parts = {'thorax': ell((0, 3, .4), (3.0, 5.6, 2.9)), 'abd': ell((0, -9.5, -.9), (2.1, 9.8, 2.2), .10, seg=8), 'head': ell((0, 9.6, .2), (1.75, 1.6, 1.6))}
    for k, (V, F) in parts.items():
        o = mesh(k, V, F, skin); o.parent = parent
        me = o.data; nn = np.empty(len(V) * 3, np.float32); me.vertex_normals.foreach_get('vector', nn); nn = nn.reshape(-1, 3)
        c = V.mean(0); nn *= np.sign(((V - c) * nn).sum(1, keepdims=True))
        n = {'thorax': int(hair_n * .55), 'abd': int(hair_n * .33), 'head': int(hair_n * .12)}[k]
        f = F[rng.integers(0, len(F), n)]; w = rng.dirichlet((1, 1, 1, 1), n)
        R = (V[f] * w[..., None]).sum(1); D = (nn[f] * w[..., None]).sum(1)
        D = D * .75 + np.array([0, -.9, .1]) * (1 if k != 'head' else -.4) + rng.normal(0, .16, (n, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True)
        hair('fur_' + k, R, D, {'thorax': 2.0, 'abd': .95, 'head': .9}[k], .017, fur, 5, .28, .0, seed, parent)
    # eyes, antennae, proboscis, legs
    def eyem(g):
        v = g.voronoi(g.tc('Generated'), 46, 'DISTANCE_TO_EDGE'); 
        g.out(g.bsdf(Base_Color=(.035, .014, .008), Roughness=.09, Coat_Weight=1.0, Coat_Roughness=.03, Normal=g.bump(v, .15, .05)))
    em = material('eye', eyem)
    for s in (-1, 1):
        V, F = ell((s * 1.35, 10.0, .45), (.95, 1.15, 1.15)); mesh('beye', V, F, em).parent = parent
        p = smoothpath([(s * .5, 10.6, 1.2), (s * 3, 15, 4.5), (s * 7.5, 21, 7.5), (s * 11.5, 25.5, 8.6)], 60); t = np.linspace(0, 1, 60)
        r = .12 + .20 * smooth(t, .86, .95) - .2 * smooth(t, .975, 1); V, F = tube(p, r * (1 + .10 * np.sin(t * 260)), 10); mesh('ant', V, F, skin).parent = parent
        for j, (yy, ex) in enumerate(((5.5, (6.0, 9.5, -7.6)), (2.5, (7.5, 1.5, -7.6)))):
            p = smoothpath([(s * 1.2, yy, -1.6), (s * 4.2, yy + (ex[1] - yy) * .3, -.8), (s * 5.6, yy + (ex[1] - yy) * .7, -4.2), (s * ex[0], ex[1], ex[2])], 30)
            V, F = tube(p, np.linspace(.30, .12, 30), 8); mesh('leg', V, F, skin).parent = parent
    th = np.linspace(0, 4.6 * np.pi, 90); rr = 1.25 * np.exp(-th * .13)
    p = np.stack([0 * th, 11.0 + 1.0 - rr * np.cos(th) * .9 , -1.5 + rr * np.sin(th) * .9], 1); V, F = tube(p, np.linspace(.15, .07, 90), 8); mesh('prob', V, F, skin).parent = parent

class Butterfly:
    def __init__(s, density=1.0, hair_n=26000, detail=2, protos=5):
        s.root = link(bpy.data.objects.new('butterfly', None))
        mat = scale_material(); pr = [scale_proto('scl%d' % i, mat, i, 3 + (i % 3), L=.30 + .02 * (i % 2), detail=detail) for i in range(protos)]
        s.piv = {}
        for side in (1, -1):
            for w in (0, 1):
                e = link(bpy.data.objects.new('piv', None)); e.parent = s.root; e.location = (0, 0, 1.4 - .35 * w)
                for o in build_wing(w, mat, pr, density, 7, side): o.parent = e
                s.piv[(side, w)] = e
        body(s.root, hair_n)
    def pose(s, ang, lag=0.06):
        """ang: wing elevation above horizontal, radians."""
        for (side, w), e in s.piv.items():
            a = ang - lag * w; e.rotation_euler = (0.0, -side * a, side * (.05 if w == 0 else 0))
