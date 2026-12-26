"""Rainbow spring / turtle eye environment. World frame = eye frame (lake at origin, z = lake normal)."""
import numpy as np, math
from common import *
import turtle_geo as TG, eye as EY
from turtle import mat_head, mat_skin, skin_nodes, Turtle
import plants as PL

TUP = TG.EYE.T @ np.array([0, 0, 1.])            # turtle "up" seen from the eye frame
SUN_T = np.array([-.42, .72, .46]); SUN_T /= np.linalg.norm(SUN_T)
SUN_E = TG.EYE.T @ SUN_T
SUN_COL = (1.0, .80, .56)

def sky_nodes(sc, up, sund, strength=1.0):
    def f(g):
        d = g.vm('NORMALIZE', g.tc('Generated')); h = g.vm('DOT_PRODUCT', d, tuple(up)); s = g.vm('DOT_PRODUCT', d, tuple(sund))
        col = g.ramp(g.map(h, -1, 1), [(0, (.40, .40, .46)), (.44, (.60, .52, .50)), (.503, (.98, .66, .40)), (.530, (.66, .53, .46)), (.575, (.27, .37, .54)), (.66, (.085, .21, .47)), (1, (.020, .070, .26))])
        gl = g.m('POWER', g.m('MAXIMUM', s, 0), 9); gl2 = g.m('POWER', g.m('MAXIMUM', s, 0), 90)
        col = g.mix(1, col, g.n('ShaderNodeCombineColor', {0: g.m('MULTIPLY', gl, .55), 1: g.m('MULTIPLY', gl, .34), 2: g.m('MULTIPLY', gl, .16)}), 'ADD')
        col = g.mix(1, col, g.n('ShaderNodeCombineColor', {0: g.m('MULTIPLY', gl2, 2.2), 1: g.m('MULTIPLY', gl2, 1.5), 2: g.m('MULTIPLY', gl2, .8)}), 'ADD')
        g.L.new(g.n('ShaderNodeBackground', {0: col, 1: strength}), g.N.new('ShaderNodeOutputWorld').inputs[0])
    world_nodes(sc, f)

def mat_iris():
    def f(g):
        P = g.tc('Object'); s = g.n('ShaderNodeSeparateXYZ', {0: P}, out=None); x, y = s.outputs[0], s.outputs[1]
        r = g.vm('LENGTH', g.n('ShaderNodeCombineXYZ', {0: x, 1: y})); rho = g.m('DIVIDE', r, 112)
        pv = g.N.new('ShaderNodeValue'); pv.name = 'PUPIL'; pv.outputs[0].default_value = .36; pup = pv.outputs[0]
        ux, uy = g.m('DIVIDE', x, g.m('MAXIMUM', r, .01)), g.m('DIVIDE', y, g.m('MAXIMUM', r, .01))
        def polar(k, kr): return g.n('ShaderNodeCombineXYZ', {0: g.m('MULTIPLY', ux, k), 1: g.m('MULTIPLY', uy, k), 2: g.m('MULTIPLY', rho, kr)})
        fib = g.noise(polar(21, 2.0), 1.0, 7, .62, .9); fib2 = g.noise(polar(62, 5.0), 1.0, 5, .6, .5); wob = g.noise(polar(3.2, 1.6), 1.0, 5, .6); big = g.noise(g.vm('SCALE', P, scale=.022), 1, 7, .62)
        # position between pupil edge and shore, jittered by the fibres so bands interfinger
        t = g.m('DIVIDE', g.m('SUBTRACT', rho, pup), g.m('SUBTRACT', 1.10, pup))
        t = g.m('ADD', t, g.m('ADD', g.m('MULTIPLY', g.m('SUBTRACT', fib, .5), .30), g.m('ADD', g.m('ADD', g.m('MULTIPLY', g.m('SUBTRACT', wob, .5), .30), g.m('MULTIPLY', g.m('SUBTRACT', big, .5), .16)), g.m('MULTIPLY', g.m('SUBTRACT', fib2, .5), .12))))
        col = g.ramp(t, [(0, (.001, .004, .014)), (.045, (.002, .018, .060)), (.15, (.003, .085, .22)), (.27, (.006, .24, .30)), (.37, (.035, .33, .16)), (.46, (.30, .42, .035)), (.55, (.72, .46, .016)), (.67, (.72, .23, .010)), (.80, (.46, .10, .010)), (.93, (.26, .055, .012)), (1, (.17, .050, .018))])
        cr = g.map(fib, .34, .60, .42, 1.18); col = g.mix(1, col, g.n('ShaderNodeCombineColor', {0: cr, 1: cr, 2: cr}), 'MULTIPLY')
        c2 = g.map(fib2, .3, .7, .72, 1.22); col = g.mix(g.map(t, 0, .2), col, g.mix(1, col, g.n('ShaderNodeCombineColor', {0: c2, 1: c2, 2: c2}), 'MULTIPLY'))
        h = g.m('ADD', g.m('MULTIPLY', fib, 5), g.m('MULTIPLY', fib2, 1.6))
        d = g.n('ShaderNodeBsdfDiffuse', {0: col, 'Normal': g.bump(h, 1.0, 1.0)}); em = g.n('ShaderNodeEmission', {0: col, 1: .28})
        g.out(g.n('ShaderNodeAddShader', {0: d, 1: em}))
    return material('iris', f)

def mat_water():
    def f(g):
        dr = g.N.new('ShaderNodeVectorMath'); dr.operation = 'ADD'; dr.name = 'DRIFT'; g.L.new(g.tc('Object'), dr.inputs[0]); P = dr.outputs[0]
        h = g.m('ADD', g.m('MULTIPLY', g.noise(P, .16, 5, .55), .5), g.m('MULTIPLY', g.noise(P, .012, 2), 1.2))
        n = g.bump(h, .10, 1.0); fr = g.n('ShaderNodeFresnel', {'IOR': 1.36, 'Normal': n})
        gl = g.n('ShaderNodeBsdfAnisotropic', {'Color': (1, 1, 1), 'Roughness': .035, 'Normal': n}); tr = g.n('ShaderNodeBsdfTransparent', {0: (.97, .99, 1)})
        g.out(g.n('ShaderNodeMixShader', {0: g.m('MULTIPLY', fr, 1.0, clamp=True), 1: tr, 2: gl}))
    return material('water', f)

def mat_lid():
    def f(g):
        skin, moss, mc, n1, n2, n3, P, k = skin_nodes(g); s = g.attr('s'); n = g.noise(P, .10, 8, .62)
        t = g.m('ADD', s, g.m('MULTIPLY', g.m('SUBTRACT', n, .5), .11))
        shore = g.ramp(t, [(0, (.16, .055, .018)), (.022, (.34, .12, .025)), (.045, (.50, .30, .13)), (.075, (.46, .37, .25)), (.12, (.20, .16, .10))])
        nz = g.n('ShaderNodeSeparateXYZ', {0: g.geo('Normal')}, out=2)
        green = g.m('MULTIPLY', g.map(t, .075, .14, 0, 1, True), g.map(g.m('ADD', nz, g.m('MULTIPLY', g.m('SUBTRACT', n, .5), .9)), .42, .78, 0, 1, True))
        base = g.mix(g.map(t, .07, .13, 0, 1, True), shore, skin); col = g.mix(green, base, mc)
        wet = g.map(t, .015, .10, .12, .9, True)
        h = g.m('ADD', g.m('MULTIPLY', g.noise(P, .16, 9, .66), 3.0), g.m('MULTIPLY', g.noise(P, 1.4, 6, .6), .35))
        g.out(g.bsdf(Base_Color=col, Roughness=wet, Specular_IOR_Level=.45, Normal=g.bump(h, .8, 1.0)))
    return material('lid', f)

class Spring:
    def __init__(s, npz, lid_res=(520, 150), forest=True, detail=1.0, max_trees=60000, protos=None):
        s.npz = npz; s.T = Turtle(npz, flippers=False, shell=False, head=False); rng = np.random.default_rng(4); d = s.T.d
        inv = Matrix([[*TG.EYE.T[i], float(-(TG.EYE.T @ TG.EC)[i])] for i in range(3)] + [[0, 0, 0, 1]])
        s.T.root.matrix_world = inv
        hm = mat_head(); s.head = mesh('head', d['h_V'], d['h_F'], hm, attrs=dict(edge=d['h_edge'], cid=d['h_cid'], beak=d['h_beak'])); s.head.parent = s.T.root
        # lake
        a = np.linspace(0, 2 * np.pi, 720, endpoint=False); r = np.linspace(0, 1, 160)**.8 * 134; R, A = np.meshgrid(r, a, indexing='ij'); x, y = (R * np.cos(A)).ravel(), (R * np.sin(A)).ravel()
        F = grid_faces(160, 720, wrap_v=True); s.water_m = mat_water()
        s.water = mesh('water', np.column_stack([x, y, EY.cap(x, y)]), F, s.water_m)
        rr = R.ravel() / 112; dep = .35 + 5.5 * smooth(1 - rr, 0, .5) + 16 * smooth(1 - rr, .55, .95)
        s.iris_xy = (x, y, np.maximum(dep, 1.3)); dep = s.iris_xy[2]; s.iris_m = mat_iris(); s.iris = mesh('iris', np.column_stack([x, y, EY.cap(x, y) - dep]), F, s.iris_m)
        # lids
        lm = mat_lid(); s.lids = {}; s.grid = EY.lid_grid(*lid_res)
        for up in (True, False):
            U, S = s.grid; dt, e, cid = EY.lid_detail(U, S, up)
            if not up: q = EY.lid(U, S, up, 0., dt); dt = dt - 1.5 * (1 - smooth(np.hypot(q[..., 0] + 83, q[..., 1] + 100), 21, 31))
            V = EY.lid(U, S, up, 0., dt).reshape(-1, 3); F = grid_faces(*lid_res); F = F[:, ::-1] if up else F
            o = mesh('lid', V, F, lm, attrs=dict(edge=e.ravel() * 5, cid=cid.ravel(), s=S.ravel())); s.lids[up] = (o, dt)
        if forest: s.forest(rng, max_trees, detail, protos)
    def water_t(s, t): s.water_m.node_tree.nodes['DRIFT'].inputs[1].default_value = (t * .9, t * .6, t * .5)
    def forest(s, rng, max_trees, detail, protos):
        pr = protos or PL.tree_protos(detail); d = s.T.d; V = d['h_V']; F = d['h_F']; s.protos = pr
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; cr = np.cross(b - a, c - a); ar = np.linalg.norm(cr, axis=1) / 2; N = cr / (2 * ar[:, None] + 1e-9)
        cen = (a + b + c) / 3; E = TG.T2eye(cen); near = np.hypot(E[:, 0], E[:, 1])
        up = N[:, 2]; en = N @ TG.EN; f = fbm(cen / 230, 4, seed=77); 
        w = ar * smooth(up + f * .55, .12, .55) * (1 - d['h_beak'][F[:, 0]]) * smooth(near, 205, 235)
        nearb = ar * np.exp(-((near - 235) / 120)**2) * smooth(f, -.45, .1) * (E[:, 2] > -80) * 1.1 * smooth(near, 205, 222)
        w = np.maximum(w, nearb) * smooth(d['h_edge'][F[:, 0]], 2, 14); w[cen[:, 0] < 4300] *= .3
        n = int(min(max_trees, w.sum() / 95)); i = rng.choice(len(F), n, p=w / w.sum()); u = rng.dirichlet((1, 1, 1), n)
        P = (a[i] * u[:, :1] + b[i] * u[:, 1:2] + c[i] * u[:, 2:]); D = N[i] * .5 + np.array([0, 0, .75]) + rng.normal(0, .05, (n, 3))
        P, D = TG.T2eye(P), D @ TG.EYE; g = fbm(P / 90, 3, seed=5); con = rng.random(n) < smooth(g, -.35, .30)
        pick = np.where(con, rng.integers(0, 5, n), rng.integers(5, 8, n)); h = np.where(con, rng.uniform(13, 27, n), rng.uniform(9, 17, n)) * (.8 + .4 * rng.random(n))
        scatter('forest', P - D / np.linalg.norm(D, axis=1, keepdims=True) * .5, align_z(D, rng.uniform(0, 6.28, n)), h, pr, pick, dict(rnd=rng.random(n), aut=(rng.random(n) < .05) * rng.random(n)))
        # lash-forest rooted on the lids
        s.lt = {}
        for up in (True, False):
            U, S = s.grid; n = 5200 if up else 3600; u = rng.random(n * 4); sv = rng.beta(1.2, 2.0, n * 4) * .95 + .075
            f = fbm(np.stack([u * 9, sv * 3, np.full(n * 4, 1. * up)], -1), 4, seed=9); ok = (sv < 1.0) & (f > -.25 + .22 * (sv < .10)) & (np.sin(np.pi * u) > .03)
            if not up: q = EY.lid(u, sv, False, 0.); ok &= np.hypot(q[:, 0] + 83, q[:, 1] + 100) > 27   # the butterfly's meadow
            u, sv = u[ok][:n], sv[ok][:n]; n = len(u); iu = np.clip((u * (U.shape[0] - 1)).round().astype(int), 0, U.shape[0] - 1); js = np.searchsorted(S[0], sv).clip(0, S.shape[1] - 1)
            con = rng.random(n) < .72; lash = 1 + .55 * np.exp(-((sv - .13) / .06)**2) * up
            h = np.where(con, rng.uniform(9, 18, n), rng.uniform(6, 11, n)) * lash; pick = np.where(con, rng.integers(0, 5, n), rng.integers(5, 8, n)).astype(float)
            P, D = s.lid_pts(up, iu, js, 0.); dt = dict(rnd=rng.random(n), aut=(rng.random(n) < .06) * rng.random(n))
            yaw = rng.uniform(0, 6.28, n); o = scatter('lash%d' % up, P, align_z(D, yaw), h, pr, pick, dt); s.lt[up] = (o, iu, js, yaw)
    def lid_pts(s, up, iu, js, close):
        U, S = s.grid; o, dt = s.lids[up]; V = EY.lid(U, S, up, close, dt); P = V[iu, js]
        i2 = np.clip(iu + 3, 0, U.shape[0] - 1); i1 = np.clip(iu - 3, 0, U.shape[0] - 1); j2 = np.clip(js + 3, 0, U.shape[1] - 1); j1 = np.clip(js - 3, 0, U.shape[1] - 1)
        N = np.cross(V[i2, js] - V[i1, js], V[iu, j2] - V[iu, j1]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9; N *= np.sign(N[:, 2:3])
        return P - N * .3, N * .8 + TUP * .28
    def pose(s, close=0., pupil=.36, gaze=(0, 0)):
        U, S = s.grid
        for up, (o, dt) in s.lids.items():
            o.data.vertices.foreach_set('co', EY.lid(U, S, up, close, dt).astype(np.float32).ravel()); o.data.update(); o.update_tag()
            if hasattr(s, 'lt'):
                t, iu, js, yaw = s.lt[up]; P, D = s.lid_pts(up, iu, js, close); t.data.vertices.foreach_set('co', P.astype(np.float32).ravel()); t.data.attributes['rot'].data.foreach_set('value', align_z(D, yaw).astype(np.float32).ravel()); t.data.update(); t.update_tag()
        s.iris_m.node_tree.nodes['PUPIL'].outputs[0].default_value = pupil
        x, y, dep = s.iris_xy; s.iris.location = (gaze[0], gaze[1], 0); s.iris.data.vertices.foreach_set('co', np.column_stack([x, y, EY.cap(x + gaze[0], y + gaze[1]) - dep]).astype(np.float32).ravel()); s.iris.data.update(); s.iris.update_tag()
