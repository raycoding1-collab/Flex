"""Shot E: the whole turtle world curls into a dewdrop, one of thousands on a spider's web.
Units: hero drop radius = 1. Web hangs in the XZ plane, camera on -Y."""
from common import *
import os, glob
from scipy.interpolate import PchipInterpolator
NE = 252
NPL = 8                                      # 6 worlds + 2 tiles of refracted forest
rng = np.random.default_rng(21)
HUB = np.array([14., 0., 31.])

def bokeh_png(path, w=3072):
    """dawn forest out of focus, painted as an equirectangular light field"""
    from PIL import Image
    h = w // 2; y, x = np.mgrid[0:h, 0:w].astype(np.float32); el = 1 - 2 * (y + .5) / h
    P = np.stack([np.cos(x / w * 2 * np.pi) * 2.2, np.sin(x / w * 2 * np.pi) * 2.2, el * 2.5], -1); n = fbm(P, 5, seed=4)[..., None]; n2 = fbm(P * 2.7, 4, seed=9)[..., None]
    base = np.array([.010, .022, .020]) * (1 - smooth(el, -.6, .5))[..., None] + np.array([.045, .085, .070]) * smooth(el, -.5, .7)[..., None]; im = base * (1 + 1.2 * n)
    sx, sy = .565, .40; g = np.exp(-(((x / w - sx) / .085)**2 + ((y / h - sy) / .17)**2)); g2 = np.exp(-(((x / w - sx) / .24)**2 + ((y / h - sy) / .34)**2)); im = im + (g[..., None] * np.array([1.0, .62, .26]) * .95 + g2[..., None] * np.array([.26, .26, .09]) * .75) * (1 + n2 * .6)
    r = np.random.default_rng(2)
    for i in range(1500):
        lx = r.normal(sx, .17) % 1; ly = np.clip(r.normal(.45, .13), .04, .96); R = r.uniform(.006, .021) * h * (1 if r.random() < .85 else 1.8); pr = math.exp(-((lx - sx) / .15)**2)
        c = np.array([1., .70, .32]) * pr + np.array([.35, .62, .22]) * (1 - pr) * .8 + r.uniform(0, .12, 3); a = r.uniform(.03, .30) * (.25 + pr) ; x0, y0 = int(lx * w), int(ly * h); q = int(R * 1.3) + 2
        if x0 < q or x0 > w - q - 1 or y0 < q or y0 > h - q - 1: continue
        yy, xx = np.mgrid[-q:q + 1, -q:q + 1]; d = np.hypot(xx, yy) / R; m = (1 - smooth(d, .93, 1.03)) * (.62 + .38 * d**3); im[y0 - q:y0 + q + 1, x0 - q:x0 + q + 1] += m[..., None] * c * a
    Image.fromarray((np.clip(im / 1.6, 0, 1)**(1 / 2.2) * 255).astype(np.uint8)).save(path); return im

def lens_nodes(g, img, idx=None, hero=False):
    """refraction of a picture plane through the centre of a water sphere, evaluated analytically"""
    N = g.geo('Normal'); I = g.geo('Incoming'); c = g.vm('DOT_PRODUCT', N, I); perp = g.vm('SUBTRACT', N, g.vm('SCALE', I, scale=c)); v = g.n('ShaderNodeVectorTransform', {0: perp}, vector_type='VECTOR', convert_from='WORLD', convert_to='CAMERA'); s = g.n('ShaderNodeSeparateXYZ', {0: v}, out=None)
    rho = g.m('MINIMUM', g.vm('LENGTH', perp), .9995); ti = g.m('ARCSINE', rho); tt = g.m('ARCSINE', g.m('DIVIDE', rho, 1.333)); p = g.m('SUBTRACT', rho, g.m('MULTIPLY', g.m('SQRT', g.m('SUBTRACT', 1, g.m('MULTIPLY', rho, rho))), g.m('TANGENT', g.m('SUBTRACT', ti, tt)))); k = g.m('DIVIDE', p, g.m('MAXIMUM', rho, 1e-4))
    px, py = g.m('MULTIPLY', s.outputs[0], k), g.m('MULTIPLY', s.outputs[1], k)
    f = .71 if hero else .51; u = g.m('ADD', .5, g.m('MULTIPLY', px, f * 9 / 16)); w = g.m('ADD', .5, g.m('MULTIPLY', py, f))
    if hero:
        kv = g.N.new('ShaderNodeValue'); kv.name = 'K'; K = kv.outputs[0]; win = g.n('ShaderNodeSeparateXYZ', {0: g.tc('Window')}, out=None); lv = g.N.new('ShaderNodeValue'); lv.name = 'LENS'; Q = lv.outputs[0]
        u = g.m('ADD', g.m('MULTIPLY', win.outputs[0], g.m('SUBTRACT', 1, Q)), g.m('MULTIPLY', u, Q)); w = g.m('ADD', g.m('MULTIPLY', win.outputs[1], g.m('SUBTRACT', 1, Q)), g.m('MULTIPLY', w, Q))
    else: u = g.m('DIVIDE', g.m('ADD', u, idx), NPL); K = 1.0
    t = g.N.new('ShaderNodeTexImage'); t.image = img; t.extension = 'EXTEND'; t.interpolation = 'Cubic'; g.L.new(g.n('ShaderNodeCombineXYZ', {0: u, 1: w}), t.inputs[0])
    return t.outputs[0], rho, K

def mat_drop(img, hero):
    def f(g):
        idx = None if hero else g.attr('pl', True); col, rho, K = lens_nodes(g, img, idx, hero)
        dim = g.N.new('ShaderNodeValue'); dim.name = 'DIM'; dim.outputs[0].default_value = 1.0
        # edge: the world gives way to refracted forest light, then a dark contact line
        edge = g.m('MULTIPLY', g.map(rho, .90, .985, 0, 1, True), K); dark = g.m('MULTIPLY', g.map(rho, .72, .97, 0, .92, True), K)
        nv = g.N.new('ShaderNodeValue'); nv.name = 'NIGHT'; nv.outputs[0].default_value = 0; nt = nv.outputs[0]; bl = g.attr('br', True) if not hero else 1.6
        day = g.mix(dark, col, (.004, .006, .008)); lum = g.n('ShaderNodeRGBToBW', {0: col}); star = g.mix(g.map(bl, .3, 2.2, 0, 1), (.16, .34, 1.0), (1.0, .86, .62))
        nc = g.mix(1, star, g.n('ShaderNodeCombineColor', {0: g.map(lum, 0, .8, .35, 1), 1: g.map(lum, 0, .8, .35, 1), 2: g.map(lum, 0, .8, .35, 1)}), 'MULTIPLY')
        em = g.n('ShaderNodeEmission', {0: g.mix(g.m('MULTIPLY', nt, .92), day, nc), 1: g.m('ADD', g.m('SUBTRACT', 1, nt), g.m('MULTIPLY', nt, g.m('MULTIPLY', bl, 1.5)))})
        gl = g.n('ShaderNodeBsdfRefraction', {'Color': (1, 1, 1), 'Roughness': .0, 'IOR': 1.333}); body = g.n('ShaderNodeMixShader', {0: g.m('MULTIPLY', edge, .75), 1: em, 2: gl})
        fr = g.m('MULTIPLY', g.n('ShaderNodeFresnel', {'IOR': 1.333}), K)
        fr = g.m('ADD', fr, g.m('MULTIPLY', K, .035)); refl = g.n('ShaderNodeBsdfAnisotropic', {'Color': (1, 1, 1), 'Roughness': .045})
        g.out(g.n('ShaderNodeMixShader', {0: fr, 1: body, 2: refl}))
    return material('drop_hero' if hero else 'drop', f)

def web(seed=3, nr=34, turns=30, R0=9., R1=112., hub=HUB):
    """orb web -> radial threads, sagging capture spiral, bead sites"""
    r = np.random.default_rng(seed); a = np.arange(nr) / nr * 2 * np.pi + r.normal(0, .032, nr); ext = r.uniform(1.10, 1.5, nr); parts = []; sites = []
    def warp(P): P = P.copy(); q = P - hub; P[..., 1] += 1.5 * np.sin(q[..., 0] / 31.) * np.cos(q[..., 2] / 27.) + .0009 * (q[..., 0]**2 + q[..., 2]**2); return P
    for i in range(nr):
        t = np.linspace(0, 1, 40); P = hub + np.stack([np.cos(a[i]) * t, 0 * t, np.sin(a[i]) * t], 1) * R1 * ext[i]; parts.append(tube(warp(P), .026, 5))
        for q in r.uniform(.06, .98, 60): sites.append((warp(hub + np.array([np.cos(a[i]), 0, np.sin(a[i])]) * R1 * q), r.uniform(.08, .20)))
    rad = R0
    for k in range(turns * nr):
        i, j = k % nr, (k + 1) % nr; r0 = R0 + (R1 - R0) * k / (turns * nr) + r.normal(0, .10); r1 = R0 + (R1 - R0) * (k + 1) / (turns * nr); 
        if k < 2.0 * nr and r.random() < .06 or r.random() < .012: continue
        A = hub + np.array([np.cos(a[i]), 0, np.sin(a[i])]) * r0; B = hub + np.array([np.cos(a[j]), 0, np.sin(a[j])]) * r1; L = np.linalg.norm(B - A); t = np.linspace(0, 1, 9); P = A + (B - A) * t[:, None]; P[:, 2] -= .055 * L * 4 * t * (1 - t); toward = hub - (A + B) / 2; toward /= np.linalg.norm(toward) + 1e-9; P += toward * (.03 * L * 4 * t * (1 - t))[:, None]
        P = warp(P); parts.append(tube(P, .022, 4)); n = max(1, int(L / 1.05)); 
        for q in (np.arange(n) + .5) / n + r.normal(0, .10 / n, n):
            q = min(.98, max(.02, q)); f = q * 8; ii = int(f); s = min(1.0, .15 + .42 * r.beta(1.6, 3.2)) if r.random() > .05 else r.uniform(.55, .98); sites.append((P[ii] * (1 - f + ii) + P[ii + 1] * (f - ii), s))
    return parts, sites

def camera_at(f):
    t = f / 24.; K = np.array([0, 1.0, 2.2, 3.6, 5.2, 7.0, 9.0, 11.]); d = math.exp(PchipInterpolator(K, np.log([1.17, 1.24, 2.7, 6.2, 19., 66., 215., 430.]))(min(t, 11.)))
    az = .42 * smooth(t, 1.2, 7.5) - .30 * smooth(t, 6, 11); el = .16 * smooth(t, 1.5, 6) - .10 * smooth(t, 6, 11); v = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    w = float(smooth(math.log(d), math.log(16), math.log(190))); tg = HUB * w; MM = .038
    # focus: the near face and the rim of the drop share the depth of field, so the world inside stays crisp; the lens opens up as we back away
    a, b = 1 / (d - 1), d / (d * d - 1); A1 = 1.7 / (1013 * (a - b)); foc, fst = d - .75 * (1 - w), float(np.interp(math.log(d), np.log([1.6, 2.7, 6.5, 19, 58, 150, 330]), [2.0, .45, .10, .055, .055, .08, .12])); q = float(smooth(t, 4.6, 5.6))
    A = min(A1, MM / fst) * float(smooth(t, 1.1, 2.6)); fz = 2 / (a + b); A, foc = A * (1 - q) + MM / fst * q, 1 / ((1 - q) / fz + q / foc); return tg + v * d, tg, np.array([0, 0, 1.]), 38., foc, (MM / A if A > 1e-6 else None)

def setup(sc, fr, preview):
    pd = os.environ.get('PLATES', 'plates'); st = {'pd': pd}; bg = os.path.join(pd, 'bokeh.png')
    if not os.path.exists(bg): bokeh_png(bg)
    hero_img = bpy.data.images.new('plate', 8, 8); fs = sorted(glob.glob(pd + '/hero_*.exr')); st['hero_files'] = fs
    hero_img = bpy.data.images.load(fs[0]); atlas = bpy.data.images.load(pd + '/atlas.exr'); st['img'] = hero_img
    V, F = ell(); hm, dm = mat_drop(hero_img, True), mat_drop(atlas, False); st['mats'] = (hm, dm)
    mesh('hero', V, F, hm); proto = mesh('d', V, F, dm, do_link=False)
    parts, sites = web(); th = material('silk', lambda g: g.out(g.n('ShaderNodeAddShader', {0: g.n('ShaderNodeBsdfHairPrincipled' if False else 'ShaderNodeBsdfAnisotropic', {'Color': (.75, .78, .82), 'Roughness': .22}), 1: g.n('ShaderNodeBsdfTranslucent', {0: (.55, .56, .6)})})))
    V, F = join(parts); st['web'] = mesh('web', V, F, th); V = np.asarray(V); P = np.array([s[0] for s in sites]); S = np.array([s[1] for s in sites]); r = np.random.default_rng(6)
    # hang the hero: its thread passes just above it
    ok = np.linalg.norm(P, axis=1) > 1.9 + 1.4 * S; P, S = P[ok], S[ok]; n = len(P); P[:, 2] -= S * .55
    # drop overlapping beads
    from scipy.spatial import cKDTree
    o = np.argsort(-S); P, S = P[o], S[o]; T = cKDTree(P); dead = np.zeros(n, bool)
    for i in range(n):
        if dead[i]: continue
        for j in T.query_ball_point(P[i], S[i] * 1.95):
            if j > i and np.linalg.norm(P[i] - P[j]) < (S[i] + S[j]) * .97: dead[j] = True
    P, S = P[~dead], S[~dead]; n = len(P); print('drops', n)
    sc3 = np.stack([S, S, S * 1.04], 1); st['drops'] = scatter('beads', P, np.tile([1., 0, 0, 0], (n, 1)), sc3, [proto], None, dict(pl=np.where(r.random(n) < np.where(S > .5, .95, np.where(S > .3, .45, .16)), r.choice([0, 1, 2, 3, 4, 5], n, p=[.22, .13, .17, .20, .10, .18]), r.integers(6, 8, n)).astype(float), br=np.minimum(9., .30 * r.pareto(1.25, n) + .10)))
    ends = []      # tie the hero's thread to the nearest strands on either side
    for sd in (-1, 1):
        q = V[(V[:, 0] * sd > 3.4) & (V[:, 0] * sd < 8.) & (np.abs(V[:, 1]) < 1.5)]; ends.append(q[np.argmin(np.abs(q[:, 2] - .985 - .0148 * q[:, 0]**2) + .12 * np.abs(np.abs(q[:, 0]) - 4.8))])
    t = np.linspace(0, 1, 40)[:, None]; side = [np.array([[0, 0, .985]]) * (1 - np.hstack([t, t, t**2])) + e * np.hstack([t, t, t**2]) for e in ends]; H = np.vstack([side[0][::-1], side[1][1:]]); v, f = tube(H, .024, 5); mesh('hthread', v, f, th)
    def wf(g):
        t = g.N.new('ShaderNodeTexEnvironment'); t.image = bpy.data.images.load(bg); m = g.n('ShaderNodeMapping', {'Rotation': (0, 0, math.radians(-66))}, out=None, vector_type='POINT'); g.L.new(g.tc('Generated'), m.inputs[0]); g.L.new(m.outputs[0], t.inputs[0]); b = g.N.new('ShaderNodeBackground'); b.name = 'BG'; g.L.new(t.outputs[0], b.inputs[0]); b.inputs[1].default_value = 1.7; g.L.new(b.outputs[0], g.N.new('ShaderNodeOutputWorld').inputs[0])
    world_nodes(sc, wf); st['sun'] = sun((-.25, .92, .42), 5.0, (1., .78, .5), .02); st['key'] = sun((-.52, -.55, .66), 2.4, (1., .93, .82), .10); st['cam'] = camera(sc, (.02, 5e4)); sc.cycles.max_bounces = 5; sc.cycles.transmission_bounces = 4; sc.cycles.blur_glossy = 0.2; return st

def ell():
    from plants import ell_mesh
    return ell_mesh((0, 0, 0), (1, 1, 1), 64, 96)

def night(f): return float(smooth(f / 24., 6.2, 9.3))
def frame(sc, st, f):
    e, t, up, lens, foc, fst = camera_at(f); st['cam'].data.dof.use_dof = False; look(st['cam'], e, t, up, lens, foc, fst); st['cam'].data.clip_start = .02
    fs = st['hero_files']; p = fs[min(f, len(fs) - 1)]; st['img'].filepath = p; st['img'].reload()
    hm, dm = st['mats']; hm.node_tree.nodes['K'].outputs[0].default_value = float(smooth(f / 24., .85, 2.3)); hm.node_tree.nodes['LENS'].outputs[0].default_value = float(smooth(f / 24., 1.45, 3.3)); n = night(f)
    for m in (hm, dm): m.node_tree.nodes['NIGHT'].outputs[0].default_value = n
    sc.world.node_tree.nodes['BG'].inputs[1].default_value = 1.7 * (1 - .992 * n); st['sun'].data.energy = 5.0 * (1 - .97 * n); st['key'].data.energy = 2.4 * (1 - .93 * n)
