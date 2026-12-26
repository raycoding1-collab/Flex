"""Shot A: a landscape of blue shingles -> one wing -> the butterfly -> its flower. Units: millimetres, flower frame."""
from common import *
import plants as PL, butterfly as BF, world as WD, spring as SP, os
from scipy.interpolate import PchipInterpolator
NA = 264; U = 1000.
NPRE = 72; PRE0 = 900                        # frames 900..971 are the 3 s before frame 0: the loop closing
LIFT = .0                                     # height of the actual scale surface above the membrane
_tg = np.linspace(-3, 13, 1601); _dr = np.cumsum(smooth(_tg, -1.1, 1.2) * (1 - smooth(_tg, 1.5, 5.0))) * .01
HAND = 24                                    # frames shared with shot B for the dissolve
def real_f(f): return f - PRE0 - NPRE if f >= PRE0 else f
def wing_f(f): return real_f(f) - NA                 # continuous time with shot B (negative = before)

def setup(sc, fr, preview):
    """flower + butterfly at 1000x, lit by a panorama rendered from the meadow itself"""
    root = link(bpy.data.objects.new('hero', None)); mats = PL.flower_mats()
    for o in PL.echinacea(mats, 0, True)[0]: link(o); o.parent = root; o.scale = (U,) * 3
    bf = BF.Butterfly(1.0, 60000, 2, 6); bf.root.parent = root; WD.place_butterfly(bf.root, 1.)
    drops(bf)
    cam = camera(sc, (.02, 2e5)); sc.cycles.max_bounces = 6; sc.cycles.transparent_max_bounces = 10
    pano = os.environ.get('PANO')
    def f(g):
        im = bpy.data.images.load(pano); im.colorspace_settings.name = 'Non-Color' if False else im.colorspace_settings.name
        t = g.N.new('ShaderNodeTexEnvironment'); t.image = im; g.L.new(g.tc('Generated'), t.inputs[0]); g.L.new(g.n('ShaderNodeBackground', {0: t.outputs[0], 1: 1.0}), g.N.new('ShaderNodeOutputWorld').inputs[0])
    if pano: world_nodes(sc, f)
    else: SP.sky_nodes(sc, (0, 0, 1.), SP.SUN_E, .85)
    sun(SP.SUN_E, 4.8, SP.SUN_COL, .012)
    global LIFT
    bf.pose(WD.wing_angle(wing_f(0))); dg = bpy.context.evaluated_depsgraph_get(); dg.update(); P, M = wing_point(SPOT, 0, 0, SIDE); n = M[:, 2]
    ok, loc, *_ = sc.ray_cast(dg, Vector(P + n * .6), Vector(-n)); LIFT = float((np.array(loc) - P) @ n) if ok else .03; print('scale surface at', LIFT, ok)
    return dict(bf=bf, cam=cam)

def wing_point(p2, f, which=0, side=1, lift=0.):
    """flower-frame position + axes of a point on the animated wing"""
    a = WD.wing_angle(wing_f(f)) - .06 * which; z = float(BF.surf(np.array([p2], float), which)[0]) + .03 + lift
    P = np.array([p2[0] * side, p2[1], z]); piv = Matrix.Translation((0, 0, 1.4 - .35 * which)) @ Euler((0, -side * a, side * (.05 if which == 0 else 0))).to_matrix().to_4x4()
    o = bpy.data.objects.new('tmp', None); WD.place_butterfly(o, 1.); M = Matrix.Translation(o.location) @ o.rotation_euler.to_matrix().to_4x4() @ piv; bpy.data.objects.remove(o)
    M = np.array(M); return M[:3, :3] @ P + M[:3, 3], M[:3, :3]
from mathutils import Euler

SPOT = np.array([33., 14.])                  # where on the forewing the film begins
SIDE = 1
def camera_at(f):
    f = real_f(f); t = f / 24.; K = np.array([-3., -1.6, 0., 2.6, 4.6, 6.6, 8.6, 11., 12.])
    ld = PchipInterpolator(K, np.log([.022, .11, 1.05, 1.9, 7.5, 34., 110., 235., 300.]))(t); d = math.exp(ld)
    e, tg, up, lens, foc, fst = WD.camera_at(0); T0 = WD.flower_base() + [0, 0, WD.FLOWER_H]           # hand-over pose
    v1 = (e - tg) / np.linalg.norm(e - tg); tg1 = (tg - T0) * U
    P, M = wing_point(SPOT + np.array([.55, .22]) * float(np.interp(t, _tg, _dr)), f, 0, SIDE, LIFT); n = M[:, 2]; out = M @ (np.array([.93 * SIDE, .36, 0])); lat = np.cross(n, out)
    # glide low over the scales, looking along the rows toward the light, then rise off the wing
    v0 = -out * .80 + lat * .38 + n * (.52 + .5 * float(smooth(t, 1.0, 4.4))); v0 /= np.linalg.norm(v0); q = float(smooth(t, -1.7, 1.3)); v0 = v0 * q + (n * .93 - out * .30 + lat * .10) * (1 - q); v0 /= np.linalg.norm(v0)
    vm = v1 * .55 + n * .75; vm /= np.linalg.norm(vm)
    a = float(smooth(t, 2.4, 5.4)); b = float(smooth(t, 5.2, 9.6)); v = v0 * (1 - a) + vm * a; v = v * (1 - b) + v1 * b; v /= np.linalg.norm(v)
    c = float(smooth(ld, math.log(9.), math.log(190.))); tgt = P * (1 - c) + tg1 * c
    u = (n * (1 - a) + np.array([0, 0, 1.]) * a); L = float(np.interp(t, [0, 4, 8, 11], [42, 45, 50, 50])); fs = float(np.exp(np.interp(t, [0, 2.6, 4.6, 6.6, 8.6, 11.], np.log([.20, .13, .048, .016, .0068, .0045]))))
    if t < 0: fs = .20 * 1.05 / d
    if f >= NA:      # overlap frames follow shot B exactly
        e, tg, up, lens, foc, fst = WD.camera_at(f - NA); return (e - T0) * U, (tg - T0) * U, up, lens, foc * U, (fst / U if fst else None)
    return tgt + v * d, tgt, u, L, d, fs

def drops(bf):
    """dew: a few beads of water resting on the scales"""
    m = material('dew', lambda g: g.out(g.n('ShaderNodeMixShader', {0: g.m('MULTIPLY', g.n('ShaderNodeLightPath', out='Is Shadow Ray'), .80), 1: g.n('ShaderNodeBsdfGlass', {'Color': (1, 1, 1), 'Roughness': 0.022, 'IOR': 1.333}), 2: g.n('ShaderNodeBsdfTransparent')})))
    rng = np.random.default_rng(4); V, F = PL.ell_mesh((0, 0, 0), (1, 1, .86), 40, 56); P = [((34.6, 14.9), .30), ((31.9, 14.35), .16), ((36.3, 14.2), .21), ((33.6, 15.6), .11), ((38.0, 16.6), .42), ((30.2, 12.0), .34), ((35.2, 16.3), .13)]
    for _ in range(46): P.append(((rng.uniform(16, 50), rng.uniform(4, 26)), rng.uniform(.12, .5)))
    ok = BF.contains(np.array([p[0] for p in P]), BF.FORE) & (BF.dist_poly(np.array([p[0] for p in P]), BF.FORE) > 1.0)
    for (x, y), r in [p for p, k in zip(P, ok) if k]:
        z = float(BF.surf(np.array([[x, y]]), 0)[0]); o = mesh('dew', V * r + [x * SIDE, y, z + .05 + r * .80], F, m); o.parent = bf.piv[(SIDE, 0)]

def frame(sc, st, f):
    st['bf'].pose(WD.wing_angle(wing_f(f))); e, t, up, lens, foc, fst = camera_at(f); cam = st['cam']; look(cam, e, t, up, lens, foc, fst); cam.data.clip_start = foc * .03
    if fst is None: cam.data.dof.use_dof = False

def subject_motion(f0, f):
    """Rigid motion of the wing between f0 and f (4x4) and how much the wing, rather than the world, fills the frame."""
    def X(g): P, M = wing_point(SPOT, g, 0, SIDE, LIFT); A = np.eye(4); A[:3, :3], A[:3, 3] = M, P; return A
    t = f0 / 24.; return X(f0) @ np.linalg.inv(X(f)), (0. if f0 >= 900 or f0 < 0 else float(smooth(t, 7.4, 9.0)))
