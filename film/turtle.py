"""Blender side of the world-turtle: materials, animated flippers, forests."""
import numpy as np, math, bpy
from common import *
import turtle_geo as TG
from common_noise import fbm

# ------------------------------------------------------------------ animated flippers
def flipper(kind, side, phase, nu=150, nv=96):
    s = np.linspace(0, 1, nu)
    if kind == 'front':
        root = np.array([2650. + TG.SHX, 2150., -330.]); L = 5000.; A = .50; base = -.02; lag = 1.15
        chord = 1500 * (1 - smooth(s, .0, .16) * .10) * (1 - .78 * smooth(s, .22, 1.0)) * np.sqrt(np.clip(1 - ((s - .80) / .205).clip(0, 1)**2.2, 0, 1)) + 2
        thick = 560 * (1 - .84 * smooth(s, 0, .8)); sweep = -.35 + 1.45 * smooth(s, .05, .95)
        phi = base + A * np.sin(phase - lag * s) * (.45 + .75 * s); pitch = -.35 * np.cos(phase - lag * s) * s + .10
    else:
        root = np.array([-2700. + TG.SHX, 1500., -330.]); L = 2300.; A = .16; base = -.10; lag = .8
        chord = 850 * (1 + .45 * np.sin(np.pi * smooth(s, .15, 1.0))) * np.sqrt(np.clip(1 - ((s - .66) / .345).clip(0, 1)**2.4, 0, 1)) + 2
        thick = 380 * (1 - .82 * smooth(s, 0, .85)); sweep = 1.02 + .25 * s
        phi = base + A * np.sin(phase * 1.0 + 1.3 - lag * s) * (.4 + .8 * s); pitch = .15 * np.sin(phase + 1.8) * s
    d = np.stack([-np.sin(sweep) * np.cos(phi), np.cos(sweep) * np.cos(phi), np.sin(phi)], 1)
    P = root + np.concatenate([[np.zeros(3)], np.cumsum((d[1:] + d[:-1]) / 2, 0)]) * L / (nu - 1)
    c0 = np.stack([np.cos(sweep), np.sin(sweep), 0 * s], 1)               # chordwise, toward leading edge
    n0 = np.cross(c0, d); n0 *= np.sign(n0[:, 2:3]) ; n0 /= np.linalg.norm(n0, axis=1, keepdims=True)
    c = c0 * np.cos(pitch)[:, None] + n0 * np.sin(pitch)[:, None]; n = n0 * np.cos(pitch)[:, None] - c0 * np.sin(pitch)[:, None]
    a = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    u = np.cos(a); lead = .5 * (1 + u)                                   # 0 trailing .. 1 leading
    prof = np.sin(a) * (.28 + .95 * lead**.8 - .35 * lead**4) ; 
    off = (u * .5 + .02)
    V = P[:, None] + (chord[:, None] * off[None])[..., None] * c[:, None] + (thick[:, None] * .5 * prof[None])[..., None] * n[:, None]
    rest = np.stack([np.broadcast_to(s[:, None] * L, (nu, nv)), chord[:, None] * off[None], np.broadcast_to(np.sign(np.sin(a))[None] * 200., (nu, nv))], -1).reshape(-1, 3)
    V = V.reshape(-1, 3); N = np.broadcast_to(n[:, None] * np.sign(np.sin(a))[None, :, None], (nu, nv, 3)).reshape(-1, 3)
    if side < 0: V = V * [1, -1, 1]; N = N * [1, -1, 1]
    F = grid_faces(nu, nv, wrap_v=True)
    if side < 0: F = F[:, ::-1]
    return V, F, rest, N, chord, s

_fcache = {}
def flipper_detail(kind, side, nu, nv):
    """Static plate pattern in rest space (scutes shrink toward trailing edge)."""
    k = (kind, side, nu, nv)
    if k not in _fcache:
        V, F, rest, N, ch, s = flipper(kind, 1, 0, nu, nv)
        rng = np.random.default_rng(3 if kind == 'front' else 4)
        lead = np.repeat(ch, nv); c = rest[:, 1] / (lead + 1)
        size = 330 * (1 - .62 * smooth(-c, -.35, .35)) * (1 - .45 * smooth(rest[:, 0], 0, rest[:, 0].max()))
        cand = rng.choice(len(V), min(len(V), 30000), False); keep = cand[TG.poisson(rest[cand] * [.8, 1, 5], 1, 5, size[cand])]
        e, cid = TG.plates(rest * [.8, 1, 5], rest[keep] * [.8, 1, 5])
        n1 = fbm(rest / 420, 5, seed=12) * 20
        fade = smooth(lead, 60, 500)
        h = smooth(e / np.maximum(size * .10, 14)); disp = (-14 + 30 * h + n1) * fade
        _fcache[k] = (e / np.maximum(size * .10, 14), (cid * .61803) % 1, disp)
    return _fcache[k]

def flipper_mesh(kind, side, phase, nu=300, nv=220):
    V, F, rest, N, ch, s = flipper(kind, side, phase, nu, nv)
    e, cid, disp = flipper_detail(kind, side, nu, nv)
    return V + N * disp[:, None], F, dict(edge=e * 16, cid=cid, up=N[:, 2])

# ------------------------------------------------------------------ materials
def skin_nodes(g, m0=.18, m1=.62):
    e = g.attr('edge'); cid = g.attr('cid'); P = g.tc('Object')
    n1 = g.noise(P, .0055, 8, .6); n2 = g.noise(P, .045, 6, .62); n3 = g.noise(P, .0016, 5, .5)
    plate = g.ramp(cid, [(0, (.040, .042, .026)), (.35, (.085, .062, .032)), (.7, (.050, .060, .036)), (1, (.13, .088, .042))])
    plate = g.mix(g.map(n2, .3, .72), plate, g.mix(.5, plate, (.17, .13, .075)))
    seam = g.mix(n2, (.42, .35, .22), (.62, .55, .38))
    k = g.map(g.m('ADD', e, g.m('MULTIPLY', g.m('SUBTRACT', n2, .5), 16)), 3, 13, 1, 0, True)
    skin = g.mix(k, plate, seam)
    nz = g.n('ShaderNodeSeparateXYZ', {0: g.geo('Normal')}, out=2)
    m = g.m('ADD', nz, g.m('MULTIPLY', g.m('SUBTRACT', n1, .5), 1.5))
    moss = g.map(m, m0, m1, 0, 1, True)
    mc = g.ramp(g.noise(P, .02, 8, .7), [(.25, (.016, .034, .007)), (.5, (.040, .070, .012)), (.75, (.085, .105, .022))])
    return skin, moss, mc, n1, n2, n3, P, k

def mat_skin():
    def f(g):
        skin, moss, mc, n1, n2, n3, P, k = skin_nodes(g, .92, 1.28)
        col = g.mix(moss, skin, mc)
        h = g.m('ADD', g.m('MULTIPLY', g.noise(P, .03, 9, .68), 14), g.m('MULTIPLY', g.voronoi(P, .06, 'DISTANCE_TO_EDGE'), g.map(moss, 0, 1, 7, 0)))
        g.out(g.bsdf(Base_Color=col, Roughness=g.map(moss, 0, 1, .48, .95), Specular_IOR_Level=.4, Normal=g.bump(h, .9, 1.0)))
    return material('skin', f)

def mat_head():
    def f(g):
        skin, moss, mc, n1, n2, n3, P, k = skin_nodes(g, .40, .85)
        beak = g.attr('beak')
        st = g.noise(g.vm('MULTIPLY', P, (.004, .02, .02)), 1.0, 7, .6)
        horn = g.ramp(st, [(.25, (.085, .058, .026)), (.5, (.23, .165, .075)), (.72, (.36, .28, .14))])
        col = g.mix(g.map(beak, .1, .8, 0, 1, True), skin, horn)
        moss = g.m('MULTIPLY', moss, g.map(beak, .2, .9, 1, .15))
        col = g.mix(moss, col, mc)
        h = g.m('ADD', g.m('MULTIPLY', g.noise(P, .03, 9, .68), 14), g.m('MULTIPLY', g.voronoi(P, .055, 'DISTANCE_TO_EDGE'), g.map(moss, 0, 1, 8, 0)))
        g.out(g.bsdf(Base_Color=col, Roughness=g.map(moss, 0, 1, .45, .95), Specular_IOR_Level=.4, Normal=g.bump(h, .9, 1.0)))
    return material('head', f)

def mat_land():
    def f(g):
        P = g.tc('Object'); e = g.attr('edge'); rho = g.attr('rho')
        s = g.n('ShaderNodeSeparateXYZ', {0: g.geo('Normal')}, out=2); z = g.n('ShaderNodeSeparateXYZ', {0: P}, out=2)
        n1 = g.noise(P, .004, 9, .62); n2 = g.noise(P, .03, 8, .65)
        rock = g.ramp(g.noise(g.vm('MULTIPLY', P, (1, 1, 3.5)), .006, 9, .66), [(.28, (.040, .036, .032)), (.5, (.105, .095, .085)), (.72, (.21, .19, .17))])
        grass = g.ramp(g.noise(P, .009, 9, .68), [(.28, (.016, .036, .008)), (.5, (.040, .068, .013)), (.72, (.115, .120, .032))])
        steep = g.map(g.m('ADD', s, g.m('MULTIPLY', g.m('SUBTRACT', n2, .5), .55)), .55, .74, 1, 0, True)
        col = g.mix(steep, grass, rock)
        sn = g.map(g.m('ADD', z, g.m('ADD', g.m('MULTIPLY', g.m('SUBTRACT', n1, .5), 900), g.m('MULTIPLY', s, 500))), 1950, 2300, 0, 1, True)
        sn = g.m('MULTIPLY', sn, g.map(s, .45, .68, 0, 1, True))
        col = g.mix(sn, col, (.82, .86, .92))
        wat = g.map(g.attr('river'), .10, .22, 0, 1, True)
        land = g.bsdf(Base_Color=col, Roughness=.9, Specular_IOR_Level=.25, Normal=g.bump(g.noise(P, .02, 10, .68), 1.0, 22))
        water = g.bsdf(Base_Color=(.010, .055, .065), Roughness=.08, Specular_IOR_Level=.6, Normal=g.bump(g.noise(P, .03, 4), .12, 3))
        g.out(g.n('ShaderNodeMixShader', {0: wat, 1: land, 2: water}))
    return material('land', f)

def mat_under():
    def f(g):
        P = g.tc('Object'); n = g.noise(P, .002, 8, .6); v = g.voronoi(P, .0011, 'DISTANCE_TO_EDGE')
        col = g.ramp(n, [(.25, (.10, .075, .04)), (.5, (.30, .235, .13)), (.75, (.50, .42, .27))]); col = g.mix(g.map(v, 0, .05, 1, 0), col, (.05, .038, .02))
        z = g.n('ShaderNodeSeparateXYZ', {0: P}, out=2)
        col = g.mix(g.map(g.m('ADD', z, g.m('MULTIPLY', n, 250)), -190, 10, 0, 1, True), col, (.045, .050, .022))
        g.out(g.bsdf(Base_Color=col, Roughness=.6, Normal=g.bump(g.noise(P, .012, 9, .65), .8, 26)))
    return material('under', f)

class Turtle:
    def __init__(s, npz, flippers=True, shell=True, head=True, nu=300, nv=220):
        d = np.load(npz); s.d = d; s.root = link(bpy.data.objects.new('turtle', None)); s.nu, s.nv = nu, nv
        sk = mat_skin()
        if head:
            s.head = mesh('head', d['h_V'], d['h_F'], mat_head(), attrs=dict(edge=d['h_edge'], cid=d['h_cid'], beak=d['h_beak'])); s.head.parent = s.root
        if shell:
            s.shell = mesh('shell', d['s_V'], d['s_F'], mat_land(), attrs=dict(edge=d['s_edge'], rho=d['s_rho'], river=d['s_river'])); s.shell.parent = s.root
            s.under = mesh('under', d['u_V'], d['u_F'], mat_under()); s.under.parent = s.root
        s.fl = {}
        if flippers:
            for k in ('front', 'rear'):
                for sd in (1, -1):
                    V, F, A = flipper_mesh(k, sd, 0, nu, nv); o = mesh('fl', V, F, sk, attrs=A); o.parent = s.root; s.fl[(k, sd)] = o
    def pose(s, phase):
        for (k, sd), o in s.fl.items():
            V, F, A = flipper_mesh(k, sd, phase, s.nu, s.nv)
            o.data.vertices.foreach_set('co', V.astype(np.float32).ravel()); o.data.update(); o.update_tag()
