"""The hot spring that is an eye. Eye frame: lake plane = XY, metres, +Y = upper lid."""
import numpy as np, math
from common_noise import fbm
RC = 620.0
def cap(x, y): return -(x * x + y * y) / (2 * RC)
def _s(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def margin(u, up):
    """open-eye rim, slightly almond"""
    c, s = -np.cos(np.pi * u), np.sin(np.pi * u)
    return np.stack([126 * c, (112 if up else -108) * s**.93], -1)
def midline(u):
    c, s = -np.cos(np.pi * u), np.sin(np.pi * u); return np.stack([126 * c, -46 * s**1.1 + 4 * np.sin(2 * np.pi * u)], -1)
def fold(u, up):
    c, s = -np.cos(np.pi * u), np.sin(np.pi * u); return np.stack([222 * c, (218 if up else -214) * s], -1)

def lid(u, s, up, close, detail=None):
    """(u along the rim, s from rim to orbit) -> eye-frame position. close: 0 open .. 1 shut"""
    u = np.asarray(u, float); s = np.asarray(s, float)
    m0, m1, f = margin(u, up), midline(u), fold(u, up)
    k = close if up else close
    m = m0 * (1 - k) + m1 * k
    if up is False: m = m0 * (1 - k) + (m1 + [0, -1.5]) * k
    e = s**(1.0 + .25 * close)                                     # skin is dragged from the rim side
    p = m + (f - m) * e[..., None]
    r = np.hypot(p[..., 0], p[..., 1])
    corner = _s(np.sin(np.pi * u), 0, .35)
    lip = (2.6 + 5.4 * close) * np.sin(np.clip(s / (.16 - .06 * close), 0, 1) * np.pi / 2)   # beach when open, fleshy rim when shut
    swell = (8 + 6 * close) * np.sin(np.pi * np.clip(s, 0, 1)**.8) * corner
    crease = -(5.5 * (1 - close) + 1.2) * np.exp(-((s - .56) / .05)**2) - (3.6 * (1 - close) + .8) * np.exp(-((s - .78) / .04)**2) - 2.5 * (1 - close) * np.exp(-((s - .36) / .035)**2)
    base = cap(p[..., 0], p[..., 1]) * (1 - _s(s, .45, 1)) - 1.6
    z = base + lip + swell + crease * corner + 7 * _s(s, .55, 1.)
    if detail is not None: z = z + detail * _s(np.sin(np.pi * u), 0, .16)
    return np.concatenate([p, z[..., None]], -1)

def lid_detail(u, s, up, seeds=None):
    """static skin relief in rest space, metres; returns relief, plate edge distance, id"""
    from turtle_geo import plates, poisson
    X = np.stack([u.ravel() * 560, s.ravel() * 118, np.zeros(u.size) + (0 if up else 900)], 1)
    rng = np.random.default_rng(5 + up)
    c = np.column_stack([rng.uniform(-20, 580, 9000), rng.uniform(-10, 128, 9000), np.full(9000, 0 if up else 900.)])
    keep = c[poisson(c, 1, 3, 11 + 17 * np.clip(c[:, 1] / 118, 0, 1))]
    w = np.stack([fbm(X / 24, 3, seed=1), fbm(X / 24 + 50, 3, seed=2), 0 * X[:, 0]], 1) * 4
    e, cid = plates(X + w, keep)
    n = fbm(X / 34, 6, seed=21); n2 = fbm(X / 6.5, 5, seed=22)
    fade = _s(s.ravel(), .05, .2)
    h = (3.4 * _s(e, 0, 3.2) - 2.0) * fade + n * 4.2 * fade + n2 * .9 * (.25 + .75 * fade)
    return h.reshape(u.shape), e.reshape(u.shape), ((cid * .61803) % 1).reshape(u.shape)

def lid_grid(nu, ns):
    u = np.linspace(0, 1, nu); s = np.linspace(0, 1, ns)**1.25; return np.meshgrid(u, s, indexing='ij')
def lid_uv_at(x, y, up=None):
    """invert the open-lid mapping: eye-frame xy -> (u, s, up) (approximate, by search)"""
    up = (y > 0) if up is None else up
    U, S = lid_grid(700, 260); P = lid(U, S, up, 0.0)
    i = np.argmin((P[..., 0] - x)**2 + (P[..., 1] - y)**2); return U.ravel()[i], S.ravel()[i], up

def blink(t):
    """lid closure over time (s) after blink start: heavy, slow, geological"""
    down = _s(t, 0, 1.25); hold = 1; upm = _s(t, 1.5, 3.1); return float(down * (1 - upm))
