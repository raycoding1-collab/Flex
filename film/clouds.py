"""Volumetric cloud ocean: a small numba ray-marcher with precomputed sun visibility.
World frame T (metres, z up)."""
import numpy as np, math
from numba import njit, prange
import scipy.fft as sf
from common_noise import vnoise

ZB, ZT = -5200., 1900.          # cloud slab
TILE, DTILE, CTILE = 11000., 1500., 90000.

def _worley(n, cells, seed):
    rng = np.random.default_rng(seed); from scipy.spatial import cKDTree
    c = np.stack(np.meshgrid(*[np.arange(cells)] * 3, indexing='ij'), -1).reshape(-1, 3) + rng.random((cells**3, 3)); c /= cells
    g = (np.arange(n) + .5) / n; P = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    d, _ = cKDTree(c, boxsize=1.0).query(P, workers=4); return (1 - np.clip(d * cells / 1.1, 0, 1)).reshape(n, n, n).astype(np.float32)

def _tperlin(n, beta, lo, hi, seed):
    """tileable band-limited gaussian noise via FFT"""
    rng = np.random.default_rng(seed); f = sf.rfftn(rng.standard_normal((n, n, n), np.float32), workers=4); k = sf.fftfreq(n, 1 / n); kz = sf.rfftfreq(n, 1 / n)
    K = np.sqrt(k[:, None, None]**2 + k[None, :, None]**2 + kz[None, None]**2); A = np.where((K >= lo) & (K <= hi), np.maximum(K, .5)**(-beta / 2), 0); x = sf.irfftn(f * A, workers=4); return (x / x.std()).astype(np.float32)

def make_noise():
    n = 128
    p = _tperlin(n, 3.4, 1, 40, 1); w = _worley(n, 5, 2) * .60 + _worley(n, 11, 3) * .27 + _worley(n, 23, 4) * .13
    w = (w - w.min()) / (w.max() - w.min()); p = np.clip(p * .22 + .5, 0, 1)
    base = np.clip(w * .72 + p * .38 - .05, 0, 1)
    m = 64; det = _worley(m, 4, 5) * .55 + _worley(m, 9, 6) * .30 + _worley(m, 18, 7) * .15; det = (det - det.min()) / (det.max() - det.min())
    # coverage/height map: puffy sea with occasional towers
    N = 512; rng = np.random.default_rng(8); f = sf.rfft2(rng.standard_normal((N, N))); k = sf.fftfreq(N, 1 / N); kr = sf.rfftfreq(N, 1 / N); K = np.sqrt(k[:, None]**2 + kr[None]**2)
    a = sf.irfft2(f * np.where((K >= 2) & (K < 60), np.maximum(K, 1)**-1.35, 0)); a /= a.std()
    f2 = sf.rfft2(np.random.default_rng(12).standard_normal((N, N))); b = sf.irfft2(f2 * np.where((K >= 3) & (K < 34), np.maximum(K, 1)**-1.0, 0)); b /= b.std()
    return base.astype(np.float32), det.astype(np.float32), a.astype(np.float32), b.astype(np.float32)

@njit(fastmath=True, inline='always')
def tri(v, x, y, z):
    n = v.shape[0]; x = x * n; y = y * n; z = z * n
    i = math.floor(x); j = math.floor(y); k = math.floor(z); fx = x - i; fy = y - j; fz = z - k; m = n - 1
    i0 = int(i) & m; j0 = int(j) & m; k0 = int(k) & m; i1 = (i0 + 1) & m; j1 = (j0 + 1) & m; k1 = (k0 + 1) & m
    a = v[i0, j0, k0] * (1 - fz) + v[i0, j0, k1] * fz; b = v[i0, j1, k0] * (1 - fz) + v[i0, j1, k1] * fz
    c = v[i1, j0, k0] * (1 - fz) + v[i1, j0, k1] * fz; d = v[i1, j1, k0] * (1 - fz) + v[i1, j1, k1] * fz
    return (a * (1 - fy) + b * fy) * (1 - fx) + (c * (1 - fy) + d * fy) * fx
@njit(fastmath=True, inline='always')
def bil(v, x, y):
    n = v.shape[0]; x = x * n; y = y * n; i = math.floor(x); j = math.floor(y); fx = x - i; fy = y - j; m = n - 1
    i0 = int(i) & m; j0 = int(j) & m; i1 = (i0 + 1) & m; j1 = (j0 + 1) & m
    return (v[i0, j0] * (1 - fy) + v[i0, j1] * fy) * (1 - fx) + (v[i1, j0] * (1 - fy) + v[i1, j1] * fy) * fx

@njit(fastmath=True, inline='always')
def dens(x, y, z, base, det, cov, tow, fine):
    if z < ZB or z > ZT: return 0.
    c = bil(cov, x / CTILE, y / CTILE); t = bil(tow, x / CTILE + .37, y / CTILE + .11)
    # keep a clearing around the animal
    r = math.sqrt((x - 800.)**2 + y * y); near = 1. - min(1., max(0., (r - 6500.) / 11000.))
    tw = max(0., t - .15); top = -2850. + 420. * c + 2500. * tw / (1. + .45 * tw) * (1 - near) - 450. * near
    h = (z - ZB) / (top - ZB)
    if h > 1.0: return 0.
    b = tri(base, x / TILE, y / TILE, z / TILE * 1.15)
    prof = 1. - max(0., (h - .50) / .50)**1.6
    b2 = tri(base, x / (TILE * .41) + .2, y / (TILE * .41) + .6, z / (TILE * .41) + .1)
    d = b * 1.05 + b2 * .62 - (1. - prof) * 1.25 - .42 + .08 * c
    if d <= 0.: return 0.
    if fine:
        e = tri(det, x / DTILE, y / DTILE, z / DTILE); e2 = tri(det, x / (DTILE * .27) + .3, y / (DTILE * .27), z / (DTILE * .27))
        d -= (.27 * (1 - e) + .11 * (1 - e2)) * (1. - min(1., d * 1.15))
        if d <= 0.: return 0.
    return min(1., d * 2.6)

SIG = 0.0085
LX, LN, LZ = 72000., 640, 96
@njit(parallel=True, fastmath=True)
def light_volume(sun, base, det, cov, tow):
    """optical depth toward the sun on a coarse grid centred on the turtle"""
    out = np.empty((LN, LN, LZ), np.float32)
    for i in prange(LN):
        for j in range(LN):
            for k in range(LZ):
                x = (i / LN - .5) * LX; y = (j / LN - .5) * LX; z = ZB + (ZT - ZB) * k / (LZ - 1); tau = 0.; s = 45.
                for q in range(17):
                    dl = 60. * 1.22**q; px = x + sun[0] * (s + dl / 2); py = y + sun[1] * (s + dl / 2); pz = z + sun[2] * (s + dl / 2)
                    if pz > ZT: break
                    tau += dens(px, py, pz, base, det, cov, tow, q < 6) * dl; s += dl
                out[i, j, k] = tau * SIG
    return out
@njit(fastmath=True, inline='always')
def lsample(v, x, y, z):
    fx = (x / LX + .5) * LN; fy = (y / LX + .5) * LN; fz = (z - ZB) / (ZT - ZB) * (LZ - 1)
    fx = min(LN - 1.001, max(0., fx)); fy = min(LN - 1.001, max(0., fy)); fz = min(LZ - 1.001, max(0., fz)); i = int(fx); j = int(fy); k = int(fz); fx -= i; fy -= j; fz -= k
    return ((v[i, j, k] * (1 - fz) + v[i, j, k + 1] * fz) * (1 - fy) + (v[i, j + 1, k] * (1 - fz) + v[i, j + 1, k + 1] * fz) * fy) * (1 - fx) + ((v[i + 1, j, k] * (1 - fz) + v[i + 1, j, k + 1] * fz) * (1 - fy) + (v[i + 1, j + 1, k] * (1 - fz) + v[i + 1, j + 1, k + 1] * fz) * fy) * fx

@njit(fastmath=True, inline='always')
def sky(dx, dy, dz, sun):
    """matches sky_nodes(): warm horizon to deep blue + sun glow"""
    h = dz; s = max(0., dx * sun[0] + dy * sun[1] + dz * sun[2])
    a = (h + 1) / 2
    P = (0., .44, .503, .530, .575, .66, 1.); R = (.40, .60, .98, .66, .27, .085, .020); G = (.40, .52, .66, .53, .37, .21, .070); B = (.46, .50, .40, .46, .54, .47, .26)
    k = 0
    while k < 5 and a > P[k + 1]: k += 1
    f = min(1., max(0., (a - P[k]) / (P[k + 1] - P[k]))); f = f * f * (3 - 2 * f)
    g1 = s**9; g2 = s**90; g3 = s**2200
    return (R[k] * (1 - f) + R[k + 1] * f + .55 * g1 + 2.2 * g2 + 60 * g3, G[k] * (1 - f) + G[k + 1] * f + .34 * g1 + 1.5 * g2 + 45 * g3, B[k] * (1 - f) + B[k + 1] * f + .16 * g1 + .8 * g2 + 28 * g3)

@njit(fastmath=True, inline='always')
def hg(c, g): return (1 - g * g) / (12.566 * (1 + g * g - 2 * g * c)**1.5)

@njit(fastmath=True, inline='always')
def turtle_shadow(x, y, z, sun):
    """soft shadow of shell + head + flippers (ellipsoids) onto the clouds"""
    s = 1.
    E = ((-300., 0., 400., 4100., 3200., 1200.), (5300., 0., 0., 1400., 560., 520.), (1500., 4800., -400., 1500., 2700., 300.), (1500., -4800., -400., 1500., 2700., 300.))
    for (cx, cy, cz, a, b, c) in E:
        px = (x - cx) / a; py = (y - cy) / b; pz = (z - cz) / c; dx = sun[0] / a; dy = sun[1] / b; dz = sun[2] / c
        dd = dx * dx + dy * dy + dz * dz; t = -(px * dx + py * dy + pz * dz) / dd
        if t < 0: continue
        q = (px + dx * t)**2 + (py + dy * t)**2 + (pz + dz * t)**2; s *= min(1., max(.10, (math.sqrt(q) - .75) / .5))
    return s

@njit(parallel=True, fastmath=True)
def march(W, H, cam, tanx, sun, sunc, depth, alpha, lv, base, det, cov, tow, seed, tmax, haze, mist, off):
    """returns front RGB, front transmittance, behind RGB (incl. sky)"""
    F = np.zeros((H, W, 3), np.float32); T0 = np.ones((H, W), np.float32); B = np.zeros((H, W, 3), np.float32)
    ex, ey, ez = cam[0, 3], cam[1, 3], cam[2, 3]; asp = H / W
    for j in prange(H):
        for i in range(W):
            u = (2 * (i + .5) / W - 1) * tanx; v = -(2 * (j + .5) / H - 1) * tanx * asp
            dx = cam[0, 0] * u + cam[0, 1] * v - cam[0, 2]; dy = cam[1, 0] * u + cam[1, 1] * v - cam[1, 2]; dz = cam[2, 0] * u + cam[2, 1] * v - cam[2, 2]
            ln = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= ln; dy /= ln; dz /= ln
            zd = depth[j, i] * ln if alpha[j, i] > 0.004 else 1e12
            # slab
            if abs(dz) < 1e-5: dz = 1e-5
            t1 = (ZT - ez) / dz; t2 = (ZB - ez) / dz; ta = max(0., min(t1, t2)); tb = min(tmax, max(t1, t2))
            mu = dx * sun[0] + dy * sun[1] + dz * sun[2]
            ph0 = .72 * hg(mu, .62) + .28 * hg(mu, -.22); ph1 = .72 * hg(mu, .34) + .28 * hg(mu, -.12); ph2 = .0796
            sk = sky(dx, dy, dz, sun); hz = sky(dx, dy, max(dz * .35, .004), sun); hz = (min(hz[0], 1.6) * .62 + .20, min(hz[1], 1.4) * .62 + .225, min(hz[2], 1.2) * .62 + .30)
            if dz > .045:      # high, thin ice cloud catching the low sun
                tq = (15000. - ez) / dz; qx = ex + off * .6 + dx * tq; qy = ey + dy * tq; wq = tri(base, qx / 210000. + .3, qy / 210000., .37) - .5
                n1 = tri(base, qx / 66000. + wq * .5, qy / 19000. + wq * 1.2, .21) * .55 + tri(base, qx / 23000. + wq, qy / 5200. + wq * 2., .63) * .30 + tri(det, qx / 9000., qy / 1500. + wq * 3., .4) * .15
                ci = min(1., max(0., (n1 - .47) / .30)); ci = ci * ci * (3 - 2 * ci) * min(1., max(0., (dz - .045) / .16)) * .66; gl = max(0., mu)**6
                sk = (sk[0] * (1 - ci) + ci * (.98 + .8 * gl), sk[1] * (1 - ci) + ci * (.80 + .5 * gl), sk[2] * (1 - ci) + ci * (.70 + .3 * gl))
            r = g = b = 0.; T = 1.; done = False; ld = 0.; t = ta; emp = 0
            rnd = ((52.9829189 * ((0.06711056 * i + 0.00583715 * j) % 1.)) + seed * 0.61803398875) % 1.
            fr = fg = fb = 0.; Tf = 1.
            if tb > ta:
                first = True
                while t < tb and T > .012:
                    st = max(22., t * .0036); 
                    if first: t += rnd * st; first = False
                    if not done and t > zd: fr, fg, fb, Tf = r, g, b, T; done = True; r = g = b = 0.; T = 1.
                    x = ex + dx * t + off; y = ey + dy * t; z = ez + dz * t
                    d = dens(x, y, z, base, det, cov, tow, t < 52000.)
                    if d > 0 and emp == 1: t -= st * 1.35; emp = 2; continue
                    if d > 0:
                        st *= .55
                        d *= min(1., .25 + (z - ZB) / 2600.) 
                        tau = lsample(lv, x, y, z) * turtle_dummy(1.); sh = turtle_shadow(x - off, y, z, sun)
                        hh = min(1., max(0., (z - ZB) / (-1500. - ZB)))
                        # three scattering octaves
                        Ls = (ph0 * math.exp(-tau) + .55 * ph1 * math.exp(-tau * .32) + .42 * ph2 * math.exp(-tau * .085)) * sh * 7.0
                        pw = 1. - .55 * math.exp(-d * 5.)
                        am = (.022 + .185 * hh**1.7) * (.55 + .45 * sh)
                        cr = sunc[0] * Ls * pw + am * .34; cg = sunc[1] * Ls * pw + am * .66; cb = sunc[2] * Ls * pw + am * 1.50
                        # aerial perspective per sample
                        ah = 1. - math.exp(-t * haze); cr += (hz[0] - cr) * ah; cg += (hz[1] - cg) * ah; cb += (hz[2] - cb) * ah
                        a = 1. - math.exp(-d * SIG * st); r += T * a * cr; g += T * a * cg; b += T * a * cb; T *= 1. - a
                        t += st
                    else:
                        t += st * (1.7 if emp != 2 else .4); emp = 1 if emp != 2 else 3
            if not done and zd < 1e11: fr, fg, fb, Tf = r, g, b, T; r = g = b = 0.; T = 1.
            elif zd > 1e11: fr = fg = fb = 0.; Tf = 1.
            ah = 1. - math.exp(-min(tb if dz < 0 else 1.2e5, 1.2e5) * haze) if dz < .02 else 0.
            F[j, i, 0] = fr; F[j, i, 1] = fg; F[j, i, 2] = fb; T0[j, i] = Tf
            B[j, i, 0] = r + T * sk[0]; B[j, i, 1] = g + T * sk[1]; B[j, i, 2] = b + T * sk[2]
    return F, T0, B

@njit(inline='always')
def turtle_dummy(x): return x

@njit(parallel=True, fastmath=True)
def wisps(rgb, W, H, cam, tanx, depth, sun, base, det, time, falls, lake, lakeR, lakeS, litc, ambc):
    """in place: volumetric waterfalls (analytic plumes) and steam over the lake"""
    ex, ey, ez = cam[0, 3], cam[1, 3], cam[2, 3]; asp = H / W
    # camera in lake frame
    lx = (ex - lake[0]) * lakeR[0, 0] + (ey - lake[1]) * lakeR[1, 0] + (ez - lake[2]) * lakeR[2, 0]; ly = (ex - lake[0]) * lakeR[0, 1] + (ey - lake[1]) * lakeR[1, 1] + (ez - lake[2]) * lakeR[2, 1]; lz = (ex - lake[0]) * lakeR[0, 2] + (ey - lake[1]) * lakeR[1, 2] + (ez - lake[2]) * lakeR[2, 2]
    for j in prange(H):
        for i in range(W):
            u = (2 * (i + .5) / W - 1) * tanx; v = -(2 * (j + .5) / H - 1) * tanx * asp
            dx = cam[0, 0] * u + cam[0, 1] * v - cam[0, 2]; dy = cam[1, 0] * u + cam[1, 1] * v - cam[1, 2]; dz = cam[2, 0] * u + cam[2, 1] * v - cam[2, 2]
            ln = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= ln; dy /= ln; dz /= ln; zd = depth[j, i] * ln
            if lakeS > 0:
                ax = dx * lakeR[0, 0] + dy * lakeR[1, 0] + dz * lakeR[2, 0]; ay = dx * lakeR[0, 1] + dy * lakeR[1, 1] + dz * lakeR[2, 1]; az = dx * lakeR[0, 2] + dy * lakeR[1, 2] + dz * lakeR[2, 2]
                HT = 62.; 
                if abs(az) < 1e-5: az = 1e-5
                t1 = (HT - lz) / az; t2 = (-1.5 - lz) / az; ta = max(0., min(t1, t2)); tb = min(max(t1, t2), min(zd, 2600.))
                if tb > ta:
                    n = 44; st = (tb - ta) / n; T = 1.; L = 0.; rnd = (52.9829189 * ((0.06711056 * i + 0.00583715 * j) % 1.)) % 1.
                    for q in range(n):
                        t = ta + (q + rnd) * st; x = lx + ax * t; y = ly + ay * t; z = lz + az * t; r2 = (x * x + y * y) / (118. * 118.)
                        if r2 > 1.7: continue
                        w = math.exp(-r2 * r2 * 1.4) * math.exp(-max(0., z) / 17.) * min(1., max(0., (t - 2.) / 25.))
                        b = tri(base, x / 330. + time * .012, y / 330. - time * .006, z / 260. - time * .035); e = tri(det, x / 74. + time * .03, y / 74., z / 90. - time * .09)
                        d = max(0., b * 1.30 + e * .75 - 1.12) * w * lakeS; a = 1 - math.exp(-d * st * .085); L += T * a; T *= 1 - a
                    for c in range(3): rgb[j, i, c] = rgb[j, i, c] * T + L * (litc[c] * .85 + ambc[c] * .55)
            for q in range(falls.shape[0]):
                fx, fy, fz, wd, ox, oy, H0 = falls[q]
                # nearest approach to the (curving) plume axis, two refinements
                px = fx; py = fy; ok = True
                for _ in range(3):
                    ddx = px - ex; ddy = py - ey; dh = dx * dx + dy * dy + 1e-9; t = (ddx * dx + ddy * dy) / dh; z = ez + dz * t; dr = fz - z
                    s = min(1., max(0., dr / H0)); k = 260. * math.sqrt(s); px = fx + ox * k; py = fy + oy * k
                if t < 0 or t > zd or z > fz or dr > H0: continue
                rad = wd * (1 + 2.6 * s) ; qx = ex + dx * t - px; qy = ey + dy * t - py; lat = qx * -oy + qy * ox; rdl = qx * ox + qy * oy; dd = math.sqrt((lat / rad)**2 + (rdl / (rad * .45))**2); lat = lat + rdl
                if abs(dd) > 2.2: continue
                e = tri(det, lat / 420. + q * .37, .5 + q * .11, z / 1500. + time * .085); e2 = tri(det, lat / 130. + q * .7, .2, z / 520. + time * .22)
                fall = (fz - z) / H0; keep = max(0., 1. - fall); thin = keep * keep * (3. - 2. * keep); a = math.exp(-dd * dd * 1.6) * thin * min(1., max(0., (e * 1.1 + e2 * .7 - .42 - .55 * fall) * 1.9)) * min(1., dr / 25. + .5); a = min(.94, a)
                for c in range(3): rgb[j, i, c] = rgb[j, i, c] * (1 - a) + a * (litc[c] * .80 + ambc[c] * .45)

class Clouds:
    def __init__(s, sun, sunc=(1.0, .73, .44), off=0.):
        s.n = make_noise(); s.sun = np.asarray(sun, float); s.sunc = np.asarray(sunc, float) * 1.0
        s.lv = light_volume(s.sun, *s.n)
    def comp(s, rgb, alpha, depth, cam, lens, frame=0, haze=3.6e-6, off=0., tmax=1.6e5, time=0., falls=None, lake=None, lakeS=0.):
        """rgb premultiplied linear, alpha, planar depth -> linear composite"""
        H, W = alpha.shape; tanx = 18. / lens
        F, T, B = march(W, H, np.asarray(cam, float), tanx, s.sun, s.sunc, depth.astype(np.float32), alpha.astype(np.float32), s.lv, *s.n, frame, tmax, haze, 0., off)
        # haze over the solid object itself
        y, x = np.mgrid[0:H, 0:W]; u = (2 * (x + .5) / W - 1) * tanx; v = -(2 * (y + .5) / H - 1) * tanx * H / W; L = np.sqrt(1 + u * u + v * v)
        M = np.asarray(cam, float)[:3, :3]; dz = (M[2, 0] * u + M[2, 1] * v - M[2, 2]) / L; ah = (1 - np.exp(-np.minimum(depth * L, 3e5) * haze))[..., None]
        hzc = np.array([.58, .56, .60]) 
        solid = rgb * (1 - ah) + hzc * ah * alpha[..., None]
        if falls is not None or lakeS > 0:
            under = np.ascontiguousarray((solid + (1 - alpha[..., None]) * B).astype(np.float32)); c0, R0 = lake if lake else (np.zeros(3), np.eye(3))
            wisps(under, W, H, np.asarray(cam, float), tanx, np.where(alpha > .004, depth, 1e9).astype(np.float32), s.sun, s.n[0], s.n[1], time, np.zeros((0, 7)) if falls is None else falls, np.asarray(c0, float), np.asarray(R0, float), float(lakeS), np.array([1.15, .95, .72]), np.array([.42, .52, .70]))
            return F + T[..., None] * under, T
        return F + T[..., None] * (solid + (1 - alpha[..., None]) * B), T
