"""World-turtle geometry (pure numpy/numba, runs outside Blender, cached to .npz).
Frame T, metres: +X forward, +Y left, +Z up. Shell ~8 km long. The left eye is a 220 m lake."""
import numpy as np, sys, os, time
from numba import njit, prange
from skimage.measure import marching_cubes
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_noise import fbm

# ---- eye frame: lake centre, lake normal (z'), "up" on screen (y')
EN = np.array([.30, .84, .45]); EN /= np.linalg.norm(EN)
EC = np.array([6030., 372., 215.])
EY = np.array([0, 0, 1.]) - EN * EN[2]; EY /= np.linalg.norm(EY)
EX = np.cross(EY, EN)
EYE = np.stack([EX, EY, EN], 1)            # columns: eye axes in T frame
def eye2T(p): return np.asarray(p) @ EYE.T + EC
def T2eye(p): return (np.asarray(p) - EC) @ EYE
R_OPEN = 112.0; R_ORB = 215.0

@njit(fastmath=True, inline='always')
def ell(x, y, z, cx, cy, cz, a, b, c):
    X = (x - cx) / a; Y = (y - cy) / b; Z = (z - cz) / c
    k0 = np.sqrt(X * X + Y * Y + Z * Z) + 1e-9
    k1 = np.sqrt((X / a)**2 + (Y / b)**2 + (Z / c)**2) + 1e-12
    return k0 * (k0 - 1) / k1
@njit(fastmath=True, inline='always')
def smin(a, b, k):
    h = max(k - abs(a - b), 0.) / k
    return min(a, b) - h * h * h * k / 6
@njit(fastmath=True, inline='always')
def ss(x, a, b):
    t = min(1., max(0., (x - a) / (b - a))); return t * t * (3 - 2 * t)

@njit(fastmath=True)
def head_sdf(x, y, z):
    ay = np.sqrt(y * y + 30.)
    d = ell(x, y, z, 5480., 0., 110., 800., 500., 470.)
    d = smin(d, ell(x, y, z, 6080., 0., 20., 560., 335., 335.), 260.)
    d = smin(d, ell(x, y, z, 6470., 0., -60., 230., 185., 235.), 160.)
    d = smin(d, ell(x, y, z, 6590., 0., -235., 95., 95., 130.), 120.)     # hooked beak
    d = smin(d, ell(x, y, z, 5880., 0., -300., 660., 330., 170.), 110.)   # jaw
    d = smin(d, ell(x, ay, z, 5380., 310., -110., 430., 250., 320.), 200.) # cheeks
    d = smin(d, ell(x, ay, z, 5930., 335., 420., 380., 125., 95.), 150.)  # brow
    d = smin(d, ell(x, ay, z, 5960., 385., 20., 330., 95., 70.), 130.)    # suborbital ridge
    # mouth line
    zm = -205. + 55. * np.cos((x - 5500.) / 1150. * np.pi * 1.35)
    w = ss(x, 5330., 5560.)
    d += 46. * w * np.exp(-((z - zm) / 17.)**2) + 14. * w * np.exp(-((z - zm + 26.) / 60.)**2)
    # nostrils
    d += 60. * np.exp(-(((x - 6600.) / 40.)**2 + ((ay - 62.) / 24.)**2 + ((z - 95.) / 26.)**2))
    # neck
    t = min(1., max(0., (x - 3200.) / 2100.)); cz = -230. + 250. * t; r = 900. - 470. * t**.8
    th = np.arctan2(z - cz, y); wr = (15. * np.sin(x / 71. + 2.6 * np.sin(th * 2. + x / 420.) + 1.7 * np.sin(x / 173. + th)) + 9. * np.sin(x / 31. + 3.1 * np.sin(th * 3. + 1.3) + 2.2 * np.sin(x / 260.))) * (1 - ss(x, 4850., 5300.)) * (.45 + .55 * ss(-z, -200., 500.))
    dn = np.sqrt((y / 1.08)**2 + (z - cz)**2) - r - wr
    dn = max(dn, max(3000. - x, x - 5400.))
    return smin(d, dn, 240.)

@njit(parallel=True, fastmath=True)
def eval_head(xs, ys, zs, C, B):
    out = np.empty((len(xs), len(ys), len(zs)), np.float32)
    for i in prange(len(xs)):
        for j in range(len(ys)):
            for k in range(len(zs)):
                x, y, z = xs[i], ys[j], zs[k]
                d = head_sdf(x, y, z)
                for s in (1., -1.):
                    if s * y < -50: continue
                    px, py, pz = x - C[0], s * y - C[1], z - C[2]
                    u = px * B[0, 0] + py * B[1, 0] + pz * B[2, 0]; v = px * B[0, 1] + py * B[1, 1] + pz * B[2, 1]; w = px * B[0, 2] + py * B[1, 2] + pz * B[2, 2]
                    if abs(w) < 300:
                        r = np.sqrt(u * u + v * v)
                        rim = 26. * np.exp(-((r - 245.) / 42.)**2)       # orbital rim
                        flat = w - rim + 34. * (1 - ss(r, 120., 205.))    # socket floor sinks under the lake
                        m = 1 - ss(r, 235., 420.)
                        d = d * (1 - m) + flat * m
                out[i, j, k] = d
    return out

# ---------------------------------------------------------------- Voronoi plates (scutes)
def plates(P, seeds):
    """distance to nearest cell border + cell id, by nearest two seeds"""
    from scipy.spatial import cKDTree
    d, i = cKDTree(seeds).query(P, k=3, workers=4)
    a, b, c = seeds[i[:, 0]], seeds[i[:, 1]], seeds[i[:, 2]]
    def e(o): 
        m = (a + o) / 2; n = o - a; n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9); return ((m - P) * n).sum(1)
    return np.minimum(e(b), e(c)), i[:, 0]

def poisson(P, r, seed=0, rscale=None):
    """greedy dart throwing on a point set"""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed); o = rng.permutation(len(P)); Q = P[o]; rad = r * (np.ones(len(P)) if rscale is None else rscale[o])
    t = cKDTree(Q); dead = np.zeros(len(P), bool); keep = []
    for i in range(len(Q)):
        if dead[i]: continue
        keep.append(o[i]); dead[t.query_ball_point(Q[i], rad[i])] = True
    return np.array(keep)

def normals(V, F):
    n = np.zeros_like(V); a = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        for c in range(3): n[:, c] += np.bincount(F[:, k], a[:, c], len(V))
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)

def build_head(vox=8.0):
    from common_noise import fbm
    xs = np.arange(3050, 6760, vox); ys = np.arange(-860, 861, vox); zs = np.arange(-1080, 760, vox)
    f = eval_head(xs, ys, zs, EC, EYE)
    V, F, _, _ = marching_cubes(f, 0.0); V = V * vox + [xs[0], ys[0], zs[0]]
    F = F[:, ::-1] if np.dot(normals(V, F)[np.argmax(V[:, 2])], [0, 0, 1]) < 0 else F
    N = normals(V, F)
    # skin plates: big on cheeks/crown, fine near beak & neck
    size = 150 - 85 * np.clip((V[:, 0] - 6200) / 300, 0, 1) - 95 * np.clip((5150 - V[:, 0]) / 250, 0, 1)
    Es = [T2eye(V), T2eye(V * [1, -1, 1])]
    re = np.minimum(*[np.where(np.abs(e[:, 2]) < 260, np.hypot(e[:, 0], e[:, 1]), 1e4) for e in Es])
    size = np.where(re < 520, np.minimum(size, 95 + 55 * np.clip((re - 240) / 280, 0, 1)), size)
    sub = np.random.default_rng(1).choice(len(V), min(len(V), 60000), False)
    keep = sub[poisson(V[sub], 1.0, 2, size[sub])]
    e, cid = plates(V, V[keep])
    away = np.clip((re - 235) / 60, 0, 1)
    beak = np.clip((V[:, 0] - 6330) / 120, 0, 1)
    h = np.clip(e / 16, 0, 1); h = h * h * (3 - 2 * h)
    pl = away * (1 - beak) * (1 - .55 * np.clip((5150 - V[:, 0]) / 250, 0, 1))
    n1 = fbm(V / 210, 5, seed=2); n2 = fbm(V / 46, 4, seed=8)
    disp = pl * (-15 + 19 * h + 7 * np.clip(e / 70, 0, 1)) + away * (n1 * 16 + n2 * 4) * (1 - .8 * beak)
    V2 = V + N * disp[:, None]
    return dict(V=V2.astype(np.float32), F=F.astype(np.int32), edge=e.astype(np.float32), cid=(cid * 0.61803 % 1).astype(np.float32), re=re.astype(np.float32), beak=beak.astype(np.float32), plate=pl.astype(np.float32))

# ---------------------------------------------------------------- shell
L_SH = 4000.
SHX = 620.          # the shell sits this far forward over the neck
def shell_outline(a):
    """radius of the carapace outline (heart shape) at polar angle a from +X"""
    c, s = np.cos(a), np.sin(a)
    rx = np.where(c > 0, 3650, 4350.); ry = 3150.
    r = 1 / np.sqrt((c / rx)**2 + (s / ry)**2)
    taper = 1 - .10 * np.exp(-((np.abs(a) - np.pi) / .55)**2) * 0 - .13 * np.exp(-((np.abs(a) - 2.35) / .5)**2) + .05 * np.exp(-((np.abs(a) - .9) / .4)**2)
    notch = 1 - .05 * np.exp(-(a / .28)**2)
    return r * taper * notch

def scute_seeds():
    S = []
    for x in (3000, 1700, 200, -1300, -2750): S.append((x, 0))                     # vertebrals
    for x, y in ((2150, 1500), (850, 1900), (-700, 1800), (-2150, 1250)): S += [(x, y), (x, -y)]   # costals
    for i in range(24):                                                              # marginals
        a = (i + .5) / 24 * 2 * np.pi - np.pi; r = shell_outline(np.array(a)) * .985; S.append((r * np.cos(a), r * np.sin(a)))
    return np.array(S, float)

def shell_height(x, y):
    """returns z, river mask, edge distance, rho (0 centre .. 1 rim)"""
    from common_noise import fbm
    a = np.arctan2(y, x); R = shell_outline(a); rho = np.hypot(x, y) / R
    dome = 1420 * np.maximum(0, 1 - rho**2.0)**.80
    keel = 150 * np.exp(-(y / 420)**2) * np.clip(1 - rho, 0, 1)**.5
    P = np.stack([x, y], 1); w = np.stack([fbm(np.stack([x / 700, y / 700, x * 0 + 3], -1), 4, seed=31), fbm(np.stack([x / 700, y / 700, x * 0 + 9], -1), 4, seed=37)], 1)
    from scipy.spatial import cKDTree
    e, cid = plates(np.column_stack([P + w * 170, x * 0]), np.column_stack([scute_seeds(), np.zeros(37)]))
    gro = np.clip(e / 330, 0, 1); gro = gro * gro * (3 - 2 * gro)
    p3 = np.stack([x / 1050, y / 1050, x * 0], -1)
    ridg = fbm(p3 + w[:, :1] * .12, 7, seed=5, ridged=True); ridg = np.clip(ridg * .5 + .5, 0, 1); ridg = ridg * (.82 + .36 * fbm(np.stack([x / 330, y / 330, x * 0 + 5], -1), 5, seed=51))
    rim = np.clip((1 - rho) / .16, 0, 1)
    mt = (ridg**1.9) * 980 * gro * rim * (.13 + 1.08 * np.exp(-((rho) / .50)**2))
    lowf = fbm(np.stack([x / 260, y / 260, x * 0 + 2], -1), 5, seed=15) * 38 * np.clip(gro + .25, 0, 1)
    z = dome + keel + gro * 215 - 60 + mt + lowf
    return z, e, rho, gro

@njit(fastmath=True)
def erode(h, step, n, seed, mask):
    """droplet hydraulic erosion; returns eroded height + water flux map"""
    W, H = h.shape; flux = np.zeros_like(h); s = seed
    for q in range(n):
        s = (s * 1103515245 + 12345) & 0x7fffffff; px = 2 + (s / 0x7fffffff) * (W - 5); s = (s * 1103515245 + 12345) & 0x7fffffff; py = 2 + (s / 0x7fffffff) * (H - 5)
        dx = dy = 0.; v = 1.; w = 1.; sed = 0.
        if mask[int(px), int(py)] <= 0: continue
        for it in range(110):
            i = int(px); j = int(py); fx = px - i; fy = py - j
            a, b, c, d = h[i, j], h[i + 1, j], h[i, j + 1], h[i + 1, j + 1]
            gx = ((b - a) * (1 - fy) + (d - c) * fy) / step; gy = ((c - a) * (1 - fx) + (d - b) * fx) / step
            dx = dx * .08 - gx * .92; dy = dy * .08 - gy * .92; l = np.sqrt(dx * dx + dy * dy)
            if l < 1e-6: break
            dx /= l; dy /= l; h0 = a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy
            px += dx; py += dy; i2 = int(px); j2 = int(py)
            if i2 < 2 or j2 < 2 or i2 > W - 4 or j2 > H - 4 or mask[i2, j2] <= 0: break
            fx2 = px - i2; fy2 = py - j2; h1 = h[i2, j2] * (1 - fx2) * (1 - fy2) + h[i2 + 1, j2] * fx2 * (1 - fy2) + h[i2, j2 + 1] * (1 - fx2) * fy2 + h[i2 + 1, j2 + 1] * fx2 * fy2
            dh = h1 - h0; flux[i, j] += w
            cap = max(-dh / step, .02) * v * w * 5.0
            if sed > cap or dh > 0:
                dep = min(dh, sed) if dh > 0 else (sed - cap) * .10
                sed -= dep; h[i, j] += dep * (1 - fx) * (1 - fy); h[i + 1, j] += dep * fx * (1 - fy); h[i, j + 1] += dep * (1 - fx) * fy; h[i + 1, j + 1] += dep * fx * fy
            else:
                er = min((cap - sed) * .32, -dh)
                sed += er
                for a1 in range(-1, 3):
                    for b1 in range(-1, 3):
                        ww = max(0., 2. - np.sqrt((a1 - fx)**2 + (b1 - fy)**2)) / 6.3; h[i + a1, j + b1] -= er * ww
            v = np.sqrt(max(.01, v * v - dh / step * .9)); v = min(v, 3.); w *= .985
    return h, flux

def build_shell(step=22.0):
    n = int(8800 / step); g = np.linspace(-4500, 4300, n); X, Y = np.meshgrid(g, np.linspace(-3700, 3700, int(7400 / step)), indexing='ij')
    x, y = X.ravel(), Y.ravel(); a = np.arctan2(y, x); R = shell_outline(a); rho = np.hypot(x, y) / R
    # snap outside points onto the rim so the outline is clean
    s = np.where(rho > 1, 1 / rho, 1); x2, y2 = x * s, y * s
    z, e, r2, gro = shell_height(x2, y2)
    from scipy.ndimage import gaussian_filter
    M = (rho.reshape(X.shape) < 1.0).astype(np.float32); Z = z.reshape(X.shape).astype(np.float64); Z, fl = erode(Z, step, int(250000 * (22 / step)**1.6), 7, M)
    fl = gaussian_filter(fl, .8); q = np.percentile(fl[M > 0], [50, 97.2, 99.6]); river = np.clip((fl - q[1]) / (q[2] - q[1]), 0, 1); Z = gaussian_filter(Z, .7) - 14 * river**.5; Z += 11 * fbm(np.stack([X / 95, Y / 95, X * 0], -1), 4, seed=61) * np.clip((.97 - rho.reshape(X.shape)) / .1, 0, 1)
    z = Z.ravel(); lip = np.clip((r2 - .972) / .02, 0, 1); z = z * (1 - lip) - 48 * lip; river = river.ravel()
    from common import grid_faces
    F = grid_faces(*X.shape); keep = (rho.reshape(-1)[F] < 1 + 1.5 * step / 3500).any(1); F = F[keep]
    used = np.unique(F); m = -np.ones(len(x), int); m[used] = np.arange(len(used))
    V = np.column_stack([x2, y2, z])[used]
    V[:, 0] += SHX
    return dict(V=V.astype(np.float32), F=m[F].astype(np.int32), edge=e[used].astype(np.float32), rho=r2[used].astype(np.float32), river=river[used].astype(np.float32), gro=gro[used].astype(np.float32))

def build_under():
    """rim roll + plastron, lofted"""
    from common import grid_faces
    a = np.linspace(-np.pi, np.pi, 720, endpoint=False); R = shell_outline(a)
    prof = [(1.0, -45), (1.012, -110), (.995, -190), (.93, -270), (.82, -420), (.70, -640), (.5, -790), (.25, -850), (.0, -870)]
    from common import smoothpath
    pr = smoothpath(prof, 60); V = np.stack([R[None] * pr[:, :1] * np.cos(a)[None], R[None] * pr[:, :1] * np.sin(a)[None], np.repeat(pr[:, 1:2], 720, 1)], -1).reshape(-1, 3)
    V[:, 0] += SHX
    return dict(V=V.astype(np.float32), F=grid_faces(60, 720, wrap_v=True).astype(np.int32))

if __name__ == '__main__':
    out = sys.argv[1]; vox = float(sys.argv[2]) if len(sys.argv) > 2 else 8.; st = float(sys.argv[3]) if len(sys.argv) > 3 else 22.
    t = time.time()
    H = build_head(vox); print('head', H['V'].shape, H['F'].shape, round(time.time() - t, 1), flush=True)
    S = build_shell(st); print('shell', S['V'].shape, round(time.time() - t, 1), flush=True)
    U = build_under()
    np.savez(out, **{'h_' + k: v for k, v in H.items()}, **{'s_' + k: v for k, v in S.items()}, **{'u_' + k: v for k, v in U.items()})
