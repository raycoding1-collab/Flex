"""Shot F: flying out of a 16.7-million-particle N-body universe. Pure numba splatting, linear light."""
import numpy as np, math, os, sys
from numba import njit, prange
from scipy.interpolate import PchipInterpolator
NF = 228

LV = 7
@njit(parallel=True, fastmath=True)
def splat(pos, col, hs, W, H, cam, tanx, tiles, near, gain, dfoc, thick):
    """SPH-like additive splats into a resolution pyramid: every particle is a smooth kernel whose
    size follows its local density, so voids are silk and halos are sharp. Only a slab of depth
    `thick` around the focal distance glows - the classic look of simulation slices."""
    nt = 4; off = np.zeros(LV + 1, np.int64)
    for l in range(LV): off[l + 1] = off[l] + ((W >> l) + 6) * ((H >> l) + 6)
    buf = np.zeros((nt, off[LV], 3), np.float32); N = pos.shape[0]; ch = N // nt + 1; fx = W / (2 * tanx); ex, ey, ez = cam[0, 3], cam[1, 3], cam[2, 3]
    for th in prange(nt):
        B = buf[th]
        for ti in range(tiles.shape[0]):
            ox, oy, oz = tiles[ti, 0] - ex, tiles[ti, 1] - ey, tiles[ti, 2] - ez
            for p in range(th * ch, min(N, (th + 1) * ch)):
                x = pos[p, 0] + ox; y = pos[p, 1] + oy; z = pos[p, 2] + oz; zc = -(cam[0, 2] * x + cam[1, 2] * y + cam[2, 2] * z); s = (zc - dfoc) / thick
                if zc < near or s > 2.2 or s < -2.2: continue
                iz = 1. / zc; u = (cam[0, 0] * x + cam[1, 0] * y + cam[2, 0] * z) * iz * fx + W * .5; v = -(cam[0, 1] * x + cam[1, 1] * y + cam[2, 1] * z) * iz * fx + H * .5
                if u < -40 or v < -40 or u > W + 40 or v > H + 40: continue
                r = max(.55, hs[p] * iz * fx); l = 0; q = r
                while q > 1.25 and l < LV - 1: q *= .5; l += 1
                if q > 1.8: continue
                sc = 1. / (1 << l); w = gain * iz * iz * math.exp(-s * s) * min(1., (zc - near) / near) * sc * sc
                w1 = (W >> l) + 6; h1 = (H >> l) + 6; U = u * sc + 3; V = v * sc + 3; i = int(math.floor(U)); j = int(math.floor(V))
                if i < 2 or j < 2 or i >= w1 - 2 or j >= h1 - 2: continue
                g = 1. / (2 * q * q * .5); tot = 0.; o = off[l]
                for J in range(j - 1, j + 2):
                    for I in range(i - 1, i + 2): tot += math.exp(-((I + .5 - U)**2 + (J + .5 - V)**2) * g)
                w /= tot
                for J in range(j - 1, j + 2):
                    for I in range(i - 1, i + 2):
                        k = w * math.exp(-((I + .5 - U)**2 + (J + .5 - V)**2) * g); n = o + J * w1 + I; B[n, 0] += col[p, 0] * k; B[n, 1] += col[p, 1] * k; B[n, 2] += col[p, 2] * k
    for n in prange(off[LV]):
        for t in range(1, nt):
            for c in range(3): buf[0, n, c] += buf[t, n, c]
    return buf[0], off

def assemble(buf, off, W, H):
    import cv2
    up = None
    for l in range(LV - 1, -1, -1):
        w, h = (W >> l) + 6, (H >> l) + 6; L = buf[off[l]:off[l + 1]].reshape(h, w, 3); L = cv2.GaussianBlur(L, (0, 0), .8) if l else L
        if up is not None:
            # previous level covers (w2-6)*2 px starting 3 px in
            w2, h2 = up.shape[1], up.shape[0]; M = np.float32([[2, 0, 3 - 2 * 3 + .5], [0, 2, 3 - 2 * 3 + .5]]); L = L + cv2.warpAffine(up, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        up = L
    return np.maximum(up[3:3 + H, 3:3 + W], 0)

def palette(ld):
    """log-density -> emission: indigo voids, blue filaments, gold-white halos"""
    x = np.array([-.8, .1, .7, 1.2, 1.7, 2.2, 2.9]); R = [.03, .05, .13, .50, 1.10, 1.5, 1.7]; G = [.06, .12, .30, .46, .74, 1.05, 1.35]; B = [.22, .42, .85, .90, .62, .55, .9]; w = [.35, .55, .85, 1.1, 1.2, 1.1, 1.0]
    return np.stack([np.interp(ld, x, c) * np.interp(ld, x, w) for c in (R, G, B)], 1).astype(np.float32)

class Cosmos:
    def __init__(s, npz, frac=1.0):
        d = np.load(npz); p = d['pos'].astype(np.float32) / 65535; ld = d['ld'].astype(np.float32); 
        rng = np.random.default_rng(0); p += rng.normal(0, .0007, p.shape).astype(np.float32)          # soften the grid
        # recentre on the heaviest node: it takes over from the hub of the spider's web
        H, _ = np.histogramdd(p[ld > 2.0], bins=64, range=[(0, 1)] * 3); i = np.unravel_index(np.argmax(H), H.shape); c = (np.array(i) + .5) / 64
        m = np.abs((p - c + .5) % 1 - .5).max(1) < .03; c = c + ((p[m & (ld > 2.)] - c + .5) % 1 - .5).mean(0); p = (p - c + .5) % 1 - .5; s.ld = ld
        o = rng.permutation(len(p)); s.p = np.ascontiguousarray(p[o]).astype(np.float32); s.c = np.ascontiguousarray(palette(ld[o])); s.n = len(p); s.h = (np.clip(10**(-ld[o] / 3) * 1.05, .10, 2.4) / 256 * 1.05).astype(np.float32)
    def camera(s, f):
        t = f / 24.; d = math.exp(PchipInterpolator([-1.5, 0, 2.5, 5, 7.5, 9.5, 11, 13], np.log([.30, .38, .70, 1.25, 2.2, 3.4, 4.6, 6.0]))(t)); a = .5 + .085 * t; e = .32 + .02 * t
        v = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)]); up = np.array([.12 * math.sin(t * .3), 0, 1.]); z = v; x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, v * d; return M, d
    def render(s, f, W, H):
        M, d = s.camera(f); tanx = 18 / 32.; thick = .052 + .020 * d; reach = d + 2.2 * thick; lo = max(.02, d - 2.2 * thick); R = int(math.ceil(d * 1.4 + 1.5)); T = []
        for i in range(-R, R + 1):
            for j in range(-R, R + 1):
                for k in range(-R, R + 1):
                    c = np.array([i, j, k], float) - M[:3, 3]; zc = -(M[:3, 2] @ c); q = .87
                    if zc < lo - q or zc - q > reach: continue
                    if abs(M[:3, 0] @ c) - q > (zc + q) * tanx or abs(M[:3, 1] @ c) - q > (zc + q) * tanx * H / W: continue
                    T.append((i, j, k))
        T = np.array(T, float); st = 1 if d < 1.6 else 2
        b, off = splat(s.p[::st], s.c[::st], s.h[::st] * (1.0 if st == 1 else 1.12), W, H, M, tanx, T, .02, st * (W / 1920)**2 * 1.0, d, thick); im = assemble(b, off, W, H)
        # normalise by the expected column so exposure holds through the whole pull-back
        col = s.n * thick * 1.77 * (2 * tanx / W)**2 * (W / 1920)**2; return im / col

def grade(im, f):
    """log-ish response so voids stay deep and nodes glow"""
    l = im.max(-1, keepdims=True) + 1e-6; g = np.log1p(l * 2.2) / 2.6; return im / l * g**2.0 * 1.5
if __name__ == '__main__':
    import time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from comp import tonemap, bloom, save8
    npz, out, W = sys.argv[1], sys.argv[2], int(sys.argv[3]); C = Cosmos(npz)
    for f in map(int, sys.argv[4].split(',')):
        if os.path.exists('%s/F_%05d.jpg' % (out, f + 100)): continue
        t = time.time(); im = grade(C.render(f, W, W * 9 // 16), f); save8(tonemap(bloom(im, .9, .08)), '%s/F_%05d.jpg' % (out, f + 100)); print(f, 'd=%.2f' % C.camera(f)[1], '%.1fs' % (time.time() - t), 'mean %.3f' % im.mean(), flush=True)
