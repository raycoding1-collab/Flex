"""Final conform: dissolves, the cosmos-to-wing loop, grain, encode."""
import numpy as np, cv2, sys, os, math, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timeline as TL
from scipy.interpolate import PchipInterpolator
SRC, OUT = sys.argv[1], sys.argv[2]; AUDIO = sys.argv[3] if len(sys.argv) > 3 and os.path.exists(sys.argv[3]) else None; ST = int(os.environ.get('STRIDE', 1))
G = 2.2
def rd(s, f):
    for k in range(0, 12):
        for q in (f - k, f + k):
            p = '%s/%s_%05d.jpg' % (SRC, s, q)
            if os.path.exists(p):
                if q != f and ST == 1: print('MISSING', s, f, '-> used', q)
                return cv2.imread(p).astype(np.float32) / 255
    raise SystemExit('no source for %s %d' % (s, f))
LD = PchipInterpolator([-3., -1.6, 0., 2.6], np.log([.022, .11, 1.05, 1.9]))      # same camera distance as shot_wing
def expose(c, k):
    """re-expose a finished picture as light: the brightest points come up first and nothing turns grey"""
    x = np.minimum(c, .985); x = x / (1.0 - x) * k; return x / (1.0 + x)
def shrink(C, s):
    """zoom out of a picture about its centre; past its edges it repeats, each seam hidden under the middle of a shifted copy"""
    if s > .999: return C
    h, w = C.shape[:2]; hh, ww = max(8, int(round(h * s))), max(8, int(round(w * s))); c = cv2.resize(C, (ww, hh), interpolation=cv2.INTER_AREA)
    y, x = np.arange(h) - (h - hh) // 2, np.arange(w) - (w - ww) // 2; bw = .10 * min(1, (1 - s) / .12) + 1e-3
    def seam(q, n): d = np.abs(((q / n + .5) % 1) - .5); return np.clip(d / bw, 0, 1)**2 * (3 - 2 * np.clip(d / bw, 0, 1))      # 0 on the seam, 1 inside
    wy, wx = seam(y, hh).astype(np.float32)[:, None, None], seam(x, ww).astype(np.float32)[None, :, None]; T = lambda oy, ox: c[(y + oy) % hh][:, (x + ox) % ww]
    ry, rx = int(hh * .43), int(ww * .39); return (T(0, 0) * wx + T(0, rx) * (1 - wx)) * wy + (T(ry, 0) * wx + T(ry, rx) * (1 - wx)) * (1 - wy)
_r = np.linspace(-3, 0, 400); _z = np.concatenate([[0], np.cumsum((np.diff(LD(_r))) * np.array([TL.s(q, -3.0, -2.0) for q in _r[1:]]))])
def frame(n):
    R = TL.recipe(n); base = [r for r in R if r[3] == 'base']
    if not base:
        F = [r for r in R if r[0] == 'F']; R2 = [r for r in R if r[0] != 'F']; o = 0; a = sum(r[2] for r in R2)
        for s, f, w, m in R2: o = o + (rd(s, f)**G) * (w / a if not F else 1.)
        if F:      # the web goes out like lamps while the galaxies come up
            w = F[0][2]; c = rd('F', F[0][1])**G
            if w > .999: return c**(1 / G)
            o = 1 - (1 - expose(c, w**2.4)) * (1 - expose(o, (1 - w)**1.6))
        return o**(1 / G)
    # the universe condenses into the light on a single ridge of a wing scale
    t = (n - TL.P0) / 24. - 3; f = [r for r in R if r[0] == 'F'][0]; A = rd(*base[0][:2])**G; wc = 1 - TL.s(t, -2.30, -1.05)
    if wc <= 0: return A**(1 / G)
    C = shrink(rd(*f[:2])**G, math.exp(-np.interp(t, _r, _z))); H = A.shape[0]
    L = A @ np.array([.25, .5, .25], np.float32); L = cv2.GaussianBlur(L, (0, 0), H / 90.); L = np.clip(L / (np.percentile(L, 97) + 1e-4), 0, 1.15); k = TL.s(t, -2.85, -1.95); m = ((1 - k) + k * L**1.3)[..., None]
    wa = TL.s(t, -2.75, -1.25); g = C * m; g = expose(g, wc**1.3 * (1 + .5 * k)); return (1 - (1 - expose(A, wa**1.8)) * (1 - g))**(1 / G)
def main():
    W0 = cv2.imread('%s/%s' % (SRC, sorted(x for x in os.listdir(SRC) if x.startswith('A_'))[0])); H, W = W0.shape[:2]; rng = np.random.default_rng(3); y, x = np.mgrid[0:H, 0:W]; vig = (1 - .13 * (((x / W - .5) * 2)**2 * .6 + ((y / H - .5) * 2)**2 * .5)**1.3)[..., None].astype(np.float32); grain = rng.normal(0, .0052, (8, H + 64, W + 64, 1)).astype(np.float32)
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H), '-r', '%g' % (24 / ST), '-i', '-'] + (['-i', AUDIO] if AUDIO else []) + ['-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-c:v', 'libx264', '-preset', os.environ.get('PRESET', 'slow'), '-crf', os.environ.get('CRF', '16'), '-profile:v', 'high', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-g', '48'] + (['-c:a', 'aac', '-b:a', '320k', '-shortest'] if AUDIO else []) + ['-movflags', '+faststart', OUT]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    from concurrent.futures import ThreadPoolExecutor
    def one(n):
        f = frame(n) * vig; dx, dy = (n * 37) % 64, (n * 23) % 64; f = f + grain[n % 8, dy:dy + H, dx:dx + W] * (1 - .5 * f); return (np.clip(f, 0, 1) * 255 + .5).astype(np.uint8)
    ns = list(range(0, TL.TOTAL, ST))
    with ThreadPoolExecutor(4) as ex:
        for i in range(0, len(ns), 16):
            for f in ex.map(one, ns[i:i + 16]): p.stdin.write(f.tobytes())
    p.stdin.close(); assert p.wait() == 0; print('wrote', OUT, len(ns), 'frames')
if __name__ == '__main__': main()
