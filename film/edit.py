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
LD = PchipInterpolator([-3., -1.6, 0., 2.6], np.log([.022, .11, 1.05, 1.9]))
def frame(n):
    R = TL.recipe(n); base = [r for r in R if r[3] == 'base']
    if not base:
        a = sum(w for *_, w, m in R); o = 0
        for s, f, w, m in R: o = o + (rd(s, f)**G) * (w / a)
        return o**(1 / G)
    k = n - TL.P0; t = k / 24. - 3; C = rd(*[r for r in R if r[0] == 'F'][0][:2])**G; A = rd(*base[0][:2])**G; h, w = A.shape[:2]
    s = min(1., .026 / math.exp(LD(t))); y, x = np.mgrid[0:h, 0:w].astype(np.float32); u, v = (x - w / 2) / s, (y - h / 2) / s; r = np.hypot(u / w, v / h) * 2
    c = cv2.resize(C, None, fx=max(s, .02), fy=max(s, .02), interpolation=cv2.INTER_AREA); hh, ww = c.shape[:2]; L = np.zeros_like(A); y0, x0 = (h - hh) // 2, (w - ww) // 2; L[max(0, y0):max(0, y0) + min(h, hh), max(0, x0):max(0, x0) + min(w, ww)] = c[:h, :w]
    m = np.exp(-(r / .80)**4) * (1 - s) + s; wc = 1 - TL.s(t, -1.7, -.35); wa = TL.s(t, -2.9, -1.35); return np.clip(A * wa + L * m[..., None] * wc * 1.05, 0, 1)**(1 / G)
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
