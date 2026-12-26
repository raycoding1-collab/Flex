"""Cosmic web: a real particle-mesh N-body simulation.

Gaussian initial conditions with a CDM-like power spectrum -> Zel'dovich kick -> leapfrog
gravity on a periodic mesh. Output: particle positions (box units 0..1) + local log-density.
"""
import numpy as np, scipy.fft as sf, time, sys
from numba import njit, prange, get_num_threads

W = 4

@njit(parallel=True, fastmath=True, cache=True)
def deposit(pos, n):
    nt = 4
    grids = np.zeros((nt, n, n, n), np.float32)
    N = pos.shape[0]
    chunk = N // nt + 1
    for t in prange(nt):
        g = grids[t]
        for p in range(t * chunk, min(N, (t + 1) * chunk)):
            x = pos[p, 0] * n; y = pos[p, 1] * n; z = pos[p, 2] * n
            i = int(np.floor(x)); j = int(np.floor(y)); k = int(np.floor(z))
            fx = x - i; fy = y - j; fz = z - k
            for a in range(2):
                wa = fx if a else 1 - fx
                ia = (i + a) % n
                for b in range(2):
                    wb = fy if b else 1 - fy
                    jb = (j + b) % n
                    for c in range(2):
                        wc = fz if c else 1 - fz
                        g[ia, jb, (k + c) % n] += wa * wb * wc
    out = np.zeros((n, n, n), np.float32)
    for i in prange(n):
        for t in range(nt):
            for j in range(n):
                for k in range(n):
                    out[i, j, k] += grids[t, i, j, k]
    return out

@njit(parallel=True, fastmath=True, cache=True)
def gather(pos, f, out):
    n = f.shape[0]
    for p in prange(pos.shape[0]):
        x = pos[p, 0] * n; y = pos[p, 1] * n; z = pos[p, 2] * n
        i = int(np.floor(x)); j = int(np.floor(y)); k = int(np.floor(z))
        fx = x - i; fy = y - j; fz = z - k
        s = 0.0
        for a in range(2):
            wa = fx if a else 1 - fx
            ia = (i + a) % n
            for b in range(2):
                wb = fy if b else 1 - fy
                jb = (j + b) % n
                for c in range(2):
                    wc = fz if c else 1 - fz
                    s += wa * wb * wc * f[ia, jb, (k + c) % n]
        out[p] = s

def simulate(n=256, steps=40, seed=11, verbose=True):
    rng = np.random.default_rng(seed)
    kx = sf.fftfreq(n, 1 / n).astype(np.float32)
    kz = sf.rfftfreq(n, 1 / n).astype(np.float32)
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing='ij', sparse=True)
    k2 = KX**2 + KY**2 + KZ**2
    k = np.sqrt(k2); k[0, 0, 0] = 1
    # CDM-ish: P ~ k / (1+(k/k0)^2)^1.9 , box ~ 200 Mpc
    k0 = 5.0
    P = k / (1 + (k / k0)**2)**1.75 * np.exp(-(k / (n * 0.42))**4)
    d = sf.rfftn(rng.standard_normal((n, n, n), dtype=np.float32), workers=W) * np.sqrt(P)
    d[0, 0, 0] = 0
    inv = -1 / np.where(k2 == 0, 1, k2)
    inv[0, 0, 0] = 0
    grid = (np.arange(n, dtype=np.float32) + .5) / n
    pos = np.stack(np.meshgrid(grid, grid, grid, indexing='ij'), -1).reshape(-1, 3)
    field = sf.irfftn(d, workers=W); norm = 1 / field.std()
    disp = np.empty_like(pos)
    for a, K in enumerate((KX, KY, KZ)):
        disp[:, a] = sf.irfftn(d * (-1j * K * inv) * norm / (2 * np.pi), workers=W).ravel()
    # EdS: growth D = a. start at a0, evolve to a=1 with rms delta ~ sig8-like
    a0, sig = 0.09, 2.6
    pos += disp * a0 * sig; pos %= 1
    vel = disp * sig * a0**1.5          # p = a^2 dx/dt, H0=1 -> p = a^{3/2} * D'x
    g = np.empty(pos.shape[0], np.float32)
    al = np.geomspace(a0, 1.0, steps + 1)
    t = time.time()
    for s in range(steps):
        a, b = al[s], al[s + 1]; m = np.sqrt(a * b)
        # KDK in comoving coords, EdS: dt = sqrt(a) da
        rho = deposit(pos, n) - 1
        dk = sf.rfftn(rho, workers=W)
        kick = (2 / 3) * (b**1.5 - a**1.5) if False else (np.sqrt(b) - np.sqrt(a)) * 2
        for ax, K in enumerate((KX, KY, KZ)):
            f = sf.irfftn(dk * (-1j * K * inv) / (2 * np.pi), workers=W).astype(np.float32)
            gather(pos, f, g)
            vel[:, ax] += -1.5 * g * kick * -1
        drift = 2 * (1 / np.sqrt(a) - 1 / np.sqrt(b))
        pos += vel * drift; pos %= 1
        if verbose and s % 10 == 0: print('step', s, 'a=%.3f' % b, 'max rho', rho.max(), '%.1fs' % (time.time() - t), flush=True)
    rho = deposit(pos, n)
    r = np.fft.irfftn(sf.rfftn(rho, workers=W) * np.exp(-k2 * (2 * np.pi * 0.7 / n)**2 / 2)).astype(np.float32)
    gather(pos, r, g)
    return pos.astype(np.float32), np.log10(np.maximum(g, .02)).astype(np.float32), rho

if __name__ == '__main__':
    n = int(sys.argv[1]); out = sys.argv[2]
    t = time.time()
    pos, ld, rho = simulate(n, int(sys.argv[3]) if len(sys.argv) > 3 else 40)
    np.savez(out, pos=(pos * 65535).astype(np.uint16), ld=ld.astype(np.float16))
    print('sim', n, 'took', round(time.time() - t), 's; ld pct', np.percentile(ld, [1, 25, 50, 75, 99]))
    s = np.log10(1 + rho[:, :, :n // 12].sum(-1)); s = (s - s.min()) / (s.max() - s.min())
    from PIL import Image
    Image.fromarray((s * 255).astype(np.uint8)).resize((768, 768)).save(out + '.png')
