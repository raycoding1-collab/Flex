import numpy as np
# ------------------------------------------------------------------ numpy noise
def vnoise(p, seed=0):
    """Smooth 3D gradient noise in [-1,1] for (...,3) arrays."""
    p = np.asarray(p, np.float32); i = np.floor(p).astype(np.int64); f = p - i; u = f * f * f * (f * (f * 6 - 15) + 10)
    out = np.zeros(p.shape[:-1], np.float32)
    def h(ix, iy, iz):
        n = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 974634777) & 0xffffffff
        n = ((n ^ (n >> 13)) * 1274126177) & 0xffffffff; n = n ^ (n >> 16)
        n2 = (n * 48271 + 11) & 0xffffffff; n2 ^= n2 >> 15
        z = (n & 0xffff) / 32767.5 - 1; a = (n2 & 0xffff) / 65536 * 2 * np.pi; r = np.sqrt(np.maximum(0, 1 - z * z))
        return r * np.cos(a), r * np.sin(a), z
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                gx, gy, gz = h(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz)
                d = gx * (f[..., 0] - dx) + gy * (f[..., 1] - dy) + gz * (f[..., 2] - dz)
                w = (u[..., 0] if dx else 1 - u[..., 0]) * (u[..., 1] if dy else 1 - u[..., 1]) * (u[..., 2] if dz else 1 - u[..., 2])
                out += (w * d).astype(np.float32)
    return out * 1.5

def fbm(p, oct=5, lac=2.03, gain=.5, seed=0, ridged=False):
    p = np.asarray(p, np.float32); a, s, tot = 1.0, 0, 0
    for o in range(oct):
        n = vnoise(p, seed + o * 17)
        if ridged: n = 1 - 2 * np.abs(n)
        s = s + a * n; tot += a; a *= gain; p = p * lac + 13.7
    return s / tot
