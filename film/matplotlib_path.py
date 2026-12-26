import numpy as np
def contains(p, poly):
    """Even-odd point in polygon, vectorised."""
    x, y = p[:, 0], p[:, 1]; ins = np.zeros(len(p), bool); a = poly; b = np.roll(poly, -1, 0)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 == y1: continue
        c = (y0 > y) != (y1 > y)
        ins ^= c & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return ins
def dist_poly(p, poly):
    d = np.full(len(p), 1e9); a = poly; b = np.roll(poly, -1, 0)
    for s, e in zip(a, b):
        v = e - s; t = np.clip(((p - s) @ v) / (v @ v + 1e-12), 0, 1); q = p - s - t[:, None] * v
        d = np.minimum(d, q[:, 0]**2 + q[:, 1]**2)
    return np.sqrt(d)
