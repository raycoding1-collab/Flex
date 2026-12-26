"""Edit decision list. Every output frame -> which rendered frames make it up."""
import math
NA, NW, NF_MAIN = 264, 816, 204
XAW, XWE, XEF, NPRE = 24, 24, 36, 72
A0 = 0; W0 = NA; E0 = W0 + (NW - XWE); F0 = E0 + 216; P0 = F0 + XEF + NF_MAIN; TOTAL = P0 + NPRE
FPS = 24
REVEALS = dict(butterfly=W0 / FPS - 3.2, meadow=W0 / FPS + 3.4, lake=W0 / FPS + 8.4, blink=W0 / FPS + 12.4, eye=W0 / FPS + 16.6, turtle=W0 / FPS + 21.8, drop=E0 / FPS + 1.6, web=E0 / FPS + 6.4, cosmos=F0 / FPS + 1.2, loop=P0 / FPS + 1.2)
def s(x, a, b): t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t)
def recipe(n):
    """-> list of (shot, frame, weight, mode)"""
    R = []
    if n < W0 + XAW: R.append(('A', n, 1.0 if n < W0 else 1 - s(n + .5, W0, W0 + XAW), 'mix'))
    if W0 <= n < E0 + XWE: f = n - W0; w = s(n + .5, W0, W0 + XAW) if n < W0 + XAW else (1 - s(n + .5, E0 + 2, E0 + XWE)); R.append(('W', f, w, 'mix'))
    if E0 <= n < F0 + XEF: R.append(('E', n - E0, s(n + .5, E0 + 2, E0 + XWE) * (1 - s(n + .5, F0 + 2, F0 + XEF)), 'mix'))
    if F0 <= n: f = n - F0 - XEF; R.append(('F', f + 100, s(n + .5, F0 + 2, F0 + XEF) if n < P0 else 1.0, 'mix' if n < P0 else 'loop'))
    if n >= P0: R.append(('A', 900 + n - P0, 1.0, 'base'))
    return R
def needed():
    N = {}
    for n in range(TOTAL):
        for sh, f, w, m in recipe(n):
            if w > 1e-4: N.setdefault(sh, set()).add(f)
    N['W'] |= set(range(NW - XWE, NW - XWE + 252))      # the footage that lives on inside the drop
    N['W'] |= {300, 510, 580, 660, 800}
    return {k: sorted(v) for k, v in N.items()}
if __name__ == '__main__':
    print(TOTAL, TOTAL / FPS, {k: (len(v), v[0], v[-1]) for k, v in needed().items()}, REVEALS)
