"""Post: read render passes, add clouds / steam / waterfalls / haze, grade, write."""
import numpy as np, sys, os, glob, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import OpenEXR
def read(p):
    ch = {}; [ch.update({q.header.get('name', '') + '|' + k: v for k, v in q.channels.items()}) for q in OpenEXR.File(p, separate_channels=True).parts]; g = lambda *n: next((ch[k].pixels for k in ch for q in n if k.endswith(q)), None)
    rgb = np.stack([g('Combined.' + c) for c in 'RGB'], -1).astype(np.float32); al = g('Combined.A').astype(np.float32); z = g('Depth.Z', 'Depth.V', 'Z.V', 'Z.Z'); return np.nan_to_num(rgb), al, z.astype(np.float32), {k: v.pixels for k, v in ch.items() if 'Vector' in k}
def tonemap(x, ex=1.0):
    """filmic curve with gentle hue-preserving highlights"""
    x = np.maximum(x * ex, 0); m = x.max(-1, keepdims=True) + 1e-6; d = np.clip((m - .8) / 4, 0, .55); x = x * (1 - d) + m * d * .92
    l = (x * [.2126, .7152, .0722]).sum(-1, keepdims=True); x = np.maximum(l + (x - l) * 1.16, 0)
    a = x * .80; y = np.clip(a * (2.51 * a + .03) / (a * (2.43 * a + .59) + .14), 0, 1)
    g = y**(1 / 2.2); g = g + .14 * (g - .5) * (1 - np.abs(2 * g - 1)) * 1.0      # gentle S-curve
    lum = g.mean(-1, keepdims=True); g = g + (1 - lum) * np.array([-.010, .000, .014]) + lum * np.array([.010, .003, -.012]); return np.clip(g, 0, 1)**2.2
def bloom(x, thr=1.1, amt=.10):
    import cv2
    h, w = x.shape[:2]; b = np.minimum(np.maximum(x - thr, 0), 12); s = np.zeros_like(x); q = cv2.resize(b, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    for sg, k in ((2, .5), (8, .3), (28, .2)): s += k * cv2.resize(cv2.GaussianBlur(q, (0, 0), sg * h / 1080), (w, h))
    return x + s * amt * 8
def save8(x, p):
    from PIL import Image
    s = np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9)**(1 / 2.4) - .055); n = np.random.default_rng(abs(hash(p)) % 2**32).uniform(-.5, .5, x.shape); Image.fromarray(np.clip(s * 255 + n + .5, 0, 255).astype(np.uint8)).save(p, quality=int(os.environ.get('JPGQ', 96)), subsampling=0)
SHUTTER = .5      # fraction of a 180-degree shutter
def motion_blur(im, z, cams, n=11):
    """shutter blur from depth + the true camera path (gather along each pixel's screen-space track)"""
    import cv2
    H, W = z.shape; y, x = np.mgrid[0:H, 0:W].astype(np.float32); L = cams[1]['lens']; tx = 18 / L; u = (2 * (x + .5) / W - 1) * tx; v = -(2 * (y + .5) / H - 1) * tx * H / W; zz = np.minimum(z, 1e7)
    def track(k):
        C = np.array(cams[1]['M']); P = (np.stack([u, v, -np.ones_like(u)], -1) @ C[:3, :3].T) * zz[..., None]; out = []
        for c in (cams[0], cams[2]):
            M = np.array(c[k]); q = (P + (C[:3, 3] - M[:3, 3])) @ M[:3, :3]; t2 = 18 / c['lens']; w = np.maximum(-q[..., 2], 1e-9); out.append(np.stack([(q[..., 0] / w / t2 + 1) * W / 2 - .5 - x, (-q[..., 1] / w / t2 * W / H + 1) * H / 2 - .5 - y], -1))
        return out[1] - out[0]
    if 'S' in cams[0]: m = cams[1]['w']; d = track('S') * (1 - m) + track('M') * m
    else: d = track('M')
    d = d * SHUTTER; l = np.sqrt((d**2).sum(-1, keepdims=True)) + 1e-6; mx = .045 * W; d = d / l * mx * np.tanh(l / mx); d = cv2.GaussianBlur(d.astype(np.float32), (0, 0), 3.5 * W / 1920)
    if np.percentile(np.abs(d), 99.5) < .6: return im
    acc = np.zeros_like(im)
    for k in range(n): s = (k + .5) / n - .5; acc += cv2.remap(im, x + d[..., 0] * s, y + d[..., 1] * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return acc / n
def background_depth(M, lens, H, W, zp, lim):
    """planar depth of the cloud deck z=zp (frame T)"""
    y, x = np.mgrid[0:H, 0:W]; tx = 18 / lens; u = (2 * (x + .5) / W - 1) * tx; v = -(2 * (y + .5) / H - 1) * tx * H / W; dz = M[2, 0] * u + M[2, 1] * v - M[2, 2]; t = (zp - M[2, 3]) / np.where(np.abs(dz) < 1e-6, -1e-6, dz); return np.where((t > 0), np.minimum(t, lim), lim)
_cl = None
def world_comp(p, f):
    import world as WD, turtle_geo as TG, clouds as CL
    global _cl
    rgb, al, z, vec = read(p); from scipy.ndimage import maximum_filter; bad = (al > .004) & ((z <= 1e-6) | (z > 1e9)); z = np.where(bad, maximum_filter(np.where((z > 1e9), 0, z), 7), z); S = np.array([-.42, .72, .46]); S /= np.linalg.norm(S)
    if _cl is None: _cl = (CL.Clouds(S), WD.falls())
    e, t, up, lens, foc, fst = WD.camera_at(f); zc = e - t; zc /= np.linalg.norm(zc); x = np.cross(up, zc); x /= np.linalg.norm(x); y = np.cross(zc, x); M = np.eye(4); R = TG.EYE; M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = R @ x, R @ y, R @ zc, TG.eye2T(e)
    tm = f / WD.FPS; near = tm < 9
    if near:     # down at the lake "up" is the lake normal: paint sky in that frame
        M2 = np.eye(4); M2[:3, 0], M2[:3, 1], M2[:3, 2], M2[:3, 3] = x, y, zc, [0, 0, 9e4]; keep = _cl[0].sun; _cl[0].sun = R.T @ S; H, W = al.shape
        sk, _ = _cl[0].comp(np.zeros((H, W, 3)), np.zeros((H, W)), np.full((H, W), 1e9), M2, lens, 0, 0., tmax=1.); _cl[0].sun = keep; rgb = rgb + (1 - al[..., None]) * sk; z = np.where(al > .004, z, 1e6); im = rgb.astype(np.float32).copy(); s = WD.steam_amount(f)
        if s > 0: CL.wisps(im, W, H, M, 18. / lens, z.astype(np.float32), S, _cl[0].n[0], _cl[0].n[1], tm, np.zeros((0, 7)), TG.EC, R, s, np.array([1.15, .95, .72]), np.array([.42, .52, .70]))
    else: im, _ = _cl[0].comp(rgb, al, np.where(al > .004, z, 1e9), M, lens, f, off=-110. * (tm - 20), time=tm, falls=_cl[1] if tm > 16 else None, lake=(TG.EC, R), lakeS=WD.steam_amount(f))
    zb = background_depth(M, lens, *al.shape, -2700., 1.5e5) if not near else 1e6
    return im, np.where(al > .4, z, zb).astype(np.float32)
if __name__ == '__main__':
    import json
    for p in sys.argv[2:]:
        b = os.path.basename(p); f = int(b[2:7]); sh = b[0]; ex = 1.0
        if sh == 'W': import world as WD; im, z = world_comp(p, f); ex = WD.exposure(f)
        else: im, al, z, _ = read(p); z = np.where((z <= 1e-9) | (z > 1e8), 1e6, z).astype(np.float32)
        im = im * ex
        if os.environ.get('LINEAR') and (sh == 'W'): import plates; plates.wexr(os.path.join(sys.argv[1], '%s_%05d_lin.exr' % (sh, f)), im)
        if sh == 'A': import world as WD; im = im * (WD.exposure(f - 264) if f < 900 else 1.12)
        im = im.astype(np.float32); cj = p[:-4] + '.json'; im = motion_blur(im, z, json.load(open(cj))) if os.path.exists(cj) else im
        save8(tonemap(bloom(im)), os.path.join(sys.argv[1], '%s_%05d.jpg' % (sh, f)))
