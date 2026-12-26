"""blender -b -P film/render.py -- --shot W --frames 0-10 --step 1 --res 960x540 --spp 32 --out dir"""
import sys, os, argparse, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
ap = argparse.ArgumentParser(); ap.add_argument('--shot'); ap.add_argument('--frames'); ap.add_argument('--res', default='1920x1080'); ap.add_argument('--spp', type=int, default=48); ap.add_argument('--out'); ap.add_argument('--preview', action='store_true'); ap.add_argument('--adaptive', type=float, default=.02)
a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
fr = []
for p in a.frames.split(','):
    if ':' in p: s, e, k = map(int, p.split(':')); fr += list(range(s, e, k))
    elif '-' in p: s, e = map(int, p.split('-')); fr += list(range(s, e))
    else: fr.append(int(p))
W, H = map(int, a.res.split('x')); os.makedirs(a.out, exist_ok=True)
fr = [f for f in fr if not os.path.exists('%s/%s_%05d.exr' % (a.out, a.shot, f))]
if fr:
    sc = reset(); mod = __import__({'W': 'shot_world', 'A': 'shot_wing', 'E': 'shot_drop'}[a.shot]); t = time.time()
    setup_render(sc, W, H, a.spp, adaptive=a.adaptive, passes=False); st = mod.setup(sc, fr, a.preview); print('BUILD %.1fs' % (time.time() - t), flush=True)
    cam_at = getattr(mod, 'camera_at', None) or __import__('world').camera_at
    for f in fr:
        # camera at shutter open / centre / shutter close, for analytic motion blur in post
        cj = []
        for h in (-.25, 0, .25):
            c = cam_at(f + h); M = look_matrix(*c[:3]); cj.append(dict(M=np.array(M).tolist(), lens=float(c[3])))
            if hasattr(mod, 'subject_motion'): X, w = mod.subject_motion(f, f + h); cj[-1].update(S=(X @ np.array(M)).tolist(), w=w)      # camera as seen from the moving subject
        json.dump(cj, open('%s/%s_%05d.json' % (a.out, a.shot, f), 'w')); mod.frame(sc, st, f); tmp = '%s/tmp_%05d.exr' % (a.out, f); render(sc, tmp, True); os.rename(tmp, '%s/%s_%05d.exr' % (a.out, a.shot, f))
