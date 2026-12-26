"""One render node. Splits the frame list by estimated cost, renders its share, composites, writes JPEGs."""
import sys, os, json, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); FILM = os.path.join(HERE, '..', 'film'); sys.path.insert(0, FILM)
import timeline as TL
phase, node, of = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); J = json.load(open(os.path.join(HERE, 'job.json')))
BL = os.environ.get('BLENDER_DIR', os.path.expanduser('~/blender')); PY = BL + '/5.1/python/bin/python3.13'; OUT = os.path.abspath('out'); LIN = os.path.abspath('lin'); EX = os.path.abspath('exr'); [os.makedirs(d, exist_ok=True) for d in (OUT, LIN, EX)]
env = dict(os.environ, TURTLE=os.path.abspath('shared/turtle.npz'), PANO=os.path.abspath('shared/pano.exr'), PLATES=os.path.abspath('plates')); T0 = time.time()
def run(*a, **k): t = time.time(); r = subprocess.run(a, env=dict(env, **k.pop('env', {})), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **k); o = '\n'.join(l for l in r.stdout.splitlines() if any(w in l for w in ('RENDERED', 'BUILD', 'Error', 'error', 'line ', 'sim ', 'd='))); print(o, flush=True); print('  [%.0fs] %s' % (time.time() - t, os.path.basename(a[-1] if a[0] == PY else a[3])), flush=True); assert r.returncode == 0, r.stdout[-3000:]
def cost(s, f):      # measured, relative
    if s == 'W': return .16 if f >= HALF else (1.3 if f < 400 else (.9 if f < 520 else .55))
    if s == 'A': return .85 if f < 170 or f >= 900 else .5
    return {'E': .45, 'F': .22}[s]
HALF = 880          # from here on the turtle is only seen small, inside the drop: half resolution is plenty
if phase == 0:
    os.makedirs('shared', exist_ok=True); run(PY, FILM + '/turtle_geo.py', env['TURTLE'], str(J.get('vox', 6)), str(J.get('step', 12))); run(PY, FILM + '/cosmos_sim.py', '256', 'shared/cos256', '36'); run(BL + '/blender', '-b', '-P', FILM + '/pano.py', '--', env['PANO'], '2048', '48'); sys.exit()
N = TL.needed(); st = J.get('stride', 1); L = [(s, f) for s in (('A', 'W') if phase == 1 else ('E', 'F')) for f in N[s] if f % st == 0 or (s == 'W' and f in (300, 510, 580, 660, 800)) or (s == 'W' and f == 792)]
if J.get('only'): L = [x for x in L if any(x[0] == s and a <= x[1] < b for s, a, b in J['only'])]
tot = sum(cost(*x) for x in L); acc = 0; mine = []
for x in L:
    c = cost(*x)
    if int((acc + c / 2) / tot * of) == node: mine.append(x)
    acc += c
by = {}; [by.setdefault(s, []).append(f) for s, f in mine]; print('node', node, {k: (len(v), v[0], v[-1]) for k, v in by.items()}, flush=True)
W, H = J['res']; spp = J['spp']
if phase == 2 and 'E' in by:
    os.makedirs('plates', exist_ok=True); sys.path.insert(0, FILM); code = "import sys; sys.path.insert(0, %r); import glob, shutil, plates as P, shot_drop as SD; b = SD.bokeh_png('plates/bokeh.png'); L = lambda f: P.rexr('lin/W_%%05d_lin.exr' %% f); P.atlas([L(660), L(300), L(510), L(660), L(580), L(800)], 'plates/atlas.exr', b); fs = [f for f in range(792, 1044)]; import os\nlast = None\nfor i, f in enumerate(fs):\n    p = 'lin/W_%%05d_lin.exr' %% f; last = p if os.path.exists(p) else last; os.symlink(os.path.abspath(last), 'plates/hero_%%04d.exr' %% i)" % FILM; run(PY, '-c', code)
def batches(v, n): return [v[i:i + n] for i in range(0, len(v), n)]
for s, fr in by.items():
    if s == 'F':
        for b in batches(fr, 40): run(PY, FILM + '/cosmos.py', 'shared/cos256.npz', OUT, str(W), ','.join(str(f - 100) for f in b))
        continue
    groups = [[f for f in fr if s != 'W' or f < HALF], [f for f in fr if s == 'W' and f >= HALF]]
    for g, (w, h) in zip(groups, ((W, H), (W // 2, H // 2))):
        # rebuild the scene now and then: the world drops detail it no longer needs as the camera climbs
        for b in batches(g, 48):
            sp = int(spp * J.get('mult', {}).get(s, 1)); run(BL + '/blender', '-b', '-P', FILM + '/render.py', '--', '--shot', s, '--frames', ','.join(map(str, b)), '--res', '%dx%d' % (w, h), '--spp', str(sp), '--adaptive', str(J.get('adaptive', .02)), '--out', EX, *(['--preview'] if J.get('preview') else []))
            lin = [f for f in b if s == 'W' and (f >= 792 or f in (300, 510, 580, 660, 800))]; rest = [f for f in b if f not in lin]
            for q, e in ((rest, {}), (lin, {'LINEAR': '1'})):
                if q: run(PY, FILM + '/comp.py', OUT, *['%s/%s_%05d.exr' % (EX, s, f) for f in q], env=e)
            for f in b: os.remove('%s/%s_%05d.exr' % (EX, s, f))
            for f in lin: os.replace('%s/W_%05d_lin.exr' % (OUT, f), '%s/W_%05d_lin.exr' % (LIN, f))
print('NODE %d DONE in %.0fs' % (node, time.time() - T0))
