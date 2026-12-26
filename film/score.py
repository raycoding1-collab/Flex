"""Score and sound design, synthesised from nothing: 66 s, 48 kHz stereo, circular in time so it loops without a seam."""
import numpy as np, sys, wave, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timeline as TL
from scipy.signal import fftconvolve, butter, sosfilt
SR = 48000; DUR = TL.TOTAL / TL.FPS; N = int(round(DUR * SR)); RV = TL.REVEALS; rng = np.random.default_rng(11); TAU = 2 * np.pi
dry, wet = np.zeros((N, 2)), np.zeros((N, 2))
def add(x, t, g=1., send=.3, pan=0.):
    """place a sound on the circular timeline"""
    if x.ndim == 1: a = (pan + 1) * np.pi / 4; x = np.stack([x * np.cos(a), x * np.sin(a)], 1) * 1.2
    i = (int(round(t * SR)) + np.arange(len(x))) % N
    if len(x) <= N: dry[i] += x * g * (1 - send * .5); wet[i] += x * g * send
    else:
        for k in range(0, len(x), N): s = slice(k, k + N); dry[i[s]] += x[s] * g * (1 - send * .5); wet[i[s]] += x[s] * g * send
T = lambda d: np.arange(int(d * SR)) / SR
def ss(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def env(d, a, r): t = T(d); return ss(t, 0, a) * (1 - ss(t, d - r, d))
def noise(n): return rng.standard_normal(n)
def band(x, lo, hi, o=2): return sosfilt(butter(o, [lo, hi], 'band', fs=SR, output='sos'), x, axis=0)
def low(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x, axis=0)
def high(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x, axis=0)
def sweep(x, fa, fb, q=1.2, nb=14):
    """noise through a gliding band: crossfade a bank of fixed filters"""
    n = len(x); p = np.linspace(0, nb - 1, n); fs = np.geomspace(fa, fb, nb); y = np.zeros(n)
    for k in range(nb): w = np.clip(1 - np.abs(p - k), 0, 1); y += band(x, max(20, fs[k] / 2**(q / 2)), min(20000, fs[k] * 2**(q / 2))) * w
    return y
NOTE = {'C': 0, 'Db': 1, 'D': 2, 'Eb': 3, 'E': 4, 'F': 5, 'F#': 6, 'G': 7, 'Ab': 8, 'A': 9, 'Bb': 10, 'B': 11}
def hz(s): return 440 * 2**((NOTE[s[:-1]] + 12 * (int(s[-1]) + 1) - 69) / 12)
# ---- wavetables: the same saw at rising brightness
TB = 4096; ph = np.arange(TB) / TB
def table(cut, tilt=1.0): h = np.arange(1, 220); a = h**-tilt * np.exp(-(h / cut)**1.5); w = (a[:, None] * np.sin(TAU * h[:, None] * ph)).sum(0); return np.append(w, w[0]) / np.sqrt((a**2).sum() / 2)
def osc(tab, phase): p = (phase % 1) * TB; i = p.astype(np.int32); f = p - i; return tab[i] * (1 - f) + tab[i + 1] * f
def pad(f, d, bright, a, r, nd=5, det=.0045, vib=0.):
    """ensemble of detuned voices; bright = [start, peak, end] cutoff in Hz"""
    t = T(d); e = env(d, a, r); cut = np.interp(t, [0, d * .45, d], bright); lv = np.geomspace(260, 9000, 5); tb = [table(max(1.1, c / f)) for c in lv]; q = np.clip(np.interp(np.log(cut), np.log(lv), np.arange(5)), 0, 3.999); out = np.zeros((len(t), 2)); k0, k1 = int(q.min()), int(np.ceil(q.max())) + 1
    for j in range(nd):
        c = (j / (nd - 1) * 2 - 1) if nd > 1 else 0; drift = 1 + det * c + .0012 * np.sin(TAU * (.11 + .07 * rng.random()) * t + rng.random() * 6.28); v = 1 + vib * .006 * np.sin(TAU * (5.1 + .3 * c) * t + rng.random() * 6) * ss(t, .4, 1.6); p = np.cumsum(f * drift * v) / SR + rng.random(); s = np.zeros(len(t))
        for k in range(k0, min(5, k1 + 1)): w = np.clip(1 - np.abs(q - k), 0, 1); s += osc(tb[k], p) * w
        out[:, 0] += s * np.sqrt((1 - c * .8) / 2); out[:, 1] += s * np.sqrt((1 + c * .8) / 2)
    return out * e[:, None] / nd**.5 * .5
def choir(f, d, a, r):
    """vowel-shaped ensemble, 'oo' opening to 'ah'"""
    x = pad(f, d, [2500, 6000, 3000], a, r, 5, .006, 1.); m = np.linspace(0, 1, len(x))[:, None]; oo = sum(g * band(x, c * .84, c * 1.19) for c, g in ((370, 1.), (800, .5), (2500, .12))); ah = sum(g * band(x, c * .86, c * 1.16) for c, g in ((730, 1.), (1100, .65), (2700, .25), (3400, .12))); w = np.sin(np.pi * m)**.7; return oo * (1 - w) + ah * w
def bell(f, d=4., b=1.): t = T(d); x = sum(g * np.sin(TAU * f * r * t + rng.random() * 6) * np.exp(-t * k) for r, g, k in ((1, 1, 1.3), (2.001, .35 * b, 2.2), (2.76, .28 * b, 3.4), (5.40, .16 * b, 6.), (8.93, .07 * b, 9.))); return x * ss(t, 0, .002) * (1 - ss(t, d - .3, d))
def piano(f, d=5., v=.6):
    t = T(d); x = np.zeros(len(t))
    for h in range(1, 14):
        fh = f * h * np.sqrt(1 + .00035 * h * h)
        if fh < 9000: x += h**-(1.75 - .7 * v) * np.sin(TAU * fh * t + rng.random() * 6.3) * (np.exp(-t * (.45 + .32 * h * (f / 300)**.5)) + .25 * np.exp(-t * .5))
    k = min(len(t), int(.02 * SR)); x[:k] += low(noise(k), 1800) * np.linspace(1, 0, k) * .25 * v; return x * ss(t, 0, .004) * (1 - ss(t, d - .5, d)) * .5
def boom(f0=78, f1=29, d=4.5, hit=.5): t = T(d); f = f1 + (f0 - f1) * np.exp(-t * 7); x = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t * 1.05) * ss(t, 0, .006); x = np.tanh(1.8 * x) * .75; n = low(noise(len(t)), 420) * np.exp(-t * 5) * 2.2 + band(noise(len(t)), 30, 120) * np.exp(-t * 1.4) * 1.2; return (x + hit * n) * (1 - ss(t, d - .6, d))
def riser(d, fa=200, fb=6500): t = T(d); return np.stack([sweep(noise(len(t)), fa, fb) for _ in range(2)], 1) * ((t / d)**3.2)[:, None]
def whoosh(d, fa=3500, fb=140): t = T(d); e = np.sin(np.pi * np.clip(t / d, 0, 1)**.55)**2; return np.stack([sweep(noise(len(t)), fa, fb) for _ in range(2)], 1) * e[:, None]
# ================= harmony: one chord per world =================
R = RV
CH = [(R['loop'] - DUR, R['butterfly'], ['D3', 'A3', 'E4', 'F#4', 'A4'], .55, [500, 1300, 900]),
      (R['butterfly'], R['meadow'], ['B2', 'F#3', 'D4', 'E4', 'A4'], .75, [700, 2200, 1200]),
      (R['meadow'], R['lake'], ['G2', 'D3', 'B3', 'F#4', 'A4'], .9, [800, 2800, 1500]),
      (R['lake'], R['blink'], ['E2', 'B2', 'G3', 'D4', 'F#4'], .8, [900, 1800, 600]),
      (R['blink'], R['eye'], ['C2', 'G2', 'E3', 'B3', 'F#4'], .72, [260, 900, 1400]),
      (R['eye'], R['turtle'], ['A1', 'E2', 'C3', 'G3', 'B3', 'E4'], .95, [500, 1500, 5200]),
      (R['turtle'], R['turtle'] + 4.6, ['D2', 'A2', 'D3', 'F#3', 'A3', 'E4'], 1.25, [3800, 5200, 2600]),
      (R['turtle'] + 4.6, R['turtle'] + 8.9, ['B1', 'F#2', 'D3', 'A3', 'D4', 'F#4'], 1.05, [2600, 3600, 2000]),
      (R['turtle'] + 8.9, R['drop'], ['G1', 'D2', 'B2', 'G3', 'A3', 'D4'], .9, [2200, 2600, 380]),
      (R['drop'], R['web'], ['Bb1', 'F2', 'D3', 'A3', 'C4', 'E4'], .62, [420, 1500, 900]),
      (R['web'], R['cosmos'], ['G1', 'D2', 'Bb2', 'F3', 'A3', 'D4'], .8, [700, 1800, 4800]),
      (R['cosmos'], R['cosmos'] + 5.0, ['D2', 'A2', 'D3', 'E3', 'A3', 'F#4'], 1.15, [3400, 4600, 2200]),
      (R['cosmos'] + 5.0, R['loop'], ['B1', 'F#2', 'D3', 'A3', 'C#4'.replace('C#', 'Db'), 'E4'], .95, [2000, 2400, 500])]
for a, b, ns, g, br in CH:
    d = b - a + 2.6
    for i, n in enumerate(ns): add(pad(hz(n), d, br, 1.4 if g < 1.1 else .5, 2.4), a - (.5 if g < 1.1 else .06), .085 * g * (1.25 if i == 0 else 1.), .5)
    f = hz(ns[0]); f = f / 2 if f > 70 else f; t = T(d); add(np.sin(TAU * f * t) * env(d, 1.2, 2.2) + .25 * np.sin(TAU * 2 * f * t) * env(d, 1.2, 2.2), a - .3, .13 * g, .05)
for a, d, ns, g in ((R['turtle'] - .1, 6.0, ['D4', 'A4', 'D5', 'F#5'], 1.), (R['turtle'] + 4.5, 5.6, ['D4', 'F#4', 'B4', 'F#5'], .75), (R['cosmos'] - .1, 6.4, ['D4', 'A4', 'E5', 'F#5'], 1.1), (R['cosmos'] + 5., 6.2, ['D4', 'F#4', 'Db5', 'F#5'], .8), (R['blink'] + .3, 5., ['G3', 'E4', 'F#4'], .5), (R['drop'], 5.2, ['A4', 'E5'], .35)):
    for n in ns: add(choir(hz(n), d, 1.1, 2.2), a, .16 * g, .75)
# low brass under the two biggest reveals
for a, ns in ((R['turtle'], ['D2', 'A2', 'D3', 'F#3']), (R['turtle'] + 4.6, ['B1', 'F#2', 'B2', 'D3']), (R['cosmos'], ['D2', 'A2', 'D3', 'A3'])):
    for n in ns: d = 5.2; t = T(d); x = pad(hz(n), d, [900, 2600, 500], .35, 2.6, 3, .003); add(x, a, .12, .45)
# ---- the thread that ties the worlds together: a small piano figure that slows as everything gets larger
MEL = [(0.8, 'F#5'), (1.6, 'E5'), (2.4, 'A4'), (4.4, 'D5'), (5.2, 'E5'), (6.0, 'F#5'), (6.8, 'A5'), (8.0, 'D5'), (9.2, 'F#5'), (10.4, 'E5'), (11.6, 'B4'), (12.8, 'D5'), (14.6, 'B5'), (15.8, 'A5'), (17.0, 'F#5'), (18.2, 'D5'), (19.6, 'G5'), (21.2, 'F#5'), (22.6, 'B4'), (27.7, 'E5'), (29.3, 'G5'), (30.9, 'B5'), (46.4, 'E6'), (47.4, 'D6'), (48.4, 'A5'), (49.6, 'C6'), (51.0, 'D6'), (52.4, 'A5'), (59.4, 'F#5'), (61.2, 'E5'), (63.0, 'Db5'), (64.6, 'D5')]
for t0, n in MEL: v = .5 + .15 * rng.random(); add(piano(hz(n), 5., v), t0 + rng.normal(0, .012), .15, .65, rng.uniform(-.25, .25)); add(piano(hz(n) / 2, 5., v * .7), t0 + .02, .07, .65, rng.uniform(-.25, .25))
# ostinato that builds into the turtle and into the cosmos
def ost(a, b, f):
    t, k = a, 0
    while t < b: ns = f(t); n = ns[[0, 2, 1, 3, 2, 4, 3, 1][k % 8] % len(ns)]; u = (t - a) / (b - a); add(piano(hz(n), 2.2, .35 + .3 * u), t, .045 + .085 * u, .5, .5 * np.sin(k * 1.7)); t += .25; k += 1
def chord(t): c = [x for x in CH if x[0] <= t][-1][2]; return [n[:-1] + str(int(n[-1]) + 1) for n in c][-5:]
ost(R['eye'], R['turtle'] - .1, chord); ost(R['turtle'], R['turtle'] + 8.7, chord); ost(R['web'], R['cosmos'] - .1, chord)
# ================= the reveals =================
for k, (g, rd) in dict(butterfly=(.35, 1.6), meadow=(.42, 2.2), lake=(.45, 2.0), blink=(.95, 1.2), eye=(.5, 1.8), turtle=(1.25, 3.4), drop=(.55, 1.6), web=(.5, 1.8), cosmos=(1.15, 3.0), loop=(.45, 2.2)).items():
    t0 = R[k]; add(boom(hit=.35 + .3 * g), t0, .50 * g, .35); add(riser(rd), t0 - rd, .30 * g**.8, .45); add(whoosh(3.2), t0 - .5, .22 * g**.7, .5)
# endless descent: a Shepard-Risset glissando falling six octaves over the film, and arriving exactly where it began
t = np.arange(N) / SR; sh = np.zeros((N, 2)); OCT = 9
for j in range(OCT): p = (j - t * 6 / DUR) % OCT; f = 24 * 2**p; w = np.exp(-((p - 3.6) / 1.5)**2); phs = np.cumsum(f) / SR; sh[:, 0] += w * np.sin(TAU * phs); sh[:, 1] += w * np.sin(TAU * phs + 1.1)
lvl = .35 + .65 * sum(np.exp(-(((t - R[k] + 1.2 + DUR / 2) % DUR - DUR / 2) / 1.6)**2) for k in ('meadow', 'turtle', 'cosmos', 'loop')); add(sh * lvl[:, None], 0, .014, .5)
# ================= places =================
def amb(x, pts):      # level automation, circular
    a = np.interp(t, [p[0] for p in pts], [p[1] for p in pts]); return x * a[:, None]
def loopnoise(lo, hi, tilt=0., seed=0):
    """noise that is itself periodic over the film"""
    r = np.random.default_rng(seed); fr = np.fft.rfftfreq(N, 1 / SR); m = 1 / (1 + (lo / np.maximum(fr, 1e-3))**4) / (1 + (fr / hi)**4) * np.maximum(fr / 300, .05)**tilt; o = np.stack([np.fft.irfft(m * np.exp(1j * r.uniform(0, TAU, len(fr))), N) for _ in range(2)], 1); return o / o.std()
def slow(seed, rate, lo=.3, hi=1.): r = np.random.default_rng(seed); n = int(DUR * rate); k = r.uniform(lo, hi, n); k = np.append(k, k[0]); from scipy.interpolate import CubicSpline; return np.clip(CubicSpline(np.linspace(0, DUR, n + 1), k, bc_type='periodic')(t), 0, 1.4)[:, None]
air = loopnoise(120, 900, -.6, 1) * slow(1, .35); add(amb(air, [(0, .25), (7, .3), (14, .8), (19, .7), (27, .7), (31, 1.2), (35, 2.2), (43, 1.8), (45.2, .25), (47, .3), (54, .1), (64, .1), (66, .25)]), 0, .040, .2)
gust = loopnoise(300, 2600, -.3, 2) * slow(5, .8, 0, 1)**2; add(amb(gust, [(0, .1), (12, .3), (17, .9), (23, .4), (24, 1.2), (27, .6), (32, 1.2), (36, 1.8), (43, 1.2), (45.2, .05), (66, .1)]), 0, .022, .25)
ins = np.zeros((N, 2))
for q in range(7): c = rng.uniform(3900, 6800); rt = rng.uniform(17, 34); ch = (np.sin(TAU * np.round(rt * DUR) / DUR * t + rng.random() * 6) > .1) * (np.sin(TAU * np.round(rng.uniform(.4, 1.3) * DUR) / DUR * t + rng.random() * 6) > rng.uniform(-.6, .2)); s = low(np.sin(TAU * np.round(c * DUR) / DUR * t) * ch, 9000, 1); pn = rng.uniform(.1, .9); ins += np.stack([s * pn, s * (1 - pn)], 1)
add(amb(ins, [(0, .1), (6, .5), (10, 1.), (17, .7), (20, .15), (23, 0), (46.2, 0), (47.5, .35), (50, .3), (53, 0), (66, .1)]), 0, .0055, .25)
water = loopnoise(500, 5200, .2, 9) * slow(3, 9., .2, 1.) ; add(amb(water, [(0, 0), (15.5, 0), (18.5, 1.), (22.5, .8), (27, .25), (30, .15), (34, 1.0), (40, .8), (44.8, .1), (45.6, 0), (66, 0)]), 0, .017, .3)
def drip(f0, d=.16): u = T(d); return np.sin(TAU * np.cumsum(f0 * (1 + 1.6 * (u / d)**2)) / SR) * np.exp(-u * 26) * ss(u, 0, .002)
for _ in range(60): add(drip(rng.uniform(380, 1500)), rng.uniform(17, 25.5), .035 * rng.random(), .4, rng.uniform(-.8, .8))
def chirp():
    b = rng.uniform(2400, 4300); parts = []
    for _ in range(rng.integers(2, 7)): d = rng.uniform(.05, .13); u = T(d); f = b * (1 + rng.uniform(-.25, .3) * (u / d) + .10 * np.sin(TAU * rng.uniform(18, 40) * u)); parts += [np.sin(TAU * np.cumsum(f) / SR) * np.sin(np.pi * u / d)**1.5, np.zeros(int(SR * rng.uniform(.02, .09)))]
    return np.concatenate(parts)
for _ in range(20): add(chirp(), rng.uniform(9.5, 22.4), .022 * rng.uniform(.3, 1), .6, rng.uniform(-.9, .9))
# wing beats, felt more than heard, following the animated wing
import math
wa = lambda x: .42 + .26 * math.sin(x * 1.9 + .6) + .10 * math.sin(x * 4.3)
q = np.arange(0, 14, .01); v = np.gradient([wa(x - TL.NA / 24) for x in q], q); fl = np.interp(t, q, np.abs(v), right=0.)[:, None]; add(loopnoise(60, 420, -.4, 21) * fl**1.6 * np.interp(t, [0, 1, 5, 9, 13.5], [.9, 1, .9, .45, 0])[:, None], 0, .085, .25)
# dry whisper of scales passing the lens
add(amb(loopnoise(3000, 11000, .1, 33) * slow(8, 14, 0, 1)**2, [(0, 1.), (4, .8), (7, .1), (8, 0), (62.5, 0), (66, 1.)]), 0, .008, .3)
# ---- it blinks: earth, timber and water moving at once
b0 = R['blink']; d = 4.6; u = T(d); shut = np.exp(-((u - 1.05) / .55)**2); opn = np.exp(-((u - 2.75) / .75)**2)
for sd in range(2): add(low(noise(len(u)), 95, 3) * (shut * 1.2 + opn), b0 - .2, 2.2, .25, -.4 + .8 * sd)
crk = np.zeros(len(u))
for _ in range(110): i = int(np.clip(rng.choice([rng.normal(.95, .35), rng.normal(2.6, .5)]), .05, d - .2) * SR); k = int(SR * rng.uniform(.004, .05)); crk[i:i + k] += noise(k) * np.exp(-np.arange(k) / k * 5) * rng.pareto(2.2) * .25
add(band(crk, 140, 2400), b0 - .2, .16, .5); add(np.stack([sweep(noise(len(u)), 900, 260) for _ in range(2)], 1) * (shut + .8 * opn)[:, None], b0 - .2, .20, .4)
add(low(noise(int(.5 * SR)), 700) * np.exp(-T(.5) * 11), b0 + 1.25, .5, .5)
# ---- the animal speaks
def call(d, base, path, g=1.):
    u = T(d); f = base * np.interp(u / d, np.linspace(0, 1, len(path)), path) * (1 + .012 * np.sin(TAU * 4.6 * u) * ss(u, .8, 2.)); p = np.cumsum(f) / SR; x = osc(table(26, .8), p) + .5 * osc(table(12, 1.), p * .5) + .35 * low(noise(len(u)), 500) * .5; w = np.interp(u / d, [0, .3, .65, 1], [0, 1, .55, 0])[:, None]; lo = sum(k * band(x, c * .8, c * 1.25) for c, k in ((210, 1.), (520, .5), (1100, .12))); hi = sum(k * band(x, c * .8, c * 1.25) for c, k in ((330, 1.), (880, .6), (1900, .16))); y = lo * (1 - w[:, 0]) + hi * w[:, 0] + .8 * low(x, 130); return np.tanh(y * 1.2) * env(d, .6, 1.5) * g
add(call(4.6, 73.4, [.70, 1.0, 1.52, 1.5, 1.18, .98, .74]), R['turtle'] + 1.9, .30, .7); add(call(4.2, 110, [.8, 1.0, 1.34, 1.12, .88], .5), R['turtle'] + 7.3, .15, .95, .6); add(call(3.2, 55, [.8, 1., .94, .7]), R['eye'] + 1.1, .22, .6)
# ---- out through the skin of a drop: the world above goes under water, then a single bright 'plink'
for k, (f, a) in enumerate(((620, 0.), (930, .10), (1480, .22))): add(drip(f, .30), R['drop'] + a, .30 / (k + 1)**.5, .8, .3 * (k - 1))
for n, a, g in (('A5', .02, 1.), ('E6', .16, .7), ('C7', .33, .35), ('A6', .8, .3)): add(bell(hz(n), 5., .8), R['drop'] + a, .10 * g, .85, rng.uniform(-.5, .5))
# every bead of the web answers
SC = [hz(n) for n in ('D6', 'F6', 'G6', 'A6', 'C7', 'D7', 'E7', 'A7')]
for _ in range(150): a = R['drop'] + 1.4 + 9.5 * rng.beta(2.2, 1.7); add(bell(SC[rng.integers(8)] * (1 if rng.random() < .7 else .5), 2.2, .5), a, .015 * rng.uniform(.3, 1.), .85, rng.uniform(-1, 1))
SC2 = [hz(n) for n in ('D6', 'E6', 'F#6', 'A6', 'B6', 'E7', 'F#7')]
for _ in range(120): a = R['cosmos'] + rng.uniform(0, 11.5); add(bell(SC2[rng.integers(7)], 3., .25), a, .010 * rng.uniform(.2, 1.), .95, rng.uniform(-1, 1))
for f, g in ((36.71, 1.), (55., .5), (73.42, .35)): d = 13.; u = T(d); add(np.stack([np.sin(TAU * f * u), np.sin(TAU * (f + .13) * u + .8)], 1) * (env(d, .8, 4.) * (.8 + .2 * np.sin(TAU * .21 * u)))[:, None], R['cosmos'], .12 * g, .1)
# ================= space and mix =================
def ir(d, rt, seed):
    r = np.random.default_rng(seed); u = T(d); o = np.zeros((len(u), 2))
    for lo, hi, k in ((60, 300, 1.15), (300, 1200, 1.), (1200, 4000, .72), (4000, 11000, .42)): o += band(r.standard_normal((len(u), 2)), lo, hi) * np.exp(-6.9 * u / (rt * k))[:, None]
    p = int(.022 * SR); o = np.concatenate([np.zeros((p, 2)), o * ss(u, 0, .03)[:, None]])[:len(u)]; return o / np.sqrt((o**2).sum(0))
# muffle everything that belongs to the turtle's world just before we leave it
mf = np.interp(t, [R['drop'] - 2.4, R['drop'] - .5, R['drop'] - .05, R['drop'] + .02], [0, .9, 1, 0], left=0, right=0)[:, None]; dry = dry * (1 - mf) + low(dry, 380) * mf * 1.15; wet = wet * (1 - mf * .8)
I = ir(6.5, 5.2, 1); K = np.fft.rfft(np.pad(I, ((0, N - len(I)), (0, 0))), axis=0); rev = np.fft.irfft(np.fft.rfft(wet, axis=0) * K, N, axis=0)
mix = dry + rev * .85; fr = np.fft.rfftfreq(N, 1 / SR)[:, None]; lf = np.log2(np.maximum(fr, 1))
eq = 10**((-4.5 / (1 + np.exp((lf - np.log2(75)) * 4)) - 3.0 * np.exp(-((lf - np.log2(230)) / .8)**2) + 5.0 / (1 + np.exp(-(lf - np.log2(1900)) * 2.2)) + 2.0 / (1 + np.exp(-(lf - np.log2(7000)) * 3))) / 20) / (1 + (24 / np.maximum(fr, .01))**6)
mix = np.fft.irfft(np.fft.rfft(mix, axis=0) * eq, N, axis=0)
# the shape of the whole film, with a held breath before the two largest reveals and the exit from the drop
g = np.interp(t, [0, 7.5, 14, 23, 24.5, 27.5, 31.5, 32.8, 38, 44, 45.7, 50, 53.4, 54.3, 60, 64, 66], [-5, -4, -2.5, -2.5, 0, -3, -2, 2., 1.5, -1, -4, -3.5, -2, 2., 0, -3, -5])
for k, dp, w in (('turtle', 11, .42), ('cosmos', 9, .42), ('blink', 7, .30), ('drop', 9, .30)): u = t - R[k]; g -= dp * ss(u, -w - .35, -w) * (1 - ss(u, -.05, .0))
mix *= 10**(g / 20)[:, None]
# light circular bus compression, then a soft ceiling
p = np.convolve(np.concatenate([(mix**2).mean(1)[-SR:], (mix**2).mean(1), (mix**2).mean(1)[:SR]])[::48], np.hanning(300) / np.hanning(300).sum(), 'same'); p = np.sqrt(np.interp(np.arange(N) / 48 + SR / 48, np.arange(len(p)), p)); ref = np.percentile(p, 70); mix *= np.minimum(1, ref / np.maximum(p, 1e-9))[:, None]**.30
mix /= np.percentile(np.abs(mix), 99.9); mix = np.tanh(mix * float(os.environ.get('DRIVE', .72))); mix *= .89 / np.abs(mix).max()
if __name__ == '__main__':
    o = (np.clip(mix, -1, 1) * 32767 + rng.uniform(-.5, .5, mix.shape)).astype('<i2')
    with wave.open(sys.argv[1], 'wb') as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(o.tobytes())
    print('score', DUR, 's  seam jump %.4f' % np.abs(mix[0] - mix[-1]).max())
