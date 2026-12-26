from common import *
import world as WD, spring as SP, os
def setup(sc, fr, preview):
    ob = WD.build(fr, os.environ.get('TURTLE', 'turtle.npz'), preview); cam = camera(sc, (.02, 4e5)); sc.cycles.max_bounces = 4; sc.cycles.transparent_max_bounces = 12
    ob['sun'] = sun(SP.SUN_E, 4.8, SP.SUN_COL, .012); ob['cam'] = cam; sc.render.film_transparent = True; ob['up'] = None; return ob
def frame(sc, ob, f):
    WD.pose(ob, f); e, t, up, lens, foc, fst = WD.camera_at(f); cam = ob['cam']; cam.data.dof.use_dof = False; look(cam, e, t, up, lens, foc, fst)
    cam.data.clip_start = max(.01, foc * .02); w = smooth(f / WD.FPS, 9.5, 13); u = np.array([0, 0, 1.]) * (1 - w) + WD.TUP * w; u /= np.linalg.norm(u)
    if ob['up'] is None or np.linalg.norm(ob['up'] - u) > .0015: SP.sky_nodes(sc, u, SP.SUN_E, .85); ob['up'] = u
