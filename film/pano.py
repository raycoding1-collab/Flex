"""Equirectangular panorama from the hero flower's position (hero hidden) used to light shot A."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *; import world as WD, spring as SP
out, w, spp = sys.argv[-3], int(sys.argv[-2]), int(sys.argv[-1])
sc = reset(); setup_render(sc, w, w // 2, spp, bounces=3, passes=False); sc.cycles.use_adaptive_sampling = True
ob = WD.build([0], os.environ.get('TURTLE', 'turtle.npz'), True); SP.sky_nodes(sc, (0, 0, 1.), SP.SUN_E, .85); sun(SP.SUN_E, 4.8, SP.SUN_COL, .012)
root, bf = WD.HERO
def hide(o):
    o.hide_render = True
    for c in o.children: hide(c)
hide(root); ob['birds'].hide_render = True
cd = bpy.data.cameras.new('p'); cd.type = 'PANO'; cd.panorama_type = 'EQUIRECTANGULAR'; cam = link(bpy.data.objects.new('p', cd)); sc.camera = cam
cam.location = root.location + Vector((0, 0, .03)); cam.rotation_euler = (math.pi / 2, 0, -math.pi / 2); cd.clip_start = .12
render(sc, out, True)
