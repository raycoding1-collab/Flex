import bpy, time, sys, os
out = sys.argv[-1]
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.samples = 64
sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
t = time.time()
sc.render.filepath = out
bpy.ops.render.render(write_still=True)
print("SMOKE seconds", round(time.time() - t, 1), "cpus", os.cpu_count())
