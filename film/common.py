"""Shared helpers: everything in this film is generated from code, nothing is imported."""
import math, numpy as np, os, sys, time
try:
    import bpy
    from mathutils import Vector, Matrix, Quaternion
except ImportError:   # geometry generators also run in plain python
    bpy = None

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)

# ------------------------------------------------------------------ scene
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.world = bpy.data.worlds.new('W')
    return sc

def setup_render(sc, w=1920, h=1080, spp=64, bounces=6, trans=8, passes=True, clamp=8.0, volume=False, adaptive=0.02):
    r = sc.render
    r.engine = 'CYCLES'; c = sc.cycles
    c.device = 'CPU'; c.samples = spp
    c.use_adaptive_sampling = adaptive > 0; c.adaptive_threshold = adaptive or .01; c.adaptive_min_samples = max(8, spp // 4)
    c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'
    c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'ACCURATE'
    try: c.denoising_quality = 'HIGH'
    except Exception: pass
    c.max_bounces = bounces; c.diffuse_bounces = min(3, bounces); c.glossy_bounces = min(4, bounces)
    c.transmission_bounces = trans; c.transparent_max_bounces = 24; c.volume_bounces = 0
    c.caustics_reflective = False; c.caustics_refractive = False
    c.sample_clamp_indirect = clamp; c.sample_clamp_direct = 0
    c.blur_glossy = 0.5
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.film_transparent = False; r.use_persistent_data = True; r.use_motion_blur = False
    r.fps = 24
    sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'
    sc.sequencer_colorspace_settings.name = 'sRGB' if hasattr(sc, 'sequencer_colorspace_settings') else None
    vl = sc.view_layers[0]
    vl.use_pass_z = True
    if passes: vl.use_pass_vector = True
    return sc

def render(sc, path, exr=False):
    s = sc.render.image_settings
    if exr:
        try: s.media_type = 'MULTI_LAYER_IMAGE'
        except Exception: pass
        s.file_format = 'OPEN_EXR_MULTILAYER'; s.color_depth = '16'; s.exr_codec = 'DWAA'; s.use_exr_interleave = True   # one part, all passes
    else:
        s.file_format = 'PNG'; s.color_mode = 'RGB'; s.color_depth = '8'
    sc.render.filepath = path
    t = time.time(); bpy.ops.render.render(write_still=True)
    print('RENDERED %s %.1fs' % (path, time.time() - t), flush=True)

# ------------------------------------------------------------------ meshes
def link(ob, coll=None):
    (coll or bpy.context.scene.collection).objects.link(ob); return ob

def mesh(name, verts, faces, mat=None, smooth=True, attrs=None, uv=None, coll=None, do_link=True):
    """faces: (n,3)/(n,4) int array, or None for a point cloud mesh."""
    me = bpy.data.meshes.new(name)
    v = np.asarray(verts, np.float32)
    me.vertices.add(len(v)); me.vertices.foreach_set('co', v.ravel())
    if faces is not None and len(faces):
        f = np.asarray(faces, np.int32); k = f.shape[1]
        me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.ravel())
        me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, k, dtype=np.int32))
        me.update(calc_edges=True)
        me.polygons.foreach_set('use_smooth', np.full(len(f), smooth))
        if uv is not None:
            l = me.uv_layers.new(name='UVMap'); l.uv.foreach_set('vector', np.asarray(uv, np.float32)[f.ravel()].ravel())
    set_attrs(me, attrs)
    if mat: me.materials.append(mat)
    me.update()
    ob = bpy.data.objects.new(name, me)
    if do_link: link(ob, coll)
    return ob

def set_attrs(me, attrs):
    for k, a in (attrs or {}).items():
        a = np.asarray(a, np.float32)
        if a.ndim == 1:
            t, key, ty = a, 'value', 'FLOAT'
        elif a.shape[1] == 3: t, key, ty = a, 'vector', 'FLOAT_VECTOR'
        elif a.shape[1] == 4: t, key, ty = a, 'value', 'QUATERNION'
        at = me.attributes.get(k) or me.attributes.new(k, ty, 'POINT')
        at.data.foreach_set(key, t.ravel())

def grid_faces(nu, nv, wrap_u=False, wrap_v=False):
    iu = np.arange(nu if wrap_u else nu - 1); iv = np.arange(nv if wrap_v else nv - 1)
    I, J = np.meshgrid(iu, iv, indexing='ij'); I = I.ravel(); J = J.ravel()
    a = I * nv + J; b = ((I + 1) % nu) * nv + J; c = ((I + 1) % nu) * nv + (J + 1) % nv; d = I * nv + (J + 1) % nv
    return np.stack([a, b, c, d], 1)

def tube(points, radii, seg=8, closed_ends=True):
    P = np.asarray(points, float); R = np.broadcast_to(np.asarray(radii, float), (len(P),))
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    ref = np.array([0, 0, 1.0]) if abs(T[0, 2]) < .9 else np.array([1.0, 0, 0])
    N = np.zeros_like(P); n = np.cross(T[0], ref); n /= np.linalg.norm(n)
    for i in range(len(P)):
        n = n - T[i] * np.dot(n, T[i]); n /= np.linalg.norm(n) + 1e-12; N[i] = n
    B = np.cross(T, N); a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = P[:, None] + R[:, None, None] * (np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * B[:, None])
    return V.reshape(-1, 3), grid_faces(len(P), seg, wrap_v=True)

def join(parts):
    V, F, o = [], [], 0
    for v, f in parts:
        V.append(v); F.append(np.asarray(f) + o); o += len(v)
    return np.concatenate(V), np.concatenate(F)

def smoothpath(P, n):
    """Catmull-Rom through control points."""
    P = np.asarray(P, float); m = len(P)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    t = np.linspace(0, m - 1 - 1e-9, n); i = t.astype(int); f = (t - i)[:, None]
    p0, p1, p2, p3 = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
    return .5 * (2 * p1 + (p2 - p0) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f**2 + (3 * p1 - p0 - 3 * p2 + p3) * f**3)

# ------------------------------------------------------------------ instancing
def quat_from_axes(X, Y, Z):
    """Rotation quaternions (w,x,y,z) from orthonormal column axes."""
    M = np.stack([X, Y, Z], -1); m00, m11, m22 = M[:, 0, 0], M[:, 1, 1], M[:, 2, 2]
    q = np.empty((len(M), 4)); 
    q[:, 0] = np.sqrt(np.maximum(0, 1 + m00 + m11 + m22)) / 2
    q[:, 1] = np.copysign(np.sqrt(np.maximum(0, 1 + m00 - m11 - m22)) / 2, M[:, 2, 1] - M[:, 1, 2])
    q[:, 2] = np.copysign(np.sqrt(np.maximum(0, 1 - m00 + m11 - m22)) / 2, M[:, 0, 2] - M[:, 2, 0])
    q[:, 3] = np.copysign(np.sqrt(np.maximum(0, 1 - m00 - m11 + m22)) / 2, M[:, 1, 0] - M[:, 0, 1])
    return q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)

def align_z(N, yaw):
    """Quaternions turning +Z to N with a spin of yaw around it."""
    N = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
    ref = np.where(np.abs(N[:, 2:3]) < .95, [[0, 0, 1.0]], [[1.0, 0, 0]])
    X = np.cross(ref, N); X /= np.linalg.norm(X, axis=1, keepdims=True); Y = np.cross(N, X)
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    return quat_from_axes(c * X + s * Y, -s * X + c * Y, N)

_groups = {}
def scatter(name, pts, quat, scale, protos, pick=None, attrs=None, parent=None):
    """Instance prototype objects on points. protos: list of (unlinked) objects."""
    n = len(pts)
    a = {'rot': quat, 'scl': np.broadcast_to(scale, (n,)) if np.ndim(scale) < 2 else scale,
         'pick': (np.zeros(n) if pick is None else pick)}
    a.update(attrs or {})
    ob = mesh(name, pts, None, attrs=a)
    col = bpy.data.collections.new(name + '_protos')
    for i, p in enumerate(protos):
        p.name = '%s_%03d' % (name, i)
        if p.name not in col.objects: col.objects.link(p)
    vec = np.ndim(scale) == 2
    g = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N, L = g.nodes, g.links
    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')
    m2p = N.new('GeometryNodeMeshToPoints'); L.new(gi.outputs[0], m2p.inputs['Mesh'])
    iop = N.new('GeometryNodeInstanceOnPoints'); L.new(m2p.outputs[0], iop.inputs['Points'])
    ci = N.new('GeometryNodeCollectionInfo'); ci.inputs['Collection'].default_value = col
    ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True
    L.new(ci.outputs[0], iop.inputs['Instance']); iop.inputs['Pick Instance'].default_value = True
    def na(nm, ty):
        x = N.new('GeometryNodeInputNamedAttribute'); x.data_type = ty; x.inputs[0].default_value = nm
        return next(o for o in x.outputs if o.enabled and o.name == 'Attribute')
    f2i = N.new('FunctionNodeFloatToInt'); L.new(na('pick', 'FLOAT'), f2i.inputs[0]); L.new(f2i.outputs[0], iop.inputs['Instance Index'])
    L.new(na('rot', 'QUATERNION'), iop.inputs['Rotation'])
    L.new(na('scl', 'FLOAT_VECTOR' if vec else 'FLOAT'), iop.inputs['Scale'])
    L.new(iop.outputs[0], go.inputs[0])
    md = ob.modifiers.new('inst', 'NODES'); md.node_group = g
    if parent: ob.parent = parent
    return ob

def hair(name, roots, dirs, length, radius, mat, seg=5, curl=0.25, droop=0.0, seed=0, parent=None, attrs=None, tip=0.1):
    """Real hair curves. roots/dirs (n,3)."""
    rng = np.random.default_rng(seed); n = len(roots)
    t = np.linspace(0, 1, seg)
    L = np.broadcast_to(length, (n,)) * rng.uniform(.65, 1.15, n)
    side = rng.normal(size=(n, 3)); side -= dirs * (side * dirs).sum(1, keepdims=True); side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
    P = roots[:, None] + dirs[:, None] * (L[:, None] * t)[..., None] + side[:, None] * (curl * L[:, None] * t**2)[..., None]
    P[..., 2] -= droop * L[:, None] * t**2
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([seg] * n)
    cu.position_data.foreach_set('vector', P.astype(np.float32).ravel())
    r = (np.broadcast_to(radius, (n,))[:, None] * (1 - (1 - tip) * t**1.5)).astype(np.float32)
    at = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT'); at.data.foreach_set('value', r.ravel())
    for k, a in (attrs or {}).items():
        a = np.asarray(a, np.float32)
        x = cu.attributes.new(k, 'FLOAT_VECTOR' if a.ndim == 2 else 'FLOAT', 'CURVE'); x.data.foreach_set('vector' if a.ndim == 2 else 'value', a.ravel())
    cu.materials.append(mat)
    ob = link(bpy.data.objects.new(name, cu))
    if parent: ob.parent = parent
    return ob

# ------------------------------------------------------------------ materials
class NT:
    """Tiny shader-graph DSL."""
    def __init__(s, tree): s.t = tree; s.N = tree.nodes; s.L = tree.links
    def n(s, ty, inputs=None, out=0, **props):
        x = s.N.new(ty)
        for k, v in props.items(): setattr(x, k, v)
        for k, v in (inputs or {}).items():
            sock = x.inputs[k]
            s.put(sock, v)
        return x if out is None else x.outputs[out]
    def put(s, sock, v):
        if hasattr(v, 'is_output'): s.L.new(v, sock)
        elif isinstance(v, (tuple, list)) and hasattr(sock.default_value, '__len__') and len(sock.default_value) == 4 and len(v) == 3: sock.default_value = (*v, 1)
        else: sock.default_value = v
    def m(s, op, a, b=0.0, c=0.0, clamp=False):
        x = s.N.new('ShaderNodeMath'); x.operation = op; x.use_clamp = clamp
        for i, v in enumerate((a, b, c)): s.put(x.inputs[i], v)
        return x.outputs[0]
    def vm(s, op, a, b=(0, 0, 0), scale=None):
        x = s.N.new('ShaderNodeVectorMath'); x.operation = op; s.put(x.inputs[0], a)
        if op != 'SCALE': s.put(x.inputs[1], b)
        else: s.put(x.inputs['Scale'], scale)
        return x.outputs['Value'] if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else x.outputs[0]
    def ramp(s, f, stops, interp='LINEAR'):
        x = s.N.new('ShaderNodeValToRGB'); s.put(x.inputs[0], f); e = x.color_ramp; e.interpolation = interp
        while len(e.elements) < len(stops): e.elements.new(.5)
        for el, (p, c) in zip(e.elements, stops): el.position = p
        for el, (p, c) in zip(e.elements, stops):
            el.position = p; el.color = (*c, 1) if hasattr(c, '__len__') else (c, c, c, 1)
        return x.outputs[0]
    def mix(s, f, a, b, mode='MIX'):
        x = s.N.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.blend_type = mode
        I = [i for i in x.inputs if i.enabled]; s.put(I[0], f); s.put(I[1], a); s.put(I[2], b)
        return next(o for o in x.outputs if o.enabled)
    def map(s, v, a, b, c=0.0, d=1.0, smooth=False):
        x = s.N.new('ShaderNodeMapRange'); x.interpolation_type = 'SMOOTHSTEP' if smooth else 'LINEAR'
        for i, q in enumerate((v, a, b, c, d)): s.put(x.inputs[i], q)
        return x.outputs[0]
    def noise(s, vec=None, scale=5, detail=6, rough=.55, dist=0.0, color=False, dim='3D', w=None):
        i = {'Scale': scale, 'Detail': detail, 'Roughness': rough, 'Distortion': dist}
        x = s.N.new('ShaderNodeTexNoise'); x.noise_dimensions = dim
        if vec is not None: s.put(x.inputs['Vector'], vec)
        if w is not None: s.put(x.inputs['W'], w)
        for k, v in i.items(): s.put(x.inputs[k], v)
        return x.outputs[1 if color else 0]
    def voronoi(s, vec=None, scale=5, feature='F1', out=0, rand=1.0):
        x = s.N.new('ShaderNodeTexVoronoi'); x.feature = feature
        if vec is not None: s.put(x.inputs['Vector'], vec)
        s.put(x.inputs['Scale'], scale); s.put(x.inputs['Randomness'], rand)
        return x.outputs[out]
    def bump(s, h, strength=.5, dist=.01, normal=None):
        i = {'Height': h, 'Strength': strength, 'Distance': dist}
        if normal is not None: i['Normal'] = normal
        return s.n('ShaderNodeBump', i)
    def attr(s, name, inst=False, out='Fac'):
        x = s.N.new('ShaderNodeAttribute'); x.attribute_name = name; x.attribute_type = 'INSTANCER' if inst else 'GEOMETRY'
        return x.outputs[out]
    def geo(s, o): return s.n('ShaderNodeNewGeometry', out=o)
    def tc(s, o='Object'): return s.n('ShaderNodeTexCoord', out=o)
    def bsdf(s, **k):
        x = s.N.new('ShaderNodeBsdfPrincipled')
        for a, v in k.items(): s.put(x.inputs[a.replace('_', ' ')], v)
        return x.outputs[0]
    def out(s, surf=None, disp=None, vol=None):
        o = s.N.new('ShaderNodeOutputMaterial')
        if surf is not None: s.L.new(surf, o.inputs[0])
        if vol is not None: s.L.new(vol, o.inputs[1])
        if disp is not None: s.L.new(disp, o.inputs[2])

def material(name, fn, disp=None):
    m = bpy.data.materials.new(name)
    try: m.use_nodes = True
    except Exception: pass
    m.node_tree.nodes.clear(); fn(NT(m.node_tree))
    if disp: m.displacement_method = disp
    return m

def world_nodes(sc, fn):
    w = sc.world
    try: w.use_nodes = True
    except Exception: pass
    w.node_tree.nodes.clear(); fn(NT(w.node_tree)); return w

# ------------------------------------------------------------------ camera
def camera(sc, clip=(1e-3, 1e6)):
    cd = bpy.data.cameras.new('cam'); cd.sensor_width = 36; cd.clip_start, cd.clip_end = clip
    ob = link(bpy.data.objects.new('cam', cd)); sc.camera = ob; ob.rotation_mode = 'QUATERNION'
    return ob

def look_matrix(eye, target, up):
    e, t, u = (np.asarray(x, float) for x in (eye, target, up)); z = e - t; z /= np.linalg.norm(z); x = np.cross(u, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, e; return M

def look(cam, eye, target, up=(0, 0, 1), lens=None, focus=None, fstop=None):
    e, t, u = (np.asarray(x, float) for x in (eye, target, up))
    z = e - t; z /= np.linalg.norm(z); x = np.cross(u, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    M = Matrix(((x[0], y[0], z[0], e[0]), (x[1], y[1], z[1], e[1]), (x[2], y[2], z[2], e[2]), (0, 0, 0, 1)))
    cam.matrix_world = M
    if lens: cam.data.lens = lens
    if fstop:
        cam.data.dof.use_dof = True; cam.data.dof.aperture_fstop = fstop
        cam.data.dof.focus_distance = focus if focus else float(np.linalg.norm(e - t))
        cam.data.dof.aperture_blades = 0
    return M

def key_camera(cam, f):
    cam.keyframe_insert('location', frame=f); cam.keyframe_insert('rotation_quaternion', frame=f)
    cam.data.keyframe_insert('lens', frame=f)
    if cam.data.dof.use_dof:
        cam.data.dof.keyframe_insert('focus_distance', frame=f); cam.data.dof.keyframe_insert('aperture_fstop', frame=f)

def sun(direction, strength, color=(1, 1, 1), angle=.01):
    l = bpy.data.lights.new('sun', 'SUN'); l.energy = strength; l.color = color; l.angle = angle
    ob = link(bpy.data.objects.new('sun', l)); d = Vector(direction).normalized()
    ob.rotation_mode = 'QUATERNION'; ob.rotation_quaternion = d.to_track_quat('Z', 'Y'); return ob

def area(loc, target, size, power, color=(1, 1, 1)):
    l = bpy.data.lights.new('area', 'AREA'); l.energy = power; l.color = color; l.size = size
    ob = link(bpy.data.objects.new('area', l)); ob.location = loc; ob.rotation_mode = 'QUATERNION'
    ob.rotation_quaternion = (Vector(loc) - Vector(target)).to_track_quat('Z', 'Y'); return ob

def smooth(x, a=0., b=1.):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

from common_noise import vnoise, fbm
