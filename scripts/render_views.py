"""Render a character head from several known cameras, and save the cameras and the head surface.

blender -b --factory-startup --python render_views.py -- <glb> <out_dir> [--bare] [--head NAME]
Writes view_XX.png, cameras.json (OpenCV convention, world = Blender world in metres) and head.npz.
"""
import bpy, sys, os, math, json
import numpy as np
from mathutils import Vector, Matrix

args = sys.argv[sys.argv.index('--') + 1:]
src, out = args[0], args[1]
bare = '--bare' in args
head_name = args[args.index('--head') + 1] if '--head' in args else None
opt = lambda k, d: float(args[args.index(k) + 1]) if k in args else d
RES = int(opt('--res', 1024)); ZOOM = opt('--zoom', 1.0); CZ = opt('--centre', 0.50)   # closer, larger views give the eyes enough pixels for texture
VIEWS = [(0, 0), (-25, 0), (25, 0), (-50, 0), (50, 0), (0, 18), (0, -18), (-35, 12), (35, 12)]  # yaw, pitch in degrees
if '--around' in args: VIEWS += [(90, 0), (-90, 0), (130, 0), (-130, 0), (180, 0), (180, 40), (0, 60), (0, -40)]   # sides, back and crown, for texture only: the first nine stay as they are
FACE_PARTS = ('head', 'eye', 'brow', 'lash', 'gum', 'teeth', 'tongue')

os.makedirs(out, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
sc = bpy.context.scene
meshes = [o for o in sc.objects if o.type == 'MESH']
for o in meshes:
    if len(o.data.materials) == 0:
        o.hide_render = True  # bone display shapes from the importer
head = bpy.data.objects[head_name] if head_name else max(
    (o for o in meshes if o.data.shape_keys), key=lambda o: len(o.data.shape_keys.key_blocks))
if bare:
    for o in meshes:
        if not any(p in o.name.lower() for p in FACE_PARTS):
            o.hide_render = True

dg = bpy.context.evaluated_depsgraph_get()
ev = head.evaluated_get(dg)
me = ev.to_mesh()
me.calc_loop_triangles()
V = np.array([head.matrix_world @ v.co for v in me.vertices], dtype=np.float64)
F = np.array([t.vertices[:] for t in me.loop_triangles], dtype=np.int32)
ev.to_mesh_clear()
np.savez(os.path.join(out, 'head.npz'), vertices=V, faces=F)

# Face centre: front half of the head, between chin and crown.
lo, hi = V.min(0), V.max(0)
size = float(hi[2] - lo[2])
centre = Vector((0.0, float(lo[1] + (hi[1] - lo[1]) * 0.35), float(lo[2] + size * CZ)))
# With eyeballs present, frame on them: a head is about 3.6 times as tall as its eyes are apart, bust or no bust
eye_objs = [o for o in meshes if 'eye' in o.name.lower() and not any(k in o.name.lower() for k in ('brow', 'lash', 'dot'))]
if eye_objs:
    E = np.array([o.matrix_world @ v.co for o in eye_objs for v in o.data.vertices])
    if (E[:, 0] > 0).any() and (E[:, 0] < 0).any():
        apart = E[E[:, 0] > 0][:, 0].mean() - E[E[:, 0] < 0][:, 0].mean()
        size = float(3.6 * apart); centre = Vector((0.0, float(E[:, 1].mean()), float(E[:, 2].mean() - 0.1 * size)))

sc.render.engine = 'BLENDER_EEVEE'
sc.render.resolution_x = sc.render.resolution_y = RES
sc.render.film_transparent = False
w = bpy.data.worlds.new('W'); w.use_nodes = True
bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND')
bg.inputs[0].default_value = (0.55, 0.57, 0.6, 1); bg.inputs[1].default_value = 0.9
sc.world = w
try:
    sc.view_settings.view_transform = 'Standard'
except TypeError:
    pass
FLAT = '--flat' in args
if FLAT:
    # For texture: the colours as painted, with no light or shade added. Lit views bake the lamps into the texture
    # (the back of a head comes out darker than its face).
    bg.inputs[1].default_value = 1.0
    for m_ in bpy.data.materials:
        if not m_.use_nodes: continue
        b_ = next((n for n in m_.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None); o_ = next((n for n in m_.node_tree.nodes if n.type == 'OUTPUT_MATERIAL'), None)
        if not b_ or not o_ or not b_.inputs['Base Color'].links: continue
        e_ = m_.node_tree.nodes.new('ShaderNodeEmission'); m_.node_tree.links.new(b_.inputs['Base Color'].links[0].from_socket, e_.inputs['Color']); m_.node_tree.links.new(e_.outputs[0], o_.inputs['Surface'])
for nm, e, rot in () if FLAT else (('K1', 2.5, (60, 0, -25)), ('K2', 1.2, (65, 0, 35)), ('K3', 0.6, (50, 0, 160))):
    d = bpy.data.lights.new(nm, 'SUN'); d.energy = e
    ob = bpy.data.objects.new(nm, d); ob.rotation_euler = [math.radians(a) for a in rot]
    sc.collection.objects.link(ob)

cd = bpy.data.cameras.new('C'); cam = bpy.data.objects.new('C', cd)
sc.collection.objects.link(cam); sc.camera = cam
cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36.0; cd.lens = 85.0
dist = size * 1.9 / (36.0 / 85.0) / ZOOM  # head fills a bit over half the frame height
cd.clip_start = 0.05; cd.clip_end = 100
f_px = cd.lens / cd.sensor_width * RES
flip = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))  # Blender camera -> OpenCV camera

cams = []
for i, (yaw, pitch) in enumerate(VIEWS):
    y, p = math.radians(yaw), math.radians(pitch)
    d = Vector((math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), math.sin(p)))
    cam.location = centre + d * dist
    cam.rotation_euler = (centre - cam.location).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    name = 'view_%02d.png' % i
    sc.render.filepath = os.path.join(out, name)
    bpy.ops.render.render(write_still=True)
    w2c = flip @ cam.matrix_world.inverted()
    cams.append({'image': name, 'yaw': yaw, 'pitch': pitch, 'fx': f_px, 'fy': f_px, 'cx': RES / 2, 'cy': RES / 2,
                 'width': RES, 'height': RES, 'world_to_camera': [list(r) for r in w2c]})
json.dump({'source': src, 'head_object': head.name, 'bare': bare, 'cameras': cams}, open(os.path.join(out, 'cameras.json'), 'w'), indent=1)
json.dump({'face_height': size}, open(os.path.join(out, 'frame.json'), 'w'))
print('DONE', head.name, len(V), 'verts', 'head height %.3f' % size, 'distance %.2f' % dist)
