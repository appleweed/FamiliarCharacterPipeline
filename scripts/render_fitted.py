"""Render a fitted or warped head through the cameras saved by render_views.py.
blender -b --factory-startup --python render_fitted.py -- <mesh.npz> <cameras.json> <out_prefix> <views e.g. 0,3> [shape=weight ...]
mesh.npz: gnm_vertices_world, gnm_faces; optional vertex_material, shape_names, shape_offsets."""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Matrix
a = sys.argv[sys.argv.index('--') + 1:]
d = np.load(a[0]); cams = json.load(open(a[1]))['cameras']; prefix = a[2]
views = [int(v) for v in a[3].split(',')]
V = d['gnm_vertices_world'].astype(np.float64).copy(); F = d['gnm_faces']
for s in a[4:]:
    n, w = s.split('='); V += float(w) * d['shape_offsets'][list(d['shape_names']).index(n)]
bpy.ops.wm.read_factory_settings(use_empty=True)
if 'vertex_material' in d.files:
    F = F[~(d['vertex_material'][F] == 6).all(1)]            # drop the clear eye shell
me = bpy.data.meshes.new('gnm'); me.from_pydata(V.tolist(), [], F.tolist()); me.update()
for p in me.polygons: p.use_smooth = True
ob = bpy.data.objects.new('gnm', me); sc = bpy.context.scene; sc.collection.objects.link(ob)
COLS = [(0.50, 0.33, 0.25), (0.9, 0.9, 0.9), (0.1, 0.35, 0.6), (0.01, 0.01, 0.01), (0.9, 0.88, 0.8), (0.6, 0.25, 0.25)]
for i, c in enumerate(COLS):
    m = bpy.data.materials.new('m%d' % i); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value = (*c, 1); b.inputs['Roughness'].default_value = 0.6
    me.materials.append(m)
if 'vertex_material' in d.files:
    vm = d['vertex_material']
    for p in me.polygons: p.material_index = int(max(vm[v] for v in p.vertices)) if len(set(vm[v] for v in p.vertices)) == 1 else int(min(vm[v] for v in p.vertices))
sc.render.engine = 'BLENDER_EEVEE'
w = bpy.data.worlds.new('W'); w.use_nodes = True
bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (0.55, 0.57, 0.6, 1); sc.world = w
try: sc.view_settings.view_transform = 'Standard'
except TypeError: pass
for nm, e, rot in (('K1', 2.5, (60, 0, -25)), ('K2', 1.2, (65, 0, 35))):
    l = bpy.data.lights.new(nm, 'SUN'); l.energy = e; o = bpy.data.objects.new(nm, l); o.rotation_euler = [math.radians(x) for x in rot]; sc.collection.objects.link(o)
cd = bpy.data.cameras.new('C'); cam = bpy.data.objects.new('C', cd); sc.collection.objects.link(cam); sc.camera = cam
flip = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))
for i in views:
    c = cams[i]; sc.render.resolution_x = c['width']; sc.render.resolution_y = c['height']
    cd.sensor_width = 36.0; cd.lens = c['fx'] / c['width'] * 36.0
    cam.matrix_world = (flip @ Matrix(c['world_to_camera'])).inverted()
    sc.render.filepath = '%s_%02d.png' % (prefix, i); bpy.ops.render.render(write_still=True)
print('DONE')
