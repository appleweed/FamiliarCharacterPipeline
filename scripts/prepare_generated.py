"""Ready a generated (Meshy/Tripo) head for the pipeline: one welded object, real-world size, a workable face count.

blender -b --factory-startup --python prepare_generated.py -- <in.glb> <out.glb> [--height 0.36] [--faces 200000] [--turn deg]
The model must end up facing -Y with Z up; --turn rotates it about Z if the generator faced it another way.
"""
import bpy, sys, math
import numpy as np
a = sys.argv[sys.argv.index('--') + 1:]; src, dst = a[0], a[1]
opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
height, faces, turn = opt('--height', 0.36), int(opt('--faces', 200000)), opt('--turn', 0.0)
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
ms = [o for o in bpy.data.objects if o.type == 'MESH']; bpy.ops.object.select_all(action='DESELECT')
for o in ms: o.select_set(True)
bpy.context.view_layer.objects.active = ms[0]
if len(ms) > 1: bpy.ops.object.join()
o = bpy.context.view_layer.objects.active; o.name = 'Head'
bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM'); bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.remove_doubles(threshold=1e-6); bpy.ops.object.mode_set(mode='OBJECT')
n0 = len(o.data.polygons)
if n0 > faces:
    m = o.modifiers.new('d', 'DECIMATE'); m.ratio = faces / n0; bpy.ops.object.modifier_apply(modifier='d')
V = np.array([v.co[:] for v in o.data.vertices]); s = height / np.ptp(V[:, 2]); c = (V.min(0) + V.max(0)) / 2
R = np.array([[math.cos(math.radians(turn)), -math.sin(math.radians(turn)), 0], [math.sin(math.radians(turn)), math.cos(math.radians(turn)), 0], [0, 0, 1]])
V = (V - c) @ R.T * s; V[:, 2] -= V[:, 2].min(); o.data.vertices.foreach_set('co', V.ravel()); o.data.update()
for p in o.data.polygons: p.use_smooth = True
print('PREPARED faces', n0, '->', len(o.data.polygons), 'verts', len(V), 'size', np.ptp(V, axis=0).round(3))
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_yup=True); print('WROTE', dst)
