"""Replace the face shape keys of a GLB character with the transferred ones and export a new GLB.
blender -b --factory-startup --python apply_shapes.py -- <glb> <original_shapes.npz> <out.glb>"""
import bpy, sys
import numpy as np
a = sys.argv[sys.argv.index('--') + 1:]
d = np.load(a[1]); names = [str(n) for n in d['names']]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=a[0])
for o in bpy.data.objects:
    if o.type == 'MESH' and len(o.data.materials) == 0: bpy.data.objects.remove(o, do_unlink=True)   # importer's bone shapes
for oname in d.files:
    if oname == 'names': continue
    o = bpy.data.objects[oname]; D = d[oname]; Rinv = np.linalg.inv(np.array(o.matrix_world)[:3, :3])
    old = [k.name for k in o.data.shape_keys.key_blocks[1:]] if o.data.shape_keys else []
    if o.data.shape_keys:
        for k in list(o.data.shape_keys.key_blocks)[::-1]: o.shape_key_remove(k)
    o.shape_key_add(name='Basis', from_mix=False); n = len(o.data.vertices)
    co = np.empty(n * 3); o.data.vertices.foreach_get('co', co); co = co.reshape(-1, 3); made = 0
    for i, nm in enumerate(names):
        loc = D[i] @ Rinv.T
        if np.abs(loc).max() < 1e-6 and nm not in old: continue      # this part does not move for this shape
        k = o.shape_key_add(name=nm, from_mix=False); k.value = 0.0; k.data.foreach_set('co', (co + loc).ravel()); made += 1
    print('KEYS', oname, 'had', len(old), 'now', made, 'lost', sorted(set(old) - set(names))[:8])
bpy.ops.export_scene.gltf(filepath=a[2], export_format='GLB', export_morph=True, export_morph_normal=False, export_animations=False, export_image_format='JPEG', export_yup=True)
print('WROTE', a[2])
