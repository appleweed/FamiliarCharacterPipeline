"""Save the face parts of a GLB character (rest vertices, normals, existing shape keys), in world space.
blender -b --factory-startup --python export_original.py -- <glb> <out.npz>"""
import bpy, sys
import numpy as np
a = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=a[0])
PARTS = ('head', 'brow', 'lash', 'gum', 'teeth', 'tongue')
out = {}; names = []
for o in bpy.data.objects:
    if o.type != 'MESH' or not any(p in o.name.lower() for p in PARTS): continue
    M = np.array(o.matrix_world); R = M[:3, :3]; n = len(o.data.vertices)
    co = np.empty(n * 3); o.data.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    no = np.empty(n * 3); o.data.vertices.foreach_get('normal', no); no = no.reshape(-1, 3)
    out[o.name + '|co'] = co @ R.T + M[:3, 3]; out[o.name + '|normal'] = no @ np.linalg.inv(R)
    out[o.name + '|matrix'] = M; names.append(o.name)
    o.data.calc_loop_triangles(); out[o.name + '|faces'] = np.array([t.vertices[:] for t in o.data.loop_triangles], np.int32)
    if o.data.shape_keys:
        kb = o.data.shape_keys.key_blocks; kn = [k.name for k in kb[1:]]; D = np.zeros((len(kn), n, 3), np.float32)
        for i, k in enumerate(kb[1:]):
            c = np.empty(n * 3); k.data.foreach_get('co', c); D[i] = (c.reshape(-1, 3) - co) @ R.T
        out[o.name + '|key_names'] = np.array(kn); out[o.name + '|key_deltas'] = D
    print('PART', o.name, n, len(o.data.shape_keys.key_blocks) - 1 if o.data.shape_keys else 0)
out['objects'] = np.array(names)
np.savez_compressed(a[1], **out)
