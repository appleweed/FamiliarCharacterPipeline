"""Save the eyeball vertices of a GLB character as eyes.npz beside head.npz.
blender -b --factory-startup --python export_parts.py -- <glb> <render_dir>"""
import bpy, sys, os
import numpy as np
a = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=a[0])
P = []
for o in bpy.data.objects:
    n = o.name.lower()
    if o.type == 'MESH' and 'eye' in n and not any(k in n for k in ('brow', 'lash', 'dot')):
        P += [list(o.matrix_world @ v.co) for v in o.data.vertices]; print('EYES', o.name, len(o.data.vertices))
np.savez(os.path.join(a[1], 'eyes.npz'), vertices=np.array(P))
