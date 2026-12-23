"""Save a rig file's bare body and bones as arrays, for fit_gnm_body.py: blender -b --python gnm_body_targets.py -- <rig.blend> <out.npz>   (also writes <out.npz>.bones.json)"""
import bpy, sys, numpy as np, json
a = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.open_mainfile(filepath=a[0])
print('OBJECTS', [(o.name, o.type, len(o.data.vertices) if o.type=='MESH' else '') for o in bpy.data.objects])
b = bpy.data.objects['Body']; M = np.array(b.matrix_world)
V = np.array([v.co[:] for v in b.data.vertices]); V = V @ M[:3,:3].T + M[:3,3]
b.data.calc_loop_triangles(); F = np.array([t.vertices[:] for t in b.data.loop_triangles])
rig = bpy.data.objects['Armature']; bones = {x.name: [list(rig.matrix_world @ x.head_local), list(rig.matrix_world @ x.tail_local), x.parent.name if x.parent else None] for x in rig.data.bones}
np.savez(a[1], V=V, F=F); json.dump(bones, open(a[1] + '.bones.json', 'w'))
print('BODY', V.shape, F.shape, V.min(0), V.max(0), len(bones))
