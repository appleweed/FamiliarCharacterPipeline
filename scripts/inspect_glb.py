import bpy, sys
from mathutils import Vector
src = sys.argv[sys.argv.index('--') + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
for o in bpy.data.objects:
    if o.type == 'MESH':
        pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
        lo = [round(min(p[i] for p in pts), 3) for i in range(3)]; hi = [round(max(p[i] for p in pts), 3) for i in range(3)]
        nk = len(o.data.shape_keys.key_blocks) if o.data.shape_keys else 0
        print('MESH', o.name, len(o.data.vertices), 'keys', nk, lo, hi, [m.name for m in o.data.materials])
    elif o.type == 'ARMATURE':
        for b in o.data.bones:
            if any(s in b.name.lower() for s in ('head', 'neck', 'eye', 'jaw')):
                print('BONE', b.name, [round(v, 3) for v in (o.matrix_world @ b.head_local)])
