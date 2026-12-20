import bpy, sys
import numpy as np
from mathutils import Vector
src = sys.argv[sys.argv.index('--') + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src) if src.lower().endswith('.fbx') else bpy.ops.import_scene.gltf(filepath=src)
for o in bpy.data.objects:
    if o.type != 'MESH': print('OBJ', o.type, o.name); continue
    V = np.array([o.matrix_world @ v.co for v in o.data.vertices]); nk = len(o.data.shape_keys.key_blocks) if o.data.shape_keys else 0
    print('MESH', o.name, len(V), 'keys', nk, V.min(0).round(3), V.max(0).round(3))
    if nk: print('  keys:', [k.name for k in o.data.shape_keys.key_blocks][:60])
    for i, m in enumerate(o.data.materials):
        idx = sorted({v for p in o.data.polygons if p.material_index == i for v in p.vertices}); P = V[idx]
        if len(P): print('  MAT', i, m.name if m else None, len(P), P.min(0).round(3), P.max(0).round(3))
    # connected pieces
    par = list(range(len(V)))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for e in o.data.edges: a, b = f(e.vertices[0]), f(e.vertices[1]); par[a] = b
    roots = {}
    for i in range(len(V)): roots.setdefault(f(i), []).append(i)
    for r, idx in sorted(roots.items(), key=lambda kv: -len(kv[1]))[:12]:
        P = V[idx]; print('  PIECE', len(idx), P.min(0).round(3), P.max(0).round(3))
