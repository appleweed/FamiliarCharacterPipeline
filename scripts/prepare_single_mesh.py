"""Split a one-mesh head (skin, eyes, teeth, tongue, lashes all in one object) into named parts and save a GLB.

blender -b --factory-startup --python prepare_single_mesh.py -- <in.fbx|glb> <out.glb> [--texture image]
Parts are told apart by where they sit and how they are shaped; the names are the ones the other scripts look for.
The character must face -Y with Z up (Blender's front view), as FBX and glTF imports normally arrive.
"""
import bpy, sys
import numpy as np
a = sys.argv[sys.argv.index('--') + 1:]
src, dst = a[0], a[1]; tex = a[a.index('--texture') + 1] if '--texture' in a else None
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src) if src.lower().endswith('.fbx') else bpy.ops.import_scene.gltf(filepath=src)
meshes = [o for o in bpy.data.objects if o.type == 'MESH']
o = max(meshes, key=lambda m: len(m.data.vertices))
for m in list(o.modifiers): o.modifiers.remove(m)                # rest pose, no skeleton: this is a face-only test asset
M = o.matrix_world.copy(); o.parent = None
if o.data.shape_keys:
    Mn = np.array(M); n = len(o.data.vertices)
    for k in o.data.shape_keys.key_blocks:
        c = np.empty(n * 3); k.data.foreach_get('co', c); c = c.reshape(-1, 3) @ Mn[:3, :3].T + Mn[:3, 3]; k.data.foreach_set('co', c.ravel())
    c = np.empty(n * 3); o.data.shape_keys.key_blocks[0].data.foreach_get('co', c); o.data.vertices.foreach_set('co', c)
else:
    o.data.transform(M)
o.matrix_world.identity()
for x in list(bpy.data.objects):
    if x is not o: bpy.data.objects.remove(x, do_unlink=True)
bpy.context.view_layer.objects.active = o; o.select_set(True)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.separate(type='LOOSE'); bpy.ops.object.mode_set(mode='OBJECT')
pieces = [x for x in bpy.data.objects if x.type == 'MESH']
def box(x):
    V = np.array([v.co[:] for v in x.data.vertices]); return V.min(0), V.max(0), V.mean(0)
head = max(pieces, key=lambda x: len(x.data.vertices)); hlo, hhi, _ = box(head); hw = hhi[0] - hlo[0]
head.name = 'Head'; groups = {'Head': [head]}
rest = [x for x in pieces if x is not head]
info = {x: box(x) for x in rest}
from mathutils import kdtree
kd = kdtree.KDTree(len(head.data.vertices))
for i, v in enumerate(head.data.vertices): kd.insert(v.co, i)
kd.balance()
# loose scraps that lie wholly on the head's own vertices are skin: they stay with the head
scraps = [x for x in rest if all(kd.find(v.co)[2] < 1e-5 for v in x.data.vertices)]
groups['Head'] += scraps; rest = [x for x in rest if x not in scraps]
nv = lambda x: len(x.data.vertices)
# eyeballs: the largest round pieces off the centre line, one or more shells per side
round_side = [x for x in rest if abs(info[x][2][0]) > 0.04 * hw and nv(x) >= 40 and (info[x][1][2] - info[x][0][2]) > 0.6 * (info[x][1][0] - info[x][0][0])]
big = max(nv(x) for x in round_side); eyeballs = [x for x in round_side if nv(x) > 0.5 * big]
eye_z = np.mean([info[x][2][2] for x in eyeballs]); apart = abs(np.mean([info[x][2][0] for x in eyeballs if info[x][2][0] > 0]) - np.mean([info[x][2][0] for x in eyeballs if info[x][2][0] < 0]))
for x in rest:
    lo, hi, c = info[x]
    if c[2] > eye_z - 0.6 * apart:                                # eye zone
        kind = 'Eye' if x in eyeballs or any(np.all(lo >= info[e][0] - 1e-4) and np.all(hi <= info[e][1] + 1e-4) for e in eyeballs) else 'Lash'
        groups.setdefault('%s_%s' % (kind, 'L' if c[0] > 0 else 'R'), []).append(x)
mouth = [x for x in rest if info[x][2][2] <= eye_z - 0.6 * apart]
if mouth:
    centred = [x for x in mouth if abs(info[x][2][0]) < 0.01 * hw and nv(x) >= 30]
    tongue = min(centred, key=lambda x: info[x][1][0] - info[x][0][0]) if len(centred) >= 3 else None
    two = sorted([x for x in centred if x is not tongue], key=nv)[-2:]; cut = np.mean([info[x][2][2] for x in two]) if len(two) == 2 else -1e9
    for x in mouth:
        if x is tongue: groups['Tongue'] = [x]
        else: groups.setdefault('Teeth_upper' if info[x][2][2] > cut else 'Teeth_lower', []).append(x)
for name, objs in groups.items():
    bpy.ops.object.select_all(action='DESELECT')
    for x in objs: x.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1: bpy.ops.object.join()
    objs[0].name = name
    lo, hi, c = box(objs[0]); print('PART', name, len(objs[0].data.vertices), 'verts', 'pieces', len(objs), lo.round(3), hi.round(3))
# eyes become one object so the pipeline finds them by name
eyes = [bpy.data.objects[n] for n in ('Eye_L', 'Eye_R') if n in bpy.data.objects]
if tex:
    img = bpy.data.images.load(tex)
    for m in bpy.data.materials:
        m.use_nodes = True; b = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if b is None: continue
        if not any(l.to_socket == b.inputs['Base Color'] for l in m.node_tree.links):
            t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = img; m.node_tree.links.new(t.outputs['Color'], b.inputs['Base Color'])
        b.inputs['Roughness'].default_value = 0.7
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_morph=True, export_morph_normal=False, export_animations=False, export_yup=True)
print('WROTE', dst)
