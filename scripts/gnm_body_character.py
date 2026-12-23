"""Build a character GLB from a prepared GNM Body fit: one mesh for body, head and hands, on the usual rig.

blender -b --factory-startup --python gnm_body_character.py -- <rig.blend> <char.npz> <skin_body.png> <out.glb> [--wear <character.glb>]

The rig file gives the armature (bone names, the way each bone points, the rest pose) and nothing else: its body is
removed. Each bone is moved, not turned, to the fitted model's joint, so clips made for the rig still apply.

--wear takes the clothes and hair from a character already built the present way (same rig, a body of the same shape:
the model was fitted to it). They keep their own weights and materials. Body faces they cover are removed, and where the
new body stands through a garment near its openings the garment is moved out to clear it.
"""
import bpy, bmesh, sys, os, json
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
a = sys.argv[sys.argv.index('--') + 1:]; blend, cp, skinp, dst = a[:4]; wear = a[a.index('--wear') + 1] if '--wear' in a else None
bpy.ops.wm.open_mainfile(filepath=blend); rig = bpy.data.objects['Armature']; c = np.load(cp, allow_pickle=True); rep = {}
for o in [o for o in bpy.data.objects if o.type == 'MESH']: bpy.data.objects.remove(o, do_unlink=True)

# ---- the rig: every bone to its joint
jp = {str(n): np.array(p) for n, p in zip(c['joint_names'], c['joint_pos'])}
bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT'); moved = []
for b in rig.data.edit_bones: b.use_connect = False
inv = np.array(rig.matrix_world.inverted())
for b in rig.data.edit_bones:
    if b.name not in jp: continue
    d = Vector(inv[:3, :3] @ jp[b.name] + inv[:3, 3]) - b.head; moved.append(d.length); b.head += d; b.tail += d
bpy.ops.object.mode_set(mode='OBJECT')
rep['bones_moved_mm'] = {'median': round(float(np.median(moved)) * 1000, 1), 'max': round(float(max(moved)) * 1000, 1)}

# ---- the mesh
V = c['V']; F = c['F']; UV = c['UV']; MAT = c['MAT']; faces = [[int(x) for x in f if x >= 0] for f in F]
me = bpy.data.meshes.new('Body'); me.from_pydata(V.tolist(), [], faces); me.update(); ob = bpy.data.objects.new('Body', me); bpy.context.scene.collection.objects.link(ob)
for name, path in c['materials']:
    m = bpy.data.materials.new(str(name)); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); b.inputs['Roughness'].default_value = 1.0 if name == 'mouth' else 0.6
    tx = m.node_tree.nodes.new('ShaderNodeTexImage'); tx.image = bpy.data.images.load(skinp if name == 'skin' else str(path)); m.node_tree.links.new(tx.outputs['Color'], b.inputs['Base Color']); me.materials.append(m)
uvl = me.uv_layers.new(name='UVMap')
for p in me.polygons:
    p.use_smooth = True; p.material_index = int(MAT[p.index]); f = faces[p.index]
    for li in p.loop_indices:
        k = f.index(me.loops[li].vertex_index); uvl.data[li].uv = (float(UV[p.index, k, 0]), float(UV[p.index, k, 1]))
WB = c['WB']; bones = [str(b) for b in c['bones']]
for bi, b in enumerate(bones):
    g = ob.vertex_groups.new(name=b)
    for i in np.where(WB[bi] > 1e-4)[0]: g.add([int(i)], float(WB[bi, i]), 'REPLACE')
ob.parent = rig; md = ob.modifiers.new('Armature', 'ARMATURE'); md.object = rig

# ---- what it wears
gone = np.zeros(len(V), bool); worn = []
if wear:
    before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=wear); new = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()
    for o in new:
        if o.type == 'MESH' and o.name.startswith('Clothes_'):
            M = o.matrix_world.copy(); o.parent = None; o.matrix_world = M; o.data.transform(M); o.matrix_world.identity()
            for m_ in list(o.modifiers): o.modifiers.remove(m_)
            if o.data.shape_keys: o.shape_key_clear()
            o.parent = rig; m_ = o.modifiers.new('Armature', 'ARMATURE'); m_.object = rig; worn.append(o)
    for o in new:
        if o not in worn: bpy.data.objects.remove(o, do_unlink=True)
    me.update(); N = np.array([v.normal[:] for v in me.vertices]); btree = BVHTree.FromPolygons(V.tolist(), faces)
    garments = [o for o in worn if 'hair' not in o.name.lower()]; rep['wears'] = {}
    # 1. A garment vertex the new body stands through is moved out along the body's normal, to 3 mm clear; the moves are evened.
    for o in garments:
        gm = o.data; P = np.array([v.co[:] for v in gm.vertices]); move = np.zeros_like(P); n_in = 0
        for i, p_ in enumerate(P):
            hit = btree.find_nearest(Vector(p_), 0.03)
            if hit[0] is None: continue
            q, nrm = np.array(hit[0]), np.array(hit[1]); sd = float((p_ - q) @ nrm)
            if sd < 0.003: move[i] = nrm * (0.003 - sd); n_in += 1
        nb = [[] for _ in P]
        for e in gm.edges: nb[e.vertices[0]].append(e.vertices[1]); nb[e.vertices[1]].append(e.vertices[0])
        for _ in range(3): move = np.array([np.maximum(np.abs(move[i]), np.abs(0.5 * move[i] + 0.5 * move[n_].mean(0))) * np.sign(move[i] + move[n_].mean(0) + 1e-12) if n_ else move[i] for i, n_ in enumerate(nb)])
        for v, m_ in zip(gm.vertices, move): v.co = Vector(P[v.index] + m_)
        gm.update(); rep['wears'][o.name] = {'vertices': len(P), 'moved_clear_of_the_body': n_in, 'largest_move_mm': round(float(np.linalg.norm(move, axis=1).max()) * 1000, 1)}
    # 2. Body vertices under a garment: a ray out along the normal meets cloth within 5 cm. Those well inside the covered
    # part go; three rings next to any uncovered skin stay, so nothing is cut where a sleeve or a collar ends.
    trees = []
    for o in garments: o.data.calc_loop_triangles(); trees.append(BVHTree.FromPolygons([v.co[:] for v in o.data.vertices], [t.vertices[:] for t in o.data.loop_triangles]))
    cov = np.zeros(len(V), bool)
    for i in range(len(V)):
        p_ = Vector(V[i]); n_ = Vector(N[i])
        if n_.length < 0.5: continue
        cov[i] = any(t.ray_cast(p_ + n_ * 0.0005, n_, 0.05)[0] is not None for t in trees)
    cov &= ~np.asarray(c['head_fixed'], bool)
    nbv = [[] for _ in range(len(V))]
    for e in me.edges: nbv[e.vertices[0]].append(e.vertices[1]); nbv[e.vertices[1]].append(e.vertices[0])
    # A seam where two pieces of cloth meet lets a ray through, and leaves a line of skin "uncovered" along a sleeve. Such
    # lines and specks are closed first: covered grows four rings, then shrinks four, which fills them and leaves real openings as they were.
    closed = cov.copy(); can = ~np.asarray(c['head_fixed'], bool)
    for _ in range(4): closed = np.array([closed[i] or any(closed[j] for j in nbv[i]) for i in range(len(V))]) & can
    for _ in range(4): closed = np.array([closed[i] and all(closed[j] for j in nbv[i]) for i in range(len(V))])
    closed |= cov; deep = closed.copy()
    for _ in range(3): deep = np.array([deep[i] and all(deep[j] for j in nbv[i]) for i in range(len(V))])
    gone = deep; rep['body_under_clothes'] = {'covered': int(cov.sum()), 'covered_after_closing_seams': int(closed.sum()), 'removed': int(gone.sum())}

# ---- shapes, then cut, then normals
ob.shape_key_add(name='Basis', from_mix=False)
for n, off in zip(c['shape_names'], c['shape_offsets']):
    k = ob.shape_key_add(name=str(n), from_mix=False); k.value = 0.0; k.data.foreach_set('co', (V + off).astype(np.float32).ravel())
bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); bm.faces.ensure_lookup_table()
bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(gone[v.index] for v in f.verts)], context='FACES')
bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS'); bm.to_mesh(me); bm.free(); me.update()
held = {tuple(np.round(V[i], 6)): n for i, n in zip(c['held'], c['held_normals'])}
cn = [held.get(tuple(np.round(np.array(v.co[:]), 6)), v.normal[:]) for v in me.vertices]; me.normals_split_custom_set_from_vertices([tuple(float(x) for x in n) for n in cn])
json.dump([[round(float(V[i][0]), 6), round(float(V[i][2]), 6), round(float(-V[i][1]), 6)] for i in c['held']], open(dst + '.hold_normals.json', 'w'))
bpy.ops.wm.save_as_mainfile(filepath=os.path.splitext(dst)[0] + '.blend')
bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_morph=True, export_morph_normal=True, export_animations=False, export_yup=True, export_skins=True,
                          export_image_format='JPEG', export_jpeg_quality=92, export_def_bones=False)
rep.update({'file': dst, 'mb': round(os.path.getsize(dst) / 1e6, 1), 'body_vertices': len(me.vertices), 'body_faces': len(me.polygons), 'shapes': len(c['shape_names']), 'bones': len(rig.data.bones), 'worn': [o.name for o in worn]})
json.dump(rep, open(os.path.splitext(dst)[0] + '.report.json', 'w'), indent=1); print('BUILT', json.dumps(rep))
