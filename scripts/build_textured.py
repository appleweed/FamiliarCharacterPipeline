"""Build the textured GNM-topology head as a GLB with the 52 ARKit shapes.

blender -b --factory-startup --python build_textured.py -- <warped.npz> <texture_dir> <out.glb> [--unlit]
"""
import bpy, sys, os
import numpy as np
a = sys.argv[sys.argv.index('--') + 1:]; wp, td, dst = a[0], a[1], a[2]; unlit = '--unlit' in a
w = np.load(wp, allow_pickle=True); u = np.load(os.path.join(td, 'uv.npz'))
V = w['gnm_vertices_world']; F = w['gnm_faces']; vm = w['vertex_material']; keep = u['keep']; TUV = u['triangle_uvs']; TILE = u['tiles']
bpy.ops.wm.read_factory_settings(use_empty=True)
idx = np.where(keep)[0]; me = bpy.data.meshes.new('Head'); me.from_pydata(V.tolist(), [], F[idx].tolist()); me.update()
ob = bpy.data.objects.new('Head', me); bpy.context.scene.collection.objects.link(ob)
def mat(name, image=None, rgb=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); b.inputs['Roughness'].default_value = 0.6
    if image:
        t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(os.path.join(td, image)); m.node_tree.links.new(t.outputs['Color'], b.inputs['Base Color'])
        if unlit: m.node_tree.links.new(t.outputs['Color'], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = 1.0; b.inputs['Base Color'].default_value = (0, 0, 0, 1); m.node_tree.links.remove(next(l for l in m.node_tree.links if l.to_socket == b.inputs['Base Color']))
    else: b.inputs['Base Color'].default_value = (*rgb, 1)
    me.materials.append(m)
DEBUG = '--debug-lining' in a
mat('skin', 'skin.png'); mat('eye_l', 'eye_l.png'); mat('eye_r', 'eye_r.png'); mat('teeth', rgb=(0.9, 0.88, 0.8)); mat('gums', rgb=(0.6, 0.25, 0.25))
uvl = me.uv_layers.new(name='UVMap')
for p in me.polygons:
    p.use_smooth = True; t = idx[p.index]; tile = int(TILE[t]); f = F[t]
    if DEBUG and tile == 1001 and (w['group_mouth_sock'][f] & ~w['group_skin_exterior'][f]).all(): p.material_index = 4; continue
    p.material_index = 0 if tile == 1001 else 1 if tile == 1002 else 2 if tile == 1004 else (3 if vm[f].min() == 4 else 4)
    for li in p.loop_indices:
        k = int(np.where(f == me.loops[li].vertex_index)[0][0]); uvl.data[li].uv = (float(TUV[t, k, 0]), float(TUV[t, k, 1]))
names = [str(n) for n in w['shape_names']]; ob.shape_key_add(name='Basis', from_mix=False)
for an in [str(n) for n in w['arkit_names']]:
    k = ob.shape_key_add(name=an, from_mix=False); k.value = 0.0
    k.data.foreach_set('co', (V + w['shape_offsets'][names.index(an)]).astype(np.float32).ravel())
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_morph=True, export_morph_normal=False, export_animations=False, export_yup=True)
print('WROTE', dst)
