"""Render a GLB character's face through cameras saved by render_views.py, with shape keys set.
blender -b --factory-startup --python render_glb.py -- <glb> <cameras.json> <out_prefix> <views e.g. 0,3> [--bare] [shape=weight ...]"""
import bpy, sys, json, math
from mathutils import Matrix
a = sys.argv[sys.argv.index('--') + 1:]
bare = '--bare' in a; a = [x for x in a if x != '--bare']
cams = json.load(open(a[1]))['cameras']; views = [int(v) for v in a[3].split(',')]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=a[0])
sc = bpy.context.scene
for o in sc.objects:
    if o.type != 'MESH': continue
    if len(o.data.materials) == 0 or (bare and not any(p in o.name.lower() for p in ('head', 'eye', 'brow', 'lash', 'gum', 'teeth', 'tongue'))): o.hide_render = True
    if o.data.shape_keys:
        for s in a[4:]:
            n, w = s.split('='); k = o.data.shape_keys.key_blocks.get(n)
            if k: k.value = float(w)
sc.render.engine = 'BLENDER_EEVEE'
w = bpy.data.worlds.new('W'); w.use_nodes = True
bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (0.55, 0.57, 0.6, 1); bg.inputs[1].default_value = 0.9; sc.world = w
try: sc.view_settings.view_transform = 'Standard'
except TypeError: pass
for nm, e, rot in (('K1', 2.5, (60, 0, -25)), ('K2', 1.2, (65, 0, 35)), ('K3', 0.6, (50, 0, 160))):
    l = bpy.data.lights.new(nm, 'SUN'); l.energy = e; o = bpy.data.objects.new(nm, l); o.rotation_euler = [math.radians(x) for x in rot]; sc.collection.objects.link(o)
cd = bpy.data.cameras.new('C'); cam = bpy.data.objects.new('C', cd); sc.collection.objects.link(cam); sc.camera = cam
flip = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))
for i in views:
    c = cams[i]; sc.render.resolution_x = c['width']; sc.render.resolution_y = c['height']
    cd.sensor_width = 36.0; cd.lens = c['fx'] / c['width'] * 36.0
    cam.matrix_world = (flip @ Matrix(c['world_to_camera'])).inverted()
    sc.render.filepath = '%s_%02d.png' % (a[2], i); bpy.ops.render.render(write_still=True)
print('DONE')
