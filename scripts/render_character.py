"""Stills of a character GLB: blender -b --factory-startup --python render_character.py -- <glb> <out prefix> [shape=value ...]
Writes <prefix>_full.png (front, three-quarter, back) views and <prefix>_neck.png close-ups."""
import bpy, sys, math
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; src, out = a[0], a[1]; shapes = dict(x.split('=') for x in a[2:])
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
for o in bpy.data.objects:
    if o.type == 'MESH' and o.data.shape_keys:
        for k, v in shapes.items():
            if k in o.data.shape_keys.key_blocks: o.data.shape_keys.key_blocks[k].value = float(v)
sc = bpy.context.scene; sc.render.engine = 'BLENDER_EEVEE'; sc.render.film_transparent = False
w = bpy.data.worlds.new('W'); w.use_nodes = True; sc.world = w; bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (0.5, 0.52, 0.56, 1); bg.inputs[1].default_value = 1.0
sun = bpy.data.objects.new('S', bpy.data.lights.new('S', 'SUN')); sun.data.energy = 2.0; sun.rotation_euler = (math.radians(55), 0, math.radians(25)); sc.collection.objects.link(sun)
cd = bpy.data.cameras.new('C'); cam = bpy.data.objects.new('C', cd); sc.collection.objects.link(cam); sc.camera = cam; cd.lens = 85
top = max((o.matrix_world @ Vector(c)).z for o in bpy.data.objects if o.type == 'MESH' for c in o.bound_box)
def shot(name, target, dist, yaws, res):
    sc.render.resolution_x, sc.render.resolution_y = res
    for i, yaw in enumerate(yaws):
        y = math.radians(yaw); cam.location = target + Vector((math.sin(y) * dist, -math.cos(y) * dist, 0.0))
        cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
        sc.render.filepath = '%s_%s_%d.png' % (out, name, i); bpy.ops.render.render(write_still=True)
shot('full', Vector((0, 0, top * 0.5)), top * 3.4, (0, 90, 180), (700, 1200))
shot('neck', Vector((0, 0, top * 0.86)), top * 0.62, (0, 45, 90, 135, 180), (800, 800))
print('RENDERED')
