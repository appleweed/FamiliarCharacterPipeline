"""Make a ready-rigged body from MakeHuman's base mesh, for a generated head to be joined onto.

blender -b --factory-startup --python make_body.py -- <out body_rig.blend> <out joints.json> --gender female|male
        [--build slender|normal|heavy] [--age child|young|old] [--height 1.62] [--skin 0.86,0.76,0.75] [--suit 0.24,0.25,0.29 | --suit none] [--mpfb <mpfb data dir>]

The other route to a body is to generate one and guess its skeleton from its shape (rig_body.py), which gives every character
its own joints and skinning. This gives every character of one kind the same: the same mesh layout, the same skeleton with
Mixamo's bone names (fingers included) and the same hand-made weights, so an animation tuned on one fits them all.

Mesh, shapes, skeleton and weights are MakeHuman's (CC0), read from the MPFB extension for Blender (Blender: Edit >
Preferences > Get Extensions > "MPFB"; it need not be enabled). The body is bare and smooth, with one plain skin colour, and until there are clothes it wears a plain
bodysuit, painted into its texture from just under the hips to the collarbones, arms left bare.
The output is used as rig_body.py's is: give both files to assemble_character.py. graft_hands.py is not needed.
"""
import bpy, sys, os, json, glob, gzip
import numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; dst, jpath = a[:2]
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
gender, build, age, height = opt('--gender', 'female'), opt('--build', 'normal'), opt('--age', 'young'), float(opt('--height', '1.68'))
skin = [float(x) for x in opt('--skin', '0.80,0.66,0.60').split(',')]
suit = None if opt('--suit', '') == 'none' else [float(x) for x in opt('--suit', '0.24,0.25,0.29').split(',')]
if '--mpfb' in a: MP = a[a.index('--mpfb') + 1]
else:
    found = glob.glob(os.path.join(bpy.utils.user_resource('EXTENSIONS'), '*', 'mpfb', 'data'))
    if not found: sys.exit('MPFB not found: install the MPFB extension in Blender, or pass --mpfb <its data folder>')
    MP = found[0]
weight = {'slender': 'minweight', 'normal': 'averageweight', 'heavy': 'maxweight'}[build]
conv = lambda x, y, z: (0.1 * x, -0.1 * z, 0.1 * y)                    # MakeHuman: decimetres, Y up, facing +Z -> metres, Z up, facing -Y

# ---- The base mesh: vertices, the body's faces with their texture coordinates, and the marker cubes the joints sit in.
V, VT, faces, cubes, g = [], [], [], {}, None
for line in open(os.path.join(MP, '3dobjs', 'base.obj')):
    if line.startswith('v '): V.append(conv(*(float(t) for t in line.split()[1:4])))
    elif line.startswith('vt '): VT.append([float(t) for t in line.split()[1:3]])
    elif line.startswith('g '): g = line.split()[1]
    elif line.startswith('f '):
        c = [t.split('/') for t in line.split()[1:]]
        if g == 'body': faces.append(([int(t[0]) - 1 for t in c], [int(t[1]) - 1 for t in c]))
        elif g.startswith('joint-'): cubes.setdefault(g[6:], set()).update(int(t[0]) - 1 for t in c)
V = np.array(V); VT = np.array(VT)

# ---- The shape: MakeHuman's own targets for this sex, age and build, added to the base as it adds them.
def target(*path, amount=1.0):
    f = os.path.join(MP, 'targets', *path) + '.target.gz'
    if not os.path.exists(f): return False
    for line in gzip.open(f, 'rt'):
        t = line.split()
        if len(t) == 4 and not line.startswith('#'): V[int(t[0])] += amount * np.array(conv(float(t[1]), float(t[2]), float(t[3])))
    return True
used = {'universal-%s-%s-averagemuscle-%s' % (gender, age, weight): target('macrodetails', 'universal-%s-%s-averagemuscle-%s' % (gender, age, weight))}
for race in ('african', 'asian', 'caucasian'): used['%s-%s-%s' % (race, gender, age)] = target('macrodetails', '%s-%s-%s' % (race, gender, age), amount=1 / 3)
if not all(used.values()): sys.exit('missing shape files: %s' % [k for k, ok in used.items() if not ok])

# ---- Size and place: the wanted height, feet on the floor.
bi = np.unique(np.concatenate([np.array(f[0]) for f in faces])); z0, z1 = V[bi, 2].min(), V[bi, 2].max(); s = height / (z1 - z0)
V = (V - np.array([0, 0, z0])) * s

# ---- Joints, from the same markers MakeHuman uses, so they follow the shape.
rigj = json.load(open(os.path.join(MP, 'rigs', 'standard', 'rig.mixamo.json')))['bones']
wj = json.load(open(os.path.join(MP, 'rigs', 'standard', 'weights.mixamo.json')))['weights']
def joint(e): return V[sorted(cubes[e['cube_name'][6:]])].mean(0) if e['strategy'] == 'CUBE' else V[e['vertex_indices']].mean(0)
name = lambda n: n.split(':')[-1]
order = []
def add(n):
    if n in order: return
    if rigj[n]['parent']: add(rigj[n]['parent'])
    order.append(n)
for n in rigj: add(n)

# ---- The mesh.
remap = {int(i): n for n, i in enumerate(bi)}; tris, tuv, quad = [], [], []
for vi, ti in faces:
    for k in range(1, len(vi) - 1): tris.append([remap[vi[0]], remap[vi[k]], remap[vi[k + 1]]]); tuv.append([ti[0], ti[k], ti[k + 1]]); quad.append([remap[i] for i in vi])
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new('Body'); me.from_pydata(V[bi].tolist(), [], tris); me.update(); ob = bpy.data.objects.new('Body', me); bpy.context.scene.collection.objects.link(ob)
for p in me.polygons: p.use_smooth = True
uv = me.uv_layers.new(name='UVMap')
for p in me.polygons:
    for k, li in enumerate(p.loop_indices): uv.data[li].uv = VT[tuv[p.index][k]]
T = 2048 if suit else 64; pix = np.ones((T, T, 4), np.float32); pix[:, :, :3] = skin
if suit:
    # Painted texel by texel, from where each texel is on the body, so the suit's edges are smooth lines and not the
    # steps of the mesh: below the collarbones, above a line just under the hip joints, and where the skin does not follow an arm.
    arms = np.zeros(len(bi))
    for n, w in wj.items():
        if any(k in name(n) for k in ('Arm', 'Hand')):
            for i, x in w:
                if i in remap: arms[remap[i]] += x
    hip_z = joint(rigj['mixamorig:LeftUpLeg']['head'])[2]; s2 = joint(rigj['mixamorig:Spine2']['head'])[2]; nk = joint(rigj['mixamorig:Neck']['head'])[2]
    lo, hi = hip_z - 0.035 * height, s2 + 0.62 * (nk - s2); P = V[bi]; reach = abs(joint(rigj['mixamorig:LeftArm']['head'])[0]) + 0.03 * height; on = np.zeros((T, T), bool); covered = np.zeros((T, T), bool)
    for tri, tu in zip(tris, tuv):
        z = P[tri][:, 2]; ax = np.abs(P[tri][:, 0])
        if z.max() < lo - 0.05 or z.min() > hi + 0.05: continue
        u = VT[tu] * T; x0, x1 = int(max(np.floor(u[:, 0].min()), 0)), int(min(np.ceil(u[:, 0].max()), T - 1)); y0, y1 = int(max(np.floor(u[:, 1].min()), 0)), int(min(np.ceil(u[:, 1].max()), T - 1))
        if x1 < x0 or y1 < y0: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5); d = (u[1, 1] - u[2, 1]) * (u[0, 0] - u[2, 0]) + (u[2, 0] - u[1, 0]) * (u[0, 1] - u[2, 1])
        if abs(d) < 1e-12: continue
        b0 = ((u[1, 1] - u[2, 1]) * (gx - u[2, 0]) + (u[2, 0] - u[1, 0]) * (gy - u[2, 1])) / d; b1 = ((u[2, 1] - u[0, 1]) * (gx - u[2, 0]) + (u[0, 0] - u[2, 0]) * (gy - u[2, 1])) / d; b2 = 1 - b0 - b1
        ins = (b0 >= -0.02) & (b1 >= -0.02) & (b2 >= -0.02); zz = b0 * z[0] + b1 * z[1] + b2 * z[2]; aa = b0 * arms[tri[0]] + b1 * arms[tri[1]] + b2 * arms[tri[2]]
        covered[y0:y1 + 1, x0:x1 + 1] |= ins; on[y0:y1 + 1, x0:x1 + 1] |= ins & (zz > lo) & (zz < hi) & (aa < 0.5) & (b0 * ax[0] + b1 * ax[1] + b2 * ax[2] < reach)
    for _ in range(6):                      # carried a few texels past the edges of each piece of the layout, so no skin shows along its seams
        grow = np.zeros_like(on)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)): grow |= np.roll(on, (dy, dx), (0, 1))
        on |= grow & ~covered
    pix[on, :3] = suit
img = bpy.data.images.new('body_skin', T, T); img.pixels = pix.ravel().tolist()
img.filepath_raw = os.path.join(os.path.dirname(os.path.abspath(dst)), 'body_skin.png'); img.file_format = 'PNG'; img.save()
m = bpy.data.materials.new('body'); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = img; m.node_tree.links.new(t.outputs['Color'], b.inputs['Base Color']); me.materials.append(m)

# ---- The skeleton and the weights.
arm = bpy.data.armatures.new('Armature'); rig = bpy.data.objects.new('Armature', arm); bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT'); J = {}
for n in order:
    r = rigj[n]; eb = arm.edit_bones.new(name(n)); eb.head = Vector(joint(r['head'])); eb.tail = Vector(joint(r['tail'])); eb.roll = r['roll']; J[name(n)] = [round(float(c), 4) for c in eb.head]
    if r['parent']: eb.parent = arm.edit_bones[name(r['parent'])]; eb.use_connect = False
bpy.ops.object.mode_set(mode='OBJECT')
none = np.ones(len(bi), bool)
for n, w in wj.items():
    vg = ob.vertex_groups.new(name=name(n))
    for i, x in w:
        if i in remap and x > 1e-4: vg.add([remap[i]], x, 'REPLACE'); none[remap[i]] = False
ob.parent = rig; md = ob.modifiers.new('Armature', 'ARMATURE'); md.object = rig
# ---- What the join needs to know: where the neck is slimmest, and how wide it is there.
B = V[bi]; best = None
for f in np.arange(0.80, 0.93, 0.004):
    sl = B[(np.abs(B[:, 2] - f * height) < 0.004 * height) & (np.abs(B[:, 0]) < 0.11 * height)]
    if len(sl) > 6 and (best is None or np.ptp(sl[:, 0]) < best[1]): best = (float(f), float(np.ptp(sl[:, 0])))
json.dump({'height': height, 'neck_f': round(best[0], 4), 'neck_width': round(best[1], 4), 'joints': J, 'unweighted_vertices': int(none.sum()),
           'body': {'source': 'MakeHuman base mesh (CC0), via MPFB', 'gender': gender, 'build': build, 'age': age, 'shapes': sorted(used), 'scale': round(float(s), 4)}}, open(jpath, 'w'), indent=1)
print('BODY %s %s %s height %.2f  neck at %.3f width %.3f  vertices %d  unweighted %d  bones %d' % (gender, build, age, height, best[0], best[1], len(bi), int(none.sum()), len(order)))
bpy.ops.wm.save_as_mainfile(filepath=dst); print('WROTE', dst)
