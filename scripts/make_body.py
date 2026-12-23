"""Make a ready-rigged body from MakeHuman's base mesh, for a generated head to be joined onto.

blender -b --factory-startup --python make_body.py -- <out body_rig.blend> <out joints.json> --gender female|male
        [--build slender|normal|heavy] [--age child|young|old] [--height 1.62] [--skin 0.86,0.76,0.75] [--suit 0.24,0.25,0.29 | --suit none] [--clothes <a.mhclo> <b.mhclo>@0.9,0.9,0.88 ...] [--mpfb <mpfb data dir>]

The other route to a body is to generate one and guess its skeleton from its shape (rig_body.py), which gives every character
its own joints and skinning. This gives every character of one kind the same: the same mesh layout, the same skeleton with
Mixamo's bone names (fingers included) and the same hand-made weights, so an animation tuned on one fits them all.

Mesh, shapes, skeleton and weights are MakeHuman's (CC0), read from the MPFB extension for Blender (Blender: Edit >
Preferences > Get Extensions > "MPFB"; it need not be enabled). The body is bare and smooth, with one plain skin colour, and until there are clothes it wears a plain
bodysuit, painted into its texture from just under the hips to the collarbones, arms left bare.
With --clothes it is dressed instead, in MakeHuman garments (.mhclo files, from the MakeHuman asset packs or made with
MakeClothes). Each garment vertex is stored as a place on the base mesh, so a garment takes the shape of whichever body
this is; it moves with the weights of the skin under it (hair and hats with the head alone; assemble_character.py refits them to the new head), and the skin it says it covers is left out so none shows through.
A garment named with @r,g,b after it is dyed that colour: its texture keeps its weave and shading, about that colour.
Garments carry their authors' licences (the "license" line at the top of the file): check it before publishing a character.
The output is used as rig_body.py's is: give both files to assemble_character.py. graft_hands.py is not needed.
"""
import bpy, sys, os, json, glob, gzip
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; dst, jpath = a[:2]
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
gender, build, age, height = opt('--gender', 'female'), opt('--build', 'normal'), opt('--age', 'young'), float(opt('--height', '1.68'))
skin = [float(x) for x in opt('--skin', '0.80,0.66,0.60').split(',')]
clothes = []
if '--clothes' in a:
    for t in a[a.index('--clothes') + 1:]:
        if t.startswith('--'): break
        clothes.append(t)
suit = None if opt('--suit', '') == 'none' or clothes else [float(x) for x in opt('--suit', '0.24,0.25,0.29').split(',')]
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

# ---- Clothes: each garment vertex sits at a weighted place on three base-mesh vertices plus an offset, and the offset is
# scaled by how far apart two reference vertices are on this body, per axis. Faces of the body that a garment covers go.
worn, hidden = [], set()
for path in clothes:
    dye = None
    if '@' in os.path.basename(path): path, dye = path.rsplit('@', 1); dye = [float(x) for x in dye.split(',')]
    d = os.path.dirname(path); gm = {'name': os.path.splitext(os.path.basename(path))[0], 'licence': '', 'author': ''}; sc = {}; rows = []; mode = None
    for line in open(path, encoding='utf-8', errors='replace'):
        t = line.split()
        if not t: continue
        if t[0] == '#':
            if len(t) > 2 and t[1] in ('license', 'author'): gm['licence' if t[1] == 'license' else 'author'] = ' '.join(t[2:])
            elif not gm['licence'] and ('CC' in line or 'GPL' in line): gm['licence'] = line[1:].strip()
        elif t[0] == 'verts': mode = 'v'
        elif t[0] == 'delete_verts': mode = 'd'
        elif t[0][0].isalpha():
            mode = None
            if t[0] in ('x_scale', 'y_scale', 'z_scale'): sc[t[0][0]] = (int(t[1]), int(t[2]), float(t[3]))
            elif t[0] in ('obj_file', 'material'): gm[t[0]] = os.path.join(d, t[1])
        elif mode == 'v': rows.append([float(x) for x in t])
        elif mode == 'd':
            k = 0
            while k < len(t):
                if k + 2 < len(t) and t[k + 1] == '-': hidden.update(range(int(t[k]), int(t[k + 2]) + 1)); k += 3
                else: hidden.add(int(t[k])); k += 1
    ax = {'x': 0, 'y': 2, 'z': 1}; k_ = {c: abs(V[sc[c][0], ax[c]] - V[sc[c][1], ax[c]]) / sc[c][2] for c in 'xyz'}       # metres on this body per unit of the file
    P, ref = [], []
    for r in rows:
        if len(r) == 1: P.append(V[int(r[0])]); ref.append(([int(r[0])], [1.0]))
        else:
            i3 = [int(x) for x in r[:3]]; w3 = r[3:6]; P.append(sum(w * V[i] for i, w in zip(i3, w3)) + np.array([r[6] * k_['x'], -r[8] * k_['z'], r[7] * k_['y']])); ref.append((i3, w3))
    gvt, gf = [], []
    for line in open(gm['obj_file'], encoding='utf-8', errors='replace'):
        if line.startswith('vt '): gvt.append([float(t) for t in line.split()[1:3]])
        elif line.startswith('f '): c = [t.split('/') for t in line.split()[1:]]; gf.append(([int(t[0]) - 1 for t in c], [int(t[1]) - 1 if len(t) > 1 and t[1] else 0 for t in c]))
    for line in open(gm.get('material', ''), encoding='utf-8', errors='replace') if os.path.exists(gm.get('material', '')) else []:
        t = line.split()
        if len(t) > 1 and t[0] == 'diffuseTexture': gm['texture'] = os.path.join(d, t[1])
        elif len(t) > 1 and t[0] == 'normalmapTexture': gm['normals'] = os.path.join(d, t[1])
        elif len(t) > 1 and t[0] == 'bumpTexture': gm['bump'] = os.path.join(d, t[1])
        elif len(t) > 1 and t[0] == 'normalmapIntensity': gm['normal_strength'] = float(t[1])
        elif len(t) > 3 and t[0] == 'diffuseColor': gm['colour'] = [float(x) for x in t[1:4]]
    gm['dye'] = dye
    gm.update(P=np.array(P), ref=ref, vt=gvt or [[0, 0]], faces=gf); worn.append(gm)
if worn:                                    # soles: stand on the lowest thing worn
    low = min(g_['P'][:, 2].min() for g_ in worn)
    if low < 0:
        V[:, 2] -= low
        for g_ in worn: g_['P'][:, 2] -= low
    faces = [f for f in faces if not hidden.issuperset(f[0])]          # only faces wholly under a garment: its edge must not show a gap; bi = np.unique(np.concatenate([np.array(f[0]) for f in faces]))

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
# ---- The garments, each its own mesh on the same skeleton, weighted as the skin each vertex rides on.
wv = {}
for n, w in wj.items():
    for i, x in w: wv.setdefault(i, {})[name(n)] = x
for g_ in worn:
    gme = bpy.data.meshes.new(g_['name']); gme.from_pydata(g_['P'].tolist(), [], [f[0] for f in g_['faces']]); gme.update(); gob = bpy.data.objects.new('Clothes_' + g_['name'], gme); bpy.context.scene.collection.objects.link(gob)
    guv = gme.uv_layers.new(name='UVMap')
    for p_ in gme.polygons:
        p_.use_smooth = True
        for k, li in enumerate(p_.loop_indices): guv.data[li].uv = g_['vt'][g_['faces'][p_.index][1][k]]
    gmat = bpy.data.materials.new(g_['name']); gmat.use_nodes = True; gb = next(n for n in gmat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); gb.inputs['Roughness'].default_value = 0.85
    if g_.get('texture') and os.path.exists(g_['texture']):
        gt = gmat.node_tree.nodes.new('ShaderNodeTexImage'); gt.image = bpy.data.images.load(g_['texture']); gmat.node_tree.links.new(gt.outputs['Color'], gb.inputs['Base Color'])
        if g_['dye']:                          # dyed: each texel keeps its brightness about the cloth's average, in the new colour
            im_ = gt.image; px = np.array(im_.pixels[:], np.float32).reshape(-1, im_.channels); lum = px[:, :3] @ np.array([0.3, 0.59, 0.11], np.float32); seen = px[:, 3] > 0.5 if im_.channels == 4 else np.ones(len(px), bool)
            px[:, :3] = np.clip((lum / max(float(np.median(lum[seen])), 1e-3))[:, None] * np.array(g_['dye'], np.float32)[None, :], 0, 1)
            dyed = bpy.data.images.new(g_['name'] + '_dyed', im_.size[0], im_.size[1], alpha=im_.channels == 4); dyed.pixels = (px if im_.channels == 4 else np.concatenate([px, np.ones((len(px), 1), np.float32)], 1)).ravel(); dyed.pack(); gt.image = dyed
    else: gb.inputs['Base Color'].default_value = (*g_.get('colour', [0.8, 0.8, 0.8]), 1)
    if not g_.get('normals') and g_.get('bump') and os.path.exists(g_['bump']):          # a height picture of the weave: turned into the slopes a detail map holds
        bi_ = bpy.data.images.load(g_['bump']); hgt = np.array(bi_.pixels[:], np.float32).reshape(bi_.size[1], bi_.size[0], bi_.channels)[:, :, 0]; k_n = 6.0
        dx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * k_n; dy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * k_n; nz = 1 / np.sqrt(dx * dx + dy * dy + 1)
        npx = np.stack([0.5 - 0.5 * dx * nz, 0.5 - 0.5 * dy * nz, 0.5 + 0.5 * nz, np.ones_like(nz)], -1)
        ni = bpy.data.images.new(g_['name'] + '_detail', bi_.size[0], bi_.size[1]); ni.colorspace_settings.name = 'Non-Color'; ni.pixels = npx.ravel(); ni.pack(); g_['normal_image'] = ni
    if g_.get('normal_image'):
        nt = gmat.node_tree.nodes.new('ShaderNodeTexImage'); nt.image = g_['normal_image']; nm = gmat.node_tree.nodes.new('ShaderNodeNormalMap')
        gmat.node_tree.links.new(nt.outputs['Color'], nm.inputs['Color']); gmat.node_tree.links.new(nm.outputs['Normal'], gb.inputs['Normal'])
    if g_.get('normals') and os.path.exists(g_['normals']):          # the weave, seams and folds, as the garment's author drew them
        nt = gmat.node_tree.nodes.new('ShaderNodeTexImage'); nt.image = bpy.data.images.load(g_['normals']); nt.image.colorspace_settings.name = 'Non-Color'
        nm = gmat.node_tree.nodes.new('ShaderNodeNormalMap'); nm.inputs['Strength'].default_value = g_.get('normal_strength', 1.0)
        gmat.node_tree.links.new(nt.outputs['Color'], nm.inputs['Color']); gmat.node_tree.links.new(nm.outputs['Normal'], gb.inputs['Normal'])
    gme.materials.append(gmat); groups = {}
    # Hair and hats: most of it above the head's joint. It rides the head alone, and where its texture is see-through so is it.
    g_['on_head'] = bool((g_['P'][:, 2] > J['Head'][2]).mean() > 0.5); gob['on_head'] = g_['on_head']
    if g_['on_head']:
        gob.vertex_groups.new(name='Head').add(list(range(len(g_['P']))), 1.0, 'REPLACE')
        tex = next((n for n in gmat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image and n.image.channels == 4 and n.image.colorspace_settings.name != 'Non-Color'), None)
        if tex: gmat.node_tree.links.new(tex.outputs['Alpha'], gb.inputs['Alpha']); gmat.use_backface_culling = False
        gob.parent = rig; gmd = gob.modifiers.new('Armature', 'ARMATURE'); gmd.object = rig
        print('WEARS %s on the head  vertices %d  licence: %s  author: %s' % (g_['name'], len(g_['P']), g_['licence'] or 'not stated', g_['author'] or 'not stated')); continue
    for vi, (i3, w3) in enumerate(g_['ref']):
        mix = {}
        for i, w in zip(i3, w3):
            for b_, x in wv.get(i, {}).items(): mix[b_] = mix.get(b_, 0.0) + w * x
        tot = sum(x for x in mix.values() if x > 0) or 1.0
        for b_, x in mix.items():
            if x / tot > 1e-3: groups.setdefault(b_, gob.vertex_groups.new(name=b_) if b_ not in gob.vertex_groups else gob.vertex_groups[b_]).add([vi], x / tot, 'REPLACE')
    gob.parent = rig; gmd = gob.modifiers.new('Armature', 'ARMATURE'); gmd.object = rig
    print('WEARS %s  vertices %d  licence: %s  author: %s' % (g_['name'], len(g_['P']), g_['licence'] or 'not stated', g_['author'] or 'not stated'))
# Where two garments overlap, the one listed first is worn outside: its vertices that lie in or just over the other are
# moved to sit 5 mm outside it, so a shirt hangs over the trousers and the trousers do not show through it.
body_worn = [g_ for g_ in worn if not g_['on_head']]
for i_, over in enumerate(body_worn):
    for under in body_worn[i_ + 1:]:
        tree = BVHTree.FromPolygons(under['P'].tolist(), [f[0] for f in under['faces']]); om = bpy.data.objects['Clothes_' + over['name']].data; moved = 0
        push = {}
        for v in om.vertices:
            loc, nrm, _, dist = tree.find_nearest(v.co, 0.03)
            if loc is None: continue
            out = (v.co - loc).dot(nrm)
            if out < 0.005: push[v.index] = (nrm, 0.005 - out)
        # A garment with a lining is two skins: each vertex goes out as far as any vertex beside it does, so the lining
        # is not pushed out through the shell.
        kd = KDTree(len(push)); ids = list(push)
        for k_i, i in enumerate(ids): kd.insert(om.vertices[i].co, k_i)
        kd.balance()
        for v in om.vertices:
            close = kd.find_range(v.co, 0.015)
            if not close: continue
            far = max(push[ids[k_i]][1] for _, k_i, _ in close); nrm = push[v.index][0] if v.index in push else push[ids[min(close, key=lambda c: c[2])[1]]][0]
            v.co += nrm * far; moved += 1
        if moved: om.update(); print('LAYERED %s over %s: %d vertices moved out' % (over['name'], under['name'], moved))
# And what lies under a garment is drawn in where it comes within 4 mm of showing: the trousers under the shirt's hem, the
# skin under a collar or a cuff. A garment is fitted to the middle of the range of bodies, and on a slight one it lies close.
def tuck(under_mesh, over_name, gap):
    om = bpy.data.objects['Clothes_' + over_name].data; tree = BVHTree.FromPolygons([v.co[:] for v in om.vertices], [p_.vertices[:] for p_ in om.polygons]); n = 0
    for v in under_mesh.vertices:                        # a loose shirt under a closer jacket: where the jacket's outside lies straight in from it, it goes under
        hit = tree.ray_cast(v.co, -v.normal, 0.06)
        if hit[0] is not None and hit[1].dot(v.normal) > 0.2: v.co = hit[0] - v.normal * gap; n += 1
    for v in under_mesh.vertices:
        loc, nrm, _, dist = tree.find_nearest(v.co, 0.02)
        if loc is None or nrm.dot(v.normal) < 0: continue          # not a lining: that faces the body, and going under it is going out through the shell
        inside = (loc - v.co).dot(nrm)                      # how far under the garment's surface
        if inside < gap: v.co -= nrm * (gap - inside); n += 1
    under_mesh.update(); return n
for i_, over in enumerate(body_worn):
    for under in body_worn[i_ + 1:]: print('TUCKED %s under %s: %d vertices' % (under['name'], over['name'], tuck(bpy.data.objects['Clothes_' + under['name']].data, over['name'], 0.004)))
# What a garment hides of the ones under it is left out too (faces with every corner under it): a shirt's tail under a
# skirt would show through the folds, a loose shirt through a jacket's seams, and nothing is lost by its going.
import bmesh
for j_, under in enumerate(body_worn[1:], 1):
    op, of = [], []
    for over in body_worn[:j_]:
        om = bpy.data.objects['Clothes_' + over['name']].data; n0 = len(op); op += [v.co[:] for v in om.vertices]; of += [[n0 + i for i in p_.vertices] for p_ in om.polygons]
    tree = BVHTree.FromPolygons(op, of); um = bpy.data.objects['Clothes_' + under['name']].data; bm_ = bmesh.new(); bm_.from_mesh(um); bm_.normal_update()
    def under_it(v):                         # the garment over it lies straight out from here, or this stands just out through it
        if tree.ray_cast(v.co - v.normal * 0.06, v.normal, 0.09)[0] is not None: return True
        hit = tree.ray_cast(v.co, -v.normal, 0.02); return hit[0] is not None and hit[1].dot(v.normal) > 0.2
    cov = {v for v in bm_.verts if under_it(v)}
    gone = [f for f in bm_.faces if all(v in cov for v in f.verts)]
    if gone: bmesh.ops.delete(bm_, geom=gone, context='FACES'); bm_.to_mesh(um); um.update()
    bm_.free(); print('HIDDEN %s: %d faces under what is worn over it' % (under['name'], len(gone)))
# The skin: a vertex is covered when a garment lies within 3 cm straight out from it. Skin whose every corner is covered is
# left out, whatever the garment's own list said, and covered skin at the edge of what is left is drawn in to 3 mm under.
if body_worn:
    gp, gf = [], []
    for g_ in body_worn:
        om = bpy.data.objects['Clothes_' + g_['name']].data; n0 = len(gp); gp += [v.co[:] for v in om.vertices]; gf += [[n0 + i for i in p_.vertices] for p_ in om.polygons]
    tree = BVHTree.FromPolygons(gp, gf); bm_ = bmesh.new(); bm_.from_mesh(me); bm_.normal_update(); depth = {}
    for v in bm_.verts:
        hit = tree.ray_cast(v.co - v.normal * 0.004, v.normal, 0.034)
        if hit[0] is not None: depth[v] = hit[3] - 0.004
    keep_z = J['Neck'][2] - 0.02                     # the neck stays whole under a collar: the head is joined on there
    gone = [f for f in bm_.faces if all(v in depth and v.co.z < keep_z for v in f.verts)]; bmesh.ops.delete(bm_, geom=gone, context='FACES'); drawn = 0
    for v in bm_.verts:
        if v in depth and depth[v] < 0.003: v.co -= v.normal * (0.003 - depth[v]); drawn += 1
    bm_.to_mesh(me); bm_.free(); me.update(); print('TUCKED skin: %d faces under clothes left out, %d vertices drawn in' % (len(gone), drawn))
# ---- What the join needs to know: where the neck is slimmest, and how wide it is there.
B = V[bi]; best = None
for f in np.arange(0.80, 0.93, 0.004):
    sl = B[(np.abs(B[:, 2] - f * height) < 0.004 * height) & (np.abs(B[:, 0]) < 0.11 * height)]
    if len(sl) > 6 and (best is None or np.ptp(sl[:, 0]) < best[1]): best = (float(f), float(np.ptp(sl[:, 0])))
json.dump({'height': height, 'neck_f': round(best[0], 4), 'neck_width': round(best[1], 4), 'joints': J, 'unweighted_vertices': int(none.sum()),
           'body': {'source': 'MakeHuman base mesh (CC0), via MPFB', 'gender': gender, 'build': build, 'age': age, 'shapes': sorted(used), 'scale': round(float(s), 4)},
           'clothes': [{'name': g_['name'], 'licence': g_['licence'], 'author': g_['author'], 'vertices': len(g_['P']), 'detail_map': bool(g_.get('normals') or g_.get('normal_image')), 'on_head': g_['on_head']} for g_ in worn]}, open(jpath, 'w'), indent=1)
print('BODY %s %s %s height %.2f  neck at %.3f width %.3f  vertices %d  unweighted %d  bones %d' % (gender, build, age, height, best[0], best[1], len(bi), int(none.sum()), len(order)))
bpy.ops.wm.save_as_mainfile(filepath=dst); print('WROTE', dst)
