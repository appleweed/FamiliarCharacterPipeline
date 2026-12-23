"""Fit a garment that was modelled for some other figure to the MakeHuman body, and bind it there.

blender -b --factory-startup --python fit_clothes.py -- <model: fbx, obj, glb or blend> <out folder> --name <name>
        --garment <object>[,<object>...] [--landmarks <json>] [--mannequin <object>] [--mannequin-file <fbx or glb>] [--bind body|skirt]
        [--material <name>] [--colour <picture>] [--opacity <picture>] [--normal <picture>] [--flip-green] [--texture-size 2048] [--licence <text>] [--author <text>]
        [--centre <x>[,<y>,<z>]] [--ease 1.0] [--gender female|male] [--build slender|normal|heavy] [--age young] [--height 1.68] [--clear 0.004] [--mpfb <data folder>]

Writes <name>.mhclo, <name>.obj and <name>.mhmat (and the pictures, made smaller) in the out folder: the same three files
MakeHuman's own garments come as, so make_body.py --clothes wears the result on any of the set bodies. A preview of the
garment on the body it was fitted to is written beside them as <name>_fit.glb.

The landmarks file says where the wearer's joints are in the model, for one side (the +x one; the other is its mirror):
  {"pelvis": [x, y, z], "neck": .., "head_top": .., "shoulder": .., "elbow": .., "wrist": .., "hip": .., "knee": .., "ankle": ..}
in the model's own metres, Z up, the figure facing -Y. They are read off the mannequin the garment came on, or off the
garment itself when it came alone (a pack that lays its pieces side by side needs --centre, the x of the piece's middle,
and landmarks measured from there).

How it fits. Each landmark pair is a bone; the garment is carried from the model's bones to the body's, each vertex by
the bones it is near, lengths and girths scaled to this body. Then, where the garment came on a mannequin, each vertex
is moved as the mannequin's skin beside it has to move to become this body's skin.
--ease makes the garment wider about the body: 1.3 for one that should hang big.
Last, nothing is left under the skin. Each vertex is then bound to the nearest place on the body's own part: a sleeve to
the arm and not the ribs beside it; a skirt (--bind skirt) to MakeHuman's skirt helper, so it does not split with the legs.
"""
import bpy, sys, os, json, glob, gzip
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from mathutils.interpolate import poly_3d_calc
from mathutils.geometry import intersect_point_line
a = sys.argv[sys.argv.index('--') + 1:]; src, outd = a[:2]
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
name = opt('--name', 'garment'); bind = opt('--bind', 'body'); clear = float(opt('--clear', '0.004')); tsize = int(opt('--texture-size', '2048'))
gender, build, age, height = opt('--gender', 'female'), opt('--build', 'normal'), opt('--age', 'young'), float(opt('--height', '1.68'))
if '--mpfb' in a: MP = opt('--mpfb', '')
else:
    found = glob.glob(os.path.join(bpy.utils.user_resource('EXTENSIONS'), '*', 'mpfb', 'data'))
    if not found: sys.exit('MPFB not found: install the MPFB extension in Blender, or pass --mpfb <its data folder>')
    MP = found[0]
weight = {'slender': 'minweight', 'normal': 'averageweight', 'heavy': 'maxweight'}[build]
conv = lambda x, y, z: (0.1 * x, -0.1 * z, 0.1 * y)
os.makedirs(outd, exist_ok=True)

# ---- The body to fit to: built as make_body.py builds it.
V, faces, skirt_faces, cubes, g = [], [], [], {}, None
for line in open(os.path.join(MP, '3dobjs', 'base.obj')):
    if line.startswith('v '): V.append(conv(*(float(t) for t in line.split()[1:4])))
    elif line.startswith('g '): g = line.split()[1]
    elif line.startswith('f '):
        c = [int(t.split('/')[0]) - 1 for t in line.split()[1:]]
        if g == 'body': faces.append(c)
        elif g == 'helper-skirt': skirt_faces.append(c)
        elif g.startswith('joint-'): cubes.setdefault(g[6:], set()).update(c)
V = np.array(V)
def target(*path, amount=1.0):
    f = os.path.join(MP, 'targets', *path) + '.target.gz'
    if not os.path.exists(f): sys.exit('missing shape file: %s' % f)
    for line in gzip.open(f, 'rt'):
        t = line.split()
        if len(t) == 4 and not line.startswith('#'): V[int(t[0])] += amount * np.array(conv(float(t[1]), float(t[2]), float(t[3])))
target('macrodetails', 'universal-%s-%s-averagemuscle-%s' % (gender, age, weight))
for race in ('african', 'asian', 'caucasian'): target('macrodetails', '%s-%s-%s' % (race, gender, age), amount=1 / 3)
bi = np.unique(np.concatenate([np.array(f) for f in faces])); z0, z1 = V[bi, 2].min(), V[bi, 2].max(); V = (V - np.array([0, 0, z0])) * (height / (z1 - z0))
rigj = json.load(open(os.path.join(MP, 'rigs', 'standard', 'rig.mixamo.json')))['bones']
wj = json.load(open(os.path.join(MP, 'rigs', 'standard', 'weights.mixamo.json')))['weights']
def joint(n):
    e = rigj['mixamorig:' + n]['head']
    return V[sorted(cubes[e['cube_name'][6:]])].mean(0) if e['strategy'] == 'CUBE' else V[e['vertex_indices']].mean(0)
LT = {'pelvis': joint('Hips'), 'neck': joint('Neck'), 'shoulder': joint('LeftArm'), 'elbow': joint('LeftForeArm'), 'wrist': joint('LeftHand'),
      'hip': joint('LeftUpLeg'), 'knee': joint('LeftLeg'), 'ankle': joint('LeftFoot')}
LT['head_top'] = np.array([0.0, joint('Head')[1], height])

# Which part of the body each of its faces is: an arm, a leg, or the rest.
part_of = lambda n: ('arm' if any(k in n for k in ('Arm', 'Hand')) else 'leg' if any(k in n for k in ('Leg', 'Foot', 'Toe')) else 'trunk') + ('+' if 'Left' in n else '-' if 'Right' in n else '')
kinds = ['trunk', 'arm+', 'arm-', 'leg+', 'leg-']; vw = np.zeros((len(V), len(kinds)))
for n, w in wj.items():
    k = part_of(n.split(':')[-1]); k = kinds.index(k if k in kinds else 'trunk')
    for i, x in w: vw[i, k] += x
vpart = vw.argmax(1)
def face_part(f): return int(np.bincount(vpart[f], minlength=len(kinds)).argmax())
fpart = np.array([face_part(f) for f in faces])
def tree_of(keep): return BVHTree.FromPolygons(V.tolist(), [f for f, p in zip(faces, fpart) if keep(kinds[p])])
# What a garment vertex of each part may lie on: a sleeve on its own arm; the rest on anything that is not an arm (a
# trouser leg not on the other leg).
allowed = {'trunk': lambda p: not p.startswith('arm'), 'arm+': lambda p: p == 'arm+', 'arm-': lambda p: p == 'arm-',
           'leg+': lambda p: not p.startswith('arm') and p != 'leg-', 'leg-': lambda p: not p.startswith('arm') and p != 'leg+'}
T = {k: tree_of(f) for k, f in allowed.items()}

# ---- The model.
bpy.ops.wm.read_factory_settings(use_empty=True)
ext = src.lower().rsplit('.', 1)[-1]
if ext == 'blend': bpy.ops.wm.open_mainfile(filepath=src, use_scripts=False)          # never with the file's own scripts
elif ext == 'fbx': bpy.ops.wm.fbx_import(filepath=src)
elif ext == 'obj': bpy.ops.wm.obj_import(filepath=src, forward_axis='Y', up_axis='Z')
else: bpy.ops.import_scene.gltf(filepath=src)
def world(names, material=None):
    P, F, UV = [], [], []
    for n in names.split(','):
        o = bpy.data.objects.get(n)
        if o is None or o.type != 'MESH': sys.exit('no mesh called "%s" in the model; it has: %s' % (n, [x.name for x in bpy.data.objects if x.type == 'MESH']))
        n0 = len(P); me = o.data; P += [(o.matrix_world @ v.co)[:] for v in me.vertices]; uv = me.uv_layers.active
        flip = o.matrix_world.determinant() < 0
        if material and material not in [m.name for m in me.materials if m]: sys.exit('"%s" has no material called "%s"; it has: %s' % (n, material, [m.name for m in me.materials if m]))
        for p in me.polygons:
            if material and me.materials[p.material_index].name != material: continue
            vs = [n0 + i for i in p.vertices]; us = [tuple(uv.data[li].uv) if uv else (0.0, 0.0) for li in p.loop_indices]
            if flip: vs.reverse(); us.reverse()
            F.append(vs); UV.append(us)
    used = sorted({i for f in F for i in f}); to = {i: k for k, i in enumerate(used)}          # only the vertices its faces use
    return np.array(P)[used], [[to[i] for i in f] for f in F], UV
G, GF, GUV = world(opt('--garment', ''), opt('--material', None))
if '--centre' in a: G = G - np.array(([float(t) for t in opt('--centre', '0').split(',')] + [0, 0])[:3])          # a garment laid out away from where its wearer stands: where the wearer's middle is, x or x,y,z
# Seams: panels sewn together are separate vertices at one place. Left so, each side is fitted and bound by itself and
# the seam opens, more so when the body moves. They are made one vertex (each face keeps its own place in the picture).
_, first, inv = np.unique(np.round(G, 4), axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); n_was = len(G)
G = G[first]; GF = [[int(inv[i]) for i in f] for f in GF]; ok = [len(set(f)) == len(f) for f in GF]
GF = [f for f, k in zip(GF, ok) if k]; GUV = [u for u, k in zip(GUV, ok) if k]
M = MF = None; rig = None
if '--mannequin-file' in a:                 # the figure the garment was made for, from a file of its own
    had = set(bpy.data.objects); mf = opt('--mannequin-file', '')
    if mf.lower().endswith('.fbx'): bpy.ops.wm.fbx_import(filepath=mf)
    else: bpy.ops.import_scene.gltf(filepath=mf)
    bpy.context.view_layer.update(); new = [o for o in bpy.data.objects if o not in had]
    M, MF, _ = world(opt('--mannequin', ','.join(o.name for o in new if o.type == 'MESH'))); rig = next((o for o in new if o.type == 'ARMATURE'), None)
elif '--mannequin' in a:
    M, MF, _ = world(opt('--mannequin', '')); rig = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
# Where the wearer's joints are: from a file, or read off the mannequin's own skeleton.
SKELETONS = [{'pelvis': 'pelvis', 'neck': 'neck_01', 'head': 'head', 'shoulder': 'upperarm_%s', 'elbow': 'lowerarm_%s', 'wrist': 'hand_%s', 'hip': 'thigh_%s', 'knee': 'calf_%s', 'ankle': 'foot_%s', 'sides': 'lr'},
             {'pelvis': 'CC_Base_Pelvis', 'neck': 'CC_Base_NeckTwist01', 'head': 'CC_Base_Head', 'shoulder': 'CC_Base_%s_Upperarm', 'elbow': 'CC_Base_%s_Forearm', 'wrist': 'CC_Base_%s_Hand', 'hip': 'CC_Base_%s_Thigh', 'knee': 'CC_Base_%s_Calf', 'ankle': 'CC_Base_%s_Foot', 'sides': 'LR'},
             {'pelvis': 'Hips', 'neck': 'Neck', 'head': 'Head', 'shoulder': '%sArm', 'elbow': '%sForeArm', 'wrist': '%sHand', 'hip': '%sUpLeg', 'knee': '%sLeg', 'ankle': '%sFoot', 'sides': ('Left', 'Right')}]
if '--landmarks' in a: LS = {k: np.array(v, float) for k, v in json.load(open(opt('--landmarks', ''))).items()}
elif rig is not None:
    names = {b.name.split(':')[-1]: b for b in rig.data.bones}; at = lambda n: np.array(rig.matrix_world @ names[n].head_local)
    sk = next((k for k in SKELETONS if k['pelvis'] in names and k['shoulder'] % k['sides'][0] in names), None)
    if sk is None: sys.exit('the mannequin has a skeleton this script does not know; give --landmarks')
    side = max(sk['sides'], key=lambda x: at(sk['shoulder'] % x)[0])
    LS = {k: at(sk[k] % side if '%' in sk[k] else sk[k]) for k in sk if k not in ('sides', 'head')}
    LS['head_top'] = np.array([0.0, at(sk['head'])[1], M[:, 2].max()])
    print('LANDMARKS', {k: [round(float(x), 3) for x in v] for k, v in LS.items()})
else: sys.exit('give --landmarks, or a mannequin with a skeleton (--mannequin-file)')
miss = [k for k in LT if k not in LS]
if miss: sys.exit('the landmarks lack: %s' % miss)

# ---- Bones: the same pairs of landmarks in the model and on the body.
def both(L):
    out = {}
    for k, v in L.items():
        if k in ('pelvis', 'neck', 'head_top'): out[k] = np.array([0.0, v[1], v[2]])
        else: out[k + '+'] = np.array(v, float); out[k + '-'] = np.array([-v[0], v[1], v[2]])
    return out
S2, T2 = both(LS), both(LT)
bones = [('spine', 'pelvis', 'neck', 'trunk'), ('head', 'neck', 'head_top', 'trunk')]
for s in '+-':
    bones += [('clav' + s, 'neck', 'shoulder' + s, 'trunk'), ('side' + s, 'hip' + s, 'shoulder' + s, 'trunk'), ('upper' + s, 'shoulder' + s, 'elbow' + s, 'arm' + s),
              ('fore' + s, 'elbow' + s, 'wrist' + s, 'arm' + s), ('thigh' + s, 'hip' + s, 'knee' + s, 'leg' + s), ('shin' + s, 'knee' + s, 'ankle' + s, 'leg' + s)]
def seg_dist(P, p0, p1):
    u = p1 - p0; L = np.linalg.norm(u); u = u / L; t = np.clip((P - p0) @ u, 0, L); return np.linalg.norm(P - (p0 + t[:, None] * u), axis=1)
def line_dist(P, p0, p1):
    u = p1 - p0; u = u / np.linalg.norm(u); r = P - p0; return np.linalg.norm(r - (r @ u)[:, None] * u, axis=1)
def near_bone(P, L): return np.stack([seg_dist(P, L[h], L[t]) for _, h, t, _ in bones], 1)
def weights(P):
    w = 1.0 / (near_bone(P, S2) + 0.01) ** 4; return w / w.sum(1, keepdims=True)
# Girth: how thick this body is about each kind of bone, against the mannequin. Without one, as the trunk's length.
length = {b[0]: np.linalg.norm(T2[b[2]] - T2[b[1]]) / np.linalg.norm(S2[b[2]] - S2[b[1]]) for b in bones}
girth = {k: length['spine'] for k in ('trunk', 'arm', 'leg')}
if M is not None:
    nm = near_bone(M, S2).argmin(1); nt = near_bone(V[bi], T2).argmin(1)
    for kind, bs in (('trunk', ['spine']), ('arm', ['upper+', 'fore+']), ('leg', ['thigh+', 'shin+'])):
        rm, rt = [], []
        for b in bs:
            i = [x[0] for x in bones].index(b); h, t = bones[i][1], bones[i][2]
            ks = [j for j, x in enumerate(bones) if x[3] == bones[i][3]] if kind == 'trunk' else [i]
            sm, st = np.isin(nm, ks), np.isin(nt, ks)
            if kind == 'trunk':             # the trunk between the hips and the armpits, where it is a plain tube
                zs = lambda P, L: (P[:, 2] > L['hip+'][2]) & (P[:, 2] < L['shoulder+'][2] - 0.25 * (L['shoulder+'][2] - L['hip+'][2]))
                sm &= zs(M, S2); st &= zs(V[bi], T2)
            if sm.sum() > 5 and st.sum() > 5: rm.append(np.median(line_dist(M[sm], S2[h], S2[t]))); rt.append(np.median(line_dist(V[bi][st], T2[h], T2[t])))
        if rm: girth[kind] = float(np.clip(np.mean(rt) / np.mean(rm), 0.75, 1.3))
def rot(u0, u1):
    q = Vector(u0).rotation_difference(Vector(u1)); return np.array(q.to_matrix())
def carry(P, ease=1.0):
    W = weights(P); out = np.zeros_like(P)
    for j, (n, h, t, part) in enumerate(bones):
        u0 = S2[t] - S2[h]; u0 /= np.linalg.norm(u0); u1 = T2[t] - T2[h]; u1 /= np.linalg.norm(u1); r = P - S2[h]; al = r @ u0
        q = al[:, None] * u0 * length[n] + (r - al[:, None] * u0) * girth[part.rstrip('+-')] * ease
        out += W[:, j:j + 1] * (T2[h] + q @ rot(u0, u1).T)
    return out, W
G1, W = carry(G, float(opt('--ease', '1'))); G0 = G1.copy()          # --ease: the garment made wider about each bone than the wearer is, to hang bigger
parts = sorted({b[3] for b in bones}); pw = np.stack([W[:, [j for j, b in enumerate(bones) if b[3] == p]].sum(1) for p in parts], 1); gpart = [parts[i] for i in pw.argmax(1)]

nbr = [set() for _ in G]
for f in GF:
    for i in range(len(f)): nbr[f[i]].add(f[i - 1]); nbr[f[i - 1]].add(f[i])
nbr = [np.array(sorted(s), int) for s in nbr]
# Edges that lie along each other without being one (a panel sewn on a little off, a lining's edge on its shell's) are
# kept together from here on: fitted apart, they open into a slit, and wider when the body moves.
rim = {}
for f in GF:
    for k in range(len(f)): e = (min(f[k], f[k - 1]), max(f[k], f[k - 1])); rim[e] = rim.get(e, 0) + 1          # an edge with one face is the cloth's open edge
rv = sorted({i for e, c in rim.items() if c == 1 for i in e}); rk = KDTree(len(rv)); root = {i: i for i in rv}
for i in rv: rk.insert(G[i], i)
rk.balance()
def find(i):
    while root[i] != i: root[i] = root[root[i]]; i = root[i]
    return i
for i in rv:
    for _, j, dist in rk.find_range(G[i], 0.002):
        if j != i and j not in nbr[i]: root[find(i)] = find(j)
sewn = {}
for i in rv: sewn.setdefault(find(i), []).append(i)
sewn = [np.array(v) for v in sewn.values() if len(v) > 1]
for v in sewn:
    for i in v: gpart[i] = gpart[v[0]]
def sew(P):
    for v in sewn: P[v] = P[v].mean(0)
    return P
def smooth(C, n):
    for _ in range(n): C = np.array([0.5 * C[i] + 0.5 * C[nb].mean(0) if len(nb) else C[i] for i, nb in enumerate(nbr)])
    return C

# ---- As far from this skin as it was from the mannequin's.
report = {'name': name, 'vertices': len(G), 'seam_vertices_joined': n_was - len(G), 'girth': {k: round(v, 3) for k, v in girth.items()}, 'length': {k: round(float(v), 3) for k, v in length.items() if k[-1] != '-'}}
if M is not None:
    # The mannequin is carried over the same way and each of its vertices laid on this body's skin: what it had to move
    # is how the two figures differ in shape there. The garment is moved as the mannequin near it was. That is a smooth
    # change, so an edge of the cloth stays as even as it was made.
    M1, MW = carry(M); mpart = [parts[i] for i in np.stack([MW[:, [j for j, b in enumerate(bones) if b[3] == p]].sum(1) for p in parts], 1).argmax(1)]
    R = np.array([np.array(T[mpart[i]].find_nearest(Vector(p))[0]) - p for i, p in enumerate(M1)])
    mn = [set() for _ in M]
    for f in MF:
        for i in range(len(f)): mn[f[i]].add(f[i - 1]); mn[f[i - 1]].add(f[i])
    mn = [np.array(sorted(x), int) for x in mn]
    for _ in range(4): R = np.array([0.5 * R[i] + 0.5 * R[nb].mean(0) if len(nb) else R[i] for i, nb in enumerate(mn)])
    kd = {}
    for p in parts:
        ids = [i for i, q in enumerate(mpart) if allowed[p](q)]; t = KDTree(len(ids))
        for i in ids: t.insert(M[i], i)
        t.balance(); kd[p] = t
    mt = BVHTree.FromPolygons(M.tolist(), MF); d = np.zeros(len(G)); C = np.zeros_like(G1)
    for i, p in enumerate(G):
        loc, nrm, _, dist = mt.find_nearest(Vector(p)); d[i] = dist if (Vector(p) - loc).dot(nrm) >= 0 else -dist
        for k, q in enumerate(parts):            # by each part of the body it is near, in the measure it is near it: no step where a sleeve meets the trunk
            if pw[i, k] < 0.1: continue
            near = kd[q].find_n(p, 1)[0][2]; hits = kd[q].find_range(p, near * 1.5 + 0.03)
            w = np.array([np.exp(-((h[2] - near) / (0.5 * near + 0.01)) ** 2) for h in hits]); C[i] += pw[i, k] * (w[:, None] * R[[h[1] for h in hits]]).sum(0) / w.sum()
        C[i] /= pw[i][pw[i] >= 0.1].sum()
    if np.median(d) < 0: d = -d                                   # a mannequin whose faces look inward
    G1 = sew(G1 + smooth(C, 2))
    report['from_mannequin'] = {'median_gap_mm': round(float(np.median(d)) * 1000, 1), 'under_its_skin': int((d < 0).sum()), 'mean_move_mm': round(float(np.linalg.norm(C, axis=1).mean()) * 1000, 1)}
# ---- Nothing under the skin.
def spread(P, Pu):
    # A push is given to everything about the vertex it was found for, and evened out there: a panel with thickness, a
    # cuff, a shell over its lining move as one piece and keep their shape.
    k = KDTree(len(P)); size = np.linalg.norm(Pu, axis=1)
    for i, p in enumerate(P): k.insert(p, i)
    k.balance(); hits = [[h[1] for h in k.find_range(p, 0.015)] for p in P]
    big = np.array([Pu[max(h, key=lambda j: size[j])] for h in hits]); return np.array([big[h].mean(0) for h in hits])
pushed = 0
for it in range(4):
    Pu = np.zeros_like(G1); n = 0
    for i, p in enumerate(G1):
        p = Vector(p); loc, nrm, _, dist = T[gpart[i]].find_nearest(p, 0.08)
        if loc is None: continue
        out = (p - loc).dot(nrm)
        if out < clear: Pu[i] = np.array(nrm) * (clear - out); n += 1
    if not n: break
    G1 = sew(G1 + spread(G1, Pu)); pushed = max(pushed, n)
# And no skin through the cloth: a coarse garment can have every vertex outside the body and a face still cut through
# it. Where a skin vertex stands out past the cloth nearest it, that face's corners are moved out past the skin.
bn = np.zeros_like(V)
for f in faces:
    n_ = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]); bn[f] += n_
bn /= np.maximum(np.linalg.norm(bn, axis=1, keepdims=True), 1e-12)
lo, hi = G1.min(0) - 0.03, G1.max(0) + 0.03; near = [int(i) for i in bi if (V[i] >= lo).all() and (V[i] <= hi).all()]; poked = 0
for it in range(4):
    gt = BVHTree.FromPolygons(G1.tolist(), GF); Pu = np.zeros_like(G1); n = 0
    for i in near:
        b = Vector(V[i]); loc, nrm, fi, dist = gt.find_nearest(b, 0.02)
        if loc is None or not allowed[gpart[GF[fi][0]]](kinds[vpart[i]]): continue
        out = (loc - b).dot(Vector(bn[i]))                 # how far outside the skin the cloth is here
        if any(rim.get((min(f_[k], f_[k - 1]), max(f_[k], f_[k - 1]))) == 1 and intersect_point_line(loc, Vector(G1[f_[k]]), Vector(G1[f_[k - 1]]))[0].__sub__(loc).length < 0.001 for f_ in [GF[fi]] for k in range(len(f_))): continue          # the nearest cloth is its open edge: skin past a cuff or a collar is meant to show
        if out < clear * 0.75:
            for j in GF[fi]:
                if np.linalg.norm(Pu[j]) < clear - out: Pu[j] = bn[i] * (clear - out)
            n += 1
    if not n: break
    G1 = sew(G1 + spread(G1, Pu)); poked = max(poked, n)
report['pushed_out'] = pushed; report['skin_showing'] = [poked, n]
# No vertex left standing out from the ones round it further than it did when the garment was first carried over: a
# push taken from a face seen edge-on can throw one out into a spike, at a collar or a cuff.
mean = lambda P: np.array([P[nb].mean(0) if len(nb) else P[i] for i, nb in enumerate(nbr)])
L0 = G0 - mean(G0); spikes = 0
for _ in range(4):
    m1 = mean(G1); bad = np.linalg.norm((G1 - m1) - L0, axis=1) > 0.03
    if not bad.any(): break
    G1[bad] = (m1 + L0)[bad]; spikes = max(spikes, int(bad.sum()))
G1 = sew(G1); report['spikes_put_back'] = spikes; report['sewn_edges'] = int(sum(len(v) for v in sewn))
uu = np.array([u for us in GUV for u in us]); report['uv'] = [round(float(x), 2) for x in (*uu.min(0), *uu.max(0))]      # past 1: the garment's pictures are tiles (UDIM), and this piece uses the tile it lies in

# ---- Bound: each vertex to three vertices of the nearest face of the part it belongs on, and how far off that face it sits.
if bind == 'skirt':
    tri = [[f[0], f[k], f[k + 1]] for f in skirt_faces for k in range(1, len(f) - 1)]; trees = {p: (BVHTree.FromPolygons(V.tolist(), tri), tri) for p in parts}
else:
    trees = {}
    for p in parts:
        tri = [[f[0], f[k], f[k + 1]] for f, fp in zip(faces, fpart) if allowed[p](kinds[fp]) for k in range(1, len(f) - 1)]; trees[p] = (BVHTree.FromPolygons(V.tolist(), tri), tri)
sx, sy, sz = (5399, 11998), (791, 881), (962, 5320)                 # the vertices MakeHuman measures a body's width, height and depth between
kx, ky, kz = abs(V[sx[0], 0] - V[sx[1], 0]), abs(V[sy[0], 2] - V[sy[1], 2]), abs(V[sz[0], 1] - V[sz[1], 1])
rows = []
for i, p in enumerate(G1):
    tr, tri = trees[gpart[i]]; loc, nrm, fi, dist = tr.find_nearest(Vector(p)); i3 = tri[fi]
    w3 = poly_3d_calc([Vector(V[j]) for j in i3], loc); o = Vector(p) - loc
    rows.append('%d %d %d %.5f %.5f %.5f %.5f %.5f %.5f' % (*i3, *w3, o.x / kx, o.z / ky, -o.y / kz))
vts, vti, fl = [], {}, []
for f, us in zip(GF, GUV):
    c = []
    for v, u in zip(f, us):
        k = (round(u[0], 5), round(u[1], 5))
        if k not in vti: vti[k] = len(vts); vts.append(k)
        c.append('%d/%d' % (v + 1, vti[k] + 1))
    fl.append('f ' + ' '.join(c))
with open(os.path.join(outd, name + '.obj'), 'w') as f:
    f.write('# %s, fitted to the MakeHuman base mesh by fit_clothes.py\n' % name)
    for p in G1: f.write('v %.5f %.5f %.5f\n' % (p[0] * 10, p[2] * 10, -p[1] * 10))
    for u in vts: f.write('vt %.5f %.5f\n' % u)
    f.write('\n'.join(fl) + '\n')
def picture(path, tag, green=False, opacity=None):
    if not path: return None
    im = bpy.data.images.load(path); w, h = im.size; k = min(1.0, tsize / max(w, h))
    if k < 1: im.scale(max(1, int(w * k)), max(1, int(h * k)))
    if opacity:                              # where the cloth is see-through, kept as a second picture: put into the first as its alpha
        op = bpy.data.images.load(opacity); op.scale(*im.size); px = np.array(im.pixels[:], np.float32).reshape(-1, 4); px[:, 3] = np.array(op.pixels[:], np.float32).reshape(-1, 4)[:, 0]
        solid = px[:, 3] > 0.6                   # what shows only faintly takes the colour of what shows fully: no pale rim where the picture's unused ground was left white
        if solid.any(): px[:, :3] = px[:, 3:4] * px[:, :3] + (1 - px[:, 3:4]) * px[solid, :3].mean(0)
        out = '%s_%s.png' % (name, tag); im2 = bpy.data.images.new(out, *im.size, alpha=True); im2.pixels = px.ravel(); im2.filepath_raw = os.path.join(outd, out); im2.file_format = 'PNG'; im2.save(); return out
    if green:                                # a detail map drawn for a renderer whose green runs the other way
        px = np.array(im.pixels[:], np.float32).reshape(-1, im.channels); px[:, 1] = 1 - px[:, 1]; im.pixels = px.ravel()
    out = '%s_%s.jpg' % (name, tag); im.filepath_raw = os.path.join(outd, out); im.file_format = 'JPEG'; im.save()
    return out
col = picture(opt('--colour', ''), 'colour', opacity=opt('--opacity', None)); nor = picture(opt('--normal', ''), 'normal', '--flip-green' in a)
with open(os.path.join(outd, name + '.mhmat'), 'w') as f:
    f.write('name %s\ndiffuseColor 0.8 0.8 0.8\n' % name)
    if col: f.write('diffuseTexture %s\n' % col)
    if nor: f.write('normalmapTexture %s\nnormalmapIntensity 1.0\n' % nor)
with open(os.path.join(outd, name + '.mhclo'), 'w') as f:
    f.write('# Bound by fit_clothes.py\n# author %s\n# license %s\nbasemesh hm08\nname %s\nobj_file %s.obj\n' % (opt('--author', 'not stated'), opt('--licence', 'not stated'), name, name))
    f.write('x_scale %d %d %.4f\nz_scale %d %d %.4f\ny_scale %d %d %.4f\nmaterial %s.mhmat\nverts 0\n' % (*sx, 1.0, *sz, 1.0, *sy, 1.0, name))
    f.write('\n'.join(rows) + '\n')
# With the scale lines written as 1, an offset is in units of this body's own width, height and depth, which is what the rows hold.

# ---- A preview: the garment on the body it was fitted to.
bpy.ops.wm.read_factory_settings(use_empty=True)
remap = {int(i): n for n, i in enumerate(bi)}
for nm_, P_, F_, colr in (('Body', V[bi], [[remap[i] for i in f] for f in faces], (0.6, 0.6, 0.6, 1)), (name, G1, GF, (0.85, 0.5, 0.45, 1))):
    me = bpy.data.meshes.new(nm_); me.from_pydata(P_.tolist(), [], F_); me.update(); ob = bpy.data.objects.new(nm_, me); bpy.context.scene.collection.objects.link(ob)
    m = bpy.data.materials.new(nm_); m.diffuse_color = colr; m.use_nodes = True; next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED').inputs['Base Color'].default_value = colr; me.materials.append(m)
    for p in me.polygons: p.use_smooth = True
bpy.ops.export_scene.gltf(filepath=os.path.join(outd, name + '_fit.glb'), export_yup=True)
json.dump(report, open(os.path.join(outd, name + '_fit.json'), 'w'), indent=1); print('FITTED', json.dumps(report))
