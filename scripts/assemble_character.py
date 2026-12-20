"""Put a finished GNM head (shapes and texture) on a rigged generated body, and export one character GLB.

blender -b --python assemble_character.py -- <body_rig.blend> <warped_clean.npz> <texture dir> <joints.json> <out.glb> [--report out.json]

The head was made from its own generated mesh, at its own size. It is scaled and moved onto the body's head by
matching surfaces, the body's own head is cut away, the head's neck skin is drawn onto the body's neck so the two meet,
the body's colour is brought to the head's at the join, and the head is skinned: face rigid on the Head bone, neck
taking the body's weights.
"""
import bpy, sys, os, json
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree
a = sys.argv[sys.argv.index('--') + 1:]; blend, wp, td, jp, dst = a[:5]
rpath = a[a.index('--report') + 1] if '--report' in a else None
bpy.ops.wm.open_mainfile(filepath=blend)
body = bpy.data.objects['Body']; rig = bpy.data.objects['Armature']; J = json.load(open(jp)); H = J['height']; jt = {k: np.array(v) for k, v in J['joints'].items()}
w = np.load(wp, allow_pickle=True); u = np.load(os.path.join(td, 'uv.npz'))
V = w['gnm_vertices_world'].astype(np.float64); F = w['gnm_faces']; vm = w['vertex_material']; keep = u['keep']; TUV = u['triangle_uvs']; TILE = u['tiles']
ext = w['group_skin_exterior'].astype(bool); names = [str(n) for n in w['shape_names']]; arkit = [str(n) for n in w['arkit_names']]
BV = np.array([v.co[:] for v in body.data.vertices]); neck_z = J['neck_f'] * H
rep = {}

# ---- 1. Fit the head onto the body's head: scale, turn, move (closest points, the worst fifth left out each round).
used = np.zeros(len(V), bool); used[np.unique(F[np.where(keep)[0]])] = True
top = V[:, 2].max(); src_i = np.where(ext & used)[0]
tgt = BV[BV[:, 2] > neck_z + 0.02 * H]; kd = KDTree(len(tgt))
for i, p in enumerate(tgt): kd.insert(p, i)
kd.balance()
wide = lambda P: np.percentile(P[:, 0], 99.5) - np.percentile(P[:, 0], 0.5)
head_src = V[src_i]; head_src = head_src[head_src[:, 2] > top - 0.6 * np.ptp(head_src[:, 2])]
s = wide(tgt) / wide(head_src); R = np.eye(3); t = np.array([0, tgt[:, 1].mean(), tgt[:, 2].max()]) - s * np.array([0, head_src[:, 1].mean(), top])
rng = np.random.default_rng(0); samp = rng.choice(src_i, min(4000, len(src_i)), replace=False)
for it in range(40):
    P = s * V[samp] @ R.T + t; near = [kd.find(p) for p in P]; Q = np.array([n[0][:] for n in near]); d = np.array([n[2] for n in near])
    ok = (d < np.percentile(d, 80)) & (P[:, 2] > neck_z + 0.02 * H); A, B = V[samp][ok], Q[ok]
    ca, cb = A.mean(0), B.mean(0); U_, S_, Vt = np.linalg.svd((B - cb).T @ (A - ca)); D = np.diag([1, 1, np.sign(np.linalg.det(U_ @ Vt))])
    R = U_ @ D @ Vt; s = float((S_ * np.diag(D)).sum() / ((A - ca) ** 2).sum()); t = cb - s * R @ ca
rep['head_fit'] = {'scale': round(s, 4), 'median_gap_mm': round(float(np.median(d[ok])) * 1000, 2), 'turn_deg': round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 2)}
tf = lambda P: s * P @ R.T + t
V0 = tf(V); OFF = {an: s * w['shape_offsets'][names.index(an)] @ R.T for an in arkit}

# ---- 2. The join. The head's neck skin ends in an open ring; everything of it below the chin is drawn onto the body.
idx = np.where(keep)[0]
# The head's own mesh had a bust; its skin below the base of the neck would lie over the shoulders like a collar. Leave it out.
# Heights are measured along the neck (from the Neck joint toward the Head joint), not straight up: a neck leans, and a level cut across a leaning neck is a slanted one.
NK = jt['Neck'].astype(float); AX = jt['Head'] - jt['Neck']; NL = float(np.linalg.norm(AX)); AX = AX / NL; along = lambda P: (np.asarray(P) - NK) @ AX
a_trim, a_full, a_top, a_cut = 0.22 * NL, 0.5 * NL, 0.92 * NL, 0.30 * NL   # the body ends just above the ring: left longer under the head's skin, it casts a shadow through it in the app
idx = idx[~(ext[F[idx]].all(1) & (along(V0[F[idx]]).max(1) < a_trim))]; Fk = F[idx]
used = np.zeros(len(V), bool); used[np.unique(Fk)] = True
edges = {}
for f in Fk:
    for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])): edges[tuple(sorted(e))] = edges.get(tuple(sorted(e)), 0) + 1
ring = np.unique([v for e, c in edges.items() if c == 1 for v in e]); ring = ring[ext[ring]]
ring = ring[V0[ring, 2] < np.median(V0[ext & used, 2])]                      # the neck's ring, not an eye or mouth edge
ring_set = set(ring.tolist()); zk = np.zeros(len(V0)); A0 = along(V0)
# At the front the chin is close above the neck, so the blend must end below it. At the back there is no such limit, and the
# back of the head's own neck is thicker than the body's: there the blend runs much higher, so the two meet without a step.
BD = np.array([0.0, 1.0, 0.0]); BD = BD - (BD @ AX) * AX; BD /= np.linalg.norm(BD); NR = 0.5 * J['neck_width']
bf = np.clip(((V0 - NK) - np.outer(A0, AX)) @ BD / NR, 0, 1); bf = bf * bf * (3 - 2 * bf)
TOP = a_top + bf * 1.1 * NL; FULL = a_full + bf * 0.2 * NL
def fade(i):
    k = float(np.clip((TOP[i] - A0[i]) / (TOP[i] - FULL[i]), 0, 1)); return k * k * (3 - 2 * k)


rep['join'] = {'ring_vertices': int(len(ring)), 'neck_length': round(NL, 4), 'neck_lean_deg': round(float(np.degrees(np.arccos(AX[2]))), 1), 'trim_full_top_cut_along_neck': [round(x, 4) for x in (a_trim, a_full, a_top, a_cut)]}
dg = bpy.context.evaluated_depsgraph_get(); bvh = BVHTree.FromObject(body, dg)
move = np.zeros_like(V0); zone = np.where(ext & used & (A0 < TOP))[0]; hitN = np.zeros_like(V0)
back = V0[:, 1] > np.median(V0[ext & used, 1])
for i in zone:
    base = V0[i] + (a_trim - A0[i]) * AX if i in ring_set else V0[i]      # the ring's vertices are slid to one level, so the edge is a clean line
    hit = bvh.find_nearest(Vector(base))
    if hit[0] is None: continue
    k = fade(i); zk[i] = k; hitN[i] = hit[1]
    lift = 0.0006 * float(np.clip((A0[i] - a_trim) / 0.004, 0, 1))             # the ring itself lies exactly on the body: an edge standing proud shows as a line
    move[i] = k * (np.array(hit[0]) + lift * np.array(hit[1]) - V0[i])
# The inside of the mouth and throat must not follow: only exterior skin moves. Smooth the pull so it leaves no step.
nb = [[] for _ in range(len(V0))]
for f in Fk:
    for x, y in ((0, 1), (1, 2), (2, 0)): nb[f[x]].append(f[y]); nb[f[y]].append(f[x])
for _ in range(10):
    m2 = move.copy()
    for i in zone:
        if i in ring_set: continue
        m2[i] = 0.5 * move[i] + 0.5 * np.mean(move[nb[i]], axis=0)
    move = m2
V1 = V0 + move
# Teeth sit a little deeper than the fit puts them (--teeth-back mm): with lips this full, the upper front teeth otherwise
# show over the lower lip in a pucker. Both rows move together so the bite is kept.
if '--teeth-back' in a:
    tb = float(a[a.index('--teeth-back') + 1]) / 1000.0; fwd = R @ np.array([0.0, -1.0, 0.0])
    tm = w['group_upper_teeth_and_gums'].astype(bool) | w['group_lower_teeth_and_gums'].astype(bool)
    V1[tm] -= fwd * tb; rep['teeth_moved_back_mm'] = tb * 1000
    tg = w['group_tongue'].astype(bool); V1[tg] -= fwd * (tb + 0.002)                # the tongue goes back with the teeth, and a little more: left behind, it came out through the lower lip
    if '--teeth-apart' in a:                                     # lower row down, upper row up: less tooth over the lip line
        ap = float(a[a.index('--teeth-apart') + 1]) / 1000.0; up = R @ np.array([0.0, 0.0, 1.0])
        V1[w['group_lower_teeth_and_gums'].astype(bool)] -= up * ap; V1[w['group_tongue'].astype(bool)] -= up * ap; V1[w['group_upper_teeth_and_gums'].astype(bool)] += up * ap; rep['teeth_apart_mm'] = ap * 1000
    if '--teeth-narrow' in a:                                    # a narrower arch, for a small mouth: the ends of the rows otherwise pass through the lips in a pucker
        k_ = float(a[a.index('--teeth-narrow') + 1]); side = R @ np.array([1.0, 0.0, 0.0]); c_ = V1[tm].mean(0)
        dx = (V1[tm] - c_) @ side; V1[tm] -= np.outer(dx * (1 - k_), side)
        for an in OFF: OFF[an][tm] -= np.outer((OFF[an][tm] @ side) * (1 - k_), side)
        rep['teeth_narrowed_to'] = k_
# Between the lower lip and the chin the skin was pushed out, shape by shape, to clear the teeth. Each push is right for
# its vertex but they are uneven, and once shading follows the shapes the unevenness shows as creases. Even out how the
# shapes move the skin there (not the lip's own edge, which must still meet the upper lip, and not the mouth corners).
lowreg = ext & used & w['group_lower_lip_region'].astype(bool) & ~w['group_lower_lip'].astype(bool)
cx = np.abs(V1[:, 0] - np.median(V1[ext & used, 0])); half = np.percentile(cx[w['group_lower_lip'].astype(bool) & used], 98)
# (The corners were first left out as smile lines; in a full smile the uneven pushes beside them read as tears, so they are evened too.)
sw = lowreg.astype(float)
for _ in range(4):
    for i in np.where(ext & used & (sw < 1))[0]:
        if any(sw[j] > 0 for j in nb[i]): sw[i] = max(sw[i], 0.5 * max(sw[j] for j in nb[i]))
sm_i = np.where(sw > 0)[0]; sm_nb = [np.array(nb[i]) for i in sm_i]
for an in OFF:
    o_ = OFF[an]
    if not np.abs(o_[sm_i]).max() > 1e-6: continue
    for _ in range(9):
        avg = np.array([o_[n_].mean(0) for n_ in sm_nb]); o_[sm_i] = o_[sm_i] + 0.6 * sw[sm_i, None] * (avg - o_[sm_i])
rep['join']['chin_vertices_evened'] = int(len(sm_i))
rep['join']['largest_pull_mm'] = round(float(np.linalg.norm(move, axis=1).max()) * 1000, 1); rep['join']['median_pull_mm'] = round(float(np.median(np.linalg.norm(move[zone], axis=1))) * 1000, 1)

# ---- 3. Head weights from the body before it is cut: face rigid on Head, the neck as the body there.
gname = [g.name for g in body.vertex_groups]; bw = [{gname[g.group]: g.weight for g in v.groups} for v in body.data.vertices]
# The app turns the head with the Head bone alone. With automatic weights the body's neck follows the Neck bone, so a turn
# of the head would stop dead at the join. Give the whole neck a share of the Head bone that grows from nothing at its base
# to all of it under the skull, so a turn is spread along it as a twist.
BA = along(BV); rad = np.linalg.norm((BV - NK) - np.outer(BA, AX), axis=1); a0, a1 = -0.35 * NL, 0.9 * NL; twisted = 0
for i in np.where((BA > a0) & (rad < 1.7 * NR + 0.6 * np.clip(-BA, 0, None)))[0]:
    h = float(np.clip((BA[i] - a0) / (a1 - a0), 0, 1)); h = h * h * (3 - 2 * h); d_ = bw[i]
    if d_.get('Head', 0) >= h: continue
    rest = {g: x for g, x in d_.items() if g != 'Head'}; tot = sum(rest.values()) or 1.0
    bw[i] = {**{g: x / tot * (1 - h) for g, x in rest.items()}, 'Head': h}; twisted += 1
    for g_ in body.vertex_groups: g_.remove([int(i)])
    for g, x in bw[i].items():
        if x > 1e-4: body.vertex_groups[g].add([int(i)], x, 'REPLACE')
rep['join']['neck_vertices_sharing_head_turn'] = twisted
kb = KDTree(len(BV))
for i, p in enumerate(BV): kb.insert(p, i)
kb.balance()
weights = []
for i in range(len(V1)):
    if not used[i]: weights.append({}); continue
    if not ext[i] or A0[i] >= TOP[i]: weights.append({'Head': 1.0}); continue
    k = float(np.clip((TOP[i] - A0[i]) / (TOP[i] - (a_cut + 0.06 * NL)), 0, 1)); near = bw[kb.find(Vector(V1[i]))[1]]   # exactly the body's weights wherever the body lies under this skin: otherwise the two part when posed and the edge shows
    mix = {g: k * x for g, x in near.items()}; mix['Head'] = mix.get('Head', 0) + (1 - k); weights.append(mix)

# ---- 4. Body: colour to the head's at the join, then lose its own head. Push what is left under the head's neck skin inward.
skin_img = bpy.data.images.load(os.path.join(td, 'skin.png')); sp = np.array(skin_img.pixels[:]).reshape(skin_img.size[1], skin_img.size[0], 4)
def head_colour(tris):
    c = []
    for ti in tris:
        uv = TUV[idx[ti]].mean(0); x = int(uv[0] % 1 * (sp.shape[1] - 1)); y = int(uv[1] % 1 * (sp.shape[0] - 1)); c.append(sp[y, x, :3])
    return np.percentile(np.array(c), 75, axis=0)                     # the lit, unblushed skin: a median takes in the cheeks' pink
# Compare like with like: the face on the head against the face the body came with (the head's neck is in shadow in its texture).
mid_y = float(np.median(V1[ext & used, 1]))
low = np.where((ext[Fk].all(1)) & (along(V1[Fk]).mean(1) > a_top + 0.03) & (V1[Fk][:, :, 1].mean(1) < mid_y - 0.02) & (TILE[idx] == 1001))[0][::5]
bmat = body.data.materials[0]; btex = next(n for n in bmat.node_tree.nodes if n.type == 'TEX_IMAGE' and any(l.to_socket.name == 'Base Color' for l in n.outputs['Color'].links))
bimg = btex.image; bp = np.array(bimg.pixels[:]).reshape(bimg.size[1], bimg.size[0], 4); buv = body.data.uv_layers.active.data
bc = []
for p in body.data.polygons:
    if along(p.center) > a_top + 0.03 and p.normal.y < -0.5 and p.index % 3 == 0:
        uv = np.mean([buv[li].uv[:] for li in p.loop_indices], axis=0); bc.append(bp[int(uv[1] % 1 * (bp.shape[0] - 1)), int(uv[0] % 1 * (bp.shape[1] - 1)), :3])
hc, bcm = head_colour(low), np.percentile(np.array(bc), 75, axis=0); gain = np.clip(hc / np.maximum(bcm, 1e-3), 0.6, 1.6)
# Meet in the middle: the body moves half the way to the head and the head half the way to the body, so neither is pushed far from how it was painted.
gain = np.sqrt(gain); sp[:, :, :3] = np.clip(sp[:, :, :3] / gain, 0, 1)
bp[:, :, :3] = np.clip(bp[:, :, :3] * gain, 0, 1); new = bpy.data.images.new('body_colour', bimg.size[0], bimg.size[1]); new.pixels = bp.ravel().tolist()
new.filepath_raw = os.path.join(os.path.dirname(dst), 'body_colour.png'); new.file_format = 'PNG'; new.save(); btex.image = new
rep['colour'] = {'head_at_join': hc.round(3).tolist(), 'body_at_join': bcm.round(3).tolist(), 'gain_on_body_and_inverse_on_head': gain.round(3).tolist()}
# The head's neck is painted from its own mesh, lit and shaded its own way. Fade it into the body's colour toward the ring,
# so the two skins are one colour where they meet.
vcol = {}
for i in np.where(zk > 0)[0]:
    hit = bvh.find_nearest(Vector(V1[i]))
    if hit[2] is None: continue
    p = body.data.polygons[hit[2]]; uv = np.mean([buv[li].uv[:] for li in p.loop_indices], axis=0)
    y_, x_ = int(uv[1] % 1 * (bp.shape[0] - 1)), int(uv[0] % 1 * (bp.shape[1] - 1)); vcol[int(i)] = bp[max(y_ - 3, 0):y_ + 4, max(x_ - 3, 0):x_ + 4, :3].reshape(-1, 3).mean(0)
# One texel per vertex is speckle, not skin colour: even it out over the neighbours so the fade carries the tone only.
for _ in range(12):
    nxt = {}
    for i, c in vcol.items():
        ns = [vcol[j] for j in nb[i] if j in vcol]; nxt[i] = 0.4 * c + 0.6 * np.mean(ns, axis=0) if ns else c
    vcol = nxt
painted = 0; Ht, Wt = sp.shape[:2]
# Texel by texel, the colour the body has at the nearest point of its surface: this carries the body's own painted shading
# across the join. (A smoothed colour per vertex matched on average but left a flat band that showed as a faint step.)
assert all(len(p_.vertices) == 3 for p_ in body.data.polygons), 'body must be triangles'
PV = np.array([[body.data.vertices[v].co[:] for v in p_.vertices] for p_ in body.data.polygons]); PUV = np.array([[buv[li].uv[:] for li in p_.loop_indices] for p_ in body.data.polygons])
PN = np.array([[body.data.vertices[v].normal[:] for v in p_.vertices] for p_ in body.data.polygons])
def body_colour(pos):
    hits = [bvh.find_nearest(Vector(q)) for q in pos]; fi = np.array([h_[2] if h_[2] is not None else 0 for h_ in hits]); loc = np.array([h_[0][:] if h_[0] is not None else (0, 0, 0) for h_ in hits])
    a_, b_, c_ = PV[fi, 0], PV[fi, 1], PV[fi, 2]; v0, v1, v2 = b_ - a_, c_ - a_, loc - a_
    d00, d01, d11, d20, d21 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1), (v2 * v0).sum(1), (v2 * v1).sum(1); den = d00 * d11 - d01 * d01; den[np.abs(den) < 1e-18] = 1e-18
    bv_ = (d11 * d20 - d01 * d21) / den; bw_ = (d00 * d21 - d01 * d20) / den; bc3 = np.clip(np.stack([1 - bv_ - bw_, bv_, bw_], 1), 0, 1); bc3 /= bc3.sum(1, keepdims=True)
    uv_ = (bc3[:, :, None] * PUV[fi]).sum(1) % 1; x_ = uv_[:, 0] * (bp.shape[1] - 1); y_ = uv_[:, 1] * (bp.shape[0] - 1); x0_, y0_ = np.floor(x_).astype(int), np.floor(y_).astype(int)
    x1_, y1_ = np.minimum(x0_ + 1, bp.shape[1] - 1), np.minimum(y0_ + 1, bp.shape[0] - 1); fx, fy = (x_ - x0_)[:, None], (y_ - y0_)[:, None]
    return (bp[y0_, x0_, :3] * (1 - fx) + bp[y0_, x1_, :3] * fx) * (1 - fy) + (bp[y1_, x0_, :3] * (1 - fx) + bp[y1_, x1_, :3] * fx) * fy
for ti in range(len(Fk)):
    f = Fk[ti]
    if TILE[idx[ti]] != 1001 or not all(int(v) in vcol for v in f) or zk[f].max() <= 0: continue
    uvp = TUV[idx[ti]] % 1 * [Wt - 1, Ht - 1]; x0, y0 = np.floor(uvp.min(0)).astype(int) - 2; x1, y1 = np.ceil(uvp.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, Wt - 1), min(y1, Ht - 1)
    if x1 <= x0 or y1 <= y0: continue
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); T = np.array([[uvp[0, 0] - uvp[2, 0], uvp[1, 0] - uvp[2, 0]], [uvp[0, 1] - uvp[2, 1], uvp[1, 1] - uvp[2, 1]]])
    if abs(np.linalg.det(T)) < 1e-9: continue
    l = np.linalg.solve(T, np.stack([gx.ravel() - uvp[2, 0], gy.ravel() - uvp[2, 1]])); b3 = np.stack([l[0], l[1], 1 - l[0] - l[1]], 1)
    ins = (b3 > -0.6).all(1); b3 = np.clip(b3, 0, 1); b3 /= b3.sum(1, keepdims=True)
    kk = (b3 @ zk[f])[:, None]; kk = np.clip(kk * 1.6, 0, 1); col = b3 @ np.array([vcol[int(v)] for v in f])
    near_ = ins & (kk[:, 0] > 0.02)
    if near_.any():                                               # exact where the body is close under the skin; the smoothed tone further up, where the two surfaces part
        ex = body_colour(b3[near_] @ V1[f]); wgt = np.clip((kk[near_] - 0.5) / 0.4, 0, 1); col[near_] = wgt * ex + (1 - wgt) * col[near_]
    yy, xx = gy.ravel()[ins], gx.ravel()[ins]; sp[yy, xx, :3] = (1 - kk[ins]) * sp[yy, xx, :3] + kk[ins] * col[ins]; painted += int(ins.sum())
# The corners of the mouth. Two things read as black cracks there: the dark line the source picture had between the lips,
# painted onto the skin at the corners, and the dark lining of the mouth showing where the lips do not quite seal. So the
# lining just inside the lips is painted as lip (darkening inward) and stays on the skin's texture, and texels on the
# lips and round them that are much darker than their neighbours are repainted from those neighbours.
def raster(ti, tol=-0.3):
    uvp = TUV[idx[ti]] % 1 * [Wt - 1, Ht - 1]; x0, y0 = np.floor(uvp.min(0)).astype(int) - 2; x1, y1 = np.ceil(uvp.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, Wt - 1), min(y1, Ht - 1)
    T = np.array([[uvp[0, 0] - uvp[2, 0], uvp[1, 0] - uvp[2, 0]], [uvp[0, 1] - uvp[2, 1], uvp[1, 1] - uvp[2, 1]]])
    if x1 <= x0 or y1 <= y0 or abs(np.linalg.det(T)) < 1e-9: return None
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); l = np.linalg.solve(T, np.stack([gx.ravel() - uvp[2, 0], gy.ravel() - uvp[2, 1]]))
    b3 = np.stack([l[0], l[1], 1 - l[0] - l[1]], 1); ins = (b3 > tol).all(1); b3 = np.clip(b3[ins], 0, 1); return gy.ravel()[ins], gx.ravel()[ins], b3 / b3.sum(1, keepdims=True)
lipv = (w['group_upper_lip'].astype(bool) | w['group_lower_lip'].astype(bool)) & used; lipreg = (w['group_upper_lip_region'].astype(bool) | w['group_lower_lip_region'].astype(bool) | lipv) & ext & used
sockv = w['group_mouth_sock'].astype(bool) & ~ext & used
kl = KDTree(int(lipv.sum())); lip_i = np.where(lipv)[0]
for n_, i in enumerate(lip_i): kl.insert(Vector(V1[i]), n_)
kl.balance(); INNER = 0.009; dlip = np.full(len(V1), 9.0)
for i in np.where(sockv)[0]: dlip[i] = kl.find(Vector(V1[i]))[2]
lipmask = np.zeros((Ht, Wt), bool); regmask = np.zeros((Ht, Wt), bool); inner_faces = set()
for ti in range(len(Fk)):
    f = Fk[ti]
    if TILE[idx[ti]] != 1001: continue
    if lipv[f].all() or lipreg[f].all():
        r = raster(ti)
        if r is not None: regmask[r[0], r[1]] = True; lipmask[r[0], r[1]] |= bool(lipv[f].all())
    elif (sockv[f] | lipv[f]).all() and sockv[f].any() and dlip[f][sockv[f]].min() < INNER: inner_faces.add(ti)
lum = sp[:, :, :3] @ np.array([0.3, 0.59, 0.11]); lipcol = np.median(sp[lipmask][:, :3], axis=0) if lipmask.any() else np.array([0.75, 0.45, 0.42])
def grow(m, n):
    for _ in range(n):
        g_ = m.copy(); g_[1:] |= m[:-1]; g_[:-1] |= m[1:]; g_[:, 1:] |= m[:, :-1]; g_[:, :-1] |= m[:, 1:]; m = g_
    return m
med = np.median(lum[regmask]); dark = grow(regmask & (lum < 0.62 * med), 2) & grow(regmask, 1)
if dark.any():
    ys, xs = np.where(dark); y0, y1, x0, x1 = max(ys.min() - 8, 0), min(ys.max() + 9, Ht), max(xs.min() - 8, 0), min(xs.max() + 9, Wt)
    C = sp[y0:y1, x0:x1, :3].copy(); todo = dark[y0:y1, x0:x1].copy()
    for _ in range(200):                                          # fill inward from the sound texels round each dark patch
        if not todo.any(): break
        ok_ = ~todo; acc_ = np.zeros_like(C); cnt = np.zeros(todo.shape)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.roll(np.roll(C * ok_[:, :, None], dy, 0), dx, 1); so = np.roll(np.roll(ok_, dy, 0), dx, 1); acc_ += sh; cnt += so
        fill = todo & (cnt > 0); C[fill] = acc_[fill] / cnt[fill][:, None]; todo &= ~fill
    sp[y0:y1, x0:x1, :3] = C
for ti in inner_faces:
    r = raster(ti, tol=-0.6)
    if r is None: continue
    f = Fk[ti]; dv = np.where(sockv[f], dlip[f], 0.0); shade = 1.0 - 0.55 * np.clip((r[2] @ dv) / INNER, 0, 1); sp[r[0], r[1], :3] = lipcol[None, :] * shade[:, None]
rep['mouth'] = {'dark_texels_repainted': int(dark.sum()), 'inner_lip_faces_painted': len(inner_faces), 'lip_colour': np.round(lipcol, 3).tolist()}
joined = bpy.data.images.new('skin_joined', Wt, Ht); joined.pixels = sp.ravel().tolist(); joined.filepath_raw = os.path.join(os.path.dirname(dst), 'skin_joined.png'); joined.file_format = 'PNG'; joined.save(); skin_img = joined
rep['colour']['neck_texels_blended'] = painted
bsdf = next(n for n in bmat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
for sock in ('Metallic', 'Roughness', 'Normal'):
    for l in list(bsdf.inputs[sock].links): bmat.node_tree.links.remove(l)
bsdf.inputs['Metallic'].default_value = 0.0; bsdf.inputs['Roughness'].default_value = 0.6; bmat.name = 'body'
import bmesh
bm = bmesh.new(); bm.from_mesh(body.data)
# The body goes wherever the head's skin covers it (left under the skin it casts a shadow through it in the app, which shows
# the join as a line), and stays wherever that skin's uneven lower edge does not reach (cut level with it, holes open up).
hb = BVHTree.FromPolygons([Vector(p_) for p_ in V1], [tuple(int(x) for x in f_) for f_ in Fk if ext[f_].all()]); a_all = 0.36 * NL
def covered(v):
    for sgn in (1.0, -1.0):
        hit = hb.ray_cast(v.co - v.normal * sgn * 0.0005, v.normal * sgn, 0.008)
        if hit[0] is not None: return True
    return False
cov = {v for v in bm.verts if along(v.co) > a_trim + 0.003 and covered(v)}
for _ in range(2): cov = {v for v in cov if all(e.other_vert(v) in cov or along(e.other_vert(v).co) > a_trim + 0.003 for e in v.link_edges)}   # keep a covered rim two vertices wide, so no hole can open at the edge
gone = [v for v in bm.verts if along(v.co) > a_all or v in cov]; bmesh.ops.delete(bm, geom=gone, context='VERTS')
for v in bm.verts:
    av = along(v.co)
    if av > a_trim + 0.001 and (Vector(v.co) - Vector(NK)).length < 3 * NL:      # only what the head's skin covers sinks: a dip below the ring would show as a groove
        k = min(1.0, (av - (a_trim + 0.001)) / 0.006); v.co -= v.normal * 0.0025 * k
bm.to_mesh(body.data); bm.free(); body.data.update()
rep['body'] = {'vertices_cut': len(gone), 'vertices_left': len(body.data.vertices)}

# ---- 5. Build the head object, skin it, export.
me = bpy.data.meshes.new('Head'); me.from_pydata(V1.tolist(), [], Fk.tolist()); me.update(); ob = bpy.data.objects.new('Head', me); bpy.context.scene.collection.objects.link(ob)
def mat(name, image=None, rgb=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); b.inputs['Roughness'].default_value = 0.6
    if image:
        tx = m.node_tree.nodes.new('ShaderNodeTexImage'); tx.image = image if not isinstance(image, str) else bpy.data.images.load(os.path.join(td, image)); m.node_tree.links.new(tx.outputs['Color'], b.inputs['Base Color'])
    else: b.inputs['Base Color'].default_value = (*rgb, 1)
    me.materials.append(m)
mat('skin', skin_img); mat('eye_l', 'eye_l.png'); mat('eye_r', 'eye_r.png'); mat('teeth', rgb=(0.9, 0.88, 0.8)); mat('gums', rgb=(0.6, 0.25, 0.25)); mat('mouth', rgb=(0.16, 0.045, 0.045))
sock = w['group_mouth_sock'].astype(bool)
uvl = me.uv_layers.new(name='UVMap')
for p in me.polygons:
    p.use_smooth = True; ti = idx[p.index]; tile = int(TILE[ti]); f = F[ti]
    if tile == 1001 and (sock[f] & ~ext[f]).all() and p.index not in inner_faces: p.material_index = 5; continue      # the lining of the mouth: dark, so an open mouth with no teeth reads as a mouth
    p.material_index = 0 if tile == 1001 else 1 if tile == 1002 else 2 if tile == 1004 else (3 if vm[f].min() == 4 else 4)
    for li in p.loop_indices:
        k = int(np.where(f == me.loops[li].vertex_index)[0][0]); uvl.data[li].uv = (float(TUV[ti, k, 0]), float(TUV[ti, k, 1]))
ob.shape_key_add(name='Basis', from_mix=False)
for an in arkit:
    k = ob.shape_key_add(name=an, from_mix=False); k.value = 0.0; k.data.foreach_set('co', (V1 + OFF[an]).astype(np.float32).ravel())
for g in gname: ob.vertex_groups.new(name=g)
for i, mix in enumerate(weights):
    tot = sum(mix.values())
    for g, x in mix.items():
        if x > 1e-4: ob.vertex_groups[g].add([i], x / tot, 'REPLACE')
# vertices the kept faces do not use are loose: remove them, they would export as points
bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS'); bm.to_mesh(me); bm.free()
# Shade the head's neck as the body is shaded where it lies on it, or the join shows as a change of light.
me.update(); remap = np.cumsum(used) - 1; own = np.array([v.normal[:] for v in me.vertices]); cn = own.copy()
# The body's smooth normal at the nearest point, from its vertex normals: the nearest face's own normal is flat and uneven
# from face to face, which lit the join differently from the body beside it.
def body_normal(q):
    h_ = bvh.find_nearest(Vector(q))
    if h_[2] is None: return None
    a_, b_, c_ = PV[h_[2]]; v0, v1, v2 = b_ - a_, c_ - a_, np.array(h_[0][:]) - a_; d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1; den = d00 * d11 - d01 * d01
    if abs(den) < 1e-18: return np.array(h_[1][:])
    bv_ = (d11 * d20 - d01 * d21) / den; bw_ = (d00 * d21 - d01 * d20) / den; bc = np.clip([1 - bv_ - bw_, bv_, bw_], 0, 1); n_ = bc @ PN[h_[2]]; return n_ / max(np.linalg.norm(n_), 1e-9)
for i in np.where(used & (zk > 0))[0]:
    bn_ = body_normal(V1[i]); bn_ = hitN[i] if bn_ is None else bn_
    j = remap[i]; kq = min(1.0, zk[i] * 1.5); n_ = (1 - kq) * own[j] + kq * bn_; cn[j] = n_ / max(np.linalg.norm(n_), 1e-9)
me.normals_split_custom_set_from_vertices(cn.tolist())
ob.parent = rig; md = ob.modifiers.new('Armature', 'ARMATURE'); md.object = rig
bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_morph=True, export_morph_normal=True, export_animations=False, export_yup=True, export_skins=True,
                          export_image_format='JPEG', export_jpeg_quality=92, export_def_bones=False)
rep['out'] = {'file': dst, 'mb': round(os.path.getsize(dst) / 1e6, 1), 'shapes': len(arkit), 'head_vertices': len(me.vertices)}
if rpath: json.dump(rep, open(rpath, 'w'), indent=1)
print('ASSEMBLED', json.dumps(rep))
