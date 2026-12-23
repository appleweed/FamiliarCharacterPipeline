"""Fit GNM Body (one mesh: body, head, hands) to a character made the present way: a fitted GNM head on a MakeHuman body.

python fit_gnm_body.py <warped_clean.npz> <uv.npz> <mh_body.npz> <mh_body.npz.bones.json> <joints.json> <head_to_body.npy> <out dir>

A test of the body model that came out as a preview on 2026-12-21. The head has the same layout as GNM Head, so every
head vertex has a known target; the body has none, and is fitted by closest points to the MakeHuman surface, started
from the two rigs' joints. Everything is worked in the model's frame: metres, Y up, facing +Z.
"""
import sys, json, os
import numpy as np
import jax, jax.numpy as jnp, optax, trimesh
from scipy.spatial import cKDTree
from gnm.shape import gnm_numpy, gnm_jax, gnm_utils

wp, uvp, bp, bonesp, jp, mapp, out = sys.argv[1:8]; os.makedirs(out, exist_ok=True)
V4 = gnm_numpy.GNMMajorVersion.V4
gn = gnm_numpy.GNM.from_remote(version=V4, variant=gnm_numpy.GNMVariant.BODY); g = gnm_jax.GNM.from_gnm(gn)
names = list(gn.joint_names); NJ = len(names); NV = gn.num_vertices
toy = lambda P: np.stack([P[..., 0], P[..., 2], -P[..., 1]], -1)          # Blender (Z up, facing -Y) -> model (Y up, facing +Z)

# ---- targets
mh = np.load(bp); MV = mh['V']; MF = mh['F']; bones = json.load(open(bonesp)); J = json.load(open(jp)); H = J['height']; neck_z = J['neck_f'] * H
assert bones['LeftArm'][0][0] > 0, 'the body is expected with its left at +X'
w = np.load(wp, allow_pickle=True); u = np.load(uvp); HV = w['gnm_vertices_world'].astype(np.float64); HF = w['gnm_faces']; ext = w['group_skin_exterior'].astype(bool)
# The head onto the body's head, exactly as assemble_character.py does it (scale, turn, move by closest points).
used = np.zeros(len(HV), bool); used[np.unique(HF[np.where(u['keep'])[0]])] = True
top = HV[:, 2].max(); src_i = np.where(ext & used)[0]; tgt = MV[MV[:, 2] > neck_z + 0.02 * H]; kd = cKDTree(tgt)
wide = lambda P: np.percentile(P[:, 0], 99.5) - np.percentile(P[:, 0], 0.5)
hs = HV[src_i]; hs = hs[hs[:, 2] > top - 0.6 * np.ptp(hs[:, 2])]
s = wide(tgt) / wide(hs); R = np.eye(3); t = np.array([0, tgt[:, 1].mean(), tgt[:, 2].max()]) - s * np.array([0, hs[:, 1].mean(), top])
samp = np.random.default_rng(0).choice(src_i, min(4000, len(src_i)), replace=False)
for it in range(40):
    P = s * HV[samp] @ R.T + t; d, n = kd.query(P); ok = (d < np.percentile(d, 80)) & (P[:, 2] > neck_z + 0.02 * H); A, B = HV[samp][ok], tgt[n][ok]
    ca, cb = A.mean(0), B.mean(0); U_, S_, Vt = np.linalg.svd((B - cb).T @ (A - ca)); D = np.diag([1, 1, np.sign(np.linalg.det(U_ @ Vt))])
    R = U_ @ D @ Vt; s = float((S_ * np.diag(D)).sum() / ((A - ca) ** 2).sum()); t = cb - s * R @ ca
HB = s * HV @ R.T + t                                                      # the head, on the body, Blender frame
head_map = np.load(mapp)                                                   # head-model vertex -> body-model vertex
teeth = w['group_upper_teeth_and_gums'] | w['group_lower_teeth_and_gums'] | w['group_tongue']
_w = np.array(gn.without_helper_joints().skinning_weights); head_w = (_w[names.index('head')] + _w[names.index('left_eye')] + _w[names.index('right_eye')])[head_map]
hmask = (head_w > 0.5) & ~teeth.astype(bool)                               # what the head bone carries: not the neck, which is the body's, and not the teeth
head_idx = jnp.array(head_map[hmask]); head_tgt = jnp.array(toy(HB[hmask]), jnp.float32)
print('head: scale %.4f, %d of %d vertices used as targets' % (s, hmask.sum(), len(HB)))

MVy = toy(MV); MFy = MF[:, [0, 2, 1]] if False else MF                     # a proper rotation: winding is kept
mesh = trimesh.Trimesh(MVy, MFy, process=False); SP, fi = trimesh.sample.sample_surface(mesh, 160000, seed=0); SN = mesh.face_normals[fi]
if np.mean((mesh.vertex_normals * (MVy - MVy.mean(0))).sum(1) > 0) < 0.5: SN = -SN
bj = {k: toy(np.array(v[0])) for k, v in bones.items()}; bt = {k: toy(np.array(v[1])) for k, v in bones.items()}
neck_y = neck_z
def in_hand(P, side):                                                      # past the wrist, along the forearm
    a, b = bj[side + 'ForeArm'], bj[side + 'Hand']; ax = (b - a) / np.linalg.norm(b - a); return ((P - b) @ ax > -0.01) & (np.linalg.norm(P - b, axis=1) < 0.25)
keep_s = (SP[:, 1] < neck_y + 0.045 * H) & ~in_hand(SP, 'Left') & ~in_hand(SP, 'Right')
SP, SN = SP[keep_s], SN[keep_s]; skd = cKDTree(SP)

pair = {'hips': 'Hips', 'spine_1': 'Spine', 'spine_2': 'Spine1', 'spine_3': 'Spine2', 'neck': 'Neck', 'head': 'Head'}
for a, b in (('left', 'Left'), ('right', 'Right')):
    pair.update({a + '_shoulder': b + 'Shoulder', a + '_arm': b + 'Arm', a + '_elbow': b + 'ForeArm', a + '_hand': b + 'Hand', a + '_leg': b + 'UpLeg', a + '_knee': b + 'Leg', a + '_foot': b + 'Foot', a + '_toe_base': b + 'ToeBase'})
    for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'): pair['%s_hand_%s_1' % (a, f.lower())] = '%sHand%s1' % (b, f)      # the knuckles fix how the wrist is turned
limb = [k for k in pair if k.split('_', 1)[-1] in ('arm', 'elbow', 'hand', 'leg', 'knee', 'foot', 'toe_base') or '_hand_' in k]
jw = np.array([1.0 if k in limb else 0.25 for k in pair]); knuckle = jnp.array([1.0 if '_hand_' in k else 0.0 for k in pair], jnp.float32); ji = jnp.array([names.index(k) for k in pair]); jtgt = jnp.array(np.array([bj[v] for v in pair.values()]), jnp.float32); jw = jnp.array(jw, jnp.float32)

# ---- what may change
idx = gnm_utils.region_to_component_indices_map(gnm_utils.BasisType.IDENTITY, gn)
sig = np.ones(gn.identity_dim, np.float32); sig[np.array(idx['skel'])] = np.linalg.norm(np.array(gn.skeletal_pca_mapping), axis=0)
free_id = np.zeros(gn.identity_dim, np.float32)
for r in ('skel', 'body', 'face', 'eyes'): free_id[np.array(idx[r])] = 1
free_rot = np.array([0.0 if ('_hand_' in n or n.endswith('_eye')) else 1.0 for n in names], np.float32)[:, None]
regw = np.ones(gn.identity_dim, np.float32); regw[np.array(idx['face'])] = 0.15; regw = jnp.array(regw)      # the face has a target for every vertex, so it is held least
sig, free_id, free_rot = jnp.array(sig), jnp.array(free_id), jnp.array(free_rot)
grp = lambda n: np.array(gn.vertex_group_indices(n))
is_head = np.zeros(NV, bool); is_head[head_map[hmask]] = True
no_icp = is_head.copy()
for n in ('left_hand', 'right_hand'): no_icp[grp(n)] = True
skin = np.zeros(NV, bool); skin[grp('skin')] = True
body_v = np.where(skin & ~no_icp)[0]; tris = jnp.array(np.array(gn.triangles))
print('body: %d vertices fitted by closest point, %d surface samples' % (len(body_v), len(SP)))

def model(p):
    ident = p['id'] * free_id * sig; rot = p['rot'] * free_rot
    v = g(identity=ident, rotations=rot, translation=p['t'])
    jt = g.get_posed_joint_transforms(ident, rot, p['t'])[..., :3, 3]
    return v, jt

def normals(v):
    a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]; fn = jnp.cross(b - a, c - a)
    n = jnp.zeros_like(v).at[tris[:, 0]].add(fn).at[tris[:, 1]].add(fn).at[tris[:, 2]].add(fn)
    return n / (jnp.linalg.norm(n, axis=1, keepdims=True) + 1e-12)

def loss(p, c):
    v, jt = model(p); L = {}
    L['joint'] = jnp.sum((c['wj'] * jw + 30.0 * knuckle)[:, None] * (jt[ji] - jtgt) ** 2) / len(pair)      # the knuckles stay as targets to the end: nothing else says which way a hand faces
    L['head'] = c['wh'] * jnp.mean(jnp.sum((v[head_idx] - head_tgt) ** 2, -1))
    dv = v[c['bi']] - c['bq']; L['body'] = c['wb'] * jnp.sum(c['bw'] * (jnp.sum(dv * c['bn'], -1) ** 2 + 0.1 * jnp.sum(dv ** 2, -1))) / (jnp.sum(c['bw']) + 1e-9)
    L['back'] = c['wb'] * 0.5 * jnp.sum(c['rw'] * jnp.sum((v[c['ri']] - c['rp']) ** 2, -1)) / (jnp.sum(c['rw']) + 1e-9)
    z = p['id'] * free_id; L['reg'] = c['wr'] * (jnp.sum(regw * z ** 2) / 352) + 3e-4 * jnp.sum((p['rot'] * free_rot) ** 2) / NJ
    return sum(L.values()), L

@jax.jit
def step(p, st, c):
    (l, L), gr = jax.value_and_grad(loss, has_aux=True)(p, c); up, st = opt.update(gr, st, p); return optax.apply_updates(p, up), st, l, L
fwd = jax.jit(lambda p: (model(p)[0], normals(model(p)[0])))

NB = len(body_v); rsel = np.random.default_rng(1).choice(len(SP), 30000, replace=False)
def match(p, reach):
    v, n = map(np.asarray, fwd(p)); d, k = skd.query(v[body_v]); ok = (d < reach) & ((n[body_v] * SN[k]).sum(1) > 0.2)
    bk = cKDTree(v[body_v]); d2, k2 = bk.query(SP[rsel]); ok2 = (d2 < reach) & ((n[body_v][k2] * SN[rsel]).sum(1) > 0.2)
    return dict(bi=jnp.array(body_v), bq=jnp.array(SP[k], jnp.float32), bn=jnp.array(SN[k], jnp.float32), bw=jnp.array(ok, jnp.float32),
                ri=jnp.array(body_v[k2]), rp=jnp.array(SP[rsel], jnp.float32), rw=jnp.array(ok2, jnp.float32)), float(np.median(d[ok])) if ok.any() else 0, float(ok.mean())

p = dict(id=jnp.zeros(gn.identity_dim, jnp.float32), rot=jnp.zeros((NJ, 3), jnp.float32), t=jnp.zeros(3, jnp.float32))
opt = optax.adam(optax.piecewise_constant_schedule(0.02, {1200: 0.5, 2000: 0.5})); st = opt.init(p)
plan = [(250, 0.0, 0.0, 1.0, 0.10), (250, 30.0, 30.0, 1.0, 0.08), (300, 100.0, 100.0, 0.3, 0.06), (300, 100.0, 150.0, 0.1, 0.04), (300, 100.0, 200.0, 0.03, 0.03), (300, 100.0, 200.0, 0.0, 0.025), (300, 100.0, 200.0, 0.0, 0.02), (300, 100.0, 200.0, 0.0, 0.02)]
for si, (n, wh, wb, wj, reach) in enumerate(plan):
    c, med, frac = match(p, reach); c.update(wh=wh, wb=wb, wj=wj * 100.0, wr=3e-3)
    for i in range(n): p, st, l, L = step(p, st, c)
    print('stage %d: loss %.5f  %s  body matched %.0f%% median %.1f mm' % (si, float(l), ' '.join('%s %.5f' % (k, float(x)) for k, x in L.items()), frac * 100, med * 1000), flush=True)

# ---- how close it came
v, n = map(np.asarray, fwd(p)); ident = np.asarray(p['id'] * free_id * sig); rot = np.asarray(p['rot'] * free_rot)
he = np.linalg.norm(v[head_map[hmask]] - toy(HB[hmask]), axis=1) * 1000
d, k = skd.query(v[body_v]); pl = np.abs(((v[body_v] - SP[k]) * SN[k]).sum(1)) * 1000
bk = cKDTree(v[skin]); d2, _ = bk.query(SP); d2 = d2 * 1000
z = np.asarray(p['id'] * free_id); rep = {'head_scale': round(s, 4),
       'head_error_mm': {'median': round(float(np.median(he)), 2), 'p90': round(float(np.percentile(he, 90)), 2), 'max': round(float(he.max()), 2)},
       'body_to_makehuman_mm': {'median': round(float(np.median(pl)), 2), 'p90': round(float(np.percentile(pl, 90)), 2), 'p99': round(float(np.percentile(pl, 99)), 2)},
       'makehuman_to_body_mm': {'median': round(float(np.median(d2)), 2), 'p90': round(float(np.percentile(d2, 90)), 2), 'p99': round(float(np.percentile(d2, 99)), 2)},
       'identity_in_sigmas': {r: {'rms': round(float(np.sqrt(np.mean(z[np.array(idx[r])] ** 2))), 2), 'max': round(float(np.abs(z[np.array(idx[r])]).max()), 2)} for r in ('skel', 'body', 'face', 'eyes')},
       'height_m': round(float(v[:, 1].max() - v[:, 1].min()), 4)}
print(json.dumps(rep, indent=1))
json.dump(rep, open(os.path.join(out, 'fit_report.json'), 'w'), indent=1)
np.savez(os.path.join(out, 'fit.npz'), identity=ident, rotations=rot, translation=np.asarray(p['t']), vertices=v, head_target=toy(HB), head_mask=hmask, head_map=head_map, head_scale=s, head_R=R, head_t=t)
trimesh.Trimesh(v, np.array(gn.triangles), process=False).export(os.path.join(out, 'fit.obj')); mesh.export(os.path.join(out, 'makehuman.obj'))
trimesh.Trimesh(toy(HB), HF, process=False).export(os.path.join(out, 'head_target.obj'))
