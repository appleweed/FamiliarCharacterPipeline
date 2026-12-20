"""Collision pass on the warped GNM head itself (for when that head is the one delivered).

python collide_warped.py <warped.npz> <out.npz>
1. Outer skin (not lips) may not sink into the teeth and gums deeper than at rest: each shape at three strengths, and mixed
   with an open jaw. 2. The mouth lining may not come out through the outer skin.
"""
import sys, json
import numpy as np, scipy.sparse as sp
from scipy.spatial import cKDTree
w = np.load(sys.argv[1], allow_pickle=True); d = {k: w[k] for k in w.files}
V = w['gnm_vertices_world']; F = w['gnm_faces']; D = w['shape_offsets'].astype(np.float64); names = [str(n) for n in w['shape_names']]
unit = float(w['unit']) if 'unit' in w.files else float(np.ptp(V[:, 2])) / 0.23; NV = len(V)
ext = w['group_skin_exterior']; lips = w['group_upper_lip'] | w['group_lower_lip'] | w['group_mouth_sock']
hardm = w['group_upper_teeth_and_gums'] | w['group_lower_teeth_and_gums']; lining = w['group_mouth_sock'] & ~ext
keepF = F[~(w['vertex_material'][F] == 6).all(1)]
ed = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
A = sp.coo_matrix((np.ones(len(ed) * 2), (np.r_[ed[:, 0], ed[:, 1]], np.r_[ed[:, 1], ed[:, 0]])), shape=(NV, NV)).tocsr()
An = sp.diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
def normals(P):
    fn = np.cross(P[keepF[:, 1]] - P[keepF[:, 0]], P[keepF[:, 2]] - P[keepF[:, 0]]); n = np.zeros_like(P)
    for k in range(3): np.add.at(n, keepF[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
def spread(f, sel, iters=8):
    f0 = f.copy()
    for _ in range(iters): f = np.maximum(f0, 0.5 * f + 0.5 * (An @ f))
    return f * sel
HN = normals(V); CLEAR = 0.0012 * unit; SIDE = 0.003 * unit; DEEP = 0.005 * unit
hard_i = np.where(hardm)[0]; outer = ext & ~lips
near = np.where(outer & (cKDTree(V[hard_i]).query(V)[0] < 0.035 * unit))[0]
def sink(P):
    d_, j_ = cKDTree(P[hard_i]).query(P[near], k=6, distance_upper_bound=0.03 * unit); pen = np.full(len(near), -1.0)
    for k in range(6):
        ok = np.isfinite(d_[:, k]); q = P[hard_i][np.where(ok, j_[:, k], 0)] - P[near]
        along = (q * HN[near]).sum(1); side = np.linalg.norm(q - along[:, None] * HN[near], axis=1)
        pen = np.where(ok & (side < SIDE), np.maximum(pen, along + CLEAR), pen)
    return pen
rest = np.maximum(sink(V), 0)
def pen_at(wts):
    pn = np.maximum(sink(V + sum(wt * D[i] for i, wt in wts.items())) - rest, 0); pn[pn > DEEP] = 0; return pn
def push_skin(s_, worst):
    f = np.zeros(NV); f[near] = worst; D[s_] += (spread(f, outer))[:, None] * HN
moves = (np.linalg.norm(D[:, near], axis=2).max(1) > 0.0005 * unit) & ('--no-teeth' not in sys.argv)     # no teeth in the build: nothing to keep clear of
rep = {'teeth_alone_mm': {}, 'teeth_with_open_jaw_mm': {}, 'lining_mm': {}}
for s_, an in enumerate(names):
    if not moves[s_]: continue
    worst = np.max([pen_at({s_: wt}) / wt for wt in (0.35, 0.7, 1.0)], axis=0)
    if worst.max() > 1e-5: push_skin(s_, worst); rep['teeth_alone_mm'][an] = round(float(worst.max() * 1000), 2)
if 'jawOpen' in names:
    j_ = names.index('jawOpen'); left = {wj: pen_at({j_: wj}) for wj in (0.35, 0.7, 1.0)}
    for s_, an in enumerate(names):
        if s_ == j_ or not moves[s_] or an not in [str(x) for x in w['arkit_names']]: continue
        worst = np.max([np.maximum(pen_at({s_: 1.0, j_: wj}) - left[wj], 0) for wj in left], axis=0)
        if worst.max() > 2e-4 * unit: push_skin(s_, worst); rep['teeth_with_open_jaw_mm'][an] = round(float(worst.max() * 1000), 2)
# The mouth lining stays beneath the outer skin: where it lies just behind the cheek, it rides with that skin,
# so the gap between them at rest is kept in every shape.
lin_i = np.where(lining)[0]; out_i = np.where(ext & ~lips)[0]          # cheeks and chin, not the lips: behind the lips the lining must open with the mouth
d_, j_ = cKDTree(V[out_i]).query(V[lin_i], k=4); wk = 1.0 / (d_ + 1e-6); wk /= wk.sum(1, keepdims=True)
t_ = np.clip((0.012 * unit - d_[:, 0]) / (0.008 * unit), 0, 1); ride = t_ * t_ * (3 - 2 * t_)
f = np.zeros(NV); f[lin_i] = ride
for _ in range(3): f = np.where(lining, 0.5 * f + 0.5 * (An @ f), f)       # soften the edge of the riding zone
ride = f[lin_i]; skin_move = np.einsum('vk,svkc->svc', wk, D[:, out_i[j_]])
before = np.linalg.norm(D[:, lin_i] - skin_move, axis=2).max(1)
D[:, lin_i] = (1 - ride)[None, :, None] * D[:, lin_i] + ride[None, :, None] * skin_move
rep['lining_vertices_riding_the_skin'] = int((ride > 0.05).sum())
rep['lining_mm'] = {names[i]: round(float(before[i] * 1000), 2) for i in np.argsort(-before)[:8]}
d['shape_offsets'] = D.astype(np.float32); np.savez_compressed(sys.argv[2], **d)
for k in rep:
    if isinstance(rep[k], dict): rep[k] = dict(sorted(rep[k].items(), key=lambda kv: -kv[1])[:12])
print(json.dumps(rep))
