"""Copy the warped head's ARKit shapes onto the character's own meshes, and compare with any shapes it already has.

python transfer_to_original.py <original.npz from export_original.py> <warped.npz> <out_dir>
Skin, brows and lashes take the movement of the nearest warped skin; gums and tongue take the rigid-ish movement
of the warped teeth and tongue.
"""
import sys, os, json
import numpy as np, trimesh
from scipy.spatial import cKDTree
orig = np.load(sys.argv[1], allow_pickle=False); w = np.load(sys.argv[2]); out = sys.argv[3]
os.makedirs(out, exist_ok=True)
W, F = w['vertices'].astype(np.float64), w['faces']
names = list(w['arkit_names']); allnames = list(w['shape_names']); D = w['shape_offsets'][[allnames.index(n) for n in names]].astype(np.float64)
skin = w['group_skin']; ext = w['group_skin_exterior']
gn = trimesh.Trimesh(W, F, process=False).vertex_normals
K = 8

def from_surface(P, N, src_mask, use_normals=True):
    idx = np.where(src_mask)[0]; tree = cKDTree(W[idx]); d, j = tree.query(P, k=K)
    wt = 1.0 / (d + 1e-5) ** 2
    if use_normals and N is not None:
        agree = np.einsum('pkc,pc->pk', gn[idx][j], N)
        wt = wt * np.clip((agree - 0.1) / 0.6, 0.02, 1.0)           # the two lips touch but face opposite ways
    wt /= wt.sum(1, keepdims=True)
    return np.einsum('pk,spkc->spc', wt, D[:, idx[j]]), d[:, 0], idx[j[np.arange(len(P)), wt.argmax(1)]]

def from_part(P, part_mask):
    """Best affine motion of a warped part for each shape, applied to the character's own part."""
    X = np.c_[W[part_mask], np.ones(part_mask.sum())]; Pp = np.c_[P, np.ones(len(P))]; res = np.zeros((len(names), len(P), 3))
    for s in range(len(names)):
        A = np.linalg.lstsq(X, D[s][part_mask], rcond=None)[0]; res[s] = Pp @ A
    return res

def adjacency(n, faces):
    import scipy.sparse as sp
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    # weld coincident vertices (UV seams) so smoothing crosses them
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1; return A

def weld_map(P):
    _, inv = np.unique(np.round(P, 6), axis=0, return_inverse=True); return inv.ravel()

def welded_adjacency(P, faces):
    inv = weld_map(P); n = inv.max() + 1; return adjacency(n, inv[faces]), inv

def smooth_field(Fd, A, inv, iters, lam=0.5, keep_max=False):
    """Smooth a per-vertex field over a mesh whose seams are welded by inv."""
    n = A.shape[0]; cnt = np.bincount(inv, minlength=n).astype(float); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    shp = Fd.shape; X = Fd.reshape(shp[0], -1)
    Wd = np.zeros((n, X.shape[1])); np.add.at(Wd, inv, X); Wd /= cnt[:, None]; W0 = Wd.copy()
    for _ in range(iters):
        Wd = (1 - lam) * Wd + lam * (A @ Wd) / deg[:, None]
        if keep_max: Wd = np.maximum(Wd, W0)
    return Wd[inv].reshape(shp)

def tri_frames(V, faces):
    a_, b_, c_ = V[faces[:, 0]], V[faces[:, 1]], V[faces[:, 2]]
    e1 = b_ - a_; nrm = np.cross(e1, c_ - a_)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-20; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-20
    return np.stack([e1, nrm, np.cross(e1, nrm)], axis=2)                 # columns are the frame axes

def bind_to_skin(P, faces_own, HV, HF, Hd):
    """Each vertex rides on the nearest point of the head skin: it moves and turns with that triangle."""
    hm = trimesh.Trimesh(HV, HF, process=False); cp, dist, tid = trimesh.proximity.closest_point(hm, P)
    bary = trimesh.triangles.points_to_barycentric(HV[HF[tid]], cp); F0 = tri_frames(HV, HF)[tid]; off = P - cp
    res = np.zeros((len(Hd), len(P), 3))
    for s_ in range(len(Hd)):
        HV1 = HV + Hd[s_]; cp1 = np.einsum('pk,pkc->pc', bary, HV1[HF[tid]])
        R_ = np.einsum('pij,pkj->pik', tri_frames(HV1, HF)[tid], F0)
        res[s_] = cp1 + np.einsum('pij,pj->pi', R_, off) - P
    if faces_own is not None and len(faces_own):
        A, inv = welded_adjacency(P, faces_own)
        res = np.stack([smooth_field(r_, A, inv, 6) for r_ in res])            # the piece keeps its own shape
    return res, dist

result = {}; report = {'parts': {}}; objs = [str(o) for o in orig['objects']]
head_name = next(o for o in objs if 'head' in o.lower())
HV = orig[head_name + '|co']; HN = orig[head_name + '|normal']; HF = orig[head_name + '|faces']
head_d, head_dist, head_src = from_surface(HV, HN, skin)
head_ext = ext[head_src]
# skin the fitted head does not reach (a bust, a long neck) keeps still instead of copying a far-off movement
fade = np.clip(1 - (head_dist - 0.006 * (float(w['unit']) if 'unit' in w.files else 1.0)) / (0.012 * (float(w['unit']) if 'unit' in w.files else 1.0)), 0, 1)
head_d = head_d * fade[None, :, None]
# the lips uncover the teeth on purpose: the collision pass leaves them alone
lips = (w['group_upper_lip'] | w['group_lower_lip'] | w['group_mouth_sock'])[head_src]
unit = float(w['unit']) if 'unit' in w.files else float(np.ptp(HV[:, 2])) / 0.23

# hard parts first: they are what the skin must stay clear of
hard = {}
for name in objs:
    n = name.lower(); P = orig[name + '|co']
    if 'lower' in n and ('gum' in n or 'teeth' in n): hard[name] = from_part(P, w['group_lower_teeth_and_gums']); how = 'motion of warped lower teeth'
    elif 'upper' in n and ('gum' in n or 'teeth' in n): hard[name] = from_part(P, w['group_upper_teeth_and_gums']); how = 'motion of warped upper teeth'
    elif 'tongue' in n: result[name] = from_part(P, w['group_tongue']).astype(np.float32); how = 'motion of warped tongue'
    else: continue
    if name in hard: result[name] = hard[name].astype(np.float32)
    report['parts'][name] = {'vertices': int(len(P)), 'method': how}

# Pieces of a mouth part that share vertices with the head (a mouth lining sewn to the lips) are not hard:
# the skin is not kept clear of them, and their rim follows the lips while the rest follows the jaw.
head_tree = cKDTree(HV); lining = {}
for name in list(result):
    P = orig[name + '|co']; Fp = orig[name + '|faces'] if name + '|faces' in orig.files else None
    if Fp is None: continue
    A_, inv_ = welded_adjacency(P, Fp); nw = inv_.max() + 1; lab = -np.ones(nw, int); c_ = 0
    for s0 in range(nw):
        if lab[s0] >= 0: continue
        st = [s0]; lab[s0] = c_
        while st:
            x = st.pop()
            for y in A_.indices[A_.indptr[x]:A_.indptr[x + 1]]:
                if lab[y] < 0: lab[y] = c_; st.append(y)
        c_ += 1
    lab = lab[inv_]; dh, jh = head_tree.query(P); on = dh < 1e-5 * max(unit, 1.0) + 1e-6
    m = np.isin(lab, np.unique(lab[on]))
    if m.any(): lining[name] = (m, on, jh)
def hard_pts(n_): return ~lining[n_][0] if n_ in lining else np.ones(len(orig[n_ + '|co']), bool)

# collision pass: outer skin may not sink into the teeth and gums any deeper than it sits at rest
CLEAR = 0.0012 * unit; SIDE = 0.003 * unit
A_head, inv_head = welded_adjacency(HV, HF)
def sink(skinV, hardV, cand):
    tree = cKDTree(hardV); d_, j_ = tree.query(skinV[cand], k=6, distance_upper_bound=0.03 * unit); pen = np.full(len(cand), -1.0)
    for k in range(d_.shape[1]):
        ok = np.isfinite(d_[:, k]); q = hardV[np.where(ok, j_[:, k], 0)] - skinV[cand]
        along = (q * HN[cand]).sum(1); side_ = np.linalg.norm(q - along[:, None] * HN[cand], axis=1)
        pen = np.where(ok & (side_ < SIDE), np.maximum(pen, along + CLEAR), pen)
    return pen
if hard:
    hard0 = np.vstack([orig[n_ + '|co'][hard_pts(n_)] for n_ in hard]); near = np.where(head_ext & ~lips & (cKDTree(hard0).query(HV)[0] < 0.035 * unit))[0]
    rest_pen = np.maximum(sink(HV, hard0, near), 0); pushed = {}
    nl = [str(x) for x in names]; DEEP = 0.005 * unit              # deeper than that is the mouth opening past the teeth, not a cheek sinking in
    def pen_at(weights):                                           # weights: {shape index: weight}
        sk = HV + sum(wt * head_d[i] for i, wt in weights.items())
        hd = np.vstack([(orig[n_ + '|co'] + sum(wt * hard[n_][i] for i, wt in weights.items()))[hard_pts(n_)] for n_ in hard])
        pn = np.maximum(sink(sk, hd, near) - rest_pen, 0); pn[pn > DEEP] = 0; return pn
    def apply_push(s_, worst):
        push = np.zeros(len(HV)); push[near] = worst
        push = smooth_field(push[:, None], A_head, inv_head, 8, keep_max=True)[:, 0] * (head_ext & ~lips)
        head_d[s_] += push[:, None] * HN
    moves = np.linalg.norm(head_d[:, near], axis=2).max(1) > 0.0005 * unit
    for s_, an in enumerate(nl):                                   # each shape alone, part way and fully on
        if not moves[s_]: continue
        worst = np.max([pen_at({s_: wt}) / wt for wt in (0.35, 0.7, 1.0)], axis=0)
        if worst.max() < 1e-5: continue
        apply_push(s_, worst); pushed[an] = round(float(worst.max() * 1000), 2)
    # mixes with an open jaw: the jaw carries the lower gums into skin that another shape has pulled tight.
    # ARKit has no corrective shapes, so the extra room is added to the other shape.
    mixed = {}
    if 'jawOpen' in nl:
        j_ = nl.index('jawOpen'); jaw_left = {wj: pen_at({j_: wj}) for wj in (0.35, 0.7, 1.0)}
        for s_, an in enumerate(nl):
            if s_ == j_ or not moves[s_]: continue
            worst = np.max([np.maximum(pen_at({s_: 1.0, j_: wj}) - jaw_left[wj], 0) for wj in jaw_left], axis=0)
            if worst.max() < 2e-4 * unit: continue
            apply_push(s_, worst); mixed[an] = round(float(worst.max() * 1000), 2)
    report['collision_with_open_jaw_mm'] = dict(sorted(mixed.items(), key=lambda kv: -kv[1]))
    report['collision_pass'] = {'skin_vertices_checked': int(len(near)), 'clearance_mm': round(CLEAR * 1000, 2), 'deepest_fix_mm_by_shape': dict(sorted(pushed.items(), key=lambda kv: -kv[1]))}

for name, (m, on, jh) in lining.items():                           # sew the lining's rim to the lips
    P = orig[name + '|co']; seam = np.where(on)[0]; d_, k_ = cKDTree(P[seam]).query(P[m]); t_ = np.clip(d_ / (0.015 * unit), 0, 1); wt = t_ * t_ * (3 - 2 * t_)
    R_ = result[name].astype(np.float64); R_[:, m] = wt[None, :, None] * R_[:, m] + (1 - wt)[None, :, None] * head_d[:, jh[seam[k_]]]
    result[name] = R_.astype(np.float32); report['parts'][name]['lining_vertices_sewn_to_lips'] = int(m.sum())
for name in objs:
    n = name.lower(); P = orig[name + '|co']; dist = None
    if name == head_name: dl, dist = head_d, head_dist; how = 'nearest warped skin, normals respected, kept clear of teeth'
    elif 'brow' in n or 'lash' in n:
        dl, dist = bind_to_skin(P, orig[name + '|faces'] if name + '|faces' in orig.files else None, HV, HF, head_d); how = 'rides on the head skin beneath it'
    else: continue
    result[name] = dl.astype(np.float32)
    pr = {'vertices': int(len(P)), 'method': how}
    if dist is not None: pr['distance_to_source_mm'] = {'median': round(float(np.median(dist) * 1000), 2), 'p90': round(float(np.percentile(dist, 90) * 1000), 2), 'max': round(float(dist.max() * 1000), 2)}
    report['parts'][name] = pr
for name in list(report['parts']):
    pr = report['parts'][name]; dl = result[name].astype(np.float64)
    # compare with the shapes the character already has
    if name + '|key_names' in orig.files:
        kn = list(orig[name + '|key_names']); KD = orig[name + '|key_deltas'].astype(np.float64); rows = {}
        for s, an in enumerate(names):
            if an not in kn: continue
            a_, b_ = KD[kn.index(an)], dl[s]; na, nb = np.linalg.norm(a_), np.linalg.norm(b_)
            if na < 1e-6: continue
            mov = (np.linalg.norm(a_, axis=1) > 0.1 * np.linalg.norm(a_, axis=1).max())
            rows[an] = {'direction_match': round(float((a_ * b_).sum() / max(na * nb, 1e-12)), 2), 'size_ratio': round(float(nb / na), 2),
                        'peak_mm_original': round(float(np.linalg.norm(a_, axis=1).max() * 1000), 1), 'peak_mm_new': round(float(np.linalg.norm(b_, axis=1).max() * 1000), 1),
                        'mean_error_mm_where_original_moves': round(float(np.linalg.norm(a_[mov] - b_[mov], axis=1).mean() * 1000), 2)}
        pr['against_existing'] = rows
np.savez_compressed(os.path.join(out, 'original_shapes.npz'), names=np.array(names), **{k: v for k, v in result.items()})
json.dump(report, open(os.path.join(out, 'transfer_report.json'), 'w'), indent=1)
print(json.dumps(report.get('collision_pass', {}))[:600])
for name, pr in report['parts'].items():
    print(name, pr['vertices'], pr['method'], pr.get('distance_to_source_mm', ''))
    if 'against_existing' in pr and pr['against_existing']:
        r = pr['against_existing']; dm = np.array([v['direction_match'] for v in r.values()]); sr = np.array([v['size_ratio'] for v in r.values()])
        print('  compared %d shapes: direction match median %.2f (min %.2f), size ratio median %.2f' % (len(r), np.median(dm), dm.min(), np.median(sr)))
