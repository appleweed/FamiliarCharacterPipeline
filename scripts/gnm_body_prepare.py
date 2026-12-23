"""Turn a GNM Body fit (fit_gnm_body.py) into what a character needs: the finished head, its colour on the body's own
UVs, expression shapes, weights under the usual bone names.

python gnm_body_prepare.py <fit.npz> <head_dump.npz> <out dir>

The head comes from assemble_character.py --dump: the head as the present pipeline finishes it (teeth, lips at rest,
mouth lining, painted corners, eye turns, held normals), so none of that work is done twice. It has the same layout as
the body model's head, vertex for vertex. Writes <out>/char.npz and <out>/skin_body.png for gnm_body_character.py.
Blender's frame: Z up, facing -Y.
"""
import sys, json, os
import numpy as np
from PIL import Image
from scipy import sparse, ndimage
from scipy.spatial import cKDTree
from gnm.shape import gnm_numpy

fp, dp, out = sys.argv[1:4]
gn = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.BODY)
fit = np.load(fp); D = np.load(dp, allow_pickle=True)
tob = lambda P: np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)             # model (Y up, facing +Z) -> Blender
V = tob(fit['vertices'].astype(np.float64)); hmap = fit['head_map']; NV = len(V); rep = {}
Q = np.array(gn.quads); QUV = np.array(gn.quad_uvs_udim); QT = np.array(gn.quad_udim_tiles); QUV[..., 0] -= np.floor(QUV[..., 0].min(1, keepdims=True))
HV = D['V']; used = D['used'].astype(bool); HF = D['F']; HM = D['MAT']; HUV = D['UV']
_w = np.array(gn.without_helper_joints().skinning_weights); _n = list(gn.joint_names); head_w = (_w[_n.index('head')] + _w[_n.index('left_eye')] + _w[_n.index('right_eye')])[hmap]

# ---- 1. The head exactly as finished: every vertex the head bone carries goes to its place, and the move fades out
# over the neck below, so there is no step and no seam.
known = (head_w > 0.6) & used; d = np.zeros((NV, 3)); d[hmap[known]] = HV[known] - V[hmap[known]]; fixed = np.zeros(NV, bool); fixed[hmap[known]] = True
E = np.array(gn.edge_list); A = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(NV, NV)).tocsr(); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
near = cKDTree(V[fixed]).query(V)[0]; band = (~fixed) & (near < 0.07); fade = np.clip(1 - near / 0.07, 0, 1)
for _ in range(400):
    sm = (A @ d) / deg[:, None]; d[band] = sm[band]
d[~fixed & ~band] = 0; d[band] *= fade[band, None] ** 0.5
V1 = V + d
mv = np.linalg.norm(d[fixed], axis=1) * 1000
rep['head'] = {'vertices_placed_exactly': int(fixed.sum()), 'neck_vertices_eased': int(band.sum()), 'move_mm_median': round(float(np.median(mv)), 2), 'move_mm_max': round(float(mv.max()), 2), 'largest_move_in_the_eased_neck_mm': round(float(np.linalg.norm(d[band], axis=1).max()) * 1000, 2)}

# ---- 2. Shapes, as the head has them. They move only what the head bone carries; over the neck they fade with it.
k_shape = np.clip((head_w - 0.1) / 0.5, 0, 1)[:, None]; OFF = np.zeros((len(D['shape_names']), NV, 3), np.float32)
OFF[:, hmap] = D['shape_offsets'] * k_shape[None] * used[None, :, None]

# ---- 3. Weights under the names the rig uses. The twist helpers are folded into their bones; the eyes ride the head.
jn = _n
def bone(n):
    if n in ('left_eye', 'right_eye', 'head'): return 'Head'
    if n in ('hips', 'neck'): return n.capitalize()
    if n.startswith('spine_'): return ('Spine', 'Spine1', 'Spine2')[int(n[-1]) - 1]
    sd, rest = n.split('_', 1); S_ = sd.capitalize()
    if rest.startswith('hand_'): f, k = rest.split('_')[1:]; return '%sHand%s%d' % (S_, f.capitalize(), min(int(k), 3))
    return S_ + {'shoulder': 'Shoulder', 'arm': 'Arm', 'elbow': 'ForeArm', 'hand': 'Hand', 'leg': 'UpLeg', 'knee': 'Leg', 'foot': 'Foot', 'toe_base': 'ToeBase'}[rest]
bn = sorted({bone(n) for n in jn}); WB = np.zeros((len(bn), NV), np.float32)
for i, n in enumerate(jn): WB[bn.index(bone(n))] += _w[i]
JT = np.array(gn.get_posed_joint_transforms(fit['identity'], fit['rotations'], fit['translation']))[:, :3, 3]
joints = {bone(n): tob(JT[i]).tolist() for i, n in enumerate(jn) if not (n.endswith('_eye') or n.endswith('_4'))}

# ---- 4. Faces. The head's finished faces (triangles, with their materials) take the place of the body model's head
# quads; a head triangle the head left out (its own neck stub) is kept as plain body skin; the clear eye shells go.
corner = {}
for qi, q in enumerate(Q.tolist()):
    for a in range(4):
        for b in range(4):
            for c in range(4):
                if len({a, b, c}) == 3: corner[(q[a], q[b], q[c])] = (qi, a, b, c)
inhead = np.zeros(NV, bool); inhead[hmap] = True; head_q = inhead[Q].all(1)
faces = []; uvs = []; mats = []; src_uv = []                                 # src_uv: where a skin face reads its colour in the head's picture
for qi in np.where(~head_q)[0]: faces.append(list(Q[qi])); uvs.append(QUV[qi]); mats.append(0); src_uv.append(None)
kept = {}
for f, m, uv in zip(HF, HM, HUV): kept[frozenset(int(x) for x in hmap[f])] = (hmap[f], m, uv)
T = np.array(gn.triangles); TT = np.array(gn.triangle_udim_tiles); stub = 0
for t, tile in zip(T, TT):
    if not inhead[t].all() or tile in (1003, 1005): continue
    key = frozenset(int(x) for x in t)
    if key in kept:
        bv, m, uv = kept[key]; qi, a, b, c = corner[tuple(int(x) for x in bv)]; faces.append([int(x) for x in bv] + [-1]); mats.append(int(m))
        if m == 0: uvs.append(np.vstack([QUV[qi][[a, b, c]], [[0, 0]]])); src_uv.append(uv)
        else: uvs.append(np.vstack([uv, [[0, 0]]])); src_uv.append(None)
    elif tile == 1001:
        qi, a, b, c = corner[tuple(int(x) for x in t)]; faces.append([int(x) for x in t] + [-1]); mats.append(0); uvs.append(np.vstack([QUV[qi][[a, b, c]], [[0, 0]]])); src_uv.append(None); stub += 1
faces = np.array(faces); uvs = np.array(uvs, np.float32); mats = np.array(mats)
rep['mesh'] = {'vertices': int(NV), 'faces': int(len(faces)), 'body_quads': int((~head_q).sum()), 'head_triangles_from_the_finished_head': int(len(kept)), 'neck_triangles_kept_as_body_skin': stub,
               'by_material': {n: int((mats == i).sum()) for i, n in enumerate(('skin', 'eye_l', 'eye_r', 'teeth', 'gums', 'mouth', 'tongue'))}}

# ---- 5. The head's colour, drawn into the body's skin tile; the rest of the tile is one skin tone, the head's own
# where it meets the neck, and the head's colour fades into it down the neck.
skin = np.asarray(Image.open(str(D['skin'])).convert('RGB'), np.float32) / 255.0; SH, SW = skin.shape[:2]
def old_px(uv): x = np.clip(uv[..., 0] * SW, 0, SW - 1).astype(int); y = np.clip((1 - uv[..., 1]) * SH, 0, SH - 1).astype(int); return skin[y, x]
hw_body = np.zeros(NV); hw_body[hmap] = head_w
ring = [old_px(su[k]) for f, su in zip(faces, src_uv) if su is not None for k in range(3) if 0.25 < hw_body[f[k]] < 0.6]
tone = np.median(np.array(ring), 0)
N = 4096; tex = np.tile(tone[None, None, :], (N, N, 1)).astype(np.float32); done = np.zeros((N, N), bool); alpha_b = np.clip((hw_body - 0.15) / 0.5, 0, 1)
for f, nu_, ou in zip(faces, uvs, src_uv):
    if ou is None: continue
    nu = np.stack([nu_[:3, 0] * N, (1 - nu_[:3, 1]) * N], 1).astype(np.float64); ou = np.asarray(ou, np.float64); al = alpha_b[f[:3]]
    x0, y0 = np.floor(nu.min(0)).astype(int) - 1; x1, y1 = np.ceil(nu.max(0)).astype(int) + 1; x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, N - 1), min(y1, N - 1)
    if x1 < x0 or y1 < y0: continue
    M = np.array([[nu[1, 0] - nu[0, 0], nu[2, 0] - nu[0, 0]], [nu[1, 1] - nu[0, 1], nu[2, 1] - nu[0, 1]]])
    if abs(np.linalg.det(M)) < 1e-9: continue
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5); inv = np.linalg.inv(M)
    bb = (xs - nu[0, 0]) * inv[0, 0] + (ys - nu[0, 1]) * inv[0, 1]; cc = (xs - nu[0, 0]) * inv[1, 0] + (ys - nu[0, 1]) * inv[1, 1]; aa = 1 - bb - cc; inside = (aa >= -0.02) & (bb >= -0.02) & (cc >= -0.02)
    if not inside.any(): continue
    uv = aa[..., None] * ou[0] + bb[..., None] * ou[1] + cc[..., None] * ou[2]; k_ = (aa * al[0] + bb * al[1] + cc * al[2])[..., None].clip(0, 1)
    col = old_px(uv) * k_ + tone * (1 - k_); yy, xx = ys.astype(int)[inside], xs.astype(int)[inside]; tex[yy, xx] = col[inside]; done[yy, xx] = True
dist, (iy, ix) = ndimage.distance_transform_edt(~done, return_indices=True); grow = (~done) & (dist < 8); tex[grow] = tex[iy[grow], ix[grow]]
Image.fromarray((tex.clip(0, 1) * 255).astype(np.uint8)).save(os.path.join(out, 'skin_body.png'))
rep['texture'] = {'skin_tone': [round(float(x), 3) for x in tone], 'head_picture': [SW, SH], 'texels_drawn': int(done.sum())}

# ---- 6. Normals the head holds by hand (inner lips, mouth corners), by body vertex.
held = D['held']; held = held[used[held]]
np.savez(os.path.join(out, 'char.npz'), V=V1, F=faces, UV=uvs, MAT=mats, WB=WB, bones=np.array(bn), joint_names=np.array(list(joints)), joint_pos=np.array(list(joints.values())),
         shape_names=D['shape_names'], shape_offsets=OFF, head_fixed=fixed, held=hmap[held], held_normals=D['normals'][held], materials=D['materials'])
json.dump(rep, open(os.path.join(out, 'prepare_report.json'), 'w'), indent=1); print(json.dumps(rep))
