"""Score a GNM fit against the mesh it was rendered from, using the known render cameras.

python evaluate_fit.py <render_dir> <fit.npz> <out_dir>
1. Triangulates the 729 detected landmarks from the known cameras: are they consistent in 3D, and do they land on the surface?
2. Aligns the fitted GNM head to the mesh (scale + rotation + translation) and measures the gap.
"""
import sys, os, json
import numpy as np
import trimesh
from PIL import Image, ImageDraw

rd, fit_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
cams = json.load(open(os.path.join(rd, 'cameras.json')))['cameras']
head = np.load(os.path.join(rd, 'head.npz'))
mesh = trimesh.Trimesh(head['vertices'], head['faces'], process=False)
fj = os.path.join(rd, 'frame.json')
head_h = json.load(open(fj))['face_height'] if os.path.exists(fj) else float(np.ptp(head['vertices'][:, 2]))
d = np.load(fit_path)
obs = d['obs_points'][0, :, 0]            # F L 2
fitp = d['fit_landmarks_2d'][0, :, 0]
F, L = obs.shape[:2]
assert [c['image'] for c in cams] == list(d['images']), 'image order differs from cameras.json'

P = []
for c in cams:
    K = np.array([[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1]])
    P.append(K @ np.array(c['world_to_camera'])[:3])
P = np.array(P)

def triangulate(pts, Ps):
    A = []
    for (u, v), M in zip(pts, Ps):
        A.append(u * M[2] - M[0]); A.append(v * M[2] - M[1])
    _, _, vt = np.linalg.svd(np.array(A))
    X = vt[-1]; return X[:3] / X[3]

def project(X, M):
    x = M @ np.append(X, 1.0); return x[:2] / x[2]

# Visibility: a landmark counts in a view when the surface point nearest its ray faces the camera.
# First pass with all views, then keep views whose residual is small (robust to hidden landmarks).
X = np.zeros((L, 3)); used = np.zeros((F, L), bool); resid = np.full((F, L), np.nan)
for l in range(L):
    x = triangulate(obs[:, l], P)
    r = np.array([np.linalg.norm(project(x, P[f]) - obs[f, l]) for f in range(F)])
    keep = r <= max(np.median(r) * 2.0, 4.0)
    if keep.sum() >= 3:
        x = triangulate(obs[keep, l], P[keep])
        r = np.array([np.linalg.norm(project(x, P[f]) - obs[f, l]) for f in range(F)])
    X[l] = x; used[:, l] = keep; resid[:, l] = r
px_to_mm = np.linalg.norm(np.linalg.inv(np.array(cams[0]['world_to_camera']))[:3, 3] - X.mean(0)) / cams[0]['fx'] * 1000
_, dist, _ = trimesh.proximity.closest_point(mesh, X)
dist_mm = dist * 1000
on_skin = dist_mm < 8.0 * head_h / 0.34   # landmarks on eyeballs, teeth and tongue are not on the head mesh

rep = {}
rep['head_height_mm'] = round(head_h * 1000, 1)
rep['mm_per_pixel_at_face'] = round(float(px_to_mm), 3)
r_used = resid[used]
rep['multi_view_residual_px'] = {'median': round(float(np.median(r_used)), 2), 'p90': round(float(np.percentile(r_used, 90)), 2),
                                 'all_views_median': round(float(np.nanmedian(resid)), 2), 'all_views_p90': round(float(np.nanpercentile(resid, 90)), 2)}
rep['views_kept_per_landmark_mean'] = round(float(used.sum(0).mean()), 2)
rep['triangulated_to_surface_mm'] = {'median': round(float(np.median(dist_mm)), 2), 'p90': round(float(np.percentile(dist_mm, 90)), 2),
                                     'landmarks_within_2mm': int((dist_mm < 2).sum()), 'within_8mm': int(on_skin.sum()), 'of': L}
rep['fit_reprojection_px'] = {'median': round(float(np.median(np.linalg.norm(fitp - obs, axis=-1))), 2),
                              'p90': round(float(np.percentile(np.linalg.norm(fitp - obs, axis=-1), 90)), 2)}

# Align the fitted GNM head (frame 0, posed) to the mesh through the landmarks.
def umeyama(a, b):
    ma, mb = a.mean(0), b.mean(0); A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / A.var(0).sum()
    return s, R, mb - s * R @ ma

per_frame = []
for f in range(F):
    l3 = d['fit_landmarks_3d'][0, f, 0]; V = d['fit_vertices'][0, f, 0]
    s, R, t = umeyama(l3[on_skin], X[on_skin])
    Va = (s * (R @ V.T)).T + t
    la = (s * (R @ l3.T)).T + t
    per_frame.append((s, Va, la))
s0, Va, la = per_frame[0]
rep['gnm_to_mesh_scale'] = round(float(s0), 3)
lm_gap = np.linalg.norm(la - X, axis=1) * 1000
rep['fitted_landmark_to_triangulated_mm'] = {'median': round(float(np.median(lm_gap[on_skin])), 2), 'p90': round(float(np.percentile(lm_gap[on_skin], 90)), 2)}
# Face region of the GNM mesh: vertices within 12 mm (mesh scale) of a skin landmark, so eyeballs, teeth, scalp and neck are left out.
from scipy.spatial import cKDTree
tree = cKDTree(la[on_skin]); dd, _ = tree.query(Va)
face = dd < 0.012 * head_h / 0.23
_, vd, _ = trimesh.proximity.closest_point(mesh, Va[face])
vd_mm = vd * 1000
rep['fitted_face_surface_to_mesh_mm'] = {'vertices': int(face.sum()), 'mean': round(float(vd_mm.mean()), 2), 'median': round(float(np.median(vd_mm)), 2),
                                         'p90': round(float(np.percentile(vd_mm, 90)), 2), 'max': round(float(vd_mm.max()), 2),
                                         'median_at_human_scale': round(float(np.median(vd_mm) / s0), 2)}
_gm = trimesh.Trimesh(Va, d['faces'], process=False); _hv = head['vertices']       # in chunks: a head far larger than the fit runs out of memory in one call
md = np.concatenate([trimesh.proximity.closest_point(_gm, _hv[i:i + 4000])[1] for i in range(0, len(_hv), 4000)])
front = head['vertices'][:, 1] < np.percentile(head['vertices'][:, 1], 45)
front &= head['vertices'][:, 2] > X[on_skin][:, 2].min()
rep['mesh_front_to_fitted_mm'] = {'vertices': int(front.sum()), 'median': round(float(np.median(md[front]) * 1000), 2), 'p90': round(float(np.percentile(md[front], 90) * 1000), 2)}
rep['identity_abs_mean'] = round(float(np.abs(d['fit_identity']).mean()), 3); rep['identity_abs_max'] = round(float(np.abs(d['fit_identity']).max()), 3)
rep['expression_abs_mean_per_view'] = [round(float(v), 3) for v in np.abs(d['fit_expression'][0, :, 0]).mean(-1)]
json.dump(rep, open(os.path.join(out, 'report.json'), 'w'), indent=1)
print(json.dumps(rep, indent=1))

np.savez(os.path.join(out, 'aligned.npz'), landmarks_world=X, landmark_surface_mm=dist_mm, on_skin=on_skin,
         gnm_vertices_world=Va, gnm_faces=d['faces'], gnm_landmarks_world=la)
trimesh.Trimesh(Va, d['faces'], process=False).export(os.path.join(out, 'gnm_fitted_aligned.obj'))

# Overlays: detected landmarks (green on skin, cyan otherwise), fitted head wireframe points (red, small).
for f, c in enumerate(cams):
    im = Image.open(os.path.join(rd, c['image'])).convert('RGB'); dr = ImageDraw.Draw(im)
    for l in range(L):
        u, v = obs[f, l]; col = (0, 255, 0) if on_skin[l] else (0, 220, 255)
        dr.ellipse((u - 2, v - 2, u + 2, v + 2), fill=col)
    for u, v in fitp[f]:
        dr.point((u, v), fill=(255, 0, 0)); dr.point((u + 1, v), fill=(255, 0, 0))
    im.save(os.path.join(out, 'overlay_%02d.jpg' % f), quality=90)
print('WROTE', out)
