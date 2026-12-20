"""Landmarks without the landmark detector, for faces it cannot read (heavily stylised heads).

python sparse_landmarks.py <render_dir> <out_eval_dir> <out_fit.npz> [--ref-fit <any fit.npz>]

Finds a few dozen key points on the target head from its shape and from the front render (painted eyes by colour, nose tip,
mouth line, chin, ears, skull and cheek extremes), finds the same points on GNM's mean head from its vertex groups, bends the
mean head through them (thin-plate), and drops GNM's 729 landmark vertices onto the target surface. Writes aligned.npz and a
fit file with a zero identity, in the form warp_to_mesh.py reads. The target faces -Y with Z up; GNM faces +Z with Y up.
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('GNM_CACHE_DIR', os.path.join(os.path.dirname(HERE), 'cache'))
import numpy as np, cv2, trimesh
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from gnm.shape import gnm_numpy
from gnm.prediction import gnm_loader

rd, ev, fit_out = sys.argv[1:4]
os.makedirs(ev, exist_ok=True)
tgt = np.load(os.path.join(rd, 'head.npz')); TV, TF = tgt['vertices'].astype(np.float64), tgt['faces']
cam = json.load(open(os.path.join(rd, 'cameras.json')))['cameras'][0]; M = np.array(cam['world_to_camera'])
img = cv2.imread(os.path.join(rd, cam['image'])); H_, W_ = img.shape[:2]

# ---- front view: depth buffer, so image points can be carried onto the surface
Pc = TV @ M[:3, :3].T + M[:3, 3]; px = np.stack([cam['fx'] * Pc[:, 0] / Pc[:, 2] + cam['cx'], cam['fy'] * Pc[:, 1] / Pc[:, 2] + cam['cy']], 1)
zb = np.full((H_, W_), np.inf); P2 = px[TF]; Z3 = Pc[TF, 2]; lo_ = np.floor(P2.min(1)).astype(int); hi_ = np.ceil(P2.max(1)).astype(int)
for t_ in range(len(P2)):
    x0, y0 = max(lo_[t_, 0], 0), max(lo_[t_, 1], 0); x1, y1 = min(hi_[t_, 0], W_ - 1), min(hi_[t_, 1], H_ - 1)
    if x1 < x0 or y1 < y0: continue
    (ax, ay), (bx, by), (cx_, cy_) = P2[t_]; ar = (bx - ax) * (cy_ - ay) - (by - ay) * (cx_ - ax)
    if abs(ar) < 1e-9: continue
    xs = np.arange(x0, x1 + 1) + 0.5; ys = (np.arange(y0, y1 + 1) + 0.5)[:, None]
    w0 = ((bx - xs) * (cy_ - ys) - (by - ys) * (cx_ - xs)) / ar; w1 = ((cx_ - xs) * (ay - ys) - (cy_ - ys) * (ax - xs)) / ar; w2 = 1 - w0 - w1
    z = w0 * Z3[t_, 0] + w1 * Z3[t_, 1] + w2 * Z3[t_, 2]; sub = zb[y0:y1 + 1, x0:x1 + 1]; m_ = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (z < sub); sub[m_] = z[m_]
on = np.isfinite(zb)
def to_world(xy):
    xy = np.atleast_2d(np.asarray(xy, float)); xi = np.clip(np.round(xy).astype(int), 0, [W_ - 1, H_ - 1]); z = zb[xi[:, 1], xi[:, 0]]
    pc = np.stack([(xy[:, 0] + 0.5 - cam['cx']) / cam['fx'] * z, (xy[:, 1] + 0.5 - cam['cy']) / cam['fy'] * z, z], 1)
    return (pc - M[:3, 3]) @ M[:3, :3]
def to_px(p):
    c = np.atleast_2d(p) @ M[:3, :3].T + M[:3, 3]; return np.stack([cam['fx'] * c[:, 0] / c[:, 2] + cam['cx'], cam['fy'] * c[:, 1] / c[:, 2] + cam['cy']], 1)

T = {}                                                              # target key points, world
dbg = img.copy()
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
ys_, xs_ = np.where(on); hx0, hx1, hy0, hy1 = xs_.min(), xs_.max(), ys_.min(), ys_.max(); hw = hx1 - hx0
skin_c = np.median(lab[on], axis=0); chroma = np.hypot(lab[..., 1] - skin_c[1], lab[..., 2] - skin_c[2])

# ---- painted eyes: bright eye white or dark pupil as the core, grown through anything not skin-coloured
core = on & ((lab[..., 0] > skin_c[0] + 30) | (lab[..., 0] < 0.45 * skin_c[0]))
core = ndimage.binary_opening(core, iterations=3)
wide = on & (core | (chroma > 24) | (np.abs(lab[..., 0] - skin_c[0]) > 40))
wide = ndimage.binary_opening(ndimage.binary_closing(wide, iterations=2), iterations=3)
lb, n_ = ndimage.label(wide); keep = np.zeros_like(wide)
for k in range(1, n_ + 1):
    m_ = lb == k
    if (m_ & core).sum() > 0.25 * m_.sum(): keep |= m_
keep = ndimage.binary_fill_holes(keep); lb, n_ = ndimage.label(keep)
assert n_ >= 2, 'painted eyes not found'
xmid = 0.5 * (hx0 + hx1); eyes = {}
for sg in (-1, 1):
    best = None
    for k in range(1, n_ + 1):
        m_ = lb == k; cy, cx = ndimage.center_of_mass(m_)
        if np.sign(cx - xmid) != sg or m_.sum() < 0.002 * on.sum(): continue
        if best is None or m_.sum() > best[0]: best = (m_.sum(), m_, cx, cy)
    assert best is not None, 'no painted eye on side %d' % sg
    eyes[sg] = best
for sg, (_, m_, cx, cy) in eyes.items():
    yy, xx = np.where(m_); s = 'L' if sg > 0 else 'R'                # +x in the image is the character's left
    inner = (xx.min() if sg > 0 else xx.max()); outer = (xx.max() if sg > 0 else xx.min())
    pts = {'in': (inner, yy[xx == inner].mean()), 'out': (outer, yy[xx == outer].mean()),
           'top': (xx[yy == yy.min()].mean(), yy.min()), 'bot': (xx[yy == yy.max()].mean(), yy.max())}
    for k, (x_, y_) in pts.items():
        v = np.array([cx - x_, cy - y_]); p_ = np.array([x_, y_]) + 2.0 * v / (np.linalg.norm(v) + 1e-9)   # a step inside, to be sure of the surface
        T['eye_%s_%s' % (s, k)] = to_world(p_)[0]
    cnt = cv2.findContours(m_.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]; cv2.drawContours(dbg, cnt, -1, (0, 255, 0), 1)
cv2.imwrite(os.path.join(ev, 'eye_masks.png'), ((eyes[-1][1] | eyes[1][1]) * 255).astype(np.uint8))   # warp_to_mesh.py uses these outlines as they are
ec = {sg: np.array([e[2], e[3]]) for sg, e in eyes.items()}; span = np.linalg.norm(ec[1] - ec[-1]); eye_y = 0.5 * (ec[1][1] + ec[-1][1]); xc = 0.5 * (ec[1][0] + ec[-1][0])
eye_w = {sg: np.ptp(np.where(e[1])[1]) for sg, e in eyes.items()}
xw = to_world([xc, eye_y])[0][0]                                     # the face's midline in world x
eye_z = to_world([xc, eye_y])[0][2]; span_w = abs(T['eye_L_in'][0] + T['eye_L_out'][0] - T['eye_R_in'][0] - T['eye_R_out'][0]) / 2

# ---- nose tip: the most forward point near the midline below the eyes
mid = np.abs(TV[:, 0] - xw) < 0.12 * span_w
sel = mid & (TV[:, 2] < eye_z) & (TV[:, 2] > eye_z - 1.2 * span_w) & (TV[:, 1] < 0)
T['nose_tip'] = TV[np.where(sel)[0][np.argmin(TV[sel, 1])]]
nose_px = to_px(T['nose_tip'])[0]
# bridge of the nose: on the midline at eye height
T['nose_bridge'] = to_world([xc, eye_y])[0]

# ---- mouth line: the longest thin dark line below the nose
L_ = lab[..., 0]; line = cv2.GaussianBlur(L_, (0, 0), 5) - cv2.GaussianBlur(L_, (0, 0), 1.2)
band = ndimage.binary_erosion(on, iterations=max(8, int(0.07 * span))); band[:int(nose_px[1] + 0.10 * span)] = False   # eroded: the silhouette is a dark line too; band[int(nose_px[1] + 1.1 * span):] = False
band[:, :int(xc - 0.9 * span)] = False; band[:, int(xc + 0.9 * span):] = False
resp = np.where(band, line, 0); thr = max(4.0, np.percentile(resp[band], 93))
ml = ndimage.binary_closing(resp > thr, iterations=2); lb, n_ = ndimage.label(ml); best = None
for k in range(1, n_ + 1):
    yy, xx = np.where(lb == k); wdt = np.ptp(xx)
    if xx.min() < xc < xx.max() and (best is None or wdt > best[0]): best = (wdt, yy, xx)
assert best is not None, 'mouth line not found'
_, yy, xx = best
col = lambda x_: (x_, yy[np.abs(xx - x_) <= 1].mean())
T['mouth_R'] = to_world(col(xx.min() + 1))[0]; T['mouth_L'] = to_world(col(xx.max() - 1))[0]; T['mouth_mid'] = to_world(col(int(round(xc))))[0]
for q in (0.25, 0.75): T['mouth_q%d' % int(q * 100)] = to_world(col(int(round(xx.min() + q * np.ptp(xx)))))[0]
dbg[yy, xx] = (0, 0, 255)
mouth_z = T['mouth_mid'][2]
cv2.imwrite(os.path.join(ev, 'sparse_points.jpg'), dbg); print('eye_z', eye_z, 'xw', xw, 'span', span_w, 'nose', T['nose_tip'], 'mouth', T['mouth_mid'], flush=True)

# ---- chin: the most forward-and-down point of the midline below the mouth
sel = mid & (TV[:, 2] < mouth_z - 0.05 * span_w) & (TV[:, 1] < 0)
T['chin'] = TV[np.where(sel)[0][np.argmax(-TV[sel, 1] - TV[sel, 2])]]
# under the nose: deepest point of the midline between nose tip and mouth
sel = mid & (TV[:, 2] < T['nose_tip'][2]) & (TV[:, 2] > mouth_z) & (TV[:, 1] < 0) & (np.abs(TV[:, 0] - xw) < 0.03 * span_w)
if sel.any(): T['subnasal'] = TV[np.where(sel)[0][np.argmax(TV[sel, 1])]] if False else TV[np.where(sel)[0][np.argmin(np.abs(TV[sel, 2] - 0.5 * (T['nose_tip'][2] + mouth_z)))]]

# ---- ears and skull: extremes about the point midway between the ear tips
iL, iR = np.argmax(TV[:, 0]), np.argmin(TV[:, 0]); T['ear_L'] = TV[iL]; T['ear_R'] = TV[iR]
C = 0.5 * (TV[iL] + TV[iR]); C[0] = xw
def support(V, sel, d): i = np.where(sel)[0]; return V[i[np.argmax((V[i] - V[i].mean(0)) @ np.array(d, float))]]
midw = np.abs(TV[:, 0] - xw) < 0.08 * span_w; up = TV[:, 2] > C[2]
for name, d in (('top', (0, 0, 1)), ('top_front', (0, -0.7, 0.7)), ('top_back', (0, 0.7, 0.7)), ('back', (0, 1, 0)), ('forehead', (0, -1, 0.25))):
    T['skull_' + name] = support(TV, midw & (TV[:, 2] > eye_z + 0.35 * span_w if name == 'forehead' else up), d)
T['skull_side_L'] = support(TV, up & (TV[:, 2] > eye_z + 0.5 * span_w), (0.8, 0, 0.6)); T['skull_side_R'] = support(TV, up & (TV[:, 2] > eye_z + 0.5 * span_w), (-0.8, 0, 0.6))
ch = (TV[:, 2] < eye_z - 0.3 * span_w) & (TV[:, 2] > mouth_z - 0.3 * span_w) & (TV[:, 1] < C[1])
T['cheek_L'] = support(TV, ch & (TV[:, 0] > xw), (0.7, -0.7, 0)); T['cheek_R'] = support(TV, ch & (TV[:, 0] < xw), (-0.7, -0.7, 0))
jw = (TV[:, 2] < mouth_z + 0.1 * span_w) & (TV[:, 2] > T['chin'][2] - 0.1 * span_w) & (TV[:, 1] < T['chin'][1] + 0.9 * span_w)
T['jaw_L'] = support(TV, jw & (TV[:, 0] > xw), (0.75, -0.45, -0.5)); T['jaw_R'] = support(TV, jw & (TV[:, 0] < xw), (-0.75, -0.45, -0.5))

# ---- the same points on GNM's mean head (Y up, +Z forward, +X the character's left)
V4 = gnm_numpy.GNMMajorVersion.V4
gh = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=V4, variant=gnm_numpy.GNMVariant.HEAD)
gx = gnm_numpy.GNM.from_remote(version=V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
S0 = np.asarray(gx.vertex_positions_bind_pose(np.zeros(gx.identity_dim, np.float32), np.zeros(gx.expression_dim, np.float32)), np.float64)
NV = gx.num_vertices; tris = np.asarray(gx.triangles)
mask = lambda n: np.isin(np.arange(NV), np.asarray(gh.vertex_group_indices(n)))
ext, sock, face = mask('skin_exterior'), mask('eye_sockets'), mask('hockey_mask')
nb = [set() for _ in range(NV)]
for a, b, c in tris: nb[a] |= {b, c}; nb[b] |= {a, c}; nb[c] |= {a, b}
margin = np.array([i for i in np.where(ext)[0] if any(sock[j] and not ext[j] for j in nb[i])])
if len(margin) < 20: margin = np.asarray(gh.vertex_group_indices('eyelid_shrinkwrap'))
Gp = {}
for sg, s in ((1, 'L'), (-1, 'R')):
    m_ = margin[np.sign(S0[margin, 0]) == sg]; P = S0[m_]
    Gp['eye_%s_in' % s] = P[np.argmin(sg * P[:, 0])]; Gp['eye_%s_out' % s] = P[np.argmax(sg * P[:, 0])]
    Gp['eye_%s_top' % s] = P[np.argmax(P[:, 1])]; Gp['eye_%s_bot' % s] = P[np.argmin(P[:, 1])]
g_eye_y = np.mean([Gp['eye_L_in'][1], Gp['eye_R_in'][1], Gp['eye_L_out'][1], Gp['eye_R_out'][1]]); g_span = abs(Gp['eye_L_in'][0] + Gp['eye_L_out'][0] - Gp['eye_R_in'][0] - Gp['eye_R_out'][0]) / 2
gmid = ext & (np.abs(S0[:, 0]) < 0.12 * g_span)
sel = gmid & (S0[:, 1] < g_eye_y) & (S0[:, 1] > g_eye_y - 1.2 * g_span); Gp['nose_tip'] = S0[np.where(sel)[0][np.argmax(S0[sel, 2])]]
sel = ext & (np.abs(S0[:, 0]) < 0.03 * g_span) & (np.abs(S0[:, 1] - g_eye_y) < 0.08 * g_span) & (S0[:, 2] > 0); Gp['nose_bridge'] = S0[np.where(sel)[0][np.argmax(S0[sel, 2])]]
up_l, lo_l = mask('upper_lip') & ext, mask('lower_lip') & ext
d_, _ = cKDTree(S0[lo_l]).query(S0[up_l]); seam = np.where(up_l)[0][d_ < np.percentile(d_, 12)]
Ps = S0[seam]; order = np.argsort(Ps[:, 0]); Ps = Ps[order]
Gp['mouth_R'] = Ps[0]; Gp['mouth_L'] = Ps[-1]
at = lambda x_: Ps[np.argsort(np.abs(Ps[:, 0] - x_))[:3]].mean(0)
Gp['mouth_mid'] = at(0.0); Gp['mouth_q25'] = at(Ps[0, 0] + 0.25 * (Ps[-1, 0] - Ps[0, 0])); Gp['mouth_q75'] = at(Ps[0, 0] + 0.75 * (Ps[-1, 0] - Ps[0, 0]))
g_mouth_y = Gp['mouth_mid'][1]
sel = gmid & face & (S0[:, 1] < g_mouth_y - 0.05 * g_span);
if not sel.any(): sel = gmid & (S0[:, 1] < g_mouth_y - 0.05 * g_span) & (S0[:, 1] > g_mouth_y - 1.0 * g_span)
Gp['chin'] = S0[np.where(sel)[0][np.argmax(S0[sel, 2] - S0[sel, 1])]]
sel = ext & (np.abs(S0[:, 0]) < 0.03 * g_span) & (S0[:, 1] < Gp['nose_tip'][1]) & (S0[:, 1] > g_mouth_y) & (S0[:, 2] > 0)
if sel.any() and 'subnasal' in T: Gp['subnasal'] = S0[np.where(sel)[0][np.argmin(np.abs(S0[sel, 1] - 0.5 * (Gp['nose_tip'][1] + g_mouth_y)))]]
ei = np.where(ext)[0]; gL, gR = ei[np.argmax(S0[ei, 0])], ei[np.argmin(S0[ei, 0])]; Gp['ear_L'] = S0[gL]; Gp['ear_R'] = S0[gR]
GC = 0.5 * (S0[gL] + S0[gR]); GC[0] = 0
gmw = ext & (np.abs(S0[:, 0]) < 0.08 * g_span); gup = S0[:, 1] > GC[1]
for name, d in (('top', (0, 1, 0)), ('top_front', (0, 0.7, 0.7)), ('top_back', (0, 0.7, -0.7)), ('back', (0, 0, -1)), ('forehead', (0, 0.25, 1))):
    Gp['skull_' + name] = support(S0, gmw & (S0[:, 1] > g_eye_y + 0.35 * g_span if name == 'forehead' else gup), d)
Gp['skull_side_L'] = support(S0, ext & gup & (S0[:, 1] > g_eye_y + 0.5 * g_span), (0.8, 0.6, 0)); Gp['skull_side_R'] = support(S0, ext & gup & (S0[:, 1] > g_eye_y + 0.5 * g_span), (-0.8, 0.6, 0))
gch = ext & (S0[:, 1] < g_eye_y - 0.3 * g_span) & (S0[:, 1] > g_mouth_y - 0.3 * g_span) & (S0[:, 2] > GC[2])
Gp['cheek_L'] = support(S0, gch & (S0[:, 0] > 0), (0.7, 0, 0.7)); Gp['cheek_R'] = support(S0, gch & (S0[:, 0] < 0), (-0.7, 0, 0.7))
gjw = ext & (S0[:, 1] < g_mouth_y + 0.1 * g_span) & (S0[:, 1] > Gp['chin'][1] - 0.1 * g_span) & (S0[:, 2] > Gp['chin'][2] - 0.9 * g_span)
Gp['jaw_L'] = support(S0, gjw & (S0[:, 0] > 0), (0.75, -0.5, 0.45)); Gp['jaw_R'] = support(S0, gjw & (S0[:, 0] < 0), (-0.75, -0.5, 0.45))

# ---- bend the mean head through the pairs, then drop the landmark vertices onto the target
names = [k for k in T if k in Gp]; A = np.array([Gp[k] for k in names]); Bp = np.array([T[k] for k in names])
gs = np.ptp(S0[ext][:, 1])
rbf = RBFInterpolator(A / gs, Bp, kernel='thin_plate_spline', smoothing=1e-5)
ref = [a for a in sys.argv if a.endswith('.npz') and a != fit_out]
li = np.load(ref[-1], allow_pickle=True)['landmark_indices'] if '--ref-fit' in sys.argv else np.asarray(gh.landmark_vertex_indices) if hasattr(gh, 'landmark_vertex_indices') else None
assert li is not None, 'pass --ref-fit <a fit.npz> to give the landmark vertex list'
W0 = rbf(S0 / gs); X = W0[li].copy()
tm = trimesh.Trimesh(TV, TF, process=False); skin_l = mask('skin')[li] & ext[li]
cp, dd, _ = trimesh.proximity.closest_point(tm, X[skin_l]); X[skin_l] = cp
dist = np.zeros(len(li)); dist[skin_l] = 0.0; dist[~skin_l] = 99.0
np.savez(os.path.join(ev, 'aligned.npz'), landmarks_world=X, landmark_surface_mm=dist, on_skin=skin_l)
np.savez(fit_out, fit_identity=np.zeros((1, 1, 1, gh.identity_dim), np.float32), landmark_indices=li)
json.dump({'target': {k: [round(float(x), 4) for x in T[k]] for k in names}, 'gnm': {k: [round(float(x), 4) for x in Gp[k]] for k in names}}, open(os.path.join(ev, 'sparse_pairs.json'), 'w'), indent=1)
np.save(os.path.join(ev, 'sparse_bent.npy'), W0)
trimesh.Trimesh(W0, tris, process=False).export(os.path.join(ev, 'sparse_bent.obj'))
for k in names:
    p = to_px(T[k])[0]; cv2.circle(dbg, (int(p[0]), int(p[1])), 4, (255, 0, 255), -1); cv2.putText(dbg, k.replace('skull_', 's_'), (int(p[0]) + 5, int(p[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1)
for p in to_px(X[skin_l]): cv2.circle(dbg, (int(p[0]), int(p[1])), 1, (255, 255, 0), -1)
cv2.imwrite(os.path.join(ev, 'sparse_points.jpg'), dbg)
print(json.dumps({'pairs': len(names), 'names': names, 'landmarks_on_skin': int(skin_l.sum()), 'drop_distance_mm_median': round(float(np.median(dd) * 1000), 2),
                  'eye_span_m': round(float(span_w), 4)}))
