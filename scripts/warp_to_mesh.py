"""Warp the fitted GNM head onto a character's head mesh, then carry the 68 OpenXR shapes across.

python warp_to_mesh.py <render_dir> <fit.npz> <eval_dir> <out_dir>
Needs head.npz (target surface) from render_views.py, the fit from fit_views.py and aligned.npz from evaluate_fit.py.

Stages: 1 similarity align   2 landmark thin-plate warp   3 surface snap (non-rigid, smoothness falling)
        with eyelid margins pinned to the target's eye openings   4 eyeballs, teeth, tongue follow   5 shape transfer
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('GNM_CACHE_DIR', os.path.join(os.path.dirname(HERE), 'cache'))
import numpy as np, trimesh
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from gnm.shape import gnm_numpy
from gnm.prediction import gnm_loader

rd, fit_path, ev, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
V4 = gnm_numpy.GNMMajorVersion.V4
gh = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=V4, variant=gnm_numpy.GNMVariant.HEAD)
gx = gnm_numpy.GNM.from_remote(version=V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
fit = np.load(fit_path); al = np.load(os.path.join(ev, 'aligned.npz'))
tgt = np.load(os.path.join(rd, 'head.npz'))
TV, TF = tgt['vertices'], tgt['faces']
tmesh = trimesh.Trimesh(TV, TF, process=False)
fj = os.path.join(rd, 'frame.json')                                # face height from the eyes when known: a bust would inflate it
head_h = json.load(open(fj))['face_height'] if os.path.exists(fj) else float(np.ptp(TV[:, 2]))
unit = head_h / 0.23                                               # how much bigger than a human head
li = fit['landmark_indices']; X = al['landmarks_world']; lm_d = al['landmark_surface_mm']
tris = np.asarray(gx.triangles); NV = gx.num_vertices
grp = lambda n: np.asarray(gh.vertex_group_indices(n))   # the loader adds the eyelid groups to this variant only; same topology
mask = lambda n: np.isin(np.arange(NV), grp(n))
skin, ext, eyes_m = mask('skin'), mask('skin_exterior'), mask('eyes')
report = {}

# ---- source neutral: OpenXR head with the fitted identity, no expression, bind pose
hn = list(gh.identity_names); ident = fit['fit_identity'][0, 0, 0][[hn.index(n) for n in gx.identity_names]]
S0 = np.asarray(gx.vertex_positions_bind_pose(ident, np.zeros(gx.expression_dim, np.float32)), np.float64)
B = np.asarray(gx.expression_basis, np.float64)                 # 68 V 3, offsets from S0

def umeyama(a, b):
    ma, mb = a.mean(0), b.mean(0); A, Bm = a - ma, b - mb
    U, S, Vt = np.linalg.svd(Bm.T @ A / len(a)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / A.var(0).sum()
    return s, R, mb - s * R @ ma

# ---- 1 align through trustworthy landmarks: on the surface, on skin, away from the eyelids
lm_ok = (lm_d < 4.0 * unit) & skin[li] & ~mask('eyelid_keepabove')[li] & ~mask('eye_sockets')[li] & ~mask('mouth_sock')[li]
s, R, t = umeyama(S0[li][lm_ok], X[lm_ok])
A0 = (s * (R @ S0.T)).T + t
report['landmarks_used'] = int(lm_ok.sum()); report['align_scale'] = round(float(s), 3)

def surface_gap(V, sel):
    _, d, _ = trimesh.proximity.closest_point(tmesh, V[sel]); d = d * 1000
    return {'median_mm': round(float(np.median(d)), 2), 'p90_mm': round(float(np.percentile(d, 90)), 2), 'max_mm': round(float(d.max()), 2)}
face = mask('hockey_mask')
report['face_gap_after_align'] = surface_gap(A0, face)

# ---- 2 landmark thin-plate warp (smoothed, so a few bad landmarks do not dent the surface)
rbf = RBFInterpolator(A0[li][lm_ok] / head_h, (X[lm_ok] - A0[li][lm_ok]) / head_h, kernel='thin_plate_spline', smoothing=2e-4)
A1 = A0 + rbf(A0 / head_h) * head_h
_bp = os.path.join(ev, 'sparse_bent.npy')                       # sparse_landmarks.py already bent the whole head, ears included: start from that
if os.path.exists(_bp): A1 = np.load(_bp); report['start'] = 'sparse key point bend'
report['face_gap_after_landmark_warp'] = surface_gap(A1, face)

# ---- target eye openings: boundary loops of the head mesh give the eye centres; the visible lid edge is the
#      innermost head surface seen from the front around each centre
uw, inv = np.unique(np.round(TV, 6), axis=0, return_inverse=True); Fw = inv[TF]
e = np.sort(np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), axis=1); ue, c = np.unique(e, axis=0, return_counts=True); be = ue[c == 1]
adj = {}
for a, b in be: adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
loops, seen = [], set()
for st in adj:
    if st in seen: continue
    comp, stack = [], [st]
    while stack:
        n = stack.pop()
        if n in seen: continue
        seen.add(n); comp.append(n); stack += adj[n]
    loops.append(uw[comp])
bpts = np.vstack(loops) if loops else np.zeros((0, 3))
front_y = TV[:, 1].min()
cands = [l for l in loops if len(l) >= 8 and abs(l[:, 0].mean()) > 0.02 * unit and np.ptp(l[:, 0]) < 0.12 * unit and l[:, 1].mean() < front_y + 0.45 * np.ptp(TV[:, 1])]
eye_loops = []
for sg in (-1, 1):                                                # the largest such opening on each side of the face
    side_c = [l for l in cands if np.sign(l[:, 0].mean()) == sg]
    if side_c: eye_loops.append(max(side_c, key=lambda l: np.ptp(l[:, 0]) * max(np.ptp(l[:, 2]), 1e-4)))
painted = None
if len(eye_loops) < 2:
    # A closed surface (a generated mesh): the eyes are painted on. Find each painted eye in the front view by colour,
    # carry its outline onto the surface, and treat that outline as the lid edge.
    import cv2
    from scipy import ndimage
    cam = json.load(open(os.path.join(rd, 'cameras.json')))['cameras'][0]; M = np.array(cam['world_to_camera'])
    img = cv2.imread(os.path.join(rd, cam['image'])); H_, W_ = img.shape[:2]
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
    def to_world(xy):
        xi_ = np.round(xy).astype(int); z = zb[xi_[:, 1], xi_[:, 0]]; pc = np.stack([(xy[:, 0] + 0.5 - cam['cx']) / cam['fx'] * z, (xy[:, 1] + 0.5 - cam['cy']) / cam['fy'] * z, z], 1)
        return (pc - M[:3, 3]) @ M[:3, :3]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32); on = np.isfinite(zb)
    lidlm = (mask('eyelid_keepabove') | mask('eye_sockets'))[li] & np.isfinite(X).all(1)
    lp = X[lidlm] @ M[:3, :3].T + M[:3, 3]; l2 = np.stack([cam['fx'] * lp[:, 0] / lp[:, 2] + cam['cx'], cam['fy'] * lp[:, 1] / lp[:, 2] + cam['cy']], 1)
    # how many edges each lid landmark is from the lid edge (exterior skin touching the socket lining)
    _nb = [[] for _ in range(NV)]
    for a_, b_, c_ in tris: _nb[a_] += [b_, c_]; _nb[b_] += [a_, c_]; _nb[c_] += [a_, b_]
    _sock = mask('eye_sockets'); _dep = np.full(NV, 99); _fr = [i for i in np.where(ext)[0] if any(_sock[j] and not ext[j] for j in _nb[i])]
    for i in _fr: _dep[i] = 0
    while _fr:
        _nx = []
        for i in _fr:
            for j in _nb[i]:
                if ext[j] and _dep[j] > _dep[i] + 1: _dep[j] = _dep[i] + 1; _nx.append(j)
        _fr = _nx
    lm_depth = _dep[li][lidlm]
    painted = []; dbg = img.copy(); eye_surface = []
    for sg in (-1, 1):
        q = l2[np.sign(X[lidlm][:, 0]) == sg]; c2 = q.mean(0); r_ = 1.8 * max(np.ptp(q[:, 0]), np.ptp(q[:, 1])) / 2 + 4
        yy, xx = np.mgrid[0:H_, 0:W_]; dist = np.hypot(xx - c2[0], yy - c2[1])
        ring = on & (dist > 1.6 * r_) & (dist < 2.4 * r_); skin_c = np.median(lab[ring], axis=0)
        chroma = np.hypot(lab[..., 1] - skin_c[1], lab[..., 2] - skin_c[2]); notdark = lab[..., 0] > 0.55 * skin_c[0]
        cand = on & (dist < 1.5 * r_) & notdark & ((lab[..., 0] > skin_c[0] + 45) | (chroma > 22))
        cand = ndimage.binary_fill_holes(ndimage.binary_closing(cand, iterations=3)); cand = ndimage.binary_opening(cand, iterations=2)
        pm_path = os.path.join(ev, 'eye_masks.png')                 # outlines already found by sparse_landmarks.py: dark eyes defeat the test above
        if os.path.exists(pm_path):
            pm = cv2.imread(pm_path, 0) > 127; lbp, np_ = ndimage.label(pm)
            cms = ndimage.center_of_mass(pm, lbp, range(1, np_ + 1)); cand = lbp == (1 + int(np.argmin([np.hypot(cx_ - c2[0], cy_ - c2[1]) for cy_, cx_ in cms])))
        # The lid landmarks ring the eye: the nearest one in each direction traces the lid edge. Where the colour test finds
        # little (brown eyes on brown skin, a small eye in the picture), that outline is the eye.
        qd = lm_depth[np.sign(X[lidlm][:, 0]) == sg]; inner_ = q[qd <= np.sort(np.unique(qd))[0] + 0]            # the landmark ring nearest the lid edge in the mesh
        if len(inner_) < 8: inner_ = q[qd <= np.sort(np.unique(qd))[min(1, len(np.unique(qd)) - 1)]]
        ci_ = inner_.mean(0); ring_pts = inner_[np.argsort(np.arctan2(inner_[:, 1] - ci_[1], inner_[:, 0] - ci_[0]))]
        poly = np.zeros((H_, W_), np.uint8); cv2.fillPoly(poly, [np.round(ring_pts).astype(np.int32).reshape(-1, 1, 2)], 1); poly = poly > 0
        if not os.path.exists(pm_path) and (cand & poly).sum() < 0.5 * poly.sum(): cand = poly & on; eye_from = 'lid landmarks'
        else: eye_from = 'colour'
        report.setdefault('eye_outline_from', []).append(eye_from)
        lb, n_ = ndimage.label(cand)
        assert n_ > 0, 'no painted eye found on side %d' % sg
        sizes = ndimage.sum(cand, lb, range(1, n_ + 1)); eye_m = lb == (1 + int(np.argmax(sizes)))
        cs, _ = cv2.findContours(eye_m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cnt = max(cs, key=len)[:, 0]
        # the outline as a smooth closed curve: its first few harmonics, not the pixel staircase
        zc = np.fft.fft(cnt[:, 0] + 1j * cnt[:, 1]); kf = np.fft.fftfreq(len(zc), 1.0 / len(zc)); zc[np.abs(kf) > 6] = 0
        zs = np.fft.ifft(zc)[np.linspace(0, len(cnt), 96, endpoint=False).astype(int)]; cnt = np.stack([zs.real, zs.imag], 1)
        cnt = cnt[np.isfinite(zb[np.round(cnt[:, 1]).astype(int), np.round(cnt[:, 0]).astype(int)])]
        inner = np.argwhere(ndimage.binary_erosion(eye_m, iterations=2))[:, ::-1]; surf = to_world(inner); edge = to_world(cnt)
        edge = np.stack([ndimage.gaussian_filter1d(edge[:, k], 1.5, mode='wrap') for k in range(3)], 1)
        painted.append((edge, surf.mean(0))); eye_surface.append(surf); cv2.polylines(dbg, [np.round(cnt).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 1)
        for a_, b_ in q: cv2.circle(dbg, (int(a_), int(b_)), 1, (0, 0, 255), -1)
    os.makedirs(out, exist_ok=True); cv2.imwrite(os.path.join(out, 'painted_eyes.png'), dbg)
    bpts = np.vstack([bpts] + eye_surface)
btree = cKDTree(bpts) if len(bpts) else None
dense, _ = trimesh.sample.sample_surface(tmesh, 400000, seed=1)

def lid_edge(loop, nb=96):
    c = loop.mean(0); rmax = np.linalg.norm((loop - c)[:, [0, 2]], axis=1).max()
    p = dense[(np.linalg.norm((dense - c)[:, [0, 2]], axis=1) < rmax * 1.1) & (dense[:, 1] < loop[:, 1].max() + 0.002)]
    ang = np.arctan2(p[:, 2] - c[2], p[:, 0] - c[0]); rad = np.linalg.norm((p - c)[:, [0, 2]], axis=1)
    b = ((ang + np.pi) / (2 * np.pi) * nb).astype(int) % nb; pts = []
    for k in range(nb):
        m = b == k
        if m.any(): pts.append(p[m][rad[m].argmin()])
    return np.array(pts), c

def split_arcs(P, c):
    """Order a closed loop by angle and split it at its two corners (widest points) into upper and lower arcs."""
    a = np.arctan2(P[:, 2] - c[2], P[:, 0] - c[0]); P = P[np.argsort(a)]
    i0, i1 = int(P[:, 0].argmin()), int(P[:, 0].argmax())
    n = len(P); ring = lambda i, j: P[np.arange(i, i + ((j - i) % n) + 1) % n]
    a1, a2 = ring(i0, i1), ring(i1, i0)[::-1]                    # both run from min-x corner to max-x corner
    return (a1, a2) if a1[:, 2].mean() > a2[:, 2].mean() else (a2, a1)

def arc_param(P):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return d / d[-1]

# GNM lid margin: exterior skin vertices that touch the eye socket lining
nbrs = [[] for _ in range(NV)]
for a, b in np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]): nbrs[a].append(b); nbrs[b].append(a)
sock = mask('eye_sockets')
margin_all = np.array([i for i in np.where(ext)[0] if any(sock[j] and not ext[j] for j in nbrs[i])])
if len(margin_all) < 20: margin_all = grp('eyelid_shrinkwrap')
pin_idx, pin_pos, eye_info = [], [], []
for edge, c in (painted if painted is not None else [lid_edge(l_) for l_ in eye_loops]):
    side = margin_all[np.sign(A1[margin_all, 0] - A1[margin_all, 0].mean()) == np.sign(c[0])]
    mc = A1[side].mean(0)
    for (g_arc_idx, t_arc) in zip(split_arcs(np.c_[A1[side], side], mc), split_arcs(edge, c)):
        gi = g_arc_idx[:, 3].astype(int); gp = arc_param(g_arc_idx[:, :3]); tp = arc_param(t_arc)
        pos = np.stack([np.interp(gp, tp, t_arc[:, k]) for k in range(3)], 1)
        pin_idx += list(gi); pin_pos += list(pos)
    eye_info.append({'side': 'x<0' if c[0] < 0 else 'x>0', 'margin_vertices': int(len(side)),
                     'target_opening_mm': [round(float(np.ptp(edge[:, 0]) * 1000), 1), round(float(np.ptp(edge[:, 2]) * 1000), 1)],
                     'gnm_opening_before_mm': [round(float(np.ptp(A1[side, 0]) * 1000), 1), round(float(np.ptp(A1[side, 2]) * 1000), 1)]})
pin_idx = np.array(pin_idx); pin_pos = np.array(pin_pos)
_, first = np.unique(pin_idx, return_index=True); pin_idx, pin_pos = pin_idx[first], pin_pos[first]
report['eyes'] = eye_info

# ---- 3 surface snap: smooth displacement field over the skin, pulled to the closest target surface
ed = np.unique(np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
Aadj = sp.coo_matrix((np.ones(len(ed) * 2), (np.r_[ed[:, 0], ed[:, 1]], np.r_[ed[:, 1], ed[:, 0]])), shape=(NV, NV)).tocsr()
deg = np.asarray(Aadj.sum(1)).ravel(); L = sp.eye(NV) - sp.diags(1.0 / np.maximum(deg, 1)) @ Aadj
LtL = (L.T @ L).tocsr()
near_eye = np.zeros(NV, bool); near_eye[grp('left_orbital_region')] = True; near_eye[grp('right_orbital_region')] = True
lid_zone = mask('eyelid_keepabove') | sock
data_ok = ext & ~lid_zone                                       # lids are driven by the pinned margin, not by nearest surface
lm_sel = np.where(lm_ok)[0]
Vc = A1.copy()
for it, (alpha, w_lm) in enumerate([(300, 1.0), (100, 0.6), (30, 0.3), (10, 0.15), (3, 0.08), (1, 0.05), (0.5, 0.03)]):
    gm = trimesh.Trimesh(Vc, tris, process=False); n = gm.vertex_normals
    cp, dist, tid = trimesh.proximity.closest_point(tmesh, Vc[data_ok])
    valid = (dist < 0.03 * unit) & ((n[data_ok] * tmesh.face_normals[tid]).sum(1) > 0.2) & ((btree.query(cp)[0] > 0.002 * unit) if btree is not None else True)
    w = np.zeros(NV); tg = np.zeros((NV, 3))
    di = np.where(data_ok)[0][valid]; w[di] = 1.0; tg[di] = cp[valid] - Vc[di]
    w[li[lm_sel]] += w_lm; tg[li[lm_sel]] = (tg[li[lm_sel]] * (w[li[lm_sel]] - w_lm)[:, None] + w_lm * (X[lm_sel] - Vc[li[lm_sel]])) / w[li[lm_sel]][:, None]
    w[pin_idx] = 20.0; tg[pin_idx] = pin_pos - Vc[pin_idx]
    solve = factorized((alpha * LtL + sp.diags(w) + 1e-9 * sp.eye(NV)).tocsc())
    D = np.stack([solve(w * tg[:, k]) for k in range(3)], 1)
    Vc[skin] += D[skin]
W = Vc
report['face_gap_after_surface_snap'] = surface_gap(W, face)
report['exterior_skin_gap_valid_region'] = surface_gap(W, np.where(data_ok)[0][valid])
report['lid_margin_to_target_mm'] = round(float(np.median(np.linalg.norm(W[pin_idx] - pin_pos, axis=1)) * 1000), 2)
_, md, _ = trimesh.proximity.closest_point(trimesh.Trimesh(W, tris, process=False), TV)
frontm = (TV[:, 1] < np.percentile(TV[:, 1], 45)) & (TV[:, 2] > X[lm_ok][:, 2].min())
report['target_front_to_warped_mm'] = {'median': round(float(np.median(md[frontm]) * 1000), 2), 'p90': round(float(np.percentile(md[frontm], 90) * 1000), 2)}

# ---- 4 parts that are not skin follow the skin around them (scale + rotation + translation)
part_xf = np.zeros((NV, 3, 3)); part_set = np.zeros(NV, bool)
part_T = {}
def follow(part, anchor):
    s_, R_, t_ = umeyama(S0[anchor], W[anchor]); W[part] = (s_ * (R_ @ S0[part].T)).T + t_; part_T[tuple(np.where(part)[0][:1])] = (s_, R_); return s_, R_
def sphere_fit(P):
    A_ = np.c_[2 * P, np.ones(len(P))]; x = np.linalg.lstsq(A_, (P ** 2).sum(1), rcond=None)[0]
    return x[:3], float(np.sqrt(x[3] + x[:3] @ x[:3]))
lining = sock & ~ext
eye_geo = {}
eye_pts = np.load(os.path.join(rd, 'eyes.npz'))['vertices'] if os.path.exists(os.path.join(rd, 'eyes.npz')) else None
for name in ('left_eye', 'right_eye'):
    part = mask(name); sgn = np.sign(A1[part, 0].mean())
    anchor = pin_idx[np.sign(A1[pin_idx, 0] - A1[pin_idx, 0].mean()) == sgn]
    mc = pin_pos[np.isin(pin_idx, anchor)]; c0 = mc.mean(0); r0 = np.linalg.norm((mc - c0)[:, [0, 2]], axis=1).max()
    rr = np.linalg.norm((dense - c0)[:, [0, 2]], axis=1)
    # the lids wrap the eyeball: target skin in a band just outside the opening, front side only
    band = dense[(rr < r0 * 1.25) & (dense[:, 1] < c0[1] + 0.25 * r0) & (np.abs(dense[:, 2] - c0[2]) < r0 * 0.9)]
    cen, rad = sphere_fit(np.vstack([band, mc])); src = 'lid skin (unreliable)'
    if eye_pts is not None:                                     # the character has eyeball geometry: use it
        ep = eye_pts[np.sign(eye_pts[:, 0]) == sgn]; ec = ep.mean(0)
        ep = ep[np.linalg.norm(ep - ec, axis=1) > 0.8 * np.percentile(np.linalg.norm(ep - ec, axis=1), 90)]   # outer shell only
        cen, rad = sphere_fit(ep); src = 'eye mesh'
    elif painted is not None:                                   # a closed surface: the painted eye is a cap of the eyeball
        es = eye_surface[0 if sgn < 0 else 1]; cen_f, rad_f = sphere_fit(es); wid = float(np.ptp(es[:, 0]))
        rad = float(np.clip(rad_f, 0.45 * wid, 1.2 * wid)); n_ = es.mean(0) - cen_f; n_ /= np.linalg.norm(n_)
        cen = es.mean(0) - n_ * (rad - (rad_f - np.linalg.norm(es.mean(0) - cen_f))) if rad != rad_f else cen_f
        src = 'painted eye surface (sphere fit %.1f mm, used %.1f mm)' % (rad_f * 1000, rad * 1000)
    gc, gr = sphere_fit(S0[part & mask('scleras')])
    s_ = rad / gr
    W[part] = (s_ * (R @ (S0[part] - gc).T)).T + cen; part_xf[part] = s_ * R; part_set |= part
    # Socket lining: wrap it round the eyeball from the lid margin to the back, by how deep each vertex is in the bag
    side_l = np.where(lining & (np.sign(A1[:, 0] - A1[pin_idx, 0].mean()) == sgn))[0]
    depth = np.full(NV, -1); depth[anchor] = 0; frontier = list(anchor); in_side = np.zeros(NV, bool); in_side[side_l] = True
    while frontier:
        nxt = []
        for i in frontier:
            for j in nbrs[i]:
                if in_side[j] and depth[j] < 0: depth[j] = depth[i] + 1; nxt.append(j)
        frontier = nxt
    side_l = side_l[depth[side_l] > 0]; u = depth[side_l] / depth[side_l].max()
    mp = W[anchor] - cen; m_th = np.arctan2(mp[:, 2], mp[:, 0]); m_phi = np.arccos(np.clip(-mp[:, 1] / np.linalg.norm(mp, axis=1), -1, 1))
    o = np.argsort(m_th); m_th, m_phi = m_th[o], m_phi[o]
    v = W[side_l] - cen; th = np.arctan2(v[:, 2], v[:, 0])
    phi0 = np.interp(th, np.r_[m_th[-1] - 2 * np.pi, m_th, m_th[0] + 2 * np.pi], np.r_[m_phi[-1], m_phi, m_phi[0]])
    phi = phi0 + u * (np.pi - phi0); rl = rad * 1.02
    W[side_l] = cen + rl * np.c_[np.sin(phi) * np.cos(th), -np.cos(phi), np.sin(phi) * np.sin(th)]
    inside = side_l
    eye_geo[name] = (cen, rad, anchor, sgn)
    report[name] = {'scale_vs_gnm': round(float(s_ / s), 2), 'centre': np.round(cen, 4).tolist(), 'radius_mm': round(float(rad * 1000), 1), 'from': src,
                    'lining_vertices_wrapped': int(len(inside))}
mouth_anchor = mask('mouth_sock') | mask('upper_lip') | mask('lower_lip')
mouth_parts = ('upper_teeth_and_gums', 'lower_teeth_and_gums', 'tongue')
ms, mR, mt = umeyama(S0[mouth_anchor], W[mouth_anchor])
for name in mouth_parts:
    part = mask(name); W[part] = (ms * (mR @ S0[part].T)).T + mt; part_xf[part] = ms * mR; part_set |= part

# ---- 5 shape transfer: each vertex's offsets go through the local stretch and turn of its neighbourhood
xf = np.zeros((NV, 3, 3))
for i in np.where(~part_set)[0]:
    j = nbrs[i]; P = S0[j] - S0[i]; Q = W[j] - W[i]
    # add the normal direction so the fit is not flat
    nP = np.cross(P[0], P[1]); nQ = np.cross(Q[0], Q[1])
    if np.linalg.norm(nP) > 0 and np.linalg.norm(nQ) > 0:
        k = np.sqrt(np.linalg.norm(Q, axis=1).mean() / max(np.linalg.norm(P, axis=1).mean(), 1e-12))
        P = np.vstack([P, nP / np.linalg.norm(nP) * np.linalg.norm(P, axis=1).mean()]); Q = np.vstack([Q, nQ / np.linalg.norm(nQ) * np.linalg.norm(Q, axis=1).mean()])
    M = np.linalg.lstsq(P, Q, rcond=None)[0].T
    U_, S_, Vt_ = np.linalg.svd(M)
    if np.linalg.det(U_ @ Vt_) < 0: U_[:, -1] *= -1
    xf[i] = np.sort(S_)[1] * (U_ @ Vt_)                          # turn plus the middle stretch: robust to slivers
xf[part_set] = part_xf[part_set]
free = ~part_set
for _ in range(40):                                             # smooth the transforms over the skin so offsets stay coherent
    sm = (Aadj @ xf.reshape(NV, 9)) / np.maximum(deg, 1)[:, None]
    xf[free] = (0.5 * xf.reshape(NV, 9) + 0.5 * sm).reshape(NV, 3, 3)[free]
Bw = np.einsum('vij,svj->svi', xf, B)
names = list(gx.expression_names)


# ---- 6 teeth, gums and tongue: shrink toward the front teeth until they stay inside the face in the test poses
ext_faces = tris[ext[tris].all(1)]
def cheek_clearance(V, idx):
    """Smallest gap between the given teeth/gum vertices and the cheek beside them (negative = through the cheek)."""
    m_ = trimesh.Trimesh(V, ext_faces, process=False); P = V[idx]; mid = V[ext, 0].mean()
    o = P.copy(); o[:, 0] = mid; dirs = np.zeros_like(P); dirs[:, 0] = np.sign(P[:, 0] - mid); dirs[dirs[:, 0] == 0, 0] = 1
    loc, ray, _ = m_.ray.intersects_location(o, dirs, multiple_hits=True)
    first = np.full(len(P), np.inf); np.minimum.at(first, ray, np.abs(loc[:, 0] - mid))
    return float((first - np.abs(P[:, 0] - mid)).min())
allm = mask('upper_teeth_and_gums') | mask('lower_teeth_and_gums') | mask('tongue')
teeth_only = mask('upper_teeth_and_gums') | mask('lower_teeth_and_gums')
fwd = W[teeth_only][:, 1]; pivot = W[teeth_only][fwd < np.percentile(fwd, 8)].mean(0)       # front teeth
depth_axis = np.ptp(W[teeth_only][:, 1])
poses = [{}, {'jaw_drop': 1}, {'lip_corner_puller_l': 1, 'lip_corner_puller_r': 1}, {'lip_stretcher_l': 1, 'lip_stretcher_r': 1}, {'jaw_drop': 1, 'lip_corner_puller_l': 1, 'lip_corner_puller_r': 1}]
W_big, Bw_big = W.copy(), Bw.copy()
def scaled(k):
    Wk = W_big.copy(); Bk = Bw_big.copy()
    Wk[allm] = pivot + k * (W_big[allm] - pivot)
    for name in mouth_parts:                                       # each part keeps its motion, shrunk about its own centre of motion
        part = mask(name); dc = Bw_big[:, part].mean(1, keepdims=True); Bk[:, part] = dc + k * (Bw_big[:, part] - dc)
    return Wk, Bk
need = 0.001 * unit; chosen = None; trail = []
for k in np.arange(1.0, 0.49, -0.05):
    Wk, Bk = scaled(k); back = teeth_only & (Wk[:, 1] > pivot[1] + 0.3 * depth_axis * k); worst = 1e9
    for pose in poses:
        off = sum(wt * Bk[names.index(n_)] for n_, wt in pose.items()) if pose else 0
        V_ = Wk + off; worst = min(worst, cheek_clearance(V_, np.where(back)[0]))
    trail.append((round(float(k), 2), round(worst * 1000, 2)))
    if worst >= need: chosen = k; break
if chosen is None: chosen = max(trail, key=lambda t_: t_[1])[0]
W, Bw = scaled(chosen)
# Is there room for teeth at all? At rest the lips are closed, so nothing of the teeth or gums should be visible from the
# front: count the teeth and gum vertices with no skin between them and a viewer in front of the face.
_sf = tris[skin[tris].all(1)]; _sm = trimesh.Trimesh(W, _sf, process=False)
_ti = np.where(mask('upper_teeth_and_gums') | mask('lower_teeth_and_gums'))[0]
_out = ~_sm.ray.intersects_any(W[_ti], np.tile([0.0, -1.0, 0.0], (len(_ti), 1)))
# Teeth seen through slightly parted lips are not a fault: they show in a narrow band at the lip line. Teeth that stand
# outside the face show over a tall band. Moving them back does not help either case (tried: 6 mm changed nothing).
_vis = W[_ti][_out]; _band = float(np.percentile(_vis[:, 2], 97) - np.percentile(_vis[:, 2], 3)) / unit * 1000 if len(_vis) > 5 else 0.0
report['teeth_visible_band_mm'] = round(_band, 1)
report['teeth_outside_skin_at_rest'] = round(float(_out.mean()), 3)
report['teeth_fit_possible'] = bool(max(c_ for _, c_ in trail) >= need * 1000 and (_out.mean() < 0.02 or (_out.mean() < 0.06 and _band < 6.0)))
report['teeth_fit'] = {'scale': round(float(chosen), 2), 'cheek_clearance_mm_by_scale': trail,
                       'lower_gum_width_mm': round(float(np.ptp(W[mask('lower_teeth_and_gums'), 0]) * 1000), 1)}

# ---- 7 blink: rebuild eyes_closed so the lids meet, travelling round the eyeball
def rot(axis, ang):
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
def slerp(a_, b_, f):
    na, nb = np.linalg.norm(a_), np.linalg.norm(b_); a1, b1 = a_ / na, b_ / nb
    om = np.arccos(np.clip(a1 @ b1, -1, 1))
    d_ = a1 if om < 1e-6 else (np.sin((1 - f) * om) * a1 + np.sin(f * om) * b1) / np.sin(om)
    return d_ * ((1 - f) * na + f * nb)
CLOSE_AT = 0.8                                                    # the lids meet this far down from the upper lid
blink_report = {}
for name, (cen, rad, anchor, sgn) in eye_geo.items():
    # which OpenXR side is this eye: the one whose blink moves this margin
    bl = max(('eyes_closed_l', 'eyes_closed_r'), key=lambda n_: np.linalg.norm(B[names.index(n_)][anchor], axis=1).sum())
    bi = names.index(bl); Bsrc = np.linalg.norm(B[bi], axis=1)
    up, lo = split_arcs(np.c_[W[anchor], anchor], W[anchor].mean(0))
    tu, tl = arc_param(up[:, :3]), arc_param(lo[:, :3])
    at = lambda arc, tt, t_: np.array([np.interp(t_, tt, arc[:, k]) for k in range(3)])
    target = {}
    for arc, tt in ((up, tu), (lo, tl)):
        for row, t_ in zip(arc, tt):
            target[int(row[3])] = cen + slerp(at(up, tu, t_) - cen, at(lo, tl, t_) - cen, CLOSE_AT)
    m_idx = np.array(sorted(target)); m_tgt = np.array([target[i] for i in m_idx])
    m_ax, m_ang, m_rho = [], [], []
    for i, tg_ in zip(m_idx, m_tgt):
        d0, d1 = W[i] - cen, tg_ - cen; ax = np.cross(d0, d1); nrm = np.linalg.norm(ax)
        m_ax.append(ax / nrm if nrm > 1e-12 else np.array([1.0, 0, 0])); m_rho.append(np.linalg.norm(d1) / np.linalg.norm(d0))
        m_ang.append(np.arctan2(nrm, d0 @ d1))
    m_ax, m_ang, m_rho = np.array(m_ax), np.array(m_ang), np.array(m_rho)
    # skin near the lid edge follows the edge, fading out with distance and stopping short of the brow
    travel = m_ang * np.linalg.norm(W[m_idx] - cen, axis=1)
    mt_tree = cKDTree(W[m_idx])
    cand = np.where(skin & (np.linalg.norm(W - cen, axis=1) < rad * 2.0) & (np.sign(W[:, 0] - W[ext, 0].mean()) == sgn))[0]
    KM = 4; dd, nn = mt_tree.query(W[cand], k=KM)
    brow = np.where(mask('left_brow_region') | mask('right_brow_region') | mask('middle_brow_region'))[0]
    to_brow = cKDTree(W[brow]).query(W[m_idx])[0]
    reach_m = np.maximum(np.minimum(1.6 * travel, 0.8 * to_brow), 0.006 * unit)
    wk = 1.0 / (dd + 1e-6) ** 2; wk /= wk.sum(1, keepdims=True)          # blend the nearest few edge vertices: no seams between them
    rvec = np.einsum('pk,pkc->pc', wk, (m_ax * m_ang[:, None])[nn]); rho = (wk * m_rho[nn]).sum(1); reach = (wk * reach_m[nn]).sum(1)
    wgt = np.clip(1 - dd[:, 0] / reach, 0, 1); wgt = wgt * wgt * (3 - 2 * wgt)
    keep = wgt > 0; side_v = cand[keep]
    newB = np.zeros((NV, 3))
    for i, rv, rh, w_ in zip(side_v, rvec[keep], rho[keep], wgt[keep]):
        if i in target: newB[i] = target[i] - W[i]; continue
        ang = np.linalg.norm(rv); v_ = W[i] - cen
        newB[i] = (cen + (rot(rv / ang, w_ * ang) @ v_ if ang > 1e-9 else v_) * (1 + w_ * (rh - 1))) - W[i]
    # even out the movement over the skin, keeping the lid edge where it has to be
    fixed = np.zeros(NV, bool); fixed[m_idx] = True; region = np.zeros(NV, bool); region[side_v] = True
    ring = region.copy()
    for _ in range(3): ring |= (Aadj @ ring.astype(float)) > 0
    ring &= skin; sm_idx = np.where(ring & ~fixed)[0]
    for _ in range(12):
        avg = (Aadj @ newB) / np.maximum(deg, 1)[:, None]; newB[sm_idx] = 0.5 * newB[sm_idx] + 0.5 * avg[sm_idx]
    side_v = np.where(ring)[0]
    closed = W + newB
    # nothing ends inside the eyeball
    dv = closed[side_v] - cen; dn = np.linalg.norm(dv, axis=1); ins = dn < rad * 1.005
    fix = side_v[ins]; newB[fix] = cen + dv[ins] / dn[ins, None] * rad * 1.01 - W[fix]
    Bw[bi] = np.where(skin[:, None], newB, Bw[bi])
    closed = W + Bw[bi]
    gap = [np.linalg.norm((cen + slerp(at(up, tu, t_) - cen, at(lo, tl, t_) - cen, CLOSE_AT)) - closed[int(r_[3])]) for r_, t_ in zip(up, tu)]
    ug = np.array([np.linalg.norm(closed[int(r_[3])] - np.array([np.interp(t_, tl, closed[lo[:, 3].astype(int)][:, k]) for k in range(3)])) for r_, t_ in zip(up, tu)])
    half = W + 0.5 * Bw[bi]; lidv = side_v[np.linalg.norm(W[side_v] - cen, axis=1) < rad * 1.1]
    pen = rad - np.linalg.norm(half[lidv] - cen, axis=1) if len(lidv) else np.zeros(1)
    if not len(lidv): print('no lid vertices near the eyeball:', name, 'radius', rad, 'nearest', float(np.linalg.norm(W[side_v] - cen, axis=1).min()), flush=True)
    blink_report[name] = {'shape': bl, 'vertices_moved': int(len(side_v)), 'lid_gap_when_closed_mm': round(float(ug.max() * 1000), 2),
                          'margin_travel_mm': round(float(np.linalg.norm(Bw[bi][m_idx], axis=1).max() * 1000), 1),
                          'deepest_cut_into_eyeball_at_half_blink_mm': round(float(max(pen.max(), 0) * 1000), 2)}
report['blink'] = blink_report

# ---- 8 ARKit names: each of the 52 is a sum of OpenXR shapes
ARKIT = json.load(open(os.path.join(HERE, 'openxr_to_arkit.json')))['shapes']
ark_names = list(ARKIT); Bark = np.zeros((len(ark_names), NV, 3))
for i, an in enumerate(ark_names):
    for on, wt in ARKIT[an].items(): Bark[i] += wt * Bw[names.index(on)]
report['arkit_shapes'] = len(ark_names)
report['openxr_shapes_unused'] = sorted(set(names) - {o for v_ in ARKIT.values() for o in v_})
mat = np.zeros(NV, np.int32); mat[mask('scleras')] = 1; mat[mask('irises')] = 2; mat[mask('pupils')] = 3; mat[mask('teeth')] = 4; mat[mask('gums') | mask('tongue')] = 5
mat[mask('eye_exteriors') & ~mask('eye_interiors')] = 6     # clear outer shell of the eyeball: hidden in previews
groups = {('group_' + g): mask(g) for g in ('skin', 'skin_exterior', 'upper_teeth_and_gums', 'lower_teeth_and_gums', 'tongue', 'eyes', 'mouth_sock', 'eye_sockets', 'upper_lip', 'lower_lip', 'upper_lip_region', 'lower_lip_region')}
np.savez_compressed(os.path.join(out, 'warped.npz'), unit=unit, vertices=W, faces=tris, shape_names=np.array(names + ark_names), shape_offsets=np.concatenate([Bw, Bark]).astype(np.float32),
                    openxr_names=np.array(names), arkit_names=np.array(ark_names), **groups,
                    vertex_material=mat, aligned_start=A0, landmark_warp=A1, gnm_vertices_world=W, gnm_faces=tris,
                    pin_idx=pin_idx, pin_pos=pin_pos)
json.dump(report, open(os.path.join(out, 'warp_report.json'), 'w'), indent=1)
print(json.dumps(report, indent=1))
