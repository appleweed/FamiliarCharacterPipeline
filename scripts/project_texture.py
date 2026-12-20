"""Paint the warped GNM head from still images with known cameras.

python project_texture.py <warped.npz> <image_dir with cameras.json> <out_dir> [--size 2048] [--views 0,1,2]
Writes skin.png, eye_l.png, eye_r.png (GNM's own UV layout, one image per UDIM tile), coverage.png and uv.npz.
Each texel takes a blend of the views that see it squarely; texels no view sees are filled from their neighbours.
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'GNM'))
os.environ.setdefault('GNM_CACHE_DIR', os.path.join(os.path.dirname(HERE), 'cache'))
import numpy as np, cv2
from scipy import ndimage
from gnm.shape import gnm_numpy
a = sys.argv[1:]; wp, img_dir, out = a[0], a[1], a[2]
S = int(a[a.index('--size') + 1]) if '--size' in a else 2048
os.makedirs(out, exist_ok=True)
w = np.load(wp, allow_pickle=True); V = w['gnm_vertices_world']; F = w['gnm_faces']; vm = w['vertex_material']
gx = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
assert np.array_equal(np.asarray(gx.triangles), F), 'face order differs from GNM'
TUV = np.asarray(gx.triangle_uvs, float); TILE = np.asarray(gx.triangle_udim_tiles).astype(int)
keep = ~(vm[F] == 6).all(1)                                        # the clear eye shell is not painted and hides nothing
if '--no-teeth' in sys.argv: keep &= ~np.isin(TILE, (1006, 1007))          # teeth, gums and tongue left out: no room for them in this head
unit = float(w['unit']) if 'unit' in w.files else float(np.ptp(V[:, 2])) / 0.23
cams = json.load(open(os.path.join(img_dir, 'cameras.json')))['cameras']
if '--views' in a: cams = [cams[int(i)] for i in a[a.index('--views') + 1].split(',')]

def raster(P2, Z, H, W):
    """Face index and depth per pixel. P2 (T,3,2) in pixels, Z (T,3) or None."""
    fid = -np.ones((H, W), np.int32); zb = np.full((H, W), np.inf)
    lo = np.floor(P2.min(1)).astype(int); hi = np.ceil(P2.max(1)).astype(int)
    for t in range(len(P2)):
        x0, y0 = max(lo[t, 0], 0), max(lo[t, 1], 0); x1, y1 = min(hi[t, 0], W - 1), min(hi[t, 1], H - 1)
        if x1 < x0 or y1 < y0: continue
        (ax, ay), (bx, by), (cx, cy) = P2[t]; area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-9: continue
        xs = np.arange(x0, x1 + 1) + 0.5; ys = (np.arange(y0, y1 + 1) + 0.5)[:, None]
        w0 = ((bx - xs) * (cy - ys) - (by - ys) * (cx - xs)) / area; w1 = ((cx - xs) * (ay - ys) - (cy - ys) * (ax - xs)) / area; w2 = 1 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if Z is not None:
            z = w0 * Z[t, 0] + w1 * Z[t, 1] + w2 * Z[t, 2]; sub = zb[y0:y1 + 1, x0:x1 + 1]; m &= z < sub; sub[m] = z[m]
        fid[y0:y1 + 1, x0:x1 + 1][m] = t
    return fid, zb

# vertex normals
fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); VN = np.zeros_like(V)
for k in range(3): np.add.at(VN, F[keep][:, k], fn[keep])
VN /= np.linalg.norm(VN, axis=1, keepdims=True) + 1e-12

# what each view sees
views = []
for c in cams:
    M = np.array(c['world_to_camera']); Pc = V @ M[:3, :3].T + M[:3, 3]
    px = np.stack([c['fx'] * Pc[:, 0] / Pc[:, 2] + c['cx'], c['fy'] * Pc[:, 1] / Pc[:, 2] + c['cy']], 1)
    fidv, zb = raster(px[F[keep]], Pc[F[keep], 2], c['height'], c['width'])
    front = np.where(fidv >= 0, TILE[np.where(keep)[0]][np.maximum(fidv, 0)], 0)   # which surface is in front at each pixel
    big = np.where(np.isfinite(zb), zb, 1e6); edge = ndimage.maximum_filter(big, 5) - ndimage.minimum_filter(big, 5)
    raw = cv2.imread(os.path.join(img_dir, c['image']), cv2.IMREAD_COLOR); img = raw.astype(np.float32)
    bg = np.zeros((raw.shape[0] + 2, raw.shape[1] + 2), np.uint8)   # background: what floods in from the corners
    for sx, sy in ((0, 0), (raw.shape[1] - 1, 0), (0, raw.shape[0] - 1), (raw.shape[1] - 1, raw.shape[0] - 1)):
        cv2.floodFill(raw.copy(), bg, (sx, sy), 0, (10, 10, 10), (10, 10, 10), 8 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8))   # against the corner's colour: a neighbour-to-neighbour test leaks into smooth skin
    bg = cv2.dilate(bg[1:-1, 1:-1], np.ones((7, 7), np.uint8)) > 0
    other = {t_: cv2.dilate(((front != t_) & (front > 0)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for t_ in (1001, 1002, 1004)}
    views.append((M, c, zb, edge, img, -M[:3, :3].T @ M[:3, 3], bg, other)); print('view', c['image'], 'covered px', int(np.isfinite(zb).sum()), flush=True)

report_iris = {}
def paint(tile, size):
    idx = np.where(keep & (TILE == tile))[0]; uv = TUV[idx]
    P2 = np.stack([uv[..., 0] * size, (1 - uv[..., 1]) * size], -1); fid, _ = raster(P2, None, size, size)
    ys, xs = np.where(fid >= 0); t = fid[ys, xs]; A, B, C = P2[t, 0], P2[t, 1], P2[t, 2]; p = np.stack([xs + 0.5, ys + 0.5], 1)
    area = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
    w0 = ((B[:, 0] - p[:, 0]) * (C[:, 1] - p[:, 1]) - (B[:, 1] - p[:, 1]) * (C[:, 0] - p[:, 0])) / area
    w1 = ((C[:, 0] - p[:, 0]) * (A[:, 1] - p[:, 1]) - (C[:, 1] - p[:, 1]) * (A[:, 0] - p[:, 0])) / area; w2 = 1 - w0 - w1
    f = F[idx[t]]; P = w0[:, None] * V[f[:, 0]] + w1[:, None] * V[f[:, 1]] + w2[:, None] * V[f[:, 2]]
    N = w0[:, None] * VN[f[:, 0]] + w1[:, None] * VN[f[:, 1]] + w2[:, None] * VN[f[:, 2]]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    acc = np.zeros((len(P), 3)); ws = np.zeros(len(P)); tol = 0.002 * unit; use = views
    if tile != 1001:                                               # an eye is painted from the one view that sees it best: blending views blurs the iris
        def score(vw):
            d_ = vw[5] - P; return float(np.clip((N * d_).sum(1) / np.linalg.norm(d_, axis=1), 0, 1).sum())
        use = [max(views, key=score)]
    for M, c, zb, edge, img, centre, bg, other in use:
        Pc = P @ M[:3, :3].T + M[:3, 3]; x = c['fx'] * Pc[:, 0] / Pc[:, 2] + c['cx']; y = c['fy'] * Pc[:, 1] / Pc[:, 2] + c['cy']
        xi = np.clip(np.floor(x).astype(int), 0, c['width'] - 1); yi = np.clip(np.floor(y).astype(int), 0, c['height'] - 1)
        ok = (x >= 0) & (x < c['width']) & (y >= 0) & (y < c['height']) & (Pc[:, 2] < zb[yi, xi] + tol) & (edge[yi, xi] < 4 * tol) & ~bg[yi, xi] & ~other[tile][yi, xi]
        d = centre - P; cosv = (N * d).sum(1) / np.linalg.norm(d, axis=1)
        wt = np.clip((cosv - 0.25) / 0.75, 0, 1) ** 3 * ok
        col = np.stack([ndimage.map_coordinates(img[..., k], [y - 0.5, x - 0.5], order=1, mode='nearest') for k in range(3)], 1)
        acc += wt[:, None] * col; ws += wt
    tex = np.zeros((size, size, 3), np.float32); seen = np.zeros((size, size), bool); good = ws > 0.02
    tex[ys[good], xs[good]] = (acc[good] / ws[good, None]); seen[ys[good], xs[good]] = True
    chart = fid >= 0; cover = float(seen.sum()) / max(int(chart.sum()), 1)
    if tile != 1001:
        mat = vm[F[idx[t]]].min(1); wh = good & (mat == 1); G = np.zeros((size, size), bool); G[ys[good], xs[good]] = True
        if wh.any():
            lum = (acc[wh] / ws[wh, None]).sum(1); white = np.median((acc[wh] / ws[wh, None])[lum >= np.percentile(lum, 60)], axis=0)
            # The lids hide part of the iris in a still. Find the iris among what was seen (not eye white, around the dark
            # pupil), take its radius from the sides where eye white was seen beyond it, and complete the circle:
            # each hidden texel takes the seen texel opposite it through the centre, or the ring's typical colour.
            cand = G & (np.linalg.norm(tex - white, axis=2) > 70); lb, n_ = ndimage.label(cand)
            if n_:
                comp = lb == (1 + int(np.argmax(ndimage.sum(cand, lb, range(1, n_ + 1))))); py, px_ = np.where(comp)
                dark = tex[py, px_].sum(1); sel = dark <= np.percentile(dark, 8); cy, cx = py[sel].mean(), px_[sel].mean()
                rr = np.hypot(py - cy, px_ - cx); ang = ((np.arctan2(py - cy, px_ - cx) + np.pi) / (2 * np.pi) * 72).astype(int) % 72; rim = []
                for k in range(72):
                    if not (ang == k).any(): continue
                    rm = rr[ang == k].max(); th = (k + 0.5) / 72 * 2 * np.pi - np.pi
                    qy, qx = int(round(cy + (rm + 4) * np.sin(th))), int(round(cx + (rm + 4) * np.cos(th)))
                    if 0 <= qy < size and 0 <= qx < size and G[qy, qx] and not cand[qy, qx]: rim.append((cx + rm * np.cos(th), cy + rm * np.sin(th)))
                if len(rim) >= 8:
                    rim = np.array(rim); A_ = np.c_[2 * rim, np.ones(len(rim))]; sol = np.linalg.lstsq(A_, (rim ** 2).sum(1), rcond=None)[0]
                    fx_, fy_ = sol[0], sol[1]; Rf = float(np.sqrt(sol[2] + fx_ ** 2 + fy_ ** 2)); Rm = float(np.median(np.hypot(rim[:, 0] - cx, rim[:, 1] - cy)))
                    if abs(Rf - Rm) < 0.25 * Rm and np.hypot(fx_ - cx, fy_ - cy) < 0.35 * Rm: cx, cy, R_ = fx_, fy_, Rf     # the rim says where the centre is
                    else: R_ = Rm
                    yy, xx = np.mgrid[0:size, 0:size]; dd = np.hypot(yy - cy, xx - cx); inside = (fid >= 0) & (dd < R_)
                    ring = np.zeros((int(R_) + 3, 3)); last = None
                    for r in range(int(R_) + 3):
                        m_ = comp & (np.abs(dd - r) < 1.5)
                        if m_.sum() >= 4: c_ = tex[m_]; l_ = c_.sum(1); last = np.median(c_[(l_ >= np.percentile(l_, 25)) & (l_ <= np.percentile(l_, 90))], axis=0)   # ignore lid shadow and glints
                        ring[r] = last if last is not None else white
                    clean = ring[np.minimum(dd.astype(int), len(ring) - 1)]
                    keep_seen = comp & inside & ((np.linalg.norm(tex - clean, axis=2) < 45) | (dd < 0.45 * R_))   # real iris detail and the pupil's highlight
                    hl = G & inside & (dd < 0.45 * R_) & ~cand; keep_seen |= hl
                    tex[inside & ~keep_seen] = clean[inside & ~keep_seen]
                    edge_ = (dd >= R_ - 1.5) & (dd < R_ + 1.5) & (fid >= 0); t_e = np.clip((dd - (R_ - 1.5)) / 3, 0, 1)[edge_][:, None]
                    tex[edge_] = (1 - t_e) * tex[edge_] + t_e * white                                               # soft rim
                    G[inside | edge_] = True; G &= ~((dd >= R_ + 1.5) & (dd < R_ * 1.3) & cand)                    # dark strays just outside become eye white
                    report_iris[tile] = {'radius_texels': round(R_, 1), 'texels_rebuilt': int((inside & ~keep_seen).sum())}
            good = G[ys, xs]
            tex[ys[~good], xs[~good]] = white; seen[ys, xs] = True
            soft = np.stack([ndimage.gaussian_filter(tex[..., k], 1.5) for k in range(3)], -1); tex[ys[~good], xs[~good]] = soft[ys[~good], xs[~good]]
    for sg in (1.5, 3, 6, 12, 24, 48, 96):                          # fill what no view saw, nearest colours first
        if seen.all(): break
        num = np.stack([ndimage.gaussian_filter(tex[..., k] * seen, sg) for k in range(3)], -1); den = ndimage.gaussian_filter(seen.astype(np.float32), sg)
        new = (~seen) & (den > 0.02); tex[new] = num[new] / den[new, None]; seen |= new
    return np.clip(tex, 0, 255).astype(np.uint8), chart, (fid >= 0) & ~(np.isin(np.arange(size * size).reshape(size, size), ys[good] * size + xs[good])), cover

report = {}
for name, tile, size in (('skin', 1001, S), ('eye_l', 1002, S // 4), ('eye_r', 1004, S // 4)):
    tex, chart, unseen, cover = paint(tile, size); cv2.imwrite(os.path.join(out, name + '.png'), tex)
    report[name] = {'size': size, 'texels_seen_by_a_view': round(cover, 3), **({'iris': report_iris[tile]} if tile in report_iris else {})}; print(name, report[name], flush=True)
    if name == 'skin':
        cv = np.zeros((size, size, 3), np.uint8); cv[chart] = (90, 160, 90); cv[unseen] = (60, 60, 220); cv2.imwrite(os.path.join(out, 'coverage.png'), cv)
np.savez_compressed(os.path.join(out, 'uv.npz'), triangle_uvs=TUV.astype(np.float32), tiles=TILE, keep=keep)
json.dump(report, open(os.path.join(out, 'texture_report.json'), 'w'), indent=1)
