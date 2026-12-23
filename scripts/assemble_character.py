"""Put a finished GNM head (shapes and texture) on a rigged generated body, and export one character GLB.

blender -b --python assemble_character.py -- <body_rig.blend> <warped_clean.npz> <texture dir> <joints.json> <out.glb> [--report out.json]

The head was made from its own generated mesh, at its own size. It is scaled and moved onto the body's head by
matching surfaces, the body's own head is cut away, the head's neck skin is drawn onto the body's neck so the two meet,
the body's colour is brought to the head's at the join, and the head is skinned: face rigid on the Head bone, neck
taking the body's weights.
"""
import bpy, bmesh, sys, os, json
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree
a = sys.argv[sys.argv.index('--') + 1:]; blend, wp, td, jp, dst = a[:5]
rpath = a[a.index('--report') + 1] if '--report' in a else None
bpy.ops.wm.open_mainfile(filepath=blend)
body = bpy.data.objects['Body']; rig = bpy.data.objects['Armature']; J = json.load(open(jp)); H = J['height']; jt = {k: np.array(v) for k, v in J['joints'].items()}
HEAD0 = np.array([v.co[:] for v in body.data.vertices]); TREE0 = __import__('mathutils.bvhtree', fromlist=['BVHTree']).BVHTree.FromPolygons(HEAD0.tolist(), [p_.vertices[:] for p_ in body.data.polygons])      # the body's own head, before it is cut away: what hair was fitted to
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
a_trim, a_full, a_top, a_cut = 0.22 * NL, 0.5 * NL, 0.92 * NL, 0.30 * NL   # a_trim is the seam: the body ends there and the head's skin begins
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
# The sides get a share of that height too. With the blend as short there as at the front, a head whose neck is slimmer than
# the body's narrows to its own width in a centimetre or two, and that shows as a fold on each side of the neck, deeper on
# the side the head tilts to.
bf = np.clip((((V0 - NK) - np.outer(A0, AX)) @ BD / NR + 0.5) / 1.5, 0, 1); bf = bf * bf * (3 - 2 * bf)
TOP = a_top + bf * 1.1 * NL; FULL = a_full + bf * 0.2 * NL
def fade(i):
    k = float(np.clip((TOP[i] - A0[i]) / (TOP[i] - FULL[i]), 0, 1)); return k * k * (3 - 2 * k)


rep['join'] = {'ring_vertices': int(len(ring)), 'neck_length': round(NL, 4), 'neck_lean_deg': round(float(np.degrees(np.arccos(AX[2]))), 1), 'trim_full_top_cut_along_neck': [round(x, 4) for x in (a_trim, a_full, a_top, a_cut)]}
dg = bpy.context.evaluated_depsgraph_get(); bvh = BVHTree.FromObject(body, dg)
# The seam. Head and body must not overlap at the join: two layers of skin show their edge, and in the app the under layer
# shadows the upper one. So the body is cut by a flat plane across the neck at the ring's level, and the head's ring is put
# exactly on that cut, vertex for vertex: the two meshes then share one edge, like the two sides of a texture seam.
def seam_loop(bm_):
    """Cut the body across the neck at the ring's level, drop what is above, and return the cut's vertices in order round the neck."""
    bmesh.ops.bisect_plane(bm_, geom=bm_.verts[:] + bm_.edges[:] + bm_.faces[:], dist=1e-7, plane_co=Vector(NK + a_trim * AX), plane_no=Vector(AX), clear_outer=True)
    adj = {}
    for e in bm_.edges:
        if e.is_boundary and all(abs(along(v.co) - a_trim) < 1e-4 for v in e.verts):
            x, y = e.verts; adj.setdefault(x, []).append(y); adj.setdefault(y, []).append(x)
    loops, seen = [], set()
    for start in adj:
        if start in seen: continue
        lp, prev = [start], None; seen.add(start)
        while True:
            nx = [v for v in adj[lp[-1]] if v is not prev and v not in seen]
            if not nx: break
            prev = lp[-1]; lp.append(nx[0]); seen.add(nx[0])
        loops.append(lp)
    return max(loops, key=lambda lp: sum((lp[i].co - lp[i - 1].co).length for i in range(len(lp))))   # the neck, not a stray strand of hair cut by the same plane
def on_loop(P, L):
    """For each point, the nearest place on the closed line L: segment, fraction along it, the point there."""
    d = np.roll(L, -1, 0) - L; f = np.clip(((P[:, None, :] - L[None]) * d[None]).sum(2) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
    C = L[None] + f[:, :, None] * d[None]; s_ = np.linalg.norm(C - P[:, None, :], axis=2).argmin(1); r_ = np.arange(len(P)); return s_, f[r_, s_], C[r_, s_]
bmt = bmesh.new(); bmt.from_mesh(body.data); SL = np.array([v.co[:] for v in seam_loop(bmt)], dtype=np.float64); bmt.free()
seg_len = np.linalg.norm(np.roll(SL, -1, 0) - SL, axis=1); cum = np.concatenate([[0.0], np.cumsum(seg_len)]); LT = float(cum[-1])
# The ring's vertices in order round the neck, so they keep that order along the cut (two that swapped would fold the skin).
radj = {}
for (x, y), c in edges.items():
    if c == 1 and x in ring_set and y in ring_set: radj.setdefault(x, []).append(y); radj.setdefault(y, []).append(x)
rorder, rseen = [int(ring[0])], {int(ring[0])}
while True:
    nx = [v for v in radj.get(rorder[-1], []) if v not in rseen]
    if not nx: break
    rorder.append(int(nx[0])); rseen.add(int(nx[0]))
one_loop = len(rorder) == len(ring) and rorder[0] in radj.get(rorder[-1], [])
rorder += [int(v) for v in ring if int(v) not in rseen]
slid = np.array([V0[i] + (a_trim - A0[i]) * AX for i in rorder])
# Each ring vertex goes straight in or out from the neck's axis to the cut. (The nearest place on the cut bunches vertices up
# beside the neck's tendons, where the cut turns inward, and the skin above folds.)
E1 = BD; E2 = np.cross(AX, E1); C0 = NK + a_trim * AX; flat = lambda P: np.stack([(P - C0) @ E1, (P - C0) @ E2], 1)
S2, L2 = flat(slid), flat(SL); L2b = np.roll(L2, -1, 0); tpar = np.zeros(len(slid)); cr = lambda a_, b_: a_[..., 0] * b_[..., 1] - a_[..., 1] * b_[..., 0]
for n_, q in enumerate(S2):
    d_ = q / max(np.linalg.norm(q), 1e-12); den = cr(L2b - L2, d_[None]); den = np.where(np.abs(den) < 1e-15, 1e-15, den); f_ = -cr(L2, d_[None]) / den
    X = L2 + f_[:, None] * (L2b - L2); ok = (f_ >= 0) & (f_ <= 1) & (X @ d_ > 0)
    if ok.any(): k_ = np.where(ok)[0][np.linalg.norm(X[ok] - q, axis=1).argmin()]; tpar[n_] = cum[k_] + f_[k_] * seg_len[k_]
    else: sg1, fc1, _ = on_loop(slid[n_:n_ + 1], SL); tpar[n_] = cum[sg1[0]] + fc1[0] * seg_len[sg1[0]]
if one_loop:
    # Then spread them along the cut as they are spread round the ring: the same order and the same proportions, turned so they
    # sit as near as can be to straight in or out. Spaced evenly, no stretch of the cut is left without a ring vertex, so the
    # body's own cut vertices move only a millimetre or so when they are folded into the ring's.
    step = np.diff(np.concatenate([tpar, tpar[:1]])); sign = 1.0 if np.median(((step + LT / 2) % LT) - LT / 2) > 0 else -1.0
    rl = np.linalg.norm(np.roll(slid, -1, 0) - slid, axis=1); sr = np.concatenate([[0.0], np.cumsum(rl[:-1])]) / rl.sum() * LT
    off = (tpar - sign * sr) * (2 * np.pi / LT); t0 = np.arctan2(np.sin(off).mean(), np.cos(off).mean()) * LT / (2 * np.pi)
    tpar = (t0 + sign * sr) % LT
sg = np.clip(np.searchsorted(cum, tpar, 'right') - 1, 0, len(SL) - 1); fc = (tpar - cum[sg]) / np.maximum(seg_len[sg], 1e-12)
SEAM = (SL[sg] + fc[:, None] * (np.roll(SL, -1, 0) - SL)[sg]).astype(np.float32).astype(np.float64)        # as the files will store them, so both meshes hold the very same numbers
seam_of = {i: n_ for n_, i in enumerate(rorder)}
rep['join']['seam'] = {'cut_vertices': int(len(SL)), 'cut_length_mm': round(LT * 1000, 1), 'ring_is_one_loop': bool(one_loop), 'ring_moved_mm_max': round(float(np.linalg.norm(SEAM - slid, axis=1).max()) * 1000, 2)}
move = np.zeros_like(V0); zone = np.where(ext & used & (A0 < TOP))[0]; hitN = np.zeros_like(V0)
back = V0[:, 1] > np.median(V0[ext & used, 1])
for i in zone:
    hit = bvh.find_nearest(Vector(SEAM[seam_of[i]] if i in ring_set else V0[i]))
    if hit[0] is None: continue
    k = fade(i); zk[i] = k; hitN[i] = hit[1]
    move[i] = SEAM[seam_of[i]] - V0[i] if i in ring_set else k * (np.array(hit[0]) - V0[i])    # the ring goes onto the cut itself; the skin above it onto where the body's surface was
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
for i in ring_set: V1[i] = SEAM[seam_of[i]]
# Teeth and puckered lips. With full lips the upper front teeth show over the lower lip when the mouth puckers, and the ends
# of the rows pass through the lips. Moving the teeth for good cured that but hid them in a smile, where they should show,
# and left only the ends of the rows in view at the mouth corners. So the teeth stay where the fit put them and are drawn
# back, apart and narrower by the puckering shapes themselves (--teeth-back mm, --teeth-apart mm, --teeth-narrow factor),
# twice over at full strength so that half a pucker, as in speech, already clears the lip. The tongue has no such shape to
# ride on and came out through the lower lip, so it does sit back and down for good.
fwd = R @ np.array([0.0, -1.0, 0.0]); up = R @ np.array([0.0, 0.0, 1.0]); side = R @ np.array([1.0, 0.0, 0.0])
UT, LT_, TG = (w[k_].astype(bool) for k_ in ('group_upper_teeth_and_gums', 'group_lower_teeth_and_gums', 'group_tongue')); tm = UT | LT_
if '--teeth-back' in a:
    tb = float(a[a.index('--teeth-back') + 1]) / 1000.0; ap = float(a[a.index('--teeth-apart') + 1]) / 1000.0 if '--teeth-apart' in a else 0.0
    k_ = float(a[a.index('--teeth-narrow') + 1]) if '--teeth-narrow' in a else 1.0
    V1[TG] -= fwd * (tb + 0.002) + up * ap
    pull = np.zeros_like(V1); pull[tm] -= fwd * tb; pull[LT_] -= up * 2 * ap; pull[UT] += up * ap   # the lower row twice as far: funnelled lips turn the lower lip out and leave it standing in view
    pull[tm] -= np.outer(((V1[tm] - V1[tm].mean(0)) @ side) * (1 - k_), side)
    for an in ('mouthPucker', 'mouthFunnel'):
        if an in OFF: OFF[an] = OFF[an] + 2.0 * pull
    rep['teeth'] = {'in_pucker_and_funnel_back_mm': tb * 2000, 'apart_mm': ap * 2000, 'narrowed_to': round(1 - 2 * (1 - k_), 2), 'tongue_back_mm': (tb + 0.002) * 1000, 'tongue_down_mm': ap * 1000}
# The lips at rest. A fitted mouth often rests a hair open, and the teeth behind show through as a thin white line. Close
# the gap: across the mouth, the skin above the lip line comes down and the skin below comes up, each by three quarters of
# the gap there (so they press together a little), fading out a few millimetres from the line. Shapes are unchanged: they move the lips from this new rest.
LIPU, LIPL = w['group_upper_lip'].astype(bool) & used, w['group_lower_lip'].astype(bool) & used
if LIPU.any() and LIPL.any():
    c_ = V1[LIPU | LIPL].mean(0); X_ = (V1 - c_) @ side; Z_ = (V1 - c_) @ up; Y_ = (V1 - c_) @ fwd; bw_ = 0.002
    x0_ = max(X_[LIPU].min(), X_[LIPL].min()); x1_ = min(X_[LIPU].max(), X_[LIPL].max()); nbin = max(int((x1_ - x0_) / bw_), 1)
    bu = np.clip(((X_[LIPU] - x0_) / bw_).astype(int), 0, nbin - 1); bl = np.clip(((X_[LIPL] - x0_) / bw_).astype(int), 0, nbin - 1)
    zu = np.full(nbin, np.nan); zl = np.full(nbin, np.nan)
    for b_ in range(nbin):
        if (bu == b_).any(): zu[b_] = Z_[LIPU][bu == b_].min()
        if (bl == b_).any(): zl[b_] = Z_[LIPL][bl == b_].max()
    ok_ = ~np.isnan(zu) & ~np.isnan(zl); xs_ = x0_ + (np.arange(nbin) + 0.5) * bw_
    if ok_.sum() > 3:
        gap = np.clip(np.interp(xs_, xs_[ok_], (zu - zl)[ok_]), 0, 0.0025); mid = np.interp(xs_, xs_[ok_], ((zu + zl) / 2)[ok_])
        gap = np.convolve(np.pad(gap, 2, mode='edge'), np.ones(5) / 5, 'valid'); mid = np.convolve(np.pad(mid, 2, mode='edge'), np.ones(5) / 5, 'valid')
        skin_ = used & ~tm & ~TG & ~w['group_eyes'].astype(bool)
        near_ = skin_ & (X_ > x0_) & (X_ < x1_) & (Y_ > Y_[LIPU | LIPL].max() - 0.012)
        gi_ = np.interp(X_[near_], xs_, gap); dz = Z_[near_] - np.interp(X_[near_], xs_, mid); t_ = np.clip(np.abs(dz) / 0.006, 0, 1)
        V1[near_] -= np.outer(np.sign(dz) * 0.75 * gi_ * (1 - t_) ** 2, up)
        rep['lips'] = {'gap_at_rest_mm_max': round(float(gap.max()) * 1000, 2), 'gap_at_rest_mm_median': round(float(np.median(gap)) * 1000, 2), 'vertices_moved': int((gi_ * (1 - t_) ** 2 > 1e-5).sum())}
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
BA = along(BV); rad = np.linalg.norm((BV - NK) - np.outer(BA, AX), axis=1); a0, a1 = -0.6 * NL, 0.9 * NL; twisted = 0
# The level where the share starts rises with the distance from the neck's axis, as a cone, so the skin of the shoulders
# beside the neck gets none and there is no edge where the share stops dead (skin would shear along such an edge).
for i in np.where(BA > a0)[0]:
    lo_ = a0 + 0.5 * max(rad[i] - NR, 0.0); d_ = bw[i]
    if BA[i] <= lo_: continue
    h = float(np.clip((BA[i] - lo_) / (a1 - a0), 0, 1)); h = 0.5 * (h + h * h * (3 - 2 * h))      # eased only half: a full ease starts so slowly that the whole bend falls in the top of the neck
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
# The head's skin is far finer than the body under it, so weights taken from the nearest body vertex come in patches with a
# step at each patch's edge, and the neck crumples along those steps when the head tilts. Even them out over the skin, the
# ring left exactly as the body's edge and the face left on the Head bone.
nb_ = {}
for e_ in edges:
    nb_.setdefault(e_[0], []).append(e_[1]); nb_.setdefault(e_[1], []).append(e_[0])
free = [i for i in range(len(V1)) if used[i] and ext[i] and A0[i] < TOP[i] and i not in ring_set and i in nb_]
for _ in range(40):
    new = {}
    for i in free:
        acc = {}
        for j in nb_[i]:
            for g, x in weights[j].items(): acc[g] = acc.get(g, 0.0) + x
        t_ = sum(acc.values())
        if t_ > 0: new[i] = {g: 0.5 * weights[i].get(g, 0.0) + 0.5 * acc.get(g, 0.0) / t_ for g in set(acc) | set(weights[i])}
    for i, w_ in new.items(): weights[i] = w_
rep['join']['neck_skin_vertices_with_evened_weights'] = len(free)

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
# Hands grafted on by graft_hands.py carry the body's colour per vertex: they take the same change.
hands = bpy.data.objects.get('Hands')
if hands and 'Col' in hands.data.color_attributes:
    ca_ = hands.data.color_attributes['Col']; c_ = np.zeros(len(ca_.data) * 4); ca_.data.foreach_get('color', c_); c_ = c_.reshape(-1, 4)
    e_ = np.where(c_[:, :3] <= 0.0031308, c_[:, :3] * 12.92, 1.055 * np.clip(c_[:, :3], 0, 1) ** (1 / 2.4) - 0.055); e_ = np.clip(e_ * gain, 0, 1)
    c_[:, :3] = np.where(e_ <= 0.04045, e_ / 12.92, ((e_ + 0.055) / 1.055) ** 2.4); ca_.data.foreach_set('color', c_.ravel())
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
# The corners of the mouth again: grey smudges are left there, the shadow the source picture had in the corner and beside
# the lower lip. Within a centimetre of each corner, any texel darker than it should be is painted the colour that belongs
# there: lip at the lips, fading to the skin's own colour a few millimetres away.
xs_l = (V1[lip_i] - V1[lip_i].mean(0)) @ side; corners = [V1[lip_i[xs_l.argmin()]], V1[lip_i[xs_l.argmax()]]]; RC = 0.011
skinmask = regmask & ~lipmask; skincol = np.percentile(sp[skinmask][:, :3], 60, axis=0) if skinmask.any() else np.array([0.85, 0.8, 0.78])
dcor = np.min([np.linalg.norm(V1 - c_, axis=1) for c_ in corners], axis=0); cw_v = np.clip(1 - dcor / RC, 0, 1); cw_v = cw_v * cw_v * (3 - 2 * cw_v)
dl_v = np.array([kl.find(Vector(V1[i]))[2] if cw_v[i] > 0 else 9.0 for i in range(len(V1))]); fl_v = np.clip(dl_v / 0.005, 0, 1)[:, None]
tc_v = lipcol[None, :] * (1 - fl_v) + skincol[None, :] * fl_v; LW = np.array([0.3, 0.59, 0.11]); smudge = 0
for ti in range(len(Fk)):
    f = Fk[ti]
    if TILE[idx[ti]] != 1001 or cw_v[f].max() <= 0 or not (ext[f].all() or ti in inner_faces): continue
    r = raster(ti, tol=-0.05)
    if r is None: continue
    tcol = r[2] @ tc_v[f]; cw_ = r[2] @ cw_v[f]; cur = sp[r[0], r[1], :3]; lt, lc = tcol @ LW, cur @ LW
    w_ = (cw_ * np.clip((0.97 * lt - lc) / (0.08 * lt), 0, 1))[:, None]; sp[r[0], r[1], :3] = (1 - w_) * cur + w_ * tcol; smudge += int((w_[:, 0] > 0.05).sum())
rep['mouth'] = {'corner_texels_recoloured': smudge, 'dark_texels_repainted': int(dark.sum()), 'inner_lip_faces_painted': len(inner_faces), 'lip_colour': np.round(lipcol, 3).tolist()}
joined = bpy.data.images.new('skin_joined', Wt, Ht); joined.pixels = sp.ravel().tolist(); joined.filepath_raw = os.path.join(os.path.dirname(dst), 'skin_joined.png'); joined.file_format = 'PNG'; joined.save(); skin_img = joined
rep['colour']['neck_texels_blended'] = painted
bsdf = next(n for n in bmat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
for sock in ('Metallic', 'Roughness', 'Normal'):
    for l in list(bsdf.inputs[sock].links): bmat.node_tree.links.remove(l)
bsdf.inputs['Metallic'].default_value = 0.0; bsdf.inputs['Roughness'].default_value = 0.6; bmat.name = 'body'
bm = bmesh.new(); bm.from_mesh(body.data)
# Cut the body at the seam (the same cut as measured above), then give its new edge a vertex at each of the ring's places and
# fold its own cut vertices into those: the body's edge is then the head's ring exactly, with nothing of the body above it.
n_body = len(bm.verts); lp = seam_loop(bm); sg2, fc2, _ = on_loop(SEAM, np.array([v.co[:] for v in lp], dtype=np.float64)); by_seg = {}
for j in range(len(SEAM)): by_seg.setdefault(int(sg2[j]), []).append((float(fc2[j]), j))
seam_v = [None] * len(SEAM)
for s_, lst in by_seg.items():
    cur, vb, f_cur = lp[s_], lp[(s_ + 1) % len(lp)], 0.0
    for f_, j in sorted(lst):
        rel = min(max((f_ - f_cur) / max(1 - f_cur, 1e-12), 1e-5), 1 - 1e-5)
        _, nv = bmesh.utils.edge_split(bm.edges.get((cur, vb)), cur, rel); nv.co = Vector(SEAM[j]); seam_v[j] = nv; cur, f_cur = nv, f_
# Fold each of the body's own cut vertices into the ring vertex beside it. Where that would turn a triangle over (a sliver
# left by the cut), try the ring vertex on its other side; failing both, it stays, slid onto the straight edge between them.
bm.normal_update(); seq = []
for s_ in range(len(lp)): seq += [('o', lp[s_])] + [('r', j) for _, j in sorted(by_seg.get(s_, []))]
was = {f: f.normal.copy() for v in lp for f in v.link_faces}; dl = bm.verts.layers.deform.verify(); tmap, held = {}, []
def turned(v):
    for f in v.link_faces:
        f.normal_update()
        if f.calc_area() > 1e-11 and f in was and f.normal.dot(was[f]) < 0.1: return True
    return False
for n_, (kind, v) in enumerate(seq):
    if kind != 'o': continue
    lo = next(seq[(n_ - k_) % len(seq)][1] for k_ in range(1, len(seq)) if seq[(n_ - k_) % len(seq)][0] == 'r')
    hi = next(seq[(n_ + k_) % len(seq)][1] for k_ in range(1, len(seq)) if seq[(n_ + k_) % len(seq)][0] == 'r')
    old = v.co.copy(); done = False
    for j in sorted((lo, hi), key=lambda j: (Vector(SEAM[j]) - old).length):
        v.co = Vector(SEAM[j])
        if not turned(v): tmap[v] = seam_v[j]; done = True; break
    if done: continue
    A_, B_ = Vector(SEAM[lo]), Vector(SEAM[hi]); t_ = min(max((old - A_).dot(B_ - A_) / max((B_ - A_).length_squared, 1e-18), 0.05), 0.95); v.co = A_.lerp(B_, t_)
    wl, wh = dict(seam_v[lo][dl].items()), dict(seam_v[hi][dl].items()); v[dl].clear()
    for g_ in set(wl) | set(wh): v[dl][g_] = (1 - t_) * wl.get(g_, 0.0) + t_ * wh.get(g_, 0.0)       # between its neighbours' weights, so it stays on their edge when posed
    held.append((v, lo, hi, t_))
bmesh.ops.weld_verts(bm, targetmap=tmap)
bm.verts.index_update(); seam_bi = [v.index for v in seam_v]; held_i = [(v.index, lo, hi, t_) for v, lo, hi, t_ in held]
bm.to_mesh(body.data); bm.free(); body.data.update()
# The same light on both sides of the seam: the body's edge keeps the normals the uncut body had there (PN, read before the cut).
def body_normal(q):
    h_ = bvh.find_nearest(Vector(q))
    if h_[2] is None: return None
    a_, b_, c_ = PV[h_[2]]; v0, v1, v2 = b_ - a_, c_ - a_, np.array(h_[0][:]) - a_; d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1; den = d00 * d11 - d01 * d01
    if abs(den) < 1e-18: return np.array(h_[1][:])
    bv_ = (d11 * d20 - d01 * d21) / den; bw_ = (d00 * d21 - d01 * d20) / den; bc = np.clip([1 - bv_ - bw_, bv_, bw_], 0, 1); n_ = bc @ PN[h_[2]]; return n_ / max(np.linalg.norm(n_), 1e-9)
SEAM_N = np.array([body_normal(q) for q in SEAM]); bnrm = np.array([v.normal[:] for v in body.data.vertices]); bnrm[seam_bi] = SEAM_N
for bi_, lo, hi, t_ in held_i: n_ = (1 - t_) * SEAM_N[lo] + t_ * SEAM_N[hi]; bnrm[bi_] = n_ / max(np.linalg.norm(n_), 1e-9)
body.data.normals_split_custom_set_from_vertices(bnrm.tolist())
# And the same weights: the ring takes the weights the body's edge has, so the two cannot part when posed.
gi = {g.index: g.name for g in body.vertex_groups}
for j, i in enumerate(rorder): weights[i] = {gi[g.group]: g.weight for g in body.data.vertices[seam_bi[j]].groups if g.weight > 1e-4}
gone = n_body - len(body.data.vertices) + len(SEAM)
rep['join']['seam']['body_cut_vertices_kept_on_the_edge'] = len(held_i)
rep['join']['seam']['gap_between_meshes_mm_max'] = round(float(np.abs(np.array([body.data.vertices[b_].co[:] for b_ in seam_bi]) - SEAM).max()) * 1000, 4)
rep['body'] = {'vertices_cut': int(gone), 'vertices_left': len(body.data.vertices)}

# The eye-look shapes move the lids but leave the eyeballs where they are, so the eyes would never turn. Each eyeball is
# turned about its own centre in those shapes: 30 degrees in or out, 22 up, 28 down at full strength.
def turned(P, c, axis, deg):
    a = np.radians(deg); k = axis / np.linalg.norm(axis); v = P - c
    return v * np.cos(a) + np.cross(k, v) * np.sin(a) + np.outer(v @ k, k) * (1 - np.cos(a)) - v
rep['eyes'] = {}
for tile_, nm_ in ((1002, 'eye_l'), (1004, 'eye_r')):
    ev = np.unique(F[np.asarray(TILE) == tile_]); ev = ev[used[ev]]
    if not len(ev): continue
    c = 0.5 * (V1[ev].min(0) + V1[ev].max(0)); left = float((c - V1[used].mean(0)) @ side) > 0     # the character's left is +side
    for an, axis, deg in ((f"eyeLookOut{'Left' if left else 'Right'}", up, 30.0 if left else -30.0), (f"eyeLookIn{'Left' if left else 'Right'}", up, -30.0 if left else 30.0),
                          (f"eyeLookUp{'Left' if left else 'Right'}", np.cross(fwd, up), 22.0), (f"eyeLookDown{'Left' if left else 'Right'}", np.cross(fwd, up), -28.0)):
        if an in OFF: OFF[an] = OFF[an].copy(); OFF[an][ev] += turned(V1[ev], c, axis, deg)
    rep['eyes'][nm_] = {'vertices': int(len(ev)), 'side': 'left' if left else 'right', 'radius_mm': round(float(np.linalg.norm(V1[ev] - c, axis=1).max()) * 1000, 1)}

# ---- 5. Build the head object, skin it, export.
me = bpy.data.meshes.new('Head'); me.from_pydata(V1.tolist(), [], Fk.tolist()); me.update(); ob = bpy.data.objects.new('Head', me); bpy.context.scene.collection.objects.link(ob)
def mat(name, image=None, rgb=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); b.inputs['Roughness'].default_value = 0.6
    if image:
        tx = m.node_tree.nodes.new('ShaderNodeTexImage'); tx.image = image if not isinstance(image, str) else bpy.data.images.load(os.path.join(td, image)); m.node_tree.links.new(tx.outputs['Color'], b.inputs['Base Color'])
    else: b.inputs['Base Color'].default_value = (*rgb, 1)
    me.materials.append(m)
# Teeth, gums and tongue get darker toward the back of the mouth, as they would in the shade of the cheeks. A game renderer
# lights the back teeth as brightly as the front ones, and in a wide mouth they then show as white points at its corners.
def shaded(name, front, back):
    im = bpy.data.images.new(name, 64, 4); px = np.ones((4, 64, 4)); t_ = np.linspace(0, 1, 64)[None, :, None] ** 0.8
    px[:, :, :3] = np.array(front)[None, None, :] * (1 - t_) + np.array(back)[None, None, :] * t_
    im.pixels = px.ravel().tolist(); im.filepath_raw = os.path.join(os.path.dirname(dst), name + '.png'); im.file_format = 'PNG'; im.save(); return im
mat('skin', skin_img); mat('eye_l', 'eye_l.png'); mat('eye_r', 'eye_r.png'); mat('teeth', shaded('teeth_shade', (0.92, 0.89, 0.83), (0.15, 0.11, 0.1)))
mat('gums', shaded('gums_shade', (0.5, 0.2, 0.2), (0.11, 0.04, 0.04))); mat('mouth', shaded('mouth_shade', tuple(float(x) for x in 0.45 * lipcol), (0.16, 0.045, 0.045))); mat('tongue', shaded('tongue_shade', (0.62, 0.3, 0.31), (0.2, 0.08, 0.09)))
next(n for n in me.materials[5].node_tree.nodes if n.type == 'BSDF_PRINCIPLED').inputs['Roughness'].default_value = 1.0      # no glints from the lining
depth = -(V1 @ fwd); d0 = depth[tm & used].min() if (tm & used).any() else 0.0; dspan = max(0.5 * (depth[tm & used].max() - d0), 1e-4) if (tm & used).any() else 1.0
shade_u = np.clip((depth - d0) / dspan + 0.18 * LT_, 0.02, 0.98)             # full dark half way back; the lower row sits in the lip's shade, so it starts darker
sock = w['group_mouth_sock'].astype(bool)
uvl = me.uv_layers.new(name='UVMap')
for p in me.polygons:
    p.use_smooth = True; ti = idx[p.index]; tile = int(TILE[ti]); f = F[ti]
    if tile == 1001 and (sock[f] & ~ext[f]).all() and p.index not in inner_faces:
        # The lining of the mouth: dark, so an open mouth with no teeth reads as a mouth. It starts in the shaded lip colour
        # where the lips' painted inner faces end and darkens over the next 16 mm: lips seldom seal at the corners, and a
        # lining that was dark from its first face showed there as a black notch.
        p.material_index = 5
        for li in p.loop_indices:
            v_ = me.loops[li].vertex_index; uvl.data[li].uv = (float(np.clip((dlip[v_] - INNER) / 0.016, 0.02, 0.98)) if sockv[v_] else 0.02, 0.5)
        continue
    p.material_index = 0 if tile == 1001 else 1 if tile == 1002 else 2 if tile == 1004 else (6 if TG[f].all() else 3 if vm[f].min() == 4 else 4)
    for li in p.loop_indices:
        k = int(np.where(f == me.loops[li].vertex_index)[0][0]); uvl.data[li].uv = (float(TUV[ti, k, 0]), float(TUV[ti, k, 1])) if p.material_index < 3 else (float(shade_u[f[k]]), 0.5)
# For --dump: every kept face's material and corner UVs, while the mesh still has every head vertex at its own index.
DUMP_F = np.array([[me.loops[li].vertex_index for li in p.loop_indices] for p in me.polygons]); DUMP_M = np.array([p.material_index for p in me.polygons]); DUMP_UV = np.array([[uvl.data[li].uv[:] for li in p.loop_indices] for p in me.polygons])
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
for i in np.where(used & (zk > 0))[0]:
    bn_ = body_normal(V1[i]); bn_ = hitN[i] if bn_ is None else bn_
    j = remap[i]; kq = min(1.0, zk[i] * 1.5); n_ = (1 - kq) * own[j] + kq * bn_; cn[j] = n_ / max(np.linalg.norm(n_), 1e-9)
for i in ring_set: cn[remap[i]] = SEAM_N[seam_of[i]]
# The inner faces of the lips are painted as lip, but they face into the mouth, so they are lit as its inside: dark notches
# with bright specks at the corners of the mouth. They are given a normal that faces forward, and fix_morph_normals.py keeps
# it in every shape (it reads the list of places written here).
inner_v = sorted({int(v) for ti in inner_faces for v in Fk[ti] if sock[v] and used[v]})
for v in inner_v: cn[remap[v]] = fwd
# At each corner of the mouth the skin is pinched into a few small faces that point every way. Lit by their own normals
# they show as a dark notch with bright specks, worse in a smile. The patch within 7 mm of each corner takes the normal of
# the smooth skin in a ring round it, fading out toward the patch's edge.
held_v = list(inner_v); lip_i = np.where(lipv)[0]; rep['mouth']['corner_vertices_smoothed'] = 0
if len(lip_i):
    skin_v = np.unique(Fk[np.asarray(TILE)[np.asarray(idx)] == 1001]); skin_v = skin_v[used[skin_v]]; s_ = V1[lip_i] @ side
    for c in (V1[lip_i[s_.argmax()]], V1[lip_i[s_.argmin()]]):
        d_ = np.linalg.norm(V1[skin_v] - c, axis=1); ring_ = skin_v[(d_ > 0.007) & (d_ < 0.012) & ext[skin_v]]
        if not len(ring_): continue
        nbar = own[remap[ring_]].mean(0); nbar /= max(np.linalg.norm(nbar), 1e-9)
        for v, dv in zip(skin_v[d_ < 0.007], d_[d_ < 0.007]):
            k = float(np.clip((0.007 - dv) / 0.003, 0, 1)); n_ = (1 - k) * cn[remap[v]] + k * nbar; cn[remap[v]] = n_ / max(np.linalg.norm(n_), 1e-9); rep['mouth']['corner_vertices_smoothed'] += 1
            if k > 0.5: held_v.append(int(v))
json.dump([[round(float(V1[v][0]), 6), round(float(V1[v][2]), 6), round(float(-V1[v][1]), 6)] for v in sorted(set(held_v))], open(dst + '.hold_normals.json', 'w'))
rep['mouth']['inner_lip_vertices_facing_forward'] = len(inner_v)
me.normals_split_custom_set_from_vertices(cn.tolist())
ob.parent = rig; md = ob.modifiers.new('Armature', 'ARMATURE'); md.object = rig
# ---- Hair and hats the body came wearing were fitted to the body's own head, which is gone. Each vertex is put the same
# way out from the new head as it was from the old one: along a ray from the middle of the skull, as far beyond the new
# surface as it was beyond the old, the two skulls matched by their size on each axis. The moves are then evened over the mesh.
from mathutils.bvhtree import BVHTree
def far_hit(tree, c, d, reach=0.45):
    o_ = Vector(c); u = Vector(d).normalized(); best = None; gone = 0.0
    while gone < reach:
        hit = tree.ray_cast(o_ + u * (gone + 1e-4), u, reach - gone)
        if hit[0] is None: break
        gone += hit[3] + 1e-4; best = gone
    return best
rep['on_head'] = []
for hob in [o_ for o_ in bpy.data.objects if o_.get('on_head')]:
    hz = jt['Head'][2]; old = HEAD0[HEAD0[:, 2] > hz]; new = V1[V1[:, 2] > hz]
    c0, h0 = (old.max(0) + old.min(0)) / 2, (old.max(0) - old.min(0)) / 2; c1, h1 = (new.max(0) + new.min(0)) / 2, (new.max(0) - new.min(0)) / 2; k = float(np.mean(h1 / h0))
    t1 = BVHTree.FromPolygons(V1.tolist(), Fk.tolist()); hm = hob.data; P0 = np.array([v.co[:] for v in hm.vertices]); move = np.zeros_like(P0); missed = 0
    for i, p_ in enumerate(P0):
        d0 = p_ - c0; r = float(np.linalg.norm(d0)); d1 = d0 / h0 * h1; a = far_hit(TREE0, c0, d0); b = far_hit(t1, c1, d1)
        if a is None or b is None: move[i] = c1 + d1 - p_; missed += 1
        else: move[i] = c1 + d1 / np.linalg.norm(d1) * (b + (r - a) * k) - p_
    nb = [[] for _ in P0]
    for e in hm.edges: nb[e.vertices[0]].append(e.vertices[1]); nb[e.vertices[1]].append(e.vertices[0])
    for _ in range(12): move = np.array([0.5 * move[i] + 0.5 * move[n_].mean(0) if n_ else move[i] for i, n_ in enumerate(nb)])
    for v, m_ in zip(hm.vertices, move): v.co = Vector(P0[v.index] + m_)
    hm.update(); rep['on_head'].append({'name': hob.name, 'vertices': len(P0), 'skull_size_ratio': [round(float(x), 3) for x in h1 / h0], 'rays_missed': missed, 'moved_mm_mean': round(float(np.linalg.norm(move, axis=1).mean()) * 1000, 1)})
if '--dump' in a:      # the finished head as arrays, for building it onto another body (gnm_body_prepare.py)
    full_n = np.zeros((len(V1), 3)); full_n[used] = cn
    np.savez(a[a.index('--dump') + 1], V=V1, used=used, F=DUMP_F, MAT=DUMP_M, UV=DUMP_UV, normals=full_n, held=np.array(sorted(set(held_v)), int), shape_names=np.array(arkit), shape_offsets=np.array([OFF[an] for an in arkit], np.float32),
             skin=skin_img.filepath_raw, tri_index=np.array(idx), materials=np.array([[m_.name, (next((n_.image.filepath_raw for n_ in m_.node_tree.nodes if n_.type == 'TEX_IMAGE' and n_.image), ''))] for m_ in me.materials]))
bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_morph=True, export_morph_normal=True, export_animations=False, export_yup=True, export_skins=True,
                          export_image_format='JPEG', export_jpeg_quality=92, export_def_bones=False)
rep['out'] = {'file': dst, 'mb': round(os.path.getsize(dst) / 1e6, 1), 'shapes': len(arkit), 'head_vertices': len(me.vertices)}
if rpath: json.dump(rep, open(rpath, 'w'), indent=1)
print('ASSEMBLED', json.dumps(rep))
