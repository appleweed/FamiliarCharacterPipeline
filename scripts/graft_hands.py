"""Replace a generated body's hands with modelled ones that have separate fingers, finger bones and weights.

blender -b --factory-startup --python graft_hands.py -- <body_rig.blend> <joints.json> <out.blend> [--mpfb <mpfb data dir>] [--thumb-in 24] [--wrist-bend 0] [--cut <mm>] [--report out.json]

Generated bodies come with mitten hands: the fingers are one lump with grooves, so they cannot move. This takes the hands of
MakeHuman's base mesh (CC0), with its Mixamo-named finger bones and weights, from the MPFB extension for Blender (Blender:
Edit > Preferences > Get Extensions > "MPFB"; the script only reads its data files, it need not be enabled). Each hand is
sized to the body's own hand, set on the forearm at the wrist, and joined along one shared edge: the body is cut flat across
the wrist and the new hand's edge is put exactly on the cut, with the same normals and weights, as the neck is.

The hands are a mesh of their own, "Hands", coloured per vertex: the body's skin colour at the wrist, fading to the colour
the old hand had. Run after rig_body.py and before assemble_character.py, and give the latter this script's output.
"""
import bpy, bmesh, sys, os, json, glob
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
a = sys.argv[sys.argv.index('--') + 1:]; blend, jp, dst = a[:3]
rpath = a[a.index('--report') + 1] if '--report' in a else None
WRIST_BEND = float(a[a.index('--wrist-bend') + 1]) if '--wrist-bend' in a else 0.0      # 0: the hand in line with the forearm, as gestures expect; 1: at the angle the old hand hung
THUMB_IN = np.radians(float(a[a.index('--thumb-in') + 1]) if '--thumb-in' in a else 24.0)      # the donor's thumb stands well out; bring it in by this much
if '--mpfb' in a: MP = a[a.index('--mpfb') + 1]
else:
    found = glob.glob(os.path.join(bpy.utils.user_resource('EXTENSIONS'), '*', 'mpfb', 'data'))
    if not found: sys.exit('MPFB not found: install the MPFB extension in Blender, or pass --mpfb <its data folder>')
    MP = found[0]
SMOOTH = 10
CUT_ARG = float(a[a.index('--cut') + 1]) / 1000 if '--cut' in a else None      # mm above the wrist joint; left out, the slimmest place of the forearm decides
CUT, BLEND, SNAP = CUT_ARG or 0.05, 0.05, 0.01   # SNAP: over this length past the cut the new hand lies on the old hand's surface, so the skin runs on without a crease          # the cut is this far up the forearm from the wrist joint; the new hand takes the body's shape, colour and weights over this length
FINGERS = [f + str(i) for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky') for i in (1, 2, 3)]

# ---- MakeHuman's base mesh, its joint markers, and the Mixamo rig and weights that go with it.
MV, MF, groups, g = [], [], {}, None
for line in open(os.path.join(MP, '3dobjs', 'base.obj')):
    if line.startswith('v '): x, y, z = (float(t) for t in line.split()[1:4]); MV.append((0.1 * x, -0.1 * z, 0.1 * y))      # decimetres, Y up -> metres, Z up
    elif line.startswith('g '): g = line.split()[1]
    elif line.startswith('f '): groups.setdefault(g, []).append([int(t.split('/')[0]) - 1 for t in line.split()[1:]])
MV = np.array(MV); cube = {k[6:]: MV[np.unique(np.concatenate(v))].mean(0) for k, v in groups.items() if k.startswith('joint-')}
rigj = json.load(open(os.path.join(MP, 'rigs', 'standard', 'rig.mixamo.json')))['bones']
wj = json.load(open(os.path.join(MP, 'rigs', 'standard', 'weights.mixamo.json')))['weights']
def joint(bone, end):
    e = rigj['mixamorig:' + bone][end]
    return cube[e['cube_name'][6:]] if e['strategy'] == 'CUBE' else MV[e['vertex_indices']].mean(0)
body_faces = [f for f in groups['body']]

# ---- The body.
bpy.ops.wm.open_mainfile(filepath=blend); body = bpy.data.objects['Body']; rig = bpy.data.objects['Armature']
J = {k: np.array(v) for k, v in json.load(open(jp))['joints'].items()}
bvh0 = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())
assert all(len(p.vertices) == 3 for p in body.data.polygons), 'body must be triangles'
BV0 = np.array([v.co[:] for v in body.data.vertices]); BN0 = np.array([v.normal[:] for v in body.data.vertices])
PV = np.array([p.vertices[:] for p in body.data.polygons]); uvd = body.data.uv_layers.active.data; PUV = np.array([[uvd[li].uv[:] for li in p.loop_indices] for p in body.data.polygons])
bmat = body.data.materials[0]; btex = next(n for n in bmat.node_tree.nodes if n.type == 'TEX_IMAGE' and any(l.to_socket.name == 'Base Color' for l in n.outputs['Color'].links))
bp = np.array(btex.image.pixels[:]).reshape(btex.image.size[1], btex.image.size[0], 4)
def at_body(q):
    """Colour (as stored in the texture) and smooth normal of the uncut body at the point of its surface nearest q."""
    loc, _, fi, _ = bvh0.find_nearest(Vector(q)); i0, i1, i2 = PV[fi]; p0, p1, p2 = BV0[i0], BV0[i1], BV0[i2]
    v0, v1, v2 = p1 - p0, p2 - p0, np.array(loc) - p0; d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1; den = d00 * d11 - d01 * d01
    b1, b2 = ((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den) if abs(den) > 1e-18 else (0.0, 0.0); bc = np.clip([1 - b1 - b2, b1, b2], 0, 1); bc /= bc.sum()
    uv = bc @ PUV[fi] % 1; n = bc @ BN0[[i0, i1, i2]]
    return bp[int(uv[1] * (bp.shape[0] - 1)), int(uv[0] * (bp.shape[1] - 1)), :3], n / max(np.linalg.norm(n), 1e-9)
lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def ordered_loop(bm_, on_plane):
    """The longest closed run of open edges whose vertices lie on the cut, as vertices in order."""
    adj = {}
    for e in bm_.edges:
        if e.is_boundary and all(on_plane(v.co) for v in e.verts):
            x, y = e.verts; adj.setdefault(x, []).append(y); adj.setdefault(y, []).append(x)
    loops, seen = [], set()
    for start in adj:
        if start in seen: continue
        lp, seen_here = [start], {start}
        while True:
            nx = [v for v in adj[lp[-1]] if v not in seen_here]
            if not nx: break
            lp.append(nx[0]); seen_here.add(nx[0])
        seen |= seen_here; loops.append(lp)
    return max(loops, key=lambda lp: sum((lp[i].co - lp[i - 1].co).length for i in range(len(lp))))
def radial(L2, th):
    """How far out a closed flat line is from the origin in each direction th."""
    Lb = np.roll(L2, -1, 0); out = np.zeros(len(th)); cr = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    for n, t in enumerate(th):
        d = np.array([np.cos(t), np.sin(t)]); den = cr(Lb - L2, d[None]); den = np.where(np.abs(den) < 1e-15, 1e-15, den); f = -cr(L2, d[None]) / den
        X = L2 + f[:, None] * (Lb - L2); r = X @ d; ok = (f >= 0) & (f <= 1) & (r > 0); out[n] = r[ok].max() if ok.any() else np.linalg.norm(L2, axis=1).mean()
    return out

def auto_cut(side, sg):
    """Where to cut: a generated arm is slimmest a little above its hand, then swells into the hand. Cut above the slimmest
    place, where the forearm is still plain forearm, so none of the old hand's swell is left below the join."""
    Ob, Eb = J[side + 'Hand'], J[side + 'ForeArm']; ab = (Ob - Eb) / np.linalg.norm(Ob - Eb); rel_ = BV0 - Ob; al_ = rel_ @ ab; girth = []
    for lo in np.arange(0.03, 0.10, 0.005):
        m_ = (al_ < -lo) & (al_ >= -lo - 0.01) & (np.linalg.norm(rel_ - np.outer(al_, ab), axis=1) < 0.08) & (sg * BV0[:, 0] > 0)
        if m_.sum() > 8: q_ = rel_[m_] - np.outer(al_[m_], ab); girth.append((float(np.linalg.norm(q_ - q_.mean(0), axis=1).mean()), lo + 0.005))
    return float(np.clip(min(girth)[1] + 0.015, 0.04, 0.10)) if girth else 0.05
if CUT_ARG is None: CUT = max(auto_cut('Left', 1.0), auto_cut('Right', -1.0))        # the same on both arms

report = {'mpfb': MP, 'hands': {}}
HV, HF, HCOL, HW, HN, new_bones, CUTS = [], [], [], [], [], {}, []
for side, sg, ml in (('Left', 1.0, 'l'), ('Right', -1.0, 'r')):
    # Frames: along the forearm, toward the thumb, out of the palm. The same on both models, so one turn carries the hand across.
    def frame(wrist, elbow, thumb):
        ax = wrist - elbow; ax /= np.linalg.norm(ax); t = thumb - wrist; t -= (t @ ax) * ax; t /= np.linalg.norm(t); return ax, t, np.cross(ax, t)
    Om, Em = joint(side + 'Hand', 'head'), joint(side + 'ForeArm', 'head'); am, tm0, _ = frame(Om, Em, joint(side + 'HandThumb2', 'head'))
    # The flat of the donor hand is the line of its knuckles. Its thumb rests forward of the palm, so it would turn the hand about the forearm.
    am, tm, pm = frame(Om, Em, Om + joint(side + 'HandIndex1', 'head') - joint(side + 'HandPinky1', 'head')); twist = float(np.degrees(np.arctan2(tm0 @ pm, tm0 @ tm)))
    Ob, Eb = J[side + 'Hand'], J[side + 'ForeArm']; ab = (Ob - Eb) / np.linalg.norm(Ob - Eb)
    Cb = Ob - CUT * ab
    # The body's own hand: everything beyond the cut that hangs together with it.
    bm = bmesh.new(); bm.from_mesh(body.data); sd = lambda co: float((np.array(co) - Cb) @ ab)
    near = [v for v in bm.verts if (np.array(v.co) - Cb) @ (np.array(v.co) - Cb) < 0.09 ** 2]; ns = set(near)
    geom = near + [e for e in bm.edges if e.verts[0] in ns and e.verts[1] in ns] + [f for f in bm.faces if all(v in ns for v in f.verts)]
    bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7, plane_co=Vector(Cb), plane_no=Vector(ab))
    start = [v for v in bm.verts if sd(v.co) > 1e-5 and (np.array(v.co) - Cb) @ (np.array(v.co) - Cb) < 0.05 ** 2]; hand, todo = set(start), list(start)
    while todo:
        v = todo.pop()
        for e in v.link_edges:
            o = e.other_vert(v)
            if o not in hand and sd(o.co) > 1e-5: hand.add(o); todo.append(o)
    old = np.array([v.co[:] for v in hand]); rel = old - Ob
    # The old hand's own line (a hand hangs at an angle to its forearm), and its flat: the direction it is widest across.
    # Which way along that the thumb is cannot be read from a mitten; in a rest pose with the arms down or out it is the forward one.
    far = rel @ ab; hx = rel[far > np.percentile(far, 95)].mean(0); hx /= np.linalg.norm(hx); old_len = float((rel @ hx).max()); bend0 = float(np.degrees(np.arccos(np.clip(hx @ ab, -1, 1))))
    perp = rel - np.outer(rel @ hx, hx); ht = np.linalg.eigh(np.cov(perp.T))[1][:, -1]; ht -= (ht @ hx) * hx; ht /= np.linalg.norm(ht)
    if ht[1] > 0: ht = -ht
    hx = ab + WRIST_BEND * (hx - ab); hx /= np.linalg.norm(hx); ht -= (ht @ hx) * hx; ht /= np.linalg.norm(ht)
    hp = np.cross(hx, ht); tb = ht - (ht @ ab) * ab; tb /= np.linalg.norm(tb); pb = np.cross(ab, tb)
    old_col = np.median([at_body(q)[0] for q in old[::max(len(old) // 400, 1)]], axis=0)
    bmesh.ops.delete(bm, geom=list(hand), context='VERTS')
    lp = ordered_loop(bm, lambda co: abs(sd(co)) < 1e-5); BL = np.array([v.co[:] for v in lp], dtype=np.float64)
    flat = lambda P: np.stack([(P - Cb) @ tb, (P - Cb) @ pb], 1)

    # The new hand: MakeHuman's, from the same cut up its own forearm to the fingertips.
    names = [side + 'Hand'] + [side + 'Hand' + f for f in FINGERS]; wsum = np.zeros(len(MV)); W = {}
    for n in names + [side + 'ForeArm']:
        for i, x in wj['mixamorig:' + n]: W.setdefault(i, {})[n] = x
        if n != side + 'ForeArm':
            for i, x in wj['mixamorig:' + n]: wsum[i] += x
    mh_len = float(((MV[wsum > 0.5] - Om) @ am).max()); s = old_len / mh_len
    arm = np.zeros(len(MV), bool); arm[[i for i in W]] = True
    # A slender body has a slender wrist: the donor hand is narrowed (or widened a little) across and through, so that its
    # wrist is the size of the forearm where it is cut. Its length stays the old hand's.
    wr = MV[arm & (sg * MV[:, 0] > 0) & (np.abs((MV - Om) @ am) < 0.008)] - Om; cutw = np.ptp(flat(BL), axis=0)
    rt = float(np.clip(cutw[0] / (s * np.ptp(wr @ tm)), 0.7, 1.15)); rp = float(np.clip(cutw[1] / (s * np.ptp(wr @ pm)), 0.7, 1.15))
    Rm = np.stack([hx, ht, hp], 1) @ np.diag([1.0, rt, rp]) @ np.stack([am, tm, pm], 1).T; xf = lambda P: Ob + s * (P - Om) @ Rm.T
    hb = bmesh.new(); vmap = {}; lay = hb.verts.layers.int.new('src')
    for f in body_faces:
        if all(arm[i] for i in f) and all(sg * MV[i][0] > 0 for i in f):
            for i in f:
                if i not in vmap: vmap[i] = hb.verts.new(Vector(xf(MV[i]))); vmap[i][lay] = i + 1
            try: hb.faces.new([vmap[i] for i in f])
            except ValueError: pass
    bmesh.ops.triangulate(hb, faces=hb.faces[:])
    if np.linalg.det(Rm) < 0: bmesh.ops.reverse_faces(hb, faces=hb.faces[:])
    bmesh.ops.bisect_plane(hb, geom=hb.verts[:] + hb.edges[:] + hb.faces[:], dist=1e-7, plane_co=Vector(Cb), plane_no=Vector(ab), clear_inner=True)
    hl = ordered_loop(hb, lambda co: abs(sd(co)) < 1e-5); ring = set(hl)
    # Over the blend length the hand's cross-section becomes the body's: each vertex moves in or out from the forearm's line.
    # Each outline is measured round its own middle, so a hand set a little off the forearm's line still lands on the cut.
    th = np.linspace(-np.pi, np.pi, 361); H2 = flat(np.array([v.co[:] for v in hl])); cb2, ch2 = flat(BL).mean(0), H2.mean(0)
    # The donor's forearm seldom lies exactly on the body's. Pulling only its end across would leave a kink below the join,
    # so the whole hand, bones and all, is slid sideways until the two outlines share a middle.
    sh = (cb2 - ch2)[0] * tb + (cb2 - ch2)[1] * pb; xf0 = xf; xf = lambda P, xf0=xf0, sh=sh: xf0(P) + sh
    for v in hb.verts: v.co = v.co + Vector(sh)
    H2 = H2 + (cb2 - ch2); ch2 = cb2
    # From the cut down to the wrist the donor's arm narrows to its own wrist, which on another body's forearm reads as a
    # waist. So down to 1 cm above the wrist each slice is given the outline of the cut, and that eases off into the palm.
    RB = radial(flat(BL) - cb2, th); ratio = RB / radial(H2 - ch2, th)
    zone = [v for v in hb.verts if (np.array(v.co) - Cb) @ ab <= CUT + 0.025]; ZC = np.array([v.co[:] for v in zone]); ZD = (ZC - Cb) @ ab
    ZQ = flat(ZC) - cb2; ZR = np.maximum(np.linalg.norm(ZQ, axis=1), 1e-9); ZA = np.arctan2(ZQ[:, 1], ZQ[:, 0])
    for n_, v in enumerate(zone):
        da = np.abs((ZA - ZA[n_] + np.pi) % (2 * np.pi) - np.pi); near = (np.abs(ZD - ZD[n_]) < 0.006) & (da < 0.4)
        k = min(max((CUT + 0.025 - ZD[n_]) / 0.035, 0.0), 1.0); k = k * k * (3 - 2 * k)
        f_ = 1 + k * (np.interp(ZA[n_], th, RB) / ZR[near].mean() - 1); mv = ZQ[n_] * (f_ - 1)
        v.co = Vector(ZC[n_] + mv[0] * tb + mv[1] * pb)
    snap = lambda d: (lambda t: t * t * (3 - 2 * t))(1 - min(max(d / SNAP, 0), 1))
    for v in hb.verts:
        d = (np.array(v.co) - Cb) @ ab
        if d < SNAP: v.co = v.co.lerp(bvh0.find_nearest(v.co)[0], snap(d))
    # The donor's wrist bones stand out as knobs on a slim forearm: the skin from the cut to the base of the palm is evened out.
    for _ in range(SMOOTH):
        mv = {}
        for v in hb.verts:
            d = (np.array(v.co) - Cb) @ ab
            if v in ring or d > CUT + 0.035: continue
            k = min(1.0, (CUT + 0.035 - d) / 0.02) * 0.5; avg = sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges); mv[v] = v.co.lerp(avg, k)
        for v, co in mv.items(): v.co = co
    # The ring goes onto the body's cut itself, and the body's edge takes a vertex at each ring vertex's place.
    R2 = flat(np.array([v.co[:] for v in hl])) - cb2; B2 = flat(BL) - cb2; Bn = np.roll(B2, -1, 0); seg_len = np.linalg.norm(np.roll(BL, -1, 0) - BL, axis=1); seam, where = [], []
    cr = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    for q in R2:
        d = q / max(np.linalg.norm(q), 1e-12); den = cr(Bn - B2, d[None]); den = np.where(np.abs(den) < 1e-15, 1e-15, den); f = -cr(B2, d[None]) / den
        X = B2 + f[:, None] * (Bn - B2); ok = (f >= 0) & (f <= 1) & (X @ d > 0); k = np.where(ok)[0][np.linalg.norm(X[ok] - q, axis=1).argmin()] if ok.any() else int(np.linalg.norm(B2 - q, axis=1).argmin())
        fk = float(np.clip(f[k], 0, 1)); where.append((int(k), fk)); seam.append(BL[k] + fk * (np.roll(BL, -1, 0)[k] - BL[k]))
    seam = np.array(seam).astype(np.float32).astype(np.float64)
    for v, p in zip(hl, seam): v.co = Vector(p)
    by_seg = {}
    for j, (k, fk) in enumerate(where): by_seg.setdefault(k, []).append((fk, j))
    seam_v = [None] * len(seam)
    for k, lst in by_seg.items():
        cur, vb, f_cur = lp[k], lp[(k + 1) % len(lp)], 0.0
        for fk, j in sorted(lst):
            rel_ = min(max((fk - f_cur) / max(1 - f_cur, 1e-12), 1e-5), 1 - 1e-5)
            _, nv = bmesh.utils.edge_split(bm.edges.get((cur, vb)), cur, rel_); nv.co = Vector(seam[j]); seam_v[j] = nv; cur, f_cur = nv, fk
    bm.normal_update(); seq = []
    for k in range(len(lp)): seq += [('o', lp[k])] + [('r', j) for _, j in sorted(by_seg.get(k, []))]
    was = {f: f.normal.copy() for v in lp for f in v.link_faces}; tmap = {}; kept = 0
    def turned(v):
        for f in v.link_faces:
            f.normal_update()
            if f.calc_area() > 1e-11 and f in was and f.normal.dot(was[f]) < 0.1: return True
        return False
    for n_, (kind, v) in enumerate(seq):
        if kind != 'o': continue
        lo = next(seq[(n_ - k) % len(seq)][1] for k in range(1, len(seq)) if seq[(n_ - k) % len(seq)][0] == 'r')
        hi = next(seq[(n_ + k) % len(seq)][1] for k in range(1, len(seq)) if seq[(n_ + k) % len(seq)][0] == 'r')
        oldco = v.co.copy()
        for j in sorted((lo, hi), key=lambda j: (Vector(seam[j]) - oldco).length):
            v.co = Vector(seam[j])
            if not turned(v): tmap[v] = seam_v[j]; break
        else:
            A_, B_ = Vector(seam[lo]), Vector(seam[hi]); t_ = min(max((oldco - A_).dot(B_ - A_) / max((B_ - A_).length_squared, 1e-18), 0.05), 0.95); v.co = A_.lerp(B_, t_); kept += 1
    bmesh.ops.weld_verts(bm, targetmap=tmap); bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3]); bm.verts.index_update(); seam_bi = [v.index for v in seam_v]
    bm.to_mesh(body.data); bm.free(); body.data.update()
    # The rig's skinning lets the hand bone pull on the forearm's skin well above the wrist, so the wrist seems to bend
    # part-way up the arm. Above the wrist that pull goes to the forearm bone: all of it from 2 cm up.
    fore_g = body.vertex_groups[side + 'ForeArm']; hand_g = {g_.index for g_ in body.vertex_groups if g_.name.startswith(side + 'Hand')}; moved_n = 0
    for v in body.data.vertices:
        dw = (np.array(v.co) - Ob) @ ab
        if dw >= 0 or dw < -0.25 or sg * v.co[0] < 0: continue
        keep = min(max(1 + dw / 0.02, 0.0), 1.0); give = 0.0
        for g_ in v.groups:
            if g_.group in hand_g and g_.weight > 0: give += g_.weight * (1 - keep); g_.weight *= keep
        if give > 0: fore_g.add([v.index], give, 'ADD'); moved_n += 1
    gi = {g_.index: g_.name for g_ in body.vertex_groups}
    seam_w = [{gi[g_.group]: g_.weight for g_ in body.data.vertices[b].groups if g_.weight > 1e-4} for b in seam_bi]
    seam_cn = [at_body(p) for p in seam]; CUTS.append((Cb, ab))
    # Per vertex of the new hand: place, colour, weights, normal. Near the ring all three come from the body.
    tc = xf(joint(side + 'HandThumb1', 'head')); td = xf(joint(side + 'HandThumb3', 'tail')) - tc; kx = np.cross(td, hx); kx /= np.linalg.norm(kx)
    K = np.array([[0, -kx[2], kx[1]], [kx[2], 0, -kx[0]], [-kx[1], kx[0], 0]]); Rt = np.eye(3) + np.sin(THUMB_IN) * K + (1 - np.cos(THUMB_IN)) * K @ K
    thumb_in = lambda P: tc + (P - tc) @ Rt.T
    hb.normal_update(); hb.verts.index_update(); base = len(HV); ring_i = {v: n for n, v in enumerate(hl)}; ring_co = np.array([v.co[:] for v in hl])
    for v in hb.verts:
        co = np.array(v.co); d = (co - Cb) @ ab; k = 1 - min(max(d / BLEND, 0), 1); k = k * k * (3 - 2 * k); j = ring_i[v] if v in ring else int(np.linalg.norm(ring_co - co, axis=1).argmin())
        src = v[lay] - 1; own = dict(W.get(src, {})) if src >= 0 else {}; tot = sum(own.values()) or 1.0; own = {n: x / tot for n, x in own.items()}
        if v in ring or not own: k = 1.0
        mix = {n: (1 - k) * x for n, x in own.items()}
        for n, x in seam_w[j].items(): mix[n] = mix.get(n, 0.0) + k * x
        # The donor's skinning lets the hand bone pull on the forearm for some way above the wrist, which reads as the arm
        # bending short of the wrist. Above the wrist joint that pull is handed to the forearm bone, all of it from 1.5 cm up.
        dw = (co - Ob) @ ab
        if dw < 0:
            keep = min(max(1 + dw / 0.015, 0.0), 1.0); give = sum(x * (1 - keep) for n, x in mix.items() if 'Hand' in n)
            mix = {n: (x * keep if 'Hand' in n else x) for n, x in mix.items()}; mix[side + 'ForeArm'] = mix.get(side + 'ForeArm', 0.0) + give
        wt = sum(x for n, x in mix.items() if 'Thumb' in n); co = co + wt * (thumb_in(co) - co)
        HV.append(co); HW.append(mix); HCOL.append(lin(k * seam_cn[j][0] + (1 - k) * old_col)); HN.append((1.0, seam_cn[j][1]) if v in ring else (snap(d), at_body(co)[1]) if d < SNAP else None)
    HF += [[base + v.index for v in f.verts] for f in hb.faces]; hb.free()
    pose = lambda f, P: thumb_in(P) if f.startswith('Thumb') else P
    for f in FINGERS: new_bones[side + 'Hand' + f] = (pose(f, xf(joint(side + 'Hand' + f, 'head'))), pose(f, xf(joint(side + 'Hand' + f, 'tail'))), side + 'Hand' + (f[:-1] + str(int(f[-1]) - 1) if f[-1] != '1' else ''))
    report['hands'][side] = {'scale': round(float(s), 3), 'width_and_thickness_scale': [round(rt, 2), round(rp, 2)], 'old_hand_length_mm': round(old_len * 1000, 1), 'old_hand_vertices': len(old), 'cut_mm_above_wrist': round(CUT * 1000), 'hand_slid_sideways_mm': round(float(np.linalg.norm(sh)) * 1000, 1), 'cut_vertices': len(BL), 'ring_vertices': len(hl), 'forearm_vertices_freed_from_the_hand_bone': moved_n,
                             'wrist_width_new_over_old': round(float(1 / np.median(ratio)), 2), 'old_hand_to_forearm_degrees': round(bend0, 1), 'hand_to_forearm_degrees': round(float(np.degrees(np.arccos(np.clip(hx @ ab, -1, 1)))), 1), 'thumb_forward': round(float(-ht[1]), 2), 'donor_thumb_off_the_palm_degrees': round(twist, 1), 'body_cut_vertices_kept_on_the_edge': kept, 'old_hand_colour': np.round(old_col, 3).tolist()}
# The body's two new edges keep the normals the uncut body had there, the same ones the hands' rings take.
bn = np.array([v.normal[:] for v in body.data.vertices]); BVn = np.array([v.co[:] for v in body.data.vertices]); hit = 0
for Cb_, ab_ in CUTS:                 # every vertex left on a cut, the few that are not on a ring vertex included: an edge vertex's own normal leans over and shows as a fleck
    for i in np.where((np.abs((BVn - Cb_) @ ab_) < 2e-5) & (np.linalg.norm(BVn - Cb_, axis=1) < 0.08))[0]: bn[i] = at_body(BVn[i])[1]; hit += 1
body.data.normals_split_custom_set_from_vertices(bn.tolist()); report['body_edge_normals_set'] = hit

# ---- The Hands mesh, its colours, weights and normals.
me = bpy.data.meshes.new('Hands'); me.from_pydata([tuple(p) for p in HV], [], HF); me.update(); ob = bpy.data.objects.new('Hands', me); bpy.context.scene.collection.objects.link(ob)
for p in me.polygons: p.use_smooth = True
ca = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
for i, c in enumerate(HCOL): ca.data[i].color = (float(c[0]), float(c[1]), float(c[2]), 1.0)
m = bpy.data.materials.new('hands'); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); b.inputs['Roughness'].default_value = 0.6; b.inputs['Metallic'].default_value = 0.0
cn = m.node_tree.nodes.new('ShaderNodeVertexColor'); cn.layer_name = 'Col'; m.node_tree.links.new(cn.outputs['Color'], b.inputs['Base Color']); me.materials.append(m)
for n in sorted({n for mix in HW for n in mix}): ob.vertex_groups.new(name=n)
for i, mix in enumerate(HW):
    tot = sum(mix.values()) or 1.0
    for n, x in mix.items():
        if x / tot > 1e-4: ob.vertex_groups[n].add([i], x / tot, 'REPLACE')
own = np.array([v.normal[:] for v in me.vertices])
for i, n in enumerate(HN):
    if n is not None: own[i] = n[0] * n[1] + (1 - n[0]) * own[i]; own[i] /= max(np.linalg.norm(own[i]), 1e-9)
me.normals_split_custom_set_from_vertices(own.tolist())

# ---- Finger bones. The marker bone that only showed which way the hand points becomes the middle finger's first bone.
bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT'); eb = rig.data.edit_bones
for name, (head, tail, parent) in new_bones.items():
    bone = eb.get(name) or eb.new(name); bone.head = Vector(head); bone.tail = Vector(tail); bone.use_deform = True
for name, (head, tail, parent) in new_bones.items(): eb[name].parent = eb[parent]; eb[name].use_connect = False
for side in ('Left', 'Right'): eb[side + 'Hand'].tail = eb[side + 'HandMiddle1'].head
bpy.ops.object.mode_set(mode='OBJECT')
ob.parent = rig; md = ob.modifiers.new('Armature', 'ARMATURE'); md.object = rig
report['bones_added'] = len(new_bones); report['hand_vertices'] = len(HV)
if rpath: json.dump(report, open(rpath, 'w'), indent=1)
print('HANDS', json.dumps(report)); bpy.ops.wm.save_as_mainfile(filepath=dst); print('WROTE', dst)
