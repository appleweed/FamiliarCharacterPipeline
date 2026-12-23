"""Seat a fitted hairstyle on the head the character really has: python reseat_hair.py <in.glb> <out.glb> [--forward 8] [--clear 0.005]

Hair is fitted to the body's own head, but a character is finished with another head on that body, whose skull is another
size and whose forehead is another height. So the hair can stand off the skull and start too far up the forehead.

This moves the hair in the finished file. The scalp cap (the mesh whose name ends in "_scalp") is slid forward over the
skull by --forward degrees about the line through the ears, the front most and the back not at all, which brings the
hairline down the forehead (about 2 mm for each degree), and is then laid on the skull. Beside the ears it is slid a
third as far, and the hair there is not drawn in to the skull, so it still lies over them. The cards of hair move as the cap beside them moves, so the style keeps its own volume.

Only positions (and the turn of the normals) of the hair meshes change. A file without a scalp cap is left as it is.
"""
import sys, io, numpy as np, pygltflib
from PIL import Image
from scipy.spatial import cKDTree
a = sys.argv[1:]; src, dst = a[:2]
opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
FORWARD, CLEAR = opt('--forward', 8.0), opt('--clear', 0.005)
g = pygltflib.GLTF2().load(src); blob = bytearray(g.binary_blob())

def view(acc_i):
    acc = g.accessors[acc_i]; n = {'VEC3': 3, 'SCALAR': 1, 'VEC2': 2, 'VEC4': 4}[acc.type]
    if acc.bufferView is None:                                                      # zeros, but for the few values a sparse accessor lists
        out = np.zeros((acc.count, n), np.float32); sp = acc.sparse
        if sp is not None and sp.count:
            ib = g.bufferViews[sp.indices.bufferView]; vb = g.bufferViews[sp.values.bufferView]; it = {5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[sp.indices.componentType]
            ix = np.frombuffer(blob, it, sp.count, (ib.byteOffset or 0) + (sp.indices.byteOffset or 0))
            out[ix] = np.frombuffer(blob, np.float32, sp.count * n, (vb.byteOffset or 0) + (sp.values.byteOffset or 0)).reshape(sp.count, n)
        return out
    bv = g.bufferViews[acc.bufferView]
    dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[acc.componentType]
    assert not bv.byteStride or bv.byteStride == n * np.dtype(dt).itemsize, 'interleaved data is not handled'
    return np.frombuffer(blob, dt, acc.count * n, (bv.byteOffset or 0) + (acc.byteOffset or 0)).reshape(acc.count, n) if n > 1 else np.frombuffer(blob, dt, acc.count, (bv.byteOffset or 0) + (acc.byteOffset or 0))
def store(acc_i, arr):
    acc = g.accessors[acc_i]; bv = g.bufferViews[acc.bufferView]; o = (bv.byteOffset or 0) + (acc.byteOffset or 0); b = np.ascontiguousarray(arr, np.float32).tobytes(); blob[o:o + len(b)] = b
    if acc.min is not None: acc.min = [float(x) for x in arr.min(0)]; acc.max = [float(x) for x in arr.max(0)]

nodes = [n for n in g.nodes if n.mesh is not None]
for n in nodes: assert not (n.translation or n.rotation or n.scale), 'a mesh node is moved: %s' % n.name
hair = [n for n in nodes if 'hair' in n.name.lower()]; cap = [n for n in hair if n.name.lower().endswith('_scalp')]
if not cap: print('RESEAT no scalp cap in this file: nothing changed'); g.save(dst); sys.exit(0)
skin = [n for n in nodes if any(p.targets for p in g.meshes[n.mesh].primitives)]

# ---- The skin as points (glTF: Y up, the face toward +Z), and the face's own landmarks from its shapes.
names = g.meshes[skin[0].mesh].extras.get('targetNames', []) if g.meshes[skin[0].mesh].extras else []
P, brow, jaw = [], [], []
for n in skin:
    m = g.meshes[n.mesh]; tn = (m.extras or {}).get('targetNames', names)
    for p in m.primitives:
        v = view(p.attributes.POSITION).astype(np.float64); ix = view(p.indices).astype(np.int64).reshape(-1, 3); t = v[ix]
        r = np.random.default_rng(0).dirichlet((1, 1, 1), (len(t), 6))                       # six points in every triangle
        P += [v, t.mean(1), np.einsum('tkc,tcd->tkd', r, t).reshape(-1, 3)]
        if p.targets and 'browInnerUp' in tn:
            d = np.linalg.norm(view(p.targets[tn.index('browInnerUp')]['POSITION']), axis=1); brow.append(np.c_[v, d])
            d = np.linalg.norm(view(p.targets[tn.index('jawOpen')]['POSITION']), axis=1); jaw.append(np.c_[v, d])
P = np.concatenate(P); brow = np.concatenate(brow); jaw = np.concatenate(jaw)
b = brow[brow[:, 3] > 0.9 * brow[:, 3].max()]; brow_y = b[:, 1].mean(); x0 = b[:, 0].mean()
chin_y = jaw[(jaw[:, 3] > 0.5 * jaw[:, 3].max())][:, 1].min()
ring = P[(abs(P[:, 1] - brow_y) < 0.01) & (abs(P[:, 0] - x0) < 0.02)]; c = np.array([x0, brow_y - 0.01, (ring[:, 2].min() + ring[:, 2].max()) / 2])
head = P[P[:, 1] > c[1] - 0.09] - c; hr = np.linalg.norm(head, axis=1); hd = head / hr[:, None]; tree = cKDTree(hd)
def radius(d):
    """How far the skull is from the centre in each direction: the nearest surface, so an ear does not count."""
    dist, ix = tree.query(d, 16, distance_upper_bound=0.05); r = np.where(np.isfinite(dist), hr[np.minimum(ix, len(hr) - 1)], np.inf).min(1)
    return r
def angle(q): f = np.degrees(np.arctan2(q[:, 1], q[:, 2])); return np.where(f < -90, f + 360, f)   # in the plane front to back: 0 forward, 90 up, 180 back
def turn(q, deg):
    t = np.radians(deg); co, si = np.cos(t), np.sin(t); return np.c_[q[:, 0], q[:, 1] * co - q[:, 2] * si, q[:, 2] * co + q[:, 1] * si]   # toward the front and down

# ---- Where the hairline is, and where it should be.
fan = np.radians(np.arange(0, 90, 0.25)); line = np.c_[np.zeros(len(fan)), np.sin(fan), np.cos(fan)]; lr = radius(line); ly = c[1] + lr * np.sin(fan)
def shown(p):
    """Which vertices of a cap are painted as hair: its picture is clear where the cap runs past the hairline."""
    n = g.accessors[p.attributes.POSITION].count; mat = g.materials[p.material] if p.material is not None else None
    tex = mat.pbrMetallicRoughness.baseColorTexture if mat and mat.pbrMetallicRoughness else None
    if tex is None or p.attributes.TEXCOORD_0 is None: return np.ones(n, bool)
    bv = g.bufferViews[g.images[g.textures[tex.index].source].bufferView]; im = Image.open(io.BytesIO(bytes(blob[bv.byteOffset or 0:(bv.byteOffset or 0) + bv.byteLength])))
    if 'A' not in im.getbands(): return np.ones(n, bool)
    al = np.asarray(im.getchannel('A')); uv = view(p.attributes.TEXCOORD_0) % 1.0
    return al[np.minimum((uv[:, 1] * al.shape[0]).astype(int), al.shape[0] - 1), np.minimum((uv[:, 0] * al.shape[1]).astype(int), al.shape[1] - 1)] > 100
cp = [(p, view(p.attributes.POSITION).astype(np.float64)) for n in cap for p in g.meshes[n.mesh].primitives]; C0 = np.concatenate([v for _, v in cp]) - c; vis = np.concatenate([shown(p) for p, _ in cp])
front = C0[(abs(C0[:, 0]) < 0.02) & (C0[:, 2] > 0) & vis]; now = float(angle(front).min()); now_y = c[1] + float((front[:, 1])[np.argmin(angle(front))]); want = now - FORWARD; want_y = float(np.interp(np.radians(want), fan, ly))
top0 = C0[(abs(C0[:, 0]) < 0.03) & (abs(C0[:, 2]) < 0.03)][:, 1].max(); skull_top = float(radius(np.array([[0, 1.0, 0]]))[0])
drop = top0 - (skull_top + CLEAR)                                                            # first, the whole style down onto this skull
BACK = 180.0; SIDE = opt("--side", 0.67)
def slide(q): return np.clip((BACK - angle(q)) / (BACK - now), 0, 1.15) * (now - want) * (1 - SIDE * (q[:, 0] / np.linalg.norm(q, axis=1)) ** 2)
def moved(q, on_skull):
    q = q - [0, drop, 0]; s = slide(q); q2 = turn(q, s)
    if on_skull:
        r = np.linalg.norm(q2, axis=1); d = q2 / r[:, None]; R = radius(d); u = np.clip((q2[:, 1] + 0.05) / 0.04, 0, 1) * np.isfinite(R)   # the skull above; left alone below, at the nape
        q2 = d * (r + u * (np.where(np.isfinite(R), R, r) + CLEAR - r))[:, None]
    return q2, s
C1, _ = moved(C0, True); slid = moved(C0, False)[0] - C0; laid = C1 - C0 - slid; ct = cKDTree(C0)
for p, v in cp: store(p.attributes.POSITION, moved(v - c, True)[0] + c)
far = 0.0
for n in hair:
    if n in cap: continue
    for p in g.meshes[n.mesh].primitives:
        v = view(p.attributes.POSITION).astype(np.float64) - c; dist, ix = ct.query(v, 6); w = 1.0 / (dist + 0.004) ** 2; w /= w.sum(1, keepdims=True)
        up = np.clip((v[:, 1] / np.linalg.norm(v, axis=1) - 0.1) / 0.4, 0, 1)                 # hair over the ears stays out where it was: the skull is far inside them
        d = (slid[ix] * w[:, :, None]).sum(1) + up[:, None] * (laid[ix] * w[:, :, None]).sum(1); store(p.attributes.POSITION, v + d + c); far = max(far, float(np.linalg.norm(d, axis=1).max()))
        if p.attributes.NORMAL is not None:
            s = slide(v); nn = turn(view(p.attributes.NORMAL).astype(np.float64), s); store(p.attributes.NORMAL, nn / np.linalg.norm(nn, axis=1, keepdims=True))
g.set_binary_blob(bytes(blob)); g.save(dst)
print('RESEAT brow %.3f chin %.3f | hairline was %.0f mm above the brow, now %.0f mm (%.1f deg forward) | style lowered %.1f mm | cap moved up to %.1f mm, hair up to %.1f mm'
      % (brow_y, chin_y, (now_y - brow_y) * 1000, (want_y - brow_y) * 1000, now - want, drop * 1000, np.linalg.norm(C1 - C0, axis=1).max() * 1000, far * 1000))
