"""Stop clothes tearing into spikes where the body folds: python smooth_garment_weights.py <in.glb> <out.glb> [--jump 0.6] [--rings 4] [--passes 20]

A garment vertex moves with the skin it lies on. Under an arm, the underside of a sleeve lies on the arm and the panel
beside it lies on the ribs, so two vertices a few millimetres apart on the cloth follow different bones. Lift the arm
and they part: the cloth between them is pulled out into a spike.

Skin does not do this because its weights change gradually across the fold. This gives the cloth the same: wherever two
neighbouring vertices of a garment differ by more than --jump (0 to 1, the share of their weight that is on different
bones), the weights of that vertex and of those up to --rings edges away are averaged with their neighbours', --passes
times. Neighbours are vertices joined by an edge, and vertices at the same place (a garment is cut along its seams, and
the two sides of a seam must still move as one). The rest of the garment keeps its weights exactly.

Only the bone numbers and weights of garment meshes change (those named "Clothes_..."). Hair, and anything that follows
one bone alone, is left as it is.
"""
import sys, numpy as np, pygltflib
from scipy import sparse
a = sys.argv[1:]; src, dst = a[:2]
opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
JUMP, RINGS, PASSES = opt('--jump', 0.6), int(opt('--rings', 4)), int(opt('--passes', 20))
g = pygltflib.GLTF2().load(src); blob = bytearray(g.binary_blob())
TYPES = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}

def where(acc_i):
    acc = g.accessors[acc_i]; n = {'VEC3': 3, 'SCALAR': 1, 'VEC2': 2, 'VEC4': 4}[acc.type]; bv = g.bufferViews[acc.bufferView]; dt = TYPES[acc.componentType]
    assert not bv.byteStride or bv.byteStride == n * np.dtype(dt).itemsize, 'interleaved data is not handled'
    return acc, n, dt, (bv.byteOffset or 0) + (acc.byteOffset or 0)
def view(acc_i):
    acc, n, dt, o = where(acc_i); return np.frombuffer(blob, dt, acc.count * n, o).reshape(acc.count, n)
def store(acc_i, arr):
    acc, n, dt, o = where(acc_i); b = np.ascontiguousarray(arr, dt).tobytes(); blob[o:o + len(b)] = b

nb = max(len(s.joints) for s in g.skins); done = 0
for node in g.nodes:
    if node.mesh is None or not (node.name or '').startswith('Clothes_') or 'hair' in node.name.lower(): continue
    for p in g.meshes[node.mesh].primitives:
        if p.attributes.JOINTS_0 is None or p.attributes.WEIGHTS_0 is None: continue
        P = view(p.attributes.POSITION).astype(np.float64); J = view(p.attributes.JOINTS_0).astype(np.int64); acc_w = g.accessors[p.attributes.WEIGHTS_0]
        assert acc_w.componentType == 5126, 'weights that are not floats are not handled'
        Wt = view(p.attributes.WEIGHTS_0).astype(np.float64); tri = view(p.indices).astype(np.int64).reshape(-1, 3); n = len(P)
        W = np.zeros((n, nb)); np.add.at(W, (np.repeat(np.arange(n), 4), J.ravel()), Wt.ravel()); W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        if (W.max(0) > 0.999 * 1).sum() == 1 and W.max(1).min() > 0.999: continue                 # all on one bone: a hat, not cloth
        # Vertices at one place are one point of the cloth.
        _, one, inv = np.unique(np.round(P / 1e-4).astype(np.int64), axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); u = len(one)
        Wu = np.zeros((u, nb)); np.add.at(Wu, inv, W); Wu /= np.maximum(Wu.sum(1, keepdims=True), 1e-9)
        e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]); e = inv[e]; e = e[e[:, 0] != e[:, 1]]; e = np.unique(np.sort(e, 1), axis=0)
        A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (u, u)).tocsr(); A = ((A + A.T) > 0).astype(np.float64)
        jump = 0.5 * np.abs(Wu[e[:, 0]] - Wu[e[:, 1]]).sum(1); torn = e[jump > JUMP]
        if not len(torn): print('SMOOTH %s: no torn places' % node.name); continue
        mask = np.zeros(u, bool); mask[torn.ravel()] = True
        for _ in range(RINGS): mask |= (A @ mask.astype(np.float64)) > 0
        deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]; before = Wu.copy()
        for _ in range(PASSES):
            mean = (A @ Wu) / deg; Wu[mask] = 0.5 * Wu[mask] + 0.5 * mean[mask]
        after = 0.5 * np.abs(Wu[e[:, 0]] - Wu[e[:, 1]]).sum(1)
        # Back to four bones a vertex, as the file holds them.
        Wn = Wu[inv]; top = np.argsort(-Wn, 1)[:, :4]; val = np.take_along_axis(Wn, top, 1); val[val < 1e-4] = 0; val /= np.maximum(val.sum(1, keepdims=True), 1e-9); top[val == 0] = 0
        changed = mask[inv]; Jn = J.copy(); Wn4 = Wt.copy(); Jn[changed] = top[changed]; Wn4[changed] = val[changed]
        store(p.attributes.JOINTS_0, Jn); store(p.attributes.WEIGHTS_0, Wn4); done += 1
        print('SMOOTH %s: %d torn edges (largest jump %.2f, now %.2f) | %d of %d points smoothed' % (node.name, len(torn), jump.max(), after.max(), int(mask.sum()), u))
g.set_binary_blob(bytes(blob)); g.save(dst)
print('SMOOTH wrote %s (%d meshes changed)' % (dst, done))
