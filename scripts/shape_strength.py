"""Print how far each face shape moves a character's skin, relative to the head's size: python shape_strength.py <a.glb> [b.glb]"""
import sys, numpy as np, pygltflib
def read(path):
    g = pygltflib.GLTF2().load(path); blob = g.binary_blob()
    CT = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    def view(bvi, off, count, n, ct):
        bv = g.bufferViews[bvi]; st = bv.byteStride or np.dtype(CT[ct]).itemsize * n; base = (bv.byteOffset or 0) + (off or 0)
        raw = np.frombuffer(blob, np.uint8, st * (count - 1) + np.dtype(CT[ct]).itemsize * n, base)
        return np.stack([np.frombuffer(raw[i * st:i * st + np.dtype(CT[ct]).itemsize * n].tobytes(), CT[ct]) for i in range(count)]) if st != np.dtype(CT[ct]).itemsize * n else np.frombuffer(raw.tobytes(), CT[ct]).reshape(count, n)
    def acc(i):
        a = g.accessors[i]; n = {'VEC3': 3, 'SCALAR': 1}[a.type]
        d = view(a.bufferView, a.byteOffset, a.count, n, a.componentType).astype(np.float32).copy() if a.bufferView is not None else np.zeros((a.count, n), np.float32)
        if a.sparse:
            ii = view(a.sparse.indices.bufferView, a.sparse.indices.byteOffset, a.sparse.count, 1, a.sparse.indices.componentType).ravel()
            d[ii] = view(a.sparse.values.bufferView, a.sparse.values.byteOffset, a.sparse.count, n, 5126)
        return d
    out = {}; size = 0
    for m in g.meshes:
        names = (m.extras or {}).get('targetNames') or []
        for p in m.primitives:
            if not p.targets: continue
            P = acc(p.attributes.POSITION); size = max(size, float(np.ptp(P[:, 1])))
            for nm, t in zip(names, p.targets):
                d = np.linalg.norm(acc(t['POSITION']), axis=1); out[nm] = max(out.get(nm, 0), float(d.max()))
    return out, size
res = [read(p) for p in sys.argv[1:]]
for nm in sorted(res[0][0]):
    print('%-22s' % nm, '  '.join('%6.2f%%' % (100 * r[0].get(nm, float('nan')) / r[1]) for r in res))
print('face mesh height (m):', [round(r[1], 3) for r in res])
