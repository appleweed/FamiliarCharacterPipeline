"""Zero the normal change a shape gives to vertices it does not move.

usage: fix_morph_normals.py <in.glb> <out.glb>

Blender writes a shape's normals as (the shape's own computed normals) minus (the base mesh's normals). Where the base has
custom normals (the neck join, which takes the body's normals), that difference is large on vertices the shape never moves,
so in the app any active shape (a blink is enough) bends the shading at the join and shows it as a line. A vertex that a
shape does not move, and whose neighbours it does not move, keeps its base normal.

If <in.glb>.hold_normals.json is there (assemble_character.py writes it), the vertices at the places it lists keep their
base normal in every shape too. They are the inner faces of the lips, which are given a normal that faces forward: with
their own they are lit as the inside of the mouth, and show as dark notches at the mouth's corners when it moves."""
import sys, os, json, numpy as np, pygltflib
src, dst = sys.argv[1:3]; g = pygltflib.GLTF2().load(src); blob = bytearray(g.binary_blob()); done = 0; seen = set()
CT = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}
HOLD = np.array(json.load(open(src + '.hold_normals.json')), np.float64).reshape(-1, 3) if os.path.exists(src + '.hold_normals.json') else np.zeros((0, 3)); held = 0
def off(bvi, extra): bv = g.bufferViews[bvi]; return (bv.byteOffset or 0) + (extra or 0)
def parts(i):
    """Where an accessor's values are: (dense offset or None, sparse vertex indices or None, sparse values offset, count)."""
    a = g.accessors[i]; d = off(a.bufferView, a.byteOffset) if a.bufferView is not None else None
    if a.sparse is None: return d, None, None, a.count
    sp = a.sparse; ii = np.frombuffer(bytes(blob), CT[sp.indices.componentType], sp.count, off(sp.indices.bufferView, sp.indices.byteOffset)).astype(np.int64)
    return d, ii, off(sp.values.bufferView, sp.values.byteOffset), a.count
def read(i):
    d, ii, vo, n = parts(i); out = np.zeros((n, 3), np.float32)
    if d is not None: out = np.frombuffer(bytes(blob[d:d + n * 12]), np.float32).reshape(-1, 3).copy()
    if ii is not None: out[ii] = np.frombuffer(bytes(blob[vo:vo + len(ii) * 12]), np.float32).reshape(-1, 3)
    return out
for m in g.meshes:
    for p in m.primitives:
        if not p.targets: continue
        ia = g.accessors[p.indices]; ib = g.bufferViews[ia.bufferView]; dt = {5123: np.uint16, 5125: np.uint32}[ia.componentType]
        idx = np.frombuffer(bytes(blob), dt, ia.count, (ib.byteOffset or 0) + (ia.byteOffset or 0)).astype(np.int64).reshape(-1, 3)
        hold = np.zeros(g.accessors[p.attributes.POSITION].count, bool)
        if len(HOLD):
            key = {tuple(k) for k in np.round(HOLD * 2e4).astype(np.int64).tolist()}; P = np.round(read(p.attributes.POSITION).astype(np.float64) * 2e4).astype(np.int64)
            hold = np.array([tuple(k) in key for k in P.tolist()]); held += int(hold.sum())
        for t in p.targets:
            if 'NORMAL' not in t or t['NORMAL'] in seen: continue
            seen.add(t['NORMAL']); moved = np.linalg.norm(read(t['POSITION']), axis=1) > 2e-5
            for _ in range(2):                                   # keep the change on a two-ring border round what moves
                tm = moved[idx].any(1); moved = moved.copy(); moved[idx[tm].ravel()] = True
            moved[hold] = False
            d, ii, vo, n = parts(t['NORMAL'])
            if d is not None:
                nn = np.frombuffer(bytes(blob[d:d + n * 12]), np.float32).reshape(-1, 3).copy(); done += int((np.abs(nn[~moved]).max(1) > 1e-4).sum()); nn[~moved] = 0; blob[d:d + n * 12] = nn.tobytes()
            if ii is not None:
                sv = np.frombuffer(bytes(blob[vo:vo + len(ii) * 12]), np.float32).reshape(-1, 3).copy(); k = ~moved[ii]; done += int((np.abs(sv[k]).max(1) > 1e-4).sum()) if k.any() else 0; sv[k] = 0; blob[vo:vo + len(ii) * 12] = sv.tobytes()
            nn = read(t['NORMAL']); a_ = g.accessors[t['NORMAL']]; a_.min = nn.min(0).tolist(); a_.max = nn.max(0).tolist()
# See-through hair is drawn cut out, not blended: blended strands are drawn in the wrong order from most angles.
for m in g.materials:
    if m.alphaMode == 'BLEND': m.alphaMode = 'MASK'; m.alphaCutoff = 0.35; m.doubleSided = True; print('cut-out material:', m.name)
g.set_binary_blob(bytes(blob)); g.save(dst); print('normals reset on still vertices:', done, ' vertices holding their base normal:', held)
