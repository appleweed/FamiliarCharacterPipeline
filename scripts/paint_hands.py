"""Paint the hands of a finished character, where its skin picture is one flat colour there:
python paint_hands.py <in.glb> <out.glb> [--nail r,g,b] [--flush 1.0] [--preview hands.png]

A body made from a base mesh arrives with a head that has a painted face and a body that is one colour. Mostly that is
hidden by clothes, but the hands are not, and held up beside the face a hand of one colour looks like a glove.

Nothing is copied from a photograph or another model. Everything is worked out from the hand itself, read from the file:
where the finger joints are (from the skeleton), which way each finger points, which side is the back of the hand and
which the palm, and where the surface folds inward. (--nail gives the nails a colour of their own, 0 to 1 each, for varnish.) From those the picture is painted, in the part of the skin picture
the hands use:

  nails     on the back of each fingertip: a paler, pinker plate with a light free edge, a half moon at its root and a
            faint line of shadow round it
  knuckles  redder over each joint on the back of the fingers, with fine creases across
  palm      pinker than the back of the hand, most at the fingertips and the heel
  folds     a little darker and redder where the surface turns inward: between the fingers, in the creases of the palm
  mottling  slight, slow changes of colour, as skin has

The colours are taken from the skin's own colour at the wrist, so the hand meets the arm with no line. --flush makes the
pinks stronger (above 1) or fainter. The skeleton must name its bones as Mixamo does (LeftHand, LeftHandIndex1 ...).
"""
import sys, json, struct, io, numpy as np
from PIL import Image
a = sys.argv[1:]; src, dst = a[:2]
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
NAIL = [float(x) for x in opt('--nail', '').split(',')] if '--nail' in a else None; FLUSH = float(opt('--flush', 1.0)); preview = opt('--preview', None)

d = open(src, 'rb').read(); n = struct.unpack_from('<I', d, 12)[0]; g = json.loads(d[20:20 + n]); o = 20 + n; blob = d[o + 8:o + 8 + struct.unpack_from('<I', d, o)[0]]
def acc(i):
    ac = g['accessors'][i]; bv = g['bufferViews'][ac['bufferView']]; k = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[ac['type']]
    dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[ac['componentType']]
    return np.frombuffer(blob, dt, ac['count'] * k, bv.get('byteOffset', 0) + ac.get('byteOffset', 0)).reshape(ac['count'], k).astype(np.float64 if dt == np.float32 else np.int64)

# ---- The skeleton at rest: where every joint is.
def local(nd):
    if 'matrix' in nd: return np.array(nd['matrix'], float).reshape(4, 4).T
    m = np.eye(4); x, y, z, w = nd.get('rotation', [0, 0, 0, 1])
    m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(nd.get('scale', [1, 1, 1]))
    m[:3, 3] = nd.get('translation', [0, 0, 0]); return m
parent = {c: i for i, nd in enumerate(g['nodes']) for c in nd.get('children', [])}
world = {}
def W(i):
    if i not in world: world[i] = (W(parent[i]) if i in parent else np.eye(4)) @ local(g['nodes'][i])
    return world[i]
skin = g['skins'][0]; names = [g['nodes'][j].get('name', '') for j in skin['joints']]; at = {nm: W(j)[:3, 3] for nm, j in zip(names, skin['joints'])}
jn = lambda nm: names.index(nm)

# ---- The skin: the part of the body that follows the hand and its fingers.
bodyn = next(nd for nd in g['nodes'] if 'mesh' in nd and any('targets' in p for p in g['meshes'][nd['mesh']]['primitives']))
prim = max(g['meshes'][bodyn['mesh']]['primitives'], key=lambda p: g['accessors'][p['attributes']['POSITION']]['count'])
P = acc(prim['attributes']['POSITION']); N = acc(prim['attributes']['NORMAL']); UV = acc(prim['attributes']['TEXCOORD_0']); J = acc(prim['attributes']['JOINTS_0']).astype(int); Wt = acc(prim['attributes']['WEIGHTS_0']); F = acc(prim['indices']).reshape(-1, 3).astype(int)
Wt = Wt / np.maximum(Wt.sum(1, keepdims=True), 1e-9)
mat = g['materials'][prim['material']]; tex = g['textures'][mat['pbrMetallicRoughness']['baseColorTexture']['index']]; image = g['images'][tex['source']]; ibv = g['bufferViews'][image['bufferView']]
img = np.asarray(Image.open(io.BytesIO(blob[ibv.get('byteOffset', 0):ibv.get('byteOffset', 0) + ibv['byteLength']])).convert('RGB')).astype(np.float64) / 255; TH, TW = img.shape[:2]
def weight_of(js):
    w = np.zeros(len(P))
    for c in range(4): w += np.where(np.isin(J[:, c], js), Wt[:, c], 0)
    return w
smooth = lambda t: (lambda u: u * u * (3 - 2 * u))(np.clip(t, 0, 1))
unit = lambda v: v / max(np.linalg.norm(v), 1e-9)

# Where the surface turns inward: each point against the middle of its neighbours, along its own normal.
nb_sum = np.zeros_like(P); nb_n = np.zeros(len(P))
for x, y in ((0, 1), (1, 2), (2, 0)):
    np.add.at(nb_sum, F[:, x], P[F[:, y]]); np.add.at(nb_n, F[:, x], 1); np.add.at(nb_sum, F[:, y], P[F[:, x]]); np.add.at(nb_n, F[:, y], 1)
fold = np.einsum('ij,ij->i', nb_sum / np.maximum(nb_n, 1)[:, None] - P, N)        # positive in a hollow
for _ in range(2):
    s = np.zeros(len(P)); np.add.at(s, F[:, 0], fold[F[:, 1]] + fold[F[:, 2]]); np.add.at(s, F[:, 1], fold[F[:, 0]] + fold[F[:, 2]]); np.add.at(s, F[:, 2], fold[F[:, 0]] + fold[F[:, 1]])
    fold = 0.5 * fold + 0.5 * s / np.maximum(2 * nb_n, 1)

# ---- For each point of each hand: how much of each thing it is.
FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
A = {k: np.zeros(len(P)) for k in ('hand', 'back', 'knuckle', 'along', 'tip', 'nail_s', 'nail_x', 'nail_on', 'pad', 'heel', 'past')}
for side in ('Left', 'Right'):
    if side + 'Hand' not in at: continue
    wrist = at[side + 'Hand']; js = [jn(side + 'Hand')] + [jn(nm) for nm in names if nm.startswith(side + 'Hand') and nm != side + 'Hand']
    wh = weight_of(js); on = wh > 0.02; A['hand'] = np.maximum(A['hand'], wh)
    # The back of the hand faces up when the arms are out; which way is up for this hand is read from its own surface.
    ax = unit(at[side + 'HandMiddle1'] - wrist); across = at[side + 'HandIndex1'] - at[side + 'HandPinky1']; back = unit(np.cross(ax, across))
    palmv = (weight_of([jn(side + 'Hand')]) > 0.6)
    if (N[palmv] @ back * (N[palmv][:, 1] > 0.5)).sum() < 0: back = -back
    A['back'][on] = (N[on] @ back)
    # How far past the wrist toward the fingers, in metres: the paint comes in gradually over the first few centimetres.
    A['past'][on] = np.maximum(A['past'][on], (P[on] - wrist) @ ax)
    A['heel'][on] = np.maximum(A['heel'][on], smooth(1 - np.linalg.norm(P[on] - wrist, axis=1) / (0.55 * np.linalg.norm(at[side + 'HandMiddle1'] - wrist))) * weight_of([jn(side + 'Hand')])[on])
    for f in FINGERS:
        j = [at.get(side + 'Hand' + f + str(k)) for k in (1, 2, 3)]
        if any(x is None for x in j): continue
        w3 = weight_of([jn(side + 'Hand' + f + '3')] + ([jn(side + 'Hand' + f + '4')] if side + 'Hand' + f + '4' in names else [])); far = w3 > 0.5
        if far.sum() < 8: continue
        way = unit(j[2] - j[1]); reach = ((P[far] - j[2]) @ way).max(); tip = j[2] + way * reach
        # A thumb is turned on its side: its own back is read from where its tip's surface faces, away from the palm.
        fb = back if f != 'Thumb' else unit((lambda v: v - way * (v @ way))(N[far][np.argsort((N[far] @ back))[-max(4, far.sum() // 6):]].mean(0)))
        sidev = unit(np.cross(fb, way)); half = np.abs((P[far] - j[2]) @ sidev).max()
        wf = weight_of([jn(side + 'Hand' + f + str(k)) for k in (1, 2, 3)]) + w3 * 0; wf = np.maximum(wf, w3)
        onf = wf > 0.3
        s = ((P - j[2]) @ way) / reach; x = ((P - j[2]) @ sidev) / half; bk = N @ fb
        m = onf & (w3 > 0.3)
        A['nail_s'][m] = s[m]; A['nail_x'][m] = x[m]; A['nail_on'][m] = smooth((bk[m] - 0.25) / 0.3) * smooth((w3[m] - 0.3) / 0.3)
        A['tip'][onf] = np.maximum(A['tip'][onf], smooth((s[onf] - 0.1) / 0.9))
        A['pad'][onf] = np.maximum(A['pad'][onf], smooth((s[onf] - 0.15) / 0.6) * smooth((-bk[onf] + 0.1) / 0.6))
        if f == 'Thumb': A['back'][onf] = bk[onf]
        # Over each joint, on the back: redder, and creased across.
        for k, jp in enumerate(j):
            if f == 'Thumb' and k == 0: continue                                    # that joint is inside the hand, by the wrist
            wayk = unit((j[k + 1] if k < 2 else tip) - jp); along = (P - jp) @ wayk; near = onf & (np.abs(along) < 0.02)
            width = 0.009 if k else 0.013
            kn = np.exp(-(along[near] / width) ** 2) * smooth((bk[near] - 0.05) / 0.5) * (1.0 if k < 2 else 0.6)
            better = kn > A['knuckle'][near]; idx = np.where(near)[0][better]; A['knuckle'][idx] = kn[better]; A['along'][idx] = along[near][better]

# ---- Paint, point by point of the picture: each triangle of the hands is filled in the picture where its corners map.
handf = F[(A['hand'][F] > 0.02).any(1)]
if not len(handf): sys.exit('no hands found: the skeleton has no LeftHand / RightHand, or nothing follows them')
keys = list(A); V = np.stack([A[k] for k in keys] + [fold, P[:, 0], P[:, 1], P[:, 2]], 1); px = UV * [TW, TH]
field = np.zeros((TH, TW, V.shape[1])); filled = np.zeros((TH, TW), bool)
for tri in handf:
    p = px[tri]; x0, y0 = np.floor(p.min(0)).astype(int) - 1; x1, y1 = np.ceil(p.max(0)).astype(int) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, TW - 1), min(y1, TH - 1)
    if x1 < x0 or y1 < y0: continue
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5); e1, e2 = p[1] - p[0], p[2] - p[0]; den = e1[0] * e2[1] - e1[1] * e2[0]
    if abs(den) < 1e-12: continue
    b1 = ((xs - p[0, 0]) * e2[1] - (ys - p[0, 1]) * e2[0]) / den; b2 = (e1[0] * (ys - p[0, 1]) - e1[1] * (xs - p[0, 0])) / den; b0 = 1 - b1 - b2
    eps = 0.75 / max(1.0, abs(den) ** 0.5)                                      # a little past the edges, so no gap is left between triangles
    inside = (b0 >= -eps) & (b1 >= -eps) & (b2 >= -eps)
    if not inside.any(): continue
    bc = np.stack([b0, b1, b2], -1)[inside]; bc = np.clip(bc, 0, 1); bc /= bc.sum(1, keepdims=True)
    yy = (ys[inside] - 0.5).astype(int); xx = (xs[inside] - 0.5).astype(int); field[yy, xx] = bc @ V[tri]; filled[yy, xx] = True
Fd = {k: field[..., i] for i, k in enumerate(keys)}; fd = field[..., len(keys)]; X, Y, Z = (field[..., len(keys) + i] for i in (1, 2, 3))

base = np.median(img[filled], axis=0)                                           # the skin's own colour, as it is there now
flush = lambda amt: np.clip(base * (1 + np.array([0.07, -0.13, -0.11]) * amt * FLUSH), 0, 1)
out = np.broadcast_to(base, img.shape).copy()
mix = lambda col, m: out + (np.asarray(col) - out) * np.clip(m, 0, 1)[..., None]
def wobble(scale, seed):
    """A slow wander through space: the same on both sides of a seam in the picture, because it is read from where the skin is."""
    r = np.random.default_rng(seed); t = 0
    for _ in range(4):
        k = r.normal(size=3) * scale; t = t + np.sin(X * k[0] + Y * k[1] + Z * k[2] + r.uniform(0, 6.3))
    return t / 4
back = smooth((Fd['back'] + 0.15) / 0.6); palm = 1 - back
out = mix(base * [1.0, 0.985, 0.975], 0.6 * back)                               # the back of the hand: a touch paler and cooler
out = mix(flush(1.25), palm * (0.5 + 0.35 * Fd['pad'] + 0.3 * Fd['heel']))      # the palm: pink, most at the fingertips and the heel
out = mix(flush(1.3), 0.4 * Fd['tip'] * back)                                  # fingertips flush on the back too
creases = 0.5 + 0.5 * np.cos(Fd['along'] * 2 * np.pi / 0.0017 + 2.5 * wobble(700, 3))
out = mix(flush(1.7) * 0.96, Fd['knuckle'] * (0.5 + 0.15 * wobble(300, 4)))
out = out * (1 - 0.03 * (Fd['knuckle'] ** 1.5 * smooth((creases - 0.55) / 0.3)))[..., None]
hollow = smooth(fd / 0.0012)
out = mix(flush(1.6) * 0.86, 0.5 * hollow)                                      # folds
out = out * (1 + 0.03 * wobble(260, 1))[..., None] * (1 + np.array([0.035, -0.02, -0.02]) * wobble(140, 2)[..., None])
# Nails: a plate on the back of the last joint. Rounded at its root, widest in the middle, ending just short of the tip.
s, x = Fd['nail_s'], Fd['nail_x']; ROOT, END = 0.4, 0.9
wide = 0.64 * np.sqrt(np.clip((s - ROOT) / 0.2, 0, 1)) * (1 - 0.1 * smooth((s - 0.75) / 0.25))
edge = np.minimum(wide - np.abs(x), np.minimum((s - ROOT) * 2.2, (END - s) * 3.0))       # how far inside the plate, 0 at its rim
plate = smooth(edge / 0.06) * Fd['nail_on']
rim = np.exp(-(edge / 0.07) ** 2) * Fd['nail_on'] * smooth((s - ROOT + 0.1) / 0.1)
out = out * (1 - 0.13 * rim * (1 - plate))[..., None]                           # the shadow where skin meets nail
# A nail is the skin under it seen through a clear plate: the same colour, pinker and a little lighter.
nail = np.broadcast_to(np.array(NAIL) if NAIL else np.clip(flush(1.5) * 1.1, 0, 1), out.shape) * (1 + 0.02 * np.cos(x * 9))[..., None]
moon = smooth((0.2 - np.hypot((s - ROOT) / 0.9, x * 0.55)) / 0.08)
nail = nail + (np.array([0.95, 0.9, 0.88]) - nail) * (0.4 * moon)[..., None]
free = smooth((s - 0.83) / 0.04)
nail = nail + (np.array([0.93, 0.9, 0.86]) - nail) * (0.7 * free)[..., None]
out = out + (nail - out) * plate[..., None]
# Into the arm with no line: the paint fades out where the forearm takes over.
keep = smooth((Fd['hand'] - 0.15) / 0.7) * smooth((Fd['past'] + 0.005) / 0.045)
res = img.copy(); res[filled] = (base + (out - base) * keep[..., None])[filled]
# The colour is carried a little past the edge of each piece, so the flat colour beside it never shows at a seam.
grown = filled.copy()
for _ in range(12):
    todo = ~grown; acc_c = np.zeros_like(res); cnt = np.zeros((TH, TW))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        sh = np.roll(grown, (dy, dx), (0, 1)); acc_c += np.roll(res, (dy, dx), (0, 1)) * sh[..., None]; cnt += sh
    new = todo & (cnt > 0); res[new] = acc_c[new] / cnt[new][:, None]; grown |= new

res8 = Image.fromarray((np.clip(res, 0, 1) * 255 + 0.5).astype(np.uint8)); buf = io.BytesIO()
if image.get('mimeType') == 'image/jpeg': res8.save(buf, 'JPEG', quality=94)
else: res8.save(buf, 'PNG', optimize=True)
if preview:
    ys, xs = np.where(filled); res8.crop((xs.min() - 8, ys.min() - 8, xs.max() + 8, ys.max() + 8)).save(preview)
# ---- Back into the file, in place of the picture that was there.
new = bytearray(); which = image['bufferView']
for i, bv in enumerate(g['bufferViews']):
    piece = buf.getvalue() if i == which else blob[bv.get('byteOffset', 0):bv.get('byteOffset', 0) + bv['byteLength']]
    bv['byteOffset'] = len(new); bv['byteLength'] = len(piece); new += piece + b'\0' * (-len(piece) % 4)
g['buffers'] = [{'byteLength': len(new)}]; js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
with open(dst, 'wb') as f:
    f.write(b'glTF' + struct.pack('<II', 2, 12 + 8 + len(js) + 8 + len(new)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(new), b'BIN\0') + bytes(new))
print('HANDS painted %d triangles over %d points of the picture; skin colour there %s; nails on %d points' % (len(handf), filled.sum(), np.round(base * 255).astype(int), (plate > 0.5).sum()))
