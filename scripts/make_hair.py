"""Grow a short hairstyle on a finished character, as hair cards a game can draw:
blender -b --factory-startup --python make_hair.py -- <character.glb> <hair.glb> [--preview <folder>] [--colour 0.86,0.86,0.87] [--skin 0.93,0.84,0.82]
                                                     [--length 0.0] [--fringe 0.014] [--cards 1100] [--seed 1] [--name hair] [--style sweep|bob] [--part 38] [--no-undercut]

Two styles. "sweep" (the default): a parting on the character's left (--part, degrees from the top of the head), the
hair combed from it across the top and down the right side to about the chin, off the face; the left side below the
parting is an undercut, cropped to stubble that fades from the hair's colour by the parting to the skin's (--skin) at
the hairline (--no-undercut grows it instead). "bob": hair falls from the crown down every
side, hangs from where the head is widest to about the chin and turns in a little at the ends, with a light fringe that
stops just above the brows.

Nothing is taken from another model. The head is measured from the character itself (where the brows and the chin are,
from its own face shapes; how far the skull is from the middle of the head in every direction), each lock of hair is a
path worked out over that skull, and each path becomes a strip of mesh (a "card") with a picture of strands on it, which
is painted here too. Under the cards lies a cap in the hair's colour, so no skin shows between them; its edge is the
hairline.

--length is metres below the chin the sides reach (negative is shorter). --fringe is metres above the brows the bob's fringe stops.
--cards is how many points are tried over the whole head: about four in ten grow a lock.

The result is two meshes, "<name>" and "<name>_scalp", with no skeleton: swap_hair.py puts them on the character in place
of the hair it has. With --preview, pictures of the character wearing them are written from six sides.
"""
import bpy, sys, math, os, random, numpy as np
from mathutils import Vector, kdtree
a = sys.argv[sys.argv.index('--') + 1:]; src, dst = a[:2]
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
COLOUR = [float(x) for x in opt('--colour', '0.86,0.86,0.87').split(',')]; SKIN = [float(x) for x in opt('--skin', '0.93,0.84,0.82').split(',')]; LENGTH = float(opt('--length', 0.0)); FRINGE = float(opt('--fringe', 0.014))
CARDS = int(opt('--cards', 1100)); STYLE = opt('--style', 'sweep'); PART = float(opt('--part', 38)); UNDERCUT = '--no-undercut' not in a; NAME = opt('--name', 'hair'); preview = opt('--preview', None); random.seed(int(opt('--seed', 1))); rng = np.random.default_rng(int(opt('--seed', 1)))

bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src); bpy.context.view_layer.update()
body = next(o for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and 'browInnerUp' in o.data.shape_keys.key_blocks)
old = [o for o in bpy.data.objects if o.type == 'MESH' and 'hair' in o.name.lower()]
for o in old: o.hide_render = True

# ---- The head, measured. Blender: +Z up, the face toward -Y, +X the character's left.
me = body.data; W = body.matrix_world; hg = body.vertex_groups['Head'].index
V = np.array([W @ v.co for v in me.vertices]); onhead = np.array([any(g.group == hg and g.weight > 0.5 for g in v.groups) for v in me.vertices])
def moved(key):
    k = me.shape_keys.key_blocks[key]; d = np.array([k.data[i].co - me.vertices[i].co for i in range(len(me.vertices))]); return np.linalg.norm(d, axis=1)
bm = moved('browInnerUp'); b = V[bm > 0.9 * bm.max()]; x0 = float(b[:, 0].mean()); brow_z = float(b[:, 2].mean())
jm = moved('jawOpen'); chin_z = float(V[jm > 0.5 * jm.max()][:, 2].min())
ring = V[onhead & (abs(V[:, 2] - brow_z) < 0.01) & (abs(V[:, 0] - x0) < 0.02)]
c = np.array([x0, (ring[:, 1].min() + ring[:, 1].max()) / 2, brow_z - 0.01])
centres = np.array([W @ p.center for p in me.polygons if all(onhead[i] for i in p.vertices)])
H = np.concatenate([V[onhead], centres]); H = H[H[:, 2] > c[2] - 0.10] - c; hr = np.linalg.norm(H, axis=1); hd = H / hr[:, None]
tree = kdtree.KDTree(len(hd))
for i, d in enumerate(hd): tree.insert(Vector(d), i)
tree.balance()
def skull(d):
    """How far the skull is from the middle of the head this way: the nearer of what lies that way, so an ear does not count."""
    r = sorted(hr[i] for _, i, _ in tree.find_n(Vector(d), 12)); return float(np.mean(r[:4]))
side = V[onhead & (V[:, 2] > c[2] - 0.05) & (V[:, 2] < c[2] + 0.02)]; ear_x = float(np.abs(side[:, 0] - x0).max())
print('HEAD centre %s  brow %.3f  chin %.3f  face height %.0f mm  ears at %.0f mm' % (np.round(c, 3), brow_z, chin_z, (brow_z - chin_z) * 1000, ear_x * 1000))

def way(az, e):
    az, e = math.radians(az), math.radians(e); return np.array([math.sin(az) * math.cos(e), -math.cos(az) * math.cos(e), math.sin(e)])
# The hairline: how far above level hair starts, going round from the front (0) past the ear (90) to the back (180), in degrees.
LINE = [(0, 26), (35, 30), (60, 22), (78, 2), (95, 12), (115, 8), (135, -15), (180, -28)]
def hairline(az): return float(np.interp(abs(az), [p[0] for p in LINE], [p[1] for p in LINE]))
smooth = lambda t: (lambda u: u * u * (3 - 2 * u))(min(1.0, max(0.0, t)))

# ---- The locks: each a path from its root on the scalp to its end.
def shaved(az, e):
    """The undercut of the swept style: the character's left side, from the parting down, as far back as behind the ear."""
    d = way(az, e); return STYLE == 'sweep' and UNDERCUT and -6 < az < 142 and math.degrees(math.asin(max(-1, min(1, d[0])))) > PART - 1
def hang(pts, az0, rho_gain=1.0):
    """From where the head is widest the hair hangs: straight down, a little full, turning in at the ends."""
    end = chin_z - LENGTH + (0.032 if abs(az0) > 120 else 0.008) + random.uniform(-0.014, 0.012); p0 = pts[-1]; ax = np.array([x0, c[1]])
    rho0 = float(np.linalg.norm(p0[:2] - ax)); ang = math.atan2(p0[1] - ax[1], p0[0] - ax[0])
    if abs(math.cos(ang)) > 0.5: rho0 = min(rho0 * 1.2, max(rho0, (ear_x + 0.004) / max(0.3, abs(math.cos(ang)))))      # beside the head: outside the ear
    n = max(2, int((p0[2] - end) / 0.012))
    for j in range(1, n + 1):
        t = j / n; rho = rho0 * rho_gain * (1 + 0.02 * math.sin(math.pi * t)) * (1 - 0.2 * t * t)
        pts.append(np.array([ax[0] + rho * math.cos(ang), ax[1] + rho * math.sin(ang), p0[2] + (end - p0[2]) * t]))
locks = []
for i in range(CARDS):
    z = 1 - 2 * (i + 0.5) / CARDS; e0 = math.degrees(math.asin(z)) + random.uniform(-2, 2); az0 = (math.degrees(i * math.pi * (3 - 5 ** 0.5)) + 180) % 360 - 180
    line = hairline(az0)
    if e0 < line + 1.5: continue
    if shaved(az0, e0): continue
    fringe = False
    if STYLE == 'sweep':
        # A parting on the character's left; everything on the other side of it is combed across the top and down the right
        # side. Each lock follows the skull the way "down, and across" points there: on top, where down has nowhere to go,
        # that is straight across; on the sides and the back it is down. Over the face it is pushed back, toward the ear.
        d = way(az0, e0); lat = math.degrees(math.asin(max(-1, min(1, d[0])))); across = -0.75 if lat < PART else 0.75
        layer = max((e0 - line) / max(1.0, 90 - line), (lat + 90) / (PART + 90) if lat < PART else 0) ** 1.0
        pts = []; k = 0; near = max(0.0, (lat + 40) / (PART + 40)) if lat < PART else 0.0
        while True:
            # Combed hair stands up from the parting before it lies down: the locks that start nearest it rise most.
            lift = 0.003 + (0.003 + 0.007 * layer) * smooth(k / 5) + (0.012 * near * math.sin(math.pi * min(1.0, k / 14)) if lat < PART else 0)
            p = c + d * (skull(d) + lift); pts.append(p); k += 1
            if p[2] < c[2] + 0.02 or k > 60: break
            az = math.degrees(math.atan2(d[0], -d[1])); e = math.degrees(math.asin(d[2]))
            u = np.array([across, 0.0, -1.0])
            if abs(az) < 72 and e < hairline(az) + 8: u = np.array([across * 2.0, 0.3, 0.25])                              # off the face: along the hairline to the temple
            u = u - d * float(u @ d); n_ = float(np.linalg.norm(u))
            if n_ < 1e-6: break
            d = d + 0.07 * u / n_; d /= np.linalg.norm(d)
        hang(pts, math.degrees(math.atan2(pts[-1][0] - x0, -(pts[-1][1] - c[1]))))
    else:
        layer = (e0 - line) / max(1.0, 90 - line); sgn = 1 if az0 >= 0 else -1
        fringe = abs(az0) < 32
        if fringe: az_t = az0 + 7                                             # swept a little to one side
        elif abs(az0) < 78: az_t = sgn * (80 + random.uniform(0, 10))         # off the face: back to fall in front of the ear
        else: az_t = az0
        stop = brow_z + FRINGE + random.uniform(-0.004, 0.008) if fringe else c[2] + 0.02
        pts = []; k = 0
        while True:
            e = e0 - 4 * k; az = az0 + (az_t - az0) * smooth(4 * k / 45); d = way(az, e)
            lift = 0.003 + (0.004 + 0.010 * layer + (0.003 if fringe else 0)) * smooth(k / 5)
            p = c + d * (skull(d) + lift); pts.append(p); k += 1
            if p[2] < stop or e < -55 or k > 40: break
        if not fringe:
            end = chin_z - LENGTH + (0.015 if abs(az0) > 120 else 0.0) + random.uniform(-0.008, 0.008); p0 = pts[-1]; ax = np.array([x0, c[1]])
            rho0 = float(np.linalg.norm(p0[:2] - ax)); ang = math.atan2(p0[1] - ax[1], p0[0] - ax[0])
            if abs(math.sin(ang)) > 0.5 and abs(math.cos(ang)) > 0.5 or abs(math.cos(ang)) > 0.86:      # beside the head: outside the ear
                rho0 = min(rho0 * 1.35, max(rho0, (ear_x + 0.008) / max(0.3, abs(math.cos(ang)))))
            n = max(2, int((p0[2] - end) / 0.012))
            for j in range(1, n + 1):
                t = j / n; rho = rho0 * (1 + 0.05 * math.sin(math.pi * t)) * (1 - 0.16 * t * t)
                pts.append(np.array([ax[0] + rho * math.cos(ang), ax[1] + rho * math.sin(ang), p0[2] + (end - p0[2]) * t]))
    P = np.array(pts)
    for _ in range(2): P[1:-1] = 0.5 * P[1:-1] + 0.25 * (P[:-2] + P[2:])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 0.02: continue
    m = max(4, min(12, int(s[-1] / 0.014))); u = np.linspace(0, s[-1], m + 1); P = np.stack([np.interp(u, s, P[:, q]) for q in range(3)], 1)
    locks.append((P, fringe, layer))
print('LOCKS %d (fringe %d)' % (len(locks), sum(1 for l in locks if l[1])))

# ---- Each lock as a card: a strip lying along the head, wide at the root and narrow at the end.
verts, faces, uvs = [], [], []
for P, fringe, layer in locks:
    n = len(P); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    out = P - np.array([x0, c[1], 0]) - np.array([0, 0, 1]) * np.minimum(P[:, 2], c[2])[:, None]; out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
    S = np.cross(T, out); S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-6)
    turn = math.radians(random.uniform(-14, 14)); S = S * math.cos(turn) + out * math.sin(turn)
    w0, w1 = (0.019, 0.008) if fringe else (0.027, 0.013); col = random.randrange(4); base = len(verts)
    for j in range(n):
        t = j / (n - 1); w = (w0 + (w1 - w0) * t ** 1.5) * random.uniform(0.92, 1.08)
        verts += [tuple(P[j] - S[j] * w / 2), tuple(P[j] + S[j] * w / 2)]; uvs += [(col / 6 + 0.005, t), ((col + 1) / 6 - 0.005, t)]
    for j in range(n - 1): faces.append((base + 2 * j, base + 2 * j + 1, base + 2 * j + 3, base + 2 * j + 2))
# ---- The cap under them: the scalp in the hair's colour, out to the hairline.
cv, cf, cuv, cells = [], [], [], []; AZ = 90; RINGS = 12
for r in range(RINGS + 1):
    t = r / RINGS
    for q in range(AZ + 1):
        az = -180 + 360 * q / AZ; e = 90 - t * (90 - hairline(az)); d = way(az, e); cv.append(tuple(c + d * (skull(d) + 0.002)))
        tri = abs(((az / 360 * 12) % 2) - 1); cuv.append((0.672 + 0.155 * tri, 0.3 + 0.68 * t ** 3)); cells.append((az, e))
NC = len(cv); cv += cv; cuv += [(u + 1 / 6, v) for u, v in cuv]                      # the same cap again, drawn as stubble
for r in range(RINGS):
    for q in range(AZ):
        i = r * (AZ + 1) + q; azm = (cells[i][0] + cells[i + 1][0]) / 2; em = (cells[i][1] + cells[i + AZ + 1][1]) / 2; o = NC if shaved(azm, em) else 0
        cf.append((o + i, o + i + 1, o + i + AZ + 2, o + i + AZ + 1))

# ---- The picture of strands: four different locks side by side, then the cap's (solid, and wispy only at its edge).
TW, TH = 768, 1024; px = np.zeros((TH, TW, 4), np.float32); vv = np.linspace(0, 1, TH)[:, None]
for col in range(6):
    x0p, x1p = col * TW // 6, (col + 1) * TW // 6; wpx = x1p - x0p; uu = np.linspace(0, 1, wpx)[None, :]
    strand = rng.uniform(0.0, 1.0, (1, wpx)); shade = np.repeat(strand, TH, 0)
    for _ in range(5): shade = 0.5 * shade + 0.25 * (np.roll(shade, 1, 1) + np.roll(shade, -1, 1))
    shade = np.clip(0.5 + (shade - 0.5) * 4.0, 0, 1); shade = 0.74 + 0.26 * shade + rng.uniform(-0.03, 0.03, (1, wpx))                      # dark strands among light ones
    shade = shade * (0.78 + 0.22 * np.clip(vv * 3, 0, 1))                                             # darker at the roots, where less light reaches
    reach = rng.uniform(0.72, 1.0, wpx)                                  # how far down each strand goes before it ends
    edge = np.minimum(uu, 1 - uu) * 2                                    # 0 at the sides of a lock, 1 in its middle
    whole = np.clip(edge * 4.0 - vv * 1.6, 0, 1)                         # a lock is whole near its root and breaks up toward its end and sides
    gaps = rng.uniform(0, 1, (1, wpx)) < (0.25 + 0.5 * vv)               # more strands missing toward the end
    if col < 4: alpha = np.where(vv < reach[None, :], 1.0, 0.0) * np.where(gaps & (whole < 0.5), 0.0, 1.0) * np.clip(edge * 6, 0, 1) * np.clip((1.02 - vv) * 30, 0, 1) * np.where(vv > rng.uniform(0, 0.05, wpx)[None, :], 1.0, 0.0)      # and it starts raggedly, strand by strand
    elif col == 4: alpha = np.where(vv < 0.9 + 0.1 * rng.uniform(0, 1, wpx)[None, :], 1.0, 0.0) * np.ones_like(vv); shade = shade * 0.94
    else:                                                                # stubble: skin showing through hair a few millimetres long
        # A fade: near the long hair it is the hair's own colour, and it thins toward the hairline until mostly skin shows.
        dots = rng.uniform(0, 1, (TH, wpx)); fade = np.clip((vv - 0.38) / 0.54, 0, 1); fade = fade * fade * (3 - 2 * fade)
        tint = (1 - fade)[:, :, None] * np.array(COLOUR, np.float32)[None, None, :] * 0.93 + fade[:, :, None] * np.array(SKIN, np.float32)[None, None, :] * 0.84
        tint = tint * (1 - 0.13 * np.sin(np.pi * np.clip((vv - 0.3) / 0.62, 0, 1)))[:, :, None]      # a shade of grey in between, where short hair lies over skin
        stub = tint * (0.93 + 0.14 * dots)[:, :, None] / np.array(COLOUR, np.float32)[None, None, :]; shade = 1.0; alpha = np.where(vv < 0.86 + 0.14 * rng.uniform(0, 1, wpx)[None, :], 1.0, 0.0) * np.ones_like(vv)
    px[:, x0p:x1p, :3] = np.array(COLOUR, np.float32)[None, None, :] * (stub if col == 5 else shade[:, :, None]); px[:, x0p:x1p, 3] = alpha
img = bpy.data.images.new(NAME + '_strands', TW, TH, alpha=True); img.pixels = px.ravel(); img.pack()

def build(name, vs, fs, uv):
    m = bpy.data.meshes.new(name); m.from_pydata(vs, [], fs); m.update(); layer = m.uv_layers.new(name='UVMap')
    for poly in m.polygons:
        poly.use_smooth = True
        for li, vi in zip(poly.loop_indices, poly.vertices): layer.data[li].uv = uv[vi]
    mat = bpy.data.materials.new(name); mat.use_nodes = True; bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); bsdf.inputs['Roughness'].default_value = 0.6
    tex = mat.node_tree.nodes.new('ShaderNodeTexImage'); tex.image = img; mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color']); mat.node_tree.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
    mat.use_backface_culling = False; m.materials.append(mat); o = bpy.data.objects.new(name, m); bpy.context.scene.collection.objects.link(o); return o
hair = build(NAME, verts, faces, uvs); cap = build(NAME + '_scalp', cv, cf, cuv)
print('HAIR %d cards, %d triangles | cap %d triangles' % (len(locks), 2 * len(faces), 2 * len(cf)))

if preview:
    os.makedirs(preview, exist_ok=True); sc = bpy.context.scene; sc.render.engine = 'BLENDER_EEVEE'; sc.render.resolution_x = sc.render.resolution_y = 720
    w = bpy.data.worlds.new('W'); w.use_nodes = True; sc.world = w; bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (0.42, 0.45, 0.5, 1); bg.inputs[1].default_value = 1.0
    for rot, en in (((55, 0, 25), 2.2), ((60, 0, -150), 1.2), ((55, 0, 110), 1.2), ((120, 0, 60), 0.5)):
        s = bpy.data.objects.new('S', bpy.data.lights.new('S', 'SUN')); s.data.energy = en; s.rotation_euler = [math.radians(x) for x in rot]; sc.collection.objects.link(s)
    cd = bpy.data.cameras.new('C'); cam = bpy.data.objects.new('C', cd); sc.collection.objects.link(cam); sc.camera = cam; cd.type = 'ORTHO'
    for nm, yaw, tilt, scale, dz in (('front', 0, 0, 0.36, 0), ('left', 45, 5, 0.36, 0), ('side', 90, 0, 0.36, 0), ('back', 180, 5, 0.36, 0), ('right', -45, 5, 0.36, 0), ('top', 0, 55, 0.36, 0), ('bust', 20, 5, 0.75, -0.15), ('rside', -90, 0, 0.36, 0)):
        y, t = math.radians(yaw), math.radians(tilt); d = Vector((math.sin(y) * math.cos(t), -math.cos(y) * math.cos(t), math.sin(t))) * 3
        cd.ortho_scale = scale; cam.location = Vector(c) + Vector((0, 0, 0.02 + dz)) + d; cam.rotation_euler = (math.radians(90) - t, 0, y); sc.render.filepath = os.path.join(preview, nm + '.png'); bpy.ops.render.render(write_still=True)

for o in bpy.data.objects: o.select_set(o in (hair, cap))
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', use_selection=True, export_yup=True)
print('HAIR wrote', dst)
