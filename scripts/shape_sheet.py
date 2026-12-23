"""A review sheet of every ARKit shape, to approve before any further work is done on a character.

usage (plain Python, it starts Blender by itself):
    python shape_sheet.py <head or character .glb> <out dir> [--compare <name>=<earlier out dir> ...] [--blender <blender.exe>] [--size 320]

Writes into <out dir>:
  shapes_sheet.jpg   the rest face, each of the 52 shapes at full strength, then common combinations of shapes; every tile is
                     seen from the front and from three-quarters, with the shape's name and how far it moves the mesh.
                     A shape that is missing or moves nothing is labelled in red.
  shapes.json        the same figures (movement in mm and as a share of the face's height).
  tiles/             the single pictures.
  compare_<name>.jpg for each --compare: every shape and combination with the earlier character on the left and this one on the
                     right, and both movements as a share of face height. A shape that moves less than half or more than twice
                     as far as the earlier one is labelled in amber: look at those first.

Run it on the head as soon as it is textured (build_textured.py's GLB), before the body is rigged and joined: a shape that is
wrong here is wrong in everything built on it. Keep the out dir of a character that went on to work well, and compare new
characters against it.
"""
import json, math, os, subprocess, sys

ARKIT = ['eyeBlinkLeft', 'eyeBlinkRight', 'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight',
         'eyeLookUpLeft', 'eyeLookUpRight', 'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight',
         'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight',
         'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight', 'noseSneerLeft', 'noseSneerRight',
         'jawOpen', 'jawForward', 'jawLeft', 'jawRight',
         'mouthClose', 'mouthFunnel', 'mouthPucker', 'mouthLeft', 'mouthRight', 'mouthSmileLeft', 'mouthSmileRight', 'mouthFrownLeft', 'mouthFrownRight',
         'mouthDimpleLeft', 'mouthDimpleRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper',
         'mouthPressLeft', 'mouthPressRight', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthUpperUpLeft', 'mouthUpperUpRight', 'tongueOut']

def both(name, v=1.0): return {name + 'Left': v, name + 'Right': v}
# Shapes are rarely used alone. These are the mixes that speech and the app's expressions make, and where faults hide that
# no single shape shows: teeth or tongue through a lip, lips that do not meet, a smile that tears.
COMBOS = [
    ('blink', both('eyeBlink')),
    ('smile', both('mouthSmile')),
    ('smile + cheeks', {**both('mouthSmile'), **both('cheekSquint'), **both('eyeSquint', 0.5)}),
    ('smile, jaw open', {**both('mouthSmile', 0.8), 'jawOpen': 0.4}),
    ('frown', {**both('mouthFrown'), **both('browDown', 0.7)}),
    ('surprise', {**both('eyeWide'), 'browInnerUp': 1.0, **both('browOuterUp'), 'jawOpen': 0.35}),
    ('worry', {'browInnerUp': 1.0, **both('mouthFrown', 0.5), **both('eyeSquint', 0.3)}),
    ('jaw open, lips closed', {'jawOpen': 0.6, 'mouthClose': 0.6}),
    ('pucker, jaw 0.25', {'mouthPucker': 0.7, 'jawOpen': 0.25}),
    ('funnel, jaw 0.35', {'mouthFunnel': 0.7, 'jawOpen': 0.35}),
    ('aa (wide open)', {'jawOpen': 0.7, **both('mouthLowerDown', 0.3), **both('mouthUpperUp', 0.2)}),
    ('ee (stretched)', {'jawOpen': 0.2, **both('mouthStretch', 0.6), **both('mouthSmile', 0.3)}),
    ('oo', {'jawOpen': 0.25, 'mouthFunnel': 0.5, 'mouthPucker': 0.6}),
    ('ff (lip to teeth)', {'jawOpen': 0.1, 'mouthRollLower': 0.6, **both('mouthUpperUp', 0.3)}),
    ('mm (pressed)', {**both('mouthPress', 0.8), 'mouthRollLower': 0.3, 'mouthRollUpper': 0.3}),
    ('th (tongue)', {'jawOpen': 0.25, 'tongueOut': 0.5}),
    ('talk mix', {'jawOpen': 0.4, 'mouthFunnel': 0.4, **both('mouthSmile', 0.5)}),
    ('smile, light pucker', {'jawOpen': 0.15, 'mouthPucker': 0.4, **both('mouthSmile', 0.5)}),
    ('light pucker', {'jawOpen': 0.1, 'mouthPucker': 0.35}),
]
def tile_of(label): return 'c_' + ''.join(ch if ch.isalnum() else '_' for ch in label)

try:
    import bpy
except ImportError:
    bpy = None

if bpy is not None:                                                # ---- inside Blender: render the tiles
    from mathutils import Vector
    a = sys.argv[sys.argv.index('--') + 1:]; src, out, size = a[0], a[1], int(a[2])
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
    keyed = [o for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys]
    assert keyed, 'no mesh with shape keys in this file'
    def on_head(o):                                                # in a whole character, only what the head bone carries
        g = o.vertex_groups.get('Head')
        if g is None or len(o.vertex_groups) < 2: return list(o.data.vertices)
        return [v for v in o.data.vertices if any(x.group == g.index and x.weight > 0.5 for x in v.groups)] or list(o.data.vertices)
    pts = [o.matrix_world @ v.co for o in keyed for v in on_head(o)]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))); hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    # The face is the front, upper part of the keyed mesh; a head with a neck is taller than its face.
    span = min(hi.z - lo.z, (hi.x - lo.x) * 1.45); centre = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, hi.z - 0.47 * span))
    scale = max(o.matrix_world.to_scale().x for o in keyed)
    sc = bpy.context.scene; sc.render.engine = 'BLENDER_EEVEE'; sc.render.resolution_x = sc.render.resolution_y = size
    w = bpy.data.worlds.new('W'); w.use_nodes = True; sc.world = w; bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (0.5, 0.52, 0.56, 1); bg.inputs[1].default_value = 1.0
    sun = bpy.data.objects.new('S', bpy.data.lights.new('S', 'SUN')); sun.data.energy = 2.0; sun.rotation_euler = (math.radians(55), 0, math.radians(25)); sc.collection.objects.link(sun)
    cd = bpy.data.cameras.new('C'); cam = bpy.data.objects.new('C', cd); sc.collection.objects.link(cam); sc.camera = cam; cd.lens = 85
    dist = span * 2.5

    def render(name):
        for i, yaw in enumerate((0, 40)):
            y = math.radians(yaw); cam.location = centre + Vector((math.sin(y) * dist, -math.cos(y) * dist, 0.0))
            cam.rotation_euler = (centre - cam.location).to_track_quat('-Z', 'Y').to_euler()
            sc.render.filepath = os.path.join(out, 'tiles', '%s_%d.png' % (name, i)); bpy.ops.render.render(write_still=True)

    def pose(values):
        for o in keyed:
            for k in o.data.shape_keys.key_blocks[1:]: k.value = float(values.get(k.name, 0.0))

    info = {'file': src, 'face_height_mm': round(span * 1000, 1), 'shapes': {}, 'combos': {}}
    pose({}); render('_rest')
    for name in ARKIT:
        move = 0.0; found = False
        for o in keyed:
            kb = o.data.shape_keys.key_blocks
            if name not in kb: continue
            found = True; base = kb[0].data; sh = kb[name].data
            move = max(move, max((sh[i].co - base[i].co).length for i in range(len(base))) * scale)
        info['shapes'][name] = {'present': found, 'max_move_mm': round(move * 1000, 2), 'max_move_share': round(move / span, 4)}
        if found: pose({name: 1.0}); render(name)
    have = {k.name for o in keyed for k in o.data.shape_keys.key_blocks}
    for label, values in COMBOS:
        info['combos'][label] = {'shapes': values, 'missing': sorted(n for n in values if n not in have)}
        pose(values); render(tile_of(label))
    json.dump(info, open(os.path.join(out, 'shapes.json'), 'w'), indent=1); print('TILES DONE')
else:                                                              # ---- plain Python: start Blender, then lay out the sheets
    from PIL import Image, ImageDraw, ImageFont
    a = sys.argv[1:]; src, out = os.path.abspath(a[0]), os.path.abspath(a[1])
    def find_blender():                                            # --blender, then BLENDER, then PATH, then the usual install places
        import glob, shutil
        if '--blender' in a: return a[a.index('--blender') + 1]
        if os.environ.get('BLENDER'): return os.environ['BLENDER']
        if shutil.which('blender'): return shutil.which('blender')
        found = sorted(glob.glob(r'C:\Program Files\Blender Foundation\Blender *\blender.exe')) + \
            glob.glob('/Applications/Blender.app/Contents/MacOS/Blender')
        if not found: sys.exit('Blender not found: pass --blender <path to blender> or set the BLENDER environment variable')
        return found[-1]
    blender = find_blender()
    size = int(a[a.index('--size') + 1]) if '--size' in a else 320
    compares = [a[i + 1].split('=', 1) for i, x in enumerate(a) if x == '--compare']
    os.makedirs(os.path.join(out, 'tiles'), exist_ok=True)
    r = subprocess.run([blender, '-b', '--factory-startup', '--python', os.path.abspath(__file__), '--', src, out, str(size)], capture_output=True, text=True)
    if 'TILES DONE' not in r.stdout: sys.exit('Blender failed:\n' + (r.stdout[-1500:] + r.stderr[-1500:]))
    info = json.load(open(os.path.join(out, 'shapes.json')))
    try: font = ImageFont.truetype('arial.ttf', 20); small = ImageFont.truetype('arial.ttf', 15)
    except OSError: font = small = ImageFont.load_default()
    GREY, RED, AMBER = (48, 51, 58), (120, 30, 30), (140, 95, 20)
    cols, lab, gap = 5, 30, 6; tw, th = size * 2, size + lab
    entries = [('_rest', 'rest')] + [(n, n) for n in ARKIT] + [(tile_of(l), l) for l, _ in COMBOS]; first_combo = 1 + len(ARKIT)

    def layout(n_tiles):
        rows = math.ceil((first_combo) / cols) + math.ceil((n_tiles - first_combo) / cols); band = 44
        img = Image.new('RGB', (cols * tw + (cols + 1) * gap, rows * th + (rows + 1) * gap + band), (30, 32, 36)); return img, ImageDraw.Draw(img), band
    def place(n):                                                  # combinations start on a new row, under a heading
        if n < first_combo: return gap + (n % cols) * (tw + gap), gap + (n // cols) * (th + gap)
        m = n - first_combo; top = gap + math.ceil(first_combo / cols) * (th + gap) + 44
        return gap + (m % cols) * (tw + gap), top + (m // cols) * (th + gap)
    def heading(d, text): d.text((gap + 4, gap + math.ceil(first_combo / cols) * (th + gap) + 8), text, fill=(235, 235, 240), font=font)
    def label(d, x, y, text, right, colour):
        d.rectangle([x, y, x + tw, y + lab], fill=colour); d.text((x + 8, y + 4), text, fill=(255, 255, 255), font=font)
        if right: d.text((x + tw - 8 - d.textlength(right, font=small), y + 7), right, fill=(225, 225, 230), font=small)
    def tile(folder, name, i):
        p = os.path.join(folder, 'tiles', '%s_%d.png' % (name, i)); return Image.open(p).convert('RGB').resize((size, size)) if os.path.exists(p) else None

    sheet, d, _ = layout(len(entries)); still = []
    for n, (name, text) in enumerate(entries):
        x, y = place(n); right, colour = '', GREY
        if name in info['shapes']:
            s = info['shapes'][name]; dead = not s['present'] or s['max_move_mm'] < 0.05
            right = 'missing' if not s['present'] else '%.1f mm' % s['max_move_mm']
            if dead: colour = RED; still.append(name)
        elif text in info['combos'] and info['combos'][text]['missing']: right, colour = 'lacks ' + ', '.join(info['combos'][text]['missing'])[:40], RED
        label(d, x, y, text, right, colour)
        for i in (0, 1):
            t = tile(out, name, i)
            if t: sheet.paste(t, (x + i * size, y + lab))
    heading(d, 'Combinations: the mixes speech and expressions make. Look for teeth or tongue through a lip, lips that do not meet, tearing.')
    dst = os.path.join(out, 'shapes_sheet.jpg'); sheet.save(dst, quality=90)
    print('sheet', dst, sheet.size, '| face height %.0f mm | shapes that move nothing: %s' % (info['face_height_mm'], ', '.join(still) or 'none'))

    for ref_name, ref_dir in compares:
        ref_dir = os.path.abspath(ref_dir); ref = json.load(open(os.path.join(ref_dir, 'shapes.json'))); cmp_, d, _ = layout(len(entries)); odd = []
        for n, (name, text) in enumerate(entries):
            x, y = place(n); right, colour = '', GREY
            if name in info['shapes']:
                s, q = info['shapes'][name], ref['shapes'].get(name, {'present': False})
                mine = s.get('max_move_share', s['max_move_mm'] / info['face_height_mm']) if s['present'] else 0.0
                theirs = q.get('max_move_share', q.get('max_move_mm', 0) / ref['face_height_mm']) if q.get('present') else 0.0
                right = '%s %.1f%%  |  this %.1f%%' % (ref_name, theirs * 100, mine * 100)
                if not s['present'] or mine < 0.0002: colour = RED; odd.append('%s (does not move)' % name)
                elif theirs > 0.0002 and not 0.5 <= mine / theirs <= 2.0: colour = AMBER; odd.append('%s (x%.2f)' % (name, mine / theirs))
            label(d, x, y, text, right, colour)
            for i, folder in enumerate((ref_dir, out)):            # left: the earlier character, right: this one, both from the front
                t = tile(folder, name, 0)
                if t: cmp_.paste(t, (x + i * size, y + lab))
        heading(d, 'Combinations.  In every tile: %s on the left, this character on the right. Figures are movement as a share of face height.' % ref_name)
        dst = os.path.join(out, 'compare_%s.jpg' % ref_name); cmp_.save(dst, quality=90)
        print('compare', dst, '| differs from %s by more than 2x: %s' % (ref_name, ', '.join(odd) or 'none'))
