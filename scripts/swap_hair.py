"""Put new hair on a finished character in place of the hair it has: python swap_hair.py <character.glb> <hair.glb> <out.glb>

<hair.glb> holds hair meshes with no skeleton, standing where they belong on this character (make_hair.py writes one).
Every mesh of the character with "hair" in its name is taken out, with its pictures and data, and each mesh of
<hair.glb> is put in as "Clothes_<name>", following the head bone alone. Its picture's see-through parts are cut out
(not blended), which is how hair cards are drawn without the far ones showing through the near ones.

Nothing else in the character changes: the body, its face shapes, the clothes and the skeleton are copied as they are.
"""
import sys, json, struct
src, hair, dst = sys.argv[1:4]
PAD = lambda b: b + b'\0' * (-len(b) % 4)

def read(path):
    d = open(path, 'rb').read(); assert d[:4] == b'glTF', path
    n = struct.unpack_from('<I', d, 12)[0]; js = json.loads(d[20:20 + n]); o = 20 + n; m = struct.unpack_from('<I', d, o)[0]; return js, d[o + 8:o + 8 + m]
g, blob = read(src); h, hblob = read(hair)
ACC = ('POSITION', 'NORMAL', 'TANGENT', 'TEXCOORD_0', 'TEXCOORD_1', 'COLOR_0', 'JOINTS_0', 'WEIGHTS_0')

# ---- Take the old hair out, and everything only it used.
gone = [i for i, n in enumerate(g['nodes']) if 'mesh' in n and 'hair' in n.get('name', '').lower()]
keep_nodes = [i for i in range(len(g['nodes'])) if i not in gone]; nmap = {o: k for k, o in enumerate(keep_nodes)}
g['nodes'] = [g['nodes'][i] for i in keep_nodes]
for n in g['nodes']:
    if 'children' in n: n['children'] = [nmap[c] for c in n['children'] if c in nmap]
for s in g['scenes']: s['nodes'] = [nmap[c] for c in s['nodes'] if c in nmap]
for s in g.get('skins', []):
    s['joints'] = [nmap[j] for j in s['joints']]
    if 'skeleton' in s: s['skeleton'] = nmap[s['skeleton']]
for an in g.get('animations', []):
    for ch in an['channels']: ch['target']['node'] = nmap[ch['target']['node']]

def prune(key, used, fix):
    """Keeps the entries of one list that are still used, and renumbers whoever points at them."""
    old = g.get(key, []); keep = sorted(set(used)); m = {o: k for k, o in enumerate(keep)}; g[key] = [old[i] for i in keep]; fix(m)
    if not g[key]: g.pop(key, None)
    return m
def fix_mesh(m):
    for n in g['nodes']:
        if 'mesh' in n: n['mesh'] = m[n['mesh']]
prune('meshes', [n['mesh'] for n in g['nodes'] if 'mesh' in n], fix_mesh)
prims = [p for me in g['meshes'] for p in me['primitives']]
def fix_mat(m):
    for p in prims:
        if 'material' in p: p['material'] = m[p['material']]
prune('materials', [p['material'] for p in prims if 'material' in p], fix_mat)
def tex_slots():
    for mt in g.get('materials', []):
        pbr = mt.get('pbrMetallicRoughness', {})
        for holder, k in ((pbr, 'baseColorTexture'), (pbr, 'metallicRoughnessTexture'), (mt, 'normalTexture'), (mt, 'occlusionTexture'), (mt, 'emissiveTexture')):
            if k in holder: yield holder[k]
def fix_tex(m):
    for t in tex_slots(): t['index'] = m[t['index']]
prune('textures', [t['index'] for t in tex_slots()], fix_tex)
def fix_img(m):
    for t in g.get('textures', []):
        if 'source' in t: t['source'] = m[t['source']]
prune('images', [t['source'] for t in g.get('textures', []) if 'source' in t], fix_img)
def acc_refs():
    for p in prims:
        for k in list(p['attributes']): yield p['attributes'], k
        if 'indices' in p: yield p, 'indices'
        for t in p.get('targets', []):
            for k in list(t): yield t, k
    for s in g.get('skins', []):
        if 'inverseBindMatrices' in s: yield s, 'inverseBindMatrices'
    for an in g.get('animations', []):
        for sm in an['samplers']: yield sm, 'input'; yield sm, 'output'
def fix_acc(m):
    for holder, k in acc_refs(): holder[k] = m[holder[k]]
prune('accessors', [holder[k] for holder, k in acc_refs()], fix_acc)
def view_refs():
    for ac in g['accessors']:
        if 'bufferView' in ac: yield ac, 'bufferView'
        if 'sparse' in ac: yield ac['sparse']['indices'], 'bufferView'; yield ac['sparse']['values'], 'bufferView'
    for im in g.get('images', []):
        if 'bufferView' in im: yield im, 'bufferView'
def fix_view(m):
    for holder, k in view_refs(): holder[k] = m[holder[k]]
prune('bufferViews', [holder[k] for holder, k in view_refs()], fix_view)
out = bytearray()
for bv in g['bufferViews']:
    piece = blob[bv.get('byteOffset', 0):bv.get('byteOffset', 0) + bv['byteLength']]; bv['byteOffset'] = len(out); out += PAD(piece)

# ---- Put the new hair in, on the head bone.
skin = 0; head = next(k for k, j in enumerate(g['skins'][skin]['joints']) if g['nodes'][j].get('name') == 'Head')
def add_view(data, target=None):
    bv = {'buffer': 0, 'byteOffset': len(out), 'byteLength': len(data)}
    if target: bv['target'] = target
    out.extend(PAD(data)); g['bufferViews'].append(bv); return len(g['bufferViews']) - 1
def copy_acc(i):
    ac = dict(h['accessors'][i]); bv = h['bufferViews'][ac['bufferView']]; assert not bv.get('byteStride'), 'interleaved data is not handled'
    size = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[ac['componentType']] * {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[ac['type']] * ac['count']
    o = bv.get('byteOffset', 0) + ac.get('byteOffset', 0); ac['bufferView'] = add_view(hblob[o:o + size], bv.get('target')); ac.pop('byteOffset', None)
    g['accessors'].append(ac); return len(g['accessors']) - 1
if not g.get('samplers'): g['samplers'] = [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}]
images = {}; added = []
for n in h['nodes']:
    if 'mesh' not in n: continue
    assert not (n.get('translation') or n.get('rotation') or n.get('scale') or n.get('matrix')), 'a hair mesh is moved: %s' % n.get('name')
    new_prims = []
    for p in h['meshes'][n['mesh']]['primitives']:
        q = {'attributes': {k: copy_acc(v) for k, v in p['attributes'].items() if k in ('POSITION', 'NORMAL', 'TEXCOORD_0')}, 'indices': copy_acc(p['indices']), 'mode': p.get('mode', 4)}
        count = g['accessors'][q['attributes']['POSITION']]['count']
        g['accessors'].append({'bufferView': add_view(bytes([head, 0, 0, 0]) * count, 34962), 'componentType': 5121, 'count': count, 'type': 'VEC4'}); q['attributes']['JOINTS_0'] = len(g['accessors']) - 1
        g['accessors'].append({'bufferView': add_view(struct.pack('<4f', 1, 0, 0, 0) * count, 34962), 'componentType': 5126, 'count': count, 'type': 'VEC4'}); q['attributes']['WEIGHTS_0'] = len(g['accessors']) - 1
        hm = h['materials'][p['material']]; mat = {'name': hm.get('name', 'hair'), 'doubleSided': True, 'alphaMode': 'MASK', 'alphaCutoff': 0.35, 'pbrMetallicRoughness': {'metallicFactor': 0, 'roughnessFactor': hm.get('pbrMetallicRoughness', {}).get('roughnessFactor', 0.6)}}
        ht = hm.get('pbrMetallicRoughness', {}).get('baseColorTexture')
        if ht is not None:
            si = h['textures'][ht['index']]['source']
            if si not in images:
                him = h['images'][si]; bv = h['bufferViews'][him['bufferView']]; o = bv.get('byteOffset', 0)
                g.setdefault('images', []).append({'name': him.get('name', 'hair'), 'mimeType': him['mimeType'], 'bufferView': add_view(hblob[o:o + bv['byteLength']])})
                g.setdefault('textures', []).append({'sampler': 0, 'source': len(g['images']) - 1}); images[si] = len(g['textures']) - 1
            mat['pbrMetallicRoughness']['baseColorTexture'] = {'index': images[si]}
        g['materials'].append(mat); q['material'] = len(g['materials']) - 1; new_prims.append(q)
    name = 'Clothes_' + n.get('name', 'hair'); g['meshes'].append({'name': name, 'primitives': new_prims}); g['nodes'].append({'name': name, 'mesh': len(g['meshes']) - 1, 'skin': skin}); added.append(len(g['nodes']) - 1)
# Beside the body's own mesh, wherever that hangs.
bodyn = next(i for i, n in enumerate(g['nodes']) if 'mesh' in n and i not in added)
home = next((n for n in g['nodes'] if bodyn in n.get('children', [])), None)
if home is not None: home['children'] += added
else: g['scenes'][g.get('scene', 0)]['nodes'] += added

g['buffers'] = [{'byteLength': len(out)}]; js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
with open(dst, 'wb') as f:
    f.write(b'glTF' + struct.pack('<II', 2, 12 + 8 + len(js) + 8 + len(out)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(out), b'BIN\0') + bytes(out))
print('SWAP took out %d hair meshes, put in %s | %.1f MB -> %.1f MB' % (len(gone), ', '.join(g['nodes'][i]['name'] for i in added), (len(blob)) / 1e6, len(out) / 1e6))
