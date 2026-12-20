"""Give a generated A-pose body a skeleton with Mixamo's bone names, and skin it.

blender -b --factory-startup --python rig_body.py -- <body.glb> <out.blend> <out_joints.json>
The body comes from prepare_generated.py: one welded mesh, real height, Z up, facing -Y, +X the character's left.
Joints are measured from slices of the mesh: crotch, knees, ankles, neck, shoulders, and the arm's centre line.
"""
import bpy, sys, json
import numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; src, dst, jpath = a[0], a[1], a[2]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
ob = next(o for o in bpy.data.objects if o.type == 'MESH'); ob.name = 'Body'
bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM'); bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
for o in list(bpy.data.objects):
    if o is not ob: bpy.data.objects.remove(o)
# The file splits vertices along texture seams. Skinned apart, the two sides of a seam take different weights and the skin
# cracks when the body moves: weld them first (texture coordinates are kept per face corner, so nothing is lost).
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.remove_doubles(threshold=2e-5); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode='OBJECT')
for p in ob.data.polygons: p.use_smooth = True
V = np.array([v.co[:] for v in ob.data.vertices]); H = float(V[:, 2].max())

def blobs(f, tol=0.006, gap=0.012):
    """The separate runs of the body across X at height f*H: (x0, x1, mean y) each."""
    s = V[np.abs(V[:, 2] - f * H) < tol * H]
    if not len(s): return []
    xs = np.sort(s[:, 0]); segs = np.split(xs, np.where(np.diff(xs) > gap)[0] + 1)
    ys = [s[(s[:, 0] >= g[0]) & (s[:, 0] <= g[-1])][:, 1] for g in segs]
    return [(g[0], g[-1], float((y.min() + y.max()) / 2)) for g, y in zip(segs, ys)]

fs = np.arange(0.03, 0.995, 0.005); prof = {round(float(f), 3): blobs(f) for f in fs}
# Crotch: the lowest height above the knees where the two legs are one blob through the middle.
crotch = next(f for f in fs if f > 0.35 and any(b[0] < -0.01 and b[1] > 0.01 for b in prof[round(float(f), 3)]))
mid = lambda f: next((b for b in prof[round(float(f), 3)] if b[0] < 0 < b[1]), None)
# Neck: the narrowest middle blob in the top quarter. Shoulders: the widest below it once the arms have joined.
top = [(f, mid(f)) for f in fs if f > 0.75 and mid(f)]
neck_f = min(top, key=lambda t: t[1][1] - t[1][0])[0]; neck_w = [t[1][1] - t[1][0] for t in top if t[0] == neck_f][0]
# Armpit: the highest height at which an arm is still a blob of its own.
armpit = max(f for f in fs if f < neck_f and any(b[0] > 0.02 for b in prof[round(float(f), 3)]) and mid(f) and len(prof[round(float(f), 3)]) >= 2)
torso_half = mid(armpit)[1]
# Arm centre line (left arm, +X): the blob beyond the torso, slice by slice, down to the fingertips.
line = []
for f in fs:
    if f > armpit: continue
    out = [b for b in prof[round(float(f), 3)] if b[0] > torso_half * 0.9 and b[0] > 0.12]
    if out: b = max(out, key=lambda b: b[1]); line.append(((b[0] + b[1]) / 2, b[2], f * H, b[1] - b[0]))
line = np.array(sorted(line, key=lambda p: -p[2]))                      # shoulder end first
arm_top = Vector((torso_half + 0.012, float(line[0][1]), float(armpit * H + 0.5 * line[0][3])))
tip = Vector((float(line[-1][0]), float(line[-1][1]), float(line[-1][2])))
pts = np.vstack([[arm_top.x, arm_top.y, arm_top.z], line[:, :3]]); seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)]); L = cum[-1]
at = lambda t: Vector(tuple(float(np.interp(t * L, cum, pts[:, k])) for k in range(3)))
# A hand is about 0.26 of the arm from shoulder to fingertip; the elbow is just above the middle of what is left.
wrist_t = 0.74; elbow_t = wrist_t * 0.52
elbow, wrist, hand_mid = at(elbow_t), at(wrist_t), at(wrist_t + 0.10)
# Legs: the leg blob's centre at the knee and ankle, the knee where the leg's front is furthest forward in its middle third.
def leg(f):
    b = [b for b in prof[round(float(f), 3)] if b[0] > 0]; b = b[0]; return Vector(((b[0] + b[1]) / 2, b[2], f * H))
hip_f = crotch + 0.035; hip = leg(crotch - 0.02); hip.z = hip_f * H; hip.y = mid(hip_f)[2]
knee_f = round((hip_f + 0.045) / 2 / 0.005) * 0.005; knee = leg(knee_f); knee.y -= 0.01; ank = leg(0.045); foot = V[(V[:, 2] < 0.03 * H) & (V[:, 0] > 0)]
toe = Vector((ank.x, float(foot[:, 1].min()) + 0.35 * (ank.y - float(foot[:, 1].min())), 0.012 * H)); toe_end = Vector((ank.x, float(foot[:, 1].min()), 0.012 * H))
cy = lambda f: mid(f)[2]
head_f = neck_f + 0.012
J = {
    'Hips': Vector((0, cy(hip_f), hip_f * H)), 'Spine': Vector((0, cy(hip_f + 0.05), (hip_f + 0.05) * H)),
    'Spine1': Vector((0, cy(hip_f + 0.12), (hip_f + 0.12) * H)), 'Spine2': Vector((0, cy(hip_f + 0.19), (hip_f + 0.19) * H)),
    'Neck': Vector((0, cy(neck_f) + 0.02, (neck_f - 0.03) * H)), 'Head': Vector((0, cy(neck_f) + 0.01, head_f * H)), 'HeadTop_End': Vector((0, cy(neck_f) + 0.01, H)),
}
for side, sg in (('Left', 1), ('Right', -1)):
    fl = lambda v: Vector((sg * v.x, v.y, v.z))
    J[side + 'Shoulder'] = Vector((sg * 0.25 * arm_top.x, arm_top.y, arm_top.z + 0.01)); J[side + 'Arm'] = fl(arm_top); J[side + 'ForeArm'] = fl(elbow)
    J[side + 'Hand'] = fl(wrist); J[side + 'HandMiddle1'] = fl(hand_mid); J[side + 'HandMiddle1_End'] = fl(tip)
    J[side + 'UpLeg'] = fl(hip); J[side + 'Leg'] = fl(knee); J[side + 'Foot'] = fl(ank); J[side + 'ToeBase'] = fl(toe); J[side + 'Toe_End'] = fl(toe_end)
CHAIN = [('Hips', None, 'Spine'), ('Spine', 'Hips', 'Spine1'), ('Spine1', 'Spine', 'Spine2'), ('Spine2', 'Spine1', 'Neck'), ('Neck', 'Spine2', 'Head'), ('Head', 'Neck', 'HeadTop_End')]
for s in ('Left', 'Right'):
    CHAIN += [(s + 'Shoulder', 'Spine2', s + 'Arm'), (s + 'Arm', s + 'Shoulder', s + 'ForeArm'), (s + 'ForeArm', s + 'Arm', s + 'Hand'), (s + 'Hand', s + 'ForeArm', s + 'HandMiddle1'),
              (s + 'HandMiddle1', s + 'Hand', s + 'HandMiddle1_End'), (s + 'UpLeg', 'Hips', s + 'Leg'), (s + 'Leg', s + 'UpLeg', s + 'Foot'), (s + 'Foot', s + 'Leg', s + 'ToeBase'), (s + 'ToeBase', s + 'Foot', s + 'Toe_End')]
arm = bpy.data.armatures.new('Armature'); rig = bpy.data.objects.new('Armature', arm); bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT')
for name, parent, child in CHAIN:
    b = arm.edit_bones.new(name); b.head = J[name]; b.tail = J[child]
    if parent: b.parent = arm.edit_bones[parent]; b.use_connect = (J[name] - arm.edit_bones[parent].tail).length < 1e-5
    if name.endswith('HandMiddle1'): b.use_deform = False            # only tells the app which way the hand points
bpy.ops.object.mode_set(mode='OBJECT')
bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); rig.select_set(True); bpy.context.view_layer.objects.active = rig
bpy.ops.object.parent_set(type='ARMATURE_AUTO')
# Loose pieces the heat solver could not reach take the weights of the nearest skinned vertex.
from mathutils.kdtree import KDTree
has = [v.index for v in ob.data.vertices if v.groups]; kd = KDTree(len(has))
for i in has: kd.insert(ob.data.vertices[i].co, i)
kd.balance(); lost = [v.index for v in ob.data.vertices if not v.groups]
for i in lost:
    _, j, _ = kd.find(ob.data.vertices[i].co)
    for g in ob.data.vertices[j].groups: ob.vertex_groups[g.group].add([i], g.weight, 'REPLACE')
got = {g.name: 0 for g in ob.vertex_groups}; none = len(lost)
for v in ob.data.vertices:
    for g in v.groups: got[ob.vertex_groups[g.group].name] += g.weight > 0.01
json.dump({'height': H, 'crotch_f': float(crotch), 'neck_f': float(neck_f), 'neck_width': float(neck_w), 'armpit_f': float(armpit), 'knee_f': float(knee_f),
           'joints': {k: [round(c, 4) for c in v] for k, v in J.items()}, 'unweighted_vertices': none, 'weighted': got}, open(jpath, 'w'), indent=1)
print('RIG neck %.3f armpit %.3f crotch %.3f knee %.3f arm length %.3f unweighted %d of %d' % (neck_f, armpit, crotch, knee_f, L, none, len(ob.data.vertices)))
bpy.ops.wm.save_as_mainfile(filepath=dst); print('WROTE', dst)
