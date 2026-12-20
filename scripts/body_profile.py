"""Print a generated body's slice profile: for heights up the body, the separate blobs across X (legs, torso, arms)."""
import sys, numpy as np, trimesh
m = trimesh.load(sys.argv[1], force='mesh', process=False); V = np.asarray(m.vertices)
V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)  # glTF Y-up -> Z-up, facing -Y
H = V[:, 2].max(); print('size', np.ptp(V, axis=0).round(3), 'x range', V[:, 0].min().round(3), V[:, 0].max().round(3))
for f in np.arange(0.02, 1.0, 0.03):
    s = V[np.abs(V[:, 2] - f * H) < 0.006 * H]
    if not len(s): continue
    xs = np.sort(s[:, 0]); cuts = np.where(np.diff(xs) > 0.012)[0]; segs = np.split(xs, cuts + 1)
    print('%.2f' % f, ' '.join('[%.3f..%.3f y%.3f]' % (g[0], g[-1], s[(s[:, 0] >= g[0]) & (s[:, 0] <= g[-1])][:, 1].mean()) for g in segs))
