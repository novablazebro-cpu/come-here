"""does his body come through the blanket? python film/drape_check.py MOTION.npz CACHEDIR PART  (every 4th frame, folded clothes against the folded blanket)"""
import numpy as np, sys, os, struct
from scipy.ndimage import map_coordinates
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.dirname(D)]
def pc(p):
    with open(p, 'rb') as f: h = struct.unpack('<iiffi', f.read(32)[12:]); return np.frombuffer(f.read(), '<f4').reshape(h[4], h[1], 3)
z = np.load(sys.argv[1]); C, part = sys.argv[2:4]; B = pc(os.path.join(C, part+'_Duvet.pc2')); K = {n: pc(os.path.join(C, '%s_%s.pc2' % (part, n))) for n in ('Hoodie', 'Jeans') if os.path.exists(os.path.join(C, '%s_%s.pc2' % (part, n)))}; ny, nx = 96, 132; d = .008; bad = []; deep = 0
for f in range(0, len(B), 4):
    b = B[f]; q = b.reshape(ny, nx, 3); up = np.stack([np.repeat(np.repeat(q[..., k], 1, 0), 1, 1) for k in range(3)], -1); gy, gx = np.mgrid[0:ny-1:380j, 0:nx-1:520j]; S = np.stack([map_coordinates(up[..., k], [gy, gx], order=1) for k in range(3)], -1).reshape(-1, 3); S = S[S[:, 2] > .53]; W, H = 300, 300; i, j = ((S[:, 0]+1.2)/d).astype(int), ((S[:, 1]+1.2)/d).astype(int); h = np.full(W*H, 9.); np.minimum.at(h, np.clip(j, 0, H-1)*W+np.clip(i, 0, W-1), S[:, 2]); T = z['bed'][f]; n = 0
    for k, X in K.items():
        r = z[k+'_rel']; P = X[f] @ r[:3, :3].T+r[:3, 3]; P = P @ T[:3, :3].T+T[:3, 3]; a, c = ((P[:, 0]+1.2)/d).astype(int), ((P[:, 1]+1.2)/d).astype(int); ok = (a >= 0) & (a < W) & (c >= 0) & (c < H); hh = h[np.where(ok, c*W+a, 0)]; o = ok & (hh < 5) & (P[:, 2] > hh+.004); n += int(o.sum()); deep = max(deep, float((P[:, 2]-hh)[o].max()) if o.any() else 0)
    if n: bad.append((f+int(z['first']), n))
print('DRAPE', part, 'frames with cloth through the blanket: %d of %d' % (len(bad), len(range(0, len(B), 4))), 'deepest %.1f mm' % (deep*1e3), bad[:12])
