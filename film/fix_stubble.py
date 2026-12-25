"""The stubble above the man's lip was painted twice inside a box with a hard edge. This blends the box into the skin around it.
python film/fix_stubble.py IN.jpg OUT.jpg"""
import numpy as np, cv2, os, sys
import scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.ndimage import distance_transform_edt
R_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); a = cv2.imread(sys.argv[1]); Hh, Ww = a.shape[:2]; N = Hh; Z = np.load(os.path.join(R_, 'man_work', 'body.npz')); F, uv = Z['F3'], Z['uv3']; V = Z['V3'].astype('f8')/float(Z['scale'])-np.array([0, 0, .046]); pg = np.floor(uv.mean(1)).astype(int); ss = lambda a_, b_, x: (lambda t: t*t*(3-2*t))(np.clip((x-a_)/(b_-a_), 0, 1)); out = a.copy()
for col, page in enumerate(((0, 0), (0, 2))):
    c = V[F].mean(1); k = np.nonzero((pg[:, 0] == page[0]) & (pg[:, 1] == page[1]) & (np.abs(c[:, 0]) < .040) & (c[:, 2] > 1.455) & (c[:, 2] < 1.505) & (c[:, 1] < -.07))[0]; u = uv[k]-np.array(page); px = np.stack([(col+u[..., 0])*N, (1-u[..., 1])*N], -1); x0, y0 = np.floor(px.min((0, 1))).astype(int)-4; x1, y1 = np.ceil(px.max((0, 1))).astype(int)+4; x0 = max(x0, col*N); x1 = min(x1, (col+1)*N); h, w = y1-y0, x1-x0
    M = {n: np.full((h, w), np.nan, 'f4') for n in 'xyz'}; I = np.zeros((h, w), np.uint8)
    for q, f in zip(px-[x0, y0], k):
        P = V[F[f]]; b = q.round(2); mn, mx = np.floor(b.min(0)).astype(int), np.ceil(b.max(0)).astype(int); gx, gy = np.meshgrid(np.arange(max(0, mn[0]), min(w, mx[0]+1)), np.arange(max(0, mn[1]), min(h, mx[1]+1))); g = np.stack([gx.ravel()+.5, gy.ravel()+.5], 1)
        for t in ((0, 1, 2), (0, 2, 3)):
            A, B, C = b[list(t)]; d = (B[0]-A[0])*(C[1]-A[1])-(C[0]-A[0])*(B[1]-A[1])
            if abs(d) < 1e-9: continue
            w1 = ((g[:, 0]-A[0])*(C[1]-A[1])-(C[0]-A[0])*(g[:, 1]-A[1]))/d; w2 = ((B[0]-A[0])*(g[:, 1]-A[1])-(g[:, 0]-A[0])*(B[1]-A[1]))/d; i = (w1 > -.02) & (w2 > -.02) & (w1+w2 < 1.02)
            if i.any(): r = (g[i]-.5).astype(int); p = P[t[0]]*(1-w1[i]-w2[i])[:, None]+P[t[1]]*w1[i][:, None]+P[t[2]]*w2[i][:, None]; [M[n].__setitem__((r[:, 1], r[:, 0]), p[:, j]) for j, n in enumerate('xyz')]; I[r[:, 1], r[:, 0]] = 1
    ins = I > 0; ax, z = np.abs(np.nan_to_num(M['x'], nan=9.)), np.nan_to_num(M['z'], nan=9.); y = np.nan_to_num(M['y'], nan=9.); box = ss(1.486, 1.480, z)*ss(1.474, 1.479, z)*(ax < .0243)*ss(-.030, -.070, y); hole = cv2.dilate((box > .01).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0; hole &= ins; t = np.clip(ax/.0265, 0, 1); lip = z < 1.4690+.0080*(1-t**2)**.75
    s = a[y0:y1, x0:x1].astype('f4'); base = cv2.medianBlur(a[y0:y1, x0:x1], 9).astype('f4'); dots = np.clip(s/np.maximum(base, 1), 0, 1.15); new = base.copy(); sm = cv2.GaussianBlur(base, (0, 0), 3.)
    for lab in (False, True):                                                             # skin and lip are filled separately, each from its own surroundings
        D_ = ins & (lip == lab); m = hole & D_; n = int(m.sum())
        if not n: continue
        id_ = np.full((h, w), -1); id_[m] = np.arange(n); yy, xx = np.nonzero(m); rows, cols, val, rhs = [], [], [], np.zeros((n, 3)); dg = np.zeros(n)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            Y, X = np.clip(yy+dy, 0, h-1), np.clip(xx+dx, 0, w-1); ok = D_[Y, X]; q = id_[Y, X]; i1 = ok & (q >= 0); i2 = ok & (q < 0); rows.append(np.nonzero(i1)[0]); cols.append(q[i1]); val.append(-np.ones(i1.sum())); dg += ok; np.add.at(rhs, np.nonzero(i2)[0], sm[Y[i2], X[i2]])
        dg = np.maximum(dg, 1e-3); L = sp.csc_matrix((np.concatenate(val+[dg]), (np.concatenate(rows+[np.arange(n)]), np.concatenate(cols+[np.arange(n)]))), shape=(n, n)); f_ = spl.splu(L).solve(rhs); new[m] = f_
        if not lab: shade = 1-.045*box*ss(.0243, .013, ax); new[m] *= shade[m][:, None]                       # what is left is a light moustache shadow without an edge
    det = base/np.maximum(cv2.GaussianBlur(base, (0, 0), 5.), 1); still = 1-np.exp(-((ax-.0240)/.0022)**2); f = new*(1+(np.clip(det, .95, 1.05)-1)*(.6*still)[..., None])*(1+(dots-1)*(1-.42*box)[..., None]); e = cv2.GaussianBlur(hole.astype('f4'), (0, 0), 1.5)[..., None]; r = np.where(ins[..., None], s*(1-e)+f*e, s); near = distance_transform_edt(~ins, return_indices=True); nd, (iy, ix) = near; edge = (nd > 0) & (nd < 20) & hole[iy, ix]; r[edge] = r[iy[edge], ix[edge]]; out[y0:y1, x0:x1] = np.clip(r+.5, 0, 255).astype(np.uint8)
    c_ = lambda im: im[y0:y1, x0:x1]; print('STUBBLE half', col, 'window', (x0, y0, x1, y1), 'texels changed', int((np.abs(c_(out).astype(int)-c_(a)).max(2) > 3).sum()), 'box mean before %s after %s, skin just outside %s' % tuple(np.round(q, 0).tolist() for q in (s[box > .5].mean(0), c_(out)[box > .5].mean(0), s[ins & ~lip & (ax > .0255) & (ax < .031) & (z > 1.475) & (z < 1.485)].mean(0))))
cv2.imwrite(sys.argv[2], out, [cv2.IMWRITE_JPEG_QUALITY, 96])
