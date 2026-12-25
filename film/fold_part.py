"""real folds for the clothes and the blanket of one part: python film/fold_part.py MOTION.npz OUTDIR PART  -> OUTDIR/PART_<Object>.pc2 (one position per point and frame)"""
import numpy as np, sys, os, struct, time
from scipy.spatial import cKDTree
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D); sys.path[:0] = [D, R]; import fold, fold_jobs as J
def pc2(p, X, first):
    with open(p+'.part', 'wb') as f: f.write(b'POINTCACHE2\0'+struct.pack('<iiffi', 1, X.shape[1], float(first), 1., X.shape[0])); f.write(X.astype('<f4').tobytes())
    os.replace(p+'.part', p)
def skin(z, n):
    V, W, M = z[n+'_V'].astype('f4'), z[n+'_W'], z['M']; h = np.c_[V, np.ones(len(V), 'f4')]; out = np.empty((len(M), len(V), 3), 'f4')
    for i, m in enumerate(M): out[i] = np.einsum('vb,bij,vj->vi', W, m[:, :3], h, optimize=True)
    return out
def main():
    z = np.load(sys.argv[1]); O, part = sys.argv[2], sys.argv[3]; os.makedirs(O, exist_ok=True); first = int(z['first']); T = len(z['M']); cut = [int(c)-first for c in z['cuts'] if 0 < int(c)-first < T]; b = np.load(os.path.join(R, 'man_work', 'body.npz')); sk = cKDTree(b['posed3'][::2]); bones = np.load(os.path.join(D, 'test', 'hoodie_raw.npz')) if os.path.exists(os.path.join(D, 'test', 'hoodie_raw.npz')) else None; t0 = time.time(); SKIN = []
    for n in ('Hoodie', 'Hood', 'Jeans'):
        if n+'_V' not in z.files: continue
        G = skin(z, n)
        if os.environ.get('ONLYBLANKET'): SKIN.append(G); continue
        V, F = z[n+'_V'].astype('f8'), z[n+'_F']; E = fold.edges(F); gap = sk.query(V)[0]; mid = (V[E[:, 0]]+V[E[:, 1]])/2
        if n == 'Hoodie':
            ext, lo, hi, pin = J.garment(V, E, bones, gap); q = (np.abs(np.abs(V[:, 0])-.048) < .030) & (V[:, 1] < -.03) & (V[:, 2] > 1.19) & (V[:, 2] < 1.45); hi = np.where(q, .0022, hi); lo = np.where(q, np.maximum(lo, -.004), lo)                    # the cords hang right in front of the chest: no big folds there
        elif n == 'Hood': ext = .012+.030*np.clip(.3+J.wob(mid, 14, .16, 21), 0, 1.6)*J.ss(1.62, 1.50, mid[:, 2]); lo, hi = np.full(len(V), -.003), np.full(len(V), .012); pin = np.zeros(len(V)); e = np.bincount(np.r_[E[:, 0], E[:, 1]], minlength=len(V)); rim = np.zeros(len(V), bool); u, c = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]), 1), axis=0, return_counts=True); rim[u[c == 1].ravel()] = True; d = cKDTree(V[rim]).query(V)[0]; pin = np.maximum(pin, .9*J.ss(.030, .008, d)); ext = ext*(1-np.maximum(pin[E[:, 0]], pin[E[:, 1]]))
        else: dn = np.abs(V[E[:, 0], 2]-V[E[:, 1], 2])/np.maximum(np.linalg.norm(V[E[:, 0]]-V[E[:, 1]], axis=1), 1e-9); zz = mid[:, 2]; ext = np.clip(1+.6*J.wob(mid, 16, .14, 31), .2, 2.2)*np.where(dn > .5, .030+.050*np.exp(-((zz-.50)/.10)**2)+.070*J.ss(.30, .12, zz), .014); lo, hi = -np.clip(gap-.005, 0, .008), np.full(len(V), .015); pin = .95*np.maximum(J.ss(.88, .93, V[:, 2]), J.ss(.105, .085, V[:, 2])); ext = ext*(1-np.maximum(pin[E[:, 0]], pin[E[:, 1]]))
        X = fold.solve(G, F, E, ext, lo, hi, pin, cut=cut, rest=V, bend=.35, wave=90., noise=.004, first=3000, each=int(os.environ.get('EACH', 60)), slide=.006, calm=.15); SKIN.append(X.copy()); rel = np.linalg.inv(z[n+'_rel']); X = X @ rel[:3, :3].T.astype('f4')+rel[:3, 3].astype('f4'); pc2(os.path.join(O, '%s_%s.pc2' % (part, n)), X, first); a = np.linalg.norm(np.diff(X-G, axis=0), axis=2) if T > 1 else np.zeros((1, 1)); a = np.delete(a, [c-1 for c in cut], 0) if T > 1 else a; print('PART', part, n, X.shape, 'fold motion against the skin: 50/99/max %s mm per frame' % (np.percentile(a, [50, 99, 100])*1e3).round(2), '%.0f s' % (time.time()-t0), flush=True)
    if 'Duvet_G' in z.files and not os.environ.get('NOBLANKET'): blanket(z, O, part, first, cut, SKIN)
TOP, HW = .55, .76                                                                     # the mattress: height of its top, half its width
def heights(z, SKIN, d=.016, thick=.009):
    """for every frame a height map of what lies under the blanket: his body with the real folds of his clothes, and his feet"""
    from scipy import ndimage as ndi; fx, fy = -1.12, -1.12; nx, ny = int(2.24/d)+1, int(2.40/d)+1; T = len(z['M']); out = np.empty((T, ny, nx), 'f4')
    for f in range(T):
        B = z['bed'][f]; P = np.concatenate([X[f] @ B[:3, :3].T.astype('f4')+B[:3, 3].astype('f4') for X in SKIN]+[z['feet'][f]]); i, j = np.round((P[:, 0]-fx)/d).astype(int), np.round((P[:, 1]-fy)/d).astype(int); k = (i >= 0) & (i < nx) & (j >= 0) & (j < ny) & (P[:, 2] > TOP-.02); h = np.full(ny*nx, TOP, 'f4'); np.maximum.at(h, j[k]*nx+i[k], P[k, 2]); h = ndi.grey_dilation(h.reshape(ny, nx), size=(3, 3)); out[f] = np.maximum(ndi.gaussian_filter(h, .8), ndi.gaussian_filter(h, .8)*.5+h*.5)+thick
    return out, fx, fy, d, TOP, HW
def blanket(z, O, part, first, cut, SKIN):
    """a real blanket: it falls on him and on the bed, the slack becomes folds. First coarse, then fine"""
    import cv2; G = z['Duvet_G'].astype('f4'); ny, nx = 96, 132; fl = heights(z, SKIN); g0 = G[0].reshape(ny, nx, 3); x = None; a = None; t0 = time.time()
    for k, (n1, n2) in enumerate(((24, 33), (48, 66), (96, 132))):
        jj, ii = np.round(np.linspace(0, ny-1, n1)).astype(int), np.round(np.linspace(0, nx-1, n2)).astype(int); P = g0[jj][:, ii]; F = J.sheet(n1, n2); E = fold.edges(F); row = np.repeat(np.linspace(0, 1, n1), n2); u = np.stack(np.meshgrid(np.linspace(0, 2.12, n2), np.linspace(0, 1.45, n1)), -1).reshape(-1, 2); mid = np.c_[(u[E[:, 0]]+u[E[:, 1]])/2, np.zeros(len(E))]; across = (E[:, 1]-E[:, 0]) == 1; w1, w2 = np.clip(.3+J.wob(mid, 14, .80, 11), 0, 1.6), np.clip(.2+J.wob(mid, 14, .75, 12), 0, 1.6)
        ext = np.where(across, .008+.040*w1, .008+.046*w2); pin = J.ss(.045, .010, row)*.97; flat = np.where(row > .97, .010, .0006)*(1 if k == 0 else .5); kw = dict(pin=pin, lo=np.full(n1*n2, -.45), hi=np.full(n1*n2, .10), grav=(2.2e-4, 5e-5, 1.1e-5)[k], bend=(.30, .30, .26)[k], shear=.22, wave=(420., 240., 110.)[k], noise=(.010, .006, .003)[k], first=(5000, 5000, 4000)[k], each=60, slide=.003, flat=flat, calm=.10)
        if x is not None: q = cv2.remap(x.reshape(a[0], a[1], 3), *(m.astype('f4') for m in np.meshgrid(np.linspace(0, a[1]-1, n2), np.linspace(0, a[0]-1, n1))), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)
        last = k == 2; S = fold.solve(G if last else P.reshape(1, -1, 3), F, E, ext, kw.pop('lo'), kw.pop('hi'), kw.pop('pin'), x0=None if x is None else q, floor=fl if last else (fl[0][:1], *fl[1:]), cut=cut if last else (), vmax=.004, smax=.60, **kw); x, a = S[0], (n1, n2)
    pc2(os.path.join(O, part+'_Duvet.pc2'), S, first); d = np.linalg.norm(np.diff(S-G, axis=0), axis=2) if len(G) > 1 else np.zeros((1, 1)); h = fl[0][0]; print('PART', part, 'Duvet', S.shape, 'highest point %.2f (guide %.2f), body under it %.2f; motion against the guide 50/99/max %s mm per frame, %.0f s' % (S[0][:, 2].max(), G[0][:, 2].max(), h.max(), (np.percentile(d, [50, 99, 100])*1e3).round(2), time.time()-t0), flush=True)
if __name__ == '__main__': main()
