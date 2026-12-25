"""builds the test jobs for the crease solver from the raw guides (numbers only, no Blender)"""
import numpy as np, sys, os, time
from scipy.spatial import cKDTree
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D); sys.path[:0] = [D, R]; T = os.path.join(D, 'test'); import fold
def wob(P, n, wave, seed): r = np.random.default_rng(seed); K = r.normal(size=(n, 3)); K = K/np.linalg.norm(K, axis=1, keepdims=True)*(2*np.pi/(r.uniform(.6, 1.7, n)*wave))[:, None]; return np.sin(P @ K.T+r.uniform(0, 6.28, n)).sum(1)/n**.5
ss = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((np.asarray(x)-a)/(b-a), 0, 1))
def finer(P, ny, nx, k):
    def along(A):
        n = A.shape[0]; t = np.linspace(0, n-1, (n-1)*k+1); i = np.minimum(t.astype(int), n-2); f = (t-i)[:, None, None]; g = lambda j: A[np.clip(j, 0, n-1)]; a, b, c, d = g(i-1), g(i), g(i+1), g(i+2); return b+.5*f*(c-a+f*(2*a-5*b+4*c-d+f*(3*(b-c)+d-a)))
    G = along(P.reshape(ny, nx, 3)); return along(G.transpose(1, 0, 2)).transpose(1, 0, 2)
def bones(z, names): N = [str(n) for n in z['names']]; return {n: (z['heads'][N.index(n)], z['tails'][N.index(n)]) for n in names}
def garment(H, E, z, gap, seed=3, amount=1.):
    """extra length per edge, band and pins for the hoodie, from where each point sits on the body"""
    B = bones(z, ('arm.L', 'fore.L', 'hand.L', 'arm.R', 'fore.R', 'hand.R')); mid = (H[E[:, 0]]+H[E[:, 1]])/2; d = H[E[:, 0]]-H[E[:, 1]]; d = d/np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    def sleeve(P):
        """(is sleeve 0..1, axis, metres to the cuff) """
        best = np.full(len(P), 9.); ax = np.tile([0, 0, 1.], (len(P), 1)); s = np.zeros(len(P)); cuff = np.full(len(P), 9.)
        for sd in 'LR':
            a, b, c = B['arm.'+sd][0], B['fore.'+sd][0], B['hand.'+sd][0]
            for p, q, k in ((a, b, 0), (b, c, 1)):
                v = q-p; l = np.linalg.norm(v); t = np.clip(((P-p) @ v)/l**2, 0, 1); dd = np.linalg.norm(P-p-t[:, None]*v, axis=1); m = dd < best; best = np.where(m, dd, best); ax[m] = v/l; along = np.where(k == 0, (1-t)*l+np.linalg.norm(c-b), (1-t)*l); cuff = np.where(m, along, cuff); s = np.where(m, ss(.115, .085, dd)*(ss(.02, .10, t*l) if k == 0 else 1), s)
        return s, ax, cuff
    s, ax, cuff = sleeve(mid); sp, _, cp = sleeve(H); al = np.where(s > .5, (d*ax).sum(1)**2, d[:, 2]**2); m1, m2 = np.clip(1+.55*wob(mid, 20, .16, seed), .25, 2.2), np.clip(1+.55*wob(mid, 20, .13, seed+1), .25, 2.2); zz = mid[:, 2]
    axial = np.where(s > .5, .040+.07*ss(.24, .05, cuff), .016+.060*ss(1.12, .97, zz)); round_ = np.where(s > .5, .012, .020); ext = amount*(axial*m1*al+round_*m2*(1-al)); pin = np.maximum(ss(.948, .930, H[:, 2])*(sp < .5), 0); pin = np.maximum(pin, ss(.050, .038, cp)*(sp > .5)); ep = np.maximum(pin[E[:, 0]], pin[E[:, 1]]); return ext*(1-ep), -np.clip(gap-.006, 0, .012), np.full(len(H), .024), pin*.92
def sheet(ny, nx): i = np.arange(ny*nx).reshape(ny, nx); return np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
def blanket(G, out, seed=11, more=1.):
    """two passes: a coarse sheet finds the few big folds, the fine one adds the small creases. G (rows, columns, 3)"""
    for k in (3, 1):
        P = G[::k, ::k] if (G.shape[0]-1) % k == 0 and (G.shape[1]-1) % k == 0 else G[np.round(np.linspace(0, G.shape[0]-1, G.shape[0]//k)).astype(int)][:, np.round(np.linspace(0, G.shape[1]-1, G.shape[1]//k)).astype(int)]; ny, nx = P.shape[:2]; F = sheet(ny, nx); E = fold.edges(F); u = np.stack(np.meshgrid(np.linspace(0, 2.12, nx), np.linspace(0, 1.45, ny)), -1).reshape(-1, 2); mid = np.c_[(u[E[:, 0]]+u[E[:, 1]])/2, np.zeros(len(E))]; across = (E[:, 1]-E[:, 0]) == 1
        a, c = np.clip(.35+wob(mid, 14, .80, seed), 0, 1.7), np.clip(.25+wob(mid, 14, .75, seed+1), 0, 1.7); ext = more*np.where(across, .008+.050*a**1.4, .006+.050*c**1.4)*(1. if k == 3 else 1.12); row = np.repeat(np.linspace(0, 1, ny), nx); pin = ss(.045, .008, row)*.95; np.savez(out+('_a' if k == 3 else '')+'.npz', G=P.reshape(1, -1, 3).astype('f4'), F=F, E=E, ext=ext, lo=np.full(ny*nx, -.004), hi=np.full(ny*nx, .070 if k == 3 else .075), pin=pin, grav=5e-5 if k == 3 else 1.5e-5, wave=330. if k == 3 else 110., noise=.012 if k == 3 else .004, bend=.6 if k == 3 else .35, first=4000 if k == 3 else 900, slide=.0015 if k == 3 else .004, shape=(ny, nx)); print('blanket', (ny, nx), 'extra mean %.1f %% most %.1f %%' % (ext.mean()*100, ext.max()*100))
if __name__ == '__main__':
    z = np.load(os.path.join(T, 'hoodie_raw.npz')); H, E = z['H'].astype('f8'), z['E']; b = np.load(os.path.join(R, 'man_work', 'body.npz')); gap = cKDTree(b['posed3']).query(H)[0]; print('gap to skin 5/50/95 % (mm)', (np.percentile(gap, [5, 50, 95])*1e3).round(1), 'smallest', round(gap.min()*1e3, 1)); ext, lo, hi, pin = garment(H, E, z, gap); print('extra length: mean %.1f %%, most %.1f %%; pinned %.0f %%' % (ext.mean()*100, ext.max()*100, (pin > .5).mean()*100)); np.savez(os.path.join(T, 'fold_hoodie.npz'), G=H[None].astype('f4'), F=z['F'], E=E, ext=ext, lo=lo, hi=hi, pin=pin, bend=.35, wave=90., noise=.004, first=3000, slide=.006)
    z = np.load(os.path.join(T, 'duvet_raw.npz')); ny, nx = z['shape']; blanket(z['P'].reshape(ny, nx, 3), os.path.join(T, 'fold_duvet'))
