"""python film/grip_solve.py -> film/grip.npz : where the phone rests in the hand, and how far each finger joint bends (degrees, added to the pose he has)"""
import numpy as np, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from grip import *; from scipy.optimize import minimize, differential_evolution
M = r['M'].astype('f8'); par = r['parent']; IB = {n: i for i, n in enumerate(nm)}; ZI = [zn.index(n) for n in nm]; Wm = W[:, ZI].astype('f8'); rx = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
F4 = ('index', 'middle', 'ring', 'pinky'); OFF = np.zeros(3)
def chain(f, p):
    """3x4 matrices that carry rest points with the three bones of a finger"""
    out = []; P = np.eye(4)
    for i in range(3):
        b = IB['%s%d.R' % (f, i+1)]; R3 = np.eye(4); R3[:3, :3] = rx(np.radians(-p[i])) @ (rz(np.radians(p[3])) if i == 0 else np.eye(3)); P = P @ M[b] @ R3 @ np.linalg.inv(M[b]); out.append(P.copy())
    return out
PT = {}
for f in F4:
    bi = [IB['%s%d.R' % (f, i)] for i in (1, 2, 3)]; k = np.nonzero(Wm[:, bi].sum(1) > .02)[0]; k = k[::7]; PT[f] = (V[k], Wm[k][:, bi], bi)
def move(f, p):
    v, w, bi = PT[f]; T = chain(f, p); h = np.c_[v, np.ones(len(v))]; o = v*(1-w.sum(1, keepdims=True))
    for i in range(3): o = o+w[:, i:i+1]*(h@T[i][:3].T)
    return o
loc = lambda p: local(p)-OFF
hk = Wm[:, IB['hand.R']] > .5; hand = V[hk][::4]                                          # palm and thumb, which do not bend here
def rest():
    """how far the phone can be laid down into the hand before palm or thumb touch it"""
    best = None
    for dx in np.arange(-6, 3.1, 1.):
        for du in (-6., -3., 0.):
            for dn in np.arange(0, -24, -.5):
                q = local(hand)-np.array([dx, du, dn])*1e-3; d = depth(q).max()
                if d > .0004: break
                g = gap(q); s = (np.sort(g)[:40].mean()*1e3)+.05*abs(du)+.10*abs(dx+1)-.35*(-dn); best = min(best or (9e9,), (s, dx, du, dn, d*1e3))
    return best
REST = dict(index=(8, 38, 30), middle=(12, 46, 34), ring=(16, 50, 36), pinky=(22, 52, 36))                  # bend he already has, degrees
LIM = [(-34, 70), (-14, 92), (-8, 62), (-14, 14)]                    # the base hand is already curled by about 14, 16 and 9 degrees
GOAL = dict(index=('back', -30, -12.0), middle=('edge', -29, 9.5), ring=('edge', -29, 9.5), pinky=('under', -12, 4., -85.))                  # the little finger carries the lower edge
def make(f):
    v, w, bi = PT[f]; dist, mid = w[:, 2] > .6, w[:, 1] > .6; how, gx, gn, *gu = GOAL[f]; tail = np.r_[r['tail'][bi[2]], 1]; R0 = np.array(REST[f])
    def cost(p, full=False):
        q = loc(move(f, p)); d = depth(q); pen = np.maximum(d+.0002, 0)*1e3; tip = loc((chain(f, p)[2][:3]@tail)[None])[0]*1e3; A = R0+p[:3]; gd, gm = gap(q[dist]).min()*1e3, gap(q[mid]).min()*1e3
        e = 3e3*pen.mean()+80*pen.max()**2+.35*(tip[0]-gx)**2+.45*(tip[2]-gn)**2+(2.5*gd**2+.3*gm**2 if how != 'free' else .02*gd**2)+.010*((A[2]+9)-.62*(A[1]+16))**2+.0008*(A[0]-8)**2+.03*p[3]**2
        if how == 'under': e = 3e3*pen.mean()+80*pen.max()**2+.30*(tip[0]-gx)**2+.30*(tip[2]-gn)**2+.45*(tip[1]-gu[0])**2+.6*max(0, gd-1.)**2+.010*((A[2]+9)-.62*(A[1]+16))**2+.0006*(A[0]-20)**2+.02*p[3]**2
        return (e, d.max()*1e3, int((d > .0003).sum()), gd, gm, tip, A) if full else e
    return cost, [(l-R0[k], h-R0[k]) if k < 3 else (l, h) for k, (l, h) in enumerate(LIM)]
def solve(f, it=24, pop=8, polish=True):
    c, b = make(f); x = min((differential_evolution(c, b, maxiter=it, popsize=pop, seed=q, polish=False, tol=1e-7) for q in ((3, 11, 29) if polish else (3,))), key=lambda a: a.fun).x; e = c(x); st = 4.
    while polish and st > .1:                                                              # small careful steps, never uphill
        hit = False
        for k in range(4):
            for g in (st, -st):
                y = x.copy(); y[k] = np.clip(y[k]+g, *b[k]); v = c(y)
                if v < e: x, e, hit = y, v, True
        if not hit: st *= .5
    return x, c(x, True)
if __name__ == '__main__':
    t0 = time.time()
    if len(sys.argv) > 1: cand = [tuple(float(q) for q in sys.argv[1].split(','))]
    else: cand = [(dx, 0., dn) for dn in (-9., -12., -15.) for dx in (-5., -2.)]
    out = []
    for o in cand:
        OFF[:] = np.array(o)*1e-3; dh = depth(loc(hand)).max()*1e3
        if len(cand) > 1: e = [solve(f, 10, 6, False)[1][0] for f in ('index', 'middle', 'ring')]; out.append((sum(e)+400*max(0, dh-.3)**2, o)); print('  phone moved by', o, 'palm/thumb depth %.2f mm' % dh, 'effort', np.round(e, 1))
    if out: OFF[:] = np.array(min(out)[1])*1e-3
    print('phone rests at (x u n) %s mm, palm and thumb: deepest %.2f, gap %.1f mm' % ((OFF*1e3).round(1), max(0, depth(loc(hand)).max()*1e3), gap(loc(hand)).min()*1e3)); res = {}
    old = np.load(os.path.join(D, 'grip.npz')) if os.environ.get('ONLY') else None
    for f in F4:
        x, c = solve(f) if old is None or f in os.environ['ONLY'] else (old[f], make(f)[0](old[f], True)); res[f] = x; print('  %-6s cost %.1f joints at %s deg, spread %.0f | deepest %.2f mm, inside %d | pad gap %.1f, middle gap %.1f | tip %s mm' % (f, c[0], c[6].round(0), x[3], max(c[1], 0), c[2], c[3], c[4], c[5].round(0)))
    np.savez(os.path.join(D, 'grip.npz'), off=OFF, offw=PX*OFF[0]+PU*OFF[1]+PN*OFF[2], **res); print('solved in %.0f s' % (time.time()-t0))
