"""Sews and drapes the ghost's Victorian mourning gown around the sculpted body. System Python (numpy, scipy).
python gown.py  ->  ghost_work/gown.npz      The ghost stands at the origin and faces +Y."""
import os, sys, time, math, hashlib
import numpy as np
from scipy.spatial import cKDTree
D = os.path.dirname(os.path.abspath(__file__)); W_ = os.path.join(D, 'ghost_work'); T0 = time.time(); ONLY = sys.argv[1] if len(sys.argv) > 1 else None; rng = np.random.default_rng(21)
Z = np.load(os.path.join(W_, 'body.npz')); BV, BF, BW, names = Z['posed2'].astype('f8'), Z['F2'], Z['W2'][:, :len(Z['names'])], [str(n) for n in Z['names']]; UVB = Z['uv2']
bn = [str(b) for b in Z['bone_names']]; bh = {b: Z['bone_head'][i].astype('f8') for i, b in enumerate(bn)}; bt = {b: Z['bone_tail'][i].astype('f8') for i, b in enumerate(bn)}
norm = lambda a: a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9); sm = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((np.asarray(x, float)-a)/(b-a), 0, 1))
def normals(V, F):
    n = np.cross(V[F[:, 2]]-V[F[:, 0]], V[F[:, 3]]-V[F[:, 1]]); return norm(np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 4), len(V)) for k in range(3)], 1))
part = lambda *k: BW[:, [i for i, n in enumerate(names) if n.split('.')[0].rstrip('123') in k]].sum(1)
BN = normals(BV, BF); KT = cKDTree(BV)

def edges_of(F):
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]), 1); u, c = np.unique(E, axis=0, return_counts=True); return u, u[c == 1]
def bends(F, n):
    """pairs of points lying straight across a shared point (quad grids)"""
    opp = {}; E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]])
    nb = [[] for _ in range(n)]; u = np.unique(np.sort(E, 1), axis=0)
    for a, b in u: nb[a].append(b); nb[b].append(a)
    return nb

def drape(name, V0, F, pin, grow=.03, steps=50, iters=12, gap=.006, sag=1., bend=.12, body=True, inner=None, anchors=None, seed=1, noise=.0012, extra=None, friction=.0):
    """position-based cloth. `grow`: spare fabric that has to buckle into folds. `inner(X)`: optional petticoat, returns pushed positions."""
    tag = hashlib.md5(V0.astype('f4').tobytes()+np.asarray(pin, 'f4').tobytes()+repr((grow, steps, iters, gap, sag, bend, seed, noise, friction, inner is not None)).encode()).hexdigest(); cf = os.path.join(W_, 'drape_%s.npz' % name)
    if os.path.exists(cf) and (str(np.load(cf)['tag']) == tag or (os.environ.get('TRUST_DRAPE') and np.load(cf)['X'].shape == V0.shape)): print('  %s: already draped' % name); return np.load(cf)['X']
    if ONLY and ONLY != name: return V0
    t0 = time.time(); X = V0.copy(); n = len(X); E, _ = edges_of(F); Sh = np.concatenate([F[:, [0, 2]], F[:, [1, 3]]]); nb = bends(F, n); B = []
    for v in range(n):
        q = nb[v]
        if len(q) == 4:
            d = norm(X[q]-X[v]); c = d@d.T
            for a in range(4):
                b = int(c[a].argmin())
                if b > a and c[a, b] < -.7: B.append((q[a], q[b]))
    B = np.array(B); L = lambda P: np.linalg.norm(V0[P[:, 0]]-V0[P[:, 1]], axis=1)*(1+grow); sets = [(E, L(E), 1.), (Sh, L(Sh), .30), (B, L(B), bend)]; w = 1-np.clip(pin, 0, 1); deg = [np.maximum(np.bincount(P.ravel(), minlength=n), 1)[:, None] for P, _, _ in sets]
    r = np.random.default_rng(seed); X += normals(X, F)*(r.normal(size=n)*noise*w)[:, None]; Ve = np.zeros_like(X); W1 = w[:, None]
    for s in range(steps):
        Y = X.copy(); Ve *= .90; X = X+(Ve+np.array([0, 0, -.00022*sag]))*W1
        for it in range(iters):
            for (P, l, k), dg in zip(sets, deg):
                d = X[P[:, 1]]-X[P[:, 0]]; q = np.maximum(np.sqrt((d*d).sum(1)), 1e-9); c = d*(k*.5*(q-l)/q)[:, None]
                X += np.stack([np.bincount(P[:, 0], c[:, a], n)-np.bincount(P[:, 1], c[:, a], n) for a in range(3)], 1)/dg*1.6*W1
            if anchors is not None:                                              # never stretch away from the seam it hangs from
                a, l = anchors; d = X-X[a]; q = np.maximum(np.linalg.norm(d, axis=1), 1e-9); X -= d*(np.maximum(0, q-l)/q)[:, None]*W1
        if body:
            dd, i = KT.query(X, workers=-1, distance_upper_bound=.09); ok = np.isfinite(dd); i = np.where(ok, i, 0); h = ((X-BV[i])*BN[i]).sum(1); X += BN[i]*(np.where(ok, np.clip(gap-h, 0, .03), 0)*np.minimum(1, w*3))[:, None]
            if friction: X += (Y-X)*(np.where(ok & (h < gap+.004), friction, friction*.25))[:, None]
        if inner is not None: X = Y*0+np.where(W1 > .01, inner(X), X)
        if extra is not None: X = extra(X, W1)
        Ve = np.clip(X-Y, -.012, .012)
    m = np.linalg.norm(X-V0, axis=1); print('  drape %d pts %.0f s, moved %.3f / %.3f m' % (n, time.time()-t0, m.mean(), m.max()), flush=True); np.savez(cf, X=X, tag=tag)
    if ONLY: sys.exit(0)
    return X

def smooth_mesh(V, F, it, hold=None, k=.5):
    n = len(V); E, _ = edges_of(F); dg = np.maximum(np.bincount(E.ravel(), minlength=n), 1)[:, None]; V = V.copy()
    for _ in range(it):
        m = np.stack([np.bincount(E[:, 0], V[E[:, 1], a], n)+np.bincount(E[:, 1], V[E[:, 0], a], n) for a in range(3)], 1)/dg; q = V+(m-V)*k; V = q if hold is None else np.where(hold[:, None], V, q)
    return V
OUT = {}
def save(name, V, F, uv, bone=None, kind='', extra=None):
    """uv: per point (metres or page units); bone: weights matrix (n, len(names))"""
    OUT[name+'_V'] = V.astype('f4'); OUT[name+'_F'] = F.astype('i4'); OUT[name+'_uv'] = np.asarray(uv, 'f4')
    if bone is not None: OUT[name+'_W'] = bone.astype('f4')
    for k, v in (extra or {}).items(): OUT['%s_%s' % (name, k)] = v
def weight_from_body(V): _, i = KT.query(V, workers=-1); return BW[i]
def one_bone(V, spec):
    w = np.zeros((len(V), len(names)), 'f4')
    for b, x in spec.items(): w[:, names.index(b)] = x
    return w
def grid(nr, nc, wrap): return np.array([(r*nc+c, r*nc+(c+1) % nc, (r+1)*nc+(c+1) % nc, (r+1)*nc+c) for r in range(nr-1) for c in range(nc if wrap else nc-1)])

# ---------------------------------------------------------------- measure the body
arms = part('arm', 'fore', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky'); core = arms < .30
zs = np.linspace(bh['hips'][2]-.02, bt['spine'][2]+.03, 40); per = []
def ring_at(z, tol=.007):
    p = BV[core & (np.abs(BV[:, 2]-z) < tol)]; c = np.array([(p[:, 0].min()+p[:, 0].max())/2, (p[:, 1].min()+p[:, 1].max())/2]); return p, c
for z in zs: p, c = ring_at(z); per.append((np.ptp(p[:, 0])+np.ptp(p[:, 1])))
ZW = float(zs[int(np.argmin(per))]); p, CW = ring_at(ZW); RX, RY = np.ptp(p[:, 0])/2, np.ptp(p[:, 1])/2; print('waist z %.2f radii %.3f %.3f' % (ZW, RX, RY))

# ---------------------------------------------------------------- bodice and sleeves
def along(b): a, c = bh[b], bt[b]; return ((BV-a)@(c-a))/((c-a)@(c-a))
tf = np.where(BV[:, 0] < 0, along('fore.L'), along('fore.R')); ta = np.where(BV[:, 0] < 0, along('arm.L'), along('arm.R')); lim = np.where(BV[:, 0] < 0, .80, .93)
keep = (part('hand', 'thumb', 'index', 'middle', 'ring', 'pinky') < .5) & ~((arms > .5) & (part('fore') > .5) & (tf > lim)) & (part('neck', 'head') < .52) & ((arms > .4) | (BV[:, 2] > ZW-.045))
Fk = BF[keep[BF].all(1)]; ids, inv = np.unique(Fk, return_inverse=True); Fb = inv.reshape(-1, 4); V = BV[ids]; uvb = UVB[keep[BF].all(1)]; w = BW[ids]; n = len(V)
a_ = arms[ids]; off = .0105+.0050*a_+.020*np.exp(-((ta[ids]-.10)/.16)**2)*a_*(part('fore')[ids] < .3)+.006*(1-a_)*np.exp(-((V[:, 2]-(ZW+.16))/.07)**2)
V1 = V+BN[ids]*off[:, None]; _, bd = edges_of(Fb); edge = np.zeros(n, bool); edge[bd.ravel()] = True; V1 = smooth_mesh(V1, Fb, 34, edge); V1 = smooth_mesh(V1, Fb, 6)
def outside(X, g):
    _, i = KT.query(X, workers=-1); h = ((X-BV[i])*BN[i]).sum(1); return X+BN[i]*np.clip(g-h, 0, .05)[:, None]
V1 = outside(V1, .0065); lv = np.where(edge, 0, 99); E, _ = edges_of(Fb)
for r in range(1, 5): m = np.minimum(np.where(lv[E[:, 0]] == r-1, r, 99), 99); np.minimum.at(lv, E[:, 1], m); m = np.where(lv[E[:, 1]] == r-1, r, 99); np.minimum.at(lv, E[:, 0], m)
waist_or_neck = edge & (a_ < .4); pin = np.where(waist_or_neck, 1., np.where(edge, .35, 0.)); pin = np.maximum(pin, np.where((lv < 3) & (a_ < .4), .8, 0))
print('bodice', n); V2 = drape('bodice', V1, Fb, pin, grow=.030, steps=46, gap=.0062, sag=.30, bend=.10, noise=.0016, friction=.55); save('bodice', V2, Fb, np.zeros((n, 2)), w, extra={'pageuv': uvb.astype('f4')})
NB = normals(V2, Fb); KB = cKDTree(V2)
# jet buttons down the front
def front_at(z, x=0.): s = np.nonzero((np.abs(V2[:, 2]-z) < .012) & (V2[:, 1] > CW[1]) & (a_ < .3))[0]; i = s[np.abs(V2[s, 0]-x-CW[0]*0).argmin()]; return V2[i], NB[i]
zt = V2[(a_ < .3) & (np.abs(V2[:, 0]) < .03) & (V2[:, 1] > CW[1]), 2].max(); bz = np.arange(ZW-.02, zt-.012, .0315); bt_ = [front_at(z) for z in bz]; OUT['buttons_P'] = np.array([p+n_*.0015 for p, n_ in bt_]); OUT['buttons_N'] = np.array([n_ for _, n_ in bt_])

# ---------------------------------------------------------------- skirts
def body_ring(th, z): return CW+np.stack([RX*np.sin(th), RY*np.cos(th)], 1)
def folds(th, n0, n1, k, seed):
    r = np.random.default_rng(seed); f = np.zeros_like(th)
    for _ in range(k): f += r.uniform(.6, 1.)*np.sin(r.integers(n0, n1)*th+r.uniform(0, 6.28))
    f /= np.abs(f).max(); return np.sign(f)*np.abs(f)**.78
def skirt(name, nr, nc, L, hem, amp, nf, seed, lift=.018, swag=0., grow=.018, steps=60, power=1.65, top=0.):
    th = np.linspace(0, 2*np.pi, nc, endpoint=False); s = np.linspace(0, 1, nr)[:, None]; front = .5+.5*np.cos(th); back = 1-front
    R_h = hem[0]*front**1.2+hem[1]*back**1.2+(hem[2]-(hem[0]+hem[1])/2)*np.abs(np.sin(th))**2; dirx, diry = np.sin(th), np.cos(th); rw = np.hypot(RX*dirx, RY*diry)+lift
    len_ = L(th) if callable(L) else np.full(nc, L); full = len_.max(); z = ZW+top-s*len_; sd = (ZW+top-z)/(ZW-.08); prof = 1-(1-np.clip(sd, 0, 1))**power; R0 = rw+(R_h-rw)*prof+.030*back**3*np.exp(-((sd-.13)/.10)**2)       # a hint of bustle at the back
    f = folds(th, *nf, seed); g = folds(th, nf[1], nf[1]*2, 7, seed+1); A = amp*(.16+.84*sm(0, .75, sd))*(.62+.38*back); R = R0+A*(f+.32*g*s)
    if swag: R = R+swag*np.sin(2*np.pi*(s*5.2+1.15*(1-np.cos(np.clip(np.where(th > np.pi, th-2*np.pi, th), -1.9, 1.9)))))*np.exp(-(np.where(th > np.pi, th-2*np.pi, th)/1.25)**4)*sm(.02, .2, s)*sm(1.02, .85, s)
    X = np.stack([CW[0]+R*dirx, CW[1]+R*diry-.02*sd*back, z+0*R], -1).reshape(-1, 3); F = grid(nr, nc, True)[:, ::-1]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X.reshape(nr, nc, 3)[-1], axis=0), axis=1))]; wid = arc[-1]*(1+1/nc)*(1+grow); uv = np.stack([np.tile(arc*(1+grow), nr), np.repeat((1-s[:, 0])*full, nc)], 1)
    pin = np.zeros(nr*nc); pin[:nc] = 1; pin[nc:2*nc] = .8; g3 = X.reshape(nr, nc, 3); seg = np.linalg.norm(np.diff(g3, axis=0), axis=2); ln = np.vstack([np.zeros(nc), np.cumsum(seg, 0)])*(1+grow*.8); anc = np.tile(np.arange(nc), nr)
    def petticoat(P):
        d = P[:, :2]-CW; q = np.hypot(d[:, 0], d[:, 1]); t = np.arctan2(d[:, 0], d[:, 1]); sdp = np.clip((ZW+top-P[:, 2])/(ZW-.08), 0, 1); fr = .5+.5*np.cos(t); bk = 1-fr; rh = hem[0]*fr**1.2+hem[1]*bk**1.2+(hem[2]-(hem[0]+hem[1])/2)*np.sin(t)**2; r0 = np.hypot(RX*np.sin(t), RY*np.cos(t))+lift; m = (r0+(rh-r0)*(1-(1-sdp)**power))*.86-amp*.5
        k = np.maximum(1, m/np.maximum(q, 1e-6)); P = P.copy(); P[:, :2] = CW+d*k[:, None]; return P
    print(name, nr*nc); X = drape(name, X, F, pin, grow=grow, steps=steps, iters=10, gap=.010, sag=1.2, bend=.10, inner=petticoat, anchors=(anc, ln.ravel()), seed=seed, noise=.0010)
    save(name, X, F, uv, one_bone(X, {'hips': 1.}), extra={'dim': np.array([wid, full, nr, nc])}); return X.reshape(nr, nc, 3), th
SK, th = skirt('skirt', 176, 420, ZW-.075, (.330, .520, .345), .038, (15, 34, 9), 3)
OV, tho = skirt('overskirt', 104, 380, lambda t: .40+.27*(1-np.cos(t))/2+.05*np.sin(3*t+1)+.03*np.sin(7*t), (.372, .565, .392), .030, (11, 26, 8), 8, lift=.026, swag=.012, grow=.024, top=.004)

# ---------------------------------------------------------------- ruffles, collar, cuffs
def ruffle(name, curve, out, down, h, waves, amp, nr=9, rep=5, seed=0, flare=.35, bone=None, close=True, gather=2.3):
    """gathered strip sewn along `curve` (m,3); `out` outward directions; `down` hanging direction"""
    r = np.random.default_rng(seed); m = len(curve); nc = m*rep; t = np.arange(nc)/nc*m; i = np.floor(t).astype(int); f = (t-i)[:, None]; g = lambda a: a[i % m]*(1-f)+a[(i+1) % m]*f; C, O, Dn = g(curve), norm(g(out)), norm(g(down)); T = norm(np.roll(C, -1, 0)-np.roll(C, 1, 0))
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; ph = 2*np.pi*waves*seg/seg[-1]+.9*np.sin(np.linspace(0, 60, nc)+seed)+1.3*np.interp(np.arange(nc), np.linspace(0, nc, 40), r.normal(0, 1, 40)); hh = h*(1+.10*np.interp(np.arange(nc), np.linspace(0, nc, 60), r.normal(0, 1, 60))); rows = []
    for k in range(nr): v = k/(nr-1); a = amp*(.12+.88*v**.8); rows.append(C+O*(.004+a*(1+np.sin(ph))+flare*hh*v**1.5)[:, None]+Dn*(hh*v)[:, None]+T*(a*.75*np.sin(2*ph+.4))[:, None])
    X = np.concatenate(rows); F = grid(nr, nc, close); uv = np.stack([np.tile(seg*gather, nr), np.repeat(1-np.linspace(0, 1, nr), nc)*h], 1); save(name, X, F, uv, bone(X) if bone else one_bone(X, {'hips': 1.}), extra={'dim': np.array([seg[-1]*gather, h, nr, nc])}); return X
def rowcurve(G, r): c = G[r]; o = c.copy(); o[:, :2] -= CW; o[:, 2] = 0; return c, norm(o)
dn = lambda n: np.tile([0, 0, -1.], (n, 1))
c, o = rowcurve(OV, 97); ruffle('ruffle1', c, o, dn(len(c)), .085, 104, .0095, rep=8, seed=1)
c, o = rowcurve(SK, 104); ruffle('ruffle2', c+o*.004, o, dn(len(c)), .110, 112, .0105, rep=7, seed=2, flare=.22); c, o = rowcurve(SK, 140); ruffle('ruffle3', c+o*.004, o, dn(len(c)), .120, 118, .0115, rep=7, seed=3, flare=.20)
# belt
tb = np.linspace(0, 2*np.pi, 180, endpoint=False); rows = []
for k in range(7): v = k/6; q = CW+np.stack([(RX+.021+.003*np.sin(np.pi*v))*np.sin(tb), (RY+.021+.003*np.sin(np.pi*v))*np.cos(tb)], 1); rows.append(np.c_[q, np.full(180, ZW+.020-.040*v)-.010*np.cos(tb)*(v-.2)])
X = np.concatenate(rows); save('belt', X, grid(7, 180, True)[:, ::-1], np.stack([np.tile(tb*(RX+RY)/2, 7), np.repeat(np.linspace(.04, 0, 7), 180)], 1), one_bone(X, {'hips': .5, 'spine': .5}))
# stand-up collar measured from the neck itself
na, nt = bh['neck'], bt['neck']; ax = norm(nt-na); ex = norm(np.cross([0, 1., 0], ax)); ey = np.cross(ax, ex); nk = np.nonzero((part('neck', 'head', 'chest', 'clav') > .8))[0]; q = BV[nk]-na; hz = q@ax; qa = np.arctan2(q@ex, q@ey); qr = np.hypot(q@ex, q@ey); tc = np.linspace(-np.pi, np.pi, 160, endpoint=False)
def neck_r(h):
    s = np.abs(hz-h) < .007; r = np.array([np.max(np.r_[qr[s][np.abs((qa[s]-t+np.pi) % (2*np.pi)-np.pi) < .10], .035]) for t in tc]); k = np.hanning(13); k /= k.sum(); return np.convolve(np.r_[r[-12:], r, r[:12]], k, 'same')[12:-12]
h0, h1 = .012, .058; rows = []; NRC = 12
for k in range(NRC): v = k/(NRC-1); h = h0+(h1-h0)*v; r = np.minimum(neck_r(h), .095)+.0055+.006*v**2; rows.append(na+ax*h+np.outer(r*np.sin(tc), ex)+np.outer(r*np.cos(tc), ey))
CO = np.array(rows); wc = lambda X: one_bone(X, {'neck': .7, 'chest': .3}); save('collar', CO.reshape(-1, 3), grid(NRC, 160, True), np.stack([np.tile(tc*.06, NRC), np.repeat(np.linspace(0, .046, NRC), 160)], 1), wc(CO.reshape(-1, 3)))
rad = norm(CO[-1]-(na+ax*h1)); ruffle('lace_neck', CO[-1], rad, np.tile(ax, (160, 1))*.55+rad*.35, .019, 44, .0026, rep=9, seed=4, flare=.12, bone=wc, gather=1.8)
Xl = ruffle('lace_neck2', CO[0]+rad*.002, rad, -np.tile(ax, (160, 1))*.75+rad*.6, .048, 34, .0030, rep=8, seed=9, flare=.30, bone=wc, gather=1.6)
nr_, nc_ = 9, 160*8; vv = np.repeat(np.linspace(0, 1, nr_), nc_)[:, None]; _, i = KB.query(Xl); i2 = KB.query(Xl, k=12)[1]; pb, nn = V2[i2].mean(1), norm(NB[i2].mean(1)); h = ((Xl-pb)*nn).sum(1)[:, None]; flat_ = Xl-nn*h+nn*(.0045+.0032*(1+np.sin(np.tile(np.arange(nc_), nr_)*2*np.pi*34/nc_+2*np.sin(np.arange(nc_*nr_)*.004)))[:, None]*vv); OUT['lace_neck2_V'] = (Xl+(flat_-Xl)*sm(.05, .35, vv)).astype('f4')
# torn lace at the wrists
for k, lm in (('L', .80), ('R', .93)):
    a, b = bh['fore.'+k], bt['fore.'+k]; d = norm(b-a); e1 = norm(np.cross(d, [0, 1., .2])); e2 = np.cross(d, e1); s = np.nonzero((a_ > .5) & ((V2[:, 0] < 0) == (k == 'L')) & (np.abs(((V2-a)@d)/np.linalg.norm(b-a)-(lm-.03)) < .035))[0]; c0 = V2[s].mean(0); p = V2[s]-c0; pa = np.arctan2(p@e2, p@e1); pr = np.hypot(p@e1, p@e2); tt = np.linspace(-np.pi, np.pi, 72, endpoint=False); rr = np.array([pr[np.abs((pa-t+np.pi) % (2*np.pi)-np.pi) < .35].mean() for t in tt]); rr = np.convolve(np.r_[rr[-6:], rr, rr[:6]], np.ones(7)/7, 'same')[6:-6]
    o = np.outer(np.cos(tt), e1)+np.outer(np.sin(tt), e2); c = c0+o*(rr-.001)[:, None]; hang = norm(d*.55+np.array([0, 0, -.62])); ruffle('lace_wrist'+k, c, o, np.tile(hang, (72, 1)), .078 if k == 'L' else .062, 26, .0060, rep=7, seed=5 if k == 'L' else 6, flare=.30, bone=lambda X, k=k: one_bone(X, {'fore.'+k: 1.}), gather=1.9)

# ---------------------------------------------------------------- torn strips and loose threads
SV, SF, SU, SB = [], [], [], []; nb0 = 0
src = [(p, n_, w_, 'top') for p, n_, w_ in zip(V2, NB, w)]; tl = np.where(V2[:, 0] < 0, along('fore.L')[ids], along('fore.R')[ids]); pick = [i for i in range(n) if part('fore')[ids][i] > .6 and .05 < tl[i] < .8 and NB[i, 2] < .1]
low = OV[97:103].reshape(-1, 3); lown = np.concatenate([rowcurve(OV, r)[1] for r in range(97, 103)])
for k in range(64):
    if k < 9: i = rng.choice(pick); p, nn, bw = V2[i], NB[i], w[i]; L_, wd = rng.uniform(.08, .26), rng.uniform(.010, .024)
    else: i = rng.integers(len(low)); p, nn, bw = low[i], lown[i], one_bone(low[:1], {'hips': 1.})[0]; L_, wd = rng.uniform(.18, .66), rng.uniform(.014, .052)
    L_ = min(L_, p[2]-.05); t = norm(np.cross(nn, [0, 0, 1.])); m, c_ = 26, 7; ph = rng.uniform(0, 6.3); tw = rng.uniform(-1.3, 1.3); dr = nn*[1, 1, 0]*rng.uniform(.01, .07); rows = []
    for a in range(m):
        f = a/(m-1); q = p+nn*.007+np.array([0, 0, -L_*f])+dr*np.sin(f*2.4)+t*(.022*np.sin(f*6+ph)*f); rot = tw*f**1.4+.5*np.sin(f*5+ph)*f; tt = t*np.cos(rot)+nn*np.sin(rot); cu = nn*np.cos(rot)-t*np.sin(rot); x = np.linspace(-.5, .5, c_); rows.append(q+np.outer(x*wd*(1-.30*f), tt)+np.outer(np.cos(x*np.pi)*wd*.16*np.sin(f*4+ph)+.004*np.sin(x*9+f*11+ph), cu))
    R_ = np.concatenate(rows); g = grid(m, c_, False); SF.append(g+nb0); SV.append(R_); x0, y0 = rng.uniform(0, 3), rng.uniform(0, 3); SU.append(np.stack([np.tile(np.linspace(0, 1, c_), m), np.repeat(np.linspace(1, 0, m), c_)], 1)*[1, 1]+[k, 0]); SB.append(np.tile(bw, (m*c_, 1))); nb0 += len(R_)
save('strips', np.concatenate(SV), np.concatenate(SF), np.concatenate(SU), np.concatenate(SB))
def threads():
    P, B = [], []; hems = [(SK[r].copy(), 'hips') for r in (168, 172, 175)]+[(OV[r].copy(), 'hips') for r in (96, 100, 103)]
    for k in range(1500):
        C, b = hems[rng.integers(len(hems))]; p = C[rng.integers(len(C))]+rng.normal(0, .004, 3); L_ = min(rng.gamma(2., .022), .16); m = 9; d = rng.normal(0, .35, 3)*[1, 1, .2]; pts = [p]
        for a in range(1, m): d = d*.8+rng.normal(0, .10, 3); pts.append(pts[-1]+norm(np.array([0, 0, -1.])+d)*L_/(m-1))
        P.append(pts)
    return np.array(P)
OUT['threads'] = threads().astype('f4'); OUT['waist'] = np.array([CW[0], CW[1], ZW, RX, RY]); OUT['names'] = np.array(names)
np.savez(os.path.join(W_, 'gown.npz'), **OUT); print('GOWN saved, points', sum(len(v) for k, v in OUT.items() if k.endswith('_V')), '%.0f s' % (time.time()-T0))
