"""Grows the ghost's long wet hair, brows and lashes. System Python.  python hair.py -> ghost_work/hair.npz
Locks are simulated as hanging chains that slide over the head, collar and shoulders, then each lock is filled with strands that stick together."""
import os, time, math
import numpy as np
from scipy.spatial import cKDTree
D = os.path.dirname(os.path.abspath(__file__)); W_ = os.path.join(D, 'ghost_work'); T0 = time.time(); rng = np.random.default_rng(5)
Z = np.load(os.path.join(W_, 'body.npz')); G = np.load(os.path.join(W_, 'gown.npz')); S = float(Z['scale']); names = [str(n) for n in Z['names']]
V, F, R = Z['posed2'].astype('f8'), Z['F2'], Z['V2'].astype('f8')/S-[0, 0, .006]; W = Z['W2'][:, :len(names)]
norm = lambda a: a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9); sm = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((np.asarray(x, float)-a)/(b-a), 0, 1))
def normals(V, F): n = np.cross(V[F[:, 2]]-V[F[:, 0]], V[F[:, 3]]-V[F[:, 1]]); return norm(np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 4), len(V)) for k in range(3)], 1))
N = normals(V, F); hw = W[:, names.index('head')]+W[:, names.index('neck')]
eyes = Z['eyes'].astype('f8'); E0 = eyes.mean(0)

# ---------------------------------------------------------------- where hair grows (measured on the unposed head)
C = np.array([0, -.025, 1.555]); q = R-C; az = np.degrees(np.arctan2(np.abs(q[:, 0]), -q[:, 1])); el = np.degrees(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])))
line = np.interp(az, [0, 18, 40, 55, 68, 84, 100, 112, 140, 180], [33, 34, 39, 33, 19, -3, -14, -30, -41, -44])+1.6*np.sin(az*.5+3*q[:, 0]/.05)
ear = np.linalg.norm((R-np.array([0, -.012, 1.505]))*[0, 1, 1], axis=1) < .036; scalp = (el > line) & (R[:, 2] > 1.40) & ~(ear & (np.abs(R[:, 0]) > .070)) & (hw > .9)
fs = F[scalp[F].all(1)]; T = np.concatenate([fs[:, [0, 1, 2]], fs[:, [0, 2, 3]]]); ar = np.linalg.norm(np.cross(V[T[:, 1]]-V[T[:, 0]], V[T[:, 2]]-V[T[:, 0]]), axis=1); print('scalp area %.0f cm2' % (ar.sum()/2*1e4))
def sample(n, r=rng, weight=None):
    p = ar if weight is None else ar*weight(R[T].mean(1)); i = r.choice(len(T), n, p=p/p.sum()); u, v = r.random(n), r.random(n); f = u+v > 1; u[f], v[f] = 1-u[f], 1-v[f]; b = np.stack([1-u-v, u, v], 1)[:, :, None]; t = T[i]; return (V[t]*b).sum(1), norm((N[t]*b).sum(1)), (R[t]*b).sum(1)

# ---------------------------------------------------------------- what it hangs over
sel = np.nonzero((hw > .25) & (V[:, 2] > .3))[0]; obs = [(V[sel], N[sel])]
for k in ('bodice',): v = G[k+'_V'].astype('f8'); obs.append((v, normals(v, G[k+'_F'])))
OP, ON = np.concatenate([a for a, _ in obs]), np.concatenate([b for _, b in obs]); up = (V[sel].mean(0)); KO = cKDTree(OP)
# lace and collar are thin sheets: make their normals point away from the neck
axis = np.array([up[0], up[1]]); m = np.zeros(len(OP), bool); o = np.c_[OP[m][:, :2]-axis, np.zeros(m.sum())]; ON[m] = norm(np.where((ON[m]*o).sum(1)[:, None] < 0, -ON[m], ON[m])+.4*norm(o))

def simulate(P0, N0, comb, L, K=38, steps=170, layer=None, stick=0., face=None, grip=.55):
    n = len(P0); l = (L/(K-1))[:, None]; layer = np.full(n, .003) if layer is None else layer; P = np.zeros((n, K, 3)); P[:, 0] = P0; d = norm(comb+N0*.30)
    for j in range(1, K): P[:, j] = P[:, j-1]+d*l; nr = KO.query(P[:, j])[1]; h = ((P[:, j]-OP[nr])*ON[nr]).sum(1); P[:, j] += ON[nr]*np.clip(layer-h, 0, .05)[:, None]*(np.linalg.norm(P[:, j]-OP[nr], axis=1) < .06)[:, None]; d = norm(.86*d+.14*norm(comb*.5+np.array([0, 0, -1.]))+.0*N0)
    Q = P.copy(); s = np.linspace(0, 1, K)[None, :, None]
    for t in range(steps):
        vel = (P-Q)*.86; Q = P.copy(); P = P+np.clip(vel, -.02, .02)+np.array([0, 0, -.0011]); P[:, 0] = P0; P[:, 1] = P0+norm(comb*.8+N0*.45)*l
        for it in range(3):
            for j in range(1, K): e = P[:, j]-P[:, j-1]; P[:, j] = P[:, j-1]+e*(l/np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9))
            X = P.reshape(-1, 3); dd, i = KO.query(X, workers=-1, distance_upper_bound=.07); ok = np.isfinite(dd); i = np.where(ok, i, 0); h = ((X-OP[i])*ON[i]).sum(1); lay = np.repeat(layer, K); push = np.where(ok & (h > -.05), np.clip(lay-h, 0, .03), 0); X = X+ON[i]*push[:, None]; hit = ok & (h < lay+.002)
            if stick: pull = np.where(ok & (h > lay) & (h < lay+.030), (h-lay)*stick, 0); X = X-ON[i]*pull[:, None]; hit |= ok & (h < lay+.012)
            P = X.reshape(n, K, 3); P[:, 0] = P0
        fr = np.where(hit, grip if not stick else .80, 0).reshape(n, K, 1); P = P+(Q-P)*fr*(t < steps-12)
        P[:, 1:-1] = P[:, 1:-1]*.90+.05*(P[:, 2:]+P[:, :-2])                     # hair does not kink
    return P

def comb_dir(P, Nn, Rr, spread=1.):
    side = np.where(np.abs(Rr[:, 0]) < .004, rng.choice([-1, 1], len(P)), np.sign(Rr[:, 0])); side = -side            # the ghost faces +Y, so x is mirrored
    b = sm(-.09, .06, Rr[:, 1]); v = np.stack([side*(1.1-.5*b), .10-.95*b, -.35-.5*b], 1); v += rng.normal(0, .12*spread, v.shape); return norm(v-Nn*(v*Nn).sum(1)[:, None])

# ---- main curtain of locks
nl = 700; P0, N0, R0 = sample(nl); cd = comb_dir(P0, N0, R0); L = rng.normal(.63, .115, nl)*(1-.10*sm(.0, -.10, R0[:, 1])); layer = .0025+.0125*rng.random(nl)**1.4*sm(1.44, 1.60, R0[:, 2])
A = simulate(P0, N0, cd, np.clip(L, .40, .86), layer=layer, steps=230, grip=.16); print('curtain %.0f s' % (time.time()-T0))
# ---- keep the face readable: push most of the curtain out of the way, sideways round the cheek
def part_face(A, amount=1.):
    c = E0+np.array([0, .02, -.035]); d = A-c; w = np.exp(-np.abs(d[..., 0]/.047)**4)*np.exp(-np.abs((d[..., 2]+.015)/.105)**4)*(d[..., 1] > .015); s = np.where(np.median(A[:, 4:14, 0], axis=1) >= c[0], 1., -1.)[:, None]; tgt = c[0]+s*(.047+.010*np.abs(np.sin(np.arange(len(A))*2.3)))[:, None]; B = A.copy(); B[..., 0] += (tgt-A[..., 0])*np.minimum(1, w*1.25)*amount
    for _ in range(6): B[:, 1:-1] = .5*B[:, 1:-1]+.25*(B[:, 2:]+B[:, :-2])
    return B
A = part_face(A)
# ---- wet locks are not ruler-straight: every one gets its own slow wave
s_ = np.linspace(0, 1, A.shape[1])[None]*np.linalg.norm(np.diff(A, axis=1), axis=2).sum(1)[:, None]; tn = norm(np.gradient(A, axis=1)); sd = norm(np.cross(tn, np.array([0, 1., .02]))); bk = np.cross(tn, sd); am = (rng.uniform(.0015, .0068, nl)[:, None])*sm(.03, .22, s_); k1, k2 = rng.uniform(34, 64, (nl, 1)), rng.uniform(70, 120, (nl, 1)); f1, f2 = rng.uniform(0, 6.28, (nl, 1)), rng.uniform(0, 6.28, (nl, 1))
A = A+sd*(am*(np.sin(k1*s_+f1)+.35*np.sin(k2*s_+f2)))[..., None]+bk*(am*.55*np.cos(k1*s_+f2))[..., None]; A = part_face(A, .8)
tipz, lat = A[:, -1, 2], np.abs(A[:, -1, 0]-E0[0]); print('locks ending on top of a shoulder: %d of %d' % (((tipz > 1.40) & (lat > .10)).sum(), nl)); A = A[~((tipz > 1.40) & (lat > .10))]                # stubby ones that would stick out sideways are left out
# ---- thin wet strings across the face
nf = 17; K_ = 38; hv = np.nonzero((W[:, names.index('head')] > .5) & (N[:, 1] > .02))[0]; st = .0012
gx, gz = np.arange(-.10, .10, st)+E0[0], np.arange(E0[2]-.20, E0[2]+.16, st); D_ = np.full((len(gz), len(gx)), -np.inf); a, b = np.round((V[hv, 0]-gx[0])/st).astype(int), np.round((V[hv, 2]-gz[0])/st).astype(int); ok = (a >= 0) & (a < len(gx)) & (b >= 0) & (b < len(gz)); np.maximum.at(D_, (b[ok], a[ok]), V[hv[ok], 1])
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
known = np.isfinite(D_); zz, xx = np.nonzero(known); mg = np.mgrid[0:len(gz), 0:len(gx)]; DM = griddata((zz, xx), D_[known], (mg[0], mg[1]), 'linear', fill_value=-1.); DM = gaussian_filter(np.where(DM > -.5, DM, V[hv, 1].min()), .8)        # how far forward the face is, seen from the front
front = lambda r: np.exp(-(r[:, 0]/.036)**2)*(r[:, 1] < -.070)*(r[:, 2] > 1.605); P1, N1, R1 = sample(260, weight=front); Bf = []
for k in range(260):
    if len(Bf) == nf: break
    p = P1[k]; tgt = E0[0]+rng.uniform(-.050, .050); ends = rng.uniform(.10, .40); z = np.arange(p[2], p[2]-ends-.03, -.001); s = np.clip((p[2]-z)/.10, 0, 1); x = p[0]+(tgt-p[0])*sm(0, 1, s)+.0022*np.sin((p[2]-z)*rng.uniform(28, 60)+k)+.0008*np.sin((p[2]-z)*150+k*2)
    at_eye = x[np.abs(z-E0[2]).argmin()]; near = np.abs(at_eye-eyes[:, 0]); 
    if near[0] < .0085 or (near[1] < .0085 and rng.random() < .55): continue                              # leave one eye clear
    ix, iz = np.clip(((x-gx[0])/st), 0, len(gx)-1.01), np.clip(((z-gz[0])/st), 0, len(gz)-1.01); y = np.empty(len(z)); cur = p[1]
    for m_ in range(len(z)):                                                                              # touches the skin where it can, bridges hollows under light tension
        sf = DM[int(iz[m_]), int(ix[m_])]+.0011 if z[m_] > gz[0] else -9.; cur = max(sf, cur-(.00042 if z[m_] > E0[2]-.10 else .00006)); y[m_] = cur
    y = np.convolve(np.r_[np.full(6, y[0]), y, np.full(6, y[-1])], np.ones(13)/13, 'same')[6:-6]; y[0] = p[1]; q_ = np.c_[x, y, z]; ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q_, axis=0), axis=1))]; u_ = np.linspace(0, ln[-1], K_); Bf.append(np.stack([np.interp(u_, ln, q_[:, c]) for c in range(3)], 1))
Bf = np.array(Bf); print('face strings', len(Bf))
# ---- fill the locks
def fill(A, count, root, tip, wave, keep_len=(.72, 1.05), seed=0, flat=.55, K2=40, sub=3, sel_scalp=True, stray=.0):
    r = np.random.default_rng(seed); n, K, _ = A.shape; t = np.linspace(0, 1, K2); idx = t*(K-1); i0 = np.minimum(idx.astype(int), K-2); f = (idx-i0)[None, :, None]; g = A[:, i0]*(1-f)+A[:, i0+1]*f; out, rad, gid = [], [], []; Tn = norm(np.gradient(g, axis=1)); ref = norm(np.cross(Tn, [0, 0, 1.])+1e-6); bi = np.cross(Tn, ref)
    subc = r.normal(0, 1, (n, sub, 2)); subp = r.uniform(0, 6.28, (n, sub))
    for c in range(count):
        a = r.uniform(0, 2*np.pi, n); q = np.sqrt(r.random(n)); o = np.stack([np.cos(a)*q, np.sin(a)*q*flat], 1); k = r.integers(0, sub, n); sc = subc[np.arange(n), k]; sp = subp[np.arange(n), k][:, None]
        prof = (root*(1-t)**1.25+tip+.55*root*np.exp(-((t-.10)/.12)**2))[None, :]; split = (.0060*t**1.5)[None, :]; w1 = wave*(np.sin(t*9.+sp)+.5*np.sin(t*21+sp*2.1))*t**.6; w2 = wave*(np.cos(t*8.+sp*1.7)+.5*np.cos(t*19+sp))*t**.6; mic = r.normal(0, .00033, (n, K2, 2)).cumsum(1)*t[None, :, None]**.5*(1+stray*8*(r.random(n) < .05)[:, None, None])
        x = o[:, :1]*prof+sc[:, :1]*split+w1+mic[..., 0]; y = o[:, 1:]*prof+sc[:, 1:]*split*.6+w2*.6+mic[..., 1]; P = g+ref*x[..., None]+bi*y[..., None]; le = r.uniform(*keep_len, n)[:, None]
        if (le < 1).any():                                                              # cut to its own length by re-sampling along the strand
            u = np.clip(t[None, :]*np.minimum(le, 1)*(K2-1), 0, K2-1.001); j = u.astype(int); fr = (u-j)[..., None]; P = np.take_along_axis(P, j[..., None], 1)*(1-fr)+np.take_along_axis(P, (j+1)[..., None], 1)*fr
        out.append(P); rad.append(np.broadcast_to((1-.72*t**2)[None, :], (n, K2))); gid.append(np.arange(n))
    return np.concatenate(out), np.concatenate(rad), np.concatenate(gid)
def lift(P, g):
    """keep every strand just outside skin and cloth"""
    X = P.reshape(-1, 3); dd, i = KO.query(X, workers=-1, distance_upper_bound=.03); ok = np.isfinite(dd); i = np.where(ok, i, 0); h = ((X-OP[i])*ON[i]).sum(1); K = P.shape[1]; root = np.tile(np.arange(K), len(P)) < 1; return (X+ON[i]*np.where(ok & (h > -.03) & ~root, np.clip(g-h, 0, .02), 0)[:, None]).reshape(P.shape)
H1, r1, _ = fill(A, 38, .0046, .0004, .0021, (.62, 1.05), seed=1, stray=1.); H1 = lift(H1, .0009); H2, r2, _ = fill(Bf, 16, .0008, .0002, .00025, (.80, 1.02), seed=2, flat=.4, sub=2); H2 = lift(H2, .00035)
Ps, Ns, Rs = sample(650); cs = comb_dir(Ps, Ns, Rs, 2.2); Lf = rng.uniform(.16, .64, 650); As = part_face(simulate(Ps, Ns, cs, Lf, layer=.003+.016*rng.random(650)*sm(.10, .5, Lf), steps=110, grip=.2)); fly = fill(As, 1, 0, 0, .004, seed=3)[0]; tq = np.linalg.norm(np.diff(fly, axis=1), axis=2).sum(1)/np.linalg.norm(fly[:, -1]-fly[:, 0], axis=1); good = (tq < 1.22) & (fly[..., 2].max(1)-fly[:, 0, 2] < .007); good &= ~((fly[:, -1, 2] > 1.38) & (np.abs(fly[:, -1, 0]-E0[0]) > .11)); fly = fly[good]; print('strands', len(H1), len(H2), len(fly), 'knotted ones dropped', (~good).sum())

# ---------------------------------------------------------------- brows and lashes on the full-detail face
V3, F3, R3, uv3 = Z['posed3'].astype('f8'), Z['F3'], Z['V3'].astype('f8')/S-[0, 0, .006], Z['uv3']; hd = R3[:, 2] > 1.40; keepf = hd[F3].all(1); F3, uv3 = F3[keepf], uv3[keepf]; N3 = normals(V3, F3)
fr = np.nonzero(hd & (R3[:, 1] < -.10) & (R3[:, 2] > 1.53) & (R3[:, 2] < 1.58))[0]; KB = cKDTree(R3[fr][:, [0, 2]]); brow, lash = [], []
for s in (1, -1):
    for k in range(190):
        t = rng.random()**.9; x = .0125+.0375*t; z = 1.5530+.0088*np.sin(np.pi*min(1, t*.78+.10))-.0040*max(0, t-.72)/.28+rng.normal(0, .0016*(1-.6*t)); i = fr[KB.query([s*x, z])[1]]; p, n = V3[i], N3[i]
        if rng.random() < .30: continue
        d = np.array([-s*(.55+.5*t), 0, .75-1.05*t]); d = norm(d+rng.normal(0, .16, 3)); d = norm(d-n*(d@n)); L_ = rng.uniform(.0050, .0090)*(1-.25*t); u = np.linspace(0, 1, 6)[:, None]; brow.append(p+d*L_*u+n*(.0011*np.sin(u*2.4))+np.array([0, 0, -.0012])*u**2)
page = uv3.mean(1); pf = page-np.floor(page); socket = (pf[:, 0] > .76) & (pf[:, 1] < .36) & (np.floor(page[:, 0]) == 0); a = np.zeros(len(V3), bool); b = a.copy(); a[F3[socket].ravel()] = True; b[F3[~socket].ravel()] = True; rim = np.nonzero(a & b)[0]; print('lid rim points', len(rim))
for e_, s in zip(Z['eyes'], (1, -1)):
    e_ = e_.astype('f8'); r_ = rim[np.linalg.norm(V3[rim]-e_, axis=1) < .022]; o = V3[r_]-e_; ang = np.arctan2(o[:, 2], o[:, 0]*-s)                       # 0 = outer corner
    for upper, cnt, Lr in ((True, 210, (.0060, .0105)), (False, 120, (.0032, .0058))):
        c = np.nonzero((o[:, 2] > .0012) if upper else (o[:, 2] < -.0012))[0]
        if not len(c): continue
        for k in range(cnt):
            i = r_[rng.choice(c)]; p = V3[i]+rng.normal(0, .0004, 3); rad = norm(V3[i]-e_); d = norm(rad*.75+np.array([0, .55, 0])+np.array([0, 0, .10 if upper else -.35])+rng.normal(0, .13, 3)); L_ = rng.uniform(*Lr); u = np.linspace(0, 1, 6)[:, None]
            if rng.random() < .22: continue
            lash.append(p+np.array([0, .0010, 0])+d*L_*u+np.array([0, 0, 1. if upper else -.6])*.0030*u**2)
brow, lash = np.array(brow), np.array(lash)
t = np.linspace(0, 1, 40); chest = sm(.16, .60, t)*.85
np.savez(os.path.join(W_, 'hair.npz'), scalp=np.concatenate([H1, H2]).astype('f4'), n_main=len(H1), rad=np.concatenate([r1, r2]).astype('f4')[0], fly=fly.astype('f4'), brow=brow.astype('f4'), lash=lash.astype('f4'), chest=chest.astype('f4'), scalp_mask=scalp, guides=A.astype('f4'), face=Bf.astype('f4'))
print('HAIR saved: %d strands, %.0f s' % (len(H1)+len(H2)+len(fly)+len(brow)+len(lash), time.time()-T0))
