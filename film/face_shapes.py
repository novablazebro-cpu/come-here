"""Expressions and facial hair for the man. System Python: python film/face_shapes.py -> film/face_small.npz
fear: inner brows up, mouth corners down, lids wide.  agape: the jaw drops 5 degrees.  strands: lashes and brows that follow lids and brows."""
import numpy as np, os, sys
import scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.spatial import cKDTree
D = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(os.path.dirname(D), 'man_work'); Z = np.load(os.path.join(W, 'body.npz')); F, uv = Z['F3'], Z['uv3']; V, P0 = Z['V3'].astype('f8'), Z['posed3'].astype('f8'); S = float(Z['scale']); off = np.array([0, 0, .006]); R = V/S-off-[0, 0, .040]      # R: the measuring units of the painted face
pg = np.floor(uv.mean(1)).astype(int); face = (pg[:, 0] == 0) & np.isin(pg[:, 1], (0, 2)); mouth = (pg[:, 0] == 1) & np.isin(pg[:, 1], (0, 2)); hw = Z['W3'][:, [str(n) for n in Z['names']].index('head')] > .97
a, b = V[hw], P0[hw]; u, _, vt = np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0))); Q = vt.T@np.diag([1, 1, np.sign(np.linalg.det(vt.T@u.T))])@u.T          # rest frame -> posed frame
edges = lambda f: np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 3]], f[:, [3, 0]]]), 1), axis=0); ss = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1)); x, y, z = R.T
# ---- the loop where outer lip becomes mouth interior, walked from corner to corner
A, B = np.zeros(len(V), bool), np.zeros(len(V), bool); A[F[face].ravel()] = True; B[F[mouth].ravel()] = True; lp = np.nonzero(A & B)[0]; lp = lp[(np.abs(x[lp]) < .05) & (y[lp] < -.07) & (z[lp] > 1.43) & (z[lp] < 1.51)]; on = np.zeros(len(V), bool); on[lp] = True
E = edges(F[face]); el = E[on[E].all(1)]; G = sp.coo_matrix((np.ones(len(el)*2), (np.r_[el[:, 0], el[:, 1]], np.r_[el[:, 1], el[:, 0]])), shape=(len(V),)*2).tocsr(); start = lp[x[lp].argmin()]; order = [start]; seen = {start}
while True:
    n = [j for j in G.indices[G.indptr[order[-1]]:G.indptr[order[-1]+1]] if j not in seen]
    if not n: break
    order.append(n[0]); seen.add(n[0])
order = np.array(order); far = x[order].argmax(); arc1, arc2 = order[1:far], order[far+1:]; nb = lambda ids: np.unique(E[np.isin(E, ids).any(1)].ravel())
def side(ids): q = ids.copy(); [q := nb(q) for _ in range(9)]; q = q[~on[q]]; return z[q].mean()
low, upp = (arc1, arc2) if side(arc1) < side(arc2) else (arc2, arc1); print('SHAPE lip loop', len(lp), 'walked', len(order), 'lower', len(low), 'upper', len(upp), 'heights %.4f %.4f' % (side(low), side(upp)))
# ---- how much each point follows the jaw: a smooth solve over the outer face
ids = np.unique(F[face].ravel()); inv = np.full(len(V), -1); inv[ids] = np.arange(len(ids)); e = inv[E]; m = len(ids); Ad = sp.coo_matrix((np.ones(len(e)*2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(m, m)).tocsr(); L = sp.diags(np.asarray(Ad.sum(1)).ravel())-Ad
w = np.full(len(V), np.nan); line = np.interp(y, [-.150, -.030, 0.], [1.4675, 1.500, 1.505]); jl = np.interp(y, [-.140, -.055, -.030], [1.420, 1.448, 1.488]); w[(z > line+.020)] = 0; w[y > -.012] = 0; w[z < 1.380] = 0; w[(z < line-.026) & (z > jl-.002) & (y < -.062)] = 1; w[(np.abs(x) < .030) & (z < 1.452) & (z > 1.425) & (y < -.10)] = 1
cx = (x[order].min()+x[order].max())/2; c = (x[order].max()-x[order].min())/2; nu = np.abs(x-cx)/c; w[low] = ss(1., .42, nu[low])*.5+.5; w[upp] = .5-ss(1., .42, nu[upp])*.5; w[[start, order[far]]] = .5; wi = w[ids]; fx = ~np.isnan(wi); sol = wi.copy(); sol[~fx] = spl.spsolve(L[~fx][:, ~fx].tocsc(), -L[~fx][:, fx]@wi[fx]); J = np.zeros(len(V)); J[ids] = np.clip(sol, 0, 1)
mi = np.unique(F[mouth].ravel()); mi = mi[~on[mi]]; dl, il = cKDTree(R[low]).query(R[mi]); du, iu = cKDTree(R[upp]).query(R[mi]); deep = ss(.045, .006, np.minimum(dl, du)); J[mi] = np.where(dl < du, J[low][il], J[upp][iu])*deep+.35*(1-deep)*0
# inside of the mouth: decide lower/upper by walking on its own surface, not by distance through the lips
Em = edges(F[mouth]); g = {}
for a_, b_ in Em: g.setdefault(a_, []).append(b_); g.setdefault(b_, []).append(a_)
lab = {i: 1. for i in low}; lab.update({i: 0. for i in upp}); fr = list(lab)
for _ in range(60):
    nx = []
    for i in fr:
        for j in g.get(i, []):
            if j not in lab: lab[j] = lab[i]; nx.append(j)
    fr = nx
    if not fr: break
for i in mi: d_ = min(np.abs(R[i]-R[order]).sum(1).min(), 1); J[i] = (.5+(lab.get(i, .5)-.5)*ss(1., .42, nu[i]))*ss(.050, .008, d_)
hinge = np.array([0, -.004, 1.500]); th = np.radians(5.); q = R-hinge; rot = np.stack([q[:, 0], q[:, 1]*np.cos(th)-q[:, 2]*np.sin(th), q[:, 1]*np.sin(th)+q[:, 2]*np.cos(th)], 1)+hinge; d1, d2 = (rot-R), None; down = d1[(np.abs(x) < .01) & (z < 1.44) & (z > 1.43) & (y < -.13)][:, 2].mean()
if down > 0: th = -th; rot = np.stack([q[:, 0], q[:, 1]*np.cos(th)-q[:, 2]*np.sin(th), q[:, 1]*np.sin(th)+q[:, 2]*np.cos(th)], 1)+hinge; d1 = rot-R
agape = (d1+np.array([0, .0008, -.0004]))*J[:, None]; print('SHAPE chin drops %.1f mm' % (np.abs(agape[:, 2]).max()*1e3))
# ---- fear, pushed softly at a few places (mm)
gau = lambda cx, cy, cz, sx, sy, sz: np.exp(-.5*(((np.abs(x)-cx)/sx)**2+((y-cy)/sy)**2+((z-cz)/sz)**2)); sgn = x/(np.abs(x)+.006)
fear = np.zeros_like(R); keep = ss(1.5405, 1.5465, z); k = gau(.016, -.137, 1.5500, .0105, .03, .0090)*keep; fear[:, 2] += .0052*k; fear[:, 0] -= .0011*k*sgn; fear[:, 1] -= .0006*k; k = gau(.045, -.115, 1.5475, .012, .03, .008)*keep; fear[:, 2] -= .0007*k; k = gau(.0275, -.128, 1.4665, .0085, .025, .0085); fear[:, 2] -= .0030*k; fear[:, 0] += .0012*k*sgn; k = gau(.0, -.140, 1.4590, .012, .02, .005); fear[:, 2] += .0008*k; k = gau(.034, -.126, 1.4830, .010, .02, .009); fear[:, 2] -= .0010*k
fear *= A[:, None]; lz = np.load(os.path.join(D, 'lids_small.npz')); shut = np.zeros_like(P0); shut[lz['i']] = lz['d']; tof = lambda d: (d*S)@Q.T; dF, dA = tof(fear)-.13*shut, tof(agape); dA[~(A | B)] = 0
# ---- lashes and brows
BX_ = np.array([10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62])*1e-3; BZ_ = np.array([1.5450, 1.5460, 1.5463, 1.5471, 1.5474, 1.5476, 1.5482, 1.5485, 1.5483, 1.5476, 1.5464, 1.5449, 1.5440, 1.5424])      # the middle of the eyebrows in the painted skin, measured on the texture
r = np.random.default_rng(4); eyes = np.load(os.path.join(D, 'eyes_small.npz')); N = np.zeros_like(P0); fn = np.cross(P0[F[:, 2]]-P0[F[:, 0]], P0[F[:, 3]]-P0[F[:, 1]]); [np.add.at(N, F[:, i], fn) for i in range(4)]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); K = 8; t = np.linspace(0, 1, K)[:, None]
O, SH, RT, rad = [], [], [], []
for c_, rr, up, fw in zip(eyes['c'], eyes['r'], eyes['up'], eyes['fw']):
    sd = np.cross(up, fw); q = P0-c_; ex, ey, ez = q@sd, q@fw, q@up; dist = np.linalg.norm(q, axis=1); el_ = np.degrees(np.arctan2(ez, np.maximum(ey, 1e-6))); skin = A & (dist > rr*1.01) & (dist < rr*1.30) & (ey > .25*rr)
    # the closed face as seen from the middle of the eye: the outermost skin in every direction. Shut lashes grow out of the lid line and stay above it
    Pc = P0+shut; qc = Pc-c_; rc = np.linalg.norm(qc, axis=1); sel = np.nonzero(A & (rc < rr*1.42) & (qc@fw > .1*rr))[0]; tr = cKDTree(qc[sel]/rc[sel, None]); Rc = rc[sel]
    def cover(u_):
        d_, j_ = tr.query(u_/np.linalg.norm(u_, axis=1, keepdims=True), 14); w_ = d_ < .055; return np.where(w_, Rc[j_], 0).max(1)
    def closed(p2, side_, Ln, upper):
        u0 = (p2-c_)/np.linalg.norm(p2-c_); tu = up-u0*(up@u0); tu /= np.linalg.norm(tu); r0 = cover(u0[None])[0]; d_ = (u0*.86-tu*.62 if upper else u0*.55-tu*.90)+sd*side_*.45+r.normal(0, .05, 3); d_ /= np.linalg.norm(d_); c2 = c_+u0*(r0-.0004)+d_*Ln*t+tu*Ln*(.42 if upper else .12)*t**2
        v_ = c2-c_; l_ = np.linalg.norm(v_, axis=1); need = np.maximum(0, cover(v_)+np.r_[-.0004, np.linspace(.0001, .0010 if upper else .0004, K-1)]-l_); need = np.maximum.accumulate(need); need = np.convolve(np.r_[need[0], need, need[-1]], [.25, .5, .25], 'valid'); c2 = c_+v_*((l_+need)/l_)[:, None]      # lifted as a whole, so it stays a smooth arc
        return c2
    for upper, cnt, Lr in ((True, 150, (.0058, .0092)), (False, 64, (.0028, .0046))):
        got = 0; tries = 0
        while got < cnt and tries < 5000:
            tries += 1; g0 = r.uniform(-.86, .86)*rr; s = np.nonzero(skin & (np.abs(ex-g0) < rr*.05) & (np.abs(el_) < 62))[0]
            if len(s) < 6: continue
            o = s[np.argsort(el_[s])]; k_ = np.argmax(np.diff(el_[o])); gap = el_[o][k_+1]-el_[o][k_]
            if gap < 8: continue
            i = o[k_+1] if upper else o[k_]; p = P0[i]; frd = p-c_; frd /= np.linalg.norm(frd); lift = up if upper else -up; Ln = r.uniform(*Lr)*(1-.35*(abs(g0)/rr)**2); d0 = (fw*1.0+up*(-.10)+frd*.12 if upper else fw*.85-up*.42)+sd*(g0/rr)*.42+r.normal(0, .06, 3); d0 /= np.linalg.norm(d0); curve = p+fw*.0002+d0*Ln*t+up*Ln*(.46 if upper else .10)*t**2
            shutc = closed(p+shut[i], g0/rr, Ln*1.08, upper)
            O.append(curve); SH.append(shutc-curve); RT.append(i); rad.append(.000040 if upper else .000030); got += 1
nl = len(O); fr = np.nonzero(A & (y < -.095) & (z > 1.530) & (z < 1.575))[0]; kd = cKDTree(R[fr][:, [0, 2]])
for s in (1, -1):
    for _ in range(520):
        u_ = r.random()**.92; ax = .0105+.0490*u_; bz = np.interp(ax, BX_, BZ_)+r.normal(0, .0025*(1-.62*u_)); i = fr[kd.query([s*ax, bz])[1]]; d = np.array([s*(.55+.55*u_), 0, .80-1.15*u_])+r.normal(0, .15, 3); d = Q@d; n = N[i]; d = d-n*(d@n); d /= np.linalg.norm(d); Ln = r.uniform(.0055, .0095)*(1-.2*u_); O.append(P0[i]+n*.0001+d*Ln*t+n*(.0012*np.sin(t*2.5)*r.uniform(.5, 1.2))-(Q@np.array([0, 0, 1.]))*.0010*t**2*(u_ > .4)); SH.append(np.tile(shut[i], (K, 1))); RT.append(i); rad.append(.000050)
O, SH, RT = np.array(O), np.array(SH), np.array(RT); pf = np.unique(F[(pg[:, 0] <= 1) & np.isin(pg[:, 1], (0, 2))]); nz = lambda d: np.nonzero(np.abs(d[pf]).max(1) > 2e-6)[0]; i1, i2 = nz(dF), nz(dA)
np.savez_compressed(os.path.join(D, 'face_small.npz'), n=len(pf), fear_i=i1.astype('i4'), fear_d=dF[pf][i1].astype('f4'), agape_i=i2.astype('i4'), agape_d=dA[pf][i2].astype('f4'), hair=O.astype('f4'), hair_shut=SH.astype('f4'), hair_fear=dF[RT].astype('f4'), hair_agape=dA[RT].astype('f4'), rad=np.array(rad, 'f4'), lashes=nl); print('SHAPE saved: fear', len(i1), 'agape', len(i2), 'lashes', nl, 'brow hairs', len(O)-nl, 'largest fear move %.1f mm' % (np.linalg.norm(dF, axis=1).max()*1e3))
# ---- a quick clay picture to judge it
if len(sys.argv) > 1: np.savez(os.path.join(D, 'test', 'face_dbg.npz'), V=P0[pf], F=inv_f if False else np.searchsorted(pf, F[(pg[:, 0] <= 1) & np.isin(pg[:, 1], (0, 2))]), shut=shut[pf], fear=dF[pf], agape=dA[pf], O=O, SH=SH, HF=dF[RT], HA=dA[RT])
