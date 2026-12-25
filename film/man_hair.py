"""The man's own short, slept-on hair and his beard stubble as real strands. Numbers only: python film/man_hair.py -> film/man_hair.npz
Everything is in the skeleton's basic pose, tied to the head. Points stay above the skin and inside the hood."""
import numpy as np, os, time
from scipy.spatial import cKDTree
D = os.path.dirname(os.path.abspath(__file__)); R0 = os.path.dirname(D); t0 = time.time(); r = np.random.default_rng(12); ss = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((np.asarray(x)-a)/(b-a), 0, 1)); nrm = lambda a: a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
Z = np.load(os.path.join(R0, 'man_work', 'body.npz')); P, F = Z['posed3'].astype('f8'), Z['F3']; Rm = Z['V3']/float(Z['scale'])-np.array([0, 0, .046]); pg = np.floor(Z['uv3'].mean(1)).astype(int); F = F[(pg[:, 0] == 0) & np.isin(pg[:, 1], (0, 2))]; ids = np.unique(F); mp = np.full(len(P), -1); mp[ids] = np.arange(len(ids)); F = mp[F]; P, Rm = P[ids], Rm[ids]
fn = np.cross(P[F[:, 2]]-P[F[:, 0]], P[F[:, 3]]-P[F[:, 1]]); ar = np.linalg.norm(fn, axis=1)/2; N = np.zeros_like(P); [np.add.at(N, F[:, i], fn) for i in range(4)]; N = nrm(N); kd = cKDTree(P)
# the head's own directions in the pose: right, back, up
A = np.c_[Rm-Rm.mean(0)]; B = P-P.mean(0); U, _, Vt = np.linalg.svd(A.T @ B); T = (U @ Vt); X, Y, Zz = T
def wob(p, n, wave, seed): q = np.random.default_rng(seed); K = nrm(q.normal(size=(n, 3)))*(2*np.pi/(q.uniform(.6, 1.7, n)*wave))[:, None]; return np.sin(p @ K.T+q.uniform(0, 6.28, n)).sum(1)/n**.5
def on_ear(q):
    """the ear stands off the skull: further out than the head is wide at that height"""
    return ((np.abs(q[:, 0]) > np.interp(q[:, 2], [1.44, 1.50, 1.545, 1.60], [.066, .0705, .0735, .078])) & (np.abs(q[:, 1]+.008) < .046) & (q[:, 2] < 1.556)).astype('f8')
def scalp(q):
    """hairline of a young man, 0..1: a little higher at the temples, sideburns to the middle of the ear, free ears"""
    c = q-np.array([0, -.025, 1.555]); az = np.degrees(np.arctan2(np.abs(c[:, 0]), -c[:, 1])); el = np.degrees(np.arctan2(c[:, 2], np.hypot(c[:, 0], c[:, 1]))); line = np.interp(az, [0, 14, 26, 40, 52, 62, 72, 84, 96, 106, 120, 150, 180], [35, 35.5, 39, 41, 34, 18, -6, -24, -10, 0, -26, -42, -45])+1.6*wob(q, 12, .020, 3); return ss(-1.5, 3.5, el-line)*(1-on_ear(q)), az, el
def grow(roots, nor, q, length, k, flow, lift, clump, cl_r, curl, seed, stay=.0006):
    """step by step: leaves the skin along its normal, bends into the flow, gathers in little locks, never enters the skin"""
    m = len(roots); g = np.random.default_rng(seed); H = np.zeros((m, k, 3)); H[:, 0] = roots-nor*.0008; d = nrm(nor*lift[:, None]+flow*(1-lift[:, None])+g.normal(0, .10, (m, 3))); st = length/(k-1); cur = roots.copy(); K = max(1, int(m*cl_r)); lead = g.choice(m, K, replace=False); own = cKDTree(roots[lead]).query(roots)[1]; ph = g.uniform(0, 6.28, (m, 3))
    for j in range(1, k):
        t = j/(k-1); d = nrm(d+flow*.34*(1-.35*t)+[0, 0, 0]+curl*np.sin(ph+j*1.1)); cur = cur+d*st[:, None]; dist, i = kd.query(cur); h = ((cur-P[i])*N[i]).sum(1); need = stay+.0011*t+.0006*g.random(m); push = np.maximum(need-h, 0); cur = cur+N[i]*push[:, None]; H[:, j] = cur
    tip = (np.linspace(0, 1, k)**1.4)[None, :, None]; Hl = H[lead][own]; off = H-Hl; return H-off*tip*clump[:, None, None]
def pick(w, n, seed):
    g = np.random.default_rng(seed); q = g.choice(len(F), n, p=w/w.sum()); b = g.dirichlet((1, 1, 1, 1), n)[:, :, None]; return (P[F[q]]*b).sum(1), nrm((N[F[q]]*b).sum(1)), (Rm[F[q]]*b).sum(1)
s, az, el = scalp(Rm); hid = (Rm[:, 1] > .030) & (Rm[:, 2] > 1.46); s = s*np.where(hid, .10, 1.); p, n, q = pick(ar*s[F].mean(1), 46000, 1); _, az, el = scalp(q); side = np.sign(q[:, 0]); top = ss(20, 48, el); front = ss(60, 25, az)*ss(20, 36, el)
fl = -Y[None]*(.75*top+.10)[:, None]-Zz[None]*(.25+.75*(1-top)+.35*front)[:, None]+X[None]*(.42*wob(q, 14, .055, 5)+.25*top)[:, None]+Y[None]*(.30*(1-top)*ss(50, 90, az))[:, None]; fl = nrm(fl-n*(fl*n).sum(1, keepdims=True)*.8)
ln = (.011+.024*top+.008*front)*r.uniform(.72, 1.12, len(p))*(1+.18*wob(q, 14, .03, 6)); H = grow(p, n, q, ln, 9, fl, .32+.40*top*r.uniform(.6, 1.2, len(p)), .35+.45*r.random(len(p)), .030, .055, 7)
# the hood presses the hair down where it would touch
hz = np.load(os.path.join(D, 'hood_pts.npz')); hv, hn = hz['V'].astype('f8'), hz['N'].astype('f8'); c0 = P[Rm[:, 2] > 1.52].mean(0); hn = hn*np.sign(((hv-c0)*hn).sum(1, keepdims=True)); hk = cKDTree(hv); dd, i = kd.query(H.reshape(-1, 3)); base = P[i].reshape(H.shape); sc_ = np.ones(len(H)); j_ = np.argsort(0*sc_)
for _ in range(9):
    pt = base+(H-base)*sc_[:, None, None]; e, k_ = hk.query(pt.reshape(-1, 3)); sd = ((pt.reshape(-1, 3)-hv[k_])*hn[k_]).sum(1).reshape(H.shape[:2]); bad = (sd[:, 1:] > -.0065).any(1) & (e.reshape(H.shape[:2]).min(1) < .05); sc_ = np.where(bad, sc_*.72, sc_)
H = base+(H-base)*np.maximum(sc_, .06)[:, None, None]; print('pressed down by the hood: %.1f %% of the strands, still outside: %.2f %%' % ((sc_ < 1).mean()*100, bad.mean()*100))
# stubble: every hair is short and leans down
bz = Rm[:, 2]; ax = np.abs(Rm[:, 0]); y = Rm[:, 1]; mz = 1.4600; lip = ss(.0085, .0065, np.abs(bz-mz+.001))*(ax < .027)*(y < -.115); chin = ss(1.4985-.012*0, 1.478, bz-.012*ss(.045, .066, ax)+.010*(1-ss(.010, .042, ax)))*ss(1.372, 1.402, bz)*ss(.000, -.030, y)*(1-lip); mous = ss(1.4855, 1.4800, bz)*ss(1.4675, 1.4705, bz)*(ax < .030)*(y < -.105); bw = np.clip(chin+mous, 0, 1)*(.55+.45*np.clip(wob(Rm, 14, .025, 9)+.6, 0, 1)); pb, nb, qb = pick(ar*bw[F].mean(1), 17000, 2); fb = nrm(-Zz[None]-Y[None]*.15+X[None]*(.25*np.sign(qb[:, 0]))[:, None]); fb = nrm(fb-nb*(fb*nb).sum(1, keepdims=True)*.9); lb = r.uniform(.0007, .0019, len(pb)); S = grow(pb, nb, qb, lb, 4, fb, np.full(len(pb), .55), np.zeros(len(pb)), .01, .05, 8, 0.)
np.savez_compressed(os.path.join(D, 'man_hair.npz'), hair=H.astype('f4'), beard=S.astype('f4')); d, i = kd.query(H[:, 1:].reshape(-1, 3)); h = ((H[:, 1:].reshape(-1, 3)-P[i])*N[i]).sum(1); print('HAIR %d strands, length %.0f..%.0f mm, height above the skin 5/50/95/100 %%: %s mm, under the skin %.2f %%; stubble %d; hairline z %.3f; %.0f s' % (len(H), *(np.percentile(ln, [5, 95])*1e3), (np.percentile(h, [5, 50, 95, 100])*1e3).round(1), (h < -.0003).mean()*100, len(S), q[(az < 10), 2].min(), time.time()-t0))
