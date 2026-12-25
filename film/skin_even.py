"""Evens out the painted skin: light and shade that the picture model painted by mistake is replaced by the plain skin tones, fine structure stays; gaps are filled.
python film/skin_even.py man_head [KEEP]     KEEP = how much of the model's own broad colouring stays (0..1)
reads and writes skin/<what>/tex.npz (first call keeps the raw one as tex_raw.npz)"""
import sys, os, shutil, numpy as np, torch
sys.argv = sys.argv[:1]+sys.argv[1:]; import skin_ai as A
from torch.nn.functional import conv1d, grid_sample
dev = 'cuda'; KEEP = float(sys.argv[2]) if len(sys.argv) > 2 else .18


class Vox:
    """averages over the skin, not over the picture: a soft 3D blur of any value given on the texture points"""
    def __init__(s, P, cell=.0025):
        s.lo = P.min(0)-.02; s.c = cell; s.n = np.ceil((P.max(0)+.02-s.lo)/cell).astype(int); s.q = torch.as_tensor(((P-s.lo)/cell).astype('f4'))
    def blur(s, v, w, sigma):
        n = s.n; G = torch.zeros((v.shape[1]+1, int(np.prod(n))), device=dev)
        for a in range(0, len(v), 4000000):
            q = s.q[a:a+4000000].to(dev).round().long(); i = (q[:, 0]*n[1]+q[:, 1])*n[2]+q[:, 2]; wt = torch.as_tensor(w[a:a+4000000], device=dev); vt = torch.as_tensor(v[a:a+4000000], device=dev)
            for k in range(v.shape[1]): G[k].index_add_(0, i, vt[:, k]*wt)
            G[-1].index_add_(0, i, wt)
        G = G.reshape(-1, 1, *n.tolist()); sg = sigma/s.c; r = int(3*sg+1); k = torch.exp(-.5*(torch.arange(-r, r+1, device=dev)/sg)**2); k = k/k.sum()
        for d in (2, 3, 4): sh = [1, 1, 1, 1, 1]; sh[d] = -1; pad = [0]*3; pad[d-2] = r; G = torch.nn.functional.conv3d(G, k.reshape(sh), padding=pad)
        G = G.reshape(1, -1, *n.tolist()); G = torch.cat([G[:, :-1]/G[:, -1:].clamp(min=1e-6), G[:, -1:]], 1); out = np.empty((len(v), v.shape[1]+1), 'f4'); sz = torch.tensor((n-1).astype('f4'), device=dev)
        for a in range(0, len(v), 4000000): q = s.q[a:a+4000000].to(dev)/sz*2-1; out[a:a+4000000] = grid_sample(G, q[:, [2, 1, 0]].reshape(1, 1, 1, -1, 3), align_corners=True)[0, :, 0, 0].T.cpu().numpy()
        return out[:, :-1], out[:, -1]


def lashes(P):
    """where the model painted the lashes of the shut eyes: a band under the line where the lids meet. The real lashes are strands, the painted ones must go"""
    z = np.load(os.path.join(A.D, 'lids_small.npz')); E = np.load(os.path.join(A.D, 'eyes_small.npz')); Q = np.load(os.path.join(A.O, 'pts.npz'))['P'][z['i']]; d = np.linalg.norm(z['d'], axis=1); fw, up = E['fw'][0], E['up'][0]; sd = np.cross(up, fw); out = np.zeros(len(P), 'f4')
    for c in E['c']:
        k = np.linalg.norm(Q-c, axis=1) < .030; q, m = Q[k]-c, d[k]; x, y = q @ sd, q @ up; b = np.linspace(-.0165, .0165, 23); ln = []
        for a0, a1 in zip(b[:-1], b[1:]):
            j = (x >= a0) & (x < a1) & (m > .0008)
            if j.sum() > 3: t = j & (m > .8*m[j].max()); ln.append(((a0+a1)/2, y[t].mean()))
        ln = np.array(ln); print('LID line', len(ln), 'height', (ln[:, 1]*1e3).round(1)); near = np.linalg.norm(P-c, axis=1) < .040; r = P[near]-c; u, v = r @ sd, r @ up; h = v-np.interp(u, ln[:, 0], ln[:, 1]); s = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1)); out[near] = np.maximum(out[near], s(-.0105, -.0060, h)*s(.0042, .0018, h)*s(.0275, .0195, np.abs(u))*(r @ fw > -.012))
    return out


def main():
    i, P, N, R = A.texels(); f = os.path.join(A.O, 'tex.npz'); raw = os.path.join(A.O, 'tex_raw.npz')
    if not os.path.exists(raw): shutil.copy(f, raw)
    z = np.load(raw); col, conf = z['col'].astype('f4'), z['conf'].astype('f4'); X = Vox(P); lc = np.log(np.clip(col, .003, 1)); w = np.clip(conf, 0, 1)+1e-3; lash = lashes(P) if A.WHAT == 'man_head' else np.zeros(len(P), 'f4'); w = w*(1-.999*lash); bs = A.base(R); lb = np.log(np.clip(bs, .003, 1)); own, _ = X.blur(lc, w, .011); tone, _ = X.blur(lb, np.ones(len(lb), 'f4'), .011)
    E = np.load(os.path.join(A.D, 'eyes_small.npz')) if A.WHAT == 'man_head' else None; upv = E['up'][0] if E is not None else np.array([0, 0, 1.]); sm = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1)); under = sm(-.10, -.45, N.astype('f4') @ upv.astype('f4'))*(R[:, 2] < 1.475+.04)*(R[:, 2] > 1.35) if A.WHAT == 'man_head' else np.zeros(len(P), 'f4'); beard = sm(1.500, 1.470, R[:, 2]-.040)*sm(.0, -.03, R[:, 1])*(R[:, 2] > 1.38) if A.WHAT == 'man_head' else under
    shift = np.median((own-tone)[conf > .5], axis=0); A.say('the painted skin is darker/lighter than the plan by', np.round(np.exp(shift), 3)); shift = shift*.6; fine = lc-own; fine = np.where(fine > 0, .42*np.tanh(fine/.42), 2.4*np.tanh(fine/2.4))*(1-.72*under-.25*beard*(1-under))[:, None]; target = (1-KEEP)*(tone+shift)+KEEP*own; new = target+fine
    hole = np.maximum(np.clip(1-conf/.25, 0, 1), lash)[:, None]; g = torch.randn(1); r = np.random.default_rng(3); grain = np.empty((len(P), 1), 'f4')
    for a in range(0, len(P), 4000000): q = torch.as_tensor(R[a:a+4000000], device=dev); grain[a:a+4000000, 0] = (.05*A.paint.fbm(q, 420, 4, seed=3)+.03*A.paint.fbm(q, 88, 4, seed=2)).cpu().numpy()
    new = new*(1-hole)+(target+grain)*hole; col = np.exp(new).clip(.003, .92); np.savez(f, col=col.astype('f2'), conf=conf.astype('f2')); A.say('EVENED, filled gaps on %.0f %% of the points' % ((hole > .5).mean()*100))
if __name__ == '__main__': main()
