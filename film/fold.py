"""Cloth with real creases, solved on the graphics card.
The skinned (smooth) garment is only a guide. The real cloth has a little more length than the guide, may slide along it and may lift off it inside a band,
so it buckles into folds where the pose squeezes it and goes flat where the pose pulls it. Quasi-static: folds travel with the body, nothing trembles.
python film/fold.py JOB.npz [more jobs]   JOB: G (frames, points, 3) guide, F quads, ext (edges) extra length per edge, E edges, lo hi (points) band in metres, pin (points) 0..1, grav, cut (frames that start a new shot)
-> JOB_out.npy (frames, points, 3) float32"""
import numpy as np, sys, time


def edges(F):
    F = np.asarray(F); e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]); return np.unique(np.sort(e, 1), axis=0)


def straight(F, n):
    """pairs of points two steps apart that go straight through a point: they resist sharp bending"""
    F = np.asarray(F); nb = [set() for _ in range(n)]; sh = [set() for _ in range(n)]
    for q in F.tolist():
        for i in range(4): a, b, c = q[i-1], q[i], q[(i+1) % 4]; nb[b].update((a, c)); sh[b].add((min(a, c), max(a, c)))
    out = set()
    for b in range(n):
        l = sorted(nb[b])
        for i in range(len(l)):
            for j in range(i+1, len(l)):
                if (l[i], l[j]) not in sh[b]: out.add((l[i], l[j]))
    return np.array(sorted(out), 'i8')


def solve(G, F, E, ext, lo, hi, pin, grav=0., cut=(), rest=None, bend=.10, shear=.30, first=700, each=60, slide=.030, noise=.0016, wave=55., seed=0, relax=1.25, calm=.0, vmax=.0022, smax=.022, x0=None, floor=None, flat=None, still=None, say=print):
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; T = lambda a, t=torch.float32: torch.as_tensor(np.asarray(a), dtype=t, device=dev)
    n = G.shape[1]; Fq, E_, D_, B_ = T(F, torch.long), T(E, torch.long), T(np.concatenate([F[:, [0, 2]], F[:, [1, 3]]]), torch.long), T(straight(F, n), torch.long); R = T(G[0] if rest is None else rest); ex = T(ext)
    ln = lambda P: (R[P[:, 0]]-R[P[:, 1]]).norm(dim=1)
    eb = torch.zeros(n, device=dev).index_add_(0, E_[:, 0], ex).index_add_(0, E_[:, 1], ex)/torch.zeros(n, device=dev).index_add_(0, E_.reshape(-1), torch.ones(2*len(E_), device=dev)).clamp(min=1)
    P = torch.cat([E_, D_, B_]); L = torch.cat([ln(E_)*(1+ex), ln(D_)*(1+(eb[D_[:, 0]]+eb[D_[:, 1]])/2), ln(B_)*(1+(eb[B_[:, 0]]+eb[B_[:, 1]])/2)]); k = torch.cat([torch.ones(len(E_), device=dev), torch.full((len(D_),), shear, device=dev), torch.full((len(B_),), bend, device=dev)])
    push = torch.cat([torch.full((len(E_),), .8, device=dev), torch.full((len(D_),), .8, device=dev), torch.ones(len(B_), device=dev)])                                       # cloth gives way more easily when squeezed than when pulled
    w = torch.zeros(n, device=dev).index_add_(0, P[:, 0], k).index_add_(0, P[:, 1], k); lo, hi, pin = T(lo), T(hi), T(pin); nb = torch.zeros(n, dtype=torch.long, device=dev); nb[E_[:, 0]] = E_[:, 1]; nb[E_[:, 1]] = E_[:, 0]
    norm = lambda a: a/a.norm(dim=1, keepdim=True).clamp(min=1e-9)
    def frame(x):
        q = x[Fq]; f = torch.cross(q[:, 2]-q[:, 0], q[:, 3]-q[:, 1], dim=1); m = torch.zeros_like(x)
        for i in range(4): m.index_add_(0, Fq[:, i], f)
        m = norm(m); t = x[nb]-x; t = norm(t-(t*m).sum(1, keepdim=True)*m); return m, t, torch.cross(m, t, dim=1)
    rg = np.random.default_rng(seed); K = rg.normal(size=(24, 3)); K = K/np.linalg.norm(K, axis=1, keepdims=True)*(2*np.pi/(rg.uniform(.6, 1.6, 24)*wave*1e-3))[:, None]; ph = rg.uniform(0, 6.28, 24); h0 = torch.sin(R @ T(K).T+T(ph)).sum(1)/24**.5*noise                       # tiny unevenness, so the buckling knows where to start
    g = T(G[0]); m, t, b = frame(g); x = g+m*((h0+(lo+hi)*.25)*(1-pin))[:, None] if x0 is None else T(x0)+m*(h0*.3*(1-pin))[:, None]; out = np.empty(G.shape, 'f4'); t0 = time.time(); free = (1-pin)[:, None]; cut = set(cut); down = T([0, 0, -1.])
    fl = [None]
    def ground(x):
        """nothing sinks into the body, the mattress or the side of the bed. floor = (maps (frames, rows, columns), x of the first column, y of the first row, cell size, top of the mattress, half width)"""
        _, fx, fy, fd, top, hw = floor; M_ = fl[0]; u = ((x[:, 0]-fx)/fd).clamp(0, M_.shape[1]-1.001); v = ((x[:, 1]-fy)/fd).clamp(0, M_.shape[0]-1.001); i, j = u.long(), v.long(); a, b_ = u-i, v-j; h = M_[j, i]*(1-a)*(1-b_)+M_[j, i+1]*a*(1-b_)+M_[j+1, i]*(1-a)*b_+M_[j+1, i+1]*a*b_
        ax = x[:, 0].abs(); r = .045; e = top+.006-r+(r*r-(ax-(hw-r)).clamp(min=0)**2).clamp(min=0).sqrt(); f = torch.where(h > top+.010, torch.maximum(h, e), e); side = (x[:, 2] < top-r-.02) & (ax > hw-.07); z = torch.where((ax < hw) & ~side, torch.maximum(x[:, 2], f), x[:, 2])
        q = ((.46-z)/.05).clamp(0, 1); lim = hw+.010+.045*q*q*(3-2*q); xx = torch.where((side | ((ax >= hw) & (z < top-r))) & (ax < lim), torch.where(x[:, 0] < 0, -lim, lim), x[:, 0]); return torch.stack([xx, x[:, 1], z], 1)
    def step(x, g, m, it):
        for i in range(it):
            d = x[P[:, 0]]-x[P[:, 1]]; l = d.norm(dim=1).clamp(min=1e-9); c = (l-L)/l*.5*k; c = torch.where(c < 0, c*push, c); c = d*c[:, None]
            dx = torch.zeros_like(x).index_add_(0, P[:, 0], -c).index_add_(0, P[:, 1], c); x = x+relax*dx/w[:, None]*free*2.
            if grav: x = x+down*grav*free
            r = x-g; h = (r*m).sum(1); s = r-h[:, None]*m; sl = slide if flat is None else flat_; s = s*(1-sl-(1-sl)*pin[:, None]); s = s*(smax/s.norm(dim=1, keepdim=True).clamp(min=smax)); h = torch.minimum(torch.maximum(h, lo), hi)*(1-pin); x = g+m*h[:, None]+s
            if floor is not None: x = ground(x)
        return x
    mv = []; flat_ = None if flat is None else T(flat)[:, None]
    for f in range(len(G)):
        if floor is not None: fl[0] = T(floor[0][min(f, len(floor[0])-1)])
        g1 = T(G[f]); m1, t1, b1 = frame(g1); r = x-g; r_old = r; x1 = x+(g1-g) if floor is not None else g1+m1*(r*m).sum(1, keepdim=True)+t1*(r*t).sum(1, keepdim=True)+b1*(r*b).sum(1, keepdim=True); g, m, t, b = g1, m1, t1, b1; y = step(x1, g, m, first if f == 0 else first//2 if f in cut else each)
        if f == 0 or f in cut:                                                         # the cloth must be at rest before the shot begins
            for q in range(150):
                y2 = step(y, g, m, each); c_ = float((y2-y).norm(dim=1).mean()); y = y2
                if c_ < 6e-6: break
        if f and f not in cut: d = (y-x1)*(1-calm); l = d.norm(dim=1, keepdim=True).clamp(min=1e-9); y = x1+d*(vmax*torch.tanh(l/vmax)/l)                       # a fold may move, but never snap over in one frame
        if f and f not in cut: d = (y-g1)-r_old; l = d.norm(dim=1, keepdim=True).clamp(min=1e-9); y = g1+r_old+d*(4.5e-3/l).clamp(max=1)                          # also where the skin itself folds over in the bend of the elbow
        mv.append(float((y-x1).norm(dim=1).mean())*1e3); x = y; z = x+.5*(torch.zeros_like(x).index_add_(0, E_[:, 0], x[E_[:, 1]]-x[E_[:, 0]]).index_add_(0, E_[:, 1], x[E_[:, 0]]-x[E_[:, 1]]))/6*free; z = ground(z) if floor is not None else z; out[f] = z.cpu().numpy()
    r = x-g; h = (r*m).sum(1)*1e3; say('FOLD %d frames, %d points, %.0f s; lift %.1f..%.1f mm (5..95 %%), slide %.1f mm, change per frame %.2f mm' % (len(G), n, time.time()-t0, *np.percentile(h.cpu().numpy(), [5, 95]), float((r-m*(h/1e3)[:, None]).norm(dim=1).mean())*1e3, np.mean(mv[1:]) if len(mv) > 1 else 0)); return out


if __name__ == '__main__':
    for p in sys.argv[1:]:
        z = np.load(p, allow_pickle=True); kw = {k: z[k].item() if z[k].ndim == 0 else z[k] for k in z.files if k not in ('G', 'F', 'E', 'ext', 'lo', 'hi', 'pin', 'uv')}
        o = solve(z['G'], z['F'], z['E'], z['ext'], z['lo'], z['hi'], z['pin'], **{k: v for k, v in kw.items() if k in ('grav', 'cut', 'rest', 'bend', 'shear', 'first', 'each', 'slide', 'noise', 'wave', 'seed', 'relax', 'calm', 'x0')}); np.save(p[:-4]+'_out.npy', o)
