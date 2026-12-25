"""creases for the pillow: puckers along the seam, folds that run to the hollow under his head. python film/pillow_fold.py (on Colab) -> film/pillow_fold.npz (offset for every point of a 100 x 100 sheet, in the pillow's own space)"""
import numpy as np, sys, os
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.dirname(D)]; import fold, fold_jobs as J
def shape(n=100):
    u = np.linspace(-1, 1, n); X, Y = np.meshgrid(u, u); p = (1-np.abs(X)**2.6)*(1-np.abs(Y)**2.6); T = .085*np.clip(p, 0, 1)**.42; dent = np.exp(-((X/.34)**2+((Y+.05)/.50)**2)); k = 1-.05*(np.abs(X)*np.abs(Y)); return X, Y, np.stack([X*.34*k, Y*.235*k, T-.070*dent], -1), np.stack([X*.34*k, Y*.235*k, -T*.88], -1), dent
def run():
    X, Y, top, und, dent = shape(); n = len(X); F = J.sheet(n, n); E = fold.edges(F); out = {}
    for nm, P in (('top', top), ('under', und)):
        V = P.reshape(-1, 3); mid = (V[E[:, 0]]+V[E[:, 1]])/2; d = V[E[:, 0]]-V[E[:, 1]]; d /= np.linalg.norm(d, axis=1, keepdims=True); x, y = X.ravel(), Y.ravel(); mx, my = (x[E[:, 0]]+x[E[:, 1]])/2, (y[E[:, 0]]+y[E[:, 1]])/2; r = np.stack([mx, my+.05], 1); r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-6); ring = 1-(d[:, 0]*r[:, 0]+d[:, 1]*r[:, 1])**2; rim = np.maximum(np.abs(mx), np.abs(my)); w = np.clip(.45+.8*J.wob(mid, 18, .13, 41 if nm == 'top' else 43), 0, 2.2)
        ext = (.012+.050*w*ring)*(1 if nm == 'top' else .6)+.050*np.exp(-((1-rim)/.12)**2)*ring; pin = np.where(np.maximum(np.abs(x), np.abs(y)) > .995, .97, 0.); flip = 1 if np.cross(V[1]-V[0], V[n]-V[0])[2] > 0 else -1; lo, hi = (-.003, .014) if flip*(1 if nm == 'top' else -1) > 0 else (-.014, .003)
        S = fold.solve(V[None].astype('f4'), F, E, ext, np.full(len(V), lo), np.full(len(V), hi), pin, bend=.22, wave=70., noise=.003, first=2500, slide=.004); out[nm] = (S[0]-V).reshape(n, n, 3).astype('f4')
    np.savez(os.path.join(D, 'pillow_fold.npz'), **out); print('PILLOW', {k: (np.percentile(v[..., 2], [2, 98])*1e3).round(1) for k, v in out.items()})
if __name__ == '__main__': run()
