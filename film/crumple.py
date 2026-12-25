"""The creases of a linen blanket that has been slept in: several hundred single creases, long and short, sharp on top and soft at the sides, that cross each other,
on soft waves; and faint lines where it lay folded in the cupboard. python film/crumple.py -> film/crumple.png (16 bit height, 0..1 = 0..RANGE metres, 2.12 x 1.45 m) and renders/qa/v2/crumple.jpg to look at"""
import numpy as np, os, cv2
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D); W, H, RANGE = 2.12, 1.45, .013; PX = .0014
def waves(x, y, lo, hi, n, seed):
    r = np.random.default_rng(seed); out = 0*x
    for _ in range(n): a, l = r.uniform(0, 2*np.pi), r.uniform(lo, hi); out += np.sin((x*np.cos(a)+y*np.sin(a))*2*np.pi/l+r.uniform(0, 6.28))
    return out/n**.5
def run(seed=7, n=520):
    nx, ny = round(W/PX), round(H/PX); x, y = np.meshgrid((np.arange(nx)+.5)*PX, (np.arange(ny)+.5)*PX); r = np.random.default_rng(seed); wx, wy = x+.014*waves(x, y, .25, .6, 14, 1)+.0022*waves(x, y, .05, .11, 14, 3), y+.014*waves(x, y, .25, .6, 14, 2)+.0022*waves(x, y, .05, .11, 14, 4)          # creases are never quite straight
    h = .0011*waves(x, y, .16, .38, 20, 5); busy = np.clip(.62+.55*waves(x, y, .35, .8, 14, 6), .12, 1.6)                                                                 # some areas are more crumpled than others
    def crease(cx, cy, a, L, w, A):
        m = L/2+4*w+.05; i0, i1, j0, j1 = max(0, int((cx-m)/PX)), min(nx, int((cx+m)/PX)+1), max(0, int((cy-m)/PX)), min(ny, int((cy+m)/PX)+1)
        if i1 <= i0 or j1 <= j0: return
        s = (slice(j0, j1), slice(i0, i1)); X, Y = wx[s]-cx, wy[s]-cy; t = (X*np.cos(a)+Y*np.sin(a))/(L/2); d = -X*np.sin(a)+Y*np.cos(a); f = np.clip(1-t*t, 0, 1); q = w*(.35+.65*f); h[s] += A*f**.8*np.exp(-(np.sqrt(d*d+.0021**2)-.0021)/q)*busy[s]
    for _ in range(n):
        L = float(np.clip(np.exp(r.normal(np.log(.15), .62)), .035, .85)); w = .0062*(L/.15)**.55*r.uniform(.7, 1.7); A = .0024*(L/.15)**.45*r.uniform(.5, 1.5)*(1 if r.random() < .68 else -1); crease(r.uniform(0, W), r.uniform(0, H), r.normal(0, .75) if r.random() < .55 else r.uniform(0, np.pi), L, w, A)
    e = np.minimum(np.minimum(x, W-x), np.minimum(y, H-y)); fade = .55+.45*np.clip(waves(x, y, .3, .7, 12, 8), -1, 1)
    for c, v in ((x, W/4), (x, W/2), (x, 3*W/4), (y, H/2)): d = c-v+.004*waves(x, y, .4, .9, 8, 9); h += .0013*fade*np.exp(-(np.sqrt(d*d+.0016**2)-.0016)/.0085)
    hem = np.exp(-((e-.021)/.0022)**2); h = h*np.clip(e/.05, .25, 1)-.0011*hem                                                                                               # a stitched hem all the way round
    h = cv2.GaussianBlur(h.astype('f4'), (0, 0), 1.1); lo, hi = np.percentile(h, [.3, 99.9]); gy, gx = np.gradient(h, PX); print('CRUMPLE heights 5/50/95/99 %% (mm) %s, range %.1f mm, slopes 50/95/99 %% %s' % ((np.percentile(h-lo, [5, 50, 95, 99])*1e3).round(1), (hi-lo)*1e3, np.percentile(np.hypot(gx, gy), [50, 95, 99]).round(2)))
    cv2.imwrite(os.path.join(D, 'crumple.png'), (np.clip((h-lo)/RANGE, 0, 1)[::-1]*65535).astype('u2')); N = np.stack([-gx, -gy, 1+0*h], -1); N /= np.linalg.norm(N, axis=2, keepdims=True); L = [np.array(l)/np.linalg.norm(l) for l in ((.9, .25, .45), (-.3, .8, .6))]; o = os.path.join(R, 'renders', 'qa', 'v2'); os.makedirs(o, exist_ok=True); cv2.imwrite(os.path.join(o, 'crumple.jpg'), np.hstack([cv2.resize((np.clip((N @ l)*.95, 0, 1)**.7*255).astype('u1'), (nx*2//3, ny*2//3), interpolation=cv2.INTER_AREA) for l in L]))
if __name__ == '__main__': run()
