"""Motion blur like a film camera (shutter half open), made after rendering from the measured motion between neighbouring frames.
blur(prev, now, next) -> picture; frames of the same shot, None where the shot begins or ends. Still things stay perfectly sharp."""
import cv2, numpy as np
_L = {}
def prep(a):
    """grey picture whose brightness changes (candle, lightning) are evened out, so that only movement is measured"""
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32); m = cv2.GaussianBlur(g, (0, 0), 24); s = np.sqrt(cv2.GaussianBlur((g-m)**2, (0, 0), 24))+3.; return np.clip((g-m)/s*42+128, 0, 255).astype(np.uint8)
def flow(a, b):
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); d.setFinestScale(0); return d.calc(a, b, None)
def sure(f, r, X, Y):
    """how far forward and backward motion agree, 0..1"""
    q = cv2.remap(r, X+f[..., 0], Y+f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); e = np.linalg.norm(f+q, axis=2); m = np.linalg.norm(f, axis=2); return np.clip(1.6-e/(.6+.22*m), 0, 1)
def blur(p, a, n, shutter=.5, steps=9, cap=70.):
    h, w = a.shape[:2]; h2, w2 = h//2, w//2                                          # motion is measured on half-size pictures, that is exact enough and four times faster
    if (h, w) not in _L: y, x = np.mgrid[0:h, 0:w].astype(np.float32); u, v = np.meshgrid(np.arange(w2, dtype=np.float32), np.arange(h2, dtype=np.float32)); _L[h, w] = (x, y, u, v)
    X, Y, U, V = _L[h, w]; half = lambda q: cv2.resize(q, (w2, h2), interpolation=cv2.INTER_AREA); ga = prep(half(a)); F = []
    for o in (p, n):
        if o is None: F.append(None); continue
        go = prep(half(o)); f = flow(ga, go); f = f*sure(f, flow(go, ga), U, V)[..., None]*2; m = np.linalg.norm(f, axis=2, keepdims=True); f = cv2.GaussianBlur(f*np.minimum(1, cap/np.maximum(m, 1e-3)), (0, 0), 1.3); F.append(cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR))
    if F[0] is None and F[1] is None: return a
    fb = F[0] if F[0] is not None else -F[1]; ff = F[1] if F[1] is not None else -F[0]; mag = np.maximum(np.linalg.norm(fb, axis=2), np.linalg.norm(ff, axis=2))*shutter
    if np.percentile(mag[::4, ::4], 99.5) < .8: return a
    L = (a.astype(np.float32)/255.)**2.2; s = np.zeros_like(L); T = np.linspace(-shutter/2, shutter/2, steps)
    for t in T.tolist(): q = ff*t if t > 0 else fb*-t; s += cv2.remap(L, X+q[..., 0], Y+q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    k = cv2.GaussianBlur(np.clip((mag-.6)/1.2, 0, 1).astype(np.float32), (0, 0), 2)[..., None]; o = L*(1-k)+s/steps*k; return np.clip(o**(1/2.2)*255+.5, 0, 255).astype(np.uint8)
if __name__ == '__main__':
    import sys, time; I = [cv2.imread(q) if q != '-' else None for q in sys.argv[1:4]]; t = time.time(); o = blur(*I); print('BLUR %.2f s, changed %.2f' % (time.time()-t, np.abs(o.astype(int)-I[1]).mean())); cv2.imwrite(sys.argv[4], o)
