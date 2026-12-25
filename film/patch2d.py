"""small repairs on finished frames. dashes(a): removes the two thin black lines beside the mirror (top edges of loose wallpaper) by filling anything dark and thinner than 13 pixels from the wall above and below it"""
import cv2, numpy as np
def dashes(a, x0=1215, y0=40, x1=1440, y1=135, tall=13):
    if a.shape[:2] != (612, 1440): return a
    w = a[y0:y1, x0:x1].astype(np.float32); g = w.mean(2); s = cv2.GaussianBlur(g, (0, 0), .8); c = cv2.morphologyEx(s, cv2.MORPH_CLOSE, np.ones((tall, 1), np.uint8)); h = c-s
    m = (h > np.maximum(4., .28*c)).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); k = np.zeros_like(m)
    for i in range(1, n):
        if st[i, 2] >= 14 and st[i, 2] > 2.2*st[i, 3]: k[lab == i] = 1                    # only long flat marks
    if not k.any(): return a
    k = cv2.dilate(k, np.ones((7, 7), np.uint8)); f = w.copy(); rows = np.arange(w.shape[0])
    for x in np.nonzero(k.any(0))[0]:
        q = k[:, x] > 0
        for ch in range(3): col = cv2.GaussianBlur(w[:, x, ch][:, None], (1, 0), 0, sigmaY=1.6)[:, 0] if False else w[:, x, ch]; f[q, x, ch] = np.interp(rows[q], rows[~q], col[~q])
    f = np.where(k[..., None] > 0, cv2.GaussianBlur(f, (0, 0), 1.6), w); t = np.random.default_rng(5).normal(0, 1, g.shape).astype(np.float32); t = cv2.GaussianBlur(t, (0, 0), 1.3); hp = g-cv2.GaussianBlur(g, (0, 0), 2.2); near = (cv2.dilate(k, np.ones((25, 25), np.uint8)) > 0) & (k == 0) & (g > np.median(g)*.5); f += (t/t.std()*float(np.clip(hp[near].std()*.8, 0, 1.4)))[..., None]*(k[..., None] > 0); e = cv2.GaussianBlur(k.astype(np.float32), (0, 0), 1.2)[..., None]; o = a.copy(); o[y0:y1, x0:x1] = np.clip(w*(1-e)+f*e+.5, 0, 255).astype(np.uint8); return o
import math, random
def flame(end=700):
    """strength of the candle in every frame, exactly as mansion.py animates it (1 = average)"""
    r = random.Random(8); k = [(f, 1+.22*math.sin(f*1.1)+.12*r.gauss(0, 1)) for f in range(1, end+1, 3)]; return np.interp(np.arange(end+1), [q[0] for q in k], [q[1] for q in k])
FL = flame()
def calm(a, f, keep=.45):
    """the candle flickers less: only what it lights (warm colours) is evened out, moonlight and phone light stay as they are"""
    b = a.astype(np.float32); s = cv2.GaussianBlur(b, (0, 0), 3.); w = np.clip((s[..., 2]-1.25*s[..., 0]-1.5)/(.45*s[..., 2]+3.), 0, 1); g = float(np.clip(FL[f], .55, 1.6))**(-.66*(1-keep)); return np.clip(b*(1+w*(g-1))[..., None]+.5, 0, 255).astype(np.uint8)
