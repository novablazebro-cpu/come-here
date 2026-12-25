"""a living eye for the man: brown iris with real fibres, dark limbal ring, faint veins. System Python -> textures/man_eye_*"""
import numpy as np, cv2, math
n = 1280; y, x = np.mgrid[0:n, 0:n].astype('f4'); x = (x+.5)/n*2-1; y = 1-(y+.5)/n*2; r = np.hypot(x, y); th = np.arctan2(y, x); g = np.random.default_rng(11); ss = lambda a, b, v: (lambda t: t*t*(3-2*t))(np.clip((v-a)/(b-a), 0, 1))
def ring(nt, nr, oct=4):                                             # noise that runs along the spokes of the iris and closes on itself
    o = np.zeros((n, n), 'f4'); a = 1.
    for k in range(oct):
        N = g.normal(0, 1, (max(2, nr*2**(k//2)), nt*2**k)).astype('f4'); N = np.concatenate([N, N[:, :2]], 1); u = ((th/(2*np.pi)) % 1)*(nt*2**k); v = np.clip(r, 0, 1)*(N.shape[0]-1); o += a*cv2.remap(N, u.astype('f4'), v.astype('f4'), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); a *= .62
    return o/1.6
def blob(s, seed): q = np.random.default_rng(seed).normal(0, 1, (s, s)).astype('f4'); return cv2.resize(q, (n, n), interpolation=cv2.INTER_CUBIC)
R, P = .485, .215; m = lambda a, b, t: a+(b-a)*np.clip(t, 0, 1)[..., None]; C = lambda *v: np.array(v, 'f4'); col = m(np.broadcast_to(C(.80, .765, .715), (n, n, 3)), C(.70, .585, .53), ss(.60, 1., r)*.8+.10*blob(7, 1)*ss(.5, .8, r))
v = np.zeros((n, n), np.float32); q = np.random.default_rng(6)
for _ in range(70):
    a = q.uniform(0, 6.283); p = np.array([math.cos(a), math.sin(a)])*1.02; d = -p; w = q.uniform(1., 2.8); stack = [(p, d, w, q.integers(30, 105))]
    while stack:
        p, d, w, k = stack.pop()
        for _ in range(int(k)):
            b = q.normal(0, .19); d = np.array([d[0]*math.cos(b)-d[1]*math.sin(b), d[0]*math.sin(b)+d[1]*math.cos(b)]); e = p+d*.007
            if np.hypot(*e) < .55: break
            t = lambda c: (int((c[0]+1)/2*n), int((1-c[1])/2*n)); cv2.line(v, t(p), t(e), 1., max(1, int(round(w))), cv2.LINE_AA); p = e; w *= .985
            if q.random() < .05: stack.append((p, np.array([d[0]*math.cos(.6)-d[1]*math.sin(.6), d[0]*math.sin(.6)+d[1]*math.cos(.6)]), w*.7, k*.45))
v = .6*cv2.GaussianBlur(v, (0, 0), .8)+.4*cv2.GaussianBlur(v, (0, 0), 4); col = m(col, C(.62, .25, .21), .55*v)
f = ring(64, 3, 4); f2 = ring(22, 4, 3); ir = m(np.broadcast_to(C(.150, .085, .045), (n, n, 3)), C(.330, .200, .105), ss(-.9, 1.0, f)); ir = m(ir, C(.400, .265, .140), ss(.10, .0, np.abs(r-(P+.075+.018*f2))-.012)*.62); ir = m(ir, C(.060, .035, .022), ss(-.2, 1.2, f2)*.35); ir = m(ir, C(.035, .024, .020), ss(R*.80, R*1.0, r+.006*f)*.85); ir = m(ir, C(.006, .005, .005), ss(P+.012, P-.008, r+.004*f)); col = m(col, ir, ss(R+.016, R-.014, r+.004*f2))
cv2.imwrite('textures/man_eye_color.jpg', (np.clip(col, 0, 1)[..., ::-1]*255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 94]); rough = np.where(r < R, .06, .14)+.03*np.clip(blob(60, 3), 0, 1); cv2.imwrite('textures/man_eye_rough.jpg', (np.clip(rough, 0, 1)*255).astype(np.uint8)); h = .5+.10*v+.02*f*(r < R); cv2.imwrite('textures/man_eye_height.png', (np.clip(h, 0, 1)*65535).astype(np.uint16)); cv2.imwrite('film/test/eye_tex.png', cv2.resize((np.clip(col, 0, 1)[..., ::-1]*255).astype(np.uint8), (420, 420), interpolation=cv2.INTER_AREA)); print('eye painted')
