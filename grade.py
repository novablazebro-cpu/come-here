"""Film finish for rendered frames: light sharpening, glow round highlights, lens falloff, colour fringe at the edges, film grain.
python grade.py IN_DIR OUT_DIR [ext=png]"""
import cv2, numpy as np, os, sys, glob
from concurrent.futures import ProcessPoolExecutor
_C = {}; SH = float(os.environ.get('SHARP', '.20'))                                   # version 1 needed .42: its pictures were enlarged
def fixed(h, w):
    """what never changes between frames: lens falloff, colour-fringe maps, and ten sheets of film grain that are shifted and flipped at random"""
    if (h, w) not in _C:
        k = max(w, h)/1920; y, x = np.mgrid[0:h, 0:w].astype(np.float32); cx, cy = (w-1)/2, (h-1)/2; r = np.sqrt(((x-cx)/(w/2))**2+((y-cy)/(h/2))**2*min(1, (h/w)**.6))/1.25; g = np.random.default_rng(99); G = []; H, W = h+96, w+96
        for _ in range(10):
            n = cv2.GaussianBlur(g.standard_normal((H, W), np.float32), (0, 0), .62*k); nc = cv2.GaussianBlur(g.standard_normal((H, W, 3), np.float32), (0, 0), .8*k); G.append(n[..., None]/n.std()+.40*nc/nc.std())
        _C[h, w] = ((1-.30*np.clip(r, 0, 1.2)**2.4)[..., None], [(c, cx+(x-cx)*f, cy+(y-cy)*f) for c, f in ((0, .99945), (2, 1.00055))], G, g.random((H, W, 1), np.float32)*.999)
    return _C[h, w]
def grade(a, seed=0, grain=1.):
    a = a.astype(np.float32); a *= 1/255.; h, w = a.shape[:2]; k = max(w, h)/1920; fall, maps, sheets, dith = fixed(h, w)
    b = cv2.GaussianBlur(a, (0, 0), 1.1*k); a = cv2.addWeighted(a, 1+SH, b, -SH, 0); np.clip(a, 0, 1, a)                         # the denoiser softens fine texture a little
    t = (a.max(2, keepdims=True)-.62)/.38
    if t.max() > 0:
        np.clip(t, 0, 1, t); s = cv2.resize(a*(t*np.sqrt(t)), (w//4, h//4), interpolation=cv2.INTER_AREA); s = cv2.GaussianBlur(s, (0, 0), 3.2*k)*.55+cv2.GaussianBlur(s, (0, 0), 13*k)*.45
        glow = cv2.resize(s, (w, h), interpolation=cv2.INTER_CUBIC); np.clip(glow, 0, 1, glow); glow *= np.array([.20, .24, .34], np.float32); a = 1-(1-a)*(1-glow)      # BGR: film halation is reddish
    for c, mx, my in maps: a[..., c] = cv2.remap(a[..., c], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a *= fall; g = np.random.default_rng(seed); dy, dx = g.integers(0, 96, 2); n = sheets[seed % 10][dy:dy+h, dx:dx+w][::1-2*int(g.integers(0, 2)), ::1-2*int(g.integers(0, 2))]; dy, dx = g.integers(0, 96, 2)
    lum = a.mean(2, keepdims=True); a += (.0165*grain*(.35+1.5*np.sqrt(np.clip(lum, 0, 1))*(1-.75*lum)))*n; np.clip(a, 0, 1, a); a *= 255; a += dith[dy:dy+h, dx:dx+w]; return a.astype(np.uint8)
def one(t):
    i, f, o = t; os.path.exists(o) or cv2.imwrite(o, grade(cv2.imread(f, cv2.IMREAD_COLOR), i), [cv2.IMWRITE_PNG_COMPRESSION, 3, cv2.IMWRITE_JPEG_QUALITY, 95]); return o
if __name__ == '__main__':
    src, dst = sys.argv[1:3]; ext = sys.argv[3] if len(sys.argv) > 3 else 'png'; os.makedirs(dst, exist_ok=True); J = [(i, f, os.path.join(dst, os.path.splitext(os.path.basename(f))[0]+'.'+ext)) for i, f in enumerate(sorted(glob.glob(os.path.join(src, '*.png')))) if '.part' not in f]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2)-1)) as ex: n = len(list(ex.map(one, J)))
    print('GRADED', n)
