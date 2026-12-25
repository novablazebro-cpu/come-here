"""Does this code really make the published film? This renders frames of your choice from nothing but the code and the assets, gives them the finish of the film, and compares them.
python3 verify.py PART FRAME [FRAME ...] [--size 100] [--samples 56] [--no-render]
PART and its frames: act1 1-580, act2a 1-300, act2b 1-456, act3a 1-252, act3b 1-350.   Build the part first: bash film/cook.sh PART
What it measures: likeness (1 = the same picture; structure, SSIM), PSNR in dB, and it searches all 2,184 pictures of the film for the one that fits your render best: that has to be the right moment.
Two renders are never equal to the last digit, because the film grain and the noise are fine and random; the film also has motion blur, so choose quiet frames for the highest numbers."""
import sys, os, subprocess, hashlib, time
import cv2, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(D, 'film'), D]; import timeline as TL, grade as G, patch2d as P2
FILM = os.path.join(D, 'media', 'COME_HERE_v2.mp4'); OUT = os.path.join(D, 'check'); LIFT = dict(act1=.95, act2a=.86, act2b=.88, act3a=.90, act3b=.88); W, H = 1920, 816


def finish(a, p, f):
    """the same steps as film/cut.py: calmer candle, a little light in the shadows, film look (only the motion blur is left out: it needs the neighbour frames)"""
    if a.shape[1] != W: a = cv2.resize(a, (W, H), interpolation=cv2.INTER_LANCZOS4)
    if (p == 'act2a' and f >= 85) or (p == 'act2b' and (f <= 108 or 205 <= f <= 348)) or (p == 'act3a' and f <= 52): a = P2.calm(a, f, .5 if p != 'act3a' else .5+.5*min(1, max(0, (f-42)/10)))
    return G.grade((255*(np.arange(256)/255.)**LIFT[p]+.5).astype(np.uint8)[a], TL.at(p, f), .62)


def ssim(a, b):
    """likeness of two grey pictures, 1 = the same"""
    a, b = a.astype('f8'), b.astype('f8'); g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5); ma, mb = g(a), g(b); va, vb, c = g(a*a)-ma*ma, g(b*b)-mb*mb, g(a*b)-ma*mb; return float((((2*ma*mb+6.5)*(2*c+58.5))/((ma*ma+mb*mb+6.5)*(va+vb+58.5))).mean())


def film_frame(i): v = cv2.VideoCapture(FILM); v.set(cv2.CAP_PROP_POS_FRAMES, i); ok, a = v.read(); v.release(); assert ok, 'the film could not be read'; return a
def thumbs():
    """a small grey copy of every picture of the film, made once"""
    q = os.path.join(OUT, 'film_small.npy')
    if os.path.exists(q): return np.load(q)
    v = cv2.VideoCapture(FILM); T = []
    while True:
        ok, a = v.read()
        if not ok: break
        T.append(small(a, 192))
    np.save(q, np.array(T)); return np.array(T)
def small(a, w): return cv2.cvtColor(cv2.resize(a, (w, round(w*H/W)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def main():
    A = sys.argv[1:]; opt = lambda n, d: int(A[A.index(n)+1]) if n in A else d; size, spp = opt('--size', 100), opt('--samples', 56); skip = {A.index(n)+1 for n in ('--size', '--samples') if n in A}; pos = [a for i, a in enumerate(A) if not a.startswith('--') and i not in skip]
    if len(pos) < 2 or pos[0] not in LIFT: sys.exit(__doc__)
    p, F = pos[0], [int(x) for a in pos[1:] for x in a.split(',') if x]; o = os.path.join(OUT, p); os.makedirs(o, exist_ok=True)
    if not os.path.exists(FILM): sys.exit('The published film is missing, run: bash setup.sh')
    want = next((l.split()[0] for l in open(os.path.join(D, 'CHECKSUMS.sha256')) if l.split()[-1] == 'COME_HERE_v2.mp4'), ''); have = hashlib.sha256(open(FILM, 'rb').read()).hexdigest(); print('published film:', 'checksum fits' if have == want else 'CHECKSUM DIFFERENT', have[:16]+'...')
    todo = [f for f in F if not os.path.exists(os.path.join(o, '%04d.png' % f))]
    if todo and '--no-render' not in A:
        if not os.path.exists(os.path.join(D, 'film', p+'.blend')): sys.exit('Build the part first: bash film/cook.sh '+p)
        t = time.time(); print('rendering', p, todo, '... (the very first picture on a machine takes about 2 minutes longer)', flush=True); log = os.path.join(D, 'log', 'verify_%s.log' % p)
        subprocess.run(['/content/b45/blender', '-b', 'film/%s.blend' % p, '--python-exit-code', '1', '--python', 'gpu.py', '--', o, str(spp), str(size), ','.join(map(str, todo))], cwd=D, stdout=open(log, 'w'), stderr=subprocess.STDOUT)
        if any(not os.path.exists(os.path.join(o, '%04d.png' % f)) for f in todo): sys.exit('Rendering failed, see '+log)
        print('rendered in %.0f s' % (time.time()-t))
    T = thumbs(); good = 0
    for f in F:
        i = TL.at(p, f); mine = finish(cv2.imread(os.path.join(o, '%04d.png' % f)), p, f); film = film_frame(i); a, b = small(mine, 640), small(film, 640); s = ssim(a, b); e = float(((a.astype('f8')-b)**2).mean()); psnr = 10*np.log10(255**2/max(e, 1e-9))
        d = np.abs(T.astype('f4')-small(mine, 192).astype('f4')).mean((1, 2)); best = int(d.argmin()); far = [ssim(a, small(film_frame(j), 640)) for j in (np.linspace(60, len(T)-150, 9).astype(int)) if abs(j-i) > 150]; ok = s > .90 and abs(best-i) <= 12; good += ok
        print('%s frame %d = film picture %d (%.1f s): likeness %.3f, %.1f dB; best fit in the whole film: picture %d %s; other scenes: at most %.2f  ->  %s' % (p, f, i, i/TL.FPS, s, psnr, best, '(right)' if abs(best-i) <= 12 else '(WRONG PLACE)', max(far), 'SAME PICTURE' if ok else 'NOT THE SAME'))
        half = lambda x: cv2.resize(x, (W//2, H//2), interpolation=cv2.INTER_AREA); diff = cv2.absdiff(half(cv2.GaussianBlur(mine, (0, 0), 2)), half(cv2.GaussianBlur(film, (0, 0), 2))); bar = np.full((44, W+12, 3), 16, np.uint8)
        for x, t in ((14, 'THE PUBLISHED FILM, %.1f s' % (i/TL.FPS)), (W//2+26, 'RENDERED HERE FROM THE CODE: likeness %.3f' % s)): cv2.putText(bar, t, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, .8, (235, 238, 244), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(OUT, 'compare_%s_%04d.jpg' % (p, f)), np.vstack([bar, np.hstack([half(film), np.full((H//2, 12, 3), 16, np.uint8), half(mine)])]), [1, 92])
    print('%d of %d pictures are the same as in the published film. Side by side: check/compare_%s_*.jpg' % (good, len(F), p))


if __name__ == '__main__': main()
