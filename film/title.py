"""End title, drawn frame by frame: letters come up like something seen in bad light; the clock finally moves on. python film/title.py -> film/title/%04d.png"""
import numpy as np, cv2, os, sys, math
from PIL import Image, ImageDraw, ImageFont
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); import timeline as TL
W, H = 1920, 816; N = TL.length(next(e for e in TL.EDIT if e[0] == 'title')); O = os.path.join(D, 'title'); os.makedirs(O, exist_ok=True); r = np.random.default_rng(3); F = sys.argv[1] if len(sys.argv) > 1 else 'C:/Windows/Fonts/pala.ttf'
def text(s, size, y, track):
    im = Image.new('L', (W*2, H*2)); d = ImageDraw.Draw(im); f = ImageFont.truetype(F, size*2); w = [d.textlength(c, font=f) for c in s]; x = W-(sum(w)+track*2*(len(s)-1))/2; out = []
    for c, a in zip(s, w):
        im = Image.new('L', (W*2, H*2)); ImageDraw.Draw(im).text((x, y*2), c, font=f, fill=255, anchor='ls'); out.append(np.asarray(im.resize((W, H), Image.LANCZOS)).astype('f4')/255); x += a+track*2
    return out
T = text('COME HERE', 104, 430, 34); A, B = text('3:07', 34, 520, 10), text('3:08', 34, 520, 10); ss = lambda a, b, x: (lambda t: t*t*(3-2*t))(min(1, max(0, (x-a)/(b-a)))); born = r.uniform(4, 22, len(T)); wob = r.uniform(0, 6.28, (len(T), 2))
for i in range(N):
    a = np.zeros((H, W), 'f4')
    for k, g in enumerate(T):
        v = ss(born[k], born[k]+12, i)*(1-.10*(math.sin(i*.9+wob[k, 0]) > .93)); soft = 7*(1-ss(born[k], born[k]+16, i)); a += v*(cv2.GaussianBlur(g, (0, 0), soft) if soft > .3 else g)
    c = sum(A if i < N-34 else B); a += c*.62*ss(34, 48, i)*(0 if i == N-34 else 1); a *= 1-ss(N-14, N-2, i); a *= 1-.55*(i in (30, 31))
    gl = cv2.GaussianBlur(a, (0, 0), 16)*.35+cv2.GaussianBlur(a, (0, 0), 55)*.40; im = a[..., None]*np.array([.86, .87, .88], 'f4')+gl[..., None]*np.array([.46, .30, .22], 'f4'); cv2.imwrite(os.path.join(O, '%04d.png' % i), (np.clip(im, 0, 1)*255).astype(np.uint8))
print('title', N)
