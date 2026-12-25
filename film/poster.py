"""Poster from the finished portrait, with the lettering of the film's title. python film/poster.py [PORTRAIT.png OUT.png] -> renders/film/COME_HERE_Poster.png"""
import cv2, numpy as np, os, sys
from PIL import Image, ImageDraw, ImageFont
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); a = cv2.imread(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, 'renders/final_v2/07_Ghost_Portrait.png')).astype('f4')/255; h, w = a.shape[:2]
y = np.linspace(0, 1, h, dtype='f4')[:, None, None]; ss = lambda a_, b_, x: (lambda t: t*t*(3-2*t))(np.clip((x-a_)/(b_-a_), 0, 1)); a *= 1-.88*ss(.66, .90, y); a *= 1-.35*ss(.14, 0, y)
def line(s, font, size, base, track):
    S = 2; f = ImageFont.truetype(font, size*S); im = Image.new('L', (w*S, h*S)); d = ImageDraw.Draw(im); L = [d.textlength(c, font=f) for c in s]; x = (w*S-(sum(L)+track*S*(len(s)-1)))/2
    for c, l in zip(s, L): d.text((x, base*S), c, font=f, fill=255, anchor='ls'); x += l+track*S
    return np.asarray(im.resize((w, h), Image.LANCZOS)).astype('f4')/255
T = line('COME HERE', 'C:/Windows/Fonts/pala.ttf', 176, 1716, 34); s1 = line('someone is typing', 'C:/Windows/Fonts/palai.ttf', 46, 1812, 6); s2 = line('A SHORT FILM', 'C:/Windows/Fonts/pala.ttf', 26, 1916, 14)
gl = cv2.GaussianBlur(T, (0, 0), 14)*.30+cv2.GaussianBlur(T, (0, 0), 60)*.45; a += gl[..., None]*np.array([.46, .30, .22], 'f4'); t = np.clip(T*.94+s1*.62+s2*.42, 0, 1)[..., None]; a = a*(1-t)+t*np.array([.88, .89, .90], 'f4')
g = np.random.default_rng(1).normal(0, 1, (h, w)).astype('f4'); a += .010*cv2.GaussianBlur(g, (0, 0), .7)[..., None]*1.6; cv2.imwrite(sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, 'renders/film/COME_HERE_Poster.png'), (np.clip(a, 0, 1)*255+.5).astype(np.uint8)); print('poster', w, 'x', h)
