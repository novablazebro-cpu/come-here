"""The phone's screens the way a real phone shows them (drawn on the Colab machine, which has the Roboto fonts):
python3 film/ui3.py  -> textures/ui_idle.png ui_come.png ui_see.png and ui_type_00..10.jpg (the phone writes by itself), ui_type_01k..10k.jpg (the same with the key held down)"""
import os, math, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D); OUT = os.path.join(R, 'textures'); W, H, S = 1080, 2244, 2
FD = '/usr/lib/R/site-library/rmarkdown/rmd/h/bootstrap/css/fonts/'; FN = dict(l='RobotoLight.ttf', r='Roboto.ttf', m='RobotoMedium.ttf', b='RobotoBold.ttf')
def font(w, s): return ImageFont.truetype(FD+FN[w], round(s*S))
WHITE = (255, 255, 255)


class Page:
    """drawing at twice the size, so every edge is smooth"""
    def __init__(s, im): s.im = im.resize((W*S, H*S), Image.LANCZOS).convert('RGB'); s.d = ImageDraw.Draw(s.im, 'RGBA')
    def box(s, x0, y0, x1, y1, r, fill=None, line=None, w=0): s.d.rounded_rectangle([v*S for v in (x0, y0, x1, y1)], r*S, fill=fill, outline=line, width=round(w*S))
    def dot(s, x, y, r, fill=None, line=None, w=0): s.d.ellipse([v*S for v in (x-r, y-r, x+r, y+r)], fill=fill, outline=line, width=round(w*S))
    def poly(s, p, fill): s.d.polygon([(x*S, y*S) for x, y in p], fill=fill)
    def line(s, p, fill, w):
        s.d.line([(x*S, y*S) for x, y in p], fill=fill, width=round(w*S), joint='curve')
        for x, y in (p[0], p[-1]): s.dot(x, y, w/2, fill)
    def arc(s, x, y, r, a, b, fill, w): s.d.arc([v*S for v in (x-r, y-r, x+r, y+r)], a, b, fill=fill, width=round(w*S))
    def pie(s, x, y, r, a, b, fill): s.d.pieslice([v*S for v in (x-r, y-r, x+r, y+r)], a, b, fill=fill)
    def text(s, x, y, t, w, size, fill, at='lm'): s.d.text((x*S, y*S), t, font=font(w, size), fill=fill, anchor=at); return s.d.textlength(t, font=font(w, size))/S
    def width(s, t, w, size): return s.d.textlength(t, font=font(w, size))/S
    def glass(s, x0, y0, x1, y1, r, col, a):
        """a card: what lies behind it shows through a little, out of focus"""
        b = [round(v*S) for v in (x0, y0, x1, y1)]; sh = Image.new('L', s.im.size, 0); ImageDraw.Draw(sh).rounded_rectangle((b[0], b[1]+8*S, b[2], b[3]+8*S), r*S, fill=70); sh = sh.filter(ImageFilter.GaussianBlur(14*S)); s.im.paste(Image.new('RGB', s.im.size, (0, 0, 0)), (0, 0), sh)
        q = s.im.crop(b).filter(ImageFilter.GaussianBlur(26*S)); q = Image.blend(q, Image.new('RGB', q.size, col), a); m = Image.new('L', q.size, 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, q.width-1, q.height-1), r*S, fill=255); s.im.paste(q, b[:2], m); s.d = ImageDraw.Draw(s.im, 'RGBA')
    def done(s): return s.im.resize((W, H), Image.LANCZOS)


# ---------------------------------------------------------------- little pictures
def person(p, x, y, r, back, front): p.dot(x, y, r, back); p.dot(x, y-r*.22, r*.34, front); m = Image.new('L', p.im.size, 0); q = ImageDraw.Draw(m); q.ellipse([v*S for v in (x-r*.66, y+r*.24, x+r*.66, y+r*1.5)], fill=255); k = Image.new('L', p.im.size, 0); ImageDraw.Draw(k).ellipse([v*S for v in (x-r, y-r, x+r, y+r)], fill=255); m = Image.fromarray(np.minimum(np.asarray(m), np.asarray(k))); p.im.paste(Image.new('RGB', p.im.size, front), (0, 0), m); p.d = ImageDraw.Draw(p.im, 'RGBA')
def chat_sign(p, x, y, r, back, front): p.dot(x, y, r, back); p.box(x-r*.52, y-r*.46, x+r*.52, y+r*.30, r*.16, front); p.poly([(x-r*.52, y+r*.1), (x-r*.52, y+r*.62), (x-r*.1, y+r*.2)], front)
def padlock(p, x, y, k, c): p.arc(x, y-13*k, 12*k, 180, 360, c, 5*k); p.line([(x-9.6*k, y-13*k), (x-9.6*k, y-2*k)], c, 4.6*k); p.line([(x+9.6*k, y-13*k), (x+9.6*k, y-2*k)], c, 4.6*k); p.box(x-18*k, y-4*k, x+18*k, y+24*k, 5*k, c)
def storm(p, x, y, k, c, bolt): p.dot(x-15*k, y, 14*k, c); p.dot(x+3*k, y-9*k, 19*k, c); p.dot(x+20*k, y+1*k, 13*k, c); p.box(x-16*k, y-2*k, x+21*k, y+14*k, 7*k, c); p.poly([(x+5*k, y+8*k), (x-9*k, y+29*k), (x+1*k, y+29*k), (x-5*k, y+46*k), (x+15*k, y+22*k), (x+5*k, y+22*k), (x+12*k, y+8*k)], bolt)
def battery(p, x, y, part, c, fill): p.box(x-23, y-13, x+20, y+13, 7, None, c, 3.4); p.box(x+22, y-6, x+26, y+6, 2, c); p.box(x-18, y-8, x-18+33*part, y+8, 3, fill)
def signal(p, x, y, bars, c, off):
    for i in range(4): p.box(x+i*11, y+13-7-i*6.4, x+i*11+7.4, y+13, 2, c if i < bars else off)
def top(p, left, c=(240, 243, 250), weight='m'): p.text(64, 66, left, weight, 38, c); signal(p, W-168, 66, 1, c, (*c, 90)); battery(p, W-86, 66, .22, c, (238, 94, 82)); p.dot(W/2, 64, 19, (0, 0, 0))
def torch(p, x, y, c): p.poly([(x-15, y-34), (x+15, y-34), (x+15, y-22), (x+9, y-10), (x+9, y+34), (x-9, y+34), (x-9, y-10), (x-15, y-22)], c); p.box(x-3, y-2, x+3, y+12, 3, (40, 46, 58))
def camera(p, x, y, c): p.box(x-36, y-22, x+36, y+28, 9, c); p.box(x-14, y-32, x+14, y-14, 6, c); p.dot(x, y+3, 16, (40, 46, 58)); p.dot(x, y+3, 10, c)


# ---------------------------------------------------------------- the lock screen
def wallpaper(x0=1440, w=640):
    """his own photo of a country lane in the evening, with more sky above it"""
    a = np.asarray(Image.open(os.path.join(R, 'textures', 'real', 'night_backdrop.jpg')).convert('RGB')).astype('f4')/255; a = a[:, x0:x0+w]; k = W/w; up = 470; hi = 1180; sky = Image.fromarray((a[:up]*255).astype('u1')).resize((W, hi), Image.BICUBIC).filter(ImageFilter.GaussianBlur(5)); n = math.ceil((H-hi)/k); low = Image.fromarray((a[up:up+n]*255).astype('u1')).resize((W, H-hi), Image.LANCZOS)
    b = np.concatenate([np.asarray(sky), np.asarray(low)]).astype('f4')/255; y = np.linspace(0, 1, H)[:, None, None]; b = np.clip(b, 0, 1)**.90; g = b.mean(2, keepdims=True); b = g+(b-g)*1.25; b = b*np.array([.86, .92, 1.10])*(.66+.52*np.exp(-((y-.56)/.26)**2)); r = np.random.default_rng(3); return Image.fromarray((np.clip(b+r.normal(0, .006, b.shape), 0, 1)*255).astype('u1'))
CARD = (233, 236, 245)
def warning(p, y, a=.86): p.glass(40, y, W-40, y+196, 60, CARD, a); p.dot(130, y+98, 50, (62, 92, 150)); storm(p, 127, y+88, .92, WHITE, (255, 205, 80)); n = p.text(214, y+68, 'Severe weather warning', 'm', 47, (26, 29, 36)); p.text(214+n+16, y+68, '\u2022 2h', 'r', 41, (88, 93, 106)); p.text(214, y+130, 'Thunderstorm and strong wind until 05:00', 'r', 42.5, (34, 37, 46))
def lock(message=None):
    p = Page(WALL); top(p, 'Emergency calls only'); padlock(p, W/2, 176, 1.05, (240, 243, 250)); sh = Image.new('L', p.im.size, 0); ImageDraw.Draw(sh).text((W/2*S, 436*S), '3:07', font=font('r', 306), fill=105, anchor='mm'); p.im.paste(Image.new('RGB', p.im.size, (0, 0, 0)), (0, 0), sh.filter(ImageFilter.GaussianBlur(12*S))); p.d = ImageDraw.Draw(p.im, 'RGBA'); p.text(W/2, 430, '3:07', 'r', 306, (246, 248, 253), 'mm')
    t = 'Sun, 13 October'; n = p.width(t, 'm', 54)+118+p.width('11\u00b0', 'm', 54); x = W/2-n/2; x += p.text(x, 640, t, 'm', 54, (240, 243, 250)); storm(p, x+62, 632, .82, (240, 243, 250), (255, 214, 110)); p.text(x+104, 640, '11\u00b0', 'm', 54, (240, 243, 250))
    if message:
        y = 772; p.glass(40, y, W-40, y+452, 76, CARD, .955); person(p, 132, y+108, 58, (108, 120, 146), (232, 236, 245)); p.dot(174, y+150, 28, CARD); chat_sign(p, 174, y+150, 23, (26, 106, 226), WHITE); n = p.text(222, y+78, 'Unknown number', 'm', 57, (20, 22, 28)); p.text(222+n+18, y+79, '\u2022 now', 'm', 46, (58, 62, 74)); p.dot(W-108, y+78, 31, (206, 211, 224)); p.line([(W-120, y+73), (W-108, y+85), (W-96, y+73)], (52, 56, 68), 5.4)
        p.text(217, y+208, message, 'm', 130, (6, 7, 10)); p.text(222, y+372, 'Reply', 'b', 51, (8, 58, 168)); p.text(222+p.width('Reply', 'b', 51)+84, y+372, 'Mark as read', 'b', 51, (8, 58, 168)); warning(p, y+452+20)
    else: warning(p, 772)
    for x, f in ((138, torch), (W-138, camera)): p.dot(x, 2052, 74, (24, 30, 42, 150)); f(p, x, 2052, (240, 243, 250))
    p.box(W/2-180, H-44, W/2+180, H-33, 6, (235, 238, 246)); return p.done()


# ---------------------------------------------------------------- the last screen: a chat, and a keyboard that nobody touches
BG, BAR, IN, SENT, KEY, SOFT, INK, DIM = (15, 17, 23), (24, 27, 35), (47, 51, 62), (24, 92, 214), (70, 74, 86), (48, 51, 61), (236, 239, 246), (150, 156, 170); KB = 1496; TXT = 'Come here'
WORDS = [('I', 'The', "I'm"), ('Can', 'Come', 'Could'), ('Could', 'Come', 'Cool'), ('Coming', 'Come', 'Compare'), ('comes', 'Come', 'coming'), ('to', 'here', 'on'), ('home', 'here', 'have'), ('hello', 'here', 'help'), ('hers', 'here', 'her'), ('heres', 'here', 'hereby'), ('I', 'The', "I'm")]
def bubble(p, y, t, mine, size=62, gap=0):
    """one message that ends at height y; returns where it begins"""
    w = p.width(t, 'r', size)+88; h = size+66; x0 = W-46-w if mine else 46; p.box(x0, y-h, x0+w, y, 58, SENT if mine else IN); p.box(*((W-46-60, y-60, W-46, y) if mine else (46, y-60, 106, y)), 18, SENT if mine else IN); p.text(x0+44, y-h/2-1, t, 'r', size, WHITE if mine else INK); return y-h
def keyboard(p, n, down):
    p.d.rectangle([0, KB*S, W*S, H*S], fill=(32, 34, 42)); w = WORDS[n]
    for i, t in enumerate(w): p.text(W*(2*i+1)/6, KB+58, t, 'm' if i == 1 else 'r', 47, INK if i == 1 else (205, 209, 219), 'mm')
    for i in (1, 2): p.box(W*i/3-1.5, KB+34, W*i/3+1.5, KB+82, 1, (78, 82, 94))
    up = n == 0 or n == 10; ch = TXT[n-1] if 0 < n < 10 else None; y0 = KB+116; ph, kh = 143, 121; at = {}
    def key(x, y, w_, t, back=KEY, size=60, lab=None):
        hot = down and lab is not None and lab == ch; p.box(x+5, y, x+w_-5, y+kh, 17, tuple(min(255, c+62) for c in back) if hot else back)
        if t: p.text(x+w_/2, y+kh/2-2, t, 'r', size, INK, 'mm')
        if hot: at['k'] = (x, y, w_, t)
    sh = lambda t: t.upper() if up or (n == 1 and down and t == 'c') else t; m = 5; kw = (W-2*m)/10
    for i, c in enumerate('qwertyuiop'): key(m+i*kw, y0, kw, sh(c), lab=c)
    for i, c in enumerate('asdfghjkl'): key(m+(i+.5)*kw, y0+ph, kw, sh(c), lab=c)
    for i, c in enumerate('zxcvbnm'): key(m+(i+1.5)*kw, y0+2*ph, kw, sh(c), lab='C' if c == 'c' else c)
    y = y0+2*ph; key(m, y, kw*1.5, '', SOFT); x = m+kw*.75; c = (120, 170, 255) if up else INK; yy = y+kh/2; p.poly([(x, yy-30), (x+29, yy+1), (x+13, yy+1), (x+13, yy+27), (x-13, yy+27), (x-13, yy+1), (x-29, yy+1)], c); key(m+8.5*kw, y, kw*1.5, '', SOFT); x = m+kw*9.25; p.poly([(x-38, yy), (x-14, yy-23), (x+34, yy-23), (x+34, yy+23), (x-14, yy+23)], INK); p.line([(x-2, yy-10), (x+18, yy+10)], SOFT, 5); p.line([(x+18, yy-10), (x-2, yy+10)], SOFT, 5)
    y = y0+3*ph; key(m, y, kw*1.5, '?123', SOFT, 46); key(m+1.5*kw, y, kw, ',', SOFT); key(m+2.5*kw, y, kw, '', SOFT); x, yy = m+3*kw, y+kh/2; p.dot(x, yy, 26, None, INK, 4.6); p.dot(x-9, yy-6, 3.6, INK); p.dot(x+9, yy-6, 3.6, INK); p.arc(x, yy+1, 13, 20, 160, INK, 4.4); key(m+3.5*kw, y, kw*4, 'English', KEY, 38, ' '); key(m+7.5*kw, y, kw, '.', SOFT); key(m+8.5*kw, y, kw*1.5, '', (58, 112, 214)); x = m+9.25*kw; p.line([(x-26, yy), (x+26, yy)], WHITE, 6); p.line([(x+8, yy-18), (x+26, yy), (x+8, yy+18)], WHITE, 6)
    if at and ch != ' ': x, y, w_, t = at['k']; x0, x1 = max(4, x-12), min(W-4, x+w_+12); p.box(x0, y-152, x1, y+20, 26, (112, 117, 133)); p.box(x+5, y-20, x+w_-5, y+kh, 17, (112, 117, 133)); p.text((x0+x1)/2, y-76, t, 'r', 92, WHITE, 'mm')
    p.box(W/2-170, H-34, W/2+170, H-24, 5, (200, 204, 214))
def chat(n, down=False):
    p = Page(Image.new('RGB', (W, H), BG)); y = KB-172; sent = n == 10
    if sent: y = bubble(p, y-54, TXT, True); p.text(W-58, y+158, '3:07 \u2022 Delivered', 'r', 38, DIM, 'rm'); y -= 46
    y = bubble(p, y, 'are you asleep?', False); p.text(W/2, y-46, 'Yesterday \u2022 23:41', 'm', 38, DIM, 'mm'); y -= 104
    y = bubble(p, y, 'candles are out already', True)-14; y = bubble(p, y, 'same here', True)-34; y = bubble(p, y, 'the storm scares me', False)-14; y = bubble(p, y, 'power is out again', False); p.text(W/2, y-46, 'Yesterday \u2022 22:58', 'm', 38, DIM, 'mm'); y -= 104; y = bubble(p, y, 'good night then', True)
    p.d.rectangle([0, 0, W*S, 262*S], fill=BAR); top(p, '3:07'); p.line([(92, 160), (62, 190), (92, 220)], INK, 6); p.line([(64, 190), (112, 190)], INK, 6); p.dot(200, 190, 50, (196, 116, 92)); p.text(200, 191, 'M', 'm', 54, WHITE, 'mm'); p.text(276, 190, 'Maya', 'm', 60, INK); x = 822; p.box(x-34, 170, x+12, 210, 8, None, INK, 5.4); p.poly([(x+16, 186), (x+34, 172), (x+34, 208), (x+16, 194)], INK); x = 920; p.arc(x+10, 180, 32, 95, 175, INK, 12); p.dot(x-20, 178, 8, INK); p.dot(x+7, 210, 8, INK); [p.dot(1016, 190+q, 5.4, INK) for q in (-19, 0, 19)]
    p.d.rectangle([0, (KB-150)*S, W*S, KB*S], fill=BG); y = KB-76; p.dot(76, y, 44, SOFT); p.line([(58, y), (94, y)], INK, 5.6); p.line([(76, y-18), (76, y+18)], INK, 5.6); p.box(142, y-59, W-158, y+59, 59, (42, 46, 57)); x = W-218; p.dot(x, y, 25, None, DIM, 4.6); p.dot(x-9, y-6, 3.4, DIM); p.dot(x+9, y-6, 3.4, DIM); p.arc(x, y+1, 12, 20, 160, DIM, 4.4)
    t = TXT[:n] if n < 10 else ''
    if t: a = p.text(190, y, t, 'r', 68, INK); a = p.width(t+'|', 'r', 68)-p.width('|', 'r', 68)
    else: a = 0; p.text(202, y, 'Text message', 'r', 60, (128, 134, 150))
    p.box(194+a, y-37, 199.5+a, y+37, 2, (110, 165, 255)); x = W-80; on = bool(t) or (sent and down); p.dot(x, y, 60 if sent and down else 54, (90, 150, 255) if sent and down else (40, 112, 232) if on else SOFT)
    if on: p.poly([(x-22, y-26), (x+32, y), (x-22, y+26), (x-14, y+4), (x+6, y), (x-14, y-4)], WHITE)
    else: p.box(x-9, y-28, x+9, y+6, 9, INK); p.arc(x, y-4, 19, 0, 180, INK, 5); p.line([(x, y+16), (x, y+27)], INK, 5)
    keyboard(p, n, down); return p.done()
if __name__ == '__main__':
    WALL = wallpaper(*[int(v) for v in sys.argv[1:3]]); lock().save(os.path.join(OUT, 'ui_idle.png')); lock('Come here').save(os.path.join(OUT, 'ui_come.png')); lock('I see you').save(os.path.join(OUT, 'ui_see.png'))
    for n in range(11): chat(n).save(os.path.join(OUT, 'ui_type_%02d.jpg' % n), quality=95); n and chat(n, True).save(os.path.join(OUT, 'ui_type_%02dk.jpg' % n), quality=95)
    print('UI drawn, mean colour', [np.asarray(Image.open(os.path.join(OUT, f))).reshape(-1, 3).mean(0).round().astype(int).tolist() for f in ('ui_come.png', 'ui_type_04.jpg')])
