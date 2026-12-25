"""Soundtrack of the short film, made from nothing but maths. python film/sound_film.py -> film/sound.wav and film/test/sound.png (loudness and spectrum to check by eye)"""
import numpy as np, os, sys
from scipy import signal as sg
from scipy.io import wavfile
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); import timeline as TL
SR = 48000; FPS = TL.FPS; N = int(TL.TOTAL/FPS*SR); t = np.arange(N)/SR; r = np.random.default_rng(7); at = lambda p, f: TL.at(p, f)/FPS
def filt(x, kind, f, o=2): return sg.sosfilt(sg.butter(o, f, kind, fs=SR, output='sos'), x)
bp = lambda x, a, b, o=2: filt(x, 'bandpass', [a, b], o); lp = lambda x, f, o=2: filt(x, 'lowpass', f, o); hp = lambda x, f, o=2: filt(x, 'highpass', f, o)
noise = lambda k=N: r.normal(0, 1, int(k)); norm = lambda x: x/(np.abs(x).max()+1e-12); env = lambda pts: np.interp(t, *zip(*pts)); U = lambda d: np.arange(int(d*SR))/SR
dry, wet = np.zeros((N, 2)), np.zeros((N, 2))
def put(x, when, g=1., pan=0., w=.0):
    """w: how much of it goes into the echo of the room"""
    i = int(when*SR); k = min(len(x), N-i)
    if k <= 0: return
    s = np.stack([x[:k]*np.sqrt(.5*(1-pan)), x[:k]*np.sqrt(.5*(1+pan))], 1)*g; dry[i:i+k] += s; wet[i:i+k] += s*w
def fat(x, k=.5, lo=190, hi=1000):
    """small speakers cannot play deep bass: add its overtones, one to three octaves up, that follow the same swell"""
    b = lp(x, 170, 3); e = np.sqrt(np.maximum(lp(b*b, 12, 1), 0))+1e-4*np.abs(b).max()+1e-9; h = bp(np.tanh(2.5*b/e)*e, lo, hi)+.8*bp(np.abs(b), lo, hi); return x+k*h
def pink(k): X = np.fft.rfft(noise(k)); f = np.maximum(np.arange(len(X)), 1); return norm(np.fft.irfft(X/np.sqrt(f), int(k)))
# ------------------------------------------------------------------ storm
A0, A1 = 0., at('act1', 580); W0, W1 = at('act1', 1), at('act1', 121); hush = at('act1', 556); seg = int((A1+.3)*SR)
rain = [bp(pink(seg), 350, 9000)+.5*bp(pink(seg), 90, 400) for _ in (0, 1)]; e = np.interp(t[:seg], [0, 1.2, W1-.05, W1+.05, hush, A1-.10, A1+.02], [0, 1, 1, .52, .52, .16, 0])
for c in (0, 1): dry[:seg, c] += .115*norm(rain[c])*e*(1+.18*np.sin(2*np.pi*.13*t[:seg]+c))
for k in range(int(46*(A1-1))):                                                      # single drops on the pane
    when = r.uniform(.8, A1-.4); u = U(.018); f = r.uniform(1800, 5200); close = 1. if W0 < when < W1 else .35; put(np.sin(2*np.pi*f*u*(1+.6*u/.018))*np.exp(-u*r.uniform(260, 600)), when, r.uniform(.004, .022)*close, r.uniform(-.8, .8))
def thunder(d, close):
    k = int(d*SR); u = U(d); b = np.cumsum(noise(k)); b = hp(b-np.linspace(b[0], b[-1], len(b)), 24); b = norm(lp(b, 70+130*close))+(.34+.22*close)*norm(bp(b, 150, 520+900*close, 1)*(.55+.45*norm(lp(np.abs(noise(k)), 11)))); g = np.zeros(k)
    for _ in range(int(5+r.integers(0, 5))): c = r.uniform(.05, d*.55); w = r.uniform(.12, .5); g += r.uniform(.35, 1)*np.exp(-((u-c)/w)**2)
    g = norm(g+.4*np.exp(-u/(d*.3)))*np.minimum(1, u/.03)*np.clip((d-u)/.8, 0, 1); x = b*g
    if close > .5: n_ = int(.9*SR); q = U(.9)[:n_]; cr = bp(noise(n_), 300, 6500)*np.exp(-7*q)*(.4+.6*(lp(np.abs(noise(n_)), 60) > .72)); x[:n_] += .75*close*norm(cr)
    return norm(fat(x, .5))
for f, dl, g, cl in ((22, 1.3, .50, .4), (78, .8, .46, .6), (150, 1.5, .34, .3), (236, .7, .42, .5), (292, 1.4, .42, .3), (352, .9, .34, .4), (425, 1.6, .28, .2), (541, .03, .95, 1.)): put(thunder(4.6, cl), at('act1', f)+dl, g, r.uniform(-.3, .3), .15)
put(thunder(5.5, .2), .35, .22)
# ------------------------------------------------------------------ asleep
def breath(d, lo, hi, a=1.4): u = U(d); return norm(bp(noise(len(u)), lo, hi))*np.sin(np.pi*u/d)**a
for k in range(-1, 7):
    c = at('act1', 1)+k*92/FPS
    for off, d, g, lo, hi in ((.25, 1.35, .013, 500, 2400), (2.05, 1.6, .018, 300, 1500)):
        if at('act1', 124) < c+off < at('act1', 535): put(breath(d, lo, hi), c+off, g*(1.7 if at('act1', 265) < c+off < at('act1', 361) else 1), .1)
# ------------------------------------------------------------------ phone
def buzz(d, wood):
    u = U(d); x = np.tanh(2.8*np.sin(2*np.pi*162*u+.4*np.sin(2*np.pi*29*u)))*np.clip(np.minimum(u/.02, (d-u)/.05), 0, 1); y = lp(x, 1500)*.6
    if wood: y += .8*bp(x*(1+.5*np.sign(np.sin(2*np.pi*54*u))), 180, 900)+.22*bp(noise(len(u))*np.maximum(0, np.sin(2*np.pi*162*u)), 1200, 3800)
    return norm(y)
for o in (0, 18): put(buzz(.40, 1), at('act1', 395+o), .30, -.25, .12); u = U(.9); put(np.sin(2*np.pi*2093*u)*np.exp(-5*u)*(1+.6*np.sin(2*np.pi*81*u)), at('act1', 397+o), .012, .1, .2)
for o in (0, 16): put(buzz(.34, 0), at('act2b', 379+o), .24, .1, .12)
# ------------------------------------------------------------------ she stands by the bed
def hit(g, f0, bright=1.):
    u = U(2.6); sub = np.sin(2*np.pi*(f0*u+24*(1-np.exp(-u*9))/9))*np.exp(-2.2*u); scr = sum(np.sin(2*np.pi*f*u*(1-.02*u)+i*2.1) for i, f in enumerate((1318, 1397, 1976, 2093, 2794, 2960)))*np.exp(-3*u)*np.minimum(1, u/.004); th = lp(noise(len(u)), 240)*np.exp(-8*u); return g*(fat(sub, .55)+.10*bright*scr+1.1*th)
put(hit(.50, 38, 1.2), at('act1', 541), 1, 0, .35); wh = breath(1.5, 700, 4200, .9)*(1+.7*np.sin(2*np.pi*7*U(1.5))); put(wh, at('act1', 557), .050, -.55, .5)
# ------------------------------------------------------------------ the mansion: tone, wind, clock
M0, OFF1 = at('act2a', 1), at('act3a', 121); T1 = at('act3a', 145); T9 = at('act3a', 248); K0, SN, BL = at('act3b', 1), at('act3b', 67), at('act3b', 90); DR, PH = at('act3b', 93), at('act3b', 217); PX = at('act3b', 342); TI = at('title', 0)
lev = env([(0, 0), (M0, 0), (M0+1.2, .10), (at('act2a', 84), .16), (at('act2a', 86), .62), (at('act2b', 1), .62), (at('act2b', 262), .8), (at('act2b', 290), 1.05), (at('act2b', 300), .32), (at('act2b', 349), .5), (at('act3a', 1), .7), (OFF1-.1, 1.25), (OFF1+.05, .10), (T1-.05, .08), (T1, .9), (T9, 1.2), (T9+.05, .0), (K0, .0), (K0+.05, 1.1), (SN, 1.25), (SN+.05, .45), (BL, .4), (BL+.05, .0), (DR-.02, .0), (DR+.6, .30), (at('act3b', 135), .35), (at('act3b', 137), .8), (PH-.5, .7), (PH, .08), (PX, .16), (PX+.05, 0), (N/SR, 0)])
for c in (0, 1):
    hum = norm(lp(noise(), 90, 4))*.5+.35*np.sin(2*np.pi*(41.2+.15*c)*t+.6*np.sin(2*np.pi*.11*t))+.18*np.sin(2*np.pi*(61.9-.2*c)*t); wind = norm(bp(noise(), 230, 600)*(.35+.65*norm(lp(np.abs(noise()), .5, 1)))); dry[:, c] += (.17*hum+.028*norm(bp(np.tanh(3.*hum), 180, 520))+.050*wind*(1+.6*np.sin(2*np.pi*.09*t+c)))*lev
ring = env([(0, 0), (M0, 0), (M0+.9, 1), (at('act2a', 80), .5), (at('act2a', 120), 0), (SN, 0), (SN+.3, .8), (BL, 0), (N/SR, 0)]); dry += (.0075*np.sin(2*np.pi*3150*t)*ring)[:, None]
k = 0; when = at('act2a', 88)
while when < at('act3a', 54): u = U(.09); put((np.sin(2*np.pi*(1850 if k % 2 else 1540)*u)+.6*noise(len(u)))*np.minimum(1, u/.0006)*np.exp(-75*u), when, .050, .35, .9); when += 1.; k += 1
put(breath(.62, 600, 3800, .5)*np.linspace(.4, 1, int(.62*SR)), at('act2a', 31), .16, 0, .15)                                               # the gasp
def creak(d, f0): u = U(d); ph = np.cumsum(f0*(1+.5*np.sin(np.pi*u/d)+.12*lp(noise(len(u)), 9)*8))/SR; x = (np.diff(np.floor(ph), prepend=0) > 0).astype(float); return norm(bp(sg.lfilter([1], [1, -.93], x), 260, 2600)+.5*bp(x, 900, 1400))*np.sin(np.pi*u/d)**.6
for f, d, p in ((124, .42, 58), (139, .55, 44), (158, .50, 66), (182, .62, 38), (207, .35, 72)): put(creak(d, p), at('act2a', f), .085, -.1, .4)
for f, d, g in ((120, 1.1, .05), (142, 1.5, .075), (180, .9, .045), (232, .7, .03)): u = U(d); put(norm(bp(noise(len(u)), 900, 7000)*(.3+norm(lp(np.abs(noise(len(u))), 14))))*np.sin(np.pi*u/d), at('act2a', f), g, .1, .2)
# ------------------------------------------------------------------ his steps, taken from the walk itself (a heel lands every 15.5 frames)
def foot(q): u = U(.32); return fat(.9*np.sin(2*np.pi*(72*u-60*u*u))*np.exp(-26*u), .8)+.42*norm(bp(noise(len(u)), 700, 3600))*np.exp(-38*u)+.10*q*norm(bp(noise(len(u)), 200, 700))*np.exp(-14*u)
for s0, s1, st in ((1, 108, 0.), (109, 204, .25)):
    for o in (0., .5):
        for c in range(0, 6):
            f = s0+(c-st-o)*31
            if s0 <= f < s1: put(foot(r.random()), at('act2b', int(f)), r.uniform(.15, .20), .12 if o else -.12, .5); (r.random() < .35) and put(creak(r.uniform(.25, .5), r.uniform(40, 80)), at('act2b', int(f))+.06, .030, r.uniform(-.3, .3), .6)
when, per = at('act2b', 6), 1.9                                                       # nervous breath, stops when he sees her, returns shaking
while when < at('act3a', 118):
    quiet = at('act2b', 262) < when < at('act2b', 292) or at('act3a', 30) < when < at('act3a', 74)
    for d, g, lo, hi in ((.55*per*.5, .030, 900, 3200), (.75*per*.5, .042, 500, 2100)): quiet or put(breath(d, lo, hi), when, g, -.05, .1); when += d*1.25
    per = max(.85, per*.955)
# ------------------------------------------------------------------ strings that never resolve
cl = sum(sg.sawtooth(2*np.pi*(f*(1+.0022*np.sin(2*np.pi*(4.6+.3*i)*t+i)))*t+i) for i, f in enumerate((233.1, 246.9, 261.6, 311.1, 329.6, 466.2, 493.9))); cl = norm(lp(cl, 1500)); m1 = at('act2b', 265)
e = env([(0, 0), (at('act2b', 205), 0), (m1-.3, .22), (m1+.12, .95), (at('act2b', 288), .85), (at('act2b', 292), 0), (at('act2b', 395), 0), (at('act3a', 1), .16), (at('act3a', 60), .40), (OFF1-.1, 1.), (OFF1, 0), (T1, 0), (T1+.08, .5), (at('act3a', 159), .45), (at('act3a', 161), .05), (at('act3a', 164), .85), (at('act3a', 199), .7), (at('act3a', 201), .1), (at('act3a', 205), 1.), (T9-.02, 1.5), (T9, 0), (K0, 0), (K0+.05, .9), (SN-.05, 1.35), (SN, 0), (N/SR, 0)]); dry += (.075*cl*e)[:, None]; wet += (.05*cl*e)[:, None]
put(hit(.20, 40, .5), m1, 1, .2, .5); u = U(.55); put(norm(bp(noise(len(u)), 300, 2600))*np.sin(np.pi*u/.55)**2, at('act2b', 289), .10, -.2, .3)
# ------------------------------------------------------------------ candle, neck, failing light
u = U(.5); put(norm(bp(noise(len(u)), 300, 1500))*np.minimum(1, u/.02)*np.exp(-8*u), at('act3a', 53), .10, .5, .5)
def crack(n_, g=1.): x = np.zeros(int(.22*SR)); [x.__setitem__(slice(i, i+240), x[i:i+240]+noise(240)*np.exp(-np.arange(240)/42)*r.uniform(.5, 1)) for i in (r.uniform(0, .13, n_)*SR).astype(int)]; return norm(bp(x, 900, 6000))*g
for f in (67, 89, 111): put(crack(5), at('act3a', f), .055, .0, .9)
def zap(a, b, p='act3a', g=.10): u = U((b-a+1)/FPS); put(np.sign(np.sin(2*np.pi*100*u))*bp(noise(len(u)), 1800, 7000)*np.exp(-6*u), at(p, a), g, r.uniform(-.4, .4), .2)
for a, b in ((109, 111), (114, 116), (119, 121), (147, 149), (158, 160), (165, 167), (196, 198), (199, 201), (246, 248)): zap(a, b)
for f, g, f0 in ((145, .42, 44), (164, .55, 41), (205, .72, 38)): put(hit(g, f0), at('act3a', f), .8, 0, .35)
def scream(d, lo, top, seed):
    u = U(d); q = u/d; f = lo+70*q+top*np.clip((q-.36)/.5, 0, 1)**1.7; f = f*(1+.018*np.sin(2*np.pi*6.3*u)+.06*lp(noise(len(u)), 40)); ph = 2*np.pi*np.cumsum(f)/SR; s = sg.sawtooth(ph)+.55*sg.sawtooth(ph*1.503+1)+.9*noise(len(u))*(.25+.6*q); s = s*(1-.75*(1-q)**2*(np.sin(2*np.pi*27*u) > 0)); v = .9*bp(s, 750, 1350)+.8*bp(s, 1500, 2500)+.5*bp(s, 2900, 4200); return norm(np.tanh(1.8*norm(v)))*np.minimum(1, u/.25)*(.25+.75*q**1.4)*np.clip((d-u)/.012, 0, 1)
put(scream(T9-at('act3a', 214), 95, 980, 0), at('act3a', 214), .42, 0, .7)
# ------------------------------------------------------------------ the kill
put(hit(.60, 40, .8), K0, .8, 0, .4)
for f, d, g in ((5, .34, .13), (15, .26, .15), (25, .40, .13), (37, .22, .15), (45, .30, .12), (55, .45, .10)): u = U(d); x = sg.sawtooth(2*np.pi*(118+26*np.sin(2*np.pi*3*u))*u)*(np.sin(2*np.pi*21*u) > -.2); put(norm(bp(x+.9*noise(len(u)), 380, 1500))*np.sin(np.pi*u/d)**.7, at('act3b', f), g, .15, .4)
for f in range(12, 64, 6): u = U(.22); put(norm(bp(noise(len(u)), 500, 4000))*np.sin(np.pi*u/.22)**2, at('act3b', f+int(r.integers(0, 3))), .035, .1, .3)
put(crack(9), SN, 1.30, .05, .8); u = U(.3); put(np.sin(2*np.pi*(95*u-90*u*u))*np.exp(-16*u), SN, .35, 0, .4)
thud = lambda: (lambda u: fat(np.sin(2*np.pi*(64*u-46*u*u))*np.exp(-11*u), .9)+.45*norm(lp(noise(len(u)), 700))*np.exp(-15*u))(U(.6)); put(thud(), BL+.14, .62, .05, .5); put(thud(), BL+.27, .26, -.05, .5)
for o in (.33, .47, .56): u = U(.12); put(norm(bp(noise(len(u)), 900, 5200))*np.exp(-60*u)+.4*np.sin(2*np.pi*740*u)*np.exp(-50*u), BL+o, .11*(1-(o-.33)*2), -.3, .5)
# ------------------------------------------------------------------ dragged away: the cloth on the boards follows the pull, frame by frame
S0, S1, S2 = 135, 149, 163; sm = lambda x: (lambda v: v*v*(3-2*v))(np.clip(x, 0, 1)); fr = np.arange(93, 217); pos = .20*sm((fr-S0)/5)+.34*sm((fr-S1)/6)+3.3*(np.maximum(0, fr-S2)/46)**1.55; vel = np.gradient(pos)*FPS; tt = np.array([at('act3b', int(f)) for f in fr]); v = np.interp(t, tt, vel, left=0, right=0); far = np.interp(t, tt, 1/(1+.55*pos), left=0, right=0)
scr = norm(bp(noise(), 260, 1900)*(.45+.55*norm(lp(np.abs(noise()), 22)))); x = scr*np.minimum(1, v/1.1)**.8*far*.24; dry += x[:, None]*.8; wet += x[:, None]*.6
put(hit(.42, 42, .5), at('act3b', S0), 1, 0, .5); put(thud(), at('act3b', S1), .22, 0, .5); u = U(.12); put(norm(bp(noise(len(u)), 1500, 6000))*np.sin(np.pi*u/.12), at('act3b', 114), .022, -.2, .2)
u = U(3.6); mo = np.sin(2*np.pi*np.cumsum(172-26*u/3.6+3*np.sin(2*np.pi*4.4*u))/SR); put(norm(bp(mo+.3*np.sign(mo), 140, 900))*np.sin(np.pi*u/3.6)**1.2, at('act3b', 160), .055, 0, 1.4)
# ------------------------------------------------------------------ the phone types
TY = [233, 259, 264, 268, 275, 287, 291, 296, 299, 305, 327]
for f in TY[1:10]: u = U(.05); put(np.sin(2*np.pi*r.uniform(1050, 1250)*u)*np.exp(-150*u)+.25*noise(len(u))*np.exp(-500*u), at('act3b', f), .17, -.05, .12)
u = U(.42); put(np.sin(2*np.pi*(420*u+900*u*u))*np.sin(np.pi*u/.42)**1.5, at('act3b', 327), .13, 0, .3); u = U(.05); put(noise(len(u))*np.exp(-300*u), PX, .18, 0, .4); u = U(2.2); put(fat(np.sin(2*np.pi*(46*u-4*u*u))*np.exp(-1.9*u), .4), PX, .60, 0, .2)
# ------------------------------------------------------------------ music box: once, far off, in the storm; and again under the title
def note(f, d=2.8): u = U(d); return (np.sin(2*np.pi*f*u)+.45*np.sin(2*np.pi*f*2.01*u)*np.exp(-2*u)+.22*np.sin(2*np.pi*f*5.04*u)*np.exp(-9*u))*np.exp(-2.1*u)*np.minimum(1, u/.002)
SONG = ((0, 987.8), (.62, 784.), (1.24, 740.), (1.86, 659.3), (2.95, 740.), (3.57, 587.3), (4.45, 659.3))
for a, f in SONG: put(note(f*1.003), at('act1', 130)+a*1.15, .016, .4, 1.6)
for a, f in SONG[:6]: put(note(f*(1-.006*(a/4))), TI+.55+a*.98, .060, .1, 1.1)
u = U(.10); put((np.sin(2*np.pi*1690*u)+.7*noise(len(u)))*np.minimum(1, u/.0006)*np.exp(-70*u), at('title', 78), .16, 0, 1.2)                                      # 3:08
put(note(311.1, 3.6), TI+4.15, .075, 0, 1.2); seg = int(TI*SR); k = N-seg; e = np.interp(np.arange(k)/SR, [0, 1.4, k/SR-1.4, k/SR], [0, 1, 1, 0])
for c in (0, 1): dry[seg:, c] += .060*norm(bp(pink(k), 350, 8000))*e
put(thunder(5.2, .5), TI+.02, .50, 0, .2)
# ------------------------------------------------------------------ rooms and master
def echo(x, d, a, lo): k = int(d*SR); q = np.arange(k)/SR; ir = np.stack([lp(noise(k), lo)*np.exp(-q*a) for _ in (0, 1)], 1); ir[:int(.011*SR)] = 0; [ir.__setitem__((int(s*SR), c), g_) for c in (0, 1) for s, g_ in ((.013+.004*c, 1.6), (.027-.003*c, 1.1), (.041+.005*c, .8))]; ir /= np.sqrt((ir**2).sum(0)); return np.stack([sg.fftconvolve(x[:, c], ir[:, c])[:N] for c in (0, 1)], 1)
i = int(A1*SR); a_, b_ = wet.copy(), wet.copy(); a_[i:] = 0; b_[:i] = 0; st = dry.copy(); st[i:] = 0; st = (st+echo(a_, .7, 8., 4200)*.7)*env([(0, 1), (hush+.5, 1), (A1-.02, .10), (A1+.03, 0), (N/SR, 0)])[:, None]; ho = dry.copy(); ho[:i] = 0; ho[i:int(M0*SR)] = 0; mix = st+ho+echo(b_, 2.6, 2.9, 3600)          # the storm is cut dead when he crosses over
mix = sg.sosfilt(sg.butter(2, 26, 'highpass', fs=SR, output='sos'), mix, axis=0); mix = np.tanh(mix*1.35); mix *= .90/np.abs(mix).max(); mix *= np.minimum(1, np.minimum(t/.5, (N/SR-t)/.8))[:, None]
wavfile.write(os.path.join(D, 'sound.wav'), SR, (mix*32767).astype(np.int16))
# ------------------------------------------------------------------ a picture of the sound, to check timing by eye
import cv2
f, tm, S = sg.spectrogram(mix.mean(1)[::4], SR/4, nperseg=1024, noverlap=512); S = 10*np.log10(S+1e-12); S = np.clip((S-S.max()+75)/75, 0, 1); im = cv2.resize((S[::-1]*255).astype(np.uint8), (1800, 360)); im = cv2.applyColorMap(im, cv2.COLORMAP_INFERNO); rm = np.sqrt(sg.fftconvolve(mix.mean(1)**2, np.ones(2400)/2400, 'same').clip(0))[::max(1, N//1800)][:1800]; g = np.full((160, 1800, 3), 22, np.uint8); [cv2.line(g, (x, 159), (x, 159-int(150*min(1, v/.45))), (200, 170, 90), 1) for x, v in enumerate(rm)]
p = np.vstack([im, g])
for nm, s in (('storm', W0), ('asleep', at('act1', 121)), ('face', at('act1', 265)), ('buzz', at('act1', 395)), ('HER', at('act1', 541)), ('eyes', M0), ('bed', at('act2a', 85)), ('walk', at('act2b', 1)), ('mirror', at('act2b', 205)), ('see you', at('act2b', 379)), ('waits', at('act3a', 1)), ('1', T1), ('3', at('act3a', 205)), ('kill', K0), ('snap', SN), ('drag', at('act3b', 135)), ('types', at('act3b', 259)), ('title', TI)): x = int(s*SR/N*1800); cv2.line(p, (x, 0), (x, 520), (255, 255, 255), 1); cv2.putText(p, nm, (x+3, 14 if len(nm) > 2 else 30), 0, .42, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(os.path.join(D, 'test', 'sound.png'), p); db = lambda a, b: 20*np.log10(np.sqrt((mix[int(a*SR):int(b*SR)]**2).mean())+1e-9)
print('SOUND %.1f s, peak %.2f | dB: storm %.0f, asleep %.0f, HER %.0f, silence after %.0f, walk %.0f, mirror %.0f, dark before %.0f, scream %.0f, snap %.0f, after %.0f, drag %.0f, typing %.0f, title %.0f' % (N/SR, np.abs(mix).max(), db(W0+1, W0+4), db(at('act1', 200), at('act1', 260)), db(at('act1', 541), at('act1', 551)), db(A1+.1, M0+.4), db(at('act2b', 20), at('act2b', 100)), db(m1, m1+.6), db(OFF1+.3, T1-.1), db(T9-.6, T9), db(SN, SN+.2), db(SN+.5, BL), db(at('act3b', 170), at('act3b', 200)), db(at('act3b', 259), at('act3b', 310)), db(TI+1, TI+4)))
