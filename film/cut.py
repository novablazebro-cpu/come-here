"""Puts the film together on the Colab machine: python film/cut.py FRAMES_DIR OUT.mp4 [height]   (FRAMES_DIR/act1/0001.png ...)
RANGE=a:b cuts only film frames a..b-1 (with their sound) as a check; CRF=n sets the quality (21), GRAIN=n the film grain (.62), ENC=gpu uses the quick encoder of the graphics card.
PREP=1 only finishes the frames that exist so far. Finished frames are kept and reused as long as neither the frame nor these scripts are newer.
Every frame gets the film finish. Missing frames are reported, never skipped silently."""
import sys, os, cv2, numpy as np, subprocess
from concurrent.futures import ProcessPoolExecutor
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.dirname(D)]; import timeline as TL, grade as G, patch2d as P2, blur2d as B2
src, out = sys.argv[1:3]; H = int(sys.argv[3]) if len(sys.argv) > 3 else 816; W = int(round(H*1920/816/2)*2); T = os.path.join(src, 'cut'); os.makedirs(T, exist_ok=True); FR = TL.frames(); fade = {TL.at('act1', 1)+i: i/18 for i in range(18)}
LIFT = dict(act1=.95, act2a=.86, act2b=.88, act3a=.90, act3b=.88); LUT = {g: (255*(np.arange(256)/255.)**g+.5).astype(np.uint8) for g in LIFT.values()}
FIX = {('act3a', f): ('act3a', 130) for f in (142, 143, 144)}                          # the candle came back two frames too early: stay in the dark
FIX['act2b', 348] = ('act2b', 347)                                                    # his next pose showed one frame too early, right before the cut
FIX['act2b', 291] = ('act2b', 292)                                                    # the moonlight dies in the same frame in which she is gone
AGE = max(os.path.getmtime(os.path.abspath(m)) for m in (__file__, G.__file__, TL.__file__, P2.__file__, B2.__file__)); SHUT = float(os.environ.get('SHUTTER', '.5')); PREP = bool(os.environ.get('PREP')); GRAIN = float(os.environ.get('GRAIN', '.62'))
SHOTS = dict(act1=(1, 121, 265, 361, 481, 581), act2a=(1, 85, 301), act2b=(1, 109, 205, 349, 457), act3a=(1, 145, 253), act3b=(1, 93, 217, 351))
def near(p, f, g, a):
    """the neighbour frame g for the motion blur of frame f: only from the same shot, and only if the light did not jump between them"""
    s = SHOTS[p]
    if (p, f) in FIX.values() or (p, g) in FIX or not any(x <= f < y and x <= g < y for x, y in zip(s, s[1:])): return None
    b = cv2.imread(os.path.join(src, p, '%04d.png' % g), cv2.IMREAD_COLOR)
    if b is None or b.shape != a.shape: return None
    m, n = a[::8, ::8].mean()+1, b[::8, ::8].mean()+1; return b if max(m/n, n/m) < 1.22 else None
def one(i):
    p, f = FIX.get(FR[i], FR[i]); o = os.path.join(T, '%05d.jpg' % i); miss = None; q = None if p is None else os.path.join(D, 'title', '%04d.png' % f) if p == 'title' else os.path.join(src, p, '%04d.png' % f)
    if (q is None or os.path.exists(q)) and os.path.exists(o) and os.path.getmtime(o) > max(AGE, os.path.getmtime(q) if q else 0): return None
    if PREP and q and not os.path.exists(q): return (p, f)
    if p is None: a = np.zeros((H, W, 3), np.uint8)
    else:
        a = cv2.imread(q, cv2.IMREAD_COLOR) if os.path.exists(q) else None
        if a is not None and SHUT and p in SHOTS: a = B2.blur(near(p, f, f-1, a), a, near(p, f, f+1, a), SHUT)
        if a is not None and p == 'act2b' and 205 <= f <= 348: a = P2.dashes(a)          # two black marks beside the mirror
        if a is not None and ((p == 'act2a' and f >= 85) or (p == 'act2b' and (f <= 108 or 205 <= f <= 348)) or (p == 'act3a' and f <= 52)): a = P2.calm(a, f, .5 if p != 'act3a' else .5+.5*min(1, max(0, (f-42)/10)))      # a quieter candle
        if a is None: miss = (p, f); a = np.zeros((H, W, 3), np.uint8)
        elif a.shape[:2] != (H, W): a = cv2.resize(a, (W, H), interpolation=cv2.INTER_LANCZOS4 if a.shape[0] < H else cv2.INTER_AREA)
    if i in fade: a = (a*fade[i]**1.5).astype(np.uint8)
    if p in LIFT: a = LUT[LIFT[p]][a]                                                    # a little more light in the shadows for ordinary screens
    b = G.grade(a, i, GRAIN); cv2.imwrite(o[:-4]+'.tmp.jpg', b, [cv2.IMWRITE_JPEG_QUALITY, 96]); os.replace(o[:-4]+'.tmp.jpg', o); miss and os.utime(o, (0, 0)); return miss
if __name__ == '__main__':
    A, B = (int(v) for v in os.environ.get('RANGE', '0:%d' % len(FR)).split(':'))
    with ProcessPoolExecutor(os.cpu_count()) as ex: miss = [m for m in ex.map(one, range(A, B), chunksize=8) if m]
    print('CUT frames', B-A, 'missing', len(miss), miss[:12], flush=True); PREP and sys.exit(0); snd = os.path.join(D, 'sound.wav')
    Q = os.environ.get('CRF', '21'); ENC = ['-c:v', 'h264_nvenc', '-preset', 'p7', '-tune', 'hq', '-rc', 'vbr', '-cq', Q, '-b:v', '0', '-spatial-aq', '1'] if os.environ.get('ENC') == 'gpu' else ['-c:v', 'libx264', '-preset', 'medium', '-crf', Q, '-x264-params', 'aq-mode=3']      # aq-mode 3 looks after dark scenes
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(TL.FPS), '-start_number', str(A), '-i', T+'/%05d.jpg', '-ss', '%.5f' % (A/TL.FPS), '-t', '%.5f' % ((B-A)/TL.FPS), '-i', snd, '-frames:v', str(B-A), *ENC, '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '256k', '-shortest', '-movflags', '+faststart', out], check=True); print('CUT done', os.path.getsize(out)//1000, 'KB')
