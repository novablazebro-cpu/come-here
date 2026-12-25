"""Inspects finished frames of one part: python film/qa.py FIN_DIR PART -> text report, FIN/PART_sheet.jpg (every 8th frame) and PART_curve.png"""
import cv2, numpy as np, os, sys, glob
from concurrent.futures import ProcessPoolExecutor
src, p = sys.argv[1:3]; D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
F = sorted(glob.glob(os.path.join(src, p, '[0-9]*.png'))); F = [f for f in F if '.part' not in f]
CUTS = dict(act1=[121, 265, 361, 481], act2a=[85], act2b=[109, 205, 349], act3a=[145], act3b=[93, 217])[p]; FLASH = dict(act1=[(s, s+11) for s in (22, 78, 150, 236, 292, 352, 425, 541)]+[(394, 397), (552, 554)], act2a=[], act2b=[(264, 268), (288, 292), (378, 381)], act3a=[(50, 60), (107, 123), (145, 152), (157, 171), (194, 212), (235, 252)], act3b=[(86, 92), (340, 350), (232, 234), (326, 328)])[p]
def look(f):
    a = cv2.imread(f, cv2.IMREAD_COLOR)
    if a is None: return None
    g = a.astype(np.float32).max(2); m = cv2.medianBlur(a.max(2), 5).astype(np.float32); hot = int(((g-m) > 95).sum()); s = cv2.resize(a, (320, 136), interpolation=cv2.INTER_AREA).astype(np.float32); return float(s.mean()), hot, s
if __name__ == '__main__':
    n = [int(os.path.basename(f)[:4]) for f in F]
    with ProcessPoolExecutor(os.cpu_count()) as ex: R = list(ex.map(look, F, chunksize=8))
    bad = [n[i] for i, r in enumerate(R) if r is None]; R = [r if r else (0, 0, np.zeros((136, 320, 3), np.float32)) for r in R]; L = np.array([r[0] for r in R]); H = np.array([r[1] for r in R]); quiet = lambda k: not any(abs(k-c) <= 1 for c in CUTS) and not any(a-1 <= k <= b+1 for a, b in FLASH)
    d = np.array([0]+[np.abs(R[i][2]-R[i-1][2]).mean() for i in range(1, len(R))]); fl = [n[i] for i in range(1, len(R)-1) if quiet(n[i]) and abs(L[i]-(L[i-1]+L[i+1])/2) > max(.35, .030*L[i])]; dup = [n[i] for i in range(1, len(R)) if d[i] < 1e-4 and L[i] > .5]; med = np.array([np.median(d[max(0, i-6):i+7]) for i in range(len(d))]); jump = [n[i] for i in range(1, len(R)) if quiet(n[i]) and d[i] > 4*med[i]+.8]; dots = [(n[i], int(H[i])) for i in range(len(R)) if H[i] > np.median(H)+60 and quiet(n[i])]
    gaps = sorted(set(range(n[0], n[-1]+1))-set(n)) if n else []; print('QA', p, 'frames', len(F), 'first-last', n[0] if n else None, n[-1] if n else None, '| missing', gaps[:20], '| unreadable', bad[:10], '| brightness flicker', fl[:25], '| duplicates', dup[:15], '| sudden jumps', jump[:25], '| bright dots', dots[:12], '| mean light %.1f..%.1f' % (L.min(), L.max()))
    pick = R[::8]; c = 8; sh = np.zeros((-(-len(pick)//c)*136, c*320, 3), np.uint8)
    for i, r in enumerate(pick): y, x = i//c*136, i % c*320; im = r[2].clip(0, 255).astype(np.uint8).copy(); cv2.putText(im, str(n[i*8]), (5, 130), 0, .42, (140, 220, 255), 1, cv2.LINE_AA); sh[y:y+136, x:x+320] = im
    cv2.imwrite(os.path.join(src, p+'_sheet.jpg'), sh, [cv2.IMWRITE_JPEG_QUALITY, 90])
