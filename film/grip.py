"""A real grip: bends the right hand's fingers round the phone until they touch it and none goes into it.
python film/grip.py -> film/grip.npz (angles) ; the film applies them with cast.hold()"""
import numpy as np, os, sys
D = os.path.dirname(os.path.abspath(__file__)); R_ = os.path.dirname(D); r = np.load(os.path.join(R_, 'up', 'hand_rig.npz')) if os.path.exists(os.path.join(R_, 'up', 'hand_rig.npz')) else None; Z = np.load(os.path.join(R_, 'man_work', 'body.npz')); nm = [str(n) for n in r['names']]; zn = [str(n) for n in Z['names']]; PC, PX, PU, PN = (r[k] for k in ('PC', 'PX', 'PU', 'PN')); HW, HH, HT, RC = .0715/2, .1480/2, .0078/2, .0098
FN = ('thumb', 'index', 'middle', 'ring', 'pinky'); V = Z['posed3'].astype('f8'); W = Z['W3']; local = lambda p: np.stack([(p-PC)@PX, (p-PC)@PU, (p-PC)@PN], -1)
def depth(q):
    """how deep points lie inside the phone (metres, negative = outside)"""
    d = np.abs(q)-np.array([HW, HH, HT]); a = d[..., :2]+RC; side = np.where((a > 0).all(-1), np.hypot(np.maximum(a[..., 0], 0), np.maximum(a[..., 1], 0))-RC, d[..., :2].max(-1)); return -np.maximum(side, d[..., 2]) if d.ndim > 1 else None
def gap(q):
    """distance outside the phone (0 inside)"""
    d = np.maximum(np.abs(q)-np.array([HW, HH, HT]), 0); return np.sqrt((d**2).sum(-1))
if __name__ == '__main__':
    q = local(V); print('PHONE in hand space ok; finger by finger as it is in the film now:')
    for f in FN+('hand',):
        k = W[:, [zn.index('%s%d.R' % (f, i)) for i in (1, 2, 3)]].sum(1) > .5 if f != 'hand' else W[:, zn.index('hand.R')] > .5; d = depth(q[k]); t = q[k][np.argmax(((V[k]-r['head'][nm.index('%s3.R' % f)])**2).sum(1))] if f != 'hand' else q[k].mean(0)
        print('  %-6s points %5d  inside the phone %5d  deepest %.1f mm  nearest gap %.1f mm  tip at x %.1f u %.1f n %.1f mm' % (f, k.sum(), (d > .0003).sum(), max(0, d.max())*1e3, gap(q[k]).min()*1e3, *(t*1e3)))
