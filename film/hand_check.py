"""Does any finger go into the phone? Tests every frame of a part with the full skin (677 000 points), numbers only.
python film/hand_check.py MOTION.npz   -> worst depth per finger over the whole part"""
import numpy as np, sys, os
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D)
z = np.load(sys.argv[1]); b = np.load(os.path.join(R, 'man_work', 'body.npz')); names = [str(n) for n in z['names']]; nb = [str(n) for n in b['names']]; W = b['W3']; P = b['posed3']; hr = W[:, [i for i, n in enumerate(nb) if n.endswith('.R') and n.split('.')[0].rstrip('123') in ('hand', 'thumb', 'index', 'middle', 'ring', 'pinky', 'fore')]].sum(1) > .5; k = np.nonzero(hr & (P[:, 0] < 0))[0]; V = np.c_[P[k], np.ones(len(k))]; Wk = W[k]/W[k].sum(1, keepdims=True); o = [names.index(n) for n in nb]; HX, HY, HZ = .0715/2, .1480/2, .0078/2; worst = {}; first = int(z['first']); f_ = [n.split('.')[0].rstrip('123') for n in nb]; dom = np.array(f_)[Wk.argmax(1)]
for i in range(0, len(z['M']), int(sys.argv[2]) if len(sys.argv) > 2 else 3):
    M = z['M'][i][o]; p = np.einsum('vb,bij,vj->vi', Wk, M[:, :3], V, optimize=True); q = np.linalg.inv(z['phone'][i]); l = p @ q[:3, :3].T+q[:3, 3]; d = np.minimum.reduce([HX-np.abs(l[:, 0]), HY-np.abs(l[:, 1]), HZ-np.abs(l[:, 2])]); 
    for n in ('hand', 'thumb', 'index', 'middle', 'ring', 'pinky'):
        m = dom == n
        if m.any(): v = float(d[m].max())*1e3; worst[n] = max(worst.get(n, (-99, 0)), (round(v, 2), i+first))
print('HAND', os.path.basename(sys.argv[1]), {n: '%.1f mm at frame %d' % v for n, v in worst.items()}, '(more than 0 = inside the phone)')
