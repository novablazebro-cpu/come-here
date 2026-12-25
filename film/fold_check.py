"""looks for points of the solved cloth that jump or stick out: python film/fold_check.py MOTION.npz CACHEDIR PART"""
import numpy as np, sys, struct, os
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.dirname(D)]; import fold_part as FP, fold
z = np.load(sys.argv[1]); C, part = sys.argv[2:4]; first = int(z['first']); cuts = [int(c)-first for c in z['cuts'] if int(c) > first]
for n in ('Hoodie', 'Hood', 'Jeans', 'Duvet'):
    p = os.path.join(C, '%s_%s.pc2' % (part, n))
    if not os.path.exists(p): continue
    with open(p, 'rb') as f: h = struct.unpack('<iiffi', f.read(32)[12:]); X = np.frombuffer(f.read(), '<f4').reshape(h[4], h[1], 3)
    if n == 'Duvet': G, F = z['Duvet_G'], z['Duvet_F']
    else: r = np.linalg.inv(z[n+'_rel']); G = FP.skin(z, n) @ r[:3, :3].T.astype('f4')+r[:3, 3].astype('f4'); F = z[n+'_F']
    E = fold.edges(F); a = np.linalg.norm(np.diff(X-G, axis=0), axis=2); a[[c-1 for c in cuts if 0 < c <= len(a)]] = 0; f, v = np.nonzero(a > .004); l = np.linalg.norm(X[:, E[:, 0]]-X[:, E[:, 1]], axis=2)/np.maximum(np.linalg.norm(G[0][E[:, 0]]-G[0][E[:, 1]], axis=1), 1e-6); lg = np.linalg.norm(G[:, E[:, 0]]-G[:, E[:, 1]], axis=2)/np.maximum(np.linalg.norm(G[0][E[:, 0]]-G[0][E[:, 1]], axis=1), 1e-6)
    print('CHECK %s %s: jumps over 4 mm: %d in %d frames, points %s; frames %s; edges longest %.2f (guide %.2f) of their length' % (part, n, len(f), len(set(f)), sorted(set(v.tolist()))[:12], sorted(set((f+1+first).tolist()))[:14], np.percentile(l, 99.99), np.percentile(lg, 99.99)))
    for q in sorted(set(v.tolist()), key=lambda q: -a[:, q].max())[:5]: i = int(a[:, q].argmax()); print('   point %d at rest %s: %.1f mm at frame %d, guide moved %.1f mm' % (q, G[0][q].round(2), a[i, q]*1e3, i+1+first, np.linalg.norm(G[i+1, q]-G[i, q])*1e3))
