import numpy as np, os, sys
D = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(os.path.dirname(D), 'man_work'); sys.path.insert(0, D); import eyelids
Z = np.load(os.path.join(W, 'body.npz')); e = np.load(os.path.join(W, 'eyes.npz')); P, i = eyelids.closed(Z['posed3'], Z['F3'], Z['uv3'], list(zip(e['c'], e['r'], e['up'], e['fw']))); np.savez(os.path.join(W, 'lids.npz'), closed=P.astype('f4')); print('MEASURE lids', i)
# the outer corner stayed open by half a millimetre (found by shooting rays out of the eye, up/hole.py): both edges are pushed together there
ss = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
for c, r, up, fw in zip(e['c'], e['r'], e['up'], e['fw']):
    sd = np.cross(up, fw)*np.sign(c@np.cross(up, fw)); q = P-c; dist = np.linalg.norm(q, axis=1); az = np.degrees(np.arctan2(q@sd, q@fw)); el = np.degrees(np.arcsin(np.clip(q@up/dist, -1, 1))); mid = np.interp(az, [66, 70, 76, 82, 90, 94], [-1., -.5, .4, .7, 1.4, 1.6]); near = (dist > r*.9) & (dist < r*1.75) & (az > 54) & (az < 108); dl = el-mid
    mv = -np.sign(dl)*np.minimum(2.3*ss(56, 72, az)*ss(106, 92, az)*ss(11, 1.5, np.abs(dl)), np.abs(dl)*.92+.25)*near; n_ = np.radians(el+mv); a_ = np.radians(az); P = np.where(near[:, None], c+dist[:, None]*(np.sin(a_)[:, None]*np.cos(n_)[:, None]*sd+np.cos(a_)[:, None]*np.cos(n_)[:, None]*fw+np.sin(n_)[:, None]*up), P)
d = P-Z['posed3']; k = np.nonzero(np.linalg.norm(d, axis=1) > 1e-5)[0]; np.savez_compressed(os.path.join(D, 'lids_small.npz'), i=k.astype('i4'), d=d[k].astype('f4')); print('MEASURE lids_small', len(k), 'points, largest move %.1f mm' % (np.linalg.norm(d, axis=1).max()*1e3))
