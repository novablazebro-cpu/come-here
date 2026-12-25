"""Closed eyelids for the man: every lid point slides round the eyeball, as real lids do.
closed(V, F, uv, eyes) -> new points.   Test: blender -b man_film.blend --python eyelids.py -> test/eye.png"""
import numpy as np, os
D = os.path.dirname(os.path.abspath(__file__))
def rim_points(F, uv, n):
    """the edge between the outer face and the inside of the eye socket on the texture layout"""
    pg = uv.mean(1); pf = pg-np.floor(pg); s = (pf[:, 0] > .76) & (pf[:, 1] < .36) & (np.floor(pg[:, 0]) == 0); a = np.zeros(n, bool); b = a.copy(); a[F[s].ravel()] = True; b[F[~s].ravel()] = True; return np.nonzero(a & b)[0], a & ~b
def closed(V, F, uv, eyes, lift=.36, bow=1.):
    """eyes: [(centre, radius, up, forward)] ; lift: how far the lower lid rises to meet the upper one (0..1 of the opening); bow: how round the shut line is"""
    import scipy.sparse as sp, scipy.sparse.linalg as spl; E_ = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]), 1), axis=0); V = V.astype('f8'); P = V.copy(); info = []; sm = lambda a, b, v: (lambda t: t*t*(3-2*t))(np.clip((v-a)/(b-a), 0, 1))
    for c, r, up, fw in eyes:
        sd = np.cross(up, fw); q = V-c; x, y, z = q@sd, q@fw, q@up; dist = np.linalg.norm(q, axis=1); el = np.degrees(np.arctan2(z, np.maximum(y, 1e-6))); skin = (dist > r*.98) & (dist < r*1.32) & (y > .30*r); G, U, L = [], [], []
        for g in np.linspace(-r*1.25, r*1.25, 57):                                       # slice by slice: the widest empty stretch in front of the ball is the open eye
            e = np.sort(el[skin & (np.abs(x-g) < r*.045)]); e = e[np.abs(e) < 62]
            if len(e) < 4: continue
            k = np.argmax(np.diff(e))
            if e[k+1]-e[k] > 4 and e[k] < 14 and e[k+1] > -14: G.append(g); L.append(e[k]); U.append(e[k+1])
        G, U, L = map(np.array, (G, U, L)); w = lambda a: np.convolve(np.r_[a[0], a[0], a, a[-1], a[-1]], [.1, .2, .4, .2, .1], 'valid'); U, L = w(U), w(L); lo, hi = G[0]-.09*r, G[-1]+.09*r; eU, eL = np.interp(x, G, U), np.interp(x, G, L); t = np.clip((x-lo)/(hi-lo), 0, 1); arc = np.sin(np.pi*t)**.6; corner = (eU+eL)/2; g_ = np.linspace(lo, hi, 41); q_ = (g_-lo)/(hi-lo); mU, mL = np.interp(g_, G, U), np.interp(g_, G, L); c0, c1 = (mU[0]+mL[0])/2, (mU[-1]+mL[-1])/2; low_ = (mL+lift*(mU-mL))[14:27].mean(); line = (c0+(c1-c0)*q_)*(1-np.sin(np.pi*q_)**bow)+low_*np.sin(np.pi*q_)**bow; M = np.interp(x, g_, line)                                  # the upper lid travels, the lower one only lifts a little
        near = (dist < r*2.6) & (y > -.35*r); on = (x > lo) & (x < hi) & (y > 0); a_u = on & (el >= eU-4) & (el < eU+7) & (dist < r*1.30) & (dist > r*.9); a_d = on & (el <= eL+4) & (el > eL-5) & (dist < r*1.30) & (dist > r*.9)
        new = el.copy(); new[a_u] = (el+M-eU)[a_u]; new[a_d] = (el+M-eL)[a_d]; an = np.radians(new); rad = np.hypot(y, z); T = c+x[:, None]*sd+(rad*np.cos(an))[:, None]*fw+(rad*np.sin(an))[:, None]*up; brow = (dist > r*1.95) | (z > r*1.45) | (z < -r*1.35); ids = np.nonzero(near)[0]; inv = np.full(len(V), -1); inv[ids] = np.arange(len(ids))
        e = E_[(near[E_]).all(1)]; e = inv[e]; m = len(ids); A = sp.coo_matrix((np.ones(len(e)*2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(m, m)).tocsr(); Lp = sp.diags(np.asarray(A.sum(1)).ravel())-A; fixed = (a_u | a_d | brow | (dist > r*2.4) | (y < -.25*r))[ids]; dp = (T-V)*(a_u | a_d)[:, None]; dp = dp[ids]; fr = ~fixed; K = (Lp@Lp+1e-9*sp.eye(m)).tocsc(); sol = spl.splu(K[fr][:, fr].tocsc()); dp[fr] = sol.solve(-K[fr][:, fixed]@dp[fixed])
        Pn = V[ids]+dp; o = Pn-c; dd = np.linalg.norm(o, axis=1); lim = np.where((o@fw) > 0, r*1.065, np.minimum(r*1.03, dist[ids])); low = (dd < lim) & (dist[ids] > r*.99); Pn[low] = c+o[low]/dd[low][:, None]*lim[low][:, None]; P[ids] = Pn; k = np.linalg.norm(P-V, axis=1) > 1e-5
        info.append((len(G), 'width %.0f mm' % ((hi-lo)*1e3), 'opening %.0f deg' % (U-L).max(), int(k.sum())))
    return P, info
if __name__ == '__main__':
    import bpy, sys; from mathutils import Vector; sys.path[:0] = [D, os.path.dirname(D)]
    Z = np.load(os.path.join(os.path.dirname(D), 'man_work', 'body.npz')); V, F, uv = Z['posed3'], Z['F3'], Z['uv3']; E = []
    hw = Z['W3'][:, [str(n) for n in Z['names']].index('head')] > .97; a, b = Z['V3'][hw].astype('f8'), V[hw].astype('f8'); u_, _, vt = np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0))); Q = vt.T@np.diag([1, 1, np.sign(np.linalg.det(vt.T@u_.T))])@u_.T; print('MEASURE head rotation fit error %.2f mm' % (np.abs((a-a.mean(0))@Q.T-(b-b.mean(0))).max()*1e3))
    for n in ('Body_EyeL', 'Body_EyeR'):
        v = np.array([p.co[:] for p in bpy.data.objects[n].data.vertices]); c = np.linalg.lstsq(np.c_[2*v, np.ones(len(v))], (v**2).sum(1), rcond=None)[0]; c, r = c[:3], float(np.sqrt(c[3]+c[:3]@c[:3])); E.append((c, r, Q@np.array([0, 0, 1.]), Q@np.array([0, -1., 0]))); print('MEASURE', n, 'centre', c.round(3), 'radius %.1f mm' % (r*1e3), 'forward', E[-1][3].round(2))
    w_ = os.path.join(os.path.dirname(D), 'man_work'); np.savez(os.path.join(w_, 'eyes.npz'), c=[e[0] for e in E], r=[e[1] for e in E], up=[e[2] for e in E], fw=[e[3] for e in E])
    import subprocess; print(subprocess.run(['python', os.path.join(D, 'lids_solve.py')], capture_output=True, text=True).stdout.strip()); P = np.load(os.path.join(w_, 'lids.npz'))['closed'].astype('f8'); 0 and print('MEASURE per eye: slices, width, opening, points moved:')
    sc = bpy.context.scene; pg = np.floor(uv.mean(1)).astype(int); k = (pg[:, 0] <= 1) & np.isin(pg[:, 1], (0, 2)); f = F[k]; ids, inv = np.unique(f, return_inverse=True); f = inv.reshape(f.shape)
    [setattr(o, 'hide_render', o.name not in ('Body_EyeL', 'Body_EyeR')) for o in bpy.data.objects if o.type == 'MESH']; ob = []
    for nm, X in (('open', V), ('half', (V+P)/2), ('shut', P)): me = bpy.data.meshes.new(nm); me.from_pydata(X[ids].tolist(), [], f.tolist()); [setattr(p, 'use_smooth', True) for p in me.polygons]; o = bpy.data.objects.new(nm, me); sc.collection.objects.link(o); ob.append(o)
    sc.render.engine = 'BLENDER_WORKBENCH'; h = sc.display.shading; h.show_cavity = True; h.light = 'STUDIO'; sc.render.resolution_x = sc.render.resolution_y = 480; sc.render.resolution_percentage = 100; m = Vector((E[0][0]+E[1][0])/2); fw, up = Vector(E[0][3]), Vector(E[0][2]); c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(c); sc.camera = c; c.data.lens = 85; c.data.clip_start = .02
    for j, (o, off) in enumerate([(ob[0], .0), (ob[1], .0), (ob[2], .0), (ob[2], .22)]):
        for q in ob: q.hide_render = q is not o
        c.location = m+fw*.36+Vector(np.cross(np.array(up), np.array(fw)))*off+up*.01; c.rotation_euler = (m-c.location).to_track_quat('-Z', 'Y').to_euler(); sc.render.filepath = os.path.join(D, 'test', 'eye_%d.png' % j); bpy.ops.render.render(write_still=True)
    print('STRIP done')
