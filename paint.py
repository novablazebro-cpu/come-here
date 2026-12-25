"""Paints the image textures (colour, roughness, relief, holes) for the ghost and for the man's skin. Runs on the Colab GPU.
python paint.py [head hands forearm eye nail lace gown skirt over ruffle strip man_head man_hands]
Everything is painted in 3D on the sculpted surface and then unwrapped, so there are no visible seams. Colours are sRGB 0..1, relief in millimetres."""
import os, sys, time, math
import numpy as np, cv2, torch
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
D = os.path.dirname(os.path.abspath(__file__)); W_ = os.path.join(D, 'ghost_work'); OUT = os.path.join(D, 'textures', 'ghost'); os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; T0 = time.time(); F32 = torch.float32
def say(*a): print('%4.0fs' % (time.time()-T0), *a, flush=True)
t_ = lambda a: torch.as_tensor(np.asarray(a), dtype=F32, device=dev)
C = lambda r, g, b: torch.tensor([r, g, b], device=dev, dtype=F32)

# ---------------------------------------------------------------- noise in 3D
_g = torch.Generator().manual_seed(4); GT = torch.randn(4096, 3, generator=_g); GT = (GT/GT.norm(dim=1, keepdim=True)).to(dev); JT = torch.rand(4096, 3, generator=_g).to(dev); RT = torch.rand(4096, 4, generator=_g).to(dev)
def hsh(i, seed): return ((i[:, 0]*73856093) ^ (i[:, 1]*19349663) ^ (i[:, 2]*83492791) ^ (seed*7919+13)) & 4095
def gn(p, seed=0):
    i = torch.floor(p).long(); f = p-i; u = f*f*f*(f*(f*6-15)+10); r = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                o = torch.tensor([dx, dy, dz], device=dev); r = r+((f-o)*GT[hsh(i+o, seed)]).sum(1)*(u[:, 0] if dx else 1-u[:, 0])*(u[:, 1] if dy else 1-u[:, 1])*(u[:, 2] if dz else 1-u[:, 2])
    return r*1.7
def fbm(p, scale, oc=4, gain=.5, seed=0):
    s, a, t = 0, 1., 0
    for o in range(oc): s = s+a*gn(p*scale*2**o+o*17.31, seed*31+o); t += a*a; a *= gain
    return s/math.sqrt(t)*1.5                                              # roughly unit spread
def vec(p, scale, seed=0): return torch.stack([fbm(p, scale, 2, seed=seed+k) for k in (0, 1, 2)], 1)
def worley(p, seed=0):
    i = torch.floor(p).long(); a = torch.full((len(p),), 9., device=dev); b = a.clone(); h = torch.zeros(len(p), dtype=torch.long, device=dev)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = i+torch.tensor([dx, dy, dz], device=dev); k = hsh(c, seed); d = (c+JT[k]-p).norm(dim=1); m = d < a; b = torch.where(m, a, torch.minimum(b, d)); h = torch.where(m, k, h); a = torch.where(m, d, a)
    return a, b, h
def ss(a, b, x): t = ((x-a)/(b-a)).clamp(0, 1); return t*t*(3-2*t)
def mix(a, b, m): return a+(b-a)*m.clamp(0, 1)[:, None]
def gau(R, c, s, mirror=True):
    q = R.clone()
    if mirror: q[:, 0] = q[:, 0].abs()
    return torch.exp(-.5*(((q-torch.tensor(c, device=dev, dtype=F32))/torch.tensor(s, device=dev, dtype=F32))**2).sum(1))

# ---------------------------------------------------------------- unwrap: surface -> texture page
def raster(F, uv, pages, H, W):
    pg = np.floor(uv.mean(1)).astype(int); P = np.zeros((len(F), 4, 2), 'f4'); ok = np.zeros(len(F), bool)
    for (pu, pv), (x0, y0, w, h) in pages.items(): m = (pg[:, 0] == pu) & (pg[:, 1] == pv); P[m, :, 0] = x0+(uv[m, :, 0]-pu)*w; P[m, :, 1] = y0+h-(uv[m, :, 1]-pv)*h; ok |= m
    idx = np.full((H, W), -1, np.int32); q = np.round((P-.5)*16).astype(np.int32)
    for k in np.nonzero(ok)[0]: cv2.fillConvexPoly(idx, q[k], int(k), 8, 4)
    return idx, P
def pages_uv(uv, pages, H, W):
    """the same layout as 0..1 coordinates for Blender"""
    pg = np.floor(uv.mean(1)).astype(int); o = np.zeros_like(uv)
    for (pu, pv), (x0, y0, w, h) in pages.items(): m = (pg[:, 0] == pu) & (pg[:, 1] == pv); o[m, :, 0] = (x0+(uv[m, :, 0]-pu)*w)/W; o[m, :, 1] = 1-(y0+h-(uv[m, :, 1]-pv)*h)/H
    return o
def bake(name, F, uv, pages, H, W, attrs, fn, hr=(-1., 1.), chunk=1600000, jpg=94):
    idx, P = raster(F, uv, pages, H, W); ys, xs = np.nonzero(idx >= 0); say(name, 'covered %.0f%%' % (100*len(ys)/(H*W))); Pt, Ft = t_(P), torch.as_tensor(F.astype('i8'), device=dev); At = {k: t_(v) for k, v in attrs.items()}; img = {}
    for s in range(0, len(ys), chunk):
        y, x = ys[s:s+chunk], xs[s:s+chunk]; k = torch.as_tensor(idx[y, x].astype('i8'), device=dev); p = torch.stack([t_(x)+.5, t_(y)+.5], 1); q = Pt[k]
        def bary(a, b, c): v0, v1, v2 = b-a, c-a, p-a; dn = v0[:, 0]*v1[:, 1]-v1[:, 0]*v0[:, 1]; dn = torch.where(dn.abs() < 1e-9, torch.full_like(dn, 1e-9), dn); v = (v2[:, 0]*v1[:, 1]-v1[:, 0]*v2[:, 1])/dn; w = (v0[:, 0]*v2[:, 1]-v2[:, 0]*v0[:, 1])/dn; return 1-v-w, v, w
        a1, b1, c1 = bary(q[:, 0], q[:, 1], q[:, 2]); a2, b2, c2 = bary(q[:, 0], q[:, 2], q[:, 3]); m = torch.minimum(torch.minimum(a1, b1), c1) >= torch.minimum(torch.minimum(a2, b2), c2); z = torch.zeros_like(a1)
        w = torch.stack([torch.where(m, a1, a2), torch.where(m, b1, z), torch.where(m, c1, b2), torch.where(m, z, c2)], 1).clamp(-.2, 1.2); w = w/w.sum(1, keepdim=True); at = {n: (A[Ft[k]]*w[:, :, None]).sum(1) if A.ndim == 2 else (A[Ft[k]]*w).sum(1) for n, A in At.items()}; at['quad'] = k
        for n, v in fn(at).items():
            v = v.detach().cpu().numpy()
            if n not in img: img[n] = np.zeros((H, W)+v.shape[1:], 'f4')
            img[n][y, x] = v
    finish(name, img, idx >= 0, hr, jpg)
def finish(name, img, mask, hr=(-1., 1.), jpg=94):
    if mask is not None and not mask.all():
        i = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        for n in img: img[n] = img[n][i[0], i[1]]
    c = np.clip(img['col'], 0, 1); c = (c*255+np.random.default_rng(0).random(c.shape[:2])[..., None]*.9).astype(np.uint8)[..., ::-1]
    if 'alpha' in img: cv2.imwrite(os.path.join(OUT, name+'_color.png'), np.dstack([c, (np.clip(img['alpha'], 0, 1)*255+.5).astype(np.uint8)]), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    else: cv2.imwrite(os.path.join(OUT, name+'_color.jpg'), c, [cv2.IMWRITE_JPEG_QUALITY, jpg])
    cv2.imwrite(os.path.join(OUT, name+'_rough.jpg'), (np.clip(img['rough'], 0, 1)*255+.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(os.path.join(OUT, name+'_height.png'), (np.clip((img['hgt']-hr[0])/(hr[1]-hr[0]), 0, 1)*65535).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 6]); say(name, 'painted', c.shape[:2], 'mean', (img['col'].reshape(-1, 3).mean(0)*255).round())

# ---------------------------------------------------------------- blood vessels that really branch over the surface
def nrm(a): return a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
def grow(R, N, roots, seed=0, step=.00028, branch=.011, rmin=.00010, taper=.99885, wobble=.034, limit=700):
    """roots: (point, direction, radius). Returns points along all vessels with their radius (metres)."""
    r = np.random.default_rng(seed); kd = cKDTree(R); p = np.array([a for a, _, _ in roots], float); d = nrm(np.array([b for _, b, _ in roots], float)); rad = np.array([c for _, _, c in roots], float); w = np.zeros(len(p)); i = kd.query(p)[1]; p = R[i].copy(); PT, RD = [p.copy()], [rad.copy()]
    for _ in range(limit):
        if not len(p): break
        i = kd.query(p)[1]; n = N[i]; w = .93*w+r.normal(0, wobble, len(p)); c, s = np.cos(w*.42)[:, None], np.sin(w*.42)[:, None]; d = d*c+np.cross(n, d)*s; d = nrm(d-n*(d*n).sum(1)[:, None]); q = p+d*step; i = kd.query(q)[1]; dist = np.linalg.norm(q-R[i], axis=1); q = q-N[i]*((q-R[i])*N[i]).sum(1)[:, None]; rad = rad*taper; alive = (rad > rmin) & (dist < .004); PT.append(q[alive]); RD.append(rad[alive]); p, d, w, rad, n = q[alive], d[alive], w[alive], rad[alive], N[i][alive]
        k = np.nonzero(r.random(len(p)) < branch)[0]
        if len(k): a = r.uniform(.45, 1.05, len(k))*r.choice([-1, 1], len(k)); d2 = d[k]*np.cos(a)[:, None]+np.cross(n[k], d[k])*np.sin(a)[:, None]; p = np.r_[p, p[k]]; w = np.r_[w, np.zeros(len(k))]; r2 = rad[k]*r.uniform(.50, .74, len(k)); rad[k] *= .90; rad = np.r_[rad, r2]; d = np.r_[d, d2]
    return np.concatenate(PT), np.concatenate(RD)
def near(kd, R, cap=.004):
    d, i = kd.query(R.cpu().numpy(), workers=-1, distance_upper_bound=cap); return t_(np.minimum(d, cap)), np.where(np.isfinite(d), i, 0), t_(np.isfinite(d))
def curvature(V, F, it):
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]), 1), axis=0); n = len(V); dg = np.maximum(np.bincount(E.ravel(), minlength=n), 1)[:, None]; S = V.astype('f8').copy()
    avg = lambda X: np.stack([np.bincount(E[:, 0], X[E[:, 1], a], n)+np.bincount(E[:, 1], X[E[:, 0], a], n) for a in range(X.shape[1])], 1)/dg
    for _ in range(it): S = avg(S)
    return S-V, avg
def vnormals(V, F): n = np.cross(V[F[:, 2]]-V[F[:, 0]], V[F[:, 3]]-V[F[:, 1]]); return nrm(np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 4), len(V)) for k in range(3)], 1))

class Body:
    """one sculpted body, in the measuring units of the base mesh (metres, unscaled, unposed)"""
    def __init__(s, f):
        Z = np.load(f); s.S = float(Z['scale']); s.off = np.array([0, 0, .006]); s.F, s.uv = Z['F3'], Z['uv3']; s.R = (Z['V3']/s.S-s.off).astype('f8'); s.P = Z['posed3'].astype('f8'); s.NR = vnormals(s.R, s.F); s.NP = vnormals(s.P, s.F); d, avg = curvature(s.R, s.F, 14); s.cav = np.clip((d*s.NR).sum(1)/.0011, -1.5, 1.5)
        for _ in range(3): s.cav = avg(s.cav[:, None])[:, 0]
        s.b = [str(b) for b in Z['bone_names']]; s.rh, s.rt, s.rz = Z['rest_head']/s.S-s.off, Z['rest_tail']/s.S-s.off, Z['rest_z']; s.eyes = Z['eyes'].astype('f8') if 'eyes' in Z else None; s.up = 1. if s.eyes is not None else -1.; say('body', os.path.basename(f), len(s.R))
    def attrs(s, sel): return dict(R=s.R, P=s.P, N=s.NP, NR=s.NR, cav=s.cav)
def scalp_mask(R):
    C_ = np.array([0, -.025, 1.555]); q = R-C_; az = np.degrees(np.arctan2(np.abs(q[:, 0]), -q[:, 1])); el = np.degrees(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1]))); line = np.interp(az, [0, 18, 40, 55, 68, 84, 100, 112, 140, 180], [33, 34, 39, 33, 19, -3, -14, -30, -41, -44])+1.4*np.sin(az*.11+3*q[:, 0]/.05); ear = np.linalg.norm((R-np.array([0, -.012, 1.505]))*[0, 1, 1], axis=1) < .036
    return np.clip((el-line+3.)/8., 0, 1)*(R[:, 2] > 1.40)*~(ear & (np.abs(R[:, 0]) > .070))
HEAD = {(0, 0): (0, 0, 3072, 3072), (0, 2): (3072, 0, 3072, 3072)}; HAND = {(2, 0): (0, 0, 3072, 3072), (2, 2): (3072, 0, 3072, 3072)}; FORE = {(3, 0): (0, 0, 1024, 1024), (3, 2): (1024, 0, 1024, 1024)}

def skin_grain(R, pore):
    """pores and the fine diamond-shaped furrows of real skin, in mm"""
    a, b, _ = worley(R*1150+.35*vec(R, 700, 71), 5); c, d, _ = worley(R*torch.tensor([1500., 1500., 1050.], device=dev), 6); return -.050*pore*torch.exp(-(a/.24)**2)-.020*(1-ss(.0, .22, d-c))+.012*fbm(R, 2600, 2, seed=73)
def micro(R):
    """single pores and the two sizes of furrows between them, 0..1"""
    a, _, k = worley(R*1180+.35*vec(R, 700, 71), 5); pit = torch.exp(-(a/(.17+.17*RT[k, 0]))**2)*(RT[k, 1] > .22); c, d, _ = worley(R*torch.tensor([860., 860., 600.], device=dev)+.25*vec(R, 420, 72), 6); e, f, _ = worley(R*torch.tensor([1900., 1900., 1350.], device=dev), 7); return pit, 1-ss(.0, .15, d-c), 1-ss(.0, .20, f-e)
def lines(x, centres, w): return sum(torch.exp(-((x-c)/w)**2) for c in centres)

# ---------------------------------------------------------------- the ghost's face
def head():
    B = Body(os.path.join(W_, 'body.npz')); R0, N0 = B.R, B.NR; hd = np.nonzero(R0[:, 2] > 1.31)[0]; Rh, Nh = R0[hd], N0[hd]; r = np.random.default_rng(8); roots = []
    for s in (1, -1):
        for p, d, w, k in (((.066, -.070, 1.575), (0, -.6, .5), .00050, 2), ((.069, -.062, 1.560), (0, -.8, -.35), .00048, 1), ((.050, -.100, 1.516), (.05, .1, -1), .00034, 2), ((.040, -.118, 1.512), (.3, 0, -1), .00030, 1), ((.056, -.050, 1.440), (0, -.7, .7), .00050, 2), ((.050, -.030, 1.415), (0, -.35, -1), .00068, 2), ((.030, -.080, 1.400), (0, 0, -1), .00050, 2), ((.026, -.118, 1.600), (.1, 0, -1), .00036, 1), ((.018, -.130, 1.440), (.6, 0, .5), .00028, 1), ((.070, -.040, 1.530), (0, -.8, -.6), .00040, 1)):
            for q in range(k): roots.append((np.array(p)*[s, 1, 1]+r.normal(0, .0045, 3), np.array(d)*[s, 1, 1]+r.normal(0, .35, 3), w*r.uniform(.65, 1.1)))
    vp, vr = grow(Rh, Nh, roots, 2); kv = cKDTree(vp); vrt = t_(vr); say('veins', len(vp))
    k = r.choice(hd[(R0[hd][:, 1] < -.03)], 330, replace=False); dp, dr = R0[k], r.gamma(3., .00021, 330).clip(.00025, .00150); kd = cKDTree(dp); drt = t_(dr)
    e1, e2 = B.eyes; cy = []                                                 # black tears: start points along both lower lids (standing pose, gravity is -z)
    for e in (e1, e2):
        for x in np.linspace(-.0115, .0115, 6)+r.normal(0, .0021, 6):
            cy.append((e[0]+x, e[2]-.0072-.0025*(1-min(1, (x/.013)**2)), r.choice([.018, .035, .060, .095, .125])*r.uniform(.8, 1.2), r.choice([.00035, .00055, .00085, .0014])*r.uniform(.8, 1.2), r.uniform(0, 6)))
    mz = (e1+e2)/2+[0, 0, -.071]
    for x in r.uniform(-.021, .021, 7): cy.append((mz[0]+x, mz[2]-.004, r.uniform(.015, .055), r.uniform(.0004, .0010), r.uniform(0, 6)))
    at = B.attrs(None); at['sc'] = scalp_mask(R0); pf = B.uv.mean(1)-np.floor(B.uv.mean(1)); eyein = np.zeros(len(R0)); q = (pf[:, 0] > .76) & (pf[:, 1] < .36) & (np.floor(B.uv.mean(1)[:, 0]) == 0); eyein[np.unique(B.F[q])] = 1; at['eyein'] = eyein
    def fn(a):
        R, P, N, cav, sc = a['R'], a['P'], a['N'], a['cav'], a['sc']; x, y, z = R[:, 0], R[:, 1], R[:, 2]; ax = x.abs(); lo, me, hi = fbm(R, 26, 3, seed=1), fbm(R, 88, 4, seed=2), fbm(R, 400, 4, seed=3); lo2 = fbm(R, 40, 3, seed=9); front = ss(-.030, -.070, y)
        col = mix(C(.655, .595, .515).expand(len(R), 3), C(.495, .525, .425), ss(-.7, .9, lo)); col = mix(col, C(.500, .390, .430), .58*ss(-.2, 1.0, lo2)); col = mix(col, C(.720, .670, .580), .45*ss(.3, 1.4, fbm(R, 60, 3, seed=14)))
        w1, w2, _ = worley(R*58+.42*vec(R, 45, 11), 2); net = 1-ss(.02, .30, w2-w1); col = mix(col, C(.385, .310, .335), net*.38*ss(-.3, .9, fbm(R, 21, 2, seed=5)))                # marbled, bloodless skin
        col = col*(1+.050*me+.040*hi)[:, None]
        # sunken, bruised places
        re = torch.sqrt(((ax-.0325)/1.32)**2+(z-1.5335)**2+((y+.124)/1.7)**2); ring = torch.exp(-(re/.0195)**2)*(1+.20*me); col = mix(col, C(.170, .118, .122), .90*ring); col = mix(col, C(.270, .105, .095), .34*torch.exp(-((re-.0108)/.0022)**2)); col = mix(col, C(.215, .155, .165), .60*gau(R, (.030, -.130, 1.5170), (.013, .013, .0050)))
        col = mix(col, C(.295, .280, .245), .62*gau(R, (.0455, -.098, 1.4760), (.015, .022, .018))); col = mix(col, C(.330, .300, .295), .45*gau(R, (.066, -.085, 1.562), (.013, .022, .018))); col = mix(col, C(.395, .310, .300), .35*gau(R, (.0, -.160, 1.503), (.012, .014, .010))); col = mix(col, C(.055, .025, .030), ss(.35, .9, gau(R, (.0072, -.1475, 1.4955), (.0034, .0052, .0036))))
        col = mix(col, C(.340, .255, .265), .50*ss(.066, .076, ax)*(z > 1.47)); neck = ss(1.425, 1.385, z); col = mix(col, C(.420, .395, .350), .45*neck)
        # lips
        t = (ax/.0252).clamp(0, 1); top = 1.4675+.0100*(1-t**2)**.75*(1-.16*torch.exp(-(x/.0042)**2)); bot = 1.4675-.0108*(1-t**2.4)**.65; edge = .0008*hi+.0009*me; lip = ss(-.0009, .0010, top-z+edge)*ss(-.0009, .0012, z-bot+edge)*ss(-.1330, -.1385, y)*(ax < .0252); crk = (1-torch.sin(math.pi*(x/.00150+.75*fbm(R, 210, 2, seed=31))).abs())**7*lip
        col = mix(col, mix(C(.345, .275, .258).expand(len(R), 3), C(.225, .165, .160), ss(-.4, .9, me)), .80*lip); col = mix(col, C(.480, .430, .380), .55*lip*ss(.75, 1.5, fbm(R, 620, 3, seed=33))); crk = crk*(.35+.65*ss(-.5, .7, fbm(R, 330, 3, seed=34))); col = mix(col, C(.100, .042, .042), .62*crk)
        # veins under and in the skin
        d, i, ok = near(kv, R); rr = vrt[torch.as_tensor(i, device=dev)]; thin = 1-.55*lip-.5*sc; vi = torch.exp(-(d/(rr*1.25))**2)*ok*thin; vh = torch.exp(-(d/(rr*4.0+.0004))**2)*ok*thin; fade = .35+.65*ss(-.8, .6, fbm(R, 50, 2, seed=77)); col = mix(col, C(.385, .365, .400), .34*vh*fade); col = mix(col, C(.225, .205, .265), .52*vi*fade)
        # dry cracks, mostly forehead, cheekbones, chin
        c1, c2, ch = worley(R*150+.40*vec(R, 120, 41), 9); cm = ss(.15, 1.05, fbm(R, 34, 3, seed=43)+.25*front)*(1-lip)*(1-ring.clamp(0, 1))*(1-sc); brk = ss(-.5, .5, fbm(R, 270, 3, seed=44)); ck = torch.exp(-((c2-c1)/.026)**2)*cm*brk; flk = torch.exp(-((c2-c1-.085)/.040)**2)*cm*brk*ss(-.2, .6, fbm(R, 520, 2, seed=45)); d1, d2, _ = worley(R*430+.4*vec(R, 260, 46), 19); ck2 = torch.exp(-((d2-d1)/.040)**2)*ss(.0, 1.1, cm+.4*fbm(R, 90, 3, seed=48)-.35); col = mix(col, C(.250, .180, .160), .50*ck+.22*ck2); col = mix(col, C(.640, .610, .545), .34*flk); col = col*(1+.045*cm*(RT[ch, 0]-.5)*2)[:, None]
        pit, fu1, fu2 = micro(R); fat = .55+.75*gau(R, (.018, -.150, 1.500), (.024, .024, .022))+.35*gau(R, (0, -.140, 1.585), (.040, .03, .020)); col = col*(1-.26*pit*fat-.085*fu1-.035*fu2)[:, None]
        # mould and liver spots
        m1, _, mh = worley(R*215+.2*vec(R, 160, 51), 12); sp = ss(.0, .06, .06+.30*RT[mh, 1]**5-m1)*ss(.35, 1.2, fbm(R, 30, 3, seed=53)+.5*neck+.4*sc); col = mix(col, C(.190, .195, .155), .72*sp)
        # grime in the hollows, round the hairline and neck
        near_h = ((sc > .01) & (sc < .99)).float(); g = ss(.25, 1.35, fbm(R, 48, 5, seed=61)+.75*cav.clamp(0, 1.2)+.65*neck+.8*near_h+.25*ss(1.45, 1.42, z)); col = mix(col, C(.225, .170, .125), .58*g*(1-.6*ring))
        col = mix(col, C(.120, .098, .095)*(1+.35*fbm(R, 1500, 2, seed=63))[:, None], .93*sc)                                                                              # scalp: roots and stubble
        # black tears
        tear = torch.zeros(len(R), device=dev); wet = tear.clone()
        rim_ = tear.clone(); fine = fbm(R, 900, 3, seed=79)
        for x0, z0, ln, wd, ph in cy:
            dz = z0-P[:, 2]; pr = (dz/ln).clamp(0, 1); c = x0+.0017*torch.sin(dz*88+ph)*ss(0, .02, dz)+.0008*torch.sin(dz*255+ph*2)+.0004*torch.sin(dz*640+ph*3); wdz = wd*(1-.62*pr)*(.66+.34*torch.sin(dz*190+ph*1.7)*torch.sin(dz*83+ph*.6)); q = ((P[:, 0]-c)/wdz).abs()+.20*fine+.16*hi; on = ss(-.001, .0015, dz)*ss(ln, ln*.82, dz)*(N[:, 1] > .10)
            m = ss(1.30, .72, q)*on; tear = torch.maximum(tear, m*(1-.60*pr)*(.55+.45*ss(-.9, .2, me+.6*hi+.5*fine))); rim_ = torch.maximum(rim_, torch.exp(-((q-1.12)/.30)**2)*on*(1-.5*pr)); wet = torch.maximum(wet, m*(1-pr))
        smg = gau(R, (.030, -.128, 1.5100), (.010, .014, .0120))*ss(-.5, 1., fbm(R*torch.tensor([1., 1., .35], device=dev), 150, 4, seed=78)); col = mix(col, C(.130, .095, .088), .62*smg); col = mix(col, C(.215, .105, .085), .46*rim_*(1-sc)); col = mix(col, C(.050, .032, .030), .93*tear*(1-sc)); col = mix(col, C(.190, .060, .062), .75*a['eyein'])
        dd, di, dk = near(kd, R, .0016); q = drt[torch.as_tensor(di, device=dev)]; drop = ((dd < q) & (dk > 0)).float()*(1-a['eyein']); cap = torch.sqrt((q*q-dd*dd).clamp(min=0))*620*drop; col = col*(1-.10*drop)[:, None]
        # relief
        nx = fbm(R*torch.tensor([1., .2, .2], device=dev), 45, 2, seed=81); h = skin_grain(R, .55+.9*gau(R, (.018, -.150, 1.505), (.020, .02, .018))); fz = z-.0040*(x/.045)**2+.0010*nx; h = h-.17*lines(fz, (1.5712, 1.5788, 1.5866, 1.5950), .00062)*torch.exp(-(x/.040)**4)*front*(1-sc); h = h-.20*torch.exp(-((ax-.0058-.25*(z-1.559))/.00065)**2)*torch.exp(-((z-1.5595)/.0062)**2)*front
        ex, ez = ax-.0470, z-1.5330; er = torch.sqrt(ex**2+ez**2); th = torch.atan2(ez, ex); h = h-.13*torch.exp(-((torch.frac(th*2.6+.15*me+9)-.5)/.11)**2)*torch.exp(-((er-.0125)/.0085)**2)*(ex > 0)*front; h = h-.12*lines(re+.0004*nx, (.0148, .0171, .0198, .0229), .00042)*ss(1.5315, 1.5265, z)*front
        h = h-.30*crk+.10*lip*fbm(R, 700, 3, seed=85); h = h-.15*lines(z+.0013*nx, (1.3515, 1.3630, 1.3755, 1.3885), .00070)*ss(1.404, 1.397, z); h = h-.15*ck-.07*ck2+.09*flk-.115*pit*fat-.052*fu1-.024*fu2+.05*cm*(RT[ch, 2]-.5); h = h+.17*vi+.05*vh+.05*hi+.07*me+.10*sp*fbm(R, 1300, 2, seed=87)+.07*tear*(1+.8*fine)+cap
        ro = .47+.055*hi+.05*me-.15*ss(.1, 1.2, fbm(R, 24, 3, seed=91))*front-.10*ring.clamp(0, 1)-.08*lip+.12*cm*.6+.10*g+.18*sc; ro = ro+.05*fu1-.035*fbm(R, 700, 2, seed=92); ro = ro*(1-.52*wet); ro = ro-.25*a['eyein']; ro = torch.where(drop > 0, torch.full_like(ro, .03), ro); return dict(col=col, rough=ro.clamp(.03, .9), hgt=h)
    bake('head', B.F, B.uv, {k: tuple(q//3*4 for q in v) for k, v in HEAD.items()}, 4096, 8192, at, fn, hr=(-.9, 1.6), chunk=1200000)

# ---------------------------------------------------------------- hands
FN = ('thumb', 'index', 'middle', 'ring', 'pinky')
def finger_map(B):
    """segments of all finger bones: start, end, distance from the segment's end to the fingertip, upward direction"""
    seg = []
    for k in 'LR':
        for f in FN:
            b = [B.b.index('%s%d.%s' % (f, i, k)) for i in (1, 2, 3)]; L = [np.linalg.norm(B.rt[j]-B.rh[j]) for j in b]
            for n, j in enumerate(b): seg.append((B.rh[j], B.rt[j], sum(L[n+1:]), L[n], B.rz[j], n))
    return [t_(np.array([s[c] for s in seg])) for c in range(6)]
def on_finger(R, M):
    a, b, rest, L, up, n = M; best = torch.full((len(R),), 9., device=dev); s = torch.full((len(R),), .2, device=dev); j = torch.zeros(len(R), dtype=torch.long, device=dev); tt = torch.zeros(len(R), device=dev)
    for k in range(len(a)):
        ab = b[k]-a[k]; t = ((R-a[k])@ab/(ab@ab)).clamp(0, 1); d = (R-a[k]-t[:, None]*ab).norm(dim=1); m = d < best; best = torch.where(m, d, best); j = torch.where(m, torch.full_like(j, k), j); s = torch.where(m, rest[k]+(1-t)*L[k], s); tt = torch.where(m, t, tt)
    return best, s, j, tt
def hand_veins(B, seed, w=1.):
    r = np.random.default_rng(seed); pg = np.floor(B.uv.mean(1)).astype(int); q = np.isin(pg[:, 0], (2, 3)); ids = np.unique(B.F[q]); Rh, Nh = B.R[ids], B.NR[ids]; roots = []; kd = cKDTree(Rh)
    for k, s in (('L', 1), ('R', -1)):
        h, t, up = B.rh[B.b.index('hand.'+k)], B.rt[B.b.index('hand.'+k)], B.rz[B.b.index('hand.'+k)]; f0 = B.rh[B.b.index('fore.'+k)]; d = nrm(t-h); side = nrm(np.cross(d, up)); arm = nrm(f0-h)
        for x in np.linspace(-.019, .020, 4): roots.append((h+side*x+up*.022+r.normal(0, .003, 3), d+r.normal(0, .16, 3), w*r.uniform(.00080, .00120)))
        for x in np.linspace(-.014, .014, 2): roots.append((h+side*x+up*.020, arm+r.normal(0, .20, 3), w*r.uniform(.00070, .00110)))
        for x in (-.010, .008): roots.append((h+side*x-up*.018, arm+r.normal(0, .2, 3), w*r.uniform(.00060, .0010)))
    p, q = grow(Rh, Nh, roots, seed+1, branch=.0036, taper=.99900, wobble=.026, limit=620); say('hand veins', len(p)); return cKDTree(p), t_(q)
def ghost_hand_fn(B):
    M = finger_map(B); kv, vr = hand_veins(B, 40); r = np.random.default_rng(3); pg = np.floor(B.uv.mean(1)).astype(int); ids = np.unique(B.F[np.isin(pg[:, 0], (2, 3))]); sc_ = []
    for _ in range(34): i = r.choice(ids); n = B.NR[i]; d = nrm(np.cross(n, r.normal(size=3))); L = r.uniform(.006, .034); sc_.append((B.R[i]-d*L/2, B.R[i]+d*L/2, r.uniform(.00010, .00028)))
    up_ = M[4]
    def fn(a):
        R, N, cav = a['R'], a['NR'], a['cav']; lo, me, hi = fbm(R, 26, 3, seed=1), fbm(R, 88, 4, seed=2), fbm(R, 400, 4, seed=3); dst, s, j, t = on_finger(R, M); dors = (N*up_[j]).sum(1); fin = (s < .115).float()
        col = mix(C(.640, .580, .500).expand(len(R), 3), C(.485, .510, .415), ss(-.7, .9, lo)); col = mix(col, C(.480, .365, .400), .58*ss(-.2, 1., fbm(R, 40, 3, seed=9))); w1, w2, _ = worley(R*70+.42*vec(R, 45, 11), 2); col = mix(col, C(.365, .290, .310), (1-ss(.02, .30, w2-w1))*.42*ss(-.6, .6, fbm(R, 21, 2, seed=5))); col = col*(1+.05*me+.045*hi)[:, None]
        dk = ss(.078, .012, s+.012*lo+.006*me)*fin; col = mix(col, C(.200, .150, .155), .86*dk); tip = ss(.028, .004, s+.005*me); col = mix(col, C(.062, .050, .048), .93*tip*fin)                                    # fingers going black from the tips
        L = M[3][j]; ds = torch.minimum(t*L, torch.where(M[5][j] < 1.5, (1-t)*L, torch.full_like(t, .05))); kn = torch.exp(-(ds/.0085)**2)*ss(-.1, .6, dors)*fin; col = mix(col, C(.315, .205, .205), .50*kn)
        d, i, ok = near(kv, R, .006); rr = vr[torch.as_tensor(i, device=dev)]; vi = torch.exp(-(d/(rr*1.2))**2)*ok; vh = torch.exp(-(d/(rr*3.2+.0005))**2)*ok; vis = (1-.7*tip)*ss(-.8, .1, dors+(1-fin)); col = mix(col, C(.345, .325, .365), .40*vh*vis); col = mix(col, C(.200, .180, .240), .55*vi*vis)
        cre = lines(ds*torch.sign(t-.5)+.0005*me, (-.0052, -.0034, -.0017, 0, .0017, .0034, .0052), .00030)*kn; col = mix(col, C(.130, .090, .085), .72*cre); g = ss(.0, 1.3, fbm(R, 60, 5, seed=61)+.25*cav.clamp(0, 1.2)+.9*kn+.7*tip-.25); col = mix(col, C(.190, .140, .100), .66*g)
        c1, c2, ch = worley(R*230+.40*vec(R, 130, 41), 9); cm = ss(.7, 1.6, fbm(R, 38, 3, seed=43)+.9*kn); ck = torch.exp(-((c2-c1)/.042)**2)*cm; col = mix(col, C(.170, .105, .095), .60*ck); f1, f2, _ = worley(R*torch.tensor([620., 620., 430.], device=dev)+.3*vec(R, 300, 47), 23); fur = torch.exp(-((f2-f1)/.10)**2)*(1-tip*fin); fur = fur*(.45+.55*ss(-.5, .8, me)); sr = torch.zeros(len(R), device=dev)
        for p, q, w in sc_: p, ab = t_(p), t_(q-p); tt = ((R-p)@ab/(ab@ab)).clamp(0, 1); dd = (R-p-tt[:, None]*ab).norm(dim=1)+.00012*hi; sr = torch.maximum(sr, torch.exp(-(dd/w)**2)*(1-(2*tt-1)**4))
        col = mix(col, C(.200, .060, .058), .80*sr*(1-tip)); h = skin_grain(R, .35)-.045*fur-.26*cre-.15*ck+.30*vi*vis+.22*vh*vis-.16*sr+.06*hi+.09*me; ro = .50+.06*hi+.05*me-.16*ss(.2, 1.2, fbm(R, 24, 3, seed=91))-.12*tip+.10*g; return dict(col=col, rough=ro.clamp(.12, .9), hgt=h)
    return fn
def hands(): B = Body(os.path.join(W_, 'body.npz')); f = ghost_hand_fn(B); bake('hands', B.F, B.uv, HAND, 3072, 6144, B.attrs(None), f, hr=(-1., 1.)); bake('forearm', B.F, B.uv, FORE, 1024, 2048, B.attrs(None), f, hr=(-1., 1.))

# ---------------------------------------------------------------- living skin for the man
def man_head():
    B = Body(os.path.join(D, 'man_work', 'body.npz')); r = np.random.default_rng(8)
    def fn(a):
        R, cav = a['R'], a['cav']; x, y, z = R[:, 0], R[:, 1], R[:, 2]; z = z-.040; ax = x.abs(); lo, me, hi = fbm(R, 26, 3, seed=1), fbm(R, 88, 4, seed=2), fbm(R, 420, 4, seed=3); front = ss(-.030, -.070, y)        # the male head sits 4 cm higher
        Rm = torch.stack([x, y, z], 1); col = mix(C(.735, .560, .465).expand(len(R), 3), C(.690, .500, .405), ss(-.8, .9, lo)); red = gau(Rm, (.045, -.115, 1.502), (.018, .02, .014))+.9*gau(Rm, (0, -.160, 1.502), (.013, .015, .011))+.6*ss(.066, .076, ax); col = mix(col, C(.700, .390, .330), .42*red); col = mix(col, C(.560, .400, .340), .45*torch.exp(-(torch.sqrt(((ax-.0325)/1.3)**2+(z-1.5335)**2)/.0150)**2)); col = col*(1+.045*me+.050*hi)[:, None]
        t = (ax/.0265).clamp(0, 1); top = 1.4690+.0080*(1-t**2)**.75; bot = 1.4690-.0095*(1-t**2.4)**.65; lip = ss(-.001, .001, top-z+.0008*hi)*ss(-.001, .001, z-bot+.0008*hi)*(y < -.120)*(ax < .0265); col = mix(col, C(.600, .345, .315), .72*lip)
        beard = ss(1.500, 1.480, z+.010*(1-ss(.0, .040, ax)))*ss(1.385, 1.420, z)*ss(-.010, -.040, y)*(1-lip)+ss(1.486, 1.480, z)*ss(1.474, 1.479, z)*(ax < .024)*front; w, _, h_ = worley(R*1350, 21); st = torch.exp(-(w/.20)**2); col = mix(col, C(.330, .270, .245), .30*beard); col = mix(col, C(.085, .065, .055), .85*st*beard)
        bz = 1.5555+.0050*torch.sin(((ax-.012)/.040).clamp(0, 1)*math.pi)-.004*ss(.040, .052, ax); br = torch.exp(-((z-bz)/.0036)**2)*ss(.008, .014, ax)*ss(.056, .046, ax)*front; hr = (1-torch.sin(math.pi*((ax*.8+z*1.0)/.00085+.6*fbm(R, 500, 2, seed=22))).abs())**1.5; col = mix(col, C(.090, .062, .048), .90*br*(.45+.55*hr)); col = mix(col, C(.110, .080, .065), .92*t_(np.zeros(1))[0]*lo)
        h = skin_grain(R, .7+.9*gau(Rm, (.018, -.150, 1.505), (.020, .02, .018)))+.05*hi+.05*me+.10*st*beard-.10*lines(z+.001*me, (1.575, 1.584, 1.593), .0007)*torch.exp(-(x/.040)**4)*front; ro = .46+.05*hi-.09*gau(Rm, (0, -.150, 1.53), (.022, .03, .06))-.08*lip; return dict(col=col, rough=ro.clamp(.2, .9), hgt=h)
    bake('man_head', B.F, B.uv, {k: tuple(q//3*2 for q in v) for k, v in HEAD.items()}, 2048, 4096, B.attrs(None), fn, hr=(-.9, .9))
def man_hands():
    B = Body(os.path.join(D, 'man_work', 'body.npz')); M = finger_map(B); kv, vr = hand_veins(B, 90, .8); up_ = M[4]
    def fn(a):
        R, N, cav = a['R'], a['NR'], a['cav']; lo, me, hi = fbm(R, 26, 3, seed=1), fbm(R, 88, 4, seed=2), fbm(R, 420, 4, seed=3); dst, s, j, t = on_finger(R, M); dors = (N*up_[j]).sum(1); fin = (s < .105).float(); L = M[3][j]
        col = mix(C(.725, .545, .450).expand(len(R), 3), C(.670, .480, .390), ss(-.8, .9, lo)); palm = ss(.1, -.5, dors); col = mix(col, C(.760, .535, .465), .55*palm); col = mix(col, C(.730, .430, .375), .55*ss(.026, .004, s)*fin); ds = torch.minimum(t*L, torch.where(M[5][j] < 1.5, (1-t)*L, torch.full_like(t, .05))); kn = torch.exp(-(ds/.0080)**2)*ss(-.1, .6, dors)*fin; col = mix(col, C(.640, .385, .325), .45*kn); col = col*(1+.045*me+.045*hi)[:, None]
        d, i, ok = near(kv, R, .006); rr = vr[torch.as_tensor(i, device=dev)]; vh = torch.exp(-(d/(rr*2.6+.0005))**2)*ok*ss(-.2, .5, dors); col = mix(col, C(.500, .420, .420), .34*vh); cre = lines(ds*torch.sign(t-.5)+.0005*me, (-.0052, -.0034, -.0017, 0, .0017, .0034, .0052), .00030)*(kn+.6*palm*fin*torch.exp(-(ds/.004)**2)); col = mix(col, C(.430, .250, .205), .55*cre)
        # finger nails: the plate on the upper side of every last joint
        last = M[5][j] > 1.5; ab = (M[1][j]-M[0][j]); ax_ = ab/ab.norm(dim=1, keepdim=True); q = R-M[1][j]; al = -(q*ax_).sum(1); sd = torch.cross(ax_, up_[j], dim=1); lat = (q*sd).sum(1).abs(); thumb = (j % 15) < 3; W2 = torch.where(thumb, torch.full_like(s, .0070), torch.full_like(s, .0056)); LN = torch.where(thumb, torch.full_like(s, .0145), torch.full_like(s, .0118)); f = (al-.0008)/LN; nail = last*ss(.25, .55, dors)*ss(1.0, .86, lat/W2)*ss(-.06, .02, f)*ss(1.0, .93, f+.28*(lat/W2)**2)
        nc = mix(C(.830, .640, .575).expand(len(R), 3), C(.880, .760, .700), ss(.72, .86, f)*ss(.8, .5, lat/W2)); nc = mix(nc, C(.900, .860, .790), ss(.10, .04, f)); nc = nc*(1+.02*torch.sin(lat/.00032))[:, None]; col = mix(col, nc, nail); rim = last*ss(.15, .45, dors)*torch.exp(-((lat/W2-1.03)/.07)**2)*ss(-.1, .0, f)*ss(1.1, 1., f)+last*ss(.2, .5, dors)*torch.exp(-((f+.28*(lat/W2)**2-1.03)/.05)**2)*(lat < W2); col = mix(col, C(.560, .310, .260), .55*rim.clamp(0, 1))
        w, _, _ = worley(R*torch.tensor([1., 1., 1.], device=dev)*1000, 30); h = skin_grain(R, .4)*(1-nail)-.24*cre+.16*vh+.05*hi*(1-nail)+.07*me-.12*rim+.05*nail+.010*nail*torch.sin(lat/.00032); print_ = torch.sin((dst*0+s*1.0+.0016*me)/.00026*math.pi)*palm*ss(.022, .010, s); h = h+.020*print_; ro = .50+.05*hi+.03*me-.05*palm; ro = ro*(1-nail)+.24*nail; return dict(col=col, rough=ro.clamp(.15, .9), hgt=h)
    bake('man_hands', B.F, B.uv, HAND, 3072, 6144, B.attrs(None), fn, hr=(-.8, .8)); bake('man_forearm', B.F, B.uv, FORE, 1024, 2048, B.attrs(None), fn, hr=(-.8, .8))

# ---------------------------------------------------------------- flat textures: eye, nail, lace
def plane(H, W, w_m, h_m): y, x = np.mgrid[0:H, 0:W]; return t_(np.stack([(x.ravel()+.5)/W*w_m, 1-(y.ravel()+.5)/H, np.zeros(H*W)], 1))*torch.tensor([1., h_m, 1.], device=dev)
def flat(name, H, W, fn, hr=(-1., 1.)): img = {k: v.detach().cpu().numpy().reshape((H, W)+tuple(v.shape[1:])) for k, v in fn().items()}; finish(name, img, None, hr, 95)
def eye():
    n = 1536; p = plane(n, n, 2., 2.)-torch.tensor([1., 1., 0.], device=dev); x, y = p[:, 0], p[:, 1]; r = torch.sqrt(x*x+y*y); th = torch.atan2(y, x); u = torch.stack([torch.cos(th), torch.sin(th), r*0], 1)
    rg = np.random.default_rng(6); im = np.zeros((n, n), np.float32)                                                  # broken blood vessels creeping in from the edge
    for _ in range(110):
        a = rg.uniform(0, 6.283); q = np.array([math.cos(a), math.sin(a)])*1.02; d = -q; w = rg.uniform(1.5, 4.2); stack = [(q, d, w, rg.integers(60, 150))]
        while stack:
            q, d, w, k = stack.pop()
            for _ in range(int(k)):
                b = rg.normal(0, .17); d = np.array([d[0]*math.cos(b)-d[1]*math.sin(b), d[0]*math.sin(b)+d[1]*math.cos(b)]); e = q+d*.008
                if np.hypot(*e) < .51: break
                pull = -e/np.hypot(*e); d = d*.97+pull*.03; d = d/np.hypot(*d)
                cv2.line(im, tuple(int((c*(1 if i == 0 else -1)+1)/2*n) for i, c in enumerate(q)), tuple(int((c*(1 if i == 0 else -1)+1)/2*n) for i, c in enumerate(e)), 1., max(1, int(round(w))), cv2.LINE_AA); q = e; w *= .985
                if rg.random() < .075: b = rg.choice([-1, 1])*rg.uniform(.35, .9); stack.append((q, np.array([d[0]*math.cos(b)-d[1]*math.sin(b), d[0]*math.sin(b)+d[1]*math.cos(b)]), w*.7, k*.5))
    ves = t_((.65*cv2.GaussianBlur(im, (0, 0), .8)+.35*cv2.GaussianBlur(im, (0, 0), 5)).ravel())
    def fn():
        me, lo = fbm(p, 7, 4, seed=2), fbm(p, 2.2, 3, seed=1); col = mix(C(.670, .635, .560).expand(len(p), 3), C(.560, .470, .400), ss(.52, .95, r+.10*lo+.05*me)); col = mix(col, C(.500, .385, .330), .50*ss(.66, 1.08, r+.08*me)); col = mix(col, C(.360, .110, .095), .90*ves*ss(.475, .585, r)); R_i = .485; fib = fbm(u*torch.tensor([1., 1., 1.], device=dev)+r[:, None]*.35, 13, 4, seed=5)
        iris = mix(C(.640, .660, .645).expand(len(p), 3), C(.520, .545, .540), ss(-.7, .9, fib)); iris = mix(iris, C(.715, .720, .690), .72*ss(-.4, .9, lo+.4*me)); iris = mix(iris, C(.345, .350, .350), ss(.80, 1.02, r/R_i)*.62); pu = ss(.215, .150, r+.010*me); iris = mix(iris, C(.255, .265, .270), .72*pu); m = ss(R_i+.030, R_i-.022, r+.010*me); col = mix(col, iris, m); col = mix(col, C(.740, .750, .730), .42*ss(-.1, 1.1, fbm(p, 3.4, 4, seed=8))*m)           # clouded over
        return dict(col=col, rough=torch.full_like(r, .10)+.05*ss(0, 1, me), hgt=.03*me+.06*ves)
    flat('eye', n, n, fn, (-.5, .5))
def nail():
    H, W = 768, 384; p = plane(H, W, .010, .026); x, v = p[:, 0]/.010*2-1, p[:, 1]/.026
    def fn(): me = fbm(p, 420, 4, seed=2); ri = fbm(p*torch.tensor([1., .05, 1.], device=dev), 1500, 3, seed=3); col = mix(C(.385, .345, .275).expand(len(p), 3), C(.250, .212, .165), ss(.2, 1., v+.2*me)); col = col*(1+.10*ri+.08*me)[:, None]; col = mix(col, C(.105, .078, .058), .85*ss(.55, 1.35, v*.9+.5*me+.45*x.abs())); col = mix(col, C(.075, .055, .048), .9*ss(.16, .0, v+.05*me)); return dict(col=col, rough=(.38+.08*me).clamp(.2, .8), hgt=.045*ri+.03*me)
    flat('nail', H, W, fn, (-.4, .4))
def lace():
    """machine lace: hexagon net, flowers, scalloped picot edge. Covers 160 x 50 mm and repeats sideways."""
    Q = 3; W, H = 2048*Q, 640*Q; mm = W/160.; im = np.zeros((H, W), np.uint8); cy = 24*mm; r0 = np.random.default_rng(2)
    def ln(a, b, w):
        for o in (-W, 0, W): cv2.line(im, (int(a[0]+o), int(a[1])), (int(b[0]+o), int(b[1])), 255, max(1, int(w*mm)), cv2.LINE_AA)
    s = 160/100/math.sqrt(3)*mm
    for i in range(-1, 102):
        for j in range(-1, int(H/(1.5*s))+2):
            c = ((i+.5*(j % 2))*math.sqrt(3)*s, j*1.5*s); a = [(c[0]+s*math.cos(math.radians(60*k-30)), c[1]+s*math.sin(math.radians(60*k-30))) for k in range(6)]
            for k in (0, 1, 2): ln(a[k], a[k+1], .16)
    def blob(c, rx, ry, a, f=-1):
        for o in (-W, 0, W): cv2.ellipse(im, (int(c[0]+o), int(c[1])), (max(1, int(rx*mm)), max(1, int(ry*mm))), a, 0, 360, 255, f if f < 0 else max(1, int(f*mm)), cv2.LINE_AA)
    n = 8; per = 160*mm/n; edge = np.zeros(W)
    xs = np.arange(W); edge = (39.5+7.0*np.abs(np.sin(xs/per*math.pi))**.8)*mm
    for k in range(n):
        c = ((k+.5)*per, 29*mm)
        for q in range(8): a = q*45; blob((c[0]+math.cos(math.radians(a))*4.3*mm, c[1]+math.sin(math.radians(a))*4.3*mm), 2.7, 1.35, a)
        blob(c, 1.7, 1.7, 0); cv2.circle(im, (int(c[0]), int(c[1])), int(.7*mm), 0, -1, cv2.LINE_AA)
        for q, y in ((-.5, 36), (.5, 36)): blob((c[0]+q*per*.62, y*mm), 2.4, 1.0, 35 if q < 0 else -35)
        for t in np.linspace(0, 1, 40): x = (k+t)*per; y = 14*mm+4*mm*math.sin(t*2*math.pi); blob((x, y), .55, .55, 0)
        for q in range(5): blob(((k+.1+.2*q)*per, (13+3*math.cos(q*2.5))*mm), 1.6, .75, 60*q)
        d = ((k)*per, 8*mm)
        for q in range(5): blob((d[0]+math.cos(math.radians(72*q))*1.9*mm, d[1]+math.sin(math.radians(72*q))*1.9*mm), 1.35, .8, 72*q)
    for x in range(0, W, max(1, int(.25*mm))): y = edge[x]; cv2.circle(im, (x, int(y)), int(.42*mm), 255, -1);
    for x in range(0, W, int(1.6*mm)): cv2.circle(im, (x, int(edge[x]+.8*mm)), int(.62*mm), 255, max(1, int(.20*mm)), cv2.LINE_AA)
    im[:int(2.2*mm)] = 255; Y = np.arange(H)[:, None]; im[Y > edge[None]+1.7*mm] = 0; A = cv2.resize(im, (2048, 640), interpolation=cv2.INTER_AREA).astype('f4')/255; At = t_(A.ravel()); p = plane(640, 2048, .160, .050)
    def fn(): a = p[:, 0]/.16*2*math.pi; q = torch.stack([torch.cos(a)*.0255, torch.sin(a)*.0255, p[:, 1]], 1); me, lo = fbm(q, 160, 4, seed=2), fbm(q, 38, 4, seed=1); col = mix(C(.590, .560, .485).expand(len(p), 3), C(.430, .385, .310), ss(-.3, 1.3, lo)); col = mix(col, C(.200, .168, .130), .7*ss(.6, 1.5, lo+.6*me)); rot = ss(-1.30, -1.05, fbm(q, 60, 4, seed=7)+.35*(p[:, 1]/.05)); return dict(col=col*(.80+.20*At)[:, None], alpha=(At*1.25*rot).clamp(0, 1), rough=torch.full_like(At, .85), hgt=.22*At+.05*me)
    flat('lace', 640, 2048, fn, (-.5, .5))

# ---------------------------------------------------------------- the gown: scanned black jacquard, 130 years in the ground
class Cloth:
    def __init__(s, tex=.00030):
        f = lambda n, g=False: cv2.imread(os.path.join(D, 'textures', 'floral_jacquard_%s.jpg' % n), 0 if g else 1); w = int(round(.25295/tex)); h = int(round(.38360/tex)); rs = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        c = rs(f('Diffuse'))[..., ::-1].astype('f4')/255; r = rs(f('Rough', True)).astype('f4')/255; n = rs(f('nor_gl'))[..., ::-1].astype('f4')/255*2-1; pat = cv2.GaussianBlur(c.mean(2), (0, 0), 1.2); lo, hi = np.percentile(pat, (8, 92)); s.h, s.w = h, w; s.avg = t_(c.mean((0, 1))); s.T = t_(np.dstack([c, r, np.clip((pat-lo)/(hi-lo), 0, 1), n[..., 0], n[..., 1]])).permute(2, 0, 1)[None]
    def __call__(s, u, v):
        """u across the cloth, v up the cloth (metres); motifs stand upright"""
        x = torch.frac(v/.25295+100)*s.w-.5; y = torch.frac(u/.38360+100)*s.h-.5; x0, y0 = torch.floor(x).long(), torch.floor(y).long(); fx, fy = (x-x0)[None], (y-y0)[None]; g = lambda a, b: s.T[0][:, b % s.h, a % s.w]; q = (g(x0, y0)*(1-fx)+g(x0+1, y0)*fx)*(1-fy)+(g(x0, y0+1)*(1-fx)+g(x0+1, y0+1)*fx)*fy; return q[:3].T, q[3], q[4]
CL = None
def aged(u, v, P, N, down, wetf=0., hem=None, seed=0, worn=0.):
    """colour, roughness, relief of the old silk. P: place in space, down: 0 at the shoulders .. 1 at the floor"""
    global CL
    CL = CL or Cloth(); col, ro, pat = CL(u, v); lo, me, hi = fbm(P, 7, 4, seed=1+seed), fbm(P, 26, 4, seed=2+seed), fbm(P, 130, 4, seed=3+seed); q2 = torch.stack([u, v, u*0], 1); th = torch.sin(u/.00052*math.pi)*torch.sin(v/.00052*math.pi)
    col = mix(col, CL.avg.expand(len(u), 3), torch.full_like(u, .72)); col = col*C(1.0, .95, .91)*((.68+.06*me)*(.78+.42*pat))[:, None]; col = mix(col, C(.165, .138, .114)*(.78+.42*pat)[:, None], .30*ss(-.4, 1.2, lo+.4*me+worn))                                                          # black silk fades to brown
    col = mix(col, C(.285, .250, .210)*(.84+.26*pat)[:, None], .22*ss(.55, 1.6, me+.7*hi*.5+worn)); dust = ss(.10, .85, N[:, 2])*(.55+.45*ss(-.6, .8, me)); col = mix(col, C(.400, .380, .345), .34*dust)
    # tide marks where water dried
    f = fbm(P, 5.5, 4, seed=11+seed)+1.1*down; k = torch.frac(f*1.6+20); tide = torch.exp(-((k-.5)/.030)**2)*ss(-.6, .5, lo); ins = ss(.5, .85, k)*(1-ss(.85, 1., k)); col = mix(col, C(.300, .265, .210), .30*tide); col = mix(col, C(.235, .212, .178), .12*ins)
    # mould colonies
    m1, m2, mh = worley(P*46+.25*vec(P, 60, 13), 4+seed); rad = .10+.42*RT[mh, 0]**3; cl = ss(.15, 1.1, fbm(P, 9, 3, seed=17+seed)+.5*down); mo = ss(.0, .16, rad-m1+.10*hi*.6)*cl; rg = torch.exp(-((m1-rad)/.05)**2)*cl; col = mix(col, C(.285, .305, .255), .44*mo*(.7+.3*hi)); col = mix(col, C(.400, .415, .365), .22*rg)
    # grave mud
    mud = ss(.55, 1.30, 1.52*down**3.4+.30*me+.26*lo+.10*hi); col = mix(col, mix(C(.205, .152, .104).expand(len(u), 3), C(.305, .235, .165), ss(-.6, 1.6, hi+me)), .84*mud); s1, _, sh = worley(P*85, 7+seed); spl = ss(.0, .08, .05+.40*RT[sh, 2]**6-s1)*ss(.25, .75, down+.12*me); col = mix(col, C(.240, .172, .118), .88*spl)
    col = mix(col, col*.62, torch.as_tensor(wetf, device=dev)*torch.ones(len(u), device=dev)); ro = .33+.14*ro+.20*pat+.20*dust+.20*mo+.26*mud+.05*hi*.5-.07*torch.as_tensor(wetf, device=dev); h = .11*pat+.030*th+.05*fbm(q2, 900, 2, seed=5)+.10*hi*.5+.18*mo*(1+hi*.5)+.30*mud*(1+.7*hi)+.35*spl+.04*tide; return col, ro.clamp(.16, .98), h, hi
def tears(u, v, h_hem, P, reach=.16, seed=0, holes=1.):
    """1 = cloth, 0 = gone. Long vertical rips from the hem, moth holes, frayed threads along every edge"""
    q = torch.stack([u, v*.13, u*0+seed*3.1], 1); q3 = torch.stack([u, v, u*0+seed], 1); a = h_hem/reach+.62*fbm(q, 24, 4, seed=21+seed)+.30*fbm(q, 95, 3, seed=22+seed)+.25*fbm(q3, 60, 3, seed=23+seed); w, _, wh = worley(q3*42, 31+seed); ra = .04+.40*RT[wh, 1]**4.5; dens = ss(.55, 1.5, fbm(q3, 6, 3, seed=25+seed)+.9*(1-(h_hem/.9).clamp(0, 1)))*holes; b = (w-ra*dens+.05*fbm(q3, 420, 2, seed=27+seed))/.05
    k = torch.minimum(a*2.2-.9, torch.where(dens > .02, b, torch.full_like(b, 9.))); warp = (torch.sin(u/.00095*math.pi)*.5+.5); return ss(-.10, .10, k-.55*warp*ss(.9, .0, k)*.9+.12), k
def gown_pages():
    Z, G = np.load(os.path.join(W_, 'body.npz')), np.load(os.path.join(W_, 'gown.npz')); V, F, uv = G['bodice_V'].astype('f8'), G['bodice_F'], G['bodice_pageuv']; T = 2048; pages = {}
    for i, k in enumerate(((0, 1), (1, 1), (2, 1), (3, 0), (0, 3), (1, 3), (2, 3), (3, 2))): pages[k] = ((i % 4)*T, (i//4)*T, T, T)
    HT = 2*T+672
    for i, k in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))): pages[k] = (i*T, HT-T, T, T)                    # only the lowest 30 % of these is used
    a3 = np.linalg.norm(np.cross(V[F[:, 2]]-V[F[:, 0]], V[F[:, 3]]-V[F[:, 1]]), axis=1).sum(); d1, d2 = uv[:, 2]-uv[:, 0], uv[:, 3]-uv[:, 1]; a2 = np.abs(d1[:, 0]*d2[:, 1]-d1[:, 1]*d2[:, 0]).sum(); m = math.sqrt(a3/a2); say('bodice scale %.3f m per page' % m); N = vnormals(V, F); H = np.load(os.path.join(W_, 'hair.npz')); hp = H['scalp'][::9, 12:].reshape(-1, 3); wet = np.exp(-(cKDTree(hp).query(V, workers=-1)[0]/.022)**2); zc = V[:, 2]; top = float(Z['height']); buttons = G['buttons_P']; bx = float(buttons[:, 0].mean())
    # cloth coordinates per corner: page units in metres; texel version comes from the page itself
    fl = uv.reshape(-1, 2)*m; n = len(F)*4; F2 = np.arange(n).reshape(-1, 4); gn_ = [str(x) for x in G['names']]; bn = [str(x) for x in Z['bone_names']]; at = dict(P=V[F.ravel()], N=N[F.ravel()], uvm=fl, wet=wet[F.ravel()]); arms = []
    for s in 'LR': at['w'+s] = G['bodice_W'][:, [gn_.index(x+'.'+s) for x in ('arm', 'fore', 'hand')]].sum(1)[F.ravel()]; h_, t_l = Z['bone_head'][bn.index('arm.'+s)].astype('f8'), Z['bone_tail'][bn.index('arm.'+s)].astype('f8'); d_ = nrm(t_l-h_); e_ = nrm(np.cross(d_, [0, 1., 0])); arms.append((s, t_(h_), t_(d_), t_(e_), t_(np.cross(d_, e_))))
    zw = float(G['waist'][2])
    def fn(a):
        P, N, u, v = a['P'], a['N'], a['uvm'][:, 0], a['uvm'][:, 1]; dn_ = (1-P[:, 2]/top).clamp(0, 1); col, ro, h, hi = aged(u, v, P, N, dn_*.55, a['wet']*.85, worn=.15); fx = (P[:, 0]-bx).abs(); fr = (P[:, 1] > 0).float(); pl = torch.exp(-((fx-.0125)/.0012)**2)*fr; st = torch.exp(-((fx-.0150)/.0004)**2)*(torch.frac(P[:, 2]/.0034) > .35)*fr; h = h-.35*pl+.22*st; col = mix(col, C(.060, .055, .055), .55*pl); col = mix(col, C(.360, .335, .300), .55*st)
        def seam(d, on, m_along):                                                          # d: signed distance in metres; a pressed groove, two raised edges, a row of stitches
            nonlocal col, h
            g_ = torch.exp(-(d/.0011)**2)*on; e2 = (torch.exp(-((d-.0030)/.0016)**2)+torch.exp(-((d+.0030)/.0016)**2))*on; sk = torch.exp(-((d-.0046)/.00040)**2)*(torch.frac(m_along/.0032+100) > .36)*on; h = h-.55*g_+.30*e2+.26*sk; col = mix(col, C(.050, .046, .046), .62*g_); col = mix(col, C(.300, .270, .235), .50*sk)
        for s_, hd_, dr_, e1_, e2_ in arms:                                                # sleeves are set in and gathered at the shoulder
            w_ = a['w'+s_]; q_ = P-hd_; along = q_@dr_; an = torch.atan2(q_@e2_, q_@e1_); seam((w_-.42)*.055, ss(.10, .30, w_)*ss(.80, .60, w_), an*.085)
            ga = torch.exp(-((along-.015).clamp(min=0)/.050)**2)*ss(.42, .56, w_)*ss(1.32, 1.40, P[:, 2]); pl_ = torch.sin(an*46+1.6*fbm(P, 14, 2, seed=91)); h = h+.75*pl_*ga; col = col*(1+.20*pl_*ga)[:, None]
        xs_ = .046+.040*ss(zw, zw+.27, P[:, 2])+.012*ss(zw+.02, zw-.04, P[:, 2]); seam(fx-xs_, fr*ss(zw+.33, zw+.27, P[:, 2]), P[:, 2])
        drip = ss(.030, .006, fx+.004*fbm(P*torch.tensor([1., 1., .15], device=dev), 120, 3, seed=9))*fr*ss(.36*top/1.94+.95, 1.30*top/1.94, P[:, 2])*ss(-.2, .8, fbm(P*torch.tensor([1., 1., .12], device=dev), 160, 3, seed=8)); col = mix(col, C(.045, .035, .036), .75*drip); ro = ro-.18*drip; return dict(col=col, rough=ro.clamp(.14, .98), hgt=h)
    bake('gown', F2, uv, pages, HT, 4*T, at, fn, hr=(-1., 1.2))
def sheet(name, res, reach, seed, holes=1., span=None):
    """skirts and ruffles: already flat strips in metres"""
    G = np.load(os.path.join(W_, 'gown.npz')); V, F, uv, dim = G[name+'_V'].astype('f8'), G[name+'_F'], G[name+'_uv'].astype('f8'), G[name+'_dim']; wid, full, nr, nc = float(dim[0]), float(dim[1]), int(dim[2]), int(dim[3]); N = vnormals(V, F); top = 1.94; u4 = uv[F].copy(); seam = (u4[:, :, 0].max(1)-u4[:, :, 0].min(1)) > wid*.5; c = u4[seam][:, :, 0]; u4[seam, :, 0] = np.where(c < wid*.5, c+wid, c); H, W = res; n = len(F)*4
    vmin = np.full(nc, 0.); hem = (uv[:, 1]-uv.reshape(nr, nc, 2)[-1, :, 1][np.tile(np.arange(nc), nr)]); uvp = np.stack([u4[:, :, 0]/wid*.9999, u4[:, :, 1]/full*.9999], -1).clip(0, .99999); at = dict(P=V[F.ravel()], N=N[F.ravel()], uvm=u4.reshape(-1, 2), hem=hem[F.ravel()])
    def fn(a): P, u, v = a['P'], a['uvm'][:, 0], a['uvm'][:, 1]; col, ro, h, hi = aged(u, v, P, a['N'], (1-P[:, 2]/top).clamp(0, 1), 0., seed=seed); al, k = tears(u, v, a['hem'], P, reach, seed, holes); fr = ss(.9, .0, k); col = mix(col, C(.330, .295, .245), .55*fr); return dict(col=col, alpha=al, rough=(ro+.12*fr).clamp(.16, .98), hgt=h)
    bake(name, np.arange(n).reshape(-1, 4), uvp, {(0, 0): (0, 0, W, H)}, H, W, at, fn, hr=(-1., 1.2))
def skirt(): sheet('skirt', (2304, 8192), .085, 1)
def over(): sheet('overskirt', (1536, 8192), .105, 2, 1.3)
def ruffle():
    for k, n in enumerate(('ruffle1', 'ruffle2', 'ruffle3')): sheet(n, (384, 8192), .050, 4+k, 1.2)
def strip():
    """eight different torn strips side by side"""
    H, W = 2048, 2048; p = plane(H, W, 1., 1.); u, v = p[:, 0], p[:, 1]; k = torch.floor(u*8); x = torch.frac(u*8)*2-1; q = torch.stack([u*.32, v*.5, k*.37], 1); P = torch.stack([u*.32+k, k*.6, v*.5+.35], 1)
    def fn(): N = torch.zeros(len(u), 3, device=dev); N[:, 1] = 1; col, ro, h, hi = aged(u*.32, v*.5, P, N, .55+.35*(1-v), 0., seed=9); w = .80-.42*(1-v)**1.5+.16*fbm(torch.stack([u*0+k*9.1+torch.sign(x)*3, v, k], 1), 6, 4, seed=3)+.07*fbm(torch.stack([torch.sign(x)*5, v, k*4], 1), 60, 3, seed=4); e = (w-x.abs()-.45*ss(.10, .0, v+.05*fbm(q, 60, 3, seed=6)))/.10; wp = torch.sin(u*8*48)*.5+.5; al = ss(-.1, .15, e-.5*wp*ss(1., 0., e)); hl = worley(q*70, 5); al = al*ss(.0, .05, hl[0]-(.05+.35*RT[hl[2], 0]**4)); return dict(col=mix(col, C(.33, .295, .245), .5*ss(1., 0., e)), alpha=al, rough=ro, hgt=h)
    flat('strip', H, W, fn, (-1., 1.2))

JOBS = dict(head=head, hands=hands, eye=eye, nail=nail, lace=lace, gown=gown_pages, skirt=skirt, over=over, ruffle=ruffle, strip=strip, man_head=man_head, man_hands=man_hands)
if __name__ == '__main__':
    todo = sys.argv[1:] or list(JOBS); say('device', dev, 'jobs', todo)
    for j in todo: JOBS[j](); torch.cuda.empty_cache() if dev == 'cuda' else None
    say('PAINT DONE')
