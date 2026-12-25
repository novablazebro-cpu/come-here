"""Photo-real skin: a picture model paints the sculpted head from all sides (it is led by the real depth and normals of the sculpture),
the light is taken out again and the result is laid onto the texture pages. Runs on Colab.
python film/skin_ai.py man_head [views,comma] [--fresh]    needs skin/<what>/ from skin_views.py
-> skin/<what>/ai_<view>.png (to look at) and skin/<what>/tex.npz (colour pages so far)"""
import os, sys, time, math
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'; os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, cv2, torch
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D); sys.path[:0] = [D, R]; WHAT = sys.argv[1]; O = os.path.join(R, 'skin', WHAT); FROM = [a[7:] for a in sys.argv if a.startswith('--from=')]; M = '/content/models'; dev = 'cuda'; T0 = time.time(); MAN = WHAT.startswith('man')
import paint
say = lambda *a: print('%4.0fs' % (time.time()-T0), *a, flush=True); lin = lambda c: np.where(c <= .04045, c/12.92, ((np.maximum(c, 0)+.055)/1.055)**2.4); srgb = lambda c: np.where(c <= .0031308, c*12.92, 1.055*np.maximum(c, 1e-9)**(1/2.4)-.055)
exr = lambda n: cv2.imread(os.path.join(O, n+'.exr'), cv2.IMREAD_UNCHANGED).astype('f4')
PG = 4096; PAGES = {(0, 0): (0, 0, PG, PG), (0, 2): (PG, 0, PG, PG)} if 'head' in WHAT else {(2, 0): (0, 0, PG, PG), (2, 2): (PG, 0, PG, PG)}; H, W = PG, 2*PG


def texels():
    """where on the body every texture point lies: index list, posed position and normal, measuring position"""
    f = os.path.join(O, 'texels.npz')
    if os.path.exists(f): z = np.load(f); return z['i'], z['P'], z['N'], z['R']
    Z = np.load(os.path.join(R, 'man_work' if MAN else 'ghost_work', 'body.npz')); F, uv = Z['F3'], Z['uv3']; P = np.load(os.path.join(O, 'pts.npz'))['P'].astype('f8'); off = np.array([0, 0, .006]); Rm = Z['V3']/float(Z['scale'])-off; N = paint.vnormals(P, F); idx, Pt = paint.raster(F, uv, PAGES, H, W); i = np.nonzero(idx.ravel() >= 0)[0]; out = []
    Q = torch.as_tensor(Pt, device=dev); Ft = torch.as_tensor(F.astype('i8'), device=dev); A = [torch.as_tensor(a.astype('f4'), device=dev) for a in (P, N, Rm)]
    for s in range(0, len(i), 2000000):
        j = i[s:s+2000000]; k = torch.as_tensor(idx.ravel()[j].astype('i8'), device=dev); p = torch.as_tensor(np.stack([j % W+.5, j//W+.5], 1).astype('f4'), device=dev); q = Q[k]
        def bary(a, b, c): v0, v1, v2 = b-a, c-a, p-a; dn = v0[:, 0]*v1[:, 1]-v1[:, 0]*v0[:, 1]; dn = torch.where(dn.abs() < 1e-9, torch.full_like(dn, 1e-9), dn); v = (v2[:, 0]*v1[:, 1]-v1[:, 0]*v2[:, 1])/dn; w = (v0[:, 0]*v2[:, 1]-v2[:, 0]*v0[:, 1])/dn; return 1-v-w, v, w
        a1, b1, c1 = bary(q[:, 0], q[:, 1], q[:, 2]); a2, b2, c2 = bary(q[:, 0], q[:, 2], q[:, 3]); m = torch.minimum(torch.minimum(a1, b1), c1) >= torch.minimum(torch.minimum(a2, b2), c2); z = torch.zeros_like(a1); w = torch.stack([torch.where(m, a1, a2), torch.where(m, b1, z), torch.where(m, c1, b2), torch.where(m, z, c2)], 1).clamp(-.2, 1.2); w = w/w.sum(1, keepdim=True)
        out.append([(a[Ft[k]]*w[:, :, None]).sum(1).cpu().numpy() for a in A])
    P, N, Rm = [np.concatenate([o[q] for o in out]) for q in range(3)]; np.savez(f, i=i, P=P, N=N.astype('f2'), R=Rm); say('texture points', len(i)); return i, P, N, Rm


def base(R_, N_=None):
    if 'head' not in WHAT: return base_paint(R_, N_, 'man_hands' if MAN else 'hands')
    if not MAN: t = cv2.imread(os.path.join(R, 'textures', 'ghost', 'head_color_v0.jpg'))[..., ::-1]; t = cv2.resize(t, (W, H), interpolation=cv2.INTER_AREA) if t.shape[:2] != (H, W) else t; return lin(t.reshape(-1, 3)[texels()[0]].astype('f4')/255).astype('f4')                   # her painted wounds and veins stay where they are
    return base_head(R_)
def base_paint(R_, N_, job):
    """the older hand-made painting without its blotches: nails, knuckles, veins and wounds stay where they are"""
    got = {}; b0, f0 = paint.bake, paint.fbm; paint.bake = lambda name, F, uv, pages, H, W, attrs, fn, **k: got.setdefault(name, (fn, attrs)); quiet = float(os.environ.get('QUIET', 0 if MAN else .5)); paint.fbm = lambda p, scale, oc=4, gain=.5, seed=0: f0(p, scale, oc, gain, seed)*quiet if quiet else torch.zeros(len(p), device=p.device)
    try:
        paint.JOBS[job](); fn, at = got[{'man_hands': 'man_hands', 'hands': 'hands', 'head': 'head'}[job]]; from scipy.spatial import cKDTree; out = np.empty((len(R_), 3), 'f4'); kd = cKDTree(at['R']); say('base painting', job, list(at))
        for s in range(0, len(R_), 600000):
            r = R_[s:s+600000]; j = kd.query(r, workers=2)[1]; a = {k: torch.as_tensor(v[j].astype('f4'), device=dev) for k, v in at.items()}; a['R'] = torch.as_tensor(r, device=dev); a['quad'] = torch.zeros(len(r), dtype=torch.long, device=dev); out[s:s+600000] = lin(fn(a)['col'].clamp(0, 1).cpu().numpy())
    finally: paint.bake, paint.fbm = b0, f0
    return out
def base_head(R_):
    """plain, believable skin tones as a starting point: no pores, no noise, soft borders (linear colour)"""
    out = np.empty((len(R_), 3), 'f4'); C = lambda *c: torch.tensor(c, device=dev); ss = lambda a, b, x: (lambda t: t*t*(3-2*t))(((x-a)/(b-a)).clamp(0, 1)); mix = lambda a, b, m: a+(b-a)*m.clamp(0, 1)[:, None]
    for s in range(0, len(R_), 4000000):
        q = torch.as_tensor(R_[s:s+4000000], device=dev); x, y, z = q[:, 0], q[:, 1], q[:, 2]-(.040 if MAN else 0); ax = x.abs(); g = lambda c, w: torch.exp(-.5*(((ax-c[0])/w[0])**2+((y-c[1])/w[1])**2+((z-c[2])/w[2])**2)); lo = paint.fbm(q, 22, 3, seed=1)
        col = C(.740, .575, .485).expand(len(q), 3)*(1+.02*lo[:, None]); col = mix(col, C(.720, .455, .390), .45*(g((.045, -.115, 1.502), (.020, .03, .016))+g((0, -.160, 1.502), (.014, .02, .012))+ss(.066, .076, ax)))
        col = mix(col, C(.610, .470, .410), .38*ss(1.500, 1.466, z+.10*(ax-.03).clamp(0, 1))*ss(1.360, 1.420, z)*ss(.03, -.03, y)); bz = 1.5555+.0050*torch.sin(((ax-.012)/.040).clamp(0, 1)*math.pi)-.004*ss(.040, .052, ax); col = mix(col, C(.240, .180, .150), .80*torch.exp(-((z-bz)/.0042)**2)*ss(.006, .016, ax)*ss(.060, .046, ax)*ss(-.030, -.070, y))
        t = (ax/.0255).clamp(0, 1); mz = 1.4600; col = mix(col, C(.640, .400, .365), .60*ss(.0015, -.0015, z-(mz+.0078*(1-t**2)**.8))*ss(-.0015, .0015, z-(mz-.0100*(1-t**2.4)**.7))*ss(-.118, -.124, y)*ss(1., .94, ax/.0255))
        sc = ss(1.575, 1.600, z+.45*(y+.10).clamp(0, 1)-.35*(ax-.05).clamp(0, 1))*ss(-.115, -.095, y); sc = torch.maximum(sc, ss(1.49, 1.515, z)*ss(-.045, -.030, y)*ss(.080, .074, ax*(y < .01))); col = mix(col, C(.300, .235, .200), .80*sc); out[s:s+4000000] = lin(col.clamp(0, 1).cpu().numpy())
    return out


class Views:
    def __init__(s):
        c = np.load(os.path.join(O, 'cams.npz')); s.names = [str(n) for n in c['names']]; s.S = int(c['size']); s.dist = float(c['dist']); s.M = dict(zip(s.names, c['mats'])); s.w = dict(zip(s.names, c['widths']))
    def load(s, n):
        uv, d, no, sh = exr(n+'_uvc'), exr(n+'_dep'), exr(n+'_nor'), exr(n+'_sha'); d = d if d.ndim == 2 else d[..., 0]; no = no[..., ::-1]; on = (np.abs(no).sum(2) > .5) & (d < 50); uv = uv[..., ::-1][..., :2]; bad = np.zeros(on.shape, bool)
        for ax in (0, 1): a, b = np.abs(uv-np.roll(uv, 1, ax)).max(2), np.abs(uv-np.roll(uv, -1, ax)).max(2); bad |= np.minimum(a, b) > .004                                 # a pixel on a seam holds the average of two pages: useless
        return dict(bad=cv2.dilate((bad & on).astype('u1'), np.ones((3, 3))) > 0, uv=uv, d=np.where(on, d, 99.), n=no, sh=np.clip(sh[..., :3].mean(2)/.8, 0, None), on=on)
    def project(s, n, P):
        Mi = np.linalg.inv(s.M[n]); q = P @ Mi[:3, :3].T.astype('f4')+Mi[:3, 3].astype('f4'); z = -q[:, 2]; k = s.dist/s.w[n]; return (q[:, 0]/z*k+.5)*s.S, (.5-q[:, 1]/z*k)*s.S, z


def controls(V, n, v):
    """depth (near = white) and camera-space normals, the way the control model was taught"""
    on = v['on']; d = v['d']; lo, hi = np.percentile(d[on], [.5, 99.5]); dep = np.where(on, .15+.85*np.clip((hi-d)/(hi-lo), 0, 1), 0); dep = (np.repeat(dep[..., None], 3, 2)*255).astype(np.uint8)
    c = v['n'] @ V.M[n][:3, :3]; c = np.where(on[..., None], c, [0, 0, 1]); nm = np.stack([-c[..., 0], c[..., 1], c[..., 2]], -1); return dep, ((nm*.5+.5)*255).clip(0, 255).astype(np.uint8)


def pipe():
    from diffusers import StableDiffusionXLControlNetUnionInpaintPipeline as K, ControlNetUnionModel, AutoencoderKL, DPMSolverMultistepScheduler; from safetensors.torch import load_file; import json
    cd = M+'/controlnet-union-sdxl-1.0/'; cfg = json.load(open(cd+'config_promax.json')); cn = ControlNetUnionModel.from_config(cfg); cn.load_state_dict(load_file(cd+'diffusion_pytorch_model_promax.safetensors')); cn = cn.to(dev, torch.float16); vae = AutoencoderKL.from_config(json.load(open(M+'/sdxl-vae-fp16-fix/config.json'))); vae.load_state_dict(load_file(M+'/sdxl-vae-fp16-fix/diffusion_pytorch_model.safetensors')); vae = vae.to(dev, torch.float16); say('control and picture decoder loaded')
    p = K.from_single_file(M+'/RealVisXL_V5.0/RealVisXL_V5.0_fp16.safetensors', config=M+'/RealVisXL_V5.0', controlnet=cn, vae=vae, torch_dtype=torch.float16, local_files_only=True).to(dev); p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config, use_karras_sigmas=True, algorithm_type='sde-dpmsolver++'); p.set_progress_bar_config(disable=True); say('picture model loaded, %.1f GB' % (torch.cuda.memory_allocated()/1e9)); return p


NEG = 'old man, deep wrinkles, eye bags, open mouth, makeup, airbrushed, smooth plastic skin, doll, cgi, 3d render, painting, drawing, open eyes, glossy, oily shine, harsh shadow, dramatic light, text, watermark, blurry, long hair, jewelry, clothes, hoodie, wounds, scars, tattoo'
WHO = 'tired man in his late twenties, eyes closed, brown buzz cut, two days of beard stubble'
SKIN = 'natural skin, visible pores, small blemishes, uneven skin tone, fine lines, matte'
SHOT = 'flat even softbox light, light grey background, sharp focus, RAW photo, unretouched'                 # the model reads 77 word pieces at most
PROMPT = dict(front='frontal passport photo of a %s, %s, %s' % (WHO, SKIN, SHOT), left='three-quarter portrait photo of a %s, ear, %s, %s' % (WHO, SKIN, SHOT), sideL='side profile portrait photo of a %s, ear, %s, %s' % (WHO, SKIN, SHOT), below='portrait photo from below of a %s, throat, neck, %s, %s' % (WHO, SKIN, SHOT), above='photo from above of a %s, forehead, top of the head, %s, %s' % (WHO, SKIN, SHOT),
    d_eyes='extreme close-up photo of the closed eyes of a 25 year old man, bare eyelids without lashes, thin lid skin, tiny veins, eyebrows, %s, %s' % (SKIN, SHOT), d_mouth='extreme close-up photo of the closed mouth and chin of a 25 year old man, dry lips with fine lines, short beard stubble hairs, %s, %s' % (SKIN, SHOT), d_jaw='extreme close-up photo of the cheek and jaw of a 25 year old man, short beard stubble hairs, %s, %s' % (SKIN, SHOT), d_brow='extreme close-up photo of the forehead and eyebrows of a 25 year old man, faint lines, hairline, %s, %s' % (SKIN, SHOT), d_nose='extreme close-up photo of the nose and cheeks of a 25 year old man, pores, faint redness, %s, %s' % (SKIN, SHOT))
HAND = 'close-up photo of the hand of a 22 year old man, %s, relaxed curled fingers, soft clear skin, fine skin lines, short clean fingernails, natural skin texture, matte, '+SHOT
if MAN and 'hand' in WHAT: NEG = 'old, wrinkled, leathery, hairy arm, dark spots, red skin, bulging veins, bruise, extra fingers, deformed, rings, jewelry, nail polish, dirt, gloves, tattoo, airbrushed, smooth plastic skin, cgi, 3d render, painting, glossy, oily shine, harsh shadow, text, blurry, sleeve'; PROMPT.update({'a%03d' % a: HAND % ('%s' % t) for a, t in zip(range(0, 360, 60), ('back of the hand', 'side of the hand', 'palm', 'palm', 'side of the hand', 'back of the hand'))}); PROMPT.update(tip=HAND % 'fingertips', tipb=HAND % 'fingertips')
if not MAN:
    G1, G2 = 'dead drowned woman, horror film prosthetic makeup', 'grey pale waterlogged skin, dark veins, bruises, cracked peeling skin, dried blood, visible pores'; NEG = 'healthy skin, beauty makeup, lipstick, smooth skin, airbrushed, cgi, 3d render, painting, glossy, harsh shadow, text, blurry, hair, smile, teeth'
    PROMPT.update(front='frontal photo of the face of a %s, %s, %s' % (G1, G2, SHOT), left='three-quarter photo of the face of a %s, %s, %s' % (G1, G2, SHOT), sideL='side profile photo of the face of a %s, ear, %s, %s' % (G1, G2, SHOT), below='photo from below of the chin and throat of a %s, %s, %s' % (G1, G2, SHOT), above='photo from above of the forehead of a %s, %s, %s' % (G1, G2, SHOT)); PROMPT.update({k: 'extreme close-up photo of the %s of a %s, %s, %s' % (t, G1, G2, SHOT) for k, t in dict(d_eyes='sunken eye sockets', d_eyeL='sunken eye socket and cheekbone', d_eyeR='sunken eye socket and cheekbone', d_mouth='cracked dead lips and chin', d_jaw='cheek and jaw', d_jawL='cheek and jaw', d_jawR='cheek and jaw', d_brow='forehead', d_nose='nose and cheeks').items()})
PROMPT.update(right=PROMPT['left'], sideR=PROMPT['sideL']) if not MAN else PROMPT.update(right=PROMPT['left'], sideR=PROMPT['sideL'], d_eyeL=PROMPT['d_eyes'], d_eyeR=PROMPT['d_eyes'], d_jawL=PROMPT['d_jaw'], d_jawR=PROMPT['d_jaw'])


def fill(img, on, k=9):
    """spread colours a little over the island borders"""
    a, w = img*on[..., None], on.astype('f4')
    for _ in range(3): b, u = cv2.blur(a, (k, k)), cv2.blur(w, (k, k)); m = (w < .5) & (u > 1e-3); a[m] = b[m]/u[m][..., None]; w[m] = 1.
    return a
def soft(x, m, s):
    """blur that only looks at the points of the mask"""
    m = m.astype('f4'); w = np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-4); return cv2.GaussianBlur(x*m[..., None], (0, 0), s)/w[..., None] if x.ndim == 3 else cv2.GaussianBlur(x*m, (0, 0), s)/w
ssn = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))


def main():
    fresh = '--fresh' in sys.argv; want = sys.argv[2].split(','); V = Views(); i, P, N, Rm = texels(); f = os.path.join(O, 'tex.npz')
    if FROM and not os.path.exists(f): import shutil; shutil.copy(os.path.join(R, 'skin', FROM[0], 'tex.npz'), f)                 # the other hand is on the same pages
    if fresh or not os.path.exists(f): col = base(Rm, N); conf = np.zeros(len(i), 'f4')
    else: z = np.load(f); col, conf = z['col'].astype('f4'), z['conf'].astype('f4')
    say('state', 'fresh' if fresh else 'continued', len(i)); on_ = np.zeros(H*W, bool); on_[i] = True; on_ = on_.reshape(H, W); again = '--rebake' in sys.argv; new_ = [n for n in want if 'TRIES' in os.environ or not (again and os.path.exists(os.path.join(O, 'ai_%s.png' % n)))]; p = pipe() if new_ and '--look' not in sys.argv else None; S = V.S
    if 'TRIES' in os.environ: want = [(n, t) for t in os.environ['TRIES'].split(';') for n in want]
    for n in want:
        if isinstance(n, tuple): n, t = n; os.environ.update(zip(('ST', 'TILE', 'NOISE'), t.split())); os.environ['TRY'] = t.replace(' ', '_')
        v = V.load(n); det = n.startswith('d_'); mm = V.w[n]*1e3/S; pg = np.zeros((H*W, 4), 'f4'); pg[i, :3] = col; pg[i, 3] = conf; pg = fill(pg.reshape(H, W, 4), on_)
        if not det: pg = cv2.resize(pg, (W//2, H//2), interpolation=cv2.INTER_AREA)
        h, w = pg.shape[:2]; look = cv2.remap(pg, (v['uv'][..., 0]*w-.5).astype('f4'), ((1-v['uv'][..., 1])*h-.5).astype('f4'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); on = v['on']; gd = on & ~v['bad']; near = soft(look, gd, 1.6); look = np.where((on & v['bad'])[..., None], near, look); cv, now = look[..., 3], look[..., :3]; sh = np.clip(v['sh'], .03, None)
        init = np.where(on[..., None], srgb(np.clip(now*sh[..., None]*1.05, 0, 1)), .84); edge = np.minimum.reduce([np.arange(S)[None]+0*on, S-1-np.arange(S)[None]+0*on, np.arange(S)[:, None]+0*on, S-1-np.arange(S)[:, None]+0*on])
        if det: mk = np.ones((S, S), 'f4'); keep = ssn(10, 130, edge)
        else: mk = ((cv < .5) & on).astype('u1'); mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((5, 5))); mk = cv2.dilate(mk, np.ones((9, 9))).astype('f4'); mk = mk if conf.max() > 0 else np.ones((S, S), 'f4'); keep = cv2.GaussianBlur(mk, (0, 0), 3)
        nz = float(os.environ.get('NOISE', .045 if det or 'hand' in WHAT or not MAN else 0)); nr = np.random.default_rng(5); g1, g2 = (cv2.GaussianBlur(nr.standard_normal((S, S)).astype('f4'), (0, 0), q) for q in (.8, 1.7)); init = np.where(on[..., None], init+nz*(np.ones((S, S), 'f4') if det else cv2.GaussianBlur(mk, (0, 0), 4))[..., None]*(g1/g1.std()*.7+g2/g2.std()*.6)[..., None]*np.array([1., .92, .88]), init) if nz else init          # grain gives the model something to turn into pores
        dep, nm = controls(V, n, v); from PIL import Image; I = lambda a: Image.fromarray(a); im = (init*255+.5).clip(0, 255).astype(np.uint8)
        if '--look' in sys.argv: cv2.imwrite(os.path.join(O, 'look_%s.jpg' % n), np.hstack([im, dep, nm])[..., ::-1]); continue
        ctl, mode, sc = ([I(dep), I(nm), I(im)], [1, 4, 6], [.35, .30, float(os.environ.get('TILE', .30))]) if det or not MAN else ([I(dep), I(nm)], [1, 4], [.55, .50]); st = float(os.environ.get('ST', .50 if not MAN else .55 if det else .56 if 'hand' in WHAT else (.92 if n == 'front' else .84)))
        if n in new_ or 'TRY' in os.environ: out = p(prompt=PROMPT[n], negative_prompt=(('eyelashes, mascara, ' if 'eye' in n else '')+('hairy skin, stubble on nose, hair on cheeks, large freckles, ' if n in ('d_eyeL', 'd_eyeR', 'd_nose', 'd_brow', 'd_eyes') and MAN else '')+NEG), image=I(im), mask_image=I((mk*255).astype(np.uint8)), control_image=ctl, control_mode=mode, controlnet_conditioning_scale=sc, strength=st, num_inference_steps=34, guidance_scale=4.5, generator=torch.Generator(dev).manual_seed(int(os.environ.get('SEED', 7))), height=S, width=S).images[0]; ai = np.asarray(out).astype('f4')/255
        else: ai = cv2.imread(os.path.join(O, 'ai_%s.png' % n))[..., ::-1].astype('f4')/255
        if 'TRY' in os.environ: cv2.imwrite(os.path.join(O, 'try_%s_%s.png' % (n, os.environ['TRY'])), (ai[..., ::-1]*255).astype(np.uint8)); continue
        cv2.imwrite(os.path.join(O, 'ai_%s.png' % n), (ai[..., ::-1]*255).astype(np.uint8)); ok = on & (v['sh'] > .10); A = np.log(np.clip(lin(ai), .004, 1)/(sh*1.05)[..., None]); B = np.log(np.clip(now, .004, 1)); sg = (7. if det else 16.)/mm; diff = soft(A, ok, sg)-soft(B, ok, sg); A = np.exp(A-diff*(.92 if det else .62)).clip(.004, .95)       # light and overall tint of the picture are taken out, its fine structure stays
        x, y, z = V.project(n, P); c = V.M[n][:3, 3]-P; c /= np.linalg.norm(c, axis=1, keepdims=True); cs = (c*N).sum(1); q = np.nonzero((x > 2) & (y > 2) & (x < S-3) & (y < S-3) & (cs > .12))[0]; pad = -len(q) % 8192; mx, my = np.pad(x[q]-.5, (0, pad)).reshape(-1, 8192).astype('f4'), np.pad(y[q]-.5, (0, pad)).reshape(-1, 8192).astype('f4'); get = lambda a, k=cv2.INTER_LINEAR: cv2.remap(a.astype('f4'), mx, my, k).reshape(-1, *a.shape[2:])[:len(q)]
        ok2 = cv2.erode(ok.astype('u1'), np.ones((3, 3))).astype('f4'); d = get(np.where(on, v['d'], 0), cv2.INTER_NEAREST); vis = (np.abs(d-z[q]) < .0025+.002/np.maximum(cs[q], .2))*get(ok2); a = vis*get(keep)*ssn(*((.40, .70) if det else (.16, .40)), cs[q]); say(n, 'seen %.1f M points, painted %.1f M, depth error of seen points %.2f mm' % (len(q)/1e6, (a > .5).sum()/1e6, np.median(np.abs(d-z[q])[vis > .5])*1e3)); s = get(A); col[q] = col[q]*(1-a[:, None])+s*a[:, None]; conf[q] = np.maximum(conf[q], a*ssn(.30, .78, cs[q]))
    if '--look' not in sys.argv and 'TRY' not in os.environ:
        np.savez(f, col=col.astype('f2'), conf=conf.astype('f2')); pg = np.zeros((H*W, 3), 'f4'); pg[i] = col; cv2.imwrite(os.path.join(O, 'pages.jpg'), (srgb(cv2.resize(pg.reshape(H, W, 3), (2048, 1024), interpolation=cv2.INTER_AREA)).clip(0, 1)*255)[..., ::-1].astype(np.uint8)); say('SAVED, covered %.0f %%' % ((conf > .3).mean()*100))
if __name__ == '__main__': main()
