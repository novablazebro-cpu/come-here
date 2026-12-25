"""Pictures of a sculpted head or hand from all sides, in soft even light, as the basis for photo-real skin. Runs on Colab in Blender 3.6.
b36/blender -b --python film/skin_views.py -- man_head|man_hand_R|man_hand_L|ghost_head SIZE SAMPLES [view,view]
-> skin/<what>/<view>_{rgb.png, alb.exr, dep.exr, nor.exr}  and cams.npz"""
import bpy, os, sys, math, json
import numpy as np
from mathutils import Vector, Matrix
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D); sys.path[:0] = [D, R]
import house as HS, ghost as GH
A = sys.argv[sys.argv.index('--')+1:]; W, S, N = A[0], int(A[1]), int(A[2]); only = A[3].split(',') if len(A) > 3 else None; OUT = os.path.join(R, 'skin', W); os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; mc = sc.collection
man = W.startswith('man'); Z = np.load(os.path.join(R, 'man_work' if man else 'ghost_work', 'body.npz')); P = Z['posed3'].copy() if man else Z[[k for k in ('posed3', 'V3') if k in Z.files][0]].copy()
if W == 'man_head': lz = np.load(os.path.join(D, 'lids_small.npz')); P[lz['i']] += lz['d']                                                        # eyes shut: the whole lid is seen
if 'head' in W:
    pages, base = GH.HEAD, ('man_head' if man else 'head'); E = np.load(os.path.join(D, 'eyes_small.npz')) if man else None
    if man: fw, up, c0 = Vector(E['fw'][0]), Vector(E['up'][0]), Vector(E['c'].mean(0))
    else:
        w_ = Z['W3'][:, [str(n) for n in Z['names']].index('head')] > .97; a_, b_ = Z['V3'][w_].astype('f8'), P[w_].astype('f8'); u_, _, v_ = np.linalg.svd((a_-a_.mean(0)).T @ (b_-b_.mean(0))); Q = v_.T @ np.diag([1, 1, np.sign(np.linalg.det(v_.T @ u_.T))]) @ u_.T; fw, up = Vector(Q @ np.array([0, -1., 0])), Vector(Q @ np.array([0, 0, 1.])); c0 = Vector(Z['eyes'].mean(0).tolist())           # her head is turned and tilted: measure it
    up = (up-fw*up.dot(fw)).normalized(); sd = up.cross(fw); VW = dict(front=(0, 0), left=(42, 0), right=(-42, 0), sideL=(86, 0), sideR=(-86, 0), below=(0, -38), above=(0, 42)); width, dist = .30, 1.3; eye = c0.copy(); c0 = c0-fw*.035-up*.022
    VW.update(d_eyes=(0, 0, .135, eye), d_eyeL=(38, 0, .125, eye+sd*.030), d_eyeR=(-38, 0, .125, eye-sd*.030), d_mouth=(0, -8, .125, eye-up*.070+fw*.01), d_jawL=(48, -10, .135, eye-up*.070+sd*.035-fw*.03), d_jawR=(-48, -10, .135, eye-up*.070-sd*.035-fw*.03), d_brow=(0, 22, .150, eye+up*.040), d_nose=(0, 0, .110, eye-up*.035+fw*.01))
else:
    pages, base = GH.HAND, 'man_hands'; s = W[-1]
uv, F = Z['uv3'], Z['F3']; uh, ok, pg = GH.pages(uv, pages, 1, 2)
if 'head' in W:
    mo = (pg[:, 0] == 1) & np.isin(pg[:, 1], (0, 2)); k = ok | mo; uh[mo] = .5; v, f, ids = GH.sub(P, F, k); mats = [GH.painted('Skin', base, (-.9, .9), .42, .14, radius=(.0040, .0014, .0008)), GH.flesh()]; o = GH.mesh('It', v, f, mats, mc, uh[k], mo[k].astype('i4'))
else:
    k = ok; v, f, ids = GH.sub(P, F, k); side = v[f].mean(1)[:, 0]; J = np.load(os.path.join(R, 'up', 'hand_rig.npz')) if os.path.exists(os.path.join(R, 'up', 'hand_rig.npz')) else None; right = side < 0 if s == 'R' else side > 0; kk = np.nonzero(k)[0][right]; k = np.zeros(len(F), bool); k[kk] = True; v, f, ids = GH.sub(P, F, k)
    c0 = Vector(v.mean(0)); q = v-v.mean(0); ev = np.linalg.svd(q[::7], full_matrices=False)[2]; up = Vector(ev[0]); fw = Vector(ev[2]); sd = up.cross(fw); VW = {'a%03d' % a: (a, 0) for a in range(0, 360, 60)}; VW.update(tip=(0, 60), tipb=(180, 60)); width, dist = .25, 1.1; o = GH.mesh('It', v, f, GH.painted('Skin', base, (-.8, .8), .42, .12, radius=(.0040, .0014, .0008)), mc, uh[k], None)
white = bpy.data.materials.new('White'); white.use_nodes = True; wt = white.node_tree; wt.nodes.clear(); wd_ = wt.nodes.new('ShaderNodeBsdfDiffuse'); wd_.inputs[0].default_value = (.8, .8, .8, 1); wt.links.new(wd_.outputs[0], wt.nodes.new('ShaderNodeOutputMaterial').inputs[0])          # perfectly even: house.plain() has stains
for i in range(len(o.data.materials)): o.data.materials[i] = white
w = bpy.data.worlds.new('W'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .75
cam = bpy.data.objects.new('C', bpy.data.cameras.new('C')); mc.objects.link(cam); sc.camera = cam; cam.data.sensor_width = 36; cam.data.lens = 36*dist/width; key = bpy.data.objects.new('K', bpy.data.lights.new('K', 'AREA')); mc.objects.link(key); key.data.size = 1.2; key.data.energy = 9
r = sc.render; r.resolution_x = r.resolution_y = S; r.resolution_percentage = 100; r.engine = 'CYCLES'; c = sc.cycles; c.samples = N; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; sc.view_settings.view_transform = 'Standard'; r.film_transparent = False
try:
    p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = 'OPTIX'; p.get_devices(); [setattr(d, 'use', d.type == 'OPTIX') for d in p.devices]; c.device = 'GPU'
except Exception as e: print('cpu', e)
vl = sc.view_layers[0]; vl.use_pass_z = vl.use_pass_normal = vl.use_pass_uv = True; sc.use_nodes = True; nt = sc.node_tree; nt.nodes.clear(); rl = nt.nodes.new('CompositorNodeRLayers'); fo = nt.nodes.new('CompositorNodeOutputFile'); fo.base_path = OUT; fo.file_slots.clear(); co = nt.nodes.new('CompositorNodeComposite'); nt.links.new(rl.outputs['Image'], co.inputs[0])
fo.format.file_format = 'OPEN_EXR'; fo.format.color_depth = '32'
for n, s_ in (('uvc', 'UV'), ('dep', 'Depth'), ('nor', 'Normal'), ('sha', 'Image')): fo.file_slots.new(n); nt.links.new(rl.outputs[s_], fo.inputs[n])
cams = {}; wid = {}
for n, vw in VW.items():
    yaw, pit = vw[:2]; wd = vw[2] if len(vw) > 2 else width; ctr = vw[3] if len(vw) > 3 else c0; cam.data.lens = 36*dist/wd; q = Matrix.Rotation(math.radians(yaw), 3, up) @ (Matrix.Rotation(math.radians(-pit), 3, sd) @ fw); u = Matrix.Rotation(math.radians(yaw), 3, up) @ (Matrix.Rotation(math.radians(-pit), 3, sd) @ up); s2 = u.cross(q); M = Matrix((s2, u, q)).transposed().to_4x4(); M.translation = ctr+q*dist; cam.matrix_world = M; key.matrix_world = Matrix.Translation(ctr+q*1.5+u*.9+s2*.5) @ (-(q*1.5+u*.9+s2*.5)).to_track_quat('-Z', 'Y').to_matrix().to_4x4(); cams[n] = np.array(M); wid[n] = wd
    if only and n not in only: continue
    for sl in fo.file_slots: sl.path = n+'_'+sl.path.split('_')[-1]
    r.filepath = os.path.join(OUT, n+'_rgb.png'); bpy.ops.render.render(write_still=True)
    for sl in fo.file_slots:
        for g in os.listdir(OUT):
            if g.startswith(sl.path) and g[len(sl.path):len(sl.path)+4].isdigit(): os.replace(os.path.join(OUT, g), os.path.join(OUT, sl.path+'.exr'))
np.savez(os.path.join(OUT, 'cams.npz'), size=S, dist=dist, names=np.array(list(cams)), mats=np.array([cams[n] for n in cams]), widths=np.array([wid[n] for n in cams])); np.savez(os.path.join(OUT, 'pts.npz'), P=P.astype('f4')); print('VIEWS', W, list(cams), 'points', len(v))
