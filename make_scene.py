"""Puts house, man, phone and ghost together, lights them, and animates four shots (15 s, 30 fps).
blender -b --python make_scene.py -> HorrorHouse.blend   (LITE=1: half-size ghost textures packed inside, for the laptop)"""
import bpy, bmesh, os, sys, math, random
from mathutils import Vector, Matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import house as HS, human as H, ghost as GH
import numpy as np
LITE = bool(os.environ.get('LITE')); GH.TX = os.path.join(HS.D, 'textures', 'ghost_lite') if LITE else GH.TX; GH.LITE = LITE
D = HS.D; rnd = random.Random(3)
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.name = 'HorrorHouse'
FPS = 30; S2, S3, S4, END = 121, 231, 351, 450; MSG = 84; ST = END+10             # ST: still pictures of the ghost start here, one per frame
sc.render.fps = FPS; sc.frame_start, sc.frame_end = 1, END
def C(n): c = bpy.data.collections.new(n); sc.collection.children.link(c); return c
cH, cM, cG, cL = C('House'), C('Man'), C('Ghost'), C('Lights and cameras')
MAT = HS.build(cH)

def append(f, col, skip=()):
    with bpy.data.libraries.load(os.path.join(D, f)) as (a, b): b.objects = [o for o in a.objects if o not in skip]
    for o in b.objects: col.objects.link(o)
    return {o.name: o for o in b.objects}
def fkeys(idb, path, ks, index=-1, interp='BEZIER'):
    """ks: [(frame, value)]"""
    for f, v in ks:
        if index >= 0: a = getattr(idb, path); a[index] = v; idb.keyframe_insert(path, index=index, frame=f)
        else: setattr(idb, path, v); idb.keyframe_insert(path, frame=f)
    for fc in idb.id_data.animation_data.action.fcurves if hasattr(idb, 'id_data') else []:
        if fc.data_path.endswith(path):
            for k in fc.keyframe_points: k.interpolation = interp

# ---------------------------------------------------------------- the man
MX, MY = -.56, .30; man = append('man.blend', cM, ('PhoneProxy',)); rig = man['Rig']; floor = rig.get('floor', -.028)
root = bpy.data.objects.new('Man_Root', None); cM.objects.link(root); rig.parent = root; root.location = (MX, MY, -floor)
def scale_uv(o, s):
    for l in o.data.uv_layers[0].data: l.uv = l.uv*s
def cloth(name, base, tint, val, s, sat=.2, nrm=.7):
    m = HS.pbr(name, base, tint, sat, val, (.65, 1), nrm, .12, spec=.15); return m
mh = cloth('HoodieCotton', 'cotton_jersey', (.42, .44, .48), .30, 0); mj = cloth('Denim', 'denim_fabric', (.55, .62, .80), .42, 0, .7, 1.)
for n, m, s in (('Hoodie', mh, 12), ('Hood', mh, 7), ('Jeans', mj, 9)): o = man[n]; scale_uv(o, s); o.data.materials.clear(); o.data.materials.append(m); o.data.uv_layers[0].name = 'UVMap'
sk = HS.N('Skin'); f = sk.noise(180, 5); g = sk.noise(14, 4); sk.put(sk.b.inputs['Base Color'], sk.mix(sk.ramp(g, .35, .7), (.46, .27, .19, 1), (.40, .20, .145, 1))); sk.b.inputs['Subsurface'].default_value = .06; sk.b.inputs['Subsurface Radius'].default_value = (.9, .3, .15); sk.b.inputs['Subsurface Color'].default_value = (.55, .18, .10, 1)
sk.put(sk.b.inputs['Roughness'], sk.ramp(f, .3, .7, .42, .62)); sk.put(sk.b.inputs['Normal'], sk('ShaderNodeBump', {'Strength': .5, 'Distance': .0009, 'Height': f}).outputs[0]); man['Body'].data.materials.clear(); man['Body'].data.materials.append(sk.m); sk.m.diffuse_color = (.62, .45, .37, 1)
MZ = np.load(os.path.join(D, 'man_work', 'body.npz')); mn = [str(n) for n in MZ['names']]; HD = []
SKM = dict(face=GH.painted('ManFace', 'man_head', (-.9, .9), .42, .14, radius=(.0040, .0014, .0008), view=(.66, .48, .40)), hands=GH.painted('ManHands', 'man_hands', (-.8, .8), .42, .12, radius=(.0040, .0014, .0008), view=(.66, .48, .40)), fore=GH.painted('ManForearm', 'man_forearm', (-.8, .8), .42, .12, radius=(.0040, .0014, .0008), view=(.66, .48, .40)))
for nm, P, mt in (('ManHead', GH.HEAD, 'face'), ('ManHands', GH.HAND, 'hands'), ('ManForearms', GH.FORE, 'fore')):
    uh, ok, pg = GH.pages(MZ['uv3'], P, 1, 2); mo = (pg[:, 0] == 1) & np.isin(pg[:, 1], (0, 2)) if mt == 'face' else ok & False; k = ok | mo; uh[mo] = .5; v, f, ids = GH.sub(MZ['posed3'], MZ['F3'], k); o = GH.mesh(nm, v, f, [SKM[mt], GH.flesh()] if mt == 'face' else SKM[mt], cM, uh[k], mo[k].astype('i4')); GH.bind(o, MZ['W3'][ids][:, :len(mn)], mn, rig); o.hide_viewport = True; HD.append(nm)
bd = man['Body'].data; uv_ = np.empty(len(bd.loops)*2, 'f4'); bd.uv_layers[0].data.foreach_get('uv', uv_); assert all(p.loop_total == 4 for p in bd.polygons); uv_ = uv_.reshape(-1, 4, 2); nu, mi = np.full_like(uv_, .5), np.zeros(len(uv_), 'i4')
for i, (mt, P) in enumerate((('face', GH.HEAD), ('hands', GH.HAND), ('fore', GH.FORE))): uh, ok, pg = GH.pages(uv_, P, 1, 2); nu[ok] = uh[ok]; mi[ok] = i+1; bd.materials.append(SKM[mt])
bd.uv_layers[0].data.foreach_set('uv', nu.ravel()); bd.polygons.foreach_set('material_index', mi); bd.update(); print('man viewport skin: faces per material', np.bincount(mi, minlength=4))        # same painted skin on the light version
if LITE: [bpy.data.objects.remove(bpy.data.objects[n]) for n in HD]; HD = []
man['Body'].hide_render = not LITE; HD.append('Body')
shoe, sole = HS.plain('Shoe', (.018, .018, .02), .5, 0, .0008, 90), HS.plain('Sole', (.10, .10, .095), .8)
for k in 'LR': man['Shoe.'+k].data.materials.append(shoe); man['Sole.'+k].data.materials.append(sole)

# ---------------------------------------------------------------- the phone
def rounded(w, h, r, z, n=10): return [(sx*(w/2-r)+r*math.cos(a), sy*(h/2-r)+r*math.sin(a), z) for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)) for a in [math.radians(a0+90*i/n) for i in range(n+1)]]
def slab(name, w, h, t, r, mat, bev):
    a, b = rounded(w, h, r, -t/2), rounded(w, h, r, t/2); n = len(a); F = [tuple(range(n-1, -1, -1)), tuple(range(n, 2*n))]+[(i, (i+1) % n, n+(i+1) % n, n+i) for i in range(n)]
    return HS.mesh(name, a+b, F, mat, cM, True, 0, bev)
frame = HS.plain('PhoneFrame', (.035, .036, .04), .32, .9, 0, 40); phone = slab('Phone', .0715, .1480, .0078, .0098, frame, .0016); phone.data.use_auto_smooth = True
sw, sh = .0672, .1396; pts = rounded(sw, sh, .0078, .00398); scr = N_ = HS.mesh('PhoneScreen', pts, [tuple(range(len(pts)))], None, cM, False, 0); uv = scr.data.uv_layers.new(name='UVMap')
for l in scr.data.loops: v = scr.data.vertices[l.vertex_index].co; uv.data[l.index].uv = (v.x/sw+.5, v.y/sh+.5)
s = HS.N('PhoneScreen'); u = s('ShaderNodeUVMap', uv_map='UVMap').outputs[0]; a, b = (s('ShaderNodeTexImage', {0: u}, image=bpy.data.images.load(os.path.join(D, 'textures', f))).outputs[0] for f in ('ui_idle.png', 'ui_msg.png'))
mx = s('ShaderNodeMixRGB', {0: 0., 1: a, 2: b}); mx.name = 'ShowMessage'; pw = s('ShaderNodeValue'); pw.name = 'ScreenPower'; s.b.inputs['Base Color'].default_value = (.002, .002, .002, 1); s.b.inputs['Roughness'].default_value = .08; s.put(s.b.inputs['Emission'], mx.outputs[0]); s.put(s.b.inputs['Emission Strength'], pw.outputs[0]); scr.data.materials.append(s.m)
cam_b = slab('PhoneCamera', .026, .030, .0016, .006, frame, .0006); cam_b.location = (.0185, .052, -.0046)
for i in range(2): l = HS.lathe('Lens', [(.0055, 0), (.0055, .0008), (.0045, .001), (0, .0009)], HS.plain('LensGlass', (.004, .004, .008), .05), cM, 20); l.location = (.0185, .045+.014*i, -.0053); l.rotation_euler.x = math.pi; l.parent = phone
btn = HS.box('PhoneButton', (.0355, .018, -.0012), (.0364, .032, .0012), frame, cM, 1, .0004)
for o in (scr, cam_b, btn): o.parent = phone
for o in (l for l in cM.objects if l.name.startswith('Lens')): o.parent = phone
hand = bpy.data.objects.new('PhoneInHand', None); cM.objects.link(hand); hand.empty_display_size = .05; hand.parent = rig; hand.parent_type = 'BONE'; hand.parent_bone = 'hand.R'; bpy.context.view_layer.update()
GRIP = H.PHONE_U*.031+H.PHONE_X*.003                                    # slid up in the hand so the fingers do not cover the message
hand.matrix_world = rig.matrix_world @ Matrix.Translation(H.PHONE_C+GRIP) @ Matrix((H.PHONE_X, H.PHONE_U, H.PHONE_N)).transposed().to_4x4(); phone.parent = hand
def light(name, ty, loc, tgt, power, col, size=.1, sy=None, parent=None):
    l = bpy.data.lights.new(name, ty); l.energy = power; l.color = col; o = bpy.data.objects.new(name, l); cL.objects.link(o)
    if ty == 'AREA': l.size = size; l.shape = 'RECTANGLE' if sy else 'SQUARE'; l.size_y = sy or size
    elif ty != 'SUN': l.shadow_soft_size = size
    o.location = loc
    if tgt is not None: o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = (Vector(tgt)-Vector(loc)).to_track_quat('-Z', 'Y')
    if parent: o.parent = parent
    l.use_shadow = True; o.visible_camera = False; return o
scr.visible_shadow = True; pl = light('PhoneGlow', 'AREA', (0, 0, .006), None, 0, (.66, .80, 1.), sw, sh, phone); pl.rotation_euler = (math.pi, 0, 0)     # shines out of the screen

# ---------------------------------------------------------------- the ghost
g = GH.make(cG); gr, gk, fl, look = g['root'], g['rig'], g['flutter'], g['look']; GX = -.56; look.parent = None

# ---------------------------------------------------------------- lights
BLUE = (.42, .60, 1.); w = bpy.data.worlds.new('Night'); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (.10, .16, .32, 1); bg.inputs[1].default_value = .035
sky = HS.N('NightSky'); sky.t.nodes.remove(sky.b); z = sky('ShaderNodeSeparateXYZ', {0: sky('ShaderNodeNewGeometry').outputs['Position']}).outputs[2]; cl = sky.ramp(sky.noise(.55, 7), .35, .7, .35, 1.)
sky.put(sky.out.inputs[0], sky('ShaderNodeEmission', {0: sky.mix(sky.ramp(z, 0, 5), (.03, .05, .09, 1), (.16, .24, .42, 1)), 1: sky.mth('MULTIPLY', cl, 1.9)}).outputs[0]); HS.box('Sky', (-7, -16.1, -2), (6, -16, 8), sky.m, cH, 1, 0)
moon = light('Moon', 'SPOT', (.35, -15.4, 5.6), (-.72, -8.4, .3), 5200, BLUE, .16); moon.data.spot_size = math.radians(34); moon.data.spot_blend = .3
win = light('WindowGlow', 'AREA', (-.55, -10.9, 1.9), (-.55, 0, 1.0), 9, BLUE, 1.1, 1.8); side = light('SideRoom', 'AREA', (-3.9, -3.3, 2.3), (-1.7, -3.4, .5), 46, BLUE, .7); up = light('Upstairs', 'AREA', (1.1, -6.6, 5.6), (1.1, -4.6, 1.5), 20, BLUE, .9)
front = light('GhostFill', 'AREA', (-.10, -4.9, 2.95), (GX, -7.6, 1.15), 11, (.62, .76, 1.), 1.0); front.data.spread = math.radians(110); front.visible_volume_scatter = False
fill = light('BehindFill', 'AREA', (-.2, 3.0, 3.0), (-.5, -1.5, .9), 13., (.45, .58, .95), 1.6)
fm = HS.N('Flame'); fm.t.nodes.remove(fm.b); fe = fm('ShaderNodeEmission', {0: (1, .50, .16, 1), 1: 26.}); fm.put(fm.out.inputs[0], fe.outputs[0]); cz = max((o.matrix_world @ Vector(b)).z for o in cH.objects if o.type == 'MESH' and o.parent and (o.parent.name.startswith('Candle') or (o.parent.parent and o.parent.parent.name.startswith('Candle'))) for b in o.bound_box) if False else 1.175
bpy.context.view_layer.update(); top = 0
for o in cH.objects:
    p = o
    while p.parent: p = p.parent
    if p.name.startswith('Candle') and o.type == 'MESH': top = max(top, max((o.matrix_world @ Vector(b)).z for b in o.bound_box))
flame = HS.lathe('Flame', [(.0, -.004), (.0045, .002), (.0055, .010), (.004, .022), (.0015, .034), (0, .040)], fm.m, cH, 12); flame.location = (1.34, -1.28, top+.002); cand = light('CandleLight', 'POINT', (1.34, -1.28, top+.05), None, 5., (1., .50, .20), .012)
# haze that catches the moonlight
hz = HS.N('Haze'); hz.t.nodes.remove(hz.b); hd = .024; hz.put(hz.out.inputs[1], hz('ShaderNodeVolumeScatter', {0: (.86, .92, 1, 1), 'Density': hd, 'Anisotropy': .45}).outputs[0]); hb = HS.box('Haze', (-1.69, -10.88, .001), (1.69, 3.19, 3.39), hz.m, cH, 1, 0); hb.display_type = 'WIRE'
# dust motes
import numpy as np
r_ = np.random.default_rng(2); V, F = [], []
for i in range(900):
    p = np.array([r_.uniform(-1.5, 1.5), r_.uniform(-9.5, 1.6), r_.uniform(.2, 3.1)]); q = r_.uniform(.0006, .0016); b = len(V); V += [tuple(p+q*np.array(v)) for v in ((1, 0, -.6), (-.5, .87, -.6), (-.5, -.87, -.6), (0, 0, 1))]; F += [(b, b+1, b+3), (b+1, b+2, b+3), (b+2, b, b+3), (b, b+2, b+1)]
du = HS.mesh('DustMotes', V, F, HS.plain('Mote', (.7, .7, .7), 1.), cH, uv=0); fkeys(du, 'location', [(1, (0, 0, 0)), (END, (.10, .25, -.12))], interp='LINEAR')

# ---------------------------------------------------------------- story: phone wakes, message, he looks up, the figure, then it is close
def step(sock, ks):
    for f, v in ks: sock.default_value = v; sock.keyframe_insert('default_value', frame=f)
    ad = sock.id_data.animation_data
    for fc in ad.action.fcurves:
        for k in fc.keyframe_points: k.interpolation = 'CONSTANT' if len(ks) < 5 else 'LINEAR'
step(mx.inputs[0], [(1, 0.), (MSG, 1.)]); on = [(1, .22), (MSG-1, .22), (MSG, .62), (S4, .62), (S4+40, .6)]; step(pw.outputs[0], on)
fkeys(pl.data, 'energy', [(f, v*.17) for f, v in [(1, .8), (MSG-1, .8), (MSG, 3.2), (S2-1, 3.2), (S2, .10), (S2+80, .10), (S3, 2.), (S4-1, 2.), (S4, 3.), (END, 3.)]], interp='LINEAR')
for i in range(8): fkeys(phone, 'location', [(MSG+i, (.0011*(-1)**i*(i < 7), 0, 0))], interp='LINEAR')                                  # buzz
fkeys(root, 'rotation_euler', [(1, (0, 0, math.radians(64))), (S2-1, (0, 0, math.radians(64))), (S2, (0, 0, 0))], interp='LINEAR')         # side-on in the wide shot, so the phone and his face show
torch = light('PhoneTorch', 'SPOT', (-.66, .02, 1.38), (-.505, -1.9, 1.66), 0, (1., .955, .90), .010); torch.data.spot_size = math.radians(54); torch.data.spot_blend = 1.
F1, F2 = S4+11, S4+52                                                                # the light fails twice, and each time she is nearer
fkeys(torch.data, 'energy', [(1, 0), (S4-1, 0), (S4, 62), (S4+3, 45), (S4+5, 64), (F1-2, 62), (F1, .8), (F1+4, .4), (F1+6, 36), (F1+8, 6), (F1+10, 44), (F2-5, 42), (F2-3, 10), (F2-2, 38), (F2, .5), (F2+5, .4), (F2+6, 23), (F2+8, 25), (END-15, 24), (END-9, 13), (END-7, 2), (END-6, 9), (END-4, 0), (END, 0), (ST-1, 0), (ST, 25), (ST+1, 120), (ST+2, 17), (ST+3, 22)], interp='LINEAR')
tq = lambda p, t: (Vector(t)-Vector(p)).to_track_quat('-Z', 'Y'); hp_, ht_ = torch.location.copy(), torch.rotation_quaternion.copy(); sp = [((-.86, -1.30, 1.50), (-.50, -2.33, 1.74)), ((-.95, -1.55, 1.55), (-.60, -4.1, 1.05)), ((-1.20, -1.75, 1.35), (-.72, -2.42, 1.0)), ((-.62, -1.30, 1.24), (-.50, -2.30, 1.72))]
fkeys(torch, 'location', [(1, hp_), (END, hp_)]+[(ST+i, a_) for i, (a_, b_) in enumerate(sp)], interp='CONSTANT'); AIM = [(S4, (-.51, -2.03, 1.62)), (F1+3, (-.49, -1.46, 1.66)), (F2+3, (-.455, -.68, 1.66)), (END-15, (-.455, -.66, 1.66)), (END-8, (-.44, -.42, 1.67)), (END, (-.44, -.38, 1.67))]; fkeys(torch, 'rotation_quaternion', [(1, ht_)]+[(f_, tq(hp_, p_)) for f_, p_ in AIM]+[(ST+i, tq(a_, b_)) for i, (a_, b_) in enumerate(sp)], interp='CONSTANT')
for fc in torch.animation_data.action.fcurves:
    for k in fc.keyframe_points:
        if fc.data_path == 'rotation_quaternion' and int(k.co[0]) in (END-15, END-8): k.interpolation = 'LINEAR'
# slow breathing, a lifted head, a shaking hand
pb = rig.pose.bones
for n in ('chest', 'neck', 'head', 'fore.R', 'hand.R', 'spine'): pb[n].rotation_mode = 'XYZ'
ax = lambda n: 1 if pb[n].bone.matrix_local.to_3x3().col[0].x > 0 else -1
def rot(n, ks, i=0):
    for f, d in ks: pb[n].rotation_euler[i] = math.radians(d)*(ax(n) if i == 0 else 1); pb[n].keyframe_insert('rotation_euler', index=i, frame=f)
rot('chest', [(f, .9*math.sin(f/FPS*2*math.pi/(3.4 if f < S3 else 1.9))) for f in range(1, END+1, 8)])
rot('neck', [(1, 0), (S2+72, 0), (S2+100, -7), (END, -8)]); rot('head', [(1, 0), (S2+70, 0), (S2+98, -13), (S3+60, -14), (END, -15)])
rot('hand.R', [(f, rnd.gauss(0, .25 if f < S2+80 else .8)) for f in range(1, END+1, 4)]); rot('fore.R', [(1, 0), (S3, 0), (S3+30, 5), (END, 6)])
# the figure: seven metres away, then two, then one and a half, then at arm's length
far0, far, n1, n2, n3 = (GX, -8.9, 0), (GX, -7.6, 0), (-.53, -2.30, 0), (-.51, -1.78, 0), (-.47, -1.10, 0)
fkeys(gr, 'location', [(1, (GX, -40, 0)), (S2+74, far0), (S3-1, far0), (S3, far), (S4-1, far), (S4, n1), (F1+2, n1), (F1+3, n2), (F2+2, n2), (F2+3, n3), (END-15, n3), (END-8, (-.455, -.90, 0)), (END, (-.455, -.86, 0)), (ST, (-.52, -2.6, 0)), (ST+1, (-.60, -4.2, 0)), (ST+2, (-.52, -2.6, 0)), (ST+3, (-.52, -2.6, 0))], interp='CONSTANT')
for fc in gr.animation_data.action.fcurves:
    for k in fc.keyframe_points:
        if fc.data_path == 'location' and int(k.co[0]) in (END-15, END-8): k.interpolation = 'LINEAR'
rim = light('HairRim', 'AREA', (.72, -.95, 2.42), (0, .12, 1.74), 0, BLUE, .35, None, gr); rim.data.spread = math.radians(62); rim.visible_volume_scatter = False; fkeys(rim.data, 'energy', [(1, 0), (S4-1, 0), (S4, 5), (F1-2, 5), (F1, 1.8), (F1+5, 1.8), (F1+6, 5), (F2-2, 5), (F2, 1.8), (F2+5, 1.8), (F2+6, 4.5), (END-9, 4.5), (END-6, 1.2), (END-3, 0), (ST-1, 0), (ST, 7), (ST+8, 7)], interp='LINEAR')
lean = lambda x, y, z=0: tuple(math.radians(v) for v in (x, y, z))
fkeys(gr, 'rotation_euler', [(1, lean(0, 0)), (S3, lean(0, 1.2)), (S4-1, lean(0, 2.2)), (S4, lean(-1, 1.5)), (F1+2, lean(-1.2, 1.5)), (F1+3, lean(-2.5, -1.5)), (F2+2, lean(-3.5, -2)), (F2+3, lean(-6, 1)), (END, lean(-9, 2.5)), (ST, lean(-1, 0)), (ST+1, lean(0, 0, -6)), (ST+2, lean(0, 0)), (ST+3, lean(-2, 0))], interp='LINEAR')
fkeys(fl, 'location', [(1, (0, 0, 0)), (END, (.5, 1.1, 4.2))], interp='LINEAR'); dr = bpy.data.materials['GhostMist'].node_tree.nodes['Drift'].inputs[1]
for f, v in ((1, (0, 0, 0)), (END, (.4, .3, -2.4))): dr.default_value = v; dr.keyframe_insert('default_value', frame=f)
gb = gk.pose.bones
for n in gb: n.rotation_mode = 'XYZ'
def grot(n, i, ks, interp='BEZIER'):
    for f, d in ks: gb[n].rotation_euler[i] = math.radians(d); gb[n].keyframe_insert('rotation_euler', index=i, frame=f)
    for c_ in gk.animation_data.action.fcurves:
        if c_.data_path == 'pose.bones["%s"].rotation_euler' % n and c_.array_index == i:
            for k in c_.keyframe_points: k.interpolation = interp
# head: local X nods (minus = chin down), Z tilts to a shoulder, Y turns. Slow, then a jerk, like a broken neck
grot('head', 2, [(1, 6), (S3+22, 7), (S3+25, 1), (S3+27, 4), (S3+52, 3), (S3+56, -8), (S3+58, -6), (S3+78, -9), (S3+82, -21), (S4-1, -22), (S4, 9), (F1+2, 10), (F1+3, 12), (F1+16, 13), (F1+19, 2), (F1+21, 5), (F1+34, 3), (F1+37, -9), (F2+2, -10), (F2+3, -4), (F2+22, -7), (F2+25, -15), (END, -17), (ST, 7), (ST+1, -7), (ST+2, 6), (ST+3, -8)], 'LINEAR')
grot('head', 0, [(1, -6), (S3+40, -7), (S4-1, -3), (S4, -16), (F1+2, -15), (F1+3, -13), (F1+20, -12), (F1+30, -3), (F2+2, -2), (F2+3, -1), (END-14, 5), (END, 7), (ST, -2), (ST+1, -4), (ST+2, -4), (ST+3, 4)], 'LINEAR')
grot('neck', 2, [(1, 2), (S4-1, -4), (S4, 4), (F1+3, 4), (F2+2, -4), (F2+3, -2), (END, -6), (ST, 2), (ST+1, -2), (ST+3, -3)], 'LINEAR')
gr_ = random.Random(11); grot('chest', 0, [(f, .9*math.sin(f/FPS*2*math.pi/2.7)+gr_.gauss(0, .18)) for f in range(S2+70, END+1, 5)]+[(ST, 0), (ST+3, 0)], 'LINEAR')
for k in 'LR':                                                                          # fingers never quite still
    for q in ('index', 'middle', 'ring', 'pinky', 'thumb'):
        for j in (1, 2): grot('%s%d.%s' % (q, j, k), 0, [(f, gr_.gauss(0, 3.2)) for f in range(S2+70, END+1, 9)]+[(ST, 0), (ST+3, 0)])
# her right hand comes up towards him at the end
rh = gk.data.bones['hand.R'].head_local.copy(); reach = bpy.data.objects.new('Ghost_Reach', None); cG.objects.link(reach); reach.empty_display_size = .05; reach.parent = gr; ik = gb['fore.R'].constraints.new('IK'); ik.target = reach; ik.chain_count = 2
up_ = Vector((rh.x*.86, .50, 1.645)); fkeys(reach, 'location', [(1, rh), (F1+3, rh), (F2+2, rh+Vector((0, .05, .05))), (F2+3, rh.lerp(up_, .62)), (F2+20, rh.lerp(up_, .80)), (END-12, up_), (END, up_+Vector((0, .05, .03))), (ST, rh), (ST+3, rh)], interp='LINEAR')
fkeys(look, 'location', [(1, (MX, MY, 1.62)), (S4-1, (MX, MY, 1.62)), (S4, (-.42, .10, 1.60)), (END, (-.43, .06, 1.62)), (ST, (-.30, -.95, 1.66)), (ST+1, (-.20, -.6, 1.5)), (ST+2, (-.30, -.95, 1.66)), (ST+3, (-.42, -.95, 1.62))], interp='CONSTANT')
GH.open_mouth([(1, .03), (F2+10, .03), (F2+18, .22), (F2+24, .26), (END-13, 1.), (END, 1.), (ST, .06), (ST+2, .06), (ST+3, 1.)])
# candle dies, moonlight stutters, black, and it is here
fk = [(f, 5.*(1+.22*math.sin(f*.9)+.12*rnd.gauss(0, 1))) for f in range(1, S3+36, 3)]+[(S3+38, 7), (S3+41, 1.5), (S3+44, 0), (S4-1, 0)]+[(f, 2.3*(1+.30*math.sin(f*1.7)+.16*rnd.gauss(0, 1))) for f in range(S4, END-8, 2)]+[(END-6, 0), (ST-1, 0), (ST, 2.6), (ST+8, 2.6)]; fkeys(cand.data, 'energy', fk, interp='LINEAR')
for f, s_ in ((1, 1), (S3+38, 1.2), (S3+42, .35), (S3+44, 0), (S4-1, 0), (S4, .75), (END-9, .8), (END-6, 0), (ST-1, 0), (ST, .8)): flame.scale = (s_, s_, max(s_, .001)); flame.keyframe_insert('scale', frame=f)
for l, e in ((moon, 5200), (win, 9), (side, 46), (up, 20), (fill, 13.), (front, 11.)):
    fkeys(l.data, 'energy', [(1, e), (S3+86, e), (S3+88, e*.15), (S3+91, e*.9), (S3+93, e*.1), (S3+97, e*.8), (S3+100, .0), (S4-1, .0), (S4, e*.45), (END-9, e*.45), (END-6, 0), (ST-1, 0), (ST, e*.7), (ST+8, e*.7)], interp='LINEAR')
fkeys(pl.data, 'energy', [(S3+99, 2.*.17), (S3+101, .02), (S4-2, .02), (S4, 3*.17), (END-9, 3*.17), (END-6, 0)], interp='LINEAR')

# ---------------------------------------------------------------- cameras
PW = Vector((MX, MY, -floor))+H.PHONE_C+GRIP
def cam(name, lens, f, ks, fst, rolls=None):
    """ks: (frame, position, target, focus distance)"""
    c = bpy.data.cameras.new(name); o = bpy.data.objects.new(name, c); cL.objects.link(o); c.lens = lens; c.clip_start = .02; c.clip_end = 60; c.dof.use_dof = True; c.dof.aperture_fstop = f; o.rotation_mode = 'QUATERNION'; q0 = None
    for fr, p, t, fd in ks:
        q = (Vector(t)-Vector(p)).to_track_quat('-Z', 'Y') @ Matrix.Rotation(math.radians((rolls or {}).get(fr, 0)), 3, 'Z').to_quaternion(); q0 = q if q0 is None or q.dot(q0) >= 0 else -q; o.location = p; o.rotation_quaternion = q0; c.dof.focus_distance = fd
        o.keyframe_insert('location', frame=fr); o.keyframe_insert('rotation_quaternion', frame=fr); c.dof.keyframe_insert('focus_distance', frame=fr)
    m = sc.timeline_markers.new(name, frame=fst); m.camera = o; return o
A = cam('1_Wide', 27, 3.2, [(1, (.10, 2.95, 1.50), (-.30, -3.5, 1.22), 2.8), (120, (.02, 2.45, 1.50), (-.32, -3.5, 1.22), 2.3)], 1)
ROLL = 24; eye = Vector((-.33, .15, 1.60)); d0 = (eye-PW).length; B = cam('2_Message', 46, 2.8, [(S2, eye+Vector((.03, .05, .03)), PW+Vector((.012, 0, .012)), d0+.06), (S2+66, eye, PW+Vector((.012, 0, .016)), d0), (S2+88, eye+Vector((-.02, .02, .06)), (-.50, -8.9, 1.10), 5.5), (S3-1, eye+Vector((-.02, .0, .07)), (-.52, -8.9, 1.25), 9.0)], S2, {S2: ROLL, S2+66: ROLL})
Cc = cam('3_Figure', 36, 2.8, [(S3, (.09, 1.55, 1.64), (-.50, -7.6, 1.22), 8.95), (S4-1, (.02, 1.12, 1.64), (-.54, -7.6, 1.26), 8.5)], S3)
du.keyframe_insert('hide_render', frame=1); du.hide_render = True; du.keyframe_insert('hide_render', frame=S4); du.hide_render = False
hk = light('HandLight', 'AREA', tuple(PW+Vector((.45, .10, .55))), tuple(PW), 0, (.62, .76, 1.), .35); fkeys(hk.data, 'energy', [(1, 0), (S2-1, 0), (S2, .55), (S2+80, .55), (S3-1, .3), (S3, 0), (END, 0)], interp='CONSTANT')
EY = lambda p, z, y: (p[0]+.01, p[1]+y, z)                                              # where her face is when the root stands at p
Dd = cam('4_Close', 27, 3.2, [(S4, (-.42, .10, 1.58), EY(n1, 1.66, .27), 2.12), (F1+2, (-.42, .11, 1.58), EY(n1, 1.66, .27), 2.12), (F1+3, (-.42, .11, 1.585), EY(n2, 1.72, .32), 1.57), (F2+2, (-.43, .13, 1.60), EY(n2, 1.73, .34), 1.57), (F2+3, (-.43, .14, 1.60), EY(n3, 1.735, .44), .80), (END-14, (-.44, .17, 1.62), EY(n3, 1.735, .48), .78), (END-7, (-.44, .21, 1.63), EY(n3, 1.74, .66), .66), (END, (-.44, .22, 1.63), EY(n3, 1.74, .70), .64)], S4)
for fc in Dd.animation_data.action.fcurves:                                              # held by a frightened man
    if fc.data_path == 'rotation_quaternion': m = fc.modifiers.new('NOISE'); m.scale = 11; m.strength = .005; m.phase = 37*fc.array_index; m.depth = 1
for o_ in (Dd, Dd.data):
    for fc in o_.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            if int(k.co[0]) in (F1+2, F2+2): k.interpolation = 'CONSTANT'
still = lambda n, i, lens, f, p, t: cam(n, lens, f, [(ST+i, p, t, (Vector(t)-Vector(p)).length)], ST+i)
still('6_Portrait', 0, 85, 4.0, (-.33, -.92, 1.70), (-.515, -2.33, 1.765)); still('7_Full_Figure', 1, 42, 4.0, (-.10, -.95, 1.02), (-.60, -4.1, .97)); still('8_Hand', 2, 85, 4.5, (-.95, -1.30, 1.22), (-.74, -2.42, 1.015)); still('9_Scream', 3, 75, 4.0, (-.40, -.95, 1.66), (-.515, -2.30, 1.735))
sc.camera = A
# the man must not block the last shot, which is seen through his own eyes
for o in cM.objects:
    if o.type == 'MESH' and o.name.split('.')[0] in ('Hood', 'Hoodie', 'Body_EyeL', 'Body_EyeR', 'Jeans', 'Shoe', 'Sole', 'Phone', 'PhoneScreen', 'PhoneCamera', 'PhoneButton', 'Lens', *HD): o.hide_render = False; o.keyframe_insert('hide_render', frame=1); o.keyframe_insert('hide_render', frame=S4-1); o.hide_render = True; o.keyframe_insert('hide_render', frame=S4); [(setattr(o, 'hide_viewport', v_), o.keyframe_insert('hide_viewport', frame=f_)) for f_, v_ in ((1, False), (S4-1, False), (S4, True)) if o.name not in ('ManHead', 'ManHands', 'ManForearms')]
bpy.data.objects['Chandelier'].rotation_euler.x = .02
for f in range(1, END+1, 20): e = bpy.data.objects['Chandelier']; e.rotation_euler[0] = .03+.022*math.sin(f/FPS*2.1); e.keyframe_insert('rotation_euler', index=0, frame=f)

# ---------------------------------------------------------------- render settings
r = sc.render; r.resolution_x, r.resolution_y = 1920, 816; sc.view_settings.view_transform = 'Filmic'; sc.view_settings.look = 'Medium High Contrast'; sc.view_settings.exposure = 1.25
c = sc.cycles; c.samples = 128; c.use_adaptive_sampling = True; c.adaptive_threshold = .03; c.use_denoising = True; c.max_bounces = 6; c.diffuse_bounces = 3; c.glossy_bounces = 3; c.volume_bounces = 0; c.transparent_max_bounces = 32; c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 4; c.volume_step_rate = 4; c.volume_max_steps = 96
r.engine = 'BLENDER_EEVEE'; e = sc.eevee; e.taa_render_samples = 24; e.use_gtao = True; e.gtao_distance = .4; e.use_soft_shadows = True; e.use_volumetric_lights = True; e.use_volumetric_shadows = True; e.volumetric_tile_size = '8'; e.volumetric_samples = 48; e.volumetric_end = 16; e.use_ssr = True; e.shadow_cascade_size = '1024';e.use_bloom = True; e.bloom_intensity = .04
for im in bpy.data.images:
    if im.source == 'FILE' and im.filepath: im.filepath = bpy.path.abspath(im.filepath, library=im.library)
for m in bpy.data.materials:                                                             # plain viewport colours close to the rendered ones
    if not m.use_nodes: continue
    b_ = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None); tx = [n for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image]
    if b_ and not b_.inputs['Base Color'].is_linked and tuple(m.diffuse_color[:3]) == (.8, .8, .8): m.diffuse_color = (*[max(0, x)**.4545 for x in b_.inputs['Base Color'].default_value[:3]], 1)
    cl_ = [n for n in tx if n.image.colorspace_settings.name != 'Non-Color']
    if cl_ and (m.node_tree.nodes.active is None or m.node_tree.nodes.active.type != 'TEX_IMAGE'): m.node_tree.nodes.active = cl_[0]
for o in cG.objects:
    for m in o.modifiers:
        if m.type in ('SOLIDIFY', 'DISPLACE'): m.show_viewport = False                   # keeps the viewport quick; the render still uses them
sc.frame_set(S4+30); out = os.path.join(D, 'HorrorHouse.blend' if LITE else 'HorrorHouse_full.blend')
if LITE: bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=out, compress=LITE); print('SCENE saved', os.path.basename(out), '%.0f MB' % (os.path.getsize(out)/1e6), 'objects', len(sc.objects), 'phone at', tuple(round(v, 2) for v in PW), 'candle top %.2f' % top)
