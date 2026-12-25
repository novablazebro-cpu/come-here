"""Act 1, the bedroom, shots 01-05 (24 fps). blender -b --python act1.py -- [clay]  -> film/act1.blend"""
import bpy, os, sys, math, random
import numpy as np
from mathutils import Vector
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.dirname(D)]
import house as HS, cast as C, set_bedroom as SB, anim_bed as AB
from anim_man import Legs
CLAY = 'clay' in sys.argv; bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.name = 'Act1'; sc.render.fps = 24; rnd = random.Random(9)
def col(n): c = bpy.data.collections.new(n); sc.collection.children.link(c); return c
cR, cM, cL, cO = col('Bedroom'), col('Man'), col('Lights'), col('Outside'); S = dict(a=1, b=121, c=265, d=361, e=481, end=580); sc.frame_start, sc.frame_end = 1, S['end']
# ---- him, asleep
m = C.man(cM, cL); rig, root = m['rig'], m['root']; L = Legs(rig, cM); AB.sit_up(rig, L, 1, 84); AB.lie_down(root, SB.TOP+.01, .05)
for o in bpy.data.objects:                                                     # only the sleeping half of that move is used here: hold its first frame
    if o.animation_data and o.animation_data.action and o.users_collection and o.users_collection[0] is cM:
        for fc in list(o.animation_data.action.fcurves):
            v = fc.evaluate(1); o.animation_data.action.fcurves.remove(fc) if False else [setattr(p, 'co', (p.co[0], v)) for p in fc.keyframe_points]
sc.frame_set(1); bpy.context.view_layer.update(); pb = rig.pose.bones; r0 = pb['head'].rotation_euler.copy(); c0 = pb['chest'].rotation_euler.copy()
for n in ('chest', 'head'):
    for fc in list(rig.animation_data.action.fcurves):
        if fc.data_path == 'pose.bones["%s"].rotation_euler' % n: rig.animation_data.action.fcurves.remove(fc)
br = lambda f: .5-.5*math.cos(2*math.pi*(f/92-.12*math.sin(2*math.pi*f/92)))                                                 # slow sleeping breath, shorter in than out
for f in range(1, S['end']+1, 4):
    pb['chest'].rotation_euler = c0; pb['chest'].rotation_euler.x -= math.radians(1.6)*br(f); pb['chest'].keyframe_insert('rotation_euler', frame=f)
    pb['head'].rotation_euler = r0; pb['head'].rotation_euler.y += math.radians(-13+3.0*max(0, min(1, (f-300)/14))+5*max(0, min(1, (f-498)/12))); pb['head'].keyframe_insert('rotation_euler', frame=f)
C.lids(m, [(1, 1.), (300, 1.), (303, .93), (306, 1.), (503, 1.), (506, .90), (510, 1.), (S['end'], 1.)])
for o in bpy.data.objects:
    if o.name.startswith('Shoe'): o.scale = (.93, .93, .93)                                     # bare feet stand in under the duvet: only their bump shows
    if o.name.startswith('Sole'): o.hide_render = o.hide_viewport = True
C.mood(m, [(1, 0), (S['end'], 0)], [(1, .10), (S['end'], .10)]); M = SB.build(cR); __import__('real').paintwork(); sc.frame_set(1); bpy.context.view_layer.update(); d = SB.duvet([bpy.data.objects[n] for n in ('Hoodie', 'Jeans', 'Shoe.L', 'Shoe.R')], cR, M['duvet']); d.shape_key_add(name='Basis'); k = d.shape_key_add(name='Breath'); [(setattr(o, 'hide_render', True), setattr(o, 'hide_viewport', True)) for o in bpy.data.objects if o.name.startswith('Shoe')]
for i, v in enumerate(d.data.vertices): x, y, z = v.co; k.data[i].co.z = z+.013*math.exp(-((x/.26)**2+((y-.29)/.30)**2))*(z > SB.TOP+.05)
for f in range(1, S['end']+1, 4): k.value = br(f+2); k.keyframe_insert('value', frame=f)
# ---- phone on the nightstand, a glass of water
hand, phone = m['hand'], m['phone']; hand.parent = None; hand.location = (-1.10, .70, .5405); hand.rotation_mode = 'XYZ'; hand.rotation_euler = (0, 0, math.radians(-24)); MSG = S['d']+34
C.step(m['mix'], [(1, 0.), (MSG, 1.)]); C.step(m['power'], [(1, 0.), (MSG, .66), (S['end'], .66)]); C.curve(m['glow'].data, 'energy', [(1, 0), (MSG-1, 0), (MSG, .55), (S['e'], .55), (S['e']+70, .55), (S['e']+72, .0), (S['end'], 0)])
buz = [(MSG+o, (.0010*(-1)**o*(o % 18 < 9), .0005*(-1)**(o//2)*(o % 18 < 9), 0)) for o in range(0, 36)]; C.curve(phone, 'location', [(1, (0, 0, 0))]+buz+[(MSG+37, (0, 0, 0))]); C.curve(phone, 'rotation_euler', [(1, (0, 0, 0)), (MSG, (0, 0, 0)), (MSG+9, (0, 0, .018)), (MSG+18, (0, 0, .018)), (MSG+27, (0, 0, .034))])
g = HS.N('Glass2'); g.b.inputs['Transmission'].default_value = 1; g.b.inputs['Roughness'].default_value = .0; g.b.inputs['IOR'].default_value = 1.45; g.m.diffuse_color = (.6, .7, .75, 1); w = HS.N('Water'); w.b.inputs['Transmission'].default_value = 1; w.b.inputs['Roughness'].default_value = 0; w.b.inputs['IOR'].default_value = 1.33; w.m.diffuse_color = (.5, .65, .75, 1)
C.clear_shadow(g); C.clear_shadow(w); ri_ = lambda z: .0322+.0030*(z-.016)/.088; ro_ = lambda z: .0338+.0032*(z-.006)/.098                                  # a real tumbler: thick rounded foot, round lip, and water that touches the glass
OUT_ = [(0, .0004), (.012, .0002), (.024, .0001), (.0292, .0001), (.0310, .0005), (.0324, .0015), (.0333, .0033)]+[(ro_(z), z) for z in np.linspace(.006, .1035, 14)]+[(.0369, .1046), (.0365, .1053), (.0360, .1055), (.0355, .1052)]; IN_ = [(ri_(z), z) for z in np.linspace(.104, .016, 14)]+[(.0316, .0138), (.0304, .0121), (.0282, .0111), (.0240, .0106), (.012, .0103), (0, .0102)]
WT_ = [(0, .0101), (.012, .0102), (.0240, .0105), (.0283, .0110), (.03055, .0120), (.03175, .0137)]+[(ri_(z)+.00015, z) for z in np.linspace(.016, .0725, 10)]+[(ri_(.0725)-.0006, .0722), (ri_(.0725)-.0018, .0714), (ri_(.0725)-.0040, .0711), (.020, .0710), (0, .0710)]
gl = HS.lathe('Tumbler', OUT_+IN_, g.m, cR, 288); wt = HS.lathe('TumblerWater', WT_, w.m, cR, 288)
for o in (gl, wt): o.location = (-.985, .86, .535)
wv = w('ShaderNodeTexWave', {'Scale': 38.}, wave_type='RINGS', rings_direction='Z'); w.t.links.new(w('ShaderNodeTexCoord').outputs['Object'], wv.inputs[0]); bp = w('ShaderNodeBump', {'Strength': 0., 'Distance': .0006, 'Height': wv.outputs[1]}); w.put(w.b.inputs['Normal'], bp.outputs[0]); ks = [(1, 0.), (MSG-1, 0.)]+[(MSG+o, .8 if o % 18 < 9 else .25) for o in range(0, 36, 3)]+[(MSG+60, 0.)]; C.step(bp.inputs['Strength'], ks, 'LINEAR'); C.step(wv.inputs['Phase Offset'], [(MSG, 0.), (MSG+60, -70.)], 'LINEAR')
# ---- storm: sky, trees, rain, drops on the pane
X1 = 2.1; sky = HS.N('StormSky'); sky.t.nodes.remove(sky.b); NB = os.path.join(HS.TX, 'real', 'night_backdrop.jpg'); sky_c = sky.mix(sky.ramp(sky.noise(.16, 8), .40, .64), (.010, .015, .026, 1), (.035, .048, .075, 1))
if os.path.exists(NB):                                                              # a photographed night: 38 x 16 metres of it, seen from the window
    px = sky('ShaderNodeSeparateXYZ', {0: sky('ShaderNodeNewGeometry').outputs['Position']}); uv_ = sky('ShaderNodeCombineXYZ', {0: sky.ramp(px.outputs[1], 16., -22.), 1: sky.ramp(px.outputs[2], -5.5, 10.5)}).outputs[0]; im_ = sky('ShaderNodeTexImage', {0: uv_}, image=bpy.data.images.load(NB), extension='EXTEND').outputs[0]; g_ = sky('ShaderNodeRGBToBW', {0: im_}).outputs[0]; sky_c = sky.mix(.64, sky.mix(1, im_, (.36, .36, .40, 1), 'MULTIPLY'), sky.mix(1, sky('ShaderNodeCombineXYZ', {0: g_, 1: g_, 2: g_}).outputs[0], (.355, .385, .46, 1), 'MULTIPLY'))
em = sky('ShaderNodeEmission', {0: sky_c, 1: 1.}); sky.put(sky.out.inputs[0], em.outputs[0]); HS.box('Sky', (27, -34, -14), (27.2, 28, 30), sky.m, cO, 1, 0); bark = HS.plain('Bark', (.010, .010, .012), .9)
def tree(x, y, h, seed):
    r = random.Random(seed); V, E, Rr = [], [], []
    def grow(p, d, l, w, n, prev=None):
        if prev is None: V.append(p[:]); Rr.append(w); prev = len(V)-1
        for _ in range(4): d = (d+Vector((r.gauss(0, .13), r.gauss(0, .13), r.gauss(.02, .08)))).normalized(); p = p+d*l/4; V.append(p[:]); Rr.append(w*.93); E.append((prev, len(V)-1)); prev = len(V)-1; w *= .93
        if n:
            for _ in range(r.choice((2, 3))): a = Vector((r.gauss(0, 1), r.gauss(0, 1), r.gauss(.3, .5))); grow(p, (d+a*.62).normalized(), l*r.uniform(.62, .84), w*.62, n-1, prev)
    grow(Vector((0, 0, -1.6)), Vector((0, 0, 1)), h, .15, 6); me = bpy.data.meshes.new('Tree'); me.from_pydata(V, E, []); o = bpy.data.objects.new('Tree', me); cO.objects.link(o); o.location = (x, y, 0); me.materials.append(bark); k = o.modifiers.new('S', 'SKIN'); [setattr(q, 'radius', (Rr[i], Rr[i])) for i, q in enumerate(me.skin_vertices[0].data)]
    if h < 1: o.location.z = 1.05; o.scale = (.62, .62, .72)
    for f in range(1, S['end']+1, 7): o.rotation_euler = (.035*math.sin(f*.05+seed)+.02*math.sin(f*.17+seed*2), .02*math.sin(f*.07), 0); o.keyframe_insert('rotation_euler', frame=f)
tree(6.6, -3.3, 2.5, 3); tree(9.5, -4.6, 3.0, 5); tree(11.5, .6, 2.9, 8)
tw = tree(3.7, -1.55, .72, 14); r_ = np.random.default_rng(3); PER = 12; SP = .40; n = 11000; base = np.c_[r_.uniform(4.0, 11., n), r_.uniform(-4, 3, n), r_.uniform(0, PER*SP, n)]; V, F = [], []
for t in range(3):
    for x, y, z in base+[0, 0, (t-1)*PER*SP]: l = .46; w_ = .00055; b = len(V); V += [(x, y-w_, z), (x, y+w_, z), (x+.012, y+w_+.02, z+l), (x+.012, y-w_+.02, z+l)]; F.append((b, b+1, b+2, b+3))
rm = HS.N('Rain'); rm.t.nodes.remove(rm.b); re_ = rm('ShaderNodeEmission', {0: (.036, .042, .056, 1), 1: 1.}); rm.put(rm.out.inputs[0], rm('ShaderNodeMixShader', {0: .34, 1: rm('ShaderNodeBsdfTransparent').outputs[0], 2: re_.outputs[0]}).outputs[0]); rain = HS.mesh('Rain', V, F, rm.m, cO, False, 0)
for c0_ in range(0, S['end']//PER+1): f = 1+c0_*PER; rain.location.z = 0; rain.keyframe_insert('location', index=2, frame=f); rain.location.z = -SP*(PER-1); rain.keyframe_insert('location', index=2, frame=f+PER-1)
for fc in rain.animation_data.action.fcurves:
    for p in fc.keyframe_points: p.interpolation = 'LINEAR'
pn = HS.N('Pane'); pn.t.nodes.remove(pn.b); pn.put(pn.out.inputs[0], pn('ShaderNodeMixShader', {0: pn.mth('MULTIPLY', pn('ShaderNodeFresnel', {'IOR': 1.45}).outputs[0], .8), 1: pn('ShaderNodeBsdfTransparent', {0: (.93, .96, .97, 1)}).outputs[0], 2: pn('ShaderNodeBsdfGlossy', {'Roughness': .03}).outputs[0]}).outputs[0]); pn.m.diffuse_color = (.3, .4, .5, 1); pane = HS.mesh('Pane', [(X1+.072, -1.33, .82), (X1+.072, .13, .82), (X1+.072, .13, 2.13), (X1+.072, -1.33, 2.13)], [(0, 1, 2, 3)], pn.m, cO, False, 0)
# raindrops are real little lenses on the outside of the glass; a few run down
wd_ = HS.N('RainDrop'); wd_.b.inputs['Transmission'].default_value = 1; wd_.b.inputs['Roughness'].default_value = 0; wd_.b.inputs['IOR'].default_value = 1.33; wd_.b.inputs['Specular'].default_value = .5; C.clear_shadow(wd_); wd_.m.diffuse_color = (.6, .7, .8, 1); PX = X1+.0735; rd = np.random.default_rng(21); SEG, RNG = 12, 6
def drops(cy, cz, rr, squash, tail):
    """(n) lens shapes: irregular outline, heavier at the bottom, optional wet tail above"""
    n = len(rr); a = np.linspace(0, 2*np.pi, SEG, endpoint=False)[None, None]; q = np.linspace(0, .97, RNG)[None, :, None]; ph = rd.uniform(0, 6.28, (n, 1, 1)); ed = 1+.11*np.sin(2*a+ph)+.06*np.sin(3*a+ph*2.3); rho = np.cos(q*np.pi/2); y = np.cos(a)*ed*rho*rr[:, None, None]; z = np.sin(a)*ed*rho*rr[:, None, None]*squash[:, None, None]; up = np.clip(z/(rr*squash)[:, None, None], 0, 1); y = y*(1-.28*up*(squash[:, None, None] > 1.05)); z = z+tail[:, None, None]*up**3; y = y*(1-.72*np.clip(z/np.maximum(tail[:, None, None], 1e-6), 0, 1)*(tail[:, None, None] > 0)); x = .46*rr[:, None, None]*np.sin(q*np.pi/2)*(1-.6*np.clip(z/np.maximum(tail[:, None, None], 1e-6), 0, 1)*(tail[:, None, None] > 0))
    V = np.stack(np.broadcast_arrays(PX+x+0*y, cy[:, None, None]+y, cz[:, None, None]+z), -1).reshape(-1, 3); f = np.array([(r_*SEG+k, r_*SEG+(k+1) % SEG, (r_+1)*SEG+(k+1) % SEG, (r_+1)*SEG+k) for r_ in range(RNG-1) for k in range(SEG)]); return V, (f[None]+(np.arange(n)*SEG*RNG)[:, None, None]).reshape(-1, 4)
rr = np.concatenate([np.exp(rd.normal(np.log(.0034), .30, 520)), np.exp(rd.normal(np.log(.0011), .45, 9500))]).clip(.0004, .0062); cy, cz = rd.uniform(-1.32, .12, len(rr)), rd.uniform(.83, 2.12, len(rr)); cell = {}; ok = []
for i, (a_, b_, c_) in enumerate(zip(cy, cz, rr)):                                       # neighbours do not overlap: small ones give way to big ones
    k_ = (int(a_/.013), int(b_/.013)); near = [q for dy in (-1, 0, 1) for dz in (-1, 0, 1) for q in cell.get((k_[0]+dy, k_[1]+dz), ())]
    if all((a_-q[0])**2+(b_-q[1])**2 > (1.12*(c_+q[2]))**2 for q in near): cell.setdefault(k_, []).append((a_, b_, c_)); ok.append(i)
ok = np.array(ok); big = rr[ok] > .0026; V_, F_ = drops(cy[ok], cz[ok], rr[ok], np.where(big, rd.uniform(1.08, 1.5, len(ok)), rd.uniform(.92, 1.08, len(ok))), np.zeros(len(ok))); C.GH.mesh('Drops', V_, F_, wd_.m, cO); print('SET raindrops', len(ok))
for i in range(26):
    q = rd.uniform(.0030, .0046); V_, F_ = drops(np.zeros(1), np.zeros(1), np.array([q]), np.array([1.35]), np.array([rd.uniform(.03, .11)])); o = C.GH.mesh('RunningDrop', V_, F_, wd_.m, cO); y, z = rd.uniform(-1.3, .1), rd.uniform(1.0, 3.2); f = 1; v = rd.uniform(.0006, .003)
    while f < S['end']:
        o.location = (0, y, z); o.keyframe_insert('location', frame=f); f += 3; v = min(.011, max(.0003, v+rd.normal(0, .0011))) if rd.random() > .07 else .0003; z -= v*3; y += rd.normal(0, .0011)
        if z < .84: o.location = (0, y, z); o.keyframe_insert('location', frame=f-1); z = rd.uniform(2.14, 2.6); y = rd.uniform(-1.3, .1)
    for fc in o.animation_data.action.fcurves:
        for p in fc.keyframe_points: p.interpolation = 'LINEAR'
# far street lamps, only blurs of light behind the rain
for i, (y, z, x, c_, e_) in enumerate(((-7.6, .1, 26, (1, .55, .20), 60), (-3.4, -.9, 30, (1, .60, .26), 75), (1.7, .7, 34, (1, .55, .20), 70), (-11., .6, 38, (1, .66, .34), 80), (-5.6, 1.6, 40, (.75, .85, 1.), 40), (5.0, -.4, 28, (1, .5, .18), 55), (-9.0, -1.4, 22, (1, .25, .12), 30))):
    l_ = HS.N('Lamp%d' % i); l_.t.nodes.remove(l_.b); l_.put(l_.out.inputs[0], l_('ShaderNodeEmission', {0: (*c_, 1), 1: float(e_)*.20}).outputs[0]); o = HS.lathe('StreetLamp', [(.042*math.sin(math.pi*k_/8), -.042*math.cos(math.pi*k_/8)) for k_ in range(9)], l_.m, cO, 20); o.location = (x*.62, y*.62, 1.35+z*.62)
# ---- lightning: each strike is several strokes, never one even blink
STR = [22, 78, 150, 236, 292, 352, 425, 541]; light = m['light']; bolt = light('Lightning', 'AREA', (5.4, -1.35, 2.62), (.0, .12, .62), 0, (.72, .82, 1.), .7); amb = light('StreetGlow', 'AREA', (4.6, -1.3, 2.35), (0, .25, .6), 190, (1., .64, .34), .34); lvl = np.zeros(S['end']+2); [(setattr(o_, 'visible_transmission', False), setattr(o_, 'visible_glossy', False)) for o_ in (bolt, amb)]
for s in STR:
    for o, a in ((0, .55), (1, .20), (2, 1.), (3, .55), (4, .22), (6, .75), (7, .36), (8, .18), (9, .10), (10, .05)): lvl[min(s+o, S['end'])] = max(lvl[min(s+o, S['end'])], a*rnd.uniform(.85, 1.1))
C.curve(bolt.data, 'energy', [(f, 4200*float(lvl[f])*(.40 if f >= S['e'] else 1)) for f in range(1, S['end']+1)]); [C.step(q_.inputs[1], [(f, 1.6+12*float(lvl[f])) for f in range(1, S['end']+1)], 'LINEAR') for q_ in (em, re_)]; key = light('RoomFill', 'AREA', (-1.9, -2.2, 2.3), (0, .3, .6), 5., (.40, .50, .80), 1.4); C.curve(key.data, 'energy', [(1, 5.), (S['d'], 15.), (S['e'], 5.)], 'CONSTANT'); wd = bpy.data.worlds.new('w'); sc.world = wd; wd.use_nodes = True; wd.node_tree.nodes['Background'].inputs[0].default_value = (.05, .08, .16, 1); wd.node_tree.nodes['Background'].inputs[1].default_value = .05
# ---- soft window light on his face for the two close shots, and her: one flash, then nothing
fk = light('FaceKey', 'AREA', (.72, -.15, 1.85), (0, .74, .72), 0, (.50, .63, 1.), .55); fk.data.spread = math.radians(75); C.curve(fk.data, 'energy', [(1, 0), (S['c'], 3.6), (S['d'], 0), (S['e'], 1.7), (S['end'], 1.7)], 'CONSTANT')
cG = col('Ghost'); g = C.ghost(cG); far = (0, -60, 0); C.curve(g['root'], 'location', [(1, far), (540, (1.33, .66, 0)), (552, far)], 'CONSTANT'); g['root'].rotation_euler = (0, 0, math.radians(98)); g['look'].location = (0, .80, .75); C.grot(g, 'head', 0, [(1, -20)]); C.grot(g, 'head', 2, [(1, 9)]); C.GH.open_mouth([(1, .05)])
gk = light('HerFlash', 'AREA', (-1.5, -1.5, 1.9), (1.3, .65, 1.55), 0, (.75, .84, 1.), .5); gk.data.spread = math.radians(60); C.curve(gk.data, 'energy', [(1, 0), (540, 0)]+[(f, 9*float(lvl[f])) for f in range(541, 552)]+[(552, 0)], 'CONSTANT')
C.show(cG, [(1, False), (540, True), (552, False)]); [setattr(o_, 'visible_glossy', False) for o_ in (key, fk, gk)]
tr_ = light('TableRake', 'AREA', tuple(Vector((-1.10, .70, .545))+Vector((.80, -.34, .30))), (-1.12, .72, .54), 0, (1., .68, .40), .10); tr_.data.spread = math.radians(50); C.curve(tr_.data, 'energy', [(1, 0), (S['d'], .42), (S['e'], 0)], 'CONSTANT')                       # the street lamp grazes the table: grain, the edge of the phone, the glass
# ---- cameras
cam = lambda *a, **k: C.camera(sc, cL, *a, **k); hd = rig.matrix_world @ pb['head'].head; fc_ = hd+Vector((0, .07, .085))
cam('01_Rain', 52, 1.8, [(S['a'], (.50, -.12, 1.42), (2.172, -.80, 1.60), None), (S['b']-1, (.86, -.30, 1.45), (2.172, -.80, 1.57), None)], seed=1); cam('02_Asleep', 27, 3.2, [(S['b'], (-1.95, -2.35, 1.50), (.10, .15, .70), None), (S['c']-1, (-1.55, -1.75, 1.32), (.04, .30, .70), None)], seed=2)
cam('03_Face', 75, 5.0, [(S['c'], fc_+Vector((-.70, -.10, .34)), fc_+Vector((-.01, -.035, .035)), .74), (S['d']-1, fc_+Vector((-.63, -.09, .31)), fc_+Vector((-.01, -.030, .035)), .67)], seed=3); PH = Vector((-1.10, .70, .545)); c4 = cam('04_Message', 55, 8., [(S['d'], PH+Vector((-.17, -.40, .34)), PH+Vector((.045, .035, .012)), None), (S['e']-1, PH+Vector((-.085, -.235, .27)), PH+Vector((.012, .006, .0)), None)], seed=4); c4.data.dof.focus_object = m['phone']
cam('05_She_Is_Here', 25, 4.0, [(S['e'], fc_+Vector((-1.20, -.74, .20)), fc_+Vector((.30, -.02, .36)), 1.40), (S['end'], fc_+Vector((-1.13, -.69, .19)), fc_+Vector((.31, -.02, .37)), 1.32)], seed=5)
r = sc.render; r.resolution_x, r.resolution_y = 1920, 816; sc.view_settings.view_transform = 'Filmic'; sc.view_settings.look = 'Medium High Contrast'; sc.view_settings.exposure = 1.0; c = sc.cycles; c.use_adaptive_sampling = True; c.adaptive_threshold = .03; c.use_denoising = True; c.max_bounces = 8; c.transmission_bounces = 8; c.transparent_max_bounces = 24; c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 4
[setattr(o, 'hide_render', True) for o in bpy.data.objects if o.name.startswith('Cord')]                      # no loose cords in bed
C.seal(sc); sc.frame_set(1); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(D, 'act1.blend')); print('SET act 1 saved', len(sc.objects), 'objects', sc.frame_end, 'frames')
if CLAY:
    r.engine = 'BLENDER_WORKBENCH'; h = sc.display.shading; h.light = 'STUDIO'; h.color_type = 'TEXTURE'; h.show_cavity = True; r.resolution_percentage = 25; [setattr(bpy.data.objects[n], 'hide_render', False) for n in ('ManHead',)]
    for i, f in enumerate((1, 118, 125, 262, 270, 358, 365, 440, 485, 570)): sc.frame_set(f); sc.camera = max((q for q in sc.timeline_markers if q.frame <= f), key=lambda q: q.frame).camera; r.filepath = os.path.join(D, 'test', 'a1_%d.png' % i); bpy.ops.render.render(write_still=True)
    print('STRIP done')
