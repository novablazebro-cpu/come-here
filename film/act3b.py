"""Shots 13-15: the kill against the window, dragged into the dark, the phone writes by itself. blender -b --python act3b.py -> film/act3b.blend"""
import bpy, os, sys, math, random
import numpy as np
from mathutils import Vector, Euler, Matrix
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D); sys.path[:0] = [D, R]
import cast as C, mansion as MA, anim_man as AM, house as HS, kill as K
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.name = 'Act3b'
def col(n): c = bpy.data.collections.new(n); sc.collection.children.link(c); return c
cH, cM, cG, cL = col('House'), col('Man'), col('Ghost'), col('Lights'); K1, D1, P1, END = 1, 93, 217, 350; sc.frame_start, sc.frame_end = 1, END; sm = AM.smooth; tr = lambda f, a, b: sm((f-a)/(b-a)); r = random.Random(12)
m = C.man(cM, cL, ('ui_see.png', 'ui_see.png')); rig, root, pb, light = m['rig'], m['root'], m['rig'].pose.bones, m['light']; L = AM.Legs(rig, cM); g = C.ghost(cG); H = MA.build(sc, cH, cL, light, END)
# ---- shot 13: turned so the window sees them from the side
mid = (K.MAN+K.HER)/2; P = bpy.data.objects.new('Duel', None); cM.objects.link(P); P.matrix_world = Matrix.Translation((-.56, -7.95, 0)) @ Matrix.Rotation(math.radians(82), 4, 'Z') @ Matrix.Translation(-mid); bpy.context.view_layer.update(); root.parent = P; g['root'].parent = P; bpy.context.view_layer.update()
T = K.setup(m, L, g, K1, D1-K1-1, P); G, gp = g['root'], g['pb']; C.GH.open_mouth([(1, .35), (T['snap'], .55), (T['fall'], .15), (D1, .05)]); C.curve(g['look'], 'location', [(1, (-.2, -7.9, 2.0)), (D1, (-.4, -3.5, .6))], 'CONSTANT'); C.mood(m, [(1, 1.), (T['snap'], 1.), (T['snap']+5, .1), (END, .1)], [(1, .8), (12, 1.), (T['snap'], 1.), (T['snap']+5, .45), (END, .45)]); C.lids(m, [(1, 0), (T['snap'], 0), (T['snap']+4, .45), (END, .45)])
# ---- shot 14: on his back, head towards us, pulled away by one leg
inv = P.matrix_world.inverted(); BACK = .135; BX, BY = -.47, -6.62; S0, S1, S2 = D1+42, D1+56, D1+70
def drag(f): return .20*tr(f, S0, S0+5)+.34*tr(f, S1, S1+6)+3.3*(max(0, f-S2)/46)**1.55
def w2p(M): return inv @ M
def rot(b, f, x=0, y=0, z=0): q = rig.data.bones[b].matrix_local.to_3x3(); pb[b].rotation_euler = (q.inverted() @ Euler([math.radians(v) for v in (x, y, z)]).to_matrix() @ q).to_euler('XYZ', pb[b].rotation_euler); pb[b].keyframe_insert('rotation_euler', frame=f)
def foot(k, f, loc, th): rest = L.rest[k][0]; t = L.T[k]; t.location = loc; q = (Matrix.Rotation(math.radians(th), 4, 'X') @ rest).to_quaternion(); t.rotation_quaternion = q; t.keyframe_insert('location', frame=f); t.keyframe_insert('rotation_quaternion', frame=f)
for k, s in (('L', 1), ('R', -1)):
    e = bpy.data.objects['ClutchElbow_'+k]; C.curve(e, 'location', [(1, e.location.copy()), (D1-1, e.location.copy()), (D1, Vector((s*.95, .06, 1.62)))], 'CONSTANT')
vel = 0.
for f in range(D1, P1):
    y = drag(f); vel = drag(f)-drag(f-1); tug = min(1, vel/.05); M = w2p(Matrix.Translation((BX+.05*math.sin(y*2.2), BY-y, BACK+.022)) @ Matrix.Rotation(math.radians(2.4*math.sin(y*2.6)), 4, 'Y') @ Matrix.Rotation(-math.pi/2, 4, 'X')); root.location = M.translation; root.rotation_euler = M.to_euler('XYZ', root.rotation_euler); root.keyframe_insert('location', frame=f); root.keyframe_insert('rotation_euler', frame=f)
    rot('hips', f, -4*tug); rot('spine', f, -2); rot('chest', f, -3); rot('neck', f, -6-6*tug, 8*math.sin(y*3.1+.4)); rot('head', f, -9-9*tug, 24+15*math.sin(y*2.7), 10+8*math.sin(y*3.4)); pb['hips'].location = (0, 0, 0); pb['hips'].keyframe_insert('location', frame=f)
    tw = .010*math.exp(-((f-(D1+22))/2.2)**2)+.006*math.exp(-((f-(D1+27))/1.8)**2)                      # the last twitch
    for k, s, z, x in (('L', 1, 1.93, .36), ('R', -1, 2.00, .20)):
        t, c = T['clutch'][k]; t.location = Vector((s*(x-.05*tug), BACK-.050-(tw if k == 'R' else 0), z+.055*tug)); t.keyframe_insert('location', frame=f); c.influence = 1; c.keyframe_insert('influence', frame=f)
    lift = tr(f, S0-22, S0-8); foot('L', f, Vector((.12, -.02-.73*lift, .085+.385*lift)), -14-50*lift); foot('R', f, Vector((-.20, .03, .115)), -26)
root.keyframe_insert('location', frame=P1-1); C.curve(root, 'location', [(P1, inv @ Vector((0, -60, 0)))])
for i, a in enumerate((-10, -16)):                                                     # the fingers that twitch
    for q in ('index', 'middle'): b = pb['%s%d.R' % (q, i+1)]; b0 = b.rotation_euler.x; [(setattr(b.rotation_euler, 'x', b0+math.radians(a*v)), b.keyframe_insert('rotation_euler', index=0, frame=f)) for f, v in ((D1, 0), (D1+19, 0), (D1+22, 1), (D1+25, .1), (D1+27, .7), (D1+31, 0))]
for o in [rig, root]+list(L.T.values()):
    for fc in o.animation_data.action.fcurves:
        for p in fc.keyframe_points: p.interpolation = 'CONSTANT' if int(p.co[0]) in (D1-1, P1-1) else 'LINEAR'
# her, walking backwards into the dark with his ankle in her hand
for f in range(D1, P1, 2):
    y = drag(f); M = w2p(Matrix.Translation((BX-.06, BY-y-.14, 0)) @ Matrix.Rotation(math.radians(-8), 4, 'X') @ Matrix.Rotation(math.radians(1.5*math.sin(f*.21)), 4, 'Y')); G.location = M.translation; G.rotation_euler = M.to_euler('XYZ', G.rotation_euler); G.keyframe_insert('location', frame=f); G.keyframe_insert('rotation_euler', frame=f)
C.curve(G, 'location', [(P1, inv @ Vector((0, -60, 0)))])
for o in (G,):
    for fc in o.animation_data.action.fcurves:
        for p in fc.keyframe_points: p.interpolation = 'CONSTANT' if int(p.co[0]) in (D1-1, P1-2, P1-1) or p.co[0] < D1 else 'LINEAR'
C.grot(g, 'chest', 0, [(1, 0), (D1-1, 0), (D1, -17), (END, -17)], 'CONSTANT'); C.grot(g, 'spine', 0, [(1, 0), (D1-1, 0), (D1, -15), (END, -15)], 'CONSTANT'); C.grot(g, 'head', 0, [(D1-1, -16), (D1, 12), (END, 16)]); C.grot(g, 'head', 2, [(D1-1, 21), (D1, 10), (S0, 12), (S1, -8), (P1, -14)])
for f in range(D1, P1, 2): sc.frame_set(f); bpy.context.view_layer.update(); an = rig.matrix_world @ pb['foot.L'].head; T['grip'].location = inv @ (an+Vector((.012, -.035, .085))); T['grip'].keyframe_insert('location', frame=f)
for fc in T['grip'].animation_data.action.fcurves:
    for p in fc.keyframe_points: p.interpolation = 'LINEAR'
# ---- the phone on the floor, and what it writes
h, ph = m['hand'], m['phone']; h.parent = None; h.rotation_mode = 'XYZ'; C.curve(h, 'location', [(1, (0, -70, 0)), (D1, (-.335, -4.02, .0165))], 'CONSTANT'); h.rotation_euler = (0, 0, math.radians(163)); C.step(m['mix'], [(1, 0.)]); C.step(m['power'], [(1, .58), (P1, .58), (P1+16, .74), (END-10, .75), (END-9, .30), (END-8, .6), (END-7, 0.)])
sm_ = bpy.data.objects['PhoneScreen'].data.materials[0]; nt = sm_.node_tree; bs = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); es = bs.inputs['Emission']; acc = es.links[0].from_socket; uv = next(n for n in nt.nodes if n.type == 'UVMAP').outputs[0]; TY = [P1+16]
for i in range(1, 11): TY.append(TY[-1]+([26, 5, 4, 7, 12, 4, 5, 3, 6, 22][i-1]))
SCR = [('ui_type_00.jpg', TY[0])]
for i in range(1, 11): d_ = min(3 if i < 10 else 5, (TY[i+1] if i < 10 else 9**9)-TY[i]-1); SCR += [('ui_type_%02dk.jpg' % i, TY[i]), ('ui_type_%02d.jpg' % i, TY[i]+d_)]
for nm_, at_ in SCR:
    im = nt.nodes.new('ShaderNodeTexImage'); im.image = bpy.data.images.load(os.path.join(R, 'textures', nm_)); nt.links.new(uv, im.inputs[0]); mxr = nt.nodes.new('ShaderNodeMixRGB'); nt.links.new(acc, mxr.inputs[1]); nt.links.new(im.outputs[0], mxr.inputs[2]); C.step(mxr.inputs[0], [(1, 0.), (at_, 1.)]); acc = mxr.outputs[0]
nt.links.new(acc, es); C.curve(m['glow'].data, 'energy', [(1, 0), (D1-1, 0), (D1, .20), (P1-1, .20), (P1, .36), (END-8, .36), (END-7, 0)], 'CONSTANT')
# ---- light
W = [(1, 1.), (D1-1, 1.), (D1, .8), (S2+16, .75), (P1-6, .10), (P1-1, .06), (P1, .05), (END, .05)]
for n, e in (('moon', 5200), ('win', 9), ('side', 46), ('up', 20), ('fill', 13.), ('front', 11.)): C.curve(H[n].data, 'energy', [(f, e*v*(.12 if n in ('front', 'fill', 'side') and f < D1 else 1)) for f, v in W])
H['cand'].data.energy = 0; H['flame'].scale = (.001,)*3; sky = bpy.data.materials['NightSky'].node_tree; ems = next(n for n in sky.nodes if n.type == 'EMISSION'); lk = ems.inputs[1].links[0].from_node; dim = sky.nodes.new('ShaderNodeMath'); dim.operation = 'MULTIPLY'; sky.links.new(lk.outputs[0], dim.inputs[0]); sky.links.new(dim.outputs[0], ems.inputs[1]); C.step(dim.inputs[1], W, 'LINEAR')
fl = light('PhoneOnFloor', 'SPOT', (.35, -6.15, .05), (-.60, -7.9, 1.55), 0, (1., .955, .90), .012); fl.data.spot_size = math.radians(86); fl.data.spot_blend = 1.; C.curve(fl.data, 'energy', [(1, 30)]+[(f, 30*(1+.05*r.gauss(0, 1))) for f in range(2, T['snap'], 3)]+[(T['snap'], 30), (T['fall'], 30), (T['fall']+1, 9), (T['fall']+2, 24), (T['fall']+3, 0), (END, 0)])
hk = light('FloorKey', 'AREA', (-1.35, -3.35, .95), (-.55, -4.4, .05), 0, (.55, .70, 1.), .4); hk.data.spread = math.radians(80); C.curve(hk.data, 'energy', [(1, 0), (D1, 1.5), (S2+10, 1.3), (P1-8, .35), (P1, .5), (END, .5)]); ab = light('BodyRim', 'AREA', (.15, -8.4, 2.5), (-.5, -5.6, .2), 0, (.42, .60, 1.), .7); ab.visible_volume_scatter = False; C.curve(ab.data, 'energy', [(1, 0), (D1-1, 0), (D1, 20), (S2+20, 17), (P1-6, 1), (P1, 0)])
H['du'].hide_render = True; C.show(cG, [(1, True), (P1, False)]); keep = [o for o in cM.objects if o.name.startswith(('Phone', 'Lens'))]; [cM.objects.unlink(o) for o in keep]; C.show(cM, [(1, True), (P1, False)]); [cM.objects.link(o) for o in keep]
for o in cH.objects:                                                                    # no litter under the body or in the path of the drag
    if o.name.startswith('Paper') and abs(o.location.x+.47) < .62 and -9.8 < o.location.y < -3.9: o.hide_render = True
# ---- cameras
cam = lambda *a, **k: C.camera(sc, cL, *a, **k); PH = Vector((-.335, -4.02, .02))
cam('13_The_Kill', 32, 5.6, [(K1, (-.30, -2.35, .92), (-.52, -7.95, 1.22), 5.6), (D1-1, (-.33, -3.05, .98), (-.53, -7.95, 1.30), 4.9)], shake=.0014, seed=14)
cc = cam('14_Dragged', 38, 2.8, [(D1, (-.31, -3.22, .150), (-.50, -4.75, .120), .84), (S0+4, (-.31, -3.23, .150), (-.50, -4.75, .125), .86), (S1+8, (-.31, -3.24, .152), (-.50, -4.90, .150), 1.35), (S2+18, (-.31, -3.25, .155), (-.50, -5.60, .270), 2.5), (P1-1, (-.31, -3.26, .158), (-.51, -7.60, .480), 5.0)], shake=.0010, seed=15)
cam('15_Come_Here', 50, 5.6, [(P1, PH+Vector((.074, .150, .345)), PH+Vector((-.002, -.013, 0)), None), (P1+27, PH+Vector((.074, .150, .340)), PH+Vector((-.002, -.012, 0)), None), (P1+50, PH+Vector((.076, .168, .325)), PH+Vector((.006, .018, 0)), None), (END, PH+Vector((.068, .150, .290)), PH+Vector((.006, .017, 0)), None)], shake=.0006, seed=16, roll=0)
MA.look(sc); C.seal(sc); sc.frame_set(1); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(D, 'act3b.blend')); print('SET act 3b saved', len(sc.objects), 'objects', END, 'frames; snap', T['snap'], 'fall', T['fall'], 'typed at', TY)
