"""Shots 11-12: she stands at the window; the light fails, and each time it returns she is nearer. blender -b --python act3a.py -> film/act3a.blend"""
import bpy, os, sys, math, random
import numpy as np
from mathutils import Vector, Euler
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.dirname(D)]
import cast as C, mansion as MA, anim_man as AM, house as HS
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.name = 'Act3a'
def col(n): c = bpy.data.collections.new(n); sc.collection.children.link(c); return c
cH, cM, cG, cL = col('House'), col('Man'), col('Ghost'), col('Lights'); S1, S2, END = 1, 145, 252; sc.frame_start, sc.frame_end = 1, END
m = C.man(cM, cL, ('ui_come.png', 'ui_see.png')); rig, root, pb, light = m['rig'], m['root'], m['rig'].pose.bones, m['light']; L = AM.Legs(rig, cM); H = MA.build(sc, cH, cL, light, END); OUT = 58; MA.candle(H, S2-1, OUT); zf = root.location.z; root.location = (-.56, .30, zf)
sm = AM.smooth; tr = lambda f, a, b: sm((f-a)/(b-a)); BLUE = (.42, .60, 1.); r = random.Random(5)
def rot(b, f, x=0, y=0, z=0): q = rig.data.bones[b].matrix_local.to_3x3(); pb[b].rotation_euler = (q.inverted() @ Euler([math.radians(v) for v in (x, y, z)]).to_matrix() @ q).to_euler('XYZ', pb[b].rotation_euler); pb[b].keyframe_insert('rotation_euler', frame=f)
# ---- him: eyes come up from the phone, breath stops, then a half step back
for f in range(S1, S2, 2):
    up, br, back = tr(f, 6, 26), math.sin(2*math.pi*f/(40 if f < 30 else 22))*(1 if f < 34 or f > 74 else .15), tr(f, 96, 112)
    rot('chest', f, 1.2*br-3*up-3*back); rot('neck', f, -9*up); rot('head', f, -15*up-2*back+r.gauss(0, .15), 0, 0); rot('spine', f, 1-2*back); rot('hips', f)
    pb['hips'].location = rig.data.bones['hips'].matrix_local.to_3x3().inverted() @ Vector((.004*math.sin(f*.05), .10*back, -.012-.012*math.sin(math.pi*back))); pb['hips'].keyframe_insert('location', frame=f); q = tr(f, 98, 110); L.put('L', f, (0, 0, 0)); L.put('R', f, (0, .24*q, 0), math.radians(18*math.sin(math.pi*q)), .035*math.sin(math.pi*q))
for o in [rig]+list(L.T.values()):
    for fc in o.animation_data.action.fcurves:
        for p in fc.keyframe_points: p.interpolation = 'LINEAR'
C.mood(m, [(1, .5), (22, .5), (28, 1.), (END, 1.)], [(1, .12), (24, .12), (34, .5), (END, .5)]); C.step(m['mix'], [(1, 1.)]); C.step(m['power'], [(1, .56), (S2, .56)]); C.curve(m['glow'].data, 'energy', [(1, .30), (S2-1, .30), (S2, .30)])
for o in cM.objects:
    if o.type == 'MESH': [(setattr(o, 'hide_render', v), o.keyframe_insert('hide_render', frame=f)) for f, v in ((1, o.hide_render), (S2-1, o.hide_render), (S2, True))]
# ---- her
g = C.ghost(cG); G, gp = g['root'], g['pb']; F1, F2, LA, OFF = S2+15, S2+55, S2+94, S2+103                       # light fails, fails again, lunge, dark
far, n1, n2, n3 = (-.56, -7.6, 0), (-.53, -2.30, 0), (-.51, -1.78, 0), (-.47, -1.10, 0)
C.curve(G, 'location', [(1, far), (S2-1, far), (S2, n1), (F1+1, n1), (F1+2, n2), (F2+1, n2), (F2+2, n3), (LA, n3), (LA+7, (-.455, -.90, 0)), (END, (-.455, -.86, 0))], 'CONSTANT')
for fc in G.animation_data.action.fcurves:
    for k in fc.keyframe_points:
        if fc.data_path == 'location' and int(k.co[0]) in (LA, LA+7): k.interpolation = 'LINEAR'
ln = lambda *v: tuple(math.radians(x) for x in (*v, 0)[:3])
C.curve(G, 'rotation_euler', [(1, ln(0, 1)), (S2-1, ln(0, 2.2)), (S2, ln(-1, 1.5)), (F1+1, ln(-1.2, 1.5)), (F1+2, ln(-2.5, -1.5)), (F2+1, ln(-3.5, -2)), (F2+2, ln(-6, 1)), (END, ln(-9, 2.5))])
C.curve(g['flutter'], 'location', [(1, (0, 0, 0)), (END, (.35, .8, 3.0))]); dr = bpy.data.materials['GhostMist'].node_tree.nodes['Drift'].inputs[1]; C.step(dr, [(1, (0, 0, 0)), (END, (.3, .2, -1.7))], 'LINEAR')
C.grot(g, 'head', 2, [(1, 7), (66, 7), (69, 1), (71, 4), (88, 3), (91, -8), (93, -6), (110, -9), (113, -21), (S2-1, -22), (S2, 9), (F1+1, 10), (F1+2, 12), (F1+15, 13), (F1+18, 2), (F1+20, 5), (F1+30, 3), (F1+33, -9), (F2+1, -10), (F2+2, -4), (F2+18, -7), (F2+21, -15), (END, -17)])
C.grot(g, 'head', 0, [(1, -7), (S2-1, -3), (S2, -16), (F1+1, -15), (F1+2, -13), (F1+18, -12), (F1+28, -3), (F2+1, -2), (F2+2, -1), (LA-6, 5), (END, 7)]); C.grot(g, 'neck', 2, [(1, 2), (S2-1, -4), (S2, 4), (F1+2, 4), (F2+1, -4), (F2+2, -2), (END, -6)])
C.grot(g, 'chest', 0, [(f, .9*math.sin(f/24*2*math.pi/2.7)+r.gauss(0, .16)) for f in range(1, END+1, 4)])
for k in 'LR':
    for q in ('index', 'middle', 'ring', 'pinky', 'thumb'):
        for j in (1, 2): C.grot(g, '%s%d.%s' % (q, j, k), 0, [(f, r.gauss(0, 3.0)) for f in range(1, END+1, 7)], 'BEZIER')
rh = g['rig'].data.bones['hand.R'].head_local.copy(); reach = bpy.data.objects.new('Ghost_Reach', None); cG.objects.link(reach); reach.parent = G; ik = gp['fore.R'].constraints.new('IK'); ik.target = reach; ik.chain_count = 2; up_ = Vector((rh.x*.86, .50, 1.645))
C.curve(reach, 'location', [(1, rh), (F1+2, rh), (F2+1, rh+Vector((0, .05, .05))), (F2+2, rh.lerp(up_, .62)), (F2+18, rh.lerp(up_, .80)), (LA-3, up_), (END, up_+Vector((0, .05, .03)))])
C.curve(g['look'], 'location', [(1, (-.56, .30, 1.62)), (S2, (-.42, .10, 1.60)), (END, (-.43, .06, 1.62))], 'CONSTANT'); C.GH.open_mouth([(1, .03), (F2+8, .03), (F2+15, .22), (F2+21, .27), (LA-3, .95), (LA+2, 1.), (END, 1.)])
# ---- light: stutters, dies, and then only the phone's lamp in his shaking hand
sky = bpy.data.materials['NightSky'].node_tree; ems = next(n for n in sky.nodes if n.type == 'EMISSION'); lk = ems.inputs[1].links[0].from_node; dim = sky.nodes.new('ShaderNodeMath'); dim.operation = 'MULTIPLY'; sky.links.new(lk.outputs[0], dim.inputs[0]); sky.links.new(dim.outputs[0], ems.inputs[1])
FL = [(1, 1), (108, 1), (110, .15), (113, .9), (115, .10), (118, .8), (121, 0.), (S2-1, 0.), (S2, .45), (OFF, .45), (OFF+3, 0)]; C.step(dim.inputs[1], [(f, v if f < S2 else v*1.4) for f, v in FL], 'LINEAR')
for n, e in (('moon', 5200), ('win', 9), ('side', 46), ('up', 20), ('fill', 13.), ('front', 11.)): C.curve(H[n].data, 'energy', [(f, e*v) for f, v in FL])
C.curve(m['glow'].data, 'energy', [(1, .30), (119, .30), (121, .02), (S2-2, .02), (S2, .5), (OFF, .5), (OFF+3, 0)]); cand = H['cand'].data; C.curve(cand, 'energy', [(f, 2.3*(1+.30*math.sin(f*2.1)+.16*r.gauss(0, 1))) for f in range(S2, OFF, 2)]+[(OFF+3, 0)])
for f, v in ((S2-1, .001), (S2, .75), (OFF, .8), (OFF+3, .001)): H['flame'].scale = (v,)*3; H['flame'].keyframe_insert('scale', frame=f)
hp = Vector((-.66, .02, 1.38)); torch = light('PhoneTorch', 'SPOT', hp, (-.51, -1.9, 1.66), 0, (1., .955, .90), .010); torch.data.spot_size = math.radians(54); torch.data.spot_blend = 1.
C.curve(torch.data, 'energy', [(1, 0), (S2-1, 0), (S2, 62), (S2+3, 45), (S2+5, 64), (F1-2, 62), (F1, .8), (F1+3, .4), (F1+4, 36), (F1+6, 6), (F1+8, 44), (F2-4, 42), (F2-2, 10), (F2-1, 38), (F2, .5), (F2+4, .4), (F2+5, 23), (F2+7, 25), (LA, 24), (LA+5, 13), (LA+7, 2), (LA+8, 9), (OFF, 0), (END, 0)])
qd = lambda t: (Vector(t)-hp).to_track_quat('-Z', 'Y'); C.curve(torch, 'rotation_quaternion', [(S2, qd((-.51, -2.03, 1.62))), (F1+2, qd((-.49, -1.46, 1.66))), (F2+2, qd((-.455, -.68, 1.66))), (LA, qd((-.455, -.66, 1.66))), (LA+7, qd((-.44, -.42, 1.67))), (END, qd((-.44, -.38, 1.67)))], 'CONSTANT')
for fc in torch.animation_data.action.fcurves:
    for k in fc.keyframe_points:
        if fc.data_path == 'rotation_quaternion' and int(k.co[0]) in (LA, LA+7): k.interpolation = 'LINEAR'
rim = light('HairRim', 'AREA', (.72, -.95, 2.42), (0, .12, 1.74), 0, BLUE, .35, None, G); rim.data.spread = math.radians(62); rim.visible_volume_scatter = False; C.curve(rim.data, 'energy', [(1, 0), (S2-1, 0), (S2, 5), (F1-2, 5), (F1, 1.8), (F1+3, 1.8), (F1+4, 5), (F2-1, 5), (F2, 1.8), (F2+4, 1.8), (F2+5, 4.5), (LA+6, 4.5), (OFF, 0)])
H['du'].hide_render = False; H['du'].keyframe_insert('hide_render', frame=1); H['du'].hide_render = True; H['du'].keyframe_insert('hide_render', frame=S2)
# ---- cameras
EY = lambda p, z, y: (p[0]+.01, p[1]+y, z); cam = lambda *a, **k: C.camera(sc, cL, *a, **k)
cam('11_She_Waits', 36, 2.8, [(S1, (.09, 1.55, 1.64), (-.50, -7.6, 1.22), 8.95), (S2-1, (.02, 1.08, 1.64), (-.54, -7.6, 1.26), 8.5)], shake=.0010, seed=12)
Dd = cam('12_Closer', 27, 3.2, [(S2, (-.42, .10, 1.58), EY(n1, 1.66, .27), 2.12), (F1+1, (-.42, .11, 1.58), EY(n1, 1.66, .27), 2.12), (F1+2, (-.42, .11, 1.585), EY(n2, 1.72, .32), 1.57), (F2+1, (-.43, .13, 1.60), EY(n2, 1.73, .34), 1.57), (F2+2, (-.43, .14, 1.60), EY(n3, 1.735, .44), .80), (LA, (-.44, .17, 1.62), EY(n3, 1.735, .48), .78), (LA+7, (-.44, .21, 1.63), EY(n3, 1.74, .66), .66), (END, (-.44, .22, 1.63), EY(n3, 1.74, .70), .64)], shake=.0028, seed=13)
for fc in Dd.animation_data.action.fcurves:
    for md in fc.modifiers: md.scale = 10
for o_ in (Dd, Dd.data):
    for fc in o_.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            if int(k.co[0]) in (F1+1, F2+1): k.interpolation = 'CONSTANT'
MA.look(sc); C.seal(sc); sc.frame_set(1); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(D, 'act3a.blend')); print('SET act 3a saved', len(sc.objects), 'objects', END, 'frames')
