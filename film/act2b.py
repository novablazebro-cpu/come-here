"""Shots 08-10: he walks with the phone, the mirror, "I see you". blender -b --python act2b.py -> film/act2b.blend"""
import bpy, os, sys, math, random
import numpy as np
from mathutils import Vector, Euler
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.dirname(D)]
import cast as C, set_bedroom as SB, mansion as MA, anim_man as AM
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.name = 'Act2b'
def col(n): c = bpy.data.collections.new(n); sc.collection.children.link(c); return c
cH, cB, cM, cG, cL = col('House'), col('Bed'), col('Man'), col('Ghost'), col('Lights'); S1, S2, S3, S4, END = 1, 109, 205, 349, 456; sc.frame_start, sc.frame_end = 1, END
m = C.man(cM, cL, ('ui_come.png', 'ui_see.png')); rig, root, pb = m['rig'], m['root'], m['rig'].pose.bones; L = AM.Legs(rig, cM); H = MA.build(sc, cH, cL, m['light'], END); MA.candle(H, END); zf = root.location.z
# the empty bed stays where he left it
M = SB.build(cB, room=False); n = np.linspace(-1, 1, 60); X, Y = np.meshgrid(n, n); Z = SB.TOP+.05+.09*np.exp(-((X+.45)/.35)**2)*(1+.3*SB.noise(X, Y, 7, 2))+.030*SB.noise(X, Y, 9, 5)+.05*np.exp(-((Y-.8)/.22)**2); SB.grid('ThrownDuvet', X*.80, Y*.62-.38, Z, M['duvet'], cB, .03, .9); e = bpy.data.objects.new('BedPlace', None); cB.objects.link(e)
for o in cB.objects:
    if o is not e and o.parent is None: o.parent = e
e.location = (-.45, 1.92, 0)
# ---- walking, twice (two camera sides), then standing
AM.walk(rig, L, S1, S2-S1-1); AM.walk(rig, L, S2, S3-S2-1, start=.25)
def rot(b, f, x=0, y=0, z=0): q = rig.data.bones[b].matrix_local.to_3x3(); pb[b].rotation_euler = (q.inverted() @ Euler([math.radians(v) for v in (x, y, z)]).to_matrix() @ q).to_euler('XYZ', pb[b].rotation_euler); pb[b].keyframe_insert('rotation_euler', frame=f)
sm = AM.smooth; tr = lambda f, a, b: sm((f-a)/(b-a)); r = random.Random(4); shake = {f: r.gauss(0, .35) for f in range(S1, END+1, 2)}
for f in range(S3, END+1, 2):
    t, br = f/24, math.sin(2*math.pi*f/(62 if f < S3+78 else 34)); mir = f < S4; spin = tr(f, S3+84, S3+97) if mir else 0
    pb['hips'].location = rig.data.bones['hips'].matrix_local.to_3x3().inverted() @ Vector((.006*math.sin(t*1.1), .004*math.sin(t*.8), -.010)); pb['hips'].keyframe_insert('location', frame=f)
    lookup = tr(f, S3+20, S3+44) if mir else 0; flinch = tr(f, S3+66, S3+70)*(1-tr(f, S3+70, S3+84)) if mir else 0; tw = -112*spin
    rot('hips', f, 0, 0, tw*.10); rot('spine', f, 1.2-3*flinch, 0, tw*.22); rot('chest', f, 1.3*br-4*flinch, 0, tw*.26); rot('neck', f, -11*lookup-3*flinch, 0, tw*.20); rot('head', f, -13*lookup-4*flinch, 0, tw*.24); rot('arm.L', f, 2, 0, 0); rot('fore.L', f, -4, 0, 0)
    pb['hand.R'].rotation_euler.x = math.radians(shake.get(f, 0)*(1 if mir else 1.8)); pb['hand.R'].keyframe_insert('rotation_euler', frame=f)
    for k in 'LR': L.put(k, f, (0, 0, 0))
for o in [rig]+list(L.T.values()):
    for fc in o.animation_data.action.fcurves:
        for p in fc.keyframe_points: p.interpolation = 'CONSTANT' if int(p.co[0]) in (S2-1, S3-1) else 'LINEAR'
C.curve(root, 'location', [(S1, (-.42, .62, zf)), (S2, (-.42, -.10, zf)), (S3, (.36, -.88, zf)), (S4, (-.50, -1.10, zf))], 'CONSTANT'); C.curve(root, 'rotation_euler', [(S1, (0, 0, 0)), (S3, (0, 0, math.radians(84))), (S4, (0, 0, 0))], 'CONSTANT')
C.lids(m, [(1, 0), (40, 0), (42, .95), (45, 0), (S2+30, 0), (S2+32, .95), (S2+35, 0), (S3+14, 0), (S3+16, .95), (S3+19, 0), (S3+66, .12), (S3+69, 0), (S4+52, 0), (S4+54, .95), (S4+57, 0), (END, 0)])
C.mood(m, [(1, .55), (S2+24, .55), (S2+30, .85), (S2+58, .6), (S3+62, .6), (S3+68, 1.), (END, 1.)], [(1, .10), (S2+24, .10), (S2+32, .30), (S2+60, .14), (S3+63, .16), (S3+69, .75), (S3+84, .6), (END, .3)]); C.gaze(m, [(1, 0, -6), (S2, 0, -7), (S2+26, 3, 14), (S2+46, 9, 12), (S2+58, -2, -7), (S3, 0, -8), (S3+22, 0, 4), (S3+62, 6, 6), (S3+68, 7, 8), (S4, 0, -4)]); MSG = S4+30; C.step(m['mix'], [(1, 0.), (MSG, 1.)]); C.step(m['power'], [(1, .46), (S4, .40), (MSG, .54)]); C.curve(m['glow'].data, 'energy', [(1, .36), (S3-1, .36), (S3, .36), (S4-1, .34), (S4, .03), (END, .03)])
C.curve(m['phone'], 'location', [(1, (0, 0, 0)), (MSG-1, (0, 0, 0))]+[(MSG+o, (.0009*(-1)**o*(o % 16 < 8), 0, 0)) for o in range(32)]+[(MSG+33, (0, 0, 0))])
# ---- her: only the mirror can see her, and she is gone when he turns
g = C.ghost(cG); far = (0, -40, 0); C.curve(g['root'], 'location', [(1, far), (S3, (-1.16, -1.52, 0)), (S3+86, far)], 'CONSTANT'); g['root'].rotation_euler = (0, 0, math.radians(-90)); C.curve(g['look'], 'location', [(1, (3.0, -.88, 1.62))], 'CONSTANT')
C.show(cG, [(1, False), (S3, True), (S3+86, False)]); C.grot(g, 'head', 2, [(S3, 8), (S3+56, 9), (S3+60, -7), (S3+62, -4), (S3+86, -6)]); C.grot(g, 'head', 0, [(S3, -10), (S3+56, -9), (S3+62, -3), (S3+86, -2)]); C.GH.open_mouth([(1, .04)])
mk = m['light']('MirrorHer', 'AREA', (.35, -2.7, 2.7), (-1.16, -1.5, 1.6), 0, (.60, .74, 1.), .5); mk.data.spread = math.radians(70); mk.visible_volume_scatter = False; C.curve(mk.data, 'energy', [(1, 0), (S3, 1.2), (S3+50, 1.2), (S3+60, 13), (S3+86, 13), (S3+87, 1.2), (S4, 0)])
hk = m['light']('HandLight', 'AREA', (0, 0, 0), None, 0, (.62, .76, 1.), .35); PW = Vector((-.50, -1.10, zf))+C.H.PHONE_C+m['grip']; hk.location = PW+Vector((.45, .10, .55)); hk.rotation_mode = 'QUATERNION'; hk.rotation_quaternion = (PW-hk.location).to_track_quat('-Z', 'Y'); C.curve(hk.data, 'energy', [(1, 0), (S4, .55)], 'CONSTANT')
for o in cH.objects:                                                                    # these strips threw a hat-shaped shadow behind her
    if o.name.startswith('Peel') and min(q.co.x for q in o.data.vertices) < -1.2 and -3.2 < sum(q.co.y for q in o.data.vertices)/len(o.data.vertices) < .4: o.hide_render = True
for o in cH.objects:                                                                    # the chair stands where she appears: bits of it stuck out beside her in the mirror
    if o.type == 'MESH' and o.parent and o.parent.name.startswith('WoodenChair'): [(setattr(o, 'hide_render', v_), o.keyframe_insert('hide_render', frame=f_)) for f_, v_ in ((1, False), (S3, True), (S4, False))]; print('SET chair out of the mirror shot:', o.name)
cam = lambda *a, **k: C.camera(sc, cL, *a, **k); v = .712
cam('08a_Behind', 28, 3.2, [(S1, (-.20, 2.85, 1.62), (-.46, -2.0, 1.20), 2.2), (S2-1, (-.22, .15, 1.60), (-.46, -5.0, 1.22), 2.4)], shake=.0022, seed=8); cam('08b_Front', 40, 2.4, [(S2, (-.86, -2.55, 1.50), (-.42, -.35, 1.42), 2.1), (S3-1, (-.86, -5.05, 1.52), (-.42, -2.95, 1.44), 2.05)], shake=.0020, seed=9)
cam('09_Mirror', 42, 2.4, [(S3, (-.52, -.22, 1.70), (1.66, -.70, 1.70), 3.50), (S3+61, (-.43, -.235, 1.70), (1.66, -.715, 1.69), 3.42), (S3+71, (-.415, -.238, 1.70), (1.66, -.72, 1.69), 4.95), (S3+84, (-.40, -.24, 1.70), (1.66, -.72, 1.69), 4.95), (S3+96, (-.40, -.24, 1.70), (1.66, -.72, 1.69), 3.42), (S4-1, (-.40, -.24, 1.70), (1.66, -.72, 1.69), 3.42)], shake=.0008, seed=10)
ey = Vector((-.50+.23, -1.10-.15, 1.60)); c10 = cam('10_I_See_You', 46, 9., [(S4, ey+Vector((.04, .06, .04)), PW+Vector((.012, 0, .010)), None), (END, ey+Vector((-.01, .0, -.02)), PW+Vector((.010, 0, .012)), None)], shake=.0012, seed=11, roll=21); c10.data.dof.focus_object = m['phone']                # sharp on the message, also when the hand moves
MA.look(sc); C.seal(sc); sc.frame_set(1); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(D, 'act2b.blend')); print('SET act 2b saved', len(sc.objects), 'objects', END, 'frames')
