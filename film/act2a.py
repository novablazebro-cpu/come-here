"""Shots 06-07: his eyes open, and his bed stands in the mansion. blender -b --python act2a.py -> film/act2a.blend"""
import bpy, os, sys, math, random
import numpy as np
from mathutils import Vector
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.dirname(D)]
import cast as C, set_bedroom as SB, anim_bed as AB, mansion as MA
from anim_man import Legs
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.name = 'Act2a'
def col(n): c = bpy.data.collections.new(n); sc.collection.children.link(c); return c
cH, cB, cM, cL = col('House'), col('Bed'), col('Man'), col('Lights'); A, B, END = 1, 85, 300; sc.frame_start, sc.frame_end = 1, END; BX, BY = -.45, 1.92
m = C.man(cM, cL); rig, root = m['rig'], m['root']; L = Legs(rig, cM); UP = B+22; N = 150; AB.sit_up(rig, L, UP, N); AB.lie_down(root, SB.TOP+.01, .05); H = MA.build(sc, cH, cL, m['light'], END); MA.candle(H, END)
M = SB.build(cB, room=False); pb = rig.pose.bones
# the duvet follows him: laid over his body at several moments, blended in between
sc.frame_set(1); body = [bpy.data.objects[n] for n in ('Hoodie', 'Jeans', 'Shoe.L', 'Shoe.R')]; KT = [UP, UP+int(N*.24), UP+int(N*.34), UP+int(N*.44), UP+int(N*.54), UP+int(N*.66), UP+N]; ST = sorted({UP, UP+36, UP+43, UP+48, UP+90, UP+99, UP+N} | set(range(UP+51, UP+84, 4))); d = None
from mathutils.bvhtree import BVHTree
def belly(rise=.40):
    """from the feet upwards: where the front of the hoodie climbs more than this above the mattress. The blanket lies over his legs and ends just before it"""
    e = body[0].evaluated_get(bpy.context.evaluated_depsgraph_get()); m_ = e.to_mesh(); m_.transform(e.matrix_world); t = BVHTree.FromPolygons([v.co.copy() for v in m_.vertices], [p.vertices[:] for p in m_.polygons]); e.to_mesh_clear()
    for y in np.arange(-.30, .60, .01):
        for x in np.linspace(-.26, .26, 19):
            h = t.ray_cast(Vector((x, y, 3)), Vector((0, 0, -1)))[0]
            if h and h.z > SB.TOP+rise: return float(y)
    return 9.
edge = []
for f, e_ in zip(ST, np.interp(ST, KT, [.45, .39, .30, .26, .22, .20, .20])): sc.frame_set(f); bpy.context.view_layer.update(); edge.append(min(e_, belly()-.02, *(edge or [9.])))
for i in range(len(ST)-2, -1, -1): edge[i] = min(edge[i], edge[i+1]+.017*(ST[i+1]-ST[i]))      # it starts to slide early enough, never in one jerk
print('SET blanket edge', [(f, round(float(e_), 3)) for f, e_ in zip(ST, edge)])
for i, f in enumerate(ST):
    sc.frame_set(f); bpy.context.view_layer.update(); q = SB.duvet(body, cB, M['duvet'], edge=edge[i], name='Lay%d' % i)
    if i == 0: d = q; d.name = 'Duvet'; d.shape_key_add(name='Basis')
    else:
        k = d.shape_key_add(name='L%d' % i); v = np.empty(len(q.data.vertices)*3, 'f4'); q.data.vertices.foreach_get('co', v); k.data.foreach_set('co', v); bpy.data.objects.remove(q)
        for f2, a in ((ST[i-1], 0.), (f, 1.)): k.value = a; k.keyframe_insert('value', frame=f2)
        if i < len(ST)-1: k.value = 0.; k.keyframe_insert('value', frame=ST[i+1])
for fc in d.data.shape_keys.animation_data.action.fcurves:
    for p in fc.keyframe_points: p.interpolation = 'LINEAR'
[(setattr(o, 'hide_render', True), setattr(o, 'hide_viewport', True)) for o in bpy.data.objects if o.name.startswith(('Shoe', 'Sole'))]
# move bed and sleeper together into the hallway
e = bpy.data.objects.new('BedPlace', None); cB.objects.link(e)
for o in list(cB.objects)+[root]:
    if o is not e and o.parent is None: o.parent = e
e.location = (BX, BY, 0)
C.lids(m, [(1, 1.), (30, 1.), (32, .45), (34, .0), (40, 0.), (42, .9), (44, .0), (66, 0), (68, .95), (70, 0), (B+70, 0), (B+72, .9), (B+75, 0), (B+150, 0), (B+152, .95), (B+155, 0)])
hand = m['hand']; hand.parent = e; hand.location = (.30, .30, SB.TOP+.075); hand.rotation_mode = 'XYZ'; hand.rotation_euler = (.05, .1, -.5); C.step(m['power'], [(1, 0.)]); C.curve(m['glow'].data, 'energy', [(1, 0)])
sc.frame_set(1); bpy.context.view_layer.update(); fc_ = rig.matrix_world @ pb['head'].head+Vector((0, .07, .085)); cam = lambda *a, **k: C.camera(sc, cL, *a, **k)
eyeL = m['light']('EyeKey', 'AREA', fc_+Vector((-.7, -.9, .9)), fc_, 2.2, (.55, .70, 1.), .5); C.curve(eyeL.data, 'energy', [(1, 2.2), (B-1, 2.2), (B, 0)], 'CONSTANT')
C.mood(m, [(1, 0), (30, 0), (35, .75), (60, .45), (END, .45)], [(1, .10), (30, .10), (35, .60), (46, .35), (84, .16), (END, .14)]); C.gaze(m, [(1, 0, 0), (36, 3, 6), (52, -14, 2), (58, 10, 8), (74, 2, 16), (B+58, 0, 4), (B+92, -9, 2), (B+118, 12, 0), (B+150, 0, -3)])
cam('06_Eyes', 85, 11., [(A, fc_+Vector((-.42, -.10, .36)), fc_+Vector((0, .005, .045)), .53), (B-1, fc_+Vector((-.37, -.09, .32)), fc_+Vector((0, .005, .045)), .47)], shake=.0007, seed=6)
cam('07_The_Bed', 23, 4.0, [(B, (.34, 3.10, 1.30), (-.60, -1.5, .62), 1.6), (B+60, (.34, 3.10, 1.38), (-.60, -1.5, .72), 1.6), (END, (.12, 3.12, 1.80), (-.56, -2.2, .96), 1.5)], seed=7)
MA.look(sc); [setattr(o, 'hide_render', True) for o in bpy.data.objects if o.name.startswith('Cord')]                      # no loose cords in bed
C.seal(sc); sc.frame_set(1); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(D, 'act2a.blend')); print('SET act 2a saved', len(sc.objects), 'objects', END, 'frames')
