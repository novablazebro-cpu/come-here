"""Lying asleep, waking, sitting up. Test: blender -b man_film.blend --python anim_bed.py"""
import bpy, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anim_man import Legs, smooth
from mathutils import Vector, Matrix, Euler
BACK = .135                                                       # his back is this far behind the rig's centre line
def lie_down(root, top, y_hips):
    """on his back, head towards +Y, mattress surface at height `top`"""
    root.rotation_euler = (-math.pi/2, 0, 0); root.location = (0, y_hips-.95, top+BACK)
def ease(t, a, b, over=0.): x = smooth((t-a)/(b-a)); return x+over*math.sin(math.pi*min(1, max(0, (t-b)/(.45*(b-a)))))*math.exp(-3*max(0, (t-b)/(b-a)))
def sit_up(rig, legs, f0, n, a=.12, b=.62):
    """head leads, then ribs, then pelvis; hands take the weight; a small settle at the end"""
    pb = rig.pose.bones
    def rot(bn, x, y, z, f): m = rig.data.bones[bn].matrix_local.to_3x3(); pb[bn].rotation_euler = (m.inverted() @ Euler([math.radians(v) for v in (x, y, z)]).to_matrix() @ m).to_euler('XYZ', pb[bn].rotation_euler); pb[bn].keyframe_insert('rotation_euler', frame=f)
    hand = bpy.data.objects.new('Hand_L', None); rig.users_collection[0].objects.link(hand); hand.parent = rig; c = pb['fore.L'].constraints.new('IK'); c.target = hand; c.chain_count = 2; c.use_stretch = False
    el = bpy.data.objects.new('Elbow_L', None); rig.users_collection[0].objects.link(el); el.parent = rig; e0 = rig.data.bones['fore.L'].head_local; el.location = e0+Vector((.6, -.10, .05)); c.pole_target = el                 # elbow out to the side, never down into the bed
    def off(a_): c.pole_angle = a_; bpy.context.view_layer.update(); return -(pb['fore.L'].head-e0).dot(Vector((1, -.35, 0)))
    hand.location = rig.data.bones['hand.L'].head_local+Vector((.10, 0, .10)); c.pole_angle = min((math.radians(d) for d in range(-180, 180, 5)), key=off)
    handR = bpy.data.objects.new('Hand_R', None); rig.users_collection[0].objects.link(handR); handR.parent = rig; cr = pb['fore.R'].constraints.new('IK'); cr.target = handR; cr.chain_count = 2; cr.use_stretch = False; er = bpy.data.objects.new('Elbow_R', None); rig.users_collection[0].objects.link(er); er.parent = rig; er.location = Vector((-.9, -.05, 1.12)); cr.pole_target = er; handR.location = (-.33, BACK-.085, 1.0)
    def offr(a_): cr.pole_angle = a_; bpy.context.view_layer.update(); return pb['fore.R'].head.x+.35*pb['fore.R'].head.y
    cr.pole_angle = min((math.radians(d) for d in range(-180, 180, 5)), key=offr)                      # both arms rest beside him while he sleeps
    for i in range(n+1):
        f, t = f0+i, i/n; br = math.sin(2*math.pi*i/(80 if t < a else 38)); h, c, s, p = ease(t, a, b-.18), ease(t, a+.05, b-.06, .05), ease(t, a+.08, b, .06), ease(t, a+.12, b+.04, .05)
        rot('neck', -10+16*math.sin(math.pi*h)*.9+2*h, 0, 0, f); rot('head', -12+14*math.sin(math.pi*h)-2*h, 0, 14*ease(t, b+.06, b+.18)-26*ease(t, b+.22, .96), f)
        rot('chest', -4+.9*br+16*c, 0, 0, f); rot('spine', -2+20*s, 0, 0, f); rot('hips', 44*p, 0, 0, f)
        pb['hips'].location = rig.data.bones['hips'].matrix_local.to_3x3().inverted() @ Vector((0, -.062*p, -.02*p)); pb['hips'].keyframe_insert('location', frame=f)
        w1 = rig.data.bones['hand.R'].head_local; g = ease(t, a, a+.22); handR.location = Vector((-.33-.02*g, BACK-.085-.05*math.sin(math.pi*g), 1.00-.02*g+.10*g-.10*p)); handR.keyframe_insert('location', frame=f); rot('hand.R', -20*g, 0, 0, f)
        w0 = rig.data.bones['hand.L'].head_local; q = ease(t, a-.05, a+.16); hand.location = Vector((w0.x+.10+.05*q, BACK-.075-.03*math.sin(math.pi*q), w0.z+.06+.10*q-.10*p)); hand.keyframe_insert('location', frame=f); rot('hand.L', -38*q, 0, 0, f)
        for k in 'LR': legs.put(k, f, (.03*(1 if k == 'L' else -1), -.035, .035*p*(1 if k == 'L' else .4)), math.radians(-6))
if __name__ == '__main__':
    import numpy as np
    sc = bpy.context.scene; col = sc.collection; rig = bpy.data.objects['Rig']; root = bpy.data.objects.new('Man_Root', None); col.objects.link(root); rig.parent = root; bpy.context.view_layer.update(); L = Legs(rig, col); N = 84; sit_up(rig, L, 1, N); lie_down(root, .55, 0)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, .1, .44)); bpy.context.object.scale = (1.4, 2.1, .22)
    for o in bpy.data.objects:
        if o.name.startswith('PhoneProxy'): o.hide_render = True
    worst = {}; last = None; jump = 0
    for f in range(1, N+2, 3):
        sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
        for n in ('Hoodie', 'Jeans', 'Body'):
            e = bpy.data.objects[n].evaluated_get(dg); m = e.to_mesh(); v = np.empty(len(m.vertices)*3); m.vertices.foreach_get('co', v); z = (v.reshape(-1, 3) @ np.array(e.matrix_world.to_3x3()).T)[:, 2]+e.matrix_world.translation.z; e.to_mesh_clear(); worst[n] = min(worst.get(n, 9), z.min()-.55)
        h = (rig.matrix_world @ rig.pose.bones['head'].tail); jump = max(jump, 0 if last is None else (h-last).length/3); last = h.copy()
    print('MEASURE deepest below mattress top (cm):', {k: round(v*100, 1) for k, v in worst.items()}, 'left wrist', round(((rig.matrix_world @ rig.pose.bones['hand.L'].head).z-.55)*100, 1), '| head speed max %.1f mm/frame' % (jump*1e3))
    sc.render.engine = 'BLENDER_WORKBENCH'; sc.display.shading.show_cavity = True; sc.render.resolution_x, sc.render.resolution_y = 400, 300; sc.render.resolution_percentage = 100; c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); col.objects.link(c); sc.camera = c; c.data.lens = 45; c.location = (3.0, -1.6, 1.7); c.rotation_euler = (Vector((0, .05, .75))-c.location).to_track_quat('-Z', 'Y').to_euler()
    for i, f in enumerate((1, 20, 30, 38, 46, 54, 62, 72, 85)): sc.frame_set(f); sc.render.filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test', 'sit_%d.png' % i); bpy.ops.render.render(write_still=True)
    print('STRIP done')
