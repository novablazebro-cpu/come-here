"""The man's motion for the short film (24 fps). He faces -Y in rest; the rig's rest pose is standing with the phone up.
Test:  blender -b ../man.blend --python anim_man.py -- walk     -> strip of clay pictures + measured foot slide"""
import bpy, math, os, sys
from mathutils import Vector, Matrix, Euler
FPS = 24
smooth = lambda x: (lambda t: t*t*(3-2*t))(min(1., max(0., x)))

class Legs:
    """each ankle follows a target, so a planted foot is planted by construction"""
    def __init__(s, rig, col):
        s.rig = rig; s.T = {}; s.rest = {}; pb = rig.pose.bones; bpy.context.view_layer.update()
        for n in pb: n.rotation_mode = 'XYZ'
        for k in 'LR':
            b = rig.data.bones['foot.'+k]; m = b.matrix_local.copy(); ball = b.tail_local.copy(); t = bpy.data.objects.new('Foot_'+k, None); col.objects.link(t); t.empty_display_size = .08; t.rotation_mode = 'QUATERNION'; t.parent = rig.parent; s.T[k] = t; s.rest[k] = (m, ball)
            pole = bpy.data.objects.new('Knee_'+k, None); col.objects.link(pole); pole.parent = rig; pole.parent_type = 'BONE'; pole.parent_bone = 'hips'; bpy.context.view_layer.update(); kn = rig.data.bones['shin.'+k].head_local; pole.matrix_world = rig.matrix_world @ Matrix.Translation(kn+Vector((0, -.8, 0)))
            c = pb['shin.'+k].constraints.new('IK'); c.target = t; c.pole_target = pole; c.chain_count = 2; c.use_stretch = False
            s.put(k, 1, (0, 0, 0)); s.fit(c, k); r = pb['foot.'+k].constraints.new('COPY_ROTATION'); r.target = t
    def fit(s, c, k):
        """the knee angle that leaves the standing pose unchanged, found by measuring"""
        def err(a): c.pole_angle = a; bpy.context.view_layer.update(); return sum((s.rig.pose.bones[n].matrix.to_3x3().col[i]-s.rig.data.bones[n].matrix_local.to_3x3().col[i]).length for n in ('thigh.'+k, 'shin.'+k) for i in range(3))
        a = min((math.radians(d) for d in range(-180, 180, 10)), key=err); w = math.radians(10)
        for _ in range(12): a = min((a-w, a, a+w), key=err); w *= .5
        print('MEASURE knee', k, 'angle %.1f, standing pose error %.4f' % (math.degrees(a), err(a)))
    def put(s, k, f, d, pitch=0., lift=0., yaw=0.):
        """ankle for a foot whose ball is moved by d from rest; pitch > 0 lifts the heel round the ball"""
        m, ball = s.rest[k]; R = Matrix.Rotation(yaw, 4, 'Z') @ Matrix.Rotation(pitch, 4, 'X'); M = Matrix.Translation(ball+Vector(d)+Vector((0, 0, lift))) @ R @ Matrix.Translation(-ball) @ m; t = s.T[k]; t.location = M.translation; t.rotation_quaternion = M.to_quaternion(); t.keyframe_insert('location', frame=f); t.keyframe_insert('rotation_quaternion', frame=f)

def walk(rig, legs, f0, n, step=.46, cyc=31, y0=0., start=.0):
    """n frames of a slow, careful walk along -Y. Returns the last body position."""
    v = 2*step/cyc; pb = rig.pose.bones; st = .64; hb = rig.data.bones['hips'].matrix_local.to_3x3().inverted()
    def rot(b, x=0, y=0, z=0, f=0): m = rig.data.bones[b].matrix_local.to_3x3(); q = m.inverted() @ Euler([math.radians(a) for a in (x, y, z)]).to_matrix() @ m; pb[b].rotation_euler = q.to_euler('XYZ', pb[b].rotation_euler); pb[b].keyframe_insert('rotation_euler', frame=f)
    for i in range(n+1):
        f = f0+i; body = -v*i; ph = i/cyc+start
        for k, o in (('L', 0.), ('R', .5)):
            u = ph+o; c = math.floor(u); p = u-c; contact = -v*cyc*(c-start-o)-step*st; nxt = contact-v*cyc           # ball position on the ground
            if p < st: y, lift = contact, 0.; pitch = math.radians(-13)*(1-smooth(p/.09))+math.radians(34)*smooth((p-.40)/(st-.40))
            else: q = (p-st)/(1-st); y = contact+(nxt-contact)*smooth(q); lift = .045*math.sin(math.pi*q)**1.2; pitch = math.radians(34)*(1-smooth(q/.62))-math.radians(13)*smooth((q-.55)/.45)
            lift += .215*math.sin(max(0, -pitch)); legs.put(k, f, (0, y, 0), pitch, lift)          # toes up: the heel stays on the ground
        w = 2*math.pi*ph; bob = -.030-.012*math.cos(2*w+.5); sway = .017*math.sin(w+.35)
        pb['hips'].location = hb @ Vector((sway, body, bob)); pb['hips'].keyframe_insert('location', frame=f)
        rot('hips', 3, 1.6*math.sin(w+.2), 4.5*math.cos(w), f); rot('spine', 2+.8*math.cos(2*w), -1.2*math.sin(w), -3*math.cos(w), f); rot('chest', 1, -.6*math.sin(w), -5*math.cos(w), f); rot('neck', -3, 0, 2*math.cos(w), f); rot('head', -6-.6*math.cos(2*w+1), 0, 1.5*math.cos(w), f)
        rot('arm.L', 15*math.cos(w+math.pi)*.8, 0, 0, f); rot('fore.L', -7+6*math.cos(w+math.pi-.5), 0, 0, f)
    for o in [rig]+list(legs.T.values()):
        for c in o.animation_data.action.fcurves:
            for k in c.keyframe_points: k.interpolation = 'LINEAR'
    return -v*n

def measure(rig, legs, f0, n):
    """how far each planted sole moves per frame, how well the ankle reaches its target, how straight the knee gets"""
    sc = bpy.context.scene; prev = {}; slide = miss = 0.; knee = 180.; low = 9.; jump = 0.; last = None
    for f in range(f0, f0+n+1):
        sc.frame_set(f); bpy.context.view_layer.update()
        for k in 'LR':
            b = rig.pose.bones['foot.'+k]; ball = rig.matrix_world @ b.tail; miss = max(miss, (rig.matrix_world @ b.head-legs.T[k].matrix_world.translation).length); low = min(low, ball.z-legs.rest[k][1].z-rig.matrix_world.translation.z)
            a, c = rig.pose.bones['thigh.'+k], rig.pose.bones['shin.'+k]; knee = min(knee, math.degrees((-a.vector).angle(c.vector)))
            if k in prev and max(ball.z, prev[k].z)-legs.rest[k][1].z-rig.matrix_world.translation.z < .001: slide = max(slide, (ball.xy-prev[k].xy).length)
            prev[k] = ball.copy()
        h = rig.pose.bones['head'].tail.copy()
        if last is not None: jump = max(jump, (h-last).length)
        last = h
    print('MEASURE planted foot slide %.1f mm/frame | ankle off target %.1f mm | tightest knee %.0f deg | lowest ball %.1f mm | head travel max %.1f mm/frame' % (slide*1e3, miss*1e3, knee, low*1e3, jump*1e3))

if __name__ == '__main__' and '--' in sys.argv:
    sc = bpy.context.scene; rig = bpy.data.objects['Rig']; root = bpy.data.objects.new('Man_Root', None); sc.collection.objects.link(root); rig.parent = root; bpy.context.view_layer.update(); L = Legs(rig, sc.collection); N = 48; walk(rig, L, 1, N); measure(rig, L, 1, N)
    [setattr(o, 'hide_render', True) for o in bpy.data.objects if o.name.startswith('PhoneProxy')]; sc.render.engine = 'BLENDER_WORKBENCH'; sc.display.shading.light = 'STUDIO'; sc.display.shading.show_cavity = True; sc.render.resolution_x, sc.render.resolution_y = 300, 420; sc.render.resolution_percentage = 100
    c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(c); sc.camera = c; c.data.type = 'ORTHO'; c.data.ortho_scale = 2.05; c.rotation_euler = (math.pi/2, 0, -math.pi/2)
    for i, f in enumerate(range(1, 32, 4)): sc.frame_set(f); c.location = (-5, rig.pose.bones['hips'].head.y, .90); sc.render.filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test', 'walk_%d.png' % i); bpy.ops.render.render(write_still=True)
    print('STRIP done')
