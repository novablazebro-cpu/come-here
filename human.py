"""Loads the CC0 base body, builds a skeleton (fingers included), and provides pose helpers.
The man faces -Y; his right hand is on the -X side. Units: metres."""
import bpy, os, glob, math, heapq
import numpy as np
from mathutils import Vector, Matrix, Quaternion
D = os.path.dirname(os.path.abspath(__file__))
SCALE = 1.78/1.690                                        # body height 1.78 m


def load_body(col, level=1, name='Body'):
    B = glob.glob(D+'/human/*/human_base_meshes_bundle.blend')[0]
    with bpy.data.libraries.load(B) as (s, d): d.objects = ['GEO-body_male_realistic', 'GEO-body_male_realistic.eye.L', 'GEO-body_male_realistic.eye.R']
    b, eL, eR = d.objects
    for o in (b, eL, eR): col.objects.link(o)
    b.modifiers[0].levels = b.modifiers[0].render_levels = level
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
    off = Matrix.Scale(SCALE, 4) @ Matrix.Translation((2.26, 0, .006))
    out = []
    for o, n in ((b, name), (eL, name+'_EyeL'), (eR, name+'_EyeR')):
        e = o.evaluated_get(dg); me = bpy.data.meshes.new_from_object(e); me.transform(off @ o.matrix_world); me.name = n
        q = bpy.data.objects.new(n, me); col.objects.link(q); out.append(q)
        for p in me.polygons: p.use_smooth = True
    for o in (b, eL, eR): bpy.data.objects.remove(o)
    return out


def finger_joints(me):
    """Finds the five fingertips of the +X hand by geodesic distance, then walks back along each finger."""
    V = np.empty(len(me.vertices)*3); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3)
    sel = (V[:, 0] > .34*SCALE) & (V[:, 2] < .90*SCALE)
    adj = {}
    for e in me.edges:
        a, b = e.vertices
        if sel[a] and sel[b]:
            w = float(np.linalg.norm(V[a]-V[b])); adj.setdefault(a, []).append((b, w)); adj.setdefault(b, []).append((a, w))
    def dist(src):
        d = {s: 0. for s in src}; h = [(0., s) for s in src]; heapq.heapify(h)
        while h:
            c, v = heapq.heappop(h)
            if c > d[v]: continue
            for u, w in adj[v]:
                if c+w < d.get(u, 9): d[u] = c+w; heapq.heappush(h, (c+w, u))
        return d
    wrist = [i for i in adj if V[i][2] > .872*SCALE]; d0 = dist(wrist)
    # fingertips: farthest vertices, keeping a distance between picks (over the surface)
    tips = []; pool = sorted(d0, key=lambda i: -d0[i])
    for i in pool:
        if all(dist([i]).get(t, 9) > .055 for t in tips): tips.append(i)
        if len(tips) == 5: break
    res = []
    for t in tips:
        dt = dist([t]); pts = []
        for r in (.008, .026, .050, .078):
            ring = [i for i, x in dt.items() if abs(x-r) < .006]; pts.append(V[ring].mean(0))
        res.append(pts)
    return res, V


def build_rig(body, col, name='Rig'):
    S = SCALE; me = body.data; F, V = finger_joints(me)
    # thumb = the finger whose tip is highest (it points forward and sits up on the hand in the rest pose)
    F = sorted(F, key=lambda f: -f[3][2]); thumb = min(F, key=lambda f: -(f[0][2])); rest = [f for f in F if f is not thumb]; rest.sort(key=lambda f: f[0][1])
    names = dict(zip(('thumb', 'index', 'middle', 'ring', 'pinky'), [thumb]+rest))
    ad = bpy.data.armatures.new(name); rig = bpy.data.objects.new(name, ad); col.objects.link(rig)
    bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT')
    P = lambda *p: Vector(p)*S
    def bone(n, h, t, par=None, con=False, z=None, deform=True):
        b = ad.edit_bones.new(n); b.head, b.tail = h, t; b.parent = ad.edit_bones[par] if par else None; b.use_connect = con; b.use_deform = deform
        b.align_roll(z if z else Vector((0, 1, 0))); return b
    bone('hips', P(0, .02, .90), P(0, .015, 1.03)); bone('spine', P(0, .015, 1.03), P(0, .02, 1.18), 'hips', True); bone('chest', P(0, .02, 1.18), P(0, .045, 1.40), 'spine', True)
    bone('neck', P(0, .045, 1.40), P(0, .012, 1.50), 'chest', True); bone('head', P(0, .012, 1.50), P(0, 0, 1.69), 'neck', True)
    for s, k in ((1, 'L'), (-1, 'R')):
        m = lambda v: Vector((s*v[0], v[1], v[2])); X = lambda *p: m(P(*p))
        bone('clav.'+k, X(.02, .02, 1.385), X(.170, .035, 1.350), 'chest'); bone('arm.'+k, X(.180, .035, 1.335), X(.312, .022, 1.078), 'clav.'+k); bone('fore.'+k, X(.312, .022, 1.078), X(.378, -.055, .868), 'arm.'+k, True)
        mid = m(names['middle'][3]); w = X(.378, -.055, .868)
        # back-of-hand normal: across the knuckles x along the hand, pointing outward (away from the thigh)
        kn = m(names['index'][3])-m(names['pinky'][3]); up = kn.cross(mid-w).normalized()
        if up.x*s < 0: up = -up
        bone('hand.'+k, w, w+(mid-w)*.92, 'fore.'+k, True, up)
        for f, p in names.items():
            q = [m(x) for x in p]; par = 'hand.'+k
            if f == 'thumb': q[3] = q[2]+(w+(mid-w)*.25-q[2])*.55
            ax = (q[0]-q[3]).normalized(); z = up if f != 'thumb' else (kn*(-1)).cross(ax).normalized()
            if f == 'thumb' and z.dot(up) < 0: z = -z
            tip = q[0]+(q[0]-q[1]).normalized()*.010
            for i, (a, b) in enumerate(((q[3], q[2]), (q[2], q[1]), (q[1], tip))): bone('%s%d.%s' % (f, i+1, k), a, b, par, i > 0, z); par = '%s%d.%s' % (f, i+1, k)
        bone('thigh.'+k, X(.092, .015, .885), X(.128, .005, .455), 'hips'); bone('shin.'+k, X(.128, .005, .455), X(.152, .055, .085), 'thigh.'+k, True); bone('foot.'+k, X(.152, .055, .085), X(.175, -.085, .018), 'shin.'+k, True)
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT'); body.select_set(True); rig.select_set(True); bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    bad = sum(1 for v in body.data.vertices if sum(g.weight for g in v.groups) < .01); print('RIG bones', len(ad.bones), 'unweighted verts', bad, 'of', len(body.data.vertices))
    return rig


def aim(rig, bone, target, z=None):
    """Point a pose bone (armature space) at a target; z = wanted local Z axis (roll)."""
    bpy.context.view_layer.update(); pb = rig.pose.bones[bone]; h = pb.head.copy(); y = (Vector(target)-h).normalized()
    if z is None:                                         # minimal twist: carry the current axes along
        q = (pb.tail-pb.head).normalized().rotation_difference(y); R = q.to_matrix() @ pb.matrix.to_3x3()
    else: z = (Vector(z)-y*y.dot(Vector(z))).normalized(); R = Matrix((y.cross(z), y, z)).transposed()
    R.normalize(); pb.matrix = Matrix.Translation(h) @ R.to_4x4(); bpy.context.view_layer.update()

def ik(rig, side, wrist, pole):
    """Two-bone solve for an arm: puts the wrist on target with the elbow towards `pole`."""
    bpy.context.view_layer.update(); a, f = rig.pose.bones['arm.'+side], rig.pose.bones['fore.'+side]; S = a.head.copy(); W = Vector(wrist); l1, l2 = a.length, f.length
    d = W-S; L = min(d.length, (l1+l2)*.999); u = d.normalized(); c = (l1*l1+L*L-l2*l2)/(2*l1*L); p = (Vector(pole)-u*u.dot(Vector(pole))).normalized()
    E = S+u*l1*c+p*l1*math.sqrt(max(0, 1-c*c)); aim(rig, 'arm.'+side, E); aim(rig, 'fore.'+side, S+u*L); return E

def curl(rig, side, finger, angles, spread=0.):
    """Bend a finger towards the palm; angles in degrees for its three joints."""
    for i, a in enumerate(angles):
        pb = rig.pose.bones['%s%d.%s' % (finger, i+1, side)]; pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = Quaternion((1, 0, 0), math.radians(-a)) @ (Quaternion((0, 0, 1), math.radians(spread)) if i == 0 else Quaternion())
    bpy.context.view_layer.update()

def turn(rig, bone, axis, deg):
    """Rotate a pose bone about an armature-space axis through its head."""
    bpy.context.view_layer.update(); pb = rig.pose.bones[bone]; h = Matrix.Translation(pb.head); pb.matrix = h @ Matrix.Rotation(math.radians(deg), 4, axis) @ h.inverted() @ pb.matrix; bpy.context.view_layer.update()

# ---------------------------------------------------------------- the phone's place in the hand
PHONE_C = Vector((-.055, -.375, 1.245)); PHONE_N = Vector((.06, .60, .80)).normalized()      # centre; screen normal towards his eyes
PHONE_U = (Vector((0, -.80, .60))-PHONE_N*PHONE_N.dot(Vector((0, -.80, .60)))).normalized()     # towards the top of the phone
PHONE_X = PHONE_U.cross(PHONE_N).normalized()                                                # screen right, as he sees it

def pose_man(rig):
    turn(rig, 'spine', 'X', 2); turn(rig, 'chest', 'X', 4); turn(rig, 'neck', 'X', 12); turn(rig, 'head', 'X', 12)
    for s, k in ((1, 'L'), (-1, 'R')):
        turn(rig, 'thigh.'+k, 'Y', 4.0*s); turn(rig, 'foot.'+k, 'Y', -2*s)
    turn(rig, 'thigh.L', 'X', 5); turn(rig, 'shin.L', 'X', 3); turn(rig, 'foot.L', 'X', -8)
    h = (PHONE_U*.62-PHONE_X*.78).normalized()                                              # wrist -> knuckles: up and across the back of the phone
    W = PHONE_C-h*.108-PHONE_N*.030-PHONE_U*.022
    ik(rig, 'R', W, (-.55, .25, -1)); aim(rig, 'hand.R', W+h, -PHONE_N)
    curl(rig, 'R', 'index', (8, 38, 30), -4); curl(rig, 'R', 'middle', (12, 46, 34)); curl(rig, 'R', 'ring', (16, 50, 36), 3); curl(rig, 'R', 'pinky', (22, 52, 36), 7)
    S = rig.pose.bones['arm.L'].head; ik(rig, 'L', S+Vector((.075, -.03, -.50)), (.3, 1, 0))
    for f, a in (('index', (14, 18, 10)), ('middle', (18, 22, 12)), ('ring', (22, 24, 12)), ('pinky', (24, 24, 12)), ('thumb', (4, 8, 8))): curl(rig, 'L', f, a)


def shots(tag, views, res=(800, 800)):
    sc = bpy.context.scene; sc.render.engine = 'BLENDER_WORKBENCH'; sh = sc.display.shading; sh.light = 'STUDIO'; sh.show_cavity = True; sh.cavity_type = 'BOTH'; sh.color_type = 'OBJECT'
    c = bpy.data.objects.new('vc', bpy.data.cameras.new('vc')); sc.collection.objects.link(c); sc.camera = c; c.data.type = 'ORTHO'; sc.render.resolution_x, sc.render.resolution_y = res
    for n, d, t, s in views:
        c.data.ortho_scale = s; d = Vector(d); c.location = Vector(t)+d*3; c.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); sc.render.filepath = os.path.join(D, 'renders', '%s_%s.png' % (tag, n)); bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(c)

def phone_proxy(col):
    bpy.ops.mesh.primitive_cube_add(size=1); o = bpy.context.object; o.name = 'PhoneProxy'
    o.matrix_world = Matrix.Translation(PHONE_C) @ Matrix((PHONE_X, PHONE_U, PHONE_N)).transposed().to_4x4() @ Matrix.Diagonal((.0715, .147, .0078, 1)); o.color = (.05, .05, .06, 1); return o


if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True); col = bpy.context.scene.collection
    body, eL, eR = load_body(col); rig = build_rig(body, col); pose_man(rig); phone_proxy(col); body.color = (.75, .62, .55, 1)
    shots('pose', [('front', (0, -1, 0), (0, 0, .9), 1.95), ('side', (-1, 0, 0), (0, 0, .9), 1.95), ('hand_his_view', PHONE_N, PHONE_C, .30), ('hand_back', (.2, -1, -.15), PHONE_C, .30)])
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(D, 'human_posed.blend'))
