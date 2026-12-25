"""The man, his clothes, skin and phone for the film, taken from make_scene.py so both stay identical, plus eyelids."""
import bpy, os, sys, math, random
import numpy as np
from mathutils import Vector, Matrix
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D); sys.path[:0] = [D, R]
import house as HS, human as H, ghost as GH
def placeholders():
    """clay previews on the laptop: plain stand-ins for painted skin that only exists on Colab"""
    t = os.path.join(D, 'test', 'tx'); os.makedirs(t, exist_ok=True)
    G_ = {n: (.10, .09, .085) for n in ('gown', 'skirt', 'overskirt', 'ruffle1', 'ruffle2', 'ruffle3', 'strip')}; G_.update({n: (.58, .55, .48) for n in ('head', 'hands', 'forearm', 'eye')}, nail=(.3, .25, .2), lace=(.5, .45, .35), man_head=(.66, .48, .40), man_hands=(.66, .48, .40), man_forearm=(.66, .48, .40))
    for n, cc in G_.items():
        for s, c in (('_color.png' if n in ('skirt', 'overskirt', 'ruffle1', 'ruffle2', 'ruffle3', 'strip', 'lace') else '_color.jpg', cc), ('_rough.jpg', (.5,)*3), ('_height.png', (.5,)*3)):
            p = os.path.join(t, n+s)
            if not os.path.exists(p): i = bpy.data.images.new(n+s, 8, 8); i.pixels = [*c, 1]*64; i.file_format = 'PNG' if s.endswith('png') else 'JPEG'; i.filepath_raw = p; i.save(); bpy.data.images.remove(i)
    return t
def man(col, lights, messages=('ui_idle.png', 'ui_come.png')):
    """-> dict(rig, root, floor, phone, hand, screen_mix, screen_power, glow, face)"""
    src = open(os.path.join(R, 'make_scene.py'), encoding='utf8').read(); a = src.index('# ---------------------------------------------------------------- the man\n'); b = src.index('# ---------------------------------------------------------------- the ghost\n'); s = src[a:b]
    s = s.replace("append('man.blend', cM, ('PhoneProxy',))", "append(os.path.join('film', 'man_film.blend'), cM, ('PhoneProxy',))").replace("('ui_idle.png', 'ui_msg.png')", repr(messages))
    if not os.path.exists(os.path.join(GH.TX, 'man_head_color.jpg')): GH.TX = placeholders()
    def append(f, c, skip=()):
        with bpy.data.libraries.load(os.path.join(R, f)) as (p, q): q.objects = [o for o in p.objects if o not in skip]
        for o in q.objects: c.objects.link(o)
        return {o.name: o for o in q.objects}
    ns = dict(bpy=bpy, os=os, sys=sys, math=math, random=random, np=np, Vector=Vector, Matrix=Matrix, HS=HS, H=H, GH=GH, D=R, LITE=False, cM=col, cL=lights, append=append); exec(compile(s, 'make_scene.py(man)', 'exec'), ns)
    # jeans under the hoodie: what can never be seen is removed, the strip just above the hem is tucked in
    import bmesh; from mathutils.kdtree import KDTree
    jn, ho = bpy.data.objects['Jeans'], bpy.data.objects['Hoodie']; hv = [v.co for v in ho.data.vertices if abs(v.co.x) < .30 and v.co.z < 1.15]; hem = {}
    for c in hv: k = round(math.atan2(c.y-.02, c.x)/.26); hem[k] = min(hem.get(k, 9), c.z)
    bm = bmesh.new(); bm.from_mesh(jn.data); kill = []
    for v in bm.verts:
        h = hem.get(round(math.atan2(v.co.y-.02, v.co.x)/.26), 9); d = v.co.z-h
        if d > .085: kill.append(v)
        elif d > -.03 and h < 9: q = Vector((v.co.x, v.co.y-.02, 0)); v.co -= q.normalized()*.016*min(1, (d+.03)/.03)
    bmesh.ops.delete(bm, geom=kill, context='VERTS'); bm.to_mesh(jn.data); bm.free(); print('SET jeans: hidden points removed', len(kill), 'hem height %.2f' % min(hem.values()))
    face = bpy.data.objects['ManHead']; Z = np.load(os.path.join(R, 'man_work', 'body.npz')); lz = np.load(os.path.join(D, 'lids_small.npz')); P = Z['posed3'].copy(); P[lz['i']] += lz['d']; pg = np.floor(Z['uv3'].mean(1)).astype(int); ids = np.unique(Z['F3'][(pg[:, 0] <= 1) & np.isin(pg[:, 1], (0, 2))]); assert len(ids) == len(face.data.vertices), (len(ids), len(face.data.vertices))
    face.shape_key_add(name='Basis'); face.shape_key_add(name='Shut').data.foreach_set('co', P[ids].astype('f4').ravel()); fz = np.load(os.path.join(D, 'face_small.npz')); assert int(fz['n']) == len(ids)
    for nm in ('fear', 'agape'): q = Z['posed3'][ids].astype('f4'); q[fz[nm+'_i']] += fz[nm+'_d']; face.shape_key_add(name=nm.capitalize()).data.foreach_set('co', q.ravel())
    hs, hm = fz['hair'], GH.hair_mat('ManHair', .93, .35, .30, .40); fur = GH.strands('Man_FaceHair', hs, np.linspace(1, .22, hs.shape[1])*.000056, hm, col, None, ns['rig'], 1, ('head', 'head')); rd = np.select([fz['rad'] < .000035, fz['rad'] < .000045], [.000042, .000066], .000044); fur.data.attributes['rad'].data.foreach_set('value', (rd[:, None]*np.linspace(1, .22, hs.shape[1])).astype('f4').ravel()); fur.shape_key_add(name='Basis')      # lashes thick enough to be seen at film size
    for nm, d_ in (('Shut', fz['hair_shut']), ('Fear', np.repeat(fz['hair_fear'][:, None], hs.shape[1], 1)), ('Agape', np.repeat(fz['hair_agape'][:, None], hs.shape[1], 1))): fur.shape_key_add(name=nm).data.foreach_set('co', (hs+d_).astype('f4').ravel())
    eyes = []; rig_ = ns['rig']; look = bpy.data.objects.new('Man_Look', None); col.objects.link(look); look.empty_display_size = .04; em = GH.painted('ManEye', os.path.join('..', 'man_eye') if os.path.exists(os.path.join(GH.TX, '..', 'man_eye_color.jpg')) else 'eye', (-.5, .5), .5, .06, coat=1., view=(.75, .72, .68)); E_ = np.load(os.path.join(D, 'eyes_small.npz')); fw, up = Vector(E_['fw'][0]), Vector(E_['up'][0]); mid = Vector(E_['c'].mean(0))
    look.parent = rig_; look.parent_type = 'BONE'; look.parent_bone = 'head'; bpy.context.view_layer.update(); sd = up.cross(fw); base = rig_.matrix_world @ Matrix.Translation(mid) @ Matrix((sd, fw, up)).transposed().to_4x4(); look.matrix_world = base @ Matrix.Translation((0, 1.6, 0)); bpy.context.view_layer.update(); look['rest'] = look.location[:]; ax = [(rig_.matrix_world @ rig_.data.bones['head'].matrix_local).to_3x3().inverted() @ (rig_.matrix_world.to_3x3() @ v) for v in (sd, fw, up)]; look['side'], look['fwd'], look['upv'] = [a[:] for a in ax]
    for i, n in enumerate(('Body_EyeL', 'Body_EyeR')):
        old = bpy.data.objects[n]; bpy.data.objects.remove(old); o = GH.eyeball(n, .0121, em, col); s_ = bpy.data.objects.new('EyeSocket_'+n[-1], None); col.objects.link(s_); s_.empty_display_size = .01; s_.parent = rig_; s_.parent_type = 'BONE'; s_.parent_bone = 'head'; bpy.context.view_layer.update(); s_.matrix_world = rig_.matrix_world @ Matrix.Translation(Vector(E_['c'][i])); o.parent = s_; t = o.constraints.new('TRACK_TO'); t.target = look; t.track_axis = 'TRACK_Z'; t.up_axis = 'UP_Y'; t.use_target_z = True; eyes.append(o)
    for o in eyes:
        v = np.array([p.co[:] for p in o.data.vertices]); c = np.zeros(3); o.shape_key_add(name='Basis'); o.shape_key_add(name='Shut').data.foreach_set('co', ((c+(v-c)*.90)-[0, 0, .0030]).astype('f4').ravel())
    cords(col, ns['rig'], bpy.data.objects['Hoodie'])
    # skin at the very back of the skull is never seen under the hood: leave it out, so nothing can ever poke through
    R_ = (Z['V3'][ids]/float(Z['scale'])-np.array([0, 0, .046])); hide = (R_[:, 1] > .012) & (R_[:, 2] > 1.475); hide |= (R_[:, 1] > -.045) & (R_[:, 2] > 1.612); vg = face.vertex_groups.new(name='under_hood'); vg.add(np.nonzero(hide)[0].tolist(), 1, 'REPLACE'); mk = face.modifiers.new('UnderHood', 'MASK'); mk.vertex_group = 'under_hood'; mk.invert_vertex_group = True
    hold(ns['rig'], ns['hand']); import real
    out = dict(rig=ns['rig'], root=ns['root'], floor=ns['floor'], phone=ns['phone'], hand=ns['hand'], mix=ns['mx'].inputs[0], power=ns['pw'].outputs[0], glow=ns['pl'], face=face, fur=fur, eyes=eyes, look=look, grip=ns['GRIP'], light=ns['light'])
    for o in [face, fur]+eyes: o.data.shape_keys.key_blocks['Shut'].value = REST
    if real.ON: real.clothes(ns['rig']); real.hair(out, col); real.screen()
    return out
def hold(rig, hand):
    """a real grip (film/grip_solve.py): the phone lies in the hand, every finger bends round it and none goes into it"""
    from mathutils import Quaternion
    z = np.load(os.path.join(D, 'grip.npz')); bpy.context.view_layer.update(); hand.matrix_world = Matrix.Translation(rig.matrix_world.to_3x3() @ Vector(z['offw'].tolist())) @ hand.matrix_world
    for f in ('index', 'middle', 'ring', 'pinky'):
        for i in range(3): pb = rig.pose.bones['%s%d.R' % (f, i+1)]; q = Quaternion((1, 0, 0), math.radians(-z[f][i])) @ (Quaternion((0, 0, 1), math.radians(z[f][3])) if i == 0 else Quaternion()); pb.rotation_mode = 'XYZ'; pb.rotation_quaternion = q; pb.rotation_euler = q.to_euler('XYZ')          # both: later code switches every bone to XYZ
    bpy.context.view_layer.update()
def gaze(m, ks):
    """eye direction against the head: [(frame, right +/left -, up +/down -)] in degrees; eyes jump, they do not glide"""
    l = m['look']; r0, s, f_, u = (Vector(l[k]) for k in ('rest', 'side', 'fwd', 'upv')); last = None
    for f, h, v in ks:
        p = r0+s*1.6*math.tan(math.radians(h))+u*1.6*math.tan(math.radians(v))
        if last is not None: l.location = last; l.keyframe_insert('location', frame=f)
        l.location = p; l.keyframe_insert('location', frame=f+(2 if last is not None else 0)); last = p
    for c in l.animation_data.action.fcurves:
        for k in c.keyframe_points: k.interpolation = 'LINEAR'
def cling(o, pts, cloth):
    """each ring of the cord moves exactly like the cloth right behind it"""
    from mathutils.kdtree import KDTree
    kd = KDTree(len(cloth.data.vertices)); [kd.insert(v.co, v.index) for v in cloth.data.vertices]; kd.balance(); nm = [g.name for g in cloth.vertex_groups]; W = []
    for p in pts:
        w = {}
        for c, i, d in kd.find_n(p, 8):
            for g in cloth.data.vertices[i].groups: w[nm[g.group]] = w.get(nm[g.group], 0)+g.weight/(d+.004)
        t = sum(w.values()); W.append({k: v/t for k, v in w.items()})
    keys = sorted({k for w in W for k in w}); S = [[sum(W[min(max(i+j, 0), len(W)-1)].get(k, 0) for j in (-2, -1, 0, 1, 2))/5 for k in keys] for i in range(len(W))]
    for q, k in enumerate(keys):
        g = o.vertex_groups.new(name=k)
        for i in range(len(pts)):
            if S[i][q] > .001: g.add(list(range(i*8, i*8+8)), S[i][q], 'REPLACE')
def cords(col, rig, hoodie):
    """two drawstrings hanging from the neck of the hoodie"""
    from mathutils.bvhtree import BVHTree
    t = BVHTree.FromPolygons([v.co.copy() for v in hoodie.data.vertices], [p.vertices[:] for p in hoodie.data.polygons]); mt = HS.plain('Cord', (.30, .30, .29), .85); tip = HS.plain('CordTip', (.35, .35, .36), .3, .9); eye = HS.plain('CordEyelet', (.40, .40, .41), .30, .95)
    for s, ln in ((1, .205), (-1, .185)):
        P = []
        for i in range(26):
            q = i/25; x = s*(.040+.016*q+.004*math.sin(q*7+s)); z = 1.425-ln*q; h = t.ray_cast(Vector((x, -1, z)), Vector((0, 1, 0)))[0]
            if h: P.append(Vector((x, h.y-.0052, z)))
        c, nr = t.ray_cast(Vector((P[0].x, -1, P[0].z)), Vector((0, 1, 0)))[:2]; nr = -nr if nr.y > 0 else nr; e1 = nr.cross(Vector((0, 0, 1))).normalized(); e2 = nr.cross(e1); c = c+nr*.0008; W = [k*math.pi/4 for k in range(8)]          # a metal ring where the cord comes out of the cloth
        ring = [c+(e1*math.cos(w)+e2*math.sin(w))*.0058 for w in [k*math.pi/12 for k in range(24)]]; o = HS.mesh('CordEyelet_'+'LR'[s < 0], [p+((p-c).normalized()*math.cos(w)+nr*math.sin(w))*.0016 for p in ring for w in W], [(i*8+k, i*8+(k+1) % 8, (i+1) % 24*8+(k+1) % 8, (i+1) % 24*8+k) for i in range(24) for k in range(8)], eye, col, True, 0); cling(o, ring, hoodie); a = o.modifiers.new('A', 'ARMATURE'); a.object = rig; o.parent = rig
        for i, y in enumerate((.0085, .0040, .0010)): P[i].y += y
        for nm, pts, rd, m_ in (('Cord', P, .0027, mt), ('CordTip', [P[-1], P[-1]+(P[-1]-P[-2]).normalized()*.019], .0034, tip)):
            V, F = [], []
            for i, p in enumerate(pts):
                d = (pts[min(i+1, len(pts)-1)]-pts[max(i-1, 0)]).normalized(); a = d.cross(Vector((0, 1, 0))).normalized(); b = d.cross(a); V += [p+(a*math.cos(w)+b*math.sin(w))*rd for w in [k*math.pi/4 for k in range(8)]]
            for i in range(len(pts)-1): F += [(i*8+k, i*8+(k+1) % 8, i*8+8+(k+1) % 8, i*8+8+k) for k in range(8)]
            F += [tuple(range(7, -1, -1)), tuple(range(len(V)-8, len(V)))]; o = HS.mesh(nm+'_'+'LR'[s < 0], V, F, m_, col, True, 0); cling(o, pts, hoodie); a = o.modifiers.new('A', 'ARMATURE'); a.object = rig; o.parent = rig
def clear_shadow(n):
    """glass that lets lamps shine through it (a plain setting for this gets lost between Blender versions)"""
    s = n.out.inputs[0].links[0].from_socket; n.put(n.out.inputs[0], n('ShaderNodeMixShader', {0: n('ShaderNodeLightPath').outputs['Is Shadow Ray'], 1: s, 2: n('ShaderNodeBsdfTransparent').outputs[0]}).outputs[0])
REST = .20                                                                     # an awake, relaxed lid covers the upper rim of the iris
def lids(m, ks):
    """[(frame, 0 open .. 1 shut)]"""
    face_keys([m['face'], m['fur']]+m['eyes'], 'Shut', [(f, REST+(1-REST)*v) for f, v in ks])
def face_keys(objs, name, ks):
    for o in objs:
        k = o.data.shape_keys.key_blocks[name]
        for f, v in ks: k.value = v; k.keyframe_insert('value', frame=f)
        for c in o.data.shape_keys.animation_data.action.fcurves:
            for p in c.keyframe_points: p.interpolation = 'LINEAR'
def mood(m, fear=None, agape=None):
    """[(frame, 0..1)] for the frightened look and the dropped jaw"""
    if fear: face_keys([m['face'], m['fur']]+m.get('more', []), 'Fear', fear)
    if agape: face_keys([m['face'], m['fur']]+m.get('more', []), 'Agape', agape)
def step(sock, ks, mode='CONSTANT'):
    for f, v in ks: sock.default_value = v; sock.keyframe_insert('default_value', frame=f)
    for c in sock.id_data.animation_data.action.fcurves:
        for p in c.keyframe_points: p.interpolation = mode
def curve(o, path, ks, mode='LINEAR'):
    for f, v in ks: setattr(o, path, v); o.keyframe_insert(path, frame=f)
    for c in o.animation_data.action.fcurves:
        if c.data_path == path:
            for p in c.keyframe_points: p.interpolation = mode
def camera(sc, col, name, lens, fstop, ks, shake=.0012, seed=0, roll=0.):
    """ks: (frame, position, target, focus distance or None). Eased move, tiny hand-held drift, cut on the first frame"""
    c = bpy.data.cameras.new(name); o = bpy.data.objects.new(name, c); col.objects.link(o); c.lens = lens; c.clip_start = .02; c.clip_end = 80; c.dof.use_dof = True; c.dof.aperture_fstop = fstop; o.rotation_mode = 'QUATERNION'; q0 = None
    for f, p, t, d in ks:
        q = (Vector(t)-Vector(p)).to_track_quat('-Z', 'Y') @ Matrix.Rotation(math.radians(roll), 3, 'Z').to_quaternion(); q0 = q if q0 is None or q.dot(q0) >= 0 else -q; o.location = p; o.rotation_quaternion = q0; c.dof.focus_distance = d or (Vector(t)-Vector(p)).length; o.keyframe_insert('location', frame=f); o.keyframe_insert('rotation_quaternion', frame=f); c.dof.keyframe_insert('focus_distance', frame=f)
    for fc in o.animation_data.action.fcurves:
        if shake and fc.data_path == 'rotation_quaternion': n = fc.modifiers.new('NOISE'); n.scale = 34; n.strength = shake*2; n.phase = seed*13+31*fc.array_index; n.depth = 1
    sc.timeline_markers.new(name, frame=ks[0][0]).camera = o; return o

def show(col, ks):
    """[(frame, visible)] for everything in a collection that is meant to render: hidden things cost no render time"""
    for o in col.objects:
        if o.hide_render or o.type == 'EMPTY' or o.name.endswith('_src'): continue
        for f, v in ks: o.hide_render = not v; o.keyframe_insert('hide_render', frame=f)
def seal(sc):
    """the last thing before saving: this engine mode keeps glass transparent for lamps when newer Blenders open the file"""
    sc.render.engine = 'CYCLES'
    for m in bpy.data.materials:
        if m.use_nodes and any(n.type in ('BSDF_TRANSPARENT', 'BSDF_GLASS') for n in m.node_tree.nodes): m.shadow_method = 'HASHED'; m.cycles.use_transparent_shadow = True
def ghost(col):
    if not os.path.exists(os.path.join(GH.TX, 'head_color.jpg')): GH.TX = placeholders()
    g = GH.make(col); import real; real.ghost_hair() if real.ON else None; g['look'].parent = None; g['pb'] = g['rig'].pose.bones
    for b in g['pb']: b.rotation_mode = 'XYZ'
    return g
def grot(g, bone, i, ks, mode='LINEAR'):
    b = g['pb'][bone]
    for f, d in ks: b.rotation_euler[i] = math.radians(d); b.keyframe_insert('rotation_euler', index=i, frame=f)
    for c in g['rig'].animation_data.action.fcurves:
        if c.data_path == 'pose.bones["%s"].rotation_euler' % bone and c.array_index == i:
            for p in c.keyframe_points: p.interpolation = mode
