"""Dresses the posed man: hoodie (hood up), jeans, shoes. Folds come from Blender's cloth solver.
blender -b --python clothes.py  -> man.blend"""
import bpy, bmesh, os, sys, math, time
import numpy as np
from mathutils import Vector, Matrix, kdtree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human as H
D = H.D
sm = lambda a, b, x: (lambda t: t*t*(3-2*t))(min(1, max(0, (x-a)/(b-a))))

bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; col = sc.collection
body, eL, eR = H.load_body(col); rig = H.build_rig(body, col)
restM = {b.name: b.matrix_local.copy() for b in rig.data.bones}
H.pose_man(rig); bpy.context.view_layer.update()
headM = rig.pose.bones['head'].matrix @ restM['head'].inverted()
# freeze the pose as the new rest pose
dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(body.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
vg = [g.name for g in body.vertex_groups]; body.modifiers.clear(); body.data = me; body.parent = None
for e in (eL, eR): e.data.transform(headM)
bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='POSE'); bpy.ops.pose.armature_apply(); bpy.ops.object.mode_set(mode='OBJECT')
names = {g.index: g.name for g in body.vertex_groups}
W = [{names[g.group]: g.weight for g in v.groups} for v in body.data.vertices]
co = [v.co.copy() for v in body.data.vertices]
KD = kdtree.KDTree(len(co)); [KD.insert(c, i) for i, c in enumerate(co)]; KD.balance()
part = lambda i, *ks: sum(w for n, w in W[i].items() if any(n.startswith(k) for k in ks))
FING = ('hand', 'thumb', 'index', 'middle', 'ring', 'pinky')

def piece(name, keep, offset, smooth_it):
    """copy the body faces whose vertices pass `keep`, push them out and smooth the anatomy away"""
    bm = bmesh.new(); bm.from_mesh(body.data); bm.verts.ensure_lookup_table(); lay = bm.verts.layers.int.new('src')
    for v in bm.verts: v[lay] = v.index
    ok = [keep(i) for i in range(len(bm.verts))]
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not all(ok[v.index] for v in f.verts)], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS'); bm.normal_update()
    off = {v: offset(v[lay], v.co) for v in bm.verts}; n = {v: v.normal.copy() for v in bm.verts}
    for v in bm.verts: v.co += n[v]*off[v]
    for _ in range(smooth_it): bmesh.ops.smooth_vert(bm, verts=[v for v in bm.verts if not v.is_boundary], factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    for _ in range(8):                                        # tidy the cut edges
        for v in [v for v in bm.verts if v.is_boundary]:
            nb = [e.other_vert(v).co for e in v.link_edges if e.is_boundary]
            if len(nb) == 2: v.co = v.co*.5+(nb[0]+nb[1])*.25
    # never let smoothing pull the cloth inside the skin
    for v in bm.verts:
        c, i, d = KD.find(v.co); nn = body.data.vertices[i].normal; h = (v.co-c).dot(nn)
        if h < .006: v.co += nn*(.006-h)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new(name, me); col.objects.link(o); [setattr(p, 'use_smooth', True) for p in me.polygons]; return o

def skin_weights(o, fn=None):
    for g in vg: o.vertex_groups.new(name=g)
    for v in o.data.vertices:
        w = fn(v.co) if fn else W[KD.find(v.co)[1]]
        for g, x in w.items():
            if x > .01: o.vertex_groups[g].add([v.index], x, 'REPLACE')

def edge_rows(o, rows):
    """vertices within `rows` steps of an open border, with the row number"""
    bm = bmesh.new(); bm.from_mesh(o.data); lvl = {v.index: 0 for v in bm.verts if v.is_boundary}; bm.verts.ensure_lookup_table(); cur = list(lvl)
    for r in range(1, rows+1):
        nx = []
        for i in cur:
            for e in bm.verts[i].link_edges:
                j = e.other_vert(bm.verts[i]).index
                if j not in lvl: lvl[j] = r; nx.append(j)
        cur = nx
    bm.free(); return lvl

def simulate(o, grow, steps, pin, bend=.10, gap=.005, sag=.5, seed=1):
    """Position-based cloth: every edge wants to be `grow` longer than its pattern, so the extra fabric buckles into folds.
    Corrections are averaged, so unlike a force-based solver it cannot blow up."""
    t0 = time.time(); me = o.data; n = len(me.vertices); X = np.empty(n*3); me.vertices.foreach_get('co', X); X = X.reshape(-1, 3); X0 = X.copy()
    E = np.array([e.vertices[:] for e in me.edges]); bm = bmesh.new(); bm.from_mesh(me); B, S = [], []
    for f in bm.faces:
        v = [q.index for q in f.verts]
        if len(v) == 4: S += [(v[0], v[2]), (v[1], v[3])]
    for v in bm.verts:                                            # bending: distance to the vertex straight across
        nb = [e.other_vert(v) for e in v.link_edges]
        for a in range(len(nb)):
            for b in range(a+1, len(nb)):
                if (nb[a].co-v.co).normalized().dot((nb[b].co-v.co).normalized()) < -.8: B.append((nb[a].index, nb[b].index))
    bm.free(); S, B = np.array(S), np.array(B); L = lambda P: np.linalg.norm(X0[P[:, 0]]-X0[P[:, 1]], axis=1)*(1+grow); sets = [(E, L(E), 1.), (S, L(S), .35), (B, L(B), bend)]
    w = np.ones(n)
    for k, q in pin.items(): w[k] = 1-q
    deg = [np.maximum(np.bincount(P.ravel(), minlength=n), 1) for P, _, _ in sets]; rng = np.random.default_rng(seed); V = np.zeros_like(X); BN = np.array([v.normal[:] for v in body.data.vertices]); BC = np.array(co)
    nrm = np.array([v.normal[:] for v in me.vertices]); X += nrm*(rng.normal(size=n)*.0012*w)[:, None]
    for st in range(steps):
        Y = X.copy(); V *= .90; X = X+(V+np.array([0, 0, -.00016*sag]))*w[:, None]
        for it in range(10):
            for (P, l, k), dg_ in zip(sets, deg):
                d = X[P[:, 1]]-X[P[:, 0]]; r = np.maximum(np.linalg.norm(d, axis=1), 1e-9); c = d*(k*.5*(r-l)/r)[:, None]
                X += np.stack([np.bincount(P[:, 0], c[:, a], n)-np.bincount(P[:, 1], c[:, a], n) for a in range(3)], 1)/dg_[:, None]*1.6*w[:, None]
        idx = np.array([KD.find(x)[1] for x in X]); h = ((X-BC[idx])*BN[idx]).sum(1); push = np.clip(gap-h, 0, .02); X += BN[idx]*(push*np.minimum(1, w*3))[:, None]
        V = np.clip(X-Y, -.012, .012)
    me.vertices.foreach_set('co', X.ravel()); me.update(); mv = np.linalg.norm(X-X0, axis=1); print('SIM %s %d verts %.0f s, move mean %.3f max %.3f m' % (o.name, n, time.time()-t0, mv.mean(), mv.max()), flush=True)

# ---------------------------------------------------------------- jeans
def jeans_off(i, c): return .017+.012*sm(.55, .15, c.z)+.014*sm(.78, .88, c.z)*(1-sm(.98, 1.04, c.z))
jeans = piece('Jeans', lambda i: part(i, *FING, 'arm', 'fore') < .3 and .095 < co[i].z < .945 and part(i, 'foot') < .75, jeans_off, 40)
lv = edge_rows(jeans, 3); pin = {i: (1. if jeans.data.vertices[i].co.z > .6 else .25)*(1-r*.3) for i, r in lv.items()}
simulate(jeans, .05, 45, pin, .12)
# ---------------------------------------------------------------- hoodie body and sleeves
def hood_off(i, c):
    a = part(i, 'arm', 'fore'); return .034-.010*a+.010*sm(1.0, 1.15, c.z)*(1-sm(1.25, 1.42, c.z))*(1-a)
hoodie = piece('Hoodie', lambda i: part(i, *FING) < .35 and part(i, 'head') < .35 and co[i].z > .885, hood_off, 22)
lv = edge_rows(hoodie, 5); me = hoodie.data; pin = {}
for i, r in lv.items():                                         # ribbed hem and cuffs sit close to the body, the cloth above puffs over them
    v = me.vertices[i]; k = KD.find(v.co)[1]; trunk = v.co.z < 1.0 and part(k, 'arm', 'fore') < .3
    if trunk: v.co.z = .868+.013*r                              # level hem
    c, k, d_ = KD.find(v.co); n = body.data.vertices[k].normal
    if trunk: v.co += Vector((v.co.x, v.co.y, 0)).normalized()*.004
    elif v.co.z < 1.40: v.co = c+n*(.013+.0035*r)
    pin[i] = 1. if r < 4 else .5
simulate(hoodie, .075, 55, pin, .10, .006, .8)
# ---------------------------------------------------------------- hood (pulled up)
def hood_mesh(nz=46, ns=61):
    V, F, U = [], [], []; zc, zt = 1.668, 1.830; z0 = 1.440
    for a in range(nz):
        q = a/(nz-1); z = z0+(zt-z0)*(1-(1-q)**1.35)
        top = math.sqrt(max(0, 1-(max(0, z-zc)/(zt-zc))**3.0)); f = sm(z0, 1.60, z)
        w = (.150*(1-f)+.116*f)*max(top, .02); yb = (.140*(1-f)+.150*f)*(.55+.45*top); yf = -(.060*(1-f)+.112*f); yc = .015
        for b in range(ns):
            s = -1+2*b/(ns-1); k = abs(s)
            if k < .6: an = k/.6*math.pi/2; x, y = w*math.sin(an)**.9, yc+(yb-yc)*math.cos(an)**.85
            else: e = (k-.6)/.4; x, y = w*(1-.13*e*e), yc+(yf-yc)*e
            p = Vector((math.copysign(x, s) if s else 0, y+.012, z)); g = sm(1.45, 1.60, z); V.append(p.lerp(headM @ p, g)); U.append((b/(ns-1)*.7, q*.55))
    for a in range(nz-1):
        for b in range(ns-1): i = a*ns+b; F.append((i, i+1, i+ns+1, i+ns))
    me = bpy.data.meshes.new('Hood'); me.from_pydata(V, [], F); uv = me.uv_layers.new(name='UVMap')
    for p in me.polygons:
        p.use_smooth = True
        for li, vi in zip(p.loop_indices, p.vertices): uv.data[li].uv = U[vi]
    o = bpy.data.objects.new('Hood', me); col.objects.link(o); return o, nz, ns
hood, nz, ns = hood_mesh(); pin = {}
for a in range(nz):
    for b in range(ns):
        i = a*ns+b
        if a < 2: pin[i] = 1.
        elif b in (0, ns-1): pin[i] = .55                         # the hem of the opening keeps its arch
        elif a > nz-4: pin[i] = .25
simulate(hood, .05, 40, pin, .14, .008, .8)
# ---------------------------------------------------------------- shoes
def shoe(side, k):
    idx = [i for i in range(len(co)) if W[i].get('foot.'+k, 0) > .25 or (W[i].get('shin.'+k, 0) > .3 and co[i].z < .135)]
    bm = bmesh.new(); [bm.verts.new(co[i]+body.data.vertices[i].normal*.009) for i in idx]; bmesh.ops.convex_hull(bm, input=bm.verts); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    me = bpy.data.meshes.new('Shoe.'+k); bm.to_mesh(me); lo = min(v.co.z for v in me.vertices); bm.free(); o = bpy.data.objects.new('Shoe.'+k, me); col.objects.link(o)
    bpy.context.view_layer.objects.active = o; m = o.modifiers.new('r', 'REMESH'); m.mode = 'VOXEL'; m.voxel_size = .006; s = o.modifiers.new('s', 'SMOOTH'); s.iterations = 9; s.factor = .6
    # sole: the outline of the shoe, 26 mm thick
    pts = [Vector((v.co.x, v.co.y, 0)) for v in me.vertices if v.co.z < lo+.05]; c = sum(pts, Vector())/len(pts); bm = bmesh.new()
    for p in pts:
        q = c+(p-c)*1.045
        bm.verts.new((q.x, q.y, lo-.014)); bm.verts.new((q.x, q.y, lo+.014))
    bmesh.ops.convex_hull(bm, input=bm.verts); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS'); me2 = bpy.data.meshes.new('Sole.'+k); bm.to_mesh(me2); bm.free()
    o2 = bpy.data.objects.new('Sole.'+k, me2); col.objects.link(o2); b = o2.modifiers.new('b', 'BEVEL'); b.width = .005; b.segments = 3
    out = []
    dg = bpy.context.evaluated_depsgraph_get()
    for q in (o, o2): m_ = bpy.data.meshes.new_from_object(q.evaluated_get(dg)); q.modifiers.clear(); q.data = m_; [setattr(p, 'use_smooth', True) for p in m_.polygons]; q.data.use_auto_smooth = True; g = q.vertex_groups.new(name='foot.'+k); g.add(range(len(m_.vertices)), 1, 'REPLACE'); out.append(q)
    return out, lo-.014
soles = [shoe(s, k) for s, k in ((1, 'L'), (-1, 'R'))]; print('sole heights', [round(z, 3) for _, z in soles])

# ---------------------------------------------------------------- weights, thickness, hide covered skin
body.modifiers.clear()
def hoodw(c): g = sm(1.45, 1.60, c.z); return {'head': g, 'neck': (1-g)*.5, 'chest': (1-g)*.5}
skin_weights(hood, hoodw)                                      # jeans and hoodie keep the weights copied from the body
for o, t in ((hoodie, .004), (hood, .004), (jeans, .0025)):
    u = o.modifiers.new('Smooth', 'SUBSURF'); u.levels = 0; u.render_levels = 1; s = o.modifiers.new('Thickness', 'SOLIDIFY'); s.thickness = t; s.offset = -1
keep = body.vertex_groups.new(name='visible'); keep.add([i for i in range(len(co)) if part(i, *FING) > .2 or part(i, 'head', 'neck') > .35], 1, 'REPLACE'); m = body.modifiers.new('HideUnderClothes', 'MASK'); m.vertex_group = 'visible'
for o in (body, hoodie, hood, jeans, eL, eR, *[q for s, _ in soles for q in s]):
    if o in (eL, eR): g = o.vertex_groups.new(name='head'); g.add(range(len(o.data.vertices)), 1, 'REPLACE')
    a = o.modifiers.new('Armature', 'ARMATURE'); a.object = rig; o.parent = rig
    while o.modifiers[0].type != 'ARMATURE': bpy.context.view_layer.objects.active = o; bpy.ops.object.modifier_move_up(modifier='Armature')
rig['floor'] = min(z for _, z in soles); sc.frame_set(1)
C = {'Body': (.72, .56, .47), 'Hoodie': (.20, .21, .23), 'Hood': (.20, .21, .23), 'Jeans': (.12, .16, .26)}
for o in col.objects: o.color = (*C.get(o.name, (.08, .08, .08)), 1)
px = H.phone_proxy(col)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(D, 'man.blend'))
H.shots('man', [('back', (.35, 1, .12), (0, 0, .93), 1.95), ('front', (-.45, -1, .1), (0, 0, .93), 1.95), ('over', (.35, 1, .55), (0, -.1, 1.45), .85), ('hand', (.9, .35, .5), H.PHONE_C, .42)])
print('DONE')
