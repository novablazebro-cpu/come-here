"""Sculpts the ghost's body from the CC0 female base mesh at full detail (about 680k points), poses it, and writes the parts.
blender -b --python ghost_body.py [-- view]   ->  ghost_work/*.npz   (face -Y while sculpting, +Y when finished)
All sculpting numbers are in metres on the original, unscaled base mesh."""
import bpy, bmesh, os, sys, math, glob, time
import numpy as np
from mathutils import Vector, Matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human as H
D = H.D; S = H.SCALE; OUT = os.path.join(D, 'ghost_work'); os.makedirs(OUT, exist_ok=True); T0 = time.time()
rng = np.random.default_rng(13)
P = lambda x, y, z: np.array([x, y, z+.006])*S                       # base coordinates -> scene coordinates
def arr(me, what='co', n=None, w=3, t='f4'):
    a = np.empty((n or len(me.vertices))*w, t); (me.vertices if n is None else me.loops).foreach_get(what, a); return a.reshape(-1, w) if w > 1 else a
def norm(a): return a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
def quads(me): F = np.empty(len(me.loops), 'i4'); me.loops.foreach_get('vertex_index', F); assert len(me.loops) == 4*len(me.polygons), 'not all quads'; return F.reshape(-1, 4)
def normals(V, F):
    a = V[F[:, 2]]-V[F[:, 0]]; b = V[F[:, 3]]-V[F[:, 1]]; n = np.cross(a, b); return norm(np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 4), len(V)) for k in range(3)], 1))

# ---------------------------------------------------------------- load both bodies (same topology) and the jaw
def raw(col, who):
    B = glob.glob(D+'/human/*/human_base_meshes_bundle.blend')[0]; n = 'GEO-body_%s_realistic' % who
    with bpy.data.libraries.load(B) as (s, d): d.objects = [n, n+'.eye.L'] + (['Jaw - Realistic'] if who == 'female' else [])
    for o in d.objects: col.objects.link(o)
    bpy.context.view_layer.update(); cx = 2.26 if who == 'male' else 1.34
    return d.objects, Matrix.Scale(S, 4) @ Matrix.Translation((cx, 0, .006))

def cage(o, M, col, name):
    me = o.data.copy(); me.transform(M @ o.matrix_world); q = bpy.data.objects.new(name, me); col.objects.link(q); return q

def geodesic_labels(E, V, seeds, keep):
    """for every kept vertex: index of the nearest seed along the surface"""
    import heapq
    adj = {}
    for a, b in E:
        if keep[a] and keep[b]: w = float(np.linalg.norm(V[a]-V[b])); adj.setdefault(a, []).append((b, w)); adj.setdefault(b, []).append((a, w))
    d = {s: 0. for s in seeds}; lab = {s: s for s in seeds}; h = [(0., s) for s in seeds]; heapq.heapify(h)
    while h:
        c, v = heapq.heappop(h)
        if c > d[v]: continue
        for u, w in adj.get(v, []):
            if c+w < d.get(u, 9e9): d[u] = c+w; lab[u] = lab[v]; heapq.heappush(h, (c+w, u))
    return lab, d

def jaw_weights(V, E):
    """1 = moves with the lower jaw, 0 = skull. Lips are separated by walking the midline chin -> lower lip -> throat -> upper lip -> nose."""
    n = len(V); U = V/S-[0, 0, .006]; x, y, z = U.T; mid = np.abs(x) < .0012; nb = {}
    for a, b in E:
        if mid[a] and mid[b]: nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    cand = [i for i in nb if z[i] < 1.4300 and z[i] > 1.4220 and y[i] < -.130]; cur = min(cand, key=lambda i: abs(z[i]-1.4255)); path = [cur]; prev = None
    while len(path) < 80:                                                 # climb: chin, lip, into the mouth, round the throat, out again
        opt = [j for j in nb[cur] if j not in path and (len(path) > 3 or z[j] > z[cur])]
        if not opt: break
        prev, cur = cur, min(opt, key=lambda j: np.linalg.norm(U[j]-U[cur])); path.append(cur)
        if len(path) > 25 and z[cur] > 1.500 and y[cur] < -.150: break
    back = max(range(len(path)), key=lambda k: y[path[k]]); low, upp = path[:back-2], path[back+3:]; print('mouth path', len(path), 'throat at', back, 'depth y %.3f' % y[path[back]])
    keep = (np.abs(x) < .034) & (z > 1.425) & (z < 1.515) & (y < -.05); lab, dist = geodesic_labels(E, V, path, keep); L = set(low)
    w = np.full(n, .5); fix = np.zeros(n, bool)
    for i, s in lab.items():
        if s in L and abs(x[i]) < .017: w[i], fix[i] = 1., True
        elif s in set(upp) and abs(x[i]) < .017: w[i], fix[i] = 0., True
    inside = np.zeros(n, bool)
    line = np.interp(y, [-.150, -.030, .0], [1.4675, 1.500, 1.505])          # mouth corner -> jaw joint
    jl = np.interp(y, [-.140, -.055, -.030], [1.420, 1.448, 1.488])           # jawline
    outer = ~np.isin(np.arange(n), list(lab)) | (np.abs(x) > .030)
    a = outer & (z < line-.024) & (z > jl-.002) & (y < -.060); w[a], fix[a] = 1., True
    a = outer & ((z > line+.024) | (y > -.012)); w[a], fix[a] = 0., True; a = (z < 1.392); w[a], fix[a] = 0., True
    deg = np.bincount(E.ravel(), minlength=n)
    for _ in range(2500):
        m = (np.bincount(E[:, 0], w[E[:, 1]], n)+np.bincount(E[:, 1], w[E[:, 0]], n))/deg; w = np.where(fix, w, m)
    lipz = np.isin(np.arange(n), [i for i in lab if dist[i] < .030]); soft = ~lipz
    for _ in range(14): m = (np.bincount(E[:, 0], w[E[:, 1]], n)+np.bincount(E[:, 1], w[E[:, 0]], n))/deg; w = np.where(soft, .5*w+.5*m, w)
    return w

def rig_for(maleV, femV, mrig):
    """move the male skeleton's joints to the female body with the difference between the two meshes"""
    dV = femV-maleV; bpy.context.view_layer.objects.active = mrig; bpy.ops.object.select_all(action='DESELECT'); mrig.select_set(True); bpy.ops.object.mode_set(mode='EDIT')
    def mv(p):
        q = np.array(p[:]); d = ((maleV-q)**2).sum(1); i = np.argpartition(d, 150)[:150]; k = 1/(d[i]+1e-5); return Vector(q+(dV[i]*k[:, None]).sum(0)/k.sum())
    new = {b.name: (mv(b.head), mv(b.tail), b.z_axis.copy(), b.use_connect) for b in mrig.data.edit_bones}
    for b in mrig.data.edit_bones: b.use_connect = False
    for b in mrig.data.edit_bones: h, t, z, _ = new[b.name]; b.head, b.tail = h, t; b.align_roll(z)
    bpy.ops.object.mode_set(mode='OBJECT'); return mrig

# ---------------------------------------------------------------- sculpting
def sculpt_head(V, N):
    U = V/S-[0, 0, .006]; U = U.astype('f8'); head = U[:, 2] > 1.30; I = np.nonzero(head & (np.abs(U[:, 0]) < .2))[0]; q = U[I]; q0 = q.copy(); front = q0[:, 1] < -.02
    def surf(x, z): f = np.nonzero(front)[0]; k = f[((q0[f][:, 0]-x)**2+(q0[f][:, 2]-z)**2 + .02*np.maximum(0, q0[f][:, 1]+.05)**2).argmin()]; return q0[k]
    def push(c, sg, d):
        c = np.asarray(c, float)
        for s in (1, -1):
            g = np.exp(-.5*(((q0-c*[s, 1, 1])/sg)**2).sum(1)); q[:] += g[:, None]*(np.asarray(d, float)*[s, 1, 1])
            if abs(c[0]) < 1e-6: break
    eye = np.array([.0328, -.1290, 1.5344])
    push(eye, (.0170, .020, .0150), (0, .0070, 0))                           # eyes sink into the skull
    push((.0335, -.129, 1.5480), (.0140, .013, .0050), (0, .0046, .0006)); push((.0290, -.130, 1.5185), (.0130, .012, .0050), (0, .0036, 0))    # hollow above the lid, groove below
    push((.0300, -.138, 1.5585), (.0200, .012, .0055), (0, -.0022, 0)); push((.0480, -.118, 1.5480), (.008, .012, .010), (.0008, -.0012, 0))         # brow bone, outer orbit
    push(surf(.0530, 1.5090), (.0120, .014, .0068), (.0022, -.0032, .0004))                                                                     # cheekbone
    push(surf(.0450, 1.4790), (.0140, .022, .0155), (-.0088, .0104, 0)); push(surf(.0400, 1.4530), (.012, .018, .010), (-.0024, .0034, 0))        # hollow cheeks
    push((.0670, -.086, 1.5620), (.013, .022, .019), (-.0074, .0016, 0))                                                                       # temples
    push((.0500, -.062, 1.4480), (.010, .016, .008), (.0026, 0, -.0010)); push((.024, -.096, 1.4210), (.022, .024, .010), (0, .001, .0060))          # jaw corner, no flesh under the chin
    push((0, -.1450, 1.4320), (.010, .010, .007), (0, -.0022, -.0010))                                                                         # chin bone
    # nose: thin bridge, pinched wings
    g = np.exp(-((q0[:, 2]-1.512)/.021)**4)*np.exp(-(q0[:, 0]/.020)**4)*np.clip((-.131-q0[:, 1])/.012, 0, 1); q[:, 0] *= 1-.20*g
    push((0, -.1660, 1.5010), (.006, .008, .006), (0, .0010, -.0016))
    # lips: thin, dried, pulled back over the teeth, corners down
    lip = np.exp(-(q0[:, 0]/.0245)**4)*np.exp(-((q0[:, 2]-1.4680)/.0125)**2)*np.clip((-.1380-q0[:, 1])/.006, 0, 1); q[:, 1] += .0040*lip
    push((.0245, -.1420, 1.4665), (.007, .010, .006), (.0008, .0016, -.0022))
    # folds from the nose to the mouth corners
    a, b = np.array([.0185, 1.4960]), np.array([.0320, 1.4610]); ab = b-a
    for s in (1, -1):
        p2 = q0[:, [0, 2]]*[s, 1]-a; t = np.clip((p2@ab)/(ab@ab), 0, 1); dl = np.linalg.norm(p2-t[:, None]*ab, axis=1); q[:, 1] += .0021*np.exp(-(dl/.0034)**2)*np.clip((-.105-q0[:, 1])/.01, 0, 1)*np.sin(np.pi*np.clip(t*.85+.12, 0, 1))
    # neck: starved, with cords and windpipe
    z = q0[:, 2]; nk = np.exp(-((z-1.388)/.034)**4)*np.clip((.090-np.hypot(q0[:, 0], q0[:, 1]+.012))/.030, 0, 1); ax = np.array([0, -.012]); k = 1-.150*nk; q[:, 0] *= k; q[:, 1] = ax[1]+(q[:, 1]-ax[1])*(1-.100*nk)
    A, B = np.array([.0520, -.010, 1.4530]), np.array([.0110, -.0720, 1.3420])
    for s in (1, -1):
        a, ab = A*[s, 1, 1], (B-A)*[s, 1, 1]; t = np.clip(((q0-a)@ab)/(ab@ab), 0, 1); c = a+t[:, None]*ab; r = q0-c; r[:, 2] = 0; dl = np.linalg.norm(q0-c, axis=1); near = np.abs(dl-np.median(dl[dl < .02])) if (dl < .02).any() else dl
        sel = np.clip((.020-q0[:, 1])/.034, 0, 1)*np.clip((.066-np.abs(q0[:, 0]))/.018, 0, 1); out = norm(np.stack([N[I][:, 0], N[I][:, 1], 0*z], 1)); lat = np.linalg.norm(np.cross(r, out), axis=1); q[:] += (out*(.0050*np.exp(-(lat/.0056)**2)*np.exp(-(np.maximum(0, dl-.018)/.012)**2)*sel*np.exp(-((z-1.395)/.045)**4))[:, None])
    q[:, 1] -= .0034*np.exp(-(q0[:, 0]/.0075)**2)*np.exp(-((z-1.392)/.026)**4)*(q0[:, 1] < -.03)*(1+.035*np.sin(z*2*np.pi/.0074))
    push((0, -.070, 1.3440), (.014, .02, .010), (0, .0090, 0)); push((.050, -.045, 1.3500), (.022, .022, .009), (0, .0060, -.0050))
    # a dead face is never symmetrical
    q[:, 1] += .0011*np.sin(q0[:, 0]*46+1.1)*np.exp(-((z-1.49)/.06)**2)*front; q[:, 2] += .0012*np.sin(q0[:, 0]*30+.4)*np.exp(-((z-1.47)/.04)**2)*front
    U[I] = q; return ((U+[0, 0, .006])*S).astype('f4')

def thin_limbs(V, W, names, rig):
    """bony arms and fingers: shrink towards each bone between the joints, keep the knuckles"""
    out = V.astype('f8').copy()
    for b in rig.data.bones:
        n = b.name
        if n.split('.')[0][:-1] in ('thumb', 'index', 'middle', 'ring', 'pinky'): mid, end = .80, 1.02
        elif n.startswith('fore'): mid, end = .74, .86
        elif n.startswith('arm'): mid, end = .72, .84
        elif n.startswith('hand'): mid, end = .90, .92
        else: continue
        w = W[:, names.index(n)]; i = np.nonzero(w > .02)[0]; h, t = np.array(b.head_local), np.array(b.tail_local); ab = t-h; p = V[i]-h; s = np.clip((p@ab)/(ab@ab), 0, 1); r = p-s[:, None]*ab
        r -= np.outer((r@ab)/(ab@ab), ab); k = end+(mid-end)*np.sin(np.pi*s)**.8; out[i] += (w[i]*(k-1))[:, None]*r
    return out.astype('f4')

# ---------------------------------------------------------------- pose
def pose_ghost(rig):
    B = rig.pose.bones
    for b, s, r in (('spine', 1.05, .86), ('chest', 1.02, .90), ('neck', 1.16, .94), ('thigh.L', 1.14, .8), ('thigh.R', 1.14, .8), ('shin.L', 1.18, .8), ('shin.R', 1.18, .8), ('arm.L', 1.08, .98), ('arm.R', 1.08, .98), ('fore.L', 1.13, .98), ('fore.R', 1.13, .98)): B[b].scale = (r, s, r)
    for k in 'LR':
        for f in ('index', 'middle', 'ring', 'pinky', 'thumb'):
            for i in (1, 2, 3): B['%s%d.%s' % (f, i, k)].scale = (1., 1.17 if f != 'thumb' else 1.10, 1.)
    for b in rig.data.bones: b.inherit_scale = 'NONE'
    bpy.context.view_layer.update(); t = H.turn
    t(rig, 'spine', 'X', 3); t(rig, 'chest', 'X', 8); t(rig, 'neck', 'X', 13); t(rig, 'head', 'X', -6); t(rig, 'head', 'Y', 9); t(rig, 'head', 'Z', -4)
    for s, k in ((1, 'L'), (-1, 'R')):
        t(rig, 'clav.'+k, 'Y', 7*s); t(rig, 'thigh.'+k, 'Y', 5*s); t(rig, 'arm.'+k, 'Y', (9 if s > 0 else 6)*s); t(rig, 'arm.'+k, 'X', -7 if s > 0 else -3); t(rig, 'fore.'+k, 'X', -24 if s > 0 else -15); t(rig, 'hand.'+k, 'X', -8); t(rig, 'foot.'+k, 'X', 42)
        for j, (f, a) in enumerate((('index', (4, 22, 16)), ('middle', (12, 26, 20)), ('ring', (9, 34, 20)), ('pinky', (3, 26, 22)), ('thumb', (-4, 10, 18)))): H.curl(rig, k, f, a if s > 0 else [q*1.35+2 for q in a], (j-1.5)*4.5 if f != 'thumb' else 0)

def skin(V, W, names, rig):
    """linear blend skinning, exactly what Blender's armature does"""
    bpy.context.view_layer.update(); out = np.zeros((len(V), 3)); tot = np.zeros(len(V)); Vh = np.c_[V, np.ones(len(V))].astype('f8')
    for j, n in enumerate(names):
        if n not in rig.pose.bones: continue
        i = np.nonzero(W[:, j] > 1e-4)[0]
        if len(i): M = np.array(rig.pose.bones[n].matrix @ rig.data.bones[n].matrix_local.inverted()); out[i] += (Vh[i]@M.T)[:, :3]*W[i, j][:, None]; tot[i] += W[i, j]
    return (out/np.maximum(tot, 1e-6)[:, None]).astype('f4')

def groups(o, skipnames=()):
    names = [g.name for g in o.vertex_groups]; W = np.zeros((len(o.data.vertices), len(names)), 'f4')
    for v in o.data.vertices:
        for g in v.groups: W[v.index, g.group] = g.weight
    return W, names

def main():
    bpy.ops.wm.read_factory_settings(use_empty=True); col = bpy.context.scene.collection
    (mo, meye), M1 = raw(col, 'male'); (fo, feye, jaw), M2 = raw(col, 'female'); mc, fc = cage(mo, M1, col, 'MaleCage'), cage(fo, M2, col, 'FemaleCage')
    Em, Ef = (np.array([e.vertices[:] for e in q.data.edges]) for q in (mc, fc)); print('same topology:', bool(np.array_equal(Em, Ef)))
    mc.modifiers.clear(); fc.modifiers.clear(); mV, fV = arr(mc.data).astype('f8'), arr(fc.data).astype('f8')
    # the finger finder needs the denser male mesh, exactly as for the man
    mb, e1, e2 = H.load_body(col, 1, 'MaleL1'); rig = H.build_rig(mb, col, 'GhostRig')
    for o in (mb, e1, e2): bpy.data.objects.remove(o)
    rig = rig_for(mV, fV, rig); bpy.ops.object.select_all(action='DESELECT'); fc.select_set(True); rig.select_set(True); bpy.context.view_layer.objects.active = rig; bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    jw = jaw_weights(fV, Ef); g = fc.vertex_groups.new(name='JAW'); [g.add([i], float(w), 'REPLACE') for i, w in enumerate(jw) if w > .002]
    W0, names = groups(fc); print('weights ok, empty verts', int((W0[:, :-1].sum(1) < .01).sum()), '%.0f s' % (time.time()-T0))
    for n in names: fo.vertex_groups.new(name=n)
    for j in range(len(names)):
        for i in np.nonzero(W0[:, j] > .002)[0]: fo.vertex_groups[j].add([int(i)], float(W0[i, j]), 'REPLACE')
    def level(l):
        for m in fo.modifiers:
            if m.type == 'MULTIRES': m.levels = m.render_levels = l
        bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(fo.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg); me.transform(M2 @ fo.matrix_world); o = bpy.data.objects.new('L%d' % l, me); [o.vertex_groups.new(name=n) for n in names if n not in o.vertex_groups]; assert len(o.vertex_groups) == len(names); return o
    R = {}
    for l in (3, 2):
        o = level(l); me = o.data; V = arr(me); F = quads(me); N = normals(V, F); W, _ = groups(o); uv = np.empty(len(me.loops)*2, 'f4'); me.uv_layers[0].data.foreach_get('uv', uv)
        V = sculpt_head(V, N); V = thin_limbs(V, W, names, rig); R[l] = dict(V=V, F=F, W=W, uv=uv.reshape(-1, 4, 2)); print('level', l, len(V), 'verts %.0f s' % (time.time()-T0), flush=True)
    # open jaw: turn about the joint in front of the ears
    hinge = P(0, -.026, 1.500)
    def opened(V, w, deg=24., slide=(0, -.0050, -.0020), lips=False):
        a = math.radians(deg); c, s = math.cos(a), math.sin(a); p = V-hinge; q = np.stack([p[:, 0], c*p[:, 1]-s*p[:, 2], s*p[:, 1]+c*p[:, 2]], 1)+hinge+np.array(slide)*S; o = V+(q-V)*w[:, None]
        if lips:
            u = V/S-[0, 0, .006]; f = np.clip((-.128-u[:, 1])/.008, 0, 1)*np.exp(-(u[:, 0]/.0260)**4); o = o+(f*np.exp(-((u[:, 2]-1.4760)/.0085)**2)*(1-w))[:, None]*np.array([0, .0016, .0062])*S+(f*np.exp(-((u[:, 2]-1.4600)/.0080)**2)*w)[:, None]*np.array([0, .0010, -.0040])*S
        return o
    J = names.index('JAW'); pose_ghost(rig)
    out = {}
    for l in R:
        r = R[l]; r['posed'] = skin(r['V'], r['W'], names, rig); r['open'] = skin(opened(r['V'], r['W'][:, J], lips=True).astype('f4'), r['W'], names, rig)
    # eyes and teeth ride on the head bone
    HB = rig.pose.bones['head'].matrix @ rig.data.bones['head'].matrix_local.inverted(); HB = np.array(HB)
    ride = lambda V: (np.c_[V, np.ones(len(V))]@HB.T)[:, :3]
    ec = [P(s*.0328, -.1216+.0074, 1.5344) for s in (1, -1)]
    jm = jaw.data.copy(); jm.transform(jaw.matrix_world); jo = bpy.data.objects.new('jawtmp', jm); col.objects.link(jo); sb = jo.modifiers.new('s', 'SUBSURF'); sb.levels = 1; bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); jm = bpy.data.meshes.new_from_object(jo.evaluated_get(dg)); TV = arr(jm).astype('f8'); TF = quads(jm)
    lab = np.zeros(len(TV), int); bm = bmesh.new(); bm.from_mesh(jm); seen = np.zeros(len(TV), bool); parts = []
    bm.verts.ensure_lookup_table()
    for v in bm.verts:
        if seen[v.index]: continue
        st, c = [v], []; seen[v.index] = True
        while st:
            q = st.pop(); c.append(q.index)
            for e in q.link_edges:
                w = e.other_vert(q)
                if not seen[w.index]: seen[w.index] = True; st.append(w)
        parts.append(c)
    bm.free(); parts.sort(key=len, reverse=True); cen = TV[parts[0]].mean(0); occ = np.median([TV[c].mean(0)[2] for c in parts[1:]]); lowt = np.zeros(len(TV))
    for k, c in enumerate(parts): lab[c] = 0 if k == 0 else k; lowt[c] = (TV[c].mean(0)[2] < occ) if k else 0
    gum = np.array(parts[0]); lowt[gum] = (TV[gum, 2] < occ); cross = (lowt[TF].max(1) != lowt[TF].min(1)); TF = TF[~cross]; fr = TV[np.concatenate(parts[1:]), 1].min(); sc_ = .80
    U = (TV-[cen[0], fr, occ])*sc_; U[:, 1] *= 1.; tooth = lab > 0
    for k, c in enumerate(parts[1:]):                                           # worn, crooked, some shorter
        m = U[c].mean(0); a = rng.normal(0, .05); f = rng.uniform(.80, 1.04); d = -1 if lowt[c[0]] else 1; p = U[c]-m; p[:, 2] *= f; p[:, :2] = p[:, :2]@np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])*rng.uniform(.90, .97); U[c] = p+m+[rng.normal(0, .0003), rng.normal(0, .0004), d*rng.uniform(0, .0006)]
    TR = np.stack([U[:, 0], U[:, 1]-.1408, U[:, 2]+1.4656], 1); TR = (TR+[0, 0, .006])*S; tpos, topen = ride(TR), ride(opened(TR, lowt))
    # long nails: slim curved plates growing out of the last finger joint
    nails = []; r3 = R[3]; kd = None
    from mathutils.kdtree import KDTree
    idx = np.nonzero(r3['W'][:, [names.index(n) for n in names if n[:-3] in ('thumb', 'index', 'middle', 'ring', 'pinky')]].sum(1) > .5)[0]; kd = KDTree(len(idx)); [kd.insert(r3['posed'][i], int(i)) for i in idx]; kd.balance()
    Np = normals(r3['posed'], r3['F'])
    for k in 'LR':
        for f in ('thumb', 'index', 'middle', 'ring', 'pinky'):
            b = rig.pose.bones['%s3.%s' % (f, k)]; tip, d = np.array(b.tail), norm(np.array(b.tail-b.head)); up = norm(np.array(b.matrix.to_3x3().col[2])); up = up if True else up
            side = np.cross(d, up); best = max((up, -up), key=lambda u: np.dot(Np[kd.find(Vector(tip-d*.008+u*.02))[1]], u)); u_ = best
            hb = rig.pose.bones['hand.'+k]; back = np.array(hb.matrix.to_3x3().col[2]); u_ = up if np.dot(up, back) >= np.dot(-up, back) or f == 'thumb' else -up
            c = np.array(kd.find(Vector(tip-d*.0095+u_*.03))[0]); wd = {'thumb': .0118, 'index': .0098, 'middle': .0102, 'ring': .0096, 'pinky': .0080}[f]; ln = .0135+rng.uniform(.004, .013); nx, ny = 9, 15; pts = []; jag = rng.normal(0, .0009, nx)*np.linspace(1, 1, nx)
            for j in range(ny):
                v = j/(ny-1)
                for i in range(nx):
                    x = -1+2*i/(nx-1); L = ln*v+(jag[i]-.0016*abs(x)**2)*v**6; w = wd*.5*(1-.10*v-.10*(1-v)**3); drop = .0021*x*x*(1+.4*v)+.0030*max(0, v-.42)**2*2.2
                    pts.append(c-d*.0030+d*L+side*x*w+u_*(.00055-drop+.00025*math.sin(v*9+i)))
            fcs = [(j*nx+i, j*nx+i+1, (j+1)*nx+i+1, (j+1)*nx+i) for j in range(ny-1) for i in range(nx-1)]; nails.append((np.array(pts), np.array(fcs), '%s3.%s' % (f, k)))
    # turn to face +Y, stand on the floor
    zb = R[2]['posed'][:, 2].min(); Rz = np.diag([-1., -1., 1.]); fin = lambda V: ((V-[0, 0, zb])@Rz).astype('f4'); hgt = R[2]['posed'][:, 2].max()-zb; print('GHOST height %.2f m' % hgt)
    bones = {b.name: (fin(np.array([b.head[:]]))[0], fin(np.array([b.tail[:]]))[0], (np.array(b.matrix.to_3x3().col[2])@Rz)) for b in rig.pose.bones}
    np.savez(os.path.join(OUT, 'body.npz'), names=np.array(names), **{'%s%d' % (k, l): (fin(R[l][k]) if k in ('posed', 'open') else R[l][k]) for l in R for k in ('posed', 'open', 'V', 'F', 'W', 'uv')},
             teeth=fin(tpos), teeth_open=fin(topen), teeth_F=TF, teeth_lab=lab, eyes=fin(ride(np.array(ec))), eyes_rest=np.array(ec), headM=HB, eye_r=.0121*S, zb=zb, height=hgt,
             nails_V=np.array([fin(a) for a, _, _ in nails]), nails_F=nails[0][1], nails_bone=np.array([c for _, _, c in nails]), bone_names=np.array(list(bones)), bone_head=np.array([bones[b][0] for b in bones]), bone_tail=np.array([bones[b][1] for b in bones]), bone_z=np.array([bones[b][2] for b in bones]),
             bone_parent=np.array([rig.data.bones[b].parent.name if rig.data.bones[b].parent else '' for b in bones]), rest_head=np.array([rig.data.bones[b].head_local[:] for b in bones]), rest_tail=np.array([rig.data.bones[b].tail_local[:] for b in bones]), rest_z=np.array([rig.data.bones[b].z_axis[:] for b in bones]), scale=S)
    print('BODY saved %.0f s' % (time.time()-T0)); return R

def show():
    """grey clay views of the sculpt"""
    z = np.load(os.path.join(OUT, 'body.npz')); bpy.ops.wm.read_factory_settings(use_empty=True); col = bpy.context.scene.collection
    def ob(n, V, F, c):
        me = bpy.data.meshes.new(n); me.vertices.add(len(V)); me.vertices.foreach_set('co', np.asarray(V, 'f4').ravel()); F = np.asarray(F); k = F.shape[1]; me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel().astype('i4')); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, k, 'i4')); me.polygons.foreach_set('loop_total', np.full(len(F), k, 'i4')); me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.ones(len(F), bool)); o = bpy.data.objects.new(n, me); o.color = (*c, 1); col.objects.link(o); return o
    a = ob('closed', z['posed3'], z['F3'], (.72, .70, .68)); b = ob('open', z['open3'], z['F3'], (.72, .70, .68)); t1 = ob('t1', z['teeth'], z['teeth_F'], (.75, .68, .5)); t2 = ob('t2', z['teeth_open'], z['teeth_F'], (.75, .68, .5)); nl = [ob('nail', v, z['nails_F'], (.55, .45, .3)) for v in z['nails_V']]
    for e in z['eyes']: bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=float(z['eye_r']), location=e); bpy.context.object.color = (.85, .87, .9, 1); bpy.ops.object.shade_smooth()
    hd = z['eyes'].mean(0); hl = z['bone_head'][list(z['bone_names']).index('middle1.L')]; h = float(z['height'])
    for n, views, hide in (('A', [('front', (0, 1, 0), hd+[0, 0, -.03], .30), ('q', (.7, 1, .12), hd+[0, 0, -.03], .30), ('low', (-.35, 1, -.35), hd+[0, 0, -.05], .30), ('hand', (-.8, 1, .1), hl+[0, 0, -.03], .30)], (b, t2)), ('B', [('open', (0, 1, 0), hd+[0, 0, -.05], .32), ('open_q', (-.6, 1, -.1), hd+[0, 0, -.05], .32)], (a, t1))):
        for o in (a, b, t1, t2): o.hide_render = o in hide
        H.shots('g'+n, views, (640, 640))

if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    if 'only' not in a: main()
    if 'view' in a: show()
