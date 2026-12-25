"""Assembles the ghost in Blender from the sculpted parts (ghost_work) and the painted textures (textures/ghost).
import ghost; ghost.make(collection)  -> dict with root, rig, eyes, ...   The ghost stands at the origin and faces +Y."""
import bpy, os, sys, math
import numpy as np
from mathutils import Vector, Matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import house as HS
LITE = False                                                                          # True: medium-detail skin for viewport and render (small file)
D = HS.D; TX = os.path.join(D, 'textures', 'ghost'); WK = os.path.join(D, 'ghost_work')

# ---------------------------------------------------------------- helpers
def img(f, data=False):
    k = 'ghost/'+f
    if k not in HS.IMG:
        HS.IMG[k] = bpy.data.images.load(os.path.join(TX, f))
        if data: HS.IMG[k].colorspace_settings.name = 'Non-Color'
    return HS.IMG[k]
def mesh(name, V, F, mats, col, uv=None, mat_idx=None):
    """V (n,3), F (m,k), uv (m,k,2)"""
    me = bpy.data.meshes.new(name); F = np.asarray(F, 'i4'); k = F.shape[1]; me.vertices.add(len(V)); me.vertices.foreach_set('co', np.asarray(V, 'f4').ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, k, 'i4')); me.polygons.foreach_set('loop_total', np.full(len(F), k, 'i4'))
    if mat_idx is not None: me.polygons.foreach_set('material_index', np.asarray(mat_idx, 'i4'))
    me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    if uv is not None: me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(uv, 'f4').ravel())
    o = bpy.data.objects.new(name, me); col.objects.link(o); [me.materials.append(m) for m in (mats if isinstance(mats, (list, tuple)) else [mats])]; return o
def sub(V, F, keep):
    """cut out the faces in `keep` and renumber"""
    f = F[keep]; ids, inv = np.unique(f, return_inverse=True); return V[ids], inv.reshape(f.shape), ids
def bind(o, W, names, rig):
    """vertex groups from a weight table, grouped by value to keep it fast"""
    for j, n in enumerate(names):
        w = np.round(np.clip(W[:, j], 0, 1)*200).astype(int); idx = np.nonzero(w)[0]
        if not len(idx) or n == 'JAW': continue
        g = o.vertex_groups.new(name=n); s = idx[np.argsort(w[idx], kind='stable')]; v, st = np.unique(w[s], return_index=True)
        for a, b, x in zip(st, list(st[1:])+[len(s)], v): g.add(s[a:b].tolist(), x/200, 'REPLACE')
    m = o.modifiers.new('Armature', 'ARMATURE'); m.object = rig; o.parent = rig
def pages(uv, P, H, W):
    pg = np.floor(uv.mean(1)).astype(int); o = np.zeros_like(uv); ok = np.zeros(len(uv), bool)
    for (pu, pv), (x0, y0, w, h) in P.items(): m = (pg[:, 0] == pu) & (pg[:, 1] == pv); o[m, :, 0] = (x0+(uv[m, :, 0]-pu)*w)/W; o[m, :, 1] = 1-(y0+h-(uv[m, :, 1]-pv)*h)/H; ok |= m
    return o, ok, pg
HEAD = {(0, 0): (0, 0, 1, 1), (0, 2): (1, 0, 1, 1)}; HAND = {(2, 0): (0, 0, 1, 1), (2, 2): (1, 0, 1, 1)}; FORE = {(3, 0): (0, 0, 1, 1), (3, 2): (1, 0, 1, 1)}

# ---------------------------------------------------------------- materials made of the painted images
def painted(name, base, hr, spec=.45, sss=0., radius=(.0045, .0022, .0016), alpha=False, sheen=0., bump=1., coat=0., translucent=0., view=(.4, .4, .4), clip='EXTEND'):
    n = HS.N(name); u = n('ShaderNodeUVMap', uv_map='UVMap').outputs[0]; ext = 'png' if alpha else 'jpg'; tx = n('ShaderNodeTexImage', {0: u}, image=img('%s_color.%s' % (base, ext)), extension=clip); c = tx.outputs[0]; n.put(n.b.inputs['Base Color'], c); n.t.nodes.active = tx
    n.put(n.b.inputs['Roughness'], n('ShaderNodeTexImage', {0: u}, image=img(base+'_rough.jpg', True), extension=clip).outputs[0]); n.b.inputs['Specular'].default_value = spec
    h = n('ShaderNodeTexImage', {0: u}, image=img(base+'_height.png', True), interpolation='Cubic', extension=clip).outputs[0]; n.put(n.b.inputs['Normal'], n('ShaderNodeBump', {'Strength': 1., 'Distance': (hr[1]-hr[0])*1e-3*bump, 'Height': h}).outputs[0])
    if sss: n.b.inputs['Subsurface'].default_value = sss; n.b.inputs['Subsurface Radius'].default_value = radius; n.put(n.b.inputs['Subsurface Color'], c)
    if sheen: n.b.inputs['Sheen'].default_value = sheen; n.b.inputs['Sheen Tint'].default_value = .6
    if coat: n.b.inputs['Clearcoat'].default_value = coat; n.b.inputs['Clearcoat Roughness'].default_value = .02
    if translucent: n.put(n.out.inputs[0], n('ShaderNodeMixShader', {0: translucent, 1: n.b.outputs[0], 2: n('ShaderNodeBsdfTranslucent', {0: c}).outputs[0]}).outputs[0])
    if alpha:
        s = n.out.inputs[0].links[0].from_socket; n.put(n.out.inputs[0], n('ShaderNodeMixShader', {0: tx.outputs[1], 1: n('ShaderNodeBsdfTransparent').outputs[0], 2: s}).outputs[0]); n.m.blend_method = n.m.shadow_method = 'HASHED'
    n.m.diffuse_color = (*view, 1); return n.m
def flat(name, col, rough=.4, spec=.5, sss=0., coat=0.):
    n = HS.N(name); n.b.inputs['Base Color'].default_value = (*col, 1); n.b.inputs['Roughness'].default_value = rough; n.b.inputs['Specular'].default_value = spec
    if sss: n.b.inputs['Subsurface'].default_value = sss; n.b.inputs['Subsurface Radius'].default_value = (.004, .001, .001); n.b.inputs['Subsurface Color'].default_value = (*col, 1)
    if coat: n.b.inputs['Clearcoat'].default_value = coat; n.b.inputs['Clearcoat Roughness'].default_value = .05
    n.m.diffuse_color = (*[c**.4545 for c in col], 1); return n.m
def flesh():
    """wet, bruised tissue inside the mouth"""
    n = HS.N('GhostMouth'); a, b = n.noise(150, 5), n.noise(520, 4); n.put(n.b.inputs['Base Color'], n.mix(n.ramp(a, .32, .68), (.012, .004, .005, 1), (.075, .016, .018, 1))); n.put(n.b.inputs['Roughness'], n.ramp(b, .3, .7, .10, .34)); n.b.inputs['Specular'].default_value = .5; n.b.inputs['Clearcoat'].default_value = .5; n.b.inputs['Clearcoat Roughness'].default_value = .06
    n.put(n.b.inputs['Normal'], n('ShaderNodeBump', {'Strength': 1., 'Distance': .0011, 'Height': n.mth('ADD', a, n.mth('MULTIPLY', b, .4))}).outputs[0]); n.m.diffuse_color = (.20, .06, .06, 1); return n.m
def smooth_rim(P, F, it=40):
    """the gum block was cut along grid lines: straighten its zigzag border"""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]), 1); u, c = np.unique(e, axis=0, return_counts=True); b = u[c == 1]; k = np.bincount(b.ravel(), minlength=len(P)); on = k > 0; P = P.astype('f8').copy()
    for _ in range(it): s = np.stack([np.bincount(b[:, 0], P[b[:, 1], a], len(P))+np.bincount(b[:, 1], P[b[:, 0], a], len(P)) for a in range(3)], 1); P[on] = .5*P[on]+.5*s[on]/k[on][:, None]
    return P
def hair_mat(name, melanin=1.0, red=.18, rough=.17, radial=.30, coat=0.):
    n = HS.N(name); n.t.nodes.remove(n.b); h = n('ShaderNodeBsdfHairPrincipled', parametrization='MELANIN')
    for k, v in (('Melanin', melanin), ('Melanin Redness', red), ('Roughness', rough), ('Radial Roughness', radial), ('Coat', coat), ('IOR', 1.38), ('Random Color', .18), ('Random Roughness', .25)): h.inputs[k].default_value = v
    n.put(n.out.inputs[0], h.outputs[0]); n.m.diffuse_color = (.018, .015, .015, 1); return n.m

def strands(name, P, radius, mat, col, chest=None, rig=None, view=12, bones=('head', 'chest'), par=None):
    if view > 1:                                                                       # a light set for the viewport, the full set only for rendering
        v = strands(name.replace('Ghost_', 'GhostView_').replace('Gown_', 'GownView_'), P[::view], np.asarray(radius)*min(3., view**.5), mat, col, chest, rig, 0, bones, par)
    """(m, k, 3) strands -> edges, turned into real hair curves by geometry nodes; the viewport shows only every `view`-th one"""
    m, k = P.shape[:2]; me = bpy.data.meshes.new(name); me.vertices.add(m*k); me.vertices.foreach_set('co', P.astype('f4').ravel()); i = (np.arange(m)[:, None]*k+np.arange(k-1)).ravel(); me.edges.add(len(i)); me.edges.foreach_set('vertices', np.stack([i, i+1], 1).astype('i4').ravel()); me.update()
    a = me.attributes.new('rad', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.tile(np.asarray(radius, 'f4'), m)); a = me.attributes.new('sid', 'INT', 'POINT'); a.data.foreach_set('value', np.repeat(np.arange(m, dtype='i4'), k)); o = bpy.data.objects.new(name, me); col.objects.link(o); me.materials.append(mat)
    if rig:
        c = np.zeros(k) if chest is None else chest
        for b, w in ((bones[0], 1-c), (bones[1], c)):
            g = o.vertex_groups.new(name=b)
            for q in range(k):
                if w[q] > .001: g.add((np.arange(m)*k+q).tolist(), float(w[q]), 'REPLACE')
        x = o.modifiers.new('Armature', 'ARMATURE'); x.object = rig; o.parent = rig
    if par: o.parent = par
    # Cycles only draws strands as hair when they sit in a hair-curves object, so a second object fetches them
    o.hide_render = True; o.hide_viewport = True; o.name = name+'_src'; hc = bpy.data.hair_curves.new(name); h = bpy.data.objects.new(name, hc); col.objects.link(h); h.hide_viewport = view > 0; h.hide_render = view == 0; hc.materials.append(mat)
    ng = bpy.data.node_groups.new(name+'_Strands', 'GeometryNodeTree'); ng.inputs.new('NodeSocketGeometry', 'Geometry'); ng.outputs.new('NodeSocketGeometry', 'Geometry')
    def N(t, **kw):
        n = ng.nodes.new(t); [setattr(n, a, v) for a, v in kw.items()]; return n
    L = ng.links.new; on = lambda n: next(s for s in n.outputs if s.enabled and s.name == 'Attribute')
    go = N('NodeGroupOutput'); oi = N('GeometryNodeObjectInfo', transform_space='RELATIVE'); oi.inputs['Object'].default_value = o; sid = N('GeometryNodeInputNamedAttribute', data_type='INT'); sid.inputs[0].default_value = 'sid'; md = N('ShaderNodeMath', operation='MODULO'); md.inputs[1].default_value = 1; gt = N('ShaderNodeMath', operation='GREATER_THAN'); gt.inputs[1].default_value = .5; iv = N('GeometryNodeIsViewport'); mu = N('ShaderNodeMath', operation='MULTIPLY')
    de = N('GeometryNodeDeleteGeometry'); mc = N('GeometryNodeMeshToCurve'); sr = N('GeometryNodeSetCurveRadius'); ra = N('GeometryNodeInputNamedAttribute', data_type='FLOAT'); ra.inputs[0].default_value = 'rad'; sm = N('GeometryNodeSetMaterial'); sm.inputs['Material'].default_value = mat
    L(on(sid), md.inputs[0]); L(md.outputs[0], gt.inputs[0]); L(gt.outputs[0], mu.inputs[0]); L(iv.outputs[0], mu.inputs[1]); L(oi.outputs['Geometry'], de.inputs[0]); L(mu.outputs[0], de.inputs[1]); L(de.outputs[0], mc.inputs[0]); L(mc.outputs[0], sr.inputs[0]); L(on(ra), sr.inputs['Radius']); L(sr.outputs[0], sm.inputs[0]); L(sm.outputs[0], go.inputs[0])
    x = h.modifiers.new('Strands', 'NODES'); x.node_group = ng; return o

# ---------------------------------------------------------------- skeleton and eyes
def skeleton(Z, col):
    ad = bpy.data.armatures.new('Ghost_Rig'); rig = bpy.data.objects.new('Ghost_Rig', ad); col.objects.link(rig); bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT'); names = [str(b) for b in Z['bone_names']]
    for i, n in enumerate(names): b = ad.edit_bones.new(n); b.head, b.tail = Vector(Z['bone_head'][i]), Vector(Z['bone_tail'][i]); b.align_roll(Vector(Z['bone_z'][i]))
    for i, n in enumerate(names):
        p = str(Z['bone_parent'][i])
        if p: ad.edit_bones[n].parent = ad.edit_bones[p]
    bpy.ops.object.mode_set(mode='OBJECT'); ad.display_type = 'STICK'; return rig
def eyeball(name, r, mat, col):
    """the front of the eye is local +Z, up is local +Y; with a real cornea bulge so it catches the light"""
    nr, ns = 40, 56; V = []
    for i in range(nr+1):
        t = math.pi*(i/nr)**1.25; b = .085*math.exp(-(t/.40)**4)
        for k in range(ns): a = 2*math.pi*k/ns; s = r*math.sin(t); V.append((s*math.cos(a), s*math.sin(a), r*(math.cos(t)+b*math.cos(min(t*2.2, math.pi/2)))))
    F = np.array([(i*ns+k, (i+1)*ns+k, (i+1)*ns+(k+1) % ns, i*ns+(k+1) % ns) for i in range(nr) for k in range(ns)]); V = np.array(V); uv = V[F][:, :, :2]/(2*r)*.985+.5; return mesh(name, V, F, mat, col, uv)

def make(col, view_col=None):
    Z = np.load(os.path.join(WK, 'body.npz')); G = np.load(os.path.join(WK, 'gown.npz')); Hr = np.load(os.path.join(WK, 'hair.npz')); names = [str(n) for n in Z['names']]; nn = len(names); view_col = view_col or col; black = (.2, .18, .17)
    M = dict(head=painted('GhostFace', 'head', (-.9, 1.6), .44, .20, radius=(.0026, .0012, .0008), view=(.62, .58, .56)), hands=painted('GhostHands', 'hands', (-1., 1.), .42, .18, radius=(.0026, .0012, .0008), view=(.5, .45, .45)), fore=painted('GhostForearm', 'forearm', (-1., 1.), .40, .25, view=(.6, .56, .54)), nail=painted('GhostNails', 'nail', (-.4, .4), .5, .03, view=(.35, .28, .2)), eye=painted('GhostEye', 'eye', (-.5, .5), .5, .10, coat=1., view=(.75, .76, .75)),
             gown=painted('GownBodice', 'gown', (-1., 1.2), .38, sheen=.04, view=black), strips=painted('GownStrips', 'strip', (-1., 1.2), .3, alpha=True, sheen=.04, view=black, clip='REPEAT'), lace=painted('GownLace', 'lace', (-.5, .5), .2, alpha=True, translucent=.30, view=(.45, .38, .28), clip='REPEAT'),
             mouth=flesh(), button=flat('JetButton', (.006, .006, .007), .16, .6, coat=.8), hair=hair_mat('GhostHair'), lash=hair_mat('GhostLashes', .99, .1, .35))
    for k in ('skirt', 'overskirt', 'ruffle1', 'ruffle2', 'ruffle3'): M[k] = painted('Gown_'+k, k, (-1., 1.2), .38, alpha=True, sheen=.04, view=black, clip='REPEAT')
    t = HS.N('GhostTeeth'); at = t('ShaderNodeAttribute', attribute_name='tooth').outputs['Fac']; nz, n2, n3 = t.noise(420, 5), t.noise(135, 4), t.noise(1300, 4); rn = t('ShaderNodeAttribute', attribute_name='tone').outputs['Fac']; ao = t('ShaderNodeAmbientOcclusion', {'Distance': .0042}, only_local=True, samples=8).outputs['AO']; c = t.mix(t.ramp(nz, .35, .7), (.330, .245, .125, 1), (.170, .105, .045, 1)); c = t.mix(t.ramp(n2, .50, .72), c, (.060, .032, .014, 1)); c = t.mix(rn, c, (.105, .062, .026, 1)); c = t.mix(t.ramp(ao, .30, .88, 1., 0.), c, (.022, .010, .006, 1)); gm = t.mix(t.ramp(n2, .35, .7), (.085, .020, .022, 1), (.028, .008, .010, 1)); t.put(t.b.inputs['Base Color'], t.mix(at, gm, c)); t.put(t.b.inputs['Normal'], t('ShaderNodeBump', {'Strength': 1., 'Distance': .0004, 'Height': t.mth('ADD', t.mth('MULTIPLY', n2, .9), t.mth('ADD', t.mth('MULTIPLY', nz, .35), t.mth('MULTIPLY', n3, .10)))}).outputs[0]); t.put(t.b.inputs['Roughness'], t.ramp(nz, .3, .7, .12, .36)); t.b.inputs['Subsurface'].default_value = .1; t.b.inputs['Subsurface Radius'].default_value = (.002, .001, .0006); t.m.diffuse_color = (.55, .45, .28, 1); M['teeth'] = t.m
    p = HS.pbr('GownPlain', 'floral_jacquard', (1.0, .95, .88), .9, .85, (.25, .95), 1.2, .35, spec=.35); p.diffuse_color = (*black, 1); M['plain'] = p
    root = bpy.data.objects.new('Ghost_Root', None); col.objects.link(root); root.empty_display_size = .6; rig = skeleton(Z, col); rig.parent = root; fl = bpy.data.objects.new('Ghost_Flutter', None); col.objects.link(fl); fl.parent = root; fl.empty_display_size = .1; made = []

    # head, hands and forearms: full detail for rendering, one level less for the viewport
    for lv, cc, hide in ((2, view_col, ''),) if LITE else ((3, col, 'v'), (2, view_col, 'r')):
        V, Vo, F, W, uv = Z['posed%d' % lv], Z['open%d' % lv], Z['F%d' % lv], Z['W%d' % lv][:, :nn], Z['uv%d' % lv]; uh, ok, pg = pages(uv, HEAD, 1, 2); mouth = (pg[:, 0] == 1) & np.isin(pg[:, 1], (0, 2)); k = ok | mouth; v, f, ids = sub(V, F, k); uh[mouth] = .5; pre = 'Ghost_' if lv == 3 else 'GhostView_'
        o = mesh(pre+'Head', v, f, [M['head'], M['mouth']], cc, uh[k], mouth[k].astype('i4')); o.shape_key_add(name='Basis'); s = o.shape_key_add(name='Open'); s.data.foreach_set('co', Vo[ids].astype('f4').ravel()); bind(o, W[ids], names, rig); made.append((o, hide))
        for nm, P, m in (('Hands', HAND, 'hands'), ('Forearms', FORE, 'fore')): uh, ok, pg = pages(uv, P, 1, 2); v, f, ids = sub(V, F, ok); o = mesh(pre+nm, v, f, M[m], cc, uh[ok]); bind(o, W[ids], names, rig); made.append((o, hide))
    # nails
    NV, NF = Z['nails_V'], Z['nails_F']; nv = NV.shape[1]; nx, ny = 9, 15; g = np.stack([np.tile(np.linspace(0, 1, nx), ny), np.repeat(np.linspace(0, 1, ny), nx)], 1); F = np.concatenate([NF+i*nv for i in range(len(NV))]); o = mesh('Ghost_Nails', NV.reshape(-1, 3), F, M['nail'], col, np.tile(g[NF], (len(NV), 1, 1))); W = np.zeros((len(NV)*nv, nn), 'f4')
    for i, b in enumerate(Z['nails_bone']): W[i*nv:(i+1)*nv, names.index(str(b))] = 1
    bind(o, W, names, rig); s = o.modifiers.new('Thick', 'SOLIDIFY'); s.thickness = .0009; s.offset = -1
    # teeth, with the lower row following the jaw
    tv = Z['teeth']; f = Z['teeth_F']; ids, inv = np.unique(f, return_inverse=True); f = inv.reshape(f.shape); lb = Z['teeth_lab'][ids]; o = mesh('Ghost_Teeth', smooth_rim(tv[ids], f), f, M['teeth'], col); a = o.data.attributes.new('tooth', 'FLOAT', 'POINT'); a.data.foreach_set('value', (lb > 0).astype('f4')); a = o.data.attributes.new('tone', 'FLOAT', 'POINT'); a.data.foreach_set('value', (np.random.default_rng(3).random(int(lb.max())+1)**1.6*.75)[lb].astype('f4')); o.shape_key_add(name='Basis'); s = o.shape_key_add(name='Open'); s.data.foreach_set('co', smooth_rim(Z['teeth_open'][ids], f).astype('f4').ravel()); W = np.zeros((len(ids), nn), 'f4'); W[:, names.index('head')] = 1; bind(o, W, names, rig)
    # eyes hang on the head bone and look at a target
    look = bpy.data.objects.new('Ghost_LookAt', None); col.objects.link(look); look.empty_display_size = .08; look.parent = root; look.location = (0, 2.2, 1.7); eyes = []; bpy.context.view_layer.update()
    for i, c in enumerate(Z['eyes']):
        e = eyeball('Ghost_Eye%s' % 'LR'[i], float(Z['eye_r']), M['eye'], col); h = bpy.data.objects.new('Ghost_EyeSocket%s' % 'LR'[i], None); col.objects.link(h); h.empty_display_size = .01; h.parent = rig; h.parent_type = 'BONE'; h.parent_bone = 'head'; bpy.context.view_layer.update(); h.matrix_world = Matrix.Translation(Vector(c)); e.parent = h; tr = e.constraints.new('TRACK_TO'); tr.target = look; tr.track_axis = 'TRACK_Z'; tr.up_axis = 'UP_Y'; eyes.append(e)
    # gown
    zw = float(G['waist'][2]); tex = bpy.data.textures.new('GhostNoise', 'CLOUDS'); tex.noise_scale = .42; tex.noise_depth = 1; tex.cloud_type = 'COLOR'
    def cloth(n, mat, uv, thick=0., flutter=True):
        V, F, W = G[n+'_V'], G[n+'_F'], G[n+'_W']; o = mesh('Gown_'+n, V, F, mat, col, uv); bind(o, W, names, rig)
        if flutter:
            w = np.clip((zw-.15-V[:, 2])/(zw-.15), 0, 1)**1.4; g = o.vertex_groups.new(name='flutter'); q = np.round(w*60).astype(int); [g.add(np.nonzero(q == x)[0].tolist(), x/60, 'REPLACE') for x in range(1, 61) if (q == x).any()]; d = o.modifiers.new('Flutter', 'DISPLACE'); d.texture = tex; d.texture_coords = 'OBJECT'; d.texture_coords_object = fl; d.direction = 'RGB_TO_XYZ'; d.strength = .085; d.mid_level = .5; d.vertex_group = 'flutter'
        if thick: s = o.modifiers.new('Thick', 'SOLIDIFY'); s.thickness = thick; s.offset = -1
        return o
    P = {k: ((i % 4), (i//4), 1, 1) for i, k in enumerate(((0, 1), (1, 1), (2, 1), (3, 0), (0, 3), (1, 3), (2, 3), (3, 2)))}; HT = 2+672/2048; P.update({k: (i, HT-1, 1, 1) for i, k in enumerate(((0, 0), (0, 2), (2, 0), (2, 2)))}); ub, ok, _ = pages(G['bodice_pageuv'], P, HT, 4); assert ok.all(); cloth('bodice', M['gown'], ub, .0012, flutter=False)
    def strip_uv(n):
        F, uv, (wid, full, nr, nc) = G[n+'_F'], G[n+'_uv'].astype('f8'), G[n+'_dim']; u = uv[F].copy(); s = (u[:, :, 0].max(1)-u[:, :, 0].min(1)) > wid*.5; c = u[s][:, :, 0]; u[s, :, 0] = np.where(c < wid*.5, c+wid, c); return np.stack([u[:, :, 0]/wid*.9999, u[:, :, 1]/full*.9999], -1).clip(0, .99999)
    for n in ('skirt', 'overskirt', 'ruffle1', 'ruffle2', 'ruffle3'): cloth(n, M[n], strip_uv(n))
    s, F = G['strips_uv'], G['strips_F']; kk = np.floor(s[F][:, :, 0].min(1)+1e-6); xx = s[F][:, :, 0]-kk[:, None]; cloth('strips', M['strips'], np.stack([((kk % 8)[:, None]+xx.clip(.002, .998))/8, s[F][:, :, 1].clip(.002, .998)], -1))
    for n in ('belt', 'collar'): u = G[n+'_uv'][G[n+'_F']]; cloth(n, M['plain'], np.stack([u[:, :, 1]/.25295, u[:, :, 0]/.38360], -1), .0015, flutter=False)
    for n in ('lace_neck', 'lace_neck2', 'lace_wristL', 'lace_wristR'): u = G[n+'_uv'][G[n+'_F']]; h = float(G[n+'_dim'][1]); cloth(n, M['lace'], np.stack([u[:, :, 0]/.160, .98-(1-u[:, :, 1]/h)*.90], -1), flutter=False)
    VV, FF, nb = [], [], 0
    for p_, q in zip(G['buttons_P'], G['buttons_N']):
        z = Vector(q.tolist()).normalized(); x_ = z.cross(Vector((0, 0, 1))).normalized(); y_ = z.cross(x_)
        for i in range(9):
            a = math.pi*i/8*.62; VV += [np.array(p_)+np.array(x_)*.0062*math.sin(a)*math.cos(b)+np.array(y_)*.0062*math.sin(a)*math.sin(b)+np.array(z)*(.0046*math.cos(a)-.0010) for b in np.linspace(0, 2*math.pi, 16, endpoint=False)]
        FF += [(nb+i*16+j, nb+(i+1)*16+j, nb+(i+1)*16+(j+1) % 16, nb+i*16+(j+1) % 16) for i in range(8) for j in range(16)]; nb += 144
    VV = np.array(VV); o = mesh('Gown_Buttons', VV, FF, M['button'], col); w = np.zeros((len(VV), nn), 'f4'); k = np.clip((VV[:, 2]-zw)/.25, 0, 1); w[:, names.index('chest')] = k; w[:, names.index('spine')] = 1-k; bind(o, w, names, rig)
    # hair, brows, lashes, loose threads (radius in metres)
    r = Hr['rad']; ch = Hr['chest']; strands('Ghost_Hair', Hr['scalp'], .000062*r, M['hair'], col, ch, rig, 14); strands('Ghost_HairLoose', Hr['fly'], .000045*r, M['hair'], col, ch, rig, 4); e6 = np.linspace(1, .25, 6); strands('Ghost_Brows', Hr['brow'], .000055*e6, M['lash'], col, None, rig, 2); strands('Ghost_Lashes', Hr['lash'], .000062*e6, M['lash'], col, None, rig, 2)
    th = HS.plain('GownThread', (.045, .036, .028), .9); th.diffuse_color = (.2, .17, .14, 1); o = strands('Gown_Threads', G['threads'], np.full(G['threads'].shape[1], .00016), th, col, None, None, 6, par=rig)
    for o, h in made: o.hide_viewport = h == 'v'; o.hide_render = h == 'r'
    # a breath of dark mist round the hem
    s = HS.N('GhostMist'); s.t.nodes.remove(s.b); p = s('ShaderNodeTexCoord').outputs['Object']; dr = s('ShaderNodeMapping', {0: p, 3: (1.7, 1.7, .9)}); dr.name = 'Drift'; q = s('ShaderNodeSeparateXYZ', {0: p}).outputs; rad = s.mth('SQRT', s.mth('ADD', s.mth('MULTIPLY', q[0], q[0]), s.mth('MULTIPLY', q[1], q[1]))); body = s.mth('MULTIPLY', s.ramp(rad, .34, .74, 1., 0.), s.mth('MULTIPLY', s.ramp(q[2], .0, .06), s.ramp(q[2], .10, .75, 1., 0.))); dn = s.mth('MULTIPLY', s.ramp(s.noise(2.4, 6, dr.outputs[0]), .46, .72), body)
    s.put(s.out.inputs[1], s('ShaderNodeVolumePrincipled', {'Color': (.05, .055, .07, 1), 'Density': s.mth('MULTIPLY', dn, 5.)}).outputs[0]); mb = HS.box('Ghost_Mist', (-.85, -.85, 0), (.85, .85, 1.0), s.m, col, 1, 0); mb.display_type = 'WIRE'; mb.parent = root; mb.hide_viewport = True
    print('GHOST built, height %.2f' % float(Z['height']), 'objects', len(col.objects)); return dict(root=root, rig=rig, flutter=fl, look=look, eyes=eyes, mats=M, height=float(Z['height']), eye_pos=Z['eyes'].copy())
def open_mouth(frames):
    """[(frame, 0..1)] for head and teeth"""
    for n in ('Ghost_Head', 'GhostView_Head', 'Ghost_Teeth'):
        if n not in bpy.data.objects: continue
        b = bpy.data.objects[n].data.shape_keys.key_blocks['Open']
        for f, v in frames: b.value = v; b.keyframe_insert('value', frame=f)
