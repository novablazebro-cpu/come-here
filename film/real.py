"""What makes the picture look photographed: real cloth with seams and ribbing, real hair, real wood, a real carpet. Called while the parts are built (Blender 3.6).
The photos lie in textures/real (Poly Haven, CC0). Every photo is laid out at its true size."""
import bpy, math, os, random, sys
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D); sys.path[:0] = [D, R]
import house as HS, ghost as GH
SIZE = dict(jogging_melange=.2735, rough_linen=.271, dark_wood=2.0, black_walnut_veneer_02=1.0, wood_table_worn=.55, dirty_carpet=.60, denim_fabric=.10, floral_jacquard=.25)
ON = os.path.exists(os.path.join(HS.TX, 'real', 'jogging_melange_Diffuse.jpg'))
ss = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((np.asarray(x, 'f8')-a)/(b-a), 0, 1))


def co(o): a = np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get('co', a); return a.reshape(-1, 3)
def attr(o, name, v):
    v = np.asarray(v, 'f4'); a = o.data.attributes.new(name, 'FLOAT_VECTOR' if v.ndim == 2 else 'FLOAT', 'POINT'); a.data.foreach_set('vector' if v.ndim == 2 else 'value', v.ravel())
def uv_density(o, per_metre):
    """scales the layout so that one photo covers its true size"""
    me = o.data; u = np.empty(len(me.loops)*2); L = me.uv_layers[0].data; L.foreach_get('uv', u); u = u.reshape(-1, 2); st = np.array([p.loop_start for p in me.polygons]); n = np.array([p.loop_total for p in me.polygons]); ar = np.array([p.area for p in me.polygons]); q = n == 4; a = u[st[q][:, None]+np.arange(4)]; s = .5*np.abs((a[:, :, 0]*np.roll(a[:, :, 1], -1, 1)-np.roll(a[:, :, 0], -1, 1)*a[:, :, 1]).sum(1)); d = np.median(np.sqrt(s/np.maximum(ar[q], 1e-12))); L.foreach_set('uv', (u*per_metre/d).astype('f4').ravel()); me.uv_layers[0].name = 'UVMap'; return d
def border(o, only=None):
    """distance in metres over the cloth to its open edge (only those points for which `only` holds), and the length along that edge"""
    import heapq
    V = co(o); c = {}
    for f in o.data.polygons:
        for k in f.edge_keys: c[k] = c.get(k, 0)+1
    rim = {}; [(rim.setdefault(a, []).append(b), rim.setdefault(b, []).append(a)) for (a, b), n in c.items() if n == 1]; G = {}
    for a, b in c: l = float(np.linalg.norm(V[a]-V[b])); G.setdefault(a, []).append((b, l)); G.setdefault(b, []).append((a, l))
    al = {}; left = set(rim)
    while left:
        s = left.pop(); al[s] = 0.; p = s
        while True:
            n = [x for x in rim[p] if x in left]
            if not n: break
            al[n[0]] = al[p]+float(np.linalg.norm(V[p]-V[n[0]])); p = n[0]; left.discard(p)
    d = np.full(len(V), 9.); own = np.zeros(len(V)); h = [(0., v) for v in rim if only is None or only(V[v])]
    for _, v in h: d[v] = 0; own[v] = al[v]
    heapq.heapify(h)
    while h:
        e, v = heapq.heappop(h)
        if e > d[v]: continue
        for w, l in G[v]:
            if e+l < d[w]-1e-9: d[w] = e+l; own[w] = own[v]; heapq.heappush(h, (e+l, w))
    return d, own


# ---------------------------------------------------------------- cloth
def photo(n, base, uv='UVMap', scale=1., rot=0.):
    """colour, roughness, normal and height of one photo set"""
    u = n('ShaderNodeUVMap', uv_map=uv).outputs[0]
    if scale != 1. or rot: u = n('ShaderNodeMapping', {'Vector': u, 'Scale': (scale,)*3, 'Rotation': (0, 0, rot)}).outputs[0]
    t = lambda s, d: n('ShaderNodeTexImage', {0: u}, image=HS.img('real/%s_%s.jpg' % (base, s), d)).outputs[0]; return t('Diffuse', False), t('Rough', True), t('nor_gl', True), t('Displacement', True)
def fabric(name, base, tint, contrast=1., rough=(.75, 1.), nrm=1., sheen=.35, spec=.18, ribs=False, seams=False, fade=.16, lint=0., scale=1., translucent=0., stain=0.):
    """woven or knitted cloth from a photo; tint = the wanted average colour (linear)"""
    n = HS.N(name); c, r, nm, h = photo(n, base, scale=scale); MEAN = dict(jogging_melange=(.4508, .4338, .3968), rough_linen=(.2831, .4072, .6105), denim_fabric=(.1, .1, .1)).get(base, (.3, .3, .3)); pos = n('ShaderNodeNewGeometry').outputs['Position']; ob = n('ShaderNodeTexCoord').outputs['Object']
    g = n('ShaderNodeRGBToBW', {0: c}).outputs[0]; m = .2126*MEAN[0]+.7152*MEAN[1]+.0722*MEAN[2]; g = n.mth('POWER', n.mth('DIVIDE', g, m), contrast)                       # brightness around 1: threads and flecks
    c = n('ShaderNodeVectorMath', {0: tint, 1: n('ShaderNodeCombineXYZ', {0: g, 1: g, 2: g}).outputs[0]}, operation='MULTIPLY').outputs[0]
    big = n.noise(4.5, 5, ob); c = n.mix(1, c, n('ShaderNodeCombineXYZ', {k: n.ramp(big, .32, .68, 1-fade, 1+fade) for k in range(3)}).outputs[0], 'MULTIPLY')
    if stain: q = n.noise(7., 6, ob); c = n.mix(n.ramp(q, .56, .70, 0, stain), c, (.10, .075, .045, 1), 'MULTIPLY')
    if lint: q = n('ShaderNodeTexVoronoi', {'Vector': n('ShaderNodeVectorMath', {0: ob, 1: (1., 1., .35)}, operation='MULTIPLY').outputs[0], 'Scale': 95.}, feature='F1'); c = n.mix(n.mth('MULTIPLY', n.ramp(q.outputs['Distance'], .10, .02, 0, lint), n.ramp(n('ShaderNodeSeparateXYZ', {0: q.outputs['Color']}).outputs[0], .80, .82, 0, 1)), c, (.42, .41, .39, 1))
    b = n.mth('MULTIPLY', h, 0.); dist = .0010
    if ribs:
        a = n('ShaderNodeAttribute', attribute_name='rib'); x = n('ShaderNodeSeparateXYZ', {0: a.outputs['Vector']}); mk = n('ShaderNodeAttribute', attribute_name='ribm').outputs['Fac']; k = n('ShaderNodeAttribute', attribute_name='ribn').outputs['Fac']; w = n.mth('SINE', n.mth('MULTIPLY', n.mth('ARCTAN2', x.outputs[1], x.outputs[0]), k)); w = n.mth('MULTIPLY', n.ramp(w, -.75, .55, 0., 1.), mk); b = n.mth('ADD', b, n.mth('MULTIPLY', w, 1.1)); c = n.mix(n.mth('MULTIPLY', mk, n.ramp(w, .0, .55, .42, 0)), c, (.25, .25, .25, 1), 'MULTIPLY')
    if seams:                                                                           # a groove where two pieces meet, a row of stitches on both sides
        d = n('ShaderNodeAttribute', attribute_name='seam').outputs['Fac']; al = n('ShaderNodeAttribute', attribute_name='along').outputs['Fac']; gr = n.ramp(n.mth('ABSOLUTE', d), 0., .0020, 1., 0.); e = n.mth('SUBTRACT', n.mth('ABSOLUTE', d), .0055); row = n.ramp(n.mth('ABSOLUTE', e), .0002, .0011, 1., 0.); dash = n.ramp(n.mth('SINE', n.mth('MULTIPLY', al, 2*math.pi/.0034)), -.5, .1, 0., 1.); st = n.mth('MULTIPLY', row, dash); pull = n.ramp(n.mth('ABSOLUTE', e), 0., .0035, 1., 0.)
        b = n.mth('ADD', b, n.mth('SUBTRACT', n.mth('MULTIPLY', st, .7), n.mth('ADD', n.mth('MULTIPLY', gr, 1.3), n.mth('MULTIPLY', pull, .8)))); c = n.mix(n.mth('MULTIPLY', gr, .6), c, (.3, .3, .3, 1), 'MULTIPLY'); c = n.mix(n.mth('MULTIPLY', st, .5), c, (min(1, tint[0]*1.9), min(1, tint[1]*1.9), min(1, tint[2]*1.9), 1))
    n.put(n.b.inputs['Base Color'], c); n.put(n.b.inputs['Roughness'], n.ramp(r, 0, 1, *rough)); n.b.inputs['Specular'].default_value = spec; n.b.inputs['Sheen'].default_value = sheen; n.b.inputs['Sheen Tint'].default_value = .6
    nn = n('ShaderNodeNormalMap', {0: nrm, 1: nm}, uv_map='UVMap').outputs[0]
    if ribs or seams: nn = n('ShaderNodeBump', {'Strength': 1., 'Distance': dist, 'Height': b, 'Normal': nn}).outputs[0]
    n.put(n.b.inputs['Normal'], nn)
    if translucent: n.put(n.out.inputs[0], n('ShaderNodeMixShader', {0: translucent, 1: n.b.outputs[0], 2: n('ShaderNodeBsdfTranslucent', {0: c}).outputs[0]}).outputs[0])
    n.m.diffuse_color = (*[min(1, v**.4545) for v in tint], 1); return n.m
def clothes(rig, tint=(.088, .091, .099)):
    """charcoal melange hoodie: ribbed waist and cuffs, seams with stitches, a hem round the hood; washed jeans"""
    ho, hd, jn = (bpy.data.objects[k] for k in ('Hoodie', 'Hood', 'Jeans')); m = fabric('HoodieKnit', 'jogging_melange', tint, 1.75, (.80, 1.), 1., .45, .16, True, True, .14, .55)
    for o in (ho, hd): uv_density(o, 1/SIZE['jogging_melange']); o.data.materials.clear(); o.data.materials.append(m)
    V = co(ho); B = {b.name: b for b in rig.data.bones}; rib = np.zeros((len(V), 3)); rm = np.zeros(len(V)); rn = np.zeros(len(V)); se = np.full(len(V), 1.); al = np.zeros(len(V)); ang = np.arctan2(V[:, 1]-.0, V[:, 0]); tz = .932; low = (V[:, 2] < 1.02) & (np.abs(V[:, 0]) < .235)
    rib[low] = np.c_[np.cos(ang), np.sin(ang), 0*ang][low]; rn[low] = 236.; rm = np.where(low, ss(tz+.003, tz-.003, V[:, 2]), rm); se = np.where(low, V[:, 2]-tz, se); al = np.where(low, ang*.175, al); d, _ = border(ho)
    for s in 'LR':
        p, q = np.array(B['fore.'+s].head_local), np.array(B['hand.'+s].head_local); a = (q-p)/np.linalg.norm(q-p); t = (V-p) @ a; r = V-p-t[:, None]*a; e1 = np.cross(a, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1); on = (np.linalg.norm(r, axis=1) < .10) & (t > .10) & (d < .16) & ~((V[:, 2] < .93) & (np.abs(V[:, 0]) < .20)); th = np.arctan2(r @ e2, r @ e1); rib[on] = np.c_[np.cos(th), np.sin(th), 0*th][on]; rn[on] = 58.; rm = np.where(on, ss(.053, .047, d), rm); se = np.where(on, d-.050, se); al = np.where(on, th*.042, al)
    for k, v in (('rib', rib), ('ribm', rm), ('ribn', rn), ('seam', se), ('along', al)): attr(ho, k, v)
    V = co(hd); d, own = border(hd, lambda p: p[1] < -.10); mid = np.abs(V[:, 0]); s1 = d-.026; s2 = V[:, 0]; top = V[:, 2] > 1.50; se = np.where((np.abs(s2) < np.abs(s1)) & top, s2, s1); al = np.where((np.abs(s2) < np.abs(s1)) & top, np.arctan2(V[:, 2]-1.55, V[:, 1]+.05)*.14, own)
    for k, v in (('rib', np.zeros((len(V), 3))), ('ribm', 0*d), ('ribn', 0*d), ('seam', se), ('along', al)): attr(hd, k, v)
    print('SET cloth: hoodie ribbed %d points, hood hem %d points' % ((rm > .5).sum(), (np.abs(s1) < .006).sum()))


# ---------------------------------------------------------------- hair
def hair(m, col):
    """his own short hair and the stubble; the stubble follows the skin when the face moves"""
    z = np.load(os.path.join(D, 'man_hair.npz')); H, S = z['hair'], z['beard']; rig = m['rig']; mt = GH.hair_mat('ManScalpHair', .84, .42, .34, .42); mt2 = GH.hair_mat('ManStubble', .86, .40, .36, .45); g = np.random.default_rng(4); k = H.shape[1]
    a = GH.strands('Man_ScalpHair', H, np.linspace(1, .30, k)*.000042, mt, col, None, rig, 1, ('head', 'head')); a.data.attributes['rad'].data.foreach_set('value', (g.uniform(.75, 1.25, len(H))[:, None]*np.linspace(1, .30, k)*.000042).astype('f4').ravel())
    k = S.shape[1]; b = GH.strands('Man_Stubble', S, np.linspace(1, .7, k)*.000040, mt2, col, None, rig, 1, ('head', 'head')); b.data.attributes['rad'].data.foreach_set('value', (g.uniform(.7, 1.25, len(S))[:, None]*np.linspace(1, .7, k)*.000040).astype('f4').ravel())
    f = m['face']; P = np.empty(len(f.data.vertices)*3); f.data.shape_keys.key_blocks['Basis'].data.foreach_get('co', P); P = P.reshape(-1, 3); kd = KDTree(len(P)); [kd.insert(q, j) for j, q in enumerate(P.tolist())]; kd.balance(); i = np.array([kd.find(q)[1] for q in S[:, 0].tolist()]); b.shape_key_add(name='Basis')
    for nm in ('Shut', 'Fear', 'Agape'): Q = np.empty(len(P)*3); f.data.shape_keys.key_blocks[nm].data.foreach_get('co', Q); d = (Q.reshape(-1, 3)-P)[i]; b.shape_key_add(name=nm).data.foreach_set('co', (S+d[:, None]).astype('f4').ravel())
    m['more'] = [b]; print('SET hair: %d on the head, %d stubble' % (len(H), len(S))); return a, b


# ---------------------------------------------------------------- wood
def grain(o, size, seed=0):
    """the grain runs along the longest side of every board; each board shows another part of the photo"""
    V = co(o); e = V.max(0)-V.min(0); L = int(e.argmax()); r = random.Random(o.name+str(seed)); ou, ov = r.random(), r.random(); la = o.data.uv_layers.get('UVMap') or o.data.uv_layers.new(name='UVMap')
    for p in o.data.polygons:
        n = max(range(3), key=lambda i: abs(p.normal[i])); t = [i for i in range(3) if i != n]; u, v = (L, [i for i in t if i != L][0]) if L in t else (t[0], t[1])
        for li in p.loop_indices: c = V[o.data.loops[li].vertex_index]; la.data[li].uv = (c[u]/size+ou, (c[v]+.37*c[n])/size+ov)
def wood(name, base, val=1., tint=(1, 1, 1), sat=1., rough=(.25, .75), nrm=1., coat=.0, wear=.5, flat=0., pits=.5):
    """old varnished wood: photo, dull and shiny patches, dust on top, worn pale edges"""
    n = HS.N(name); c, r, nm, h = photo(n, base); pos = n('ShaderNodeNewGeometry'); ob = n('ShaderNodeTexCoord').outputs['Object']; c = n.mix(flat, c, (*dict(dark_wood=(.109, .023, .009), wood_table_worn=(.087, .028, .007)).get(base, (.2, .15, .1)), 1)) if flat else c; c = n('ShaderNodeHueSaturation', {'Saturation': sat, 'Value': val, 'Color': c}).outputs[0]; c = n.mix(1, c, (*tint, 1), 'MULTIPLY'); a = n.noise(3.2, 6, ob); f = n.noise(46, 5, ob)
    up = n('ShaderNodeSeparateXYZ', {0: pos.outputs['Normal']}).outputs[2]; du = n.mth('MULTIPLY', n.ramp(up, .55, .95), n.ramp(a, .30, .72, .10, .42)); c = n.mix(du, c, (.17, .155, .135, 1))
    n.put(n.b.inputs['Base Color'], c); q = n.ramp(r, 0, 1, *rough); q = n.mth('ADD', q, n.ramp(a, .35, .65, -.07, .10)); n.put(n.b.inputs['Roughness'], n.mth('MINIMUM', n.mth('ADD', q, n.mth('MULTIPLY', du, .5)), .95)); n.b.inputs['Specular'].default_value = .45; n.b.inputs['Clearcoat'].default_value = coat; n.b.inputs['Clearcoat Roughness'].default_value = .25
    nn = n('ShaderNodeNormalMap', {0: nrm, 1: nm}, uv_map='UVMap').outputs[0]; n.put(n.b.inputs['Normal'], n('ShaderNodeBump', {'Strength': pits, 'Distance': .0010, 'Height': n.ramp(n.noise(130, 3, ob), .30, .42), 'Normal': nn}).outputs[0]); return n.m
def furniture():
    """bed and nightstand in real wood instead of floorboards"""
    a, b = wood('BedOldWood', 'dark_wood', .72, (.74, .75, .72), .47, (.30, .74), 1., .12, flat=.60), wood('NightstandWood', 'black_walnut_veneer_02', .80, (1., .86, .72), .88, (.22, .55), 1., pits=.07); k = 0
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.name.startswith(('Bed', 'Night')) and o.data.materials and o.data.materials[0] and o.data.materials[0].name.startswith('BedWood'): bd = o.name.startswith('Bed'); o.data.materials[0] = a if bd else b; grain(o, SIZE['dark_wood' if bd else 'black_walnut_veneer_02']); k += 1
    rub({'BedOldWood': (.17, .095, .055), 'NightstandWood': (.20, .125, .070)}); print('SET furniture: boards in real wood', k)


# ---------------------------------------------------------------- bedding
def linen(): return dict(sheet=fabric('SheetLinen', 'rough_linen', (.50, .47, .41), 1.5, (.8, 1), 1., .20, .14, fade=.07, stain=.10, translucent=.08), duvet=fabric('BlanketLinen', 'rough_linen', (.150, .180, .222), 2.3, (.8, 1), 1.3, .30, .14, fade=.12, stain=.14, scale=.60), cloth=fabric('CurtainLinen', 'rough_linen', (.20, .20, .19), 1.6, (.8, 1), 1., .15, .12, fade=.12, stain=.25, translucent=.35))
def lay_uv(o, ny, nx, w, h, base='rough_linen'):
    """threads run straight along the sheet, however it is folded"""
    li = np.empty(len(o.data.loops), 'i4'); o.data.loops.foreach_get('vertex_index', li); la = o.data.uv_layers.get('UVMap') or o.data.uv_layers.new(name='UVMap'); u = np.stack([li % nx/(nx-1)*w, li//nx/(ny-1)*h], 1)/SIZE[base]; la.data.foreach_set('uv', u.astype('f4').ravel())


# ---------------------------------------------------------------- the carpet in the hall
def runner(o=None):
    """worn wool runner: loops of yarn from a photo, dyed with an old floral pattern, stripes along both edges"""
    o = o or bpy.data.objects.get('Runner')
    if not o: return
    V = co(o); nx = 25; ny = len(V)//nx; w, l = 1.08, 12.4; la = o.data.uv_layers.get('UVMap') or o.data.uv_layers.new(name='UVMap'); li = np.empty(len(o.data.loops), 'i4'); o.data.loops.foreach_get('vertex_index', li); la.data.foreach_set('uv', np.stack([li % nx/(nx-1)*w, li//nx/(ny-1)*l], 1).astype('f4').ravel())
    n = HS.N('RunnerWool'); u = n('ShaderNodeUVMap', uv_map='UVMap').outputs[0]; at = lambda b, s, k, d: n('ShaderNodeTexImage', {0: n('ShaderNodeMapping', {'Vector': u, 'Scale': (1/k, 1/k, 1)}).outputs[0]}, image=HS.img(('real/' if b == 'dirty_carpet' else '')+'%s_%s.jpg' % (b, s), d)).outputs[0]; S = .60*.72
    y = n('ShaderNodeRGBToBW', {0: at('dirty_carpet', 'Diffuse', S, False)}).outputs[0]; y = n.mth('POWER', n.mth('DIVIDE', y, .030), .85); p = n('ShaderNodeRGBToBW', {0: at('floral_jacquard', 'Diffuse', .62, False)}).outputs[0]; x = n('ShaderNodeSeparateXYZ', {0: u}).outputs[0]; e = n.mth('MINIMUM', x, n.mth('SUBTRACT', w, x)); wear = n.noise(1.7, 6, u, '3D')
    c = n.mix(n.ramp(p, .10, .30), (.050, .010, .010, 1), (.135, .080, .036, 1)); bd = n.mix(n.ramp(p, .10, .30), (.012, .014, .022, 1), (.115, .075, .036, 1)); c = n.mix(n.ramp(e, .150, .148), c, bd)
    for q, t in ((.155, .004), (.035, .005), (.145, .002)): c = n.mix(n.ramp(n.mth('ABSOLUTE', n.mth('SUBTRACT', e, q)), t, t*.7), c, (.150, .100, .045, 1))
    c = n.mix(n.ramp(wear, .44, .70, 0, .75), c, (.070, .062, .050, 1)); c = n.mix(1, c, n('ShaderNodeCombineXYZ', {k: y for k in range(3)}).outputs[0], 'MULTIPLY'); n.put(n.b.inputs['Base Color'], c); n.b.inputs['Roughness'].default_value = .95; n.b.inputs['Specular'].default_value = .10; n.b.inputs['Sheen'].default_value = .35
    nn = n('ShaderNodeNormalMap', {0: 1.3, 1: at('dirty_carpet', 'nor_gl', S, True)}, uv_map='UVMap').outputs[0]; n.put(n.b.inputs['Normal'], n('ShaderNodeBump', {'Strength': 1., 'Distance': .0045, 'Height': at('dirty_carpet', 'Displacement', S, True), 'Normal': nn}).outputs[0]); o.data.materials.clear(); o.data.materials.append(n.m); print('SET runner in wool')


def screen():
    """finger marks on the glass of the phone"""
    m = bpy.data.materials.get('PhoneScreen')
    if not m: return
    t = m.node_tree; b = next(x for x in t.nodes if x.type == 'BSDF_PRINCIPLED'); tc = t.nodes.new('ShaderNodeTexCoord'); a = t.nodes.new('ShaderNodeTexNoise'); a.inputs['Scale'].default_value = 75; a.inputs['Detail'].default_value = 4; a.inputs['Distortion'].default_value = 1.4; r = t.nodes.new('ShaderNodeMapRange'); r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = .45, .72, .07, .26; t.links.new(tc.outputs['Object'], a.inputs['Vector']); t.links.new(a.outputs[0], r.inputs[0]); t.links.new(r.outputs[0], b.inputs['Roughness'])


def mirror_glass():
    """the glass of the mirror reflects sharply; only its carved frame stays dull"""
    for m in bpy.data.materials:
        if not m.name.startswith('ornate_mirror') or not m.use_nodes or m.node_tree.nodes.get('GlassMask'): continue
        t = m.node_tree; b = next(x for x in t.nodes if x.type == 'BSDF_PRINCIPLED'); r = b.inputs['Roughness'].links[0].from_socket; k = t.nodes.new('ShaderNodeMapRange'); k.name = 'GlassMask'; k.interpolation_type = 'SMOOTHSTEP'; k.inputs[1].default_value, k.inputs[2].default_value = .10, .22; t.links.new(r, k.inputs[0]); q = t.nodes.new('ShaderNodeMath'); q.operation = 'MULTIPLY'; t.links.new(r, q.inputs[0]); t.links.new(k.outputs[0], q.inputs[1]); t.links.new(q.outputs[0], b.inputs['Roughness'])
        n = next((x for x in t.nodes if x.type == 'NORMAL_MAP'), None)
        if n: a = t.nodes.new('ShaderNodeMapRange'); a.inputs[3].default_value = .04; t.links.new(k.outputs[0], a.inputs[0]); t.links.new(a.outputs[0], n.inputs['Strength'])
        print('SET mirror glass clear:', m.name)


# ---------------------------------------------------------------- her hair
def locks(P, n=430, seed=6, tight=.20):
    """(strands, points, 3): long wet hair falls apart into single locks with gaps between them instead of one even curtain"""
    m, k = P.shape[:2]; g = np.random.default_rng(seed); s = np.linspace(0, 1, k); q = np.concatenate([P[:, int(k*f)] for f in (.35, .6, .85, .99)], 1).astype('f4'); c = g.choice(m, n, replace=False); own = np.empty(m, int)
    for _ in range(4):
        for a in range(0, m, 2000): own[a:a+2000] = ((q[a:a+2000, None]-q[c][None] if _ == 0 else q[a:a+2000, None]-cen[None])**2).sum(2).argmin(1)
        cen = np.stack([q[own == i].mean(0) if (own == i).any() else q[c[i]] for i in range(n)])
    C = np.stack([P[own == i].mean(0) if (own == i).any() else P[c[i]] for i in range(n)]); w = ss(.12, .55, s)[None, :, None]; t = tight*g.uniform(.6, 1.7, n)[own][:, None, None]*(1-.55*ss(.75, 1., s))[None, :, None]; Q = P+(C[own]+(P-C[own])*t-P)*w
    ph, am, wl = g.uniform(0, 6.28, (n, 3)), g.uniform(.0015, .0060, (n, 1)), g.uniform(1.2, 2.6, (n, 1)); L = np.stack([np.sin(2*math.pi*wl*s[None]+ph[:, i:i+1]) for i in range(3)], 2)*am[:, None]*np.array([1, .45, 0]); return (Q+(L-L[:, :1])[own]*ss(.2, .8, s)[None, :, None]+g.normal(0, .0004, (m, 1, 3))*w).astype('f4'), own
def single(Q, seed=12, stray=.05):
    """no two hairs run alike: each one waves a little in its own way, so the light breaks up on them; some have come loose from their lock"""
    m, k = Q.shape[:2]; g = np.random.default_rng(seed); s = np.linspace(0, 1, k); L = np.linalg.norm(np.diff(Q, axis=1), axis=2).sum(1); t = np.concatenate([np.zeros((m, 1)), np.cumsum(np.linalg.norm(np.diff(Q, axis=1), axis=2), 1)], 1); d = np.zeros_like(Q, 'f8')
    for lo, hi, a, n in ((.045, .10, .00050, 2), (.12, .30, .0016, 2)):
        for _ in range(n): wl = g.uniform(lo, hi, (m, 1)); amp = a*np.exp(g.normal(0, .55, (m, 1))); v = g.normal(size=(m, 3))*[1, .8, .15]; d += (np.sin(2*np.pi*t/wl+g.uniform(0, 6.28, (m, 1)))*amp)[..., None]*v[:, None]
    f = g.random(m) < stray; v = g.normal(size=(m, 3))*[1, .8, .1]; wl = g.uniform(.25, .60, (m, 1)); d += ((np.sin(2*np.pi*t/wl+g.uniform(0, 6.28, (m, 1)))*.55+s[None]*.8)*(g.uniform(.004, .017, (m, 1))*f[:, None]))[..., None]*v[:, None]
    return (Q+d*ss(.0, .16, s)[None, :, None]).astype('f4')
def strings(Q, own, seed=21, per=8, loose=.06):
    """wet hair sticks together in thin strings with dark gaps between them; returns the strands and which string each one belongs to"""
    m, k = Q.shape[:2]; g = np.random.default_rng(seed); s = np.linspace(0, 1, k); q = np.concatenate([Q[:, int((k-1)*f)] for f in (.45, .75, 1.)], 1).astype('f8'); sub = np.zeros(m, int); n = 0
    for i in range(own.max()+1):
        j = np.nonzero(own == i)[0]; c = max(1, round(len(j)/per))
        if len(j) == 0: continue
        cc = q[g.choice(j, c, replace=False)]
        for _ in range(3): a = ((q[j][:, None]-cc[None])**2).sum(2).argmin(1); cc = np.stack([q[j][a == z].mean(0) if (a == z).any() else cc[z] for z in range(c)])
        sub[j] = n+a; n += c
    C = np.zeros((n, k, 3)); np.add.at(C, sub, Q); cnt = np.bincount(sub, minlength=n); C /= np.maximum(cnt, 1)[:, None, None]; w = ss(.02, .20, s)[None]*g.uniform(.74, .95, (n, 1))[sub]; w = np.where((g.random(m) < loose)[:, None], .15*w, w)
    t = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(C, axis=1), axis=2), 1)], 1); W = np.zeros_like(C)
    for _ in range(2): wl = g.uniform(.11, .28, (n, 1)); amp = .0021*np.exp(g.normal(0, .5, (n, 1))); v = g.normal(size=(n, 3))*[1, .8, .1]; W += (np.sin(2*np.pi*t/wl+g.uniform(0, 6.28, (n, 1)))*amp)[..., None]*v[:, None]
    W += (g.normal(size=(n, 3))*[.0022, .0040, 0])[:, None]; return (Q+(C[sub]-Q)*w[..., None]+(W*ss(.03, .40, s)[None, :, None])[sub]).astype('f4'), sub
def ghost_hair():
    """darker, wetter hair in locks"""
    o = bpy.data.objects.get('Ghost_Hair_src') or bpy.data.objects.get('Ghost_Hair')
    if not o: return
    V = co(o); k = 40; P = V.reshape(-1, k, 3); Q, own = locks(P); Q = single(Q); Q, sub = strings(Q, own); o.data.vertices.foreach_set('co', Q.ravel()); g = np.random.default_rng(3); attr(o, 'crnd', np.repeat(np.clip(g.random(sub.max()+1)[sub]+g.normal(0, .07, len(P)), 0, 1), k)); r = (.000080*np.interp(np.linspace(0, 1, k), [0, .7, 1], [1, .9, .45]))[None]*g.uniform(.75, 1.3, len(P))[:, None]; o.data.attributes['rad'].data.foreach_set('value', np.broadcast_to(r, (len(P), k)).astype('f4').ravel()); o.data.update()
    for m in {x for ob in bpy.data.objects if ob.name.startswith('Ghost_Hair') for x in ob.data.materials}:
        for n in m.node_tree.nodes:
            if n.type == 'BSDF_HAIR_PRINCIPLED': n.inputs['Melanin'].default_value = 1.; n.inputs['Melanin Redness'].default_value = .0; n.inputs['Roughness'].default_value = .16; n.inputs['Radial Roughness'].default_value = .30; n.inputs['Coat'].default_value = .10; n.inputs['Random Roughness'].default_value = .6; n.inputs['Random Color'].default_value = .17; at = m.node_tree.nodes.new('ShaderNodeAttribute'); at.attribute_name = 'crnd'; m.node_tree.links.new(at.outputs['Fac'], n.inputs['Random'])
    print('SET her hair: %d strands in %d locks and %d strings' % (len(P), own.max()+1, sub.max()+1))


# ---------------------------------------------------------------- age on walls, panels and floors
class Old(HS.N):
    """the same small language as house.N, but for a material that exists already"""
    def __init__(s, m): s.m, s.t, s.k = m, m.node_tree, 60; s.b = next(x for x in s.t.nodes if x.type == 'BSDF_PRINCIPLED'); s.out = next(x for x in s.t.nodes if x.type == 'OUTPUT_MATERIAL')
    def now(s, name): i = s.b.inputs[name]; return i.links[0].from_socket if i.links else tuple(i.default_value) if hasattr(i.default_value, '__len__') else i.default_value
def edges(m, colour, amount=.75, seed=0):
    """a rubbed version of a material for the bevelled edges of boards: the polish is gone there, in patches"""
    e = m.copy(); e.name = m.name+'_Edge'; n = Old(e); pos = n('ShaderNodeNewGeometry').outputs['Position']; k = n.mth('MULTIPLY', n.ramp(n.noise(21+seed, 6, pos), .40, .56), n.ramp(n.noise(3.1, 3, pos), .30, .62, .25, 1.)); k = n.mth('MULTIPLY', k, amount); n.put(n.b.inputs['Base Color'], n.mix(k, n.now('Base Color'), (*colour, 1))); n.put(n.b.inputs['Roughness'], n.mth('MINIMUM', n.mth('ADD', n.now('Roughness'), n.mth('MULTIPLY', k, .25)), .95)); return e
def rub(J):
    """gives every bevelled board its worn edges. J: material name -> colour of the bare wood"""
    E, k = {}, 0
    for o in bpy.data.objects:
        if o.type != 'MESH' or not o.data.materials or not o.data.materials[0]: continue
        nm = o.data.materials[0].name; bv = [x for x in o.modifiers if x.type == 'BEVEL']
        if nm not in J or not bv or len(o.data.materials) != 1: continue
        if nm not in E: E[nm] = edges(o.data.materials[0], J[nm])
        o.data.materials.append(E[nm]); bv[-1].material = 1; k += 1
    print('SET worn edges on', k, 'boards')
def weather():
    """a house nobody cleaned for a hundred years: rubbed edges, streaks that ran down, dust on every ledge, dull and shiny patches"""
    J = dict(Wainscot=((.34, .27, .20), .55, 1.), DarkWood=((.27, .18, .11), .35, .8), Floorboards=((.36, .29, .21), 0., .9), Wallpaper=((.50, .47, .40), .45, .0), Ceiling=((.45, .43, .39), .25, .0)); k = 0
    for nm, (edge, dr, sc) in J.items():
        m = bpy.data.materials.get(nm)
        if not m: continue
        n = Old(m); g = n('ShaderNodeNewGeometry'); pos = g.outputs['Position']; up = n('ShaderNodeSeparateXYZ', {0: g.outputs['Normal']}).outputs[2]; v = lambda *a: n('ShaderNodeVectorMath', {0: pos, 1: a}, operation='MULTIPLY').outputs[0]; c, r, nn = n.now('Base Color'), n.now('Roughness'), n.now('Normal')
        run = n.mth('MULTIPLY', n.ramp(n.noise(1., 6, v(13, 13, .75)), .50, .74), n.ramp(n.noise(.8, 3, pos), .36, .62)); blot = n.noise(2.6, 8, pos)
        c = n.mix(n.mth('MULTIPLY', run, dr), c, (.17, .125, .085, 1), 'MULTIPLY'); c = n.mix(n.mth('MULTIPLY', n.ramp(blot, .50, .74), .42), c, (.45, .39, .31, 1), 'MULTIPLY'); du = n.mth('MULTIPLY', n.ramp(up, .60, .97), n.ramp(n.noise(5.5, 5, pos), .30, .66, .12, .55)); du = du if nm != 'Floorboards' else n.mth('MULTIPLY', du, .45); c = n.mix(du, c, (.22, .205, .185, 1)); n.put(n.b.inputs['Base Color'], c)
        q = n.mth('ADD', n.mth('ADD', r, n.ramp(n.noise(6.5, 7, pos), .34, .66, -.13, .14)), n.mth('MULTIPLY', du, .45)); n.put(n.b.inputs['Roughness'], n.mth('MAXIMUM', n.mth('MINIMUM', q, .97), .16))
        if sc and not isinstance(nn, tuple): f = n.mth('MULTIPLY', n.ramp(n.noise(1., 3, v(210, 210, 7) if nm != 'Floorboards' else v(260, 9, 9)), .62, .70), -.5); n.put(n.b.inputs['Normal'], n('ShaderNodeBump', {'Strength': .5*sc, 'Distance': .0010, 'Height': f, 'Normal': nn}).outputs[0])
        k += 1
    print('SET age on', k, 'surfaces of the house'); rub({q: e[0] for q, e in J.items()})


def paintwork():
    """window frame and skirting: old white paint, yellowed, chipped down to the wood, dirty in the corners"""
    m = bpy.data.materials.get('Painted')
    if not m or not ON: return
    n = Old(m); g = n('ShaderNodeNewGeometry'); pos, pt = g.outputs['Position'], g.outputs['Pointiness']; v = lambda *a: n('ShaderNodeVectorMath', {0: pos, 1: a}, operation='MULTIPLY').outputs[0]; big, mid, fine = n.noise(2.2, 6, pos), n.noise(17, 7, pos), n.noise(1., 5, v(60, 14, 60)); chip = n.ramp(mid, .640, .655); wd_ = n.mix(n.ramp(fine, .35, .65), (.075, .048, .030, 1), (.165, .115, .075, 1)); c = n.mix(n.ramp(big, .35, .68), (.50, .485, .43, 1), (.36, .335, .275, 1)); c = n.mix(n.mth('MULTIPLY', n.ramp(n.noise(1., 6, v(8, 8, 1.1)), .52, .74), .55), c, (.17, .145, .11, 1)); c = n.mix(chip, c, wd_)
    n.put(n.b.inputs['Base Color'], c); n.put(n.b.inputs['Roughness'], n.mth('ADD', n.ramp(big, .3, .7, .38, .62), n.mth('MULTIPLY', chip, .25))); crack = n.ramp(n('ShaderNodeTexVoronoi', {'Vector': v(1, 1, .28), 'Scale': 120.}, feature='DISTANCE_TO_EDGE').outputs[0], .0, .035); n.put(n.b.inputs['Normal'], n('ShaderNodeBump', {'Strength': .8, 'Distance': .0009, 'Height': n.mth('ADD', n.mth('MULTIPLY', chip, -1.), n.mth('ADD', n.mth('MULTIPLY', crack, .22), n.mth('MULTIPLY', fine, .35)))}).outputs[0]); rub({'Painted': (.12, .080, .052)}); print('SET old paint on the window')
