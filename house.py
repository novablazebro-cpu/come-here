"""The abandoned Victorian hallway. The hall runs along -Y (the man looks that way); screen right is -X. Metres."""
import bpy, bmesh, os, math, random
import numpy as np
from mathutils import Vector, Matrix, Euler
D = os.path.dirname(os.path.abspath(__file__)); TX = os.path.join(D, 'textures')
X0, X1, Y0, Y1, HT = -1.7, 1.7, 3.2, -11.0, 3.4            # right wall, left wall, behind the camera, end wall, ceiling
SX, SY0, STEPS, RISE, RUN = .55, -2.4, 17, .19, .285        # staircase: inner side x, first riser y, step count and size
rnd = random.Random(5)

# ---------------------------------------------------------------- materials
class N:
    def __init__(s, name):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear(); s.k = 0
        s.out = s('ShaderNodeOutputMaterial'); s.b = s('ShaderNodeBsdfPrincipled'); s.t.links.new(s.b.outputs[0], s.out.inputs[0])
    def __call__(s, ty, i=None, **k):
        n = s.t.nodes.new(ty); s.k += 1; n.location = (-220*(s.k % 7), -300*(s.k//7))
        for a, v in k.items(): setattr(n, a, v)
        for a, v in (i or {}).items(): s.put(n.inputs[a], v)
        return n
    def put(s, sock, v):
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock)
        else: sock.default_value = v
    def mix(s, f, a, b, mode='MIX'): return s('ShaderNodeMixRGB', {0: f, 1: a, 2: b}, blend_type=mode).outputs[0]
    def mth(s, op, *a): return s('ShaderNodeMath', dict(enumerate(a)), operation=op).outputs[0]
    def noise(s, scale, detail=4, vec=None, dim='3D'):
        n = s('ShaderNodeTexNoise', {'Scale': scale, 'Detail': detail});
        if vec: s.put(n.inputs['Vector'], vec)
        return n.outputs[0]
    def ramp(s, f, lo, hi, a=0., b=1.): return s('ShaderNodeMapRange', {0: f, 1: lo, 2: hi, 3: a, 4: b}).outputs[0]
IMG = {}
def img(f, data=False):
    if f not in IMG:
        IMG[f] = bpy.data.images.load(os.path.join(TX, f));
        if data: IMG[f].colorspace_settings.name = 'Non-Color'
    return IMG[f]

def pbr(name, base, tint=(1, 1, 1), sat=1., val=1., rough=(0, 1), nrm=1., dirt=.55, uv='UVMap', spec=.4):
    n = N(name); u = n('ShaderNodeUVMap', uv_map=uv).outputs[0]; pos = n('ShaderNodeNewGeometry').outputs['Position']
    c = n('ShaderNodeTexImage', {0: u}, image=img(base+'_Diffuse.jpg')).outputs[0]
    c = n('ShaderNodeHueSaturation', {'Saturation': sat, 'Value': val, 'Color': c}).outputs[0]; c = n.mix(1, c, (*tint, 1), 'MULTIPLY')
    z = n('ShaderNodeSeparateXYZ', {0: pos}).outputs[2]
    g = n.ramp(n.noise(.9, 6, pos), .35, .68); low = n.ramp(z, .0, .45, 1., 0.); d = n.mth('MINIMUM', n.mth('ADD', n.mth('MULTIPLY', g, dirt), n.mth('MULTIPLY', low, dirt*.7)), .92)
    n.put(n.b.inputs['Base Color'], n.mix(d, c, n.mix(1, c, (.16, .13, .10, 1), 'MULTIPLY')))
    r = n('ShaderNodeTexImage', {0: u}, image=img(base+'_Rough.jpg', True)).outputs[0]; n.put(n.b.inputs['Roughness'], n.ramp(r, 0, 1, *rough)); n.b.inputs['Specular'].default_value = spec
    nm = n('ShaderNodeNormalMap', {0: nrm, 1: n('ShaderNodeTexImage', {0: u}, image=img(base+'_nor_gl.jpg', True)).outputs[0]}, uv_map=uv); n.put(n.b.inputs['Normal'], nm.outputs[0]); return n.m
def plain(name, col, rough=.5, metal=0., bump=0., scale=40, spec=.4):
    n = N(name); f = n.noise(scale*.12, 5); n.put(n.b.inputs['Base Color'], n.mix(n.ramp(f, .35, .7), (*col, 1), (*[c*.45 for c in col], 1))); n.put(n.b.inputs['Roughness'], n.ramp(f, .3, .7, rough, min(1, rough+.25)))
    n.b.inputs['Metallic'].default_value = metal; n.b.inputs['Specular'].default_value = spec
    if bump: n.put(n.b.inputs['Normal'], n('ShaderNodeBump', {'Strength': 1., 'Distance': bump, 'Height': n.noise(scale, 6)}).outputs[0])
    return n.m

# ---------------------------------------------------------------- mesh helpers
def mesh(name, V, F, mat, col, smooth=False, uv=1., bevel=0.):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [], F); me.validate(); o = bpy.data.objects.new(name, me); col.objects.link(o)
    if mat: me.materials.append(mat)
    if smooth: [setattr(p, 'use_smooth', True) for p in me.polygons]
    if bevel: b = o.modifiers.new('Bevel', 'BEVEL'); b.width = bevel; b.segments = 2; b.limit_method = 'ANGLE'; b.harden_normals = False
    if uv: box_uv(o, uv)
    return o
def box_uv(o, size, rot=False, off=(0, 0)):
    """planar UVs in metres from the main direction of every face"""
    me = o.data; lay = me.uv_layers.get('UVMap') or me.uv_layers.new(name='UVMap'); M = o.matrix_basis
    for p in me.polygons:
        n = p.normal; a = max(range(3), key=lambda i: abs(n[i]))
        for li in p.loop_indices:
            c = M @ me.vertices[me.loops[li].vertex_index].co; u, v = ((c.y, c.z), (c.x, c.z), (c.x, c.y))[a]; u, v = (v, u) if rot else (u, v); lay.data[li].uv = (u/size+off[0], v/size+off[1])
def box(name, lo, hi, mat, col, uv=1., bevel=.004, rot=False):
    (a, b, c), (d, e, f) = lo, hi; a, d = sorted((a, d)); b, e = sorted((b, e)); c, f = sorted((c, f))
    V = [(a, b, c), (d, b, c), (d, e, c), (a, e, c), (a, b, f), (d, b, f), (d, e, f), (a, e, f)]; F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    o = mesh(name, V, F, mat, col, uv=0, bevel=bevel); box_uv(o, uv, rot); return o
def sweep(name, prof, a, b, mat, col, uv=1.):
    """extrude a profile [(out, up)] from point a to b; `out` is to the left of the direction of travel"""
    a, b = Vector(a), Vector(b); d = (b-a).normalized(); s = Vector((-d.y, d.x, 0)); n = len(prof); V = [p+s*x+Vector((0, 0, z)) for p in (a, b) for x, z in prof]
    F = [(i, (i+1) % n, n+(i+1) % n, n+i) for i in range(n)]+[tuple(range(n-1, -1, -1)), tuple(range(n, 2*n))]
    o = mesh(name, V, F, mat, col, uv=uv); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); box_uv(o, uv); return o
def lathe(name, prof, mat, col, seg=20):
    V = [(r*math.cos(2*math.pi*k/seg), r*math.sin(2*math.pi*k/seg), z) for r, z in prof for k in range(seg)]; F = [(i*seg+k, i*seg+(k+1) % seg, (i+1)*seg+(k+1) % seg, (i+1)*seg+k) for i in range(len(prof)-1) for k in range(seg)]
    F += [tuple(range(seg-1, -1, -1)), tuple(range((len(prof)-1)*seg, len(prof)*seg))]; return mesh(name, V, F, mat, col, smooth=True)
BASE = [(0, 0), (.022, 0), (.022, .15), (.016, .165), (.010, .185), (0, .19)]
RAIL = [(0, -.035), (.018, -.03), (.024, -.012), (.040, 0), (.040, .014), (.022, .026), (0, .034)]
CROWN = [(0, 0), (.02, 0), (.03, -.0), (.03, .02), (.05, .035), (.075, .075), (.11, .10), (.135, .105), (.135, .13), (0, .13)]
CASE = [(0, 0), (.018, 0)]

def stair_panels(mt, col):
    """raised-and-fielded oak panelling on the open side of the staircase"""
    xs = SX+.04; zs = lambda y: (SY0-y)/RUN*RISE; ye = SY0-RUN*STEPS
    def slab(name, P, th, bv, rot):
        n = len(P); V = [(xs, y, z) for y, z in P]+[(xs-th, y, z) for y, z in P]; o = mesh(name, V, [tuple(range(n)), tuple(range(2*n-1, n-1, -1))]+[(i, n+i, n+(i+1) % n, (i+1) % n) for i in range(n)], mt, col, bevel=bv); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); box_uv(o, 1.2, rot); return o
    slab('StairString', [(SY0, .0), (ye, zs(ye)-.03), (ye, zs(ye)-.27), (SY0-.36, .0)], .030, .005, False); slab('StairFoot', [(SY0-.05, 0), (ye, 0), (ye, .17), (SY0-.30, .17)], .028, .005, False)
    st = [SY0-.62-.66*k for k in range(7)]+[ye+.045]; top = lambda y: zs(y)-.27
    for y in st:
        if top(y) > .2: slab('StairStile', [(y+.042, .16), (y-.042, .16), (y-.042, top(y-.042)+.02), (y+.042, top(y+.042)+.02)], .024, .004, True)
    for a, b in zip(st, st[1:]):
        a, b = a-.042-.030, b+.042+.030
        if top(a) > 1.35: slab('StairRail', [(a+.03, .93), (b-.03, .93), (b-.03, 1.02), (a+.03, 1.02)], .024, .004, False); parts = [(.20, .20, .90, .90), (1.05, 1.05, top(a)-.03, top(b)-.03)]
        else: parts = [(.20, .20, top(a)-.03, top(b)-.03)]
        for z0, z1, t0, t1 in parts:
            if t0-z0 > .12: slab('StairPanel', [(a, z0), (b, z1), (b, t1), (a, t0)], .015, .013, True)

def build(col):
    M = {'wall': pbr('Wallpaper', 'decrepit_wallpaper', (.80, .86, .80), .8, .75, (.35, 1), 1.2, .6), 'panel': pbr('Wainscot', 'dark_paneled_wood', (.75, .62, .52), .9, .62, (.05, .8), 1., .45),
         'floor': pbr('Floorboards', 'old_wood_floor', (.72, .62, .54), .85, .62, (.0, .85), 1.1, .5, spec=.5), 'wood': pbr('DarkWood', 'old_wooden_floor_02', (.36, .24, .17), .9, .55, (.05, .75), .7, .35),
         'ceil': pbr('Ceiling', 'damaged_plaster', (.72, .70, .64), .7, .62, (.4, 1), 1.2, .65), 'rug': pbr('Runner', 'floral_jacquard', (.62, .10, .09), 1., .75, (.6, 1), .8, .6),
         'brass': plain('OldBrass', (.36, .25, .10), .38, 1., .0006, 60), 'dust': plain('Debris', (.34, .31, .27), .95, 0, .004, 30), 'paper': plain('OldPaper', (.55, .50, .38), .9, 0, .001, 25), 'black': plain('Void', (.002, .002, .003), 1.)}
    m = lambda n: M[n]; W = .12                                                       # wall thickness
    DOORS = [(-3.3, 58, 'R'), (-7.6, 0, 'R'), (-9.0, 0, 'L')]; dw, dh = .92, 2.12
    # floor, ceiling (open above the stairs), end wall with a tall arched window
    box('Floor', (X0-.2, Y1-.2, -.1), (X1+.2, Y0+.2, 0), m('floor'), col, 1.9, 0)
    hole = (SX-.05, SY0-1.35, SY0-RUN*STEPS-.4)                                        # x from, y from, y to
    box('CeilingA', (X0, Y1, HT), (hole[0], Y0, HT+.2), m('ceil'), col, 2.2, 0); box('CeilingB', (hole[0], hole[1], HT), (X1, Y0, HT+.2), m('ceil'), col, 2.2, 0); box('CeilingC', (hole[0], Y1, HT), (X1, hole[2], HT+.2), m('ceil'), col, 2.2, 0)
    for n, a, b in (('UpA', (hole[0], hole[1], HT+.2), (X1, hole[1]+.1, 6)), ('UpC', (hole[0], hole[2]-.1, HT+.2), (X1, hole[2], 6)), ('UpS', (hole[0]-.1, hole[2], HT+.2), (hole[0], hole[1], 6)), ('UpTop', (hole[0], hole[2], 6), (X1, hole[1], 6.1))): box(n, a, b, m('wall'), col, 1.8, 0)
    def wall(side):
        x = X0 if side == 'R' else X1; s = -1 if side == 'R' else 1; ys = [Y0]
        for y, _, k in sorted(DOORS, reverse=True):
            if k == side: ys += [y+dw/2, y-dw/2]
        ys.append(Y1); top = HT if side == 'R' else 6.0
        for i in range(0, len(ys), 2):
            a, b = ys[i], ys[i+1]; box('Wall%s_%d' % (side, i), (x, a, 1.0), (x+s*W, b, top), m('wall'), col, 1.7, 0); box('Panel%s_%d' % (side, i), (x-s*.012, a, 0), (x+s*W, b, 1.0), m('panel'), col, 1.5, 0, False)
            p, q = ((x, a, 0), (x, b, 0));
            if side == 'R': p, q = q, p
            for nm, pf, z in (('Base', BASE, 0), ('Rail', RAIL, 1.0), ('Crown', [(o, h-.13) for o, h in CROWN], HT)):
                if nm == 'Crown' and side == 'L': continue
                sweep('%s%s_%d' % (nm, side, i), [(-o-.010, h) for o, h in pf], (p[0], p[1], z), (q[0], q[1], z), m('wood') if nm != 'Crown' else m('ceil'), col, 1.2)
            k = a-.45                                                                  # raised stiles on the panelling
            while k > b+.2: box('Stile', (x-s*.030, k-.035, .19), (x, k+.035, .97), m('panel'), col, 1.5, .006); k -= .62
        for y, ang, kk in DOORS:
            if kk == side: box('Over', (x, y+dw/2, dh), (x+s*W, y-dw/2, top), m('wall'), col, 1.7, 0); door(x, y, s, ang)
    def door(x, y, s, ang):
        for a, b in (((x-s*.03, y+dw/2-.02, 0), (x+s*(W+.02), y+dw/2+.10, dh+.10)), ((x-s*.03, y-dw/2-.10, 0), (x+s*(W+.02), y-dw/2+.02, dh+.10)), ((x-s*.035, y-dw/2-.10, dh-.02), (x+s*(W+.02), y+dw/2+.10, dh+.11))): box('Casing', a, b, m('wood'), col, 1.2, .008, True)
        g = []; t = .042; w = dw-.045
        def b_(n, lo, hi, mt='wood', bv=.004): o = box(n, lo, hi, m(mt), col, 1.1, bv, True); g.append(o)
        b_('DoorLeaf', (0, 0, .01), (t*.5, -w, dh-.025))
        for z0, z1 in ((.0, .22), (.82, .97), (1.52, 1.62), (dh-.16, dh-.035)): b_('DoorRail', (-t*.25, 0, z0+.01), (t*.75, -w, z1))
        for q in (0, -w/2+.05, -w+.11): b_('DoorStile', (-t*.25, q, .01), (t*.75, q-.11, dh-.035))
        for z0, z1 in ((.27, .77), (1.02, 1.47), (1.67, dh-.21)):
            for q in (-.155, -w/2-.095): b_('DoorPanel', (-t*.15, q, z0), (t*.65, q-(w/2-.26), z1), 'wood', .014)
        kn = lathe('Knob', [(.0, -.075), (.018, -.073), (.027, -.06), (.026, -.045), (.011, -.035), (.010, -.012), (.024, -.008), (.024, 0)], m('brass'), col); kn.rotation_euler = (0, math.pi/2 if s > 0 else -math.pi/2, 0); kn.location = (-t*.25 if s > 0 else t*.75, -w+.065, 1.0);
        if s < 0: kn.location.x = t*.75
        g.append(kn); e = bpy.data.objects.new('DoorHinge', None); col.objects.link(e); e.location = (x+s*.05, y+dw/2-.022, 0); e.rotation_euler.z = math.radians(ang)*(1 if s > 0 else -1);
        for o in g: o.parent = e
        if ang: box('RoomBack', (x+s*2.6, y+1.6, 0), (x+s*2.7, y-1.6, 2.9), m('wall'), col, 1.7, 0); box('RoomFloor', (x+s*W, y+1.6, -.1), (x+s*2.7, y-1.6, 0), m('floor'), col, 1.9, 0); box('RoomTop', (x+s*W, y+1.6, 2.9), (x+s*2.7, y-1.6, 3), m('ceil'), col, 2, 0); [box('RoomSide', (x+s*W, y+q, 0), (x+s*2.7, y+q*1.05, 2.9), m('wall'), col, 1.7, 0) for q in (1.6, -1.6)]
    wall('R'); wall('L'); box('BackWall', (X0, Y0, 0), (X1, Y0+.1, HT), m('wall'), col, 1.7, 0)
    # arched window in the end wall
    wx, ww, z0, zs = -.55, .62, .95, 2.35; yb = Y1; arch = [(wx-ww*math.cos(a), zs+ww*math.sin(a)) for a in np.linspace(0, math.pi, 25)]
    ring = [(wx-ww, z0)]+arch+[(wx+ww, z0)];
    outer = [(X0, 0), (X0, HT), (X1, HT), (X1, 0)]; bm = bmesh.new()
    for y in (yb,):
        A = [bm.verts.new((x, y, z)) for x, z in outer]; R = [bm.verts.new((x, y, z)) for x, z in ring]
        E = [bm.edges.new((A[i], A[(i+1) % 4])) for i in range(4)]+[bm.edges.new((R[i], R[(i+1) % len(R)])) for i in range(len(R))]
        bmesh.ops.triangle_fill(bm, edges=E, use_beauty=True)
    me = bpy.data.meshes.new('EndWall'); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new('EndWall', me); col.objects.link(o); me.materials.append(m('wall')); s = o.modifiers.new('t', 'SOLIDIFY'); s.thickness = .22; s.offset = 0; box_uv(o, 1.7)
    box('EndPanel', (X0, yb+.11, 0), (X1, yb+.135, .92), m('panel'), col, 1.5, 0); sweep('EndBase', [(o_, h) for o_, h in BASE], (X1, yb+.135, 0), (X0, yb+.135, 0), m('wood'), col, 1.2)
    box('Sill', (wx-ww-.10, yb+.02, z0-.06), (wx+ww+.10, yb+.24, z0-.01), m('wood'), col, 1.2, .008)
    def strip(pts, r, name):                                                          # window tracery from thin bars
        cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = r; cu.bevel_resolution = 1; sp = cu.splines.new('POLY'); sp.points.add(len(pts)-1)
        for q, p in zip(sp.points, pts): q.co = (*p, 1)
        o = bpy.data.objects.new(name, cu); col.objects.link(o); cu.materials.append(m('wood')); return o
    Y = yb+.03; strip([(x, Y, z) for x, z in ring]+[(ring[0][0], Y, ring[0][1])], .032, 'WinFrame'); strip([(wx, Y, z0), (wx, Y, zs+ww)], .017, 'WinBar')
    for q in (-.31, .31): strip([(wx+q, Y, z0), (wx+q, Y, zs+math.sqrt(ww*ww-q*q))], .010, 'WinBar')
    for z in (1.42, 1.88, zs): strip([(wx-ww, Y, z), (wx+ww, Y, z)], .013, 'WinBar')
    strip([(wx-.31*math.cos(a), Y, zs+.31*math.sin(a)) for a in np.linspace(0, math.pi, 17)], .010, 'WinBar')
    g = N('Glass'); g.t.nodes.remove(g.b); f = g.ramp(g.noise(3.2, 6), .38, .70, .02, .42); g.put(g.out.inputs[0], g('ShaderNodeMixShader', {0: f, 1: g('ShaderNodeBsdfTransparent', {0: (.80, .88, .95, 1)}).outputs[0], 2: g('ShaderNodeBsdfDiffuse', {0: (.20, .22, .22, 1)}).outputs[0]}).outputs[0]); g.m.blend_method = 'BLEND'; g.m.shadow_method = 'HASHED'
    mesh('Glass', [(x, yb-.01, z) for x, z in ring], [tuple(range(len(ring)))], g.m, col, uv=0)
    # staircase with turned balusters
    for i in range(STEPS):
        y, z = SY0-RUN*i, RISE*(i+1); box('Riser', (SX+.03, y-.02, z-RISE), (X1, y, z-.03), m('wood'), col, 1.2, 0, True); box('Tread', (SX-.015, y-RUN-.02, z-.034), (X1, y+.03, z), m('floor'), col, 1.9, .008)
    side = [(SX+.04, SY0, 0), (SX+.04, SY0-RUN*STEPS, 0), (SX+.04, SY0-RUN*STEPS, RISE*STEPS-.03)]; V = [(SX+.04, SY0-.02, 0)]
    for i in range(STEPS): V += [(SX+.04, SY0-.02-RUN*i, RISE*(i+1)-.034), (SX+.04, SY0-.02-RUN*(i+1), RISE*(i+1)-.034)]
    V.append((SX+.04, SY0-.02-RUN*STEPS, 0)); mesh('StairSide', V, [tuple(range(len(V)))], m('wood'), col, uv=1.2); stair_panels(m('wood'), col); box('StairEnd', (SX+.04, SY0-RUN*STEPS-.02, 0), (X1, SY0-RUN*STEPS-.08, RISE*STEPS), m('panel'), col, 1.5, 0)
    bal = lathe('Baluster', [(.019, 0), (.019, .10), (.012, .115), (.022, .14), (.026, .20), (.016, .30), (.011, .42), (.015, .54), (.021, .575), (.012, .60), (.019, .62), (.019, .80)], m('wood'), col, 12); bal.location = (0, 0, -50); k = 0
    for i in range(STEPS):
        for q in (.075, .215):
            k += 1
            if k in (9, 10, 17, 24): continue                                           # broken ones
            b = bal.copy(); col.objects.link(b); zt = (q/RUN)*RISE; b.location = (SX+.035, SY0-RUN*i-q, RISE*(i+1)); b.scale.z = (.70+zt+.03)/.80; b.rotation_euler = (rnd.gauss(0, .012), rnd.gauss(0, .015), rnd.random())
    a, b = Vector((SX+.035, SY0+.05, RISE+.66)), Vector((SX+.035, SY0-RUN*STEPS, RISE*(STEPS+1)+.70)); strip([a, b], .034, 'Handrail')
    nw = lathe('Newel', [(.07, 0), (.07, .20), (.055, .22), (.045, .26), (.055, .34), (.06, .55), (.045, .80), (.04, .90), (.06, .93), (.06, 1.02), (.075, 1.04), (.075, 1.07), (.03, 1.09), (.028, 1.10), (.029, 1.112)]+[(.068*math.cos(math.radians(w)), 1.182+.068*math.sin(math.radians(w))) for w in range(-60, 90, 10)]+[(.0, 1.25)], m('wood'), col, 48); nw.location = (SX+.035, SY0+.10, 0)
    # runner rug: a slightly rumpled strip
    nx, ny = 24, 300; xa, xb, ya, yb_ = -1.10, -.02, 2.2, -10.2; V, F = [], []
    for j in range(ny+1):
        for i in range(nx+1):
            u, v = i/nx, j/ny; y = ya+(yb_-ya)*v; e = min(u, 1-u)
            z = .010+.004*math.sin(y*3.1+u*4)*math.sin(y*1.3+1)+.018*max(0, math.sin(y*1.05+2.2+u*.8))**14+(.020*(.05-e)/.05*max(0, math.sin(y*2.3+(5 if u > .5 else 0)))**6 if e < .05 else 0)
            V.append((xa+(xb-xa)*u+.02*math.sin(y*.9), y, max(.007, z)))
    F = [(j*(nx+1)+i, j*(nx+1)+i+1, (j+1)*(nx+1)+i+1, (j+1)*(nx+1)+i) for j in range(ny) for i in range(nx)]; rug = mesh('Runner', V, [f[::-1] for f in F], m('rug'), col, True, .9)
    # peeling wallpaper: strips that curl away from the wall
    for i in range(26):
        s_ = 1 if rnd.random() < .45 else -1; x = X1 if s_ > 0 else X0; y = rnd.uniform(-10.2, 2.4); z = rnd.uniform(1.9, 3.25); w = rnd.uniform(.10, .32); L = rnd.uniform(.25, .95); c = rnd.uniform(1.5, 4.2)
        if any(abs(y-q) < .75 for q, _, kk in DOORS) and z < 2.5: continue
        V, F, n = [], [], 14; px, pz, an = 0., 0., math.pi/2
        for a in range(n+1):
            t = a/n; j = [rnd.uniform(-.012, .012) for _ in range(2)]; V += [(x-s_*(.004+px), y-w/2+j[0], z-pz), (x-s_*(.004+px*1.1), y+w/2*(1-.4*t*rnd.random())+j[1], z-pz*1.02)]
            st = L/n; px += st*math.cos(an); pz += st*math.sin(an); an -= c*st*(t*2.2)/L*.35
        F = [(2*a, 2*a+1, 2*a+3, 2*a+2) for a in range(n)]; o = mesh('Peel', V, F, m('wall'), col, True, 1.7)
    # rubble, plaster flakes and papers on the floor
    for i in range(330):
        side_ = rnd.random(); y = rnd.uniform(-10.6, 2.6); x = X0+abs(rnd.gauss(0, .22)) if side_ < .5 else (SX-abs(rnd.gauss(0, .15)) if y < SY0 else X1-abs(rnd.gauss(0, .25))) if side_ < .85 else rnd.uniform(X0, SX); r = min(.05, abs(rnd.gauss(0, .013))+.003)
        x = min(X1-.05, max(X0+.05, x)); bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=r)
        for v in bm.verts: v.co *= rnd.uniform(.55, 1.2); v.co.z *= .45
        me = bpy.data.meshes.new('Rubble'); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new('Rubble', me); col.objects.link(o); me.materials.append(m('dust')); o.location = (x, y, r*.25+(.012 if xa < x < xb else 0)); o.rotation_euler.z = rnd.random()*6
    for i in range(11):
        nq = 6; w, h = .148, .21; b = rnd.uniform(-.03, .03); V = [(w*(a/nq-.5), h*(c/nq-.5), .004+abs(b)*((a/nq-.5)**2*3+(c/nq-.5)**2*2)) for c in range(nq+1) for a in range(nq+1)]; F = [(c*(nq+1)+a, c*(nq+1)+a+1, (c+1)*(nq+1)+a+1, (c+1)*(nq+1)+a) for c in range(nq) for a in range(nq)]
        o = mesh('Paper', V, F, m('paper'), col, True); o.location = (rnd.uniform(-1.5, .4), rnd.uniform(-8, .6), .02); o.rotation_euler.z = rnd.random()*6
    # cobwebs: sagging threads in the corners
    w = N('Cobweb'); w.t.nodes.remove(w.b); w.put(w.out.inputs[0], w('ShaderNodeMixShader', {0: .30, 1: w('ShaderNodeBsdfTransparent').outputs[0], 2: w('ShaderNodeBsdfDiffuse', {0: (.6, .6, .62, 1)}).outputs[0]}).outputs[0]); w.m.blend_method = 'HASHED'; w.m.shadow_method = 'NONE'
    cu = bpy.data.curves.new('Cobwebs', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = .0007; cu.bevel_resolution = 0; cu.materials.append(w.m)
    for c, a, b in (((X0, 0., HT-.12), (1, 0, 0), (0, 0, -1)), ((X0, -4.4, HT-.12), (1, 0, 0), (0, 0, -1)), ((X0, -2.7, 2.2), (0, -1, 0), (1, 0, .3)), ((SX-.05, -3.7, HT), (-1, 0, 0), (0, 0, -1)), ((X1, -1.7, HT-.05), (-1, 0, 0), (0, 0, -1))):
        c, a, b = Vector(c), Vector(a), Vector(b)
        for i in range(46):
            p, q = c+a*rnd.uniform(.02, .62)+Vector((0, rnd.uniform(-.25, .25), 0)), c+b*rnd.uniform(.02, .62)+Vector((0, rnd.uniform(-.25, .25), 0)); sp = cu.splines.new('POLY'); sp.points.add(8); sag = rnd.uniform(.01, .07)
            for k in range(9): t = k/8; r = p.lerp(q, t); sp.points[k].co = (r.x, r.y, r.z-sag*4*t*(1-t), 1)
    col.objects.link(bpy.data.objects.new('Cobwebs', cu))
    props(col); return M

# ---------------------------------------------------------------- scanned furniture
def prop(col, k, loc, rz=0., s=1., tilt=(0, 0), name=None):
    gl = os.path.join(D, 'assets', k+'_gltf', k+'.gltf')
    if os.path.exists(gl):                                                         # files saved by a newer Blender: use the glTF twin
        old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=gl); got = [o for o in bpy.data.objects if o not in old]
        for o in got: [c.objects.unlink(o) for c in list(o.users_collection)]
    else:
        with bpy.data.libraries.load(os.path.join(D, 'assets', k, k+'.blend')) as (a, b): b.objects = a.objects
        got = [o for o in b.objects if o]
    e = bpy.data.objects.new(name or k, None); col.objects.link(e); e.location = loc; e.rotation_euler = (tilt[0], tilt[1], math.radians(rz)); e.scale = (s,)*3; e.empty_display_size = .2
    for o in got:
        if o.type in ('MESH', 'EMPTY'):
            col.objects.link(o)
            if o.parent is None: o.parent = e
    return e
def props(col):
    prop(col, 'ClassicConsole_01', (1.36, -.85, 0), -90); prop(col, 'ornate_mirror_01', (X1-.005, -.85, 1.78), -90, 1.25, (0, .03)); prop(col, 'wooden_candlestick', (1.34, -1.28, .95), 20, name='Candle'); prop(col, 'antique_ceramic_vase_01', (1.33, -.42, .95), 10, .8)
    prop(col, 'vintage_grandfather_clock_01', (X0+.26, -5.35, 0), 90, name='Clock'); prop(col, 'WoodenChair_01', (X0+.42, -1.55, 0), 78, .82); prop(col, 'GothicCabinet_01', (1.12, -9.95, 0), -90, .92); prop(col, 'ArmChair_01', (-1.18, -9.75, 0), 150)
    prop(col, 'fancy_picture_frame_01', (X0+.005, .25, 1.82), 90, 1.35, (0, -.05)); prop(col, 'fancy_picture_frame_02', (X0+.005, -6.45, 1.85), 90, 1.0, (0, .13)); prop(col, 'hanging_picture_frame_01', (X0+.005, -4.45, 1.80), 90, .9, (0, .02)); prop(col, 'hanging_picture_frame_01', (X1-.005, -3.1, 2.30), -90, .8, (0, .09)); prop(col, 'fancy_picture_frame_02', (X1-.005, -4.6, 3.15), -90, .9, (0, -.05))
    prop(col, 'Chandelier_03', (-.56, -4.15, HT), 25, .95, (.05, .03), 'Chandelier')

if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; build(sc.collection)
    c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(c); sc.camera = c; c.location = (-.55, 2.6, 1.6); c.data.lens = 24; c.rotation_euler = (math.radians(88), 0, math.pi)
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.5, .55, .6, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .5
    for y in (1.5, -3, -7.5): l = bpy.data.lights.new('t', 'POINT'); l.energy = 60; l.shadow_soft_size = .3; o = bpy.data.objects.new('t', l); o.location = (-.9, y, 2.6); sc.collection.objects.link(o)
    sc.render.engine = 'BLENDER_EEVEE'; sc.eevee.taa_render_samples = 16; sc.eevee.use_gtao = True; sc.render.resolution_x, sc.render.resolution_y = 1100, 620
    for n, l, r, f in (('hall', (-.55, 2.6, 1.6), (88, 0, 180), 24), ('stairs', (-1.35, .4, 1.7), (86, 0, 212), 24), ('end', (-.6, -5.6, 1.6), (86, 0, 180), 24)):
        c.location = l; c.rotation_euler = [math.radians(a) for a in r]; c.data.lens = f; sc.render.filepath = os.path.join(D, 'renders', 'house_%s.png' % n); bpy.ops.render.render(write_still=True)
    print('HOUSE objects', len(sc.objects), 'tris', sum(len(p.vertices)-2 for o in sc.objects if o.type == 'MESH' for p in o.data.polygons))
