"""The bedroom. import set_bedroom; build(col, bed=True, room=True). Bed: head towards +Y, mattress top at .55, centre x=0.
Preview: blender -b man_film.blend --python set_bedroom.py"""
import bpy, os, sys, math, random
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.dirname(D)]
import house as HS
TOP = .55; rnd = random.Random(5)
def bed(col, wood):
    B = lambda n, a, b, bv=.008: HS.box(n, a, b, wood, col, 1.2, bv)
    B('BedSideL', (-.80, -1.02, .20), (-.765, 1.08, .40)); B('BedSideR', (.765, -1.02, .20), (.80, 1.08, .40)); B('BedFoot', (-.80, -1.06, .10), (.80, -1.02, .62)); B('BedHead', (-.80, 1.08, .10), (.80, 1.125, 1.12)); B('BedHeadRail', (-.84, 1.07, 1.10), (.84, 1.14, 1.16), .015)
    for x in (-.55, 0, .55): B('BedPanel', (x-.21, 1.062, .62), (x+.21, 1.085, 1.04), .012)
    for x in (-.78, .78):
        for y in (-1.04, 1.10): B('BedLeg', (x-.03, y-.03, 0), (x+.03, y+.03, .22))
def grid(name, X, Y, Z, mat, col, thick=0., uv=1.):
    ny, nx = Z.shape; V = np.stack([X, Y, Z], -1).reshape(-1, 3); F = [(j*nx+i, j*nx+i+1, (j+1)*nx+i+1, (j+1)*nx+i) for j in range(ny-1) for i in range(nx-1)]; o = HS.mesh(name, V.tolist(), F, mat, col, True, 0); u = o.data.uv_layers.new(name='UVMap')
    for l in o.data.loops: v = V[l.vertex_index]; u.data[l.index].uv = ((v[0]+.2*v[2])/uv, (v[1]+.2*v[2])/uv)
    if thick: m = o.modifiers.new('T', 'SOLIDIFY'); m.thickness = thick; m.offset = -1
    m = o.modifiers.new('S', 'SUBSURF'); m.levels = 0; m.render_levels = 1; return o
def noise(X, Y, s, seed):
    r = np.random.default_rng(seed); out = 0
    for i in range(9): a = r.uniform(0, 6.28); k = s*r.uniform(.6, 1.7); out = out+np.sin(X*k*math.cos(a)+Y*k*math.sin(a)+r.uniform(0, 6.28)+1.3*np.sin(X*k*.6*math.sin(a)+Y*k*.5))
    return out/9
def blur(Z, n):
    for _ in range(n): P = np.pad(Z, 1, mode='edge'); Z = (P[1:-1, 1:-1]*2+P[:-2, 1:-1]+P[2:, 1:-1]+P[1:-1, :-2]+P[1:-1, 2:])/6
    return Z
def shift(A, k, ax):
    """like np.roll, but the border repeats instead of wrapping round to the other side"""
    P = np.pad(A, 1, mode='edge'); return P[1-k if ax == 0 else 1:, :][:A.shape[0], 1:-1] if ax == 0 else P[1:-1, 1-k:][:, :A.shape[1]]
def duvet(objs, col, mat, edge=.42, name='Duvet', cap=9.):
    """lies on whatever the body does at the current frame: highest point below the cloth, relaxed, then folds"""
    dg = bpy.context.evaluated_depsgraph_get(); T = []
    for o in objs: e = o.evaluated_get(dg); m = e.to_mesh(); m.transform(e.matrix_world); T.append(BVHTree.FromPolygons([v.co.copy() for v in m.vertices], [p.vertices[:] for p in m.polygons])); e.to_mesh_clear()
    x = np.linspace(-1.06, 1.06, 132); y = np.linspace(-1.02, edge, 96); X, Y = np.meshgrid(x, y); H = np.full(X.shape, TOP)
    for j in range(X.shape[0]):
        for i in range(X.shape[1]):
            if abs(X[j, i]) < .74:
                for t in T:
                    h = t.ray_cast(Vector((X[j, i], Y[j, i], 3)), Vector((0, 0, -1)))[0]
                    if h: H[j, i] = max(H[j, i], h.z)
    H = np.minimum(H, TOP+cap)                                                           # when he sits, it slides down into his lap
    ft = Y < -.58; H[ft] = np.minimum(H[ft], TOP+.175)                                    # feet relax sideways: a round bump, not a spike
    for _ in range(3): P_ = np.pad(H, 1, mode='edge'); H = np.where(ft, np.maximum.reduce([P_[1:-1, 1:-1], P_[:-2, 1:-1], P_[2:, 1:-1], P_[1:-1, :-2], P_[1:-1, 2:]]), H)
    base = H.copy(); Z = H
    for _ in range(110): Z = np.maximum(blur(Z, 2), base)                                   # a thick duvet spans hollows and falls away in wide slopes
    for _ in range(12): Z = np.maximum(blur(Z, 3), base+.004)
    Zs = blur(Z, 34); pen = np.maximum(base+.030-Zs, 0)
    for _ in range(5): P_ = np.pad(pen, 1, mode='edge'); pen = np.maximum.reduce([pen, P_[:-2, 1:-1], P_[2:, 1:-1], P_[1:-1, :-2], P_[1:-1, 2:]])
    Z = Zs+blur(pen, 16)                                                              # rounded hills, no tent poles
    Z = np.maximum(blur(Z, 3)+.026, blur(np.maximum.reduce([shift(base, k, ax) for k, ax in ((0, 0), (1, 0), (-1, 0), (1, 1), (-1, 1))]), 1)+.030);         # never thinner than the body below it
    ax = np.abs(X); w = .5+.5*np.tanh((Z-TOP-.05)/.05); Z = Z+.012*noise(X, Y*.5, 26, 3)*(.5+w)+.007*noise(X, Y, 60, 4)
    tuck = np.clip((Y+1.0)/.115, 0, 1); tuck = tuck*tuck*(3-2*tuck); Z = TOP-.03+(Z-TOP+.03)*tuck                                           # tucked in at the footboard
    r = np.clip((edge-Y)/.05, 0, 1); Z = Z-.018*(1-np.sqrt(np.clip(1-(1-r)**2, 0, 1)))
    over = np.clip(ax-.755, 0, None); d_ = np.clip(over/.30, 0, 1); Xo = np.where(ax > .755, np.sign(X)*(.755+.085*np.sqrt(np.clip(1-(1-np.clip(over/.075, 0, 1))**2, 0, 1))+d_*(.024*np.sin(Y*17+np.sign(X))+.010*np.sin(Y*41+1))), X); drop = .075*(1-np.sqrt(np.clip(1-np.clip(over/.075, 0, 1)**2, 0, 1)))+np.clip(over-.075, 0, None); Z = np.where(ax > .755, TOP+.026-drop, Z)          # rolls over the edge, then hangs in soft folds
    for _ in range(3): Z[:, 1:-1] = .5*Z[:, 1:-1]+.25*(Z[:, 2:]+Z[:, :-2])
    o = grid(name, Xo, Y, Z, mat, col, .030, .9); import real; real.lay_uv(o, *Z.shape, 2.12, 1.45) if real.ON else None; return o
def pillow(col, mat, c, yaw=0.):
    pf = os.path.join(D, 'pillow_fold.npz'); real_ = os.path.exists(pf); n = 100 if real_ else 34; u = np.linspace(-1, 1, n); X, Y = np.meshgrid(u, u); p = (1-np.abs(X)**2.6)*(1-np.abs(Y)**2.6); T = .085*np.clip(p, 0, 1)**.42; dent = np.exp(-((X/.34)**2+((Y+.05)/.50)**2)); cy, sy = math.cos(yaw), math.sin(yaw)
    k = 1-.05*(np.abs(X)*np.abs(Y)); x, y = X*.34*k, Y*.235*k; zt, zu = T-.070*dent+.006*noise(X, Y, 6, 8)*np.clip(p, 0, 1)**.5, -T*.88; o = [(x, y, zt), (x, y, zu)]
    if real_: q = np.load(pf); o = [(a+q[s][..., 0], b+q[s][..., 1], z+q[s][..., 2]) for (a, b, z), s in zip(o, ('top', 'under'))]                # real creases (film/pillow_fold.py)
    a, b = (grid(s, c[0]+x_*cy-y_*sy, c[1]+x_*sy+y_*cy, c[2]+.075+z_, mat, col, 0, .9) for (x_, y_, z_), s in zip(o, ('PillowTop', 'PillowUnder'))); return a, b
def build(col, room=True):
    M = dict(wood=HS.pbr('BedWood', 'old_wood_floor', (.62, .44, .34), .9, .55, (.25, .7), .5, .15, spec=.4), sheet=HS.pbr('Sheet', 'cotton_jersey', (1., .98, .94), .1, 2.6, (.7, 1), .5, .05, spec=.15), duvet=HS.pbr('DuvetCloth', 'cotton_jersey', (.50, .60, .74), .3, 1.5, (.7, 1), .6, .08, spec=.15), wall=HS.pbr('RoomWall', 'damaged_plaster', (.62, .68, .72), .35, .8, (.6, 1), .35, .05), floor=HS.pbr('RoomFloor', 'old_wooden_floor_02', (.8, .72, .66), .9, .7, (.25, .8), .8, .2), white=HS.plain('Painted', (.55, .55, .53), .45), dark=HS.plain('LampBase', (.03, .028, .026), .35), shade=HS.plain('LampShade', (.50, .44, .34), .9), cloth=HS.pbr('Curtain', 'denim_fabric', (.55, .55, .60), .1, .7, (.8, 1), .5, .05, spec=.1))
    import real
    if real.ON: M.update(real.linen())
    bed(col, M['wood']); HS.box('Mattress', (-.76, -1.01, .30), (.76, 1.07, TOP), M['sheet'], col, .9, .05); pillow(col, M['sheet'], (0, .835, TOP-.01), .04)
    if real.ON: HS.box_uv(bpy.data.objects['Mattress'], real.SIZE['rough_linen']); [real.lay_uv(o, *[round(len(o.data.vertices)**.5)]*2, .68, .47) for o in (bpy.data.objects['PillowTop'], bpy.data.objects['PillowUnder'])]
    if not room: real.furniture() if real.ON else None; return M
    X0, X1, Y0, Y1, H = -2.3, 2.1, -2.7, 1.16, 2.6; b = lambda n, lo, hi, m, uv=1.6, bv=0.: HS.box(n, lo, hi, m, col, uv, bv)
    b('RFloor', (X0, Y0, -.05), (X1, Y1, 0), M['floor'], 1.9); b('RCeil', (X0, Y0, H), (X1, Y1, H+.05), M['wall']); b('RWallHead', (X0, Y1, 0), (X1, Y1+.1, H), M['wall']); b('RWallFoot', (X0, Y0-.1, 0), (X1, Y0, H), M['wall']); b('RWallL', (X0-.1, Y0, 0), (X0, Y1, H), M['wall'])
    wy0, wy1, wz0, wz1 = -1.35, .15, .80, 2.15                                                     # the window, in the wall beside the bed
    for n, lo, hi in (('A', (X1, Y0, 0), (X1+.16, wy0, H)), ('B', (X1, wy1, 0), (X1+.16, Y1, H)), ('C', (X1, wy0, 0), (X1+.16, wy1, wz0)), ('D', (X1, wy0, wz1), (X1+.16, wy1, H))): b('RWallR'+n, lo, hi, M['wall'])
    for y in (wy0, (wy0+wy1)/2-.025, wy1-.05): b('WinPost', (X1+.05, y, wz0), (X1+.10, y+.05, wz1), M['white'], 1, .006)
    for z in (wz0, wz0+.88, wz1-.05): b('WinBar', (X1+.05, wy0, z), (X1+.10, wy1, z+.05), M['white'], 1, .006)
    b('WinSill', (X1-.09, wy0-.06, wz0-.04), (X1+.12, wy1+.06, wz0), M['white'], 1, .008); b('Skirting', (X0, Y1-.018, 0), (X1, Y1, .11), M['white'], 1, .005); b('SkirtingL', (X0, Y0, 0), (X0+.018, Y1, .11), M['white'], 1, .005)
    for i, (c, w) in enumerate(((wy0-.16, .46), (wy1+.18, .46))):
        s = np.linspace(-1, 1, 90); z = np.linspace(2.36, .10, 30); S, Zc = np.meshgrid(s, z); q = 1-.16*np.exp(-((Zc-1.1)/.5)**2); grid('Curtain%d' % i, X1-.085+.035*np.sin(S*21+i)*(.7+.3*np.sin(Zc*3))+.010*np.sin(S*47), c+S*w/2*q, Zc, M['cloth'], col, .003, .8)
    rod = b('CurtainRod', (X1-.10, wy0-.50, 2.37), (X1-.075, wy1+.50, 2.395), M['dark'], 1, .010)
    b('NightTop', (-1.42, .55, .50), (-.92, 1.02, .535), M['wood'], 1.2, .008); b('NightBox', (-1.39, .58, .22), (-.95, 1.0, .50), M['wood'], 1.2, .004); b('NightDrawer', (-1.36, .565, .27), (-.98, .585, .46), M['wood'], 1.2, .006)
    for x in (-1.37, -.99):
        for y in (.60, .97): b('NightLeg', (x-.02, y-.02, 0), (x+.02, y+.02, .24), M['wood'], 1, .004)
    k = HS.lathe('Knob', [(0, 0), (.012, .002), (.014, .010), (.006, .018), (.006, .026)], M['dark'], col, 20); k.location = (-1.17, .539, .365); k.rotation_euler.x = math.pi/2; k.location.y = .565
    l = HS.lathe('Lamp', [(0, 0), (.070, 0), (.070, .012), (.020, .022), (.016, .10), (.034, .16), (.030, .20), (.010, .24), (.010, .30), (0, .30)], M['dark'], col, 32); l.location = (-1.30, .90, .535); s = HS.lathe('Shade', [(.120, .24), (.082, .42)], M['shade'], col, 40); s.location = l.location
    if real.ON: real.furniture(); [real.lay_uv(o, 30, 90, .74, 2.26) for o in col.objects if o.name.startswith('Curtain') and o.type == 'MESH' and len(o.data.vertices) == 2700]
    print('SET bedroom', len(col.objects), 'objects'); return M
if __name__ == '__main__':
    import anim_bed as A
    from anim_man import Legs
    sc = bpy.context.scene; mc = sc.collection; rig = bpy.data.objects['Rig']; root = bpy.data.objects.new('Man_Root', None); mc.objects.link(root); rig.parent = root; bpy.context.view_layer.update(); L = Legs(rig, mc); A.sit_up(rig, L, 1, 84); A.lie_down(root, TOP+.01, .05)
    for o in bpy.data.objects:
        if o.name.startswith(('PhoneProxy', 'Shoe', 'Sole')): o.hide_render = True
    c = bpy.data.collections.new('Bedroom'); mc.children.link(c); M = build(c); sc.frame_set(1); bpy.context.view_layer.update(); d = duvet([bpy.data.objects[n] for n in ('Hoodie', 'Jeans')], c, M['duvet']); print('SET duvet top %.2f' % max(v.co.z for v in d.data.vertices))
    sc.render.engine = 'BLENDER_WORKBENCH'; h = sc.display.shading; h.light = 'STUDIO'; h.color_type = 'TEXTURE'; h.show_cavity = True; h.show_shadows = True; sc.render.resolution_x, sc.render.resolution_y = 960, 408; sc.render.resolution_percentage = 100
    for i, (p, t, f) in enumerate((((-2.1, -2.4, 1.55), (.3, .2, .7), 24), ((-.95, .15, 1.35), (.05, .75, .75), 40))):
        k = bpy.data.objects.new('c', bpy.data.cameras.new('c')); mc.objects.link(k); k.data.lens = f; k.data.clip_start = .02; k.location = p; k.rotation_euler = (Vector(t)-Vector(p)).to_track_quat('-Z', 'Y').to_euler(); sc.camera = k; sc.render.filepath = os.path.join(D, 'test', 'room_%d.png' % i); bpy.ops.render.render(write_still=True)
    print('STRIP done')
