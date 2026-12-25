"""papers(): lays every loose floor paper on what is really under it (bare wood or the carpet) instead of 24 mm up in the air"""
import bpy, numpy as np
def world(o, dg):
    ev = o.evaluated_get(dg); me = ev.to_mesh(); a = np.empty(len(me.vertices)*3); me.vertices.foreach_get('co', a); M = np.array(ev.matrix_world); a = a.reshape(-1, 3)@M[:3, :3].T+M[:3, 3]; ev.to_mesh_clear(); return a
def strips():
    """the torn wallpaper that hangs like a black ribbon across the painting is left out"""
    for o in bpy.data.objects:
        if o.name.startswith('Peel') and o.type == 'MESH':
            c = sum((o.matrix_world@v.co for v in o.data.vertices), o.location*0)/len(o.data.vertices)
            if c.x < -1.4 and .25 < c.y < .62 and 1.7 < c.z < 2.8: o.hide_render = True; print('strip hidden', o.name, [round(q, 2) for q in c], flush=True)
def marks():
    """mirror shot: two strips of loose wallpaper show only their black upper edge there, so they are left out for this shot"""
    if not bpy.data.filepath.endswith('act2b.blend'): return
    for n in ('Peel.006', 'Peel.022'):
        o = bpy.data.objects.get(n)
        if o:
            for f, h in ((1, False), (204, False), (205, True), (348, True), (349, False)): o.hide_render = h; o.keyframe_insert('hide_render', frame=f)
    print('wall marks beside the mirror removed', flush=True)
def closer():
    """shot 10: the message must be easy to read, so the lens is longer and the screen a little less bright"""
    c = bpy.data.objects.get('10_I_See_You')
    if not c: return
    c.data.lens = 62; m = bpy.data.materials.get('PhoneScreen'); n = 0
    for fc in m.node_tree.animation_data.action.fcurves:
        if 'ScreenPower' in fc.data_path:
            for k in fc.keyframe_points:
                if abs(k.co[1]-.72) < .02: k.co[1] = .58; n += 1
            fc.update()
    print('shot 10: lens', c.data.lens, 'screen keys changed', n, flush=True)
# sideways shifts (x, y) of the sheet of rain, picked by up/rainseq.py so that every loop shows about as many lit streaks as the last one
RAIN1 = [(-0.338, -1.657), (-0.199, -2.809), (-0.568, 1.635), (-0.226, -0.559), (-0.47, -1.221), (-0.366, 1.976), (-0.28, -1.883), (-0.33, -1.147), (-0.664, -2.325), (-0.566, -2.863), (-0.335, -2.398), (-0.736, -0.556), (-0.479, -2.994), (-0.228, -1.934), (-0.669, 0.412), (-0.719, -1.639), (-0.506, -2.131), (-0.23, -0.055), (-0.645, -0.422), (-0.728, -1.347), (-0.168, 1.331), (-0.631, 0.572), (-0.484, -0.051), (-0.697, -1.315)]
RAIN5 = [(-0.34, 1.421), (-0.616, 0.469), (-0.648, -1.438), (-0.305, 2.349), (-0.545, -0.083), (-0.479, 0.834), (-0.477, -0.63), (-0.419, 2.412), (-0.497, -2.456), (-0.547, 2.063), (-0.257, -0.854), (-0.717, 2.56), (-0.658, 0.395), (-0.453, -0.94), (-0.69, -2.698), (-0.536, 0.68), (-0.652, 1.597), (-0.495, -0.113), (-0.392, 1.046), (-0.251, -2.837), (-0.463, -0.126), (-0.19, 2.497), (-0.411, 0.26), (-0.123, -1.987)]
def rain(per=12):
    """the sheet of rain falls in a loop of half a second: every loop it is moved sideways, so no pattern ever comes back"""
    o = bpy.data.objects.get('Rain')
    if not o or not o.animation_data: return
    for i, f in enumerate(range(1, 613, per)):
        q = RAIN5 if f >= 480 else RAIN1; o.location.x, o.location.y = q[i % len(q)]; o.keyframe_insert('location', index=0, frame=f); o.keyframe_insert('location', index=1, frame=f)
    for fc in o.animation_data.action.fcurves:
        if fc.data_path == 'location' and fc.array_index < 2:
            for k in fc.keyframe_points: k.interpolation = 'CONSTANT'
    print('rain: loops shifted', i+1, flush=True)
def papers(show=False):
    strips(); marks(); closer(); rain()
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); ru = bpy.data.objects.get('Runner'); R = world(ru, dg) if ru else None; n = 0
    for p in bpy.data.objects:
        if p.type != 'MESH' or not p.name.startswith('Paper'): continue
        co = np.array([p.matrix_world@v.co for v in p.data.vertices]); z = np.zeros(len(co))
        if R is not None:
            near = R[(np.abs(R[:, 0]-co[:, 0].mean()) < .22) & (np.abs(R[:, 1]-co[:, 1].mean()) < .22)]
            if len(near):
                d = np.hypot(co[:, None, 0]-near[None, :, 0], co[:, None, 1]-near[None, :, 1]); k = d.argmin(1); on = d.min(1) < .035; z = np.where(on, near[k, 2], 0.)
        gap = float((co[:, 2]-z).min()); p.location.z -= gap-.0012; n += 1
        if show: print('PAPER %s was %.1f mm up, on carpet %d/%d' % (p.name, gap*1000, int((z > 0).sum()), len(z)))
    print('papers grounded', n, flush=True)
