"""Shot 13: she lifts him by the throat against the window; he kicks, goes still, falls. setup(m, L, g, f0, n) ; test: blender -b --python kill.py"""
import bpy, os, sys, math, random
from mathutils import Vector, Euler, Matrix
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.dirname(D)]
import cast as C, anim_man as AM
sm = AM.smooth; tr = lambda f, a, b: sm((f-a)/(b-a))
MAN, HER = Vector((-.46, -3.05, 0)), Vector((-.57, -3.600, 0))                            # he faces her (-Y), she faces him (+Y)
def setup(m, L, g, f0, n=108, place=None):
    """place: an empty that carries both of them (turns the pair in the room)"""
    rig, root, pb, zf = m['rig'], m['root'], m['rig'].pose.bones, -m['floor']; up, snap, fall = f0+20, f0+66, f0+86
    def rot(b, f, x=0, y=0, z=0): q = rig.data.bones[b].matrix_local.to_3x3(); pb[b].rotation_euler = (q.inverted() @ Euler([math.radians(v) for v in (x, y, z)]).to_matrix() @ q).to_euler('XYZ', pb[b].rotation_euler); pb[b].keyframe_insert('rotation_euler', frame=f)
    tg = {}
    for k, s in (('L', 1), ('R', -1)):                                                 # both his hands go to her wrist
        t = bpy.data.objects.new('Clutch_'+k, None); m['face'].users_collection[0].objects.link(t); t.parent = rig; c = pb['fore.'+k].constraints.new('IK'); c.target = t; c.chain_count = 2; c.use_stretch = False; p = bpy.data.objects.new('ClutchElbow_'+k, None); m['face'].users_collection[0].objects.link(p); p.parent = rig; p.location = (s*.75, .02, .85); c.pole_target = p; e0 = rig.data.bones['fore.'+k].head_local
        def off(a): c.pole_angle = a; bpy.context.view_layer.update(); return -s*pb['fore.'+k].head.x+.6*pb['fore.'+k].head.z
        t.location = (s*.05, -.20, 1.38); c.pole_angle = min((math.radians(d) for d in range(-180, 180, 6)), key=off); tg[k] = (t, c)
    r = random.Random(6)
    for f in range(f0, f0+n+1):
        lift = tr(f, f0+2, up)*(1-tr(f, fall, fall+9)**1.6 if f > fall else 1); lim = tr(f, snap, snap+4); hold = (1-lim); w = 2*math.pi*(f-f0)/13; a = tr(f, f0+6, up)*hold; tremble = r.gauss(0, .25)*hold
        root.location = MAN+Vector((.012*math.sin(w*.5)*a, 0, zf+.40*lift)); root.keyframe_insert('location', frame=f); root.rotation_euler = (math.radians(-5*lift+2*lim), math.radians(1.6*math.sin(w*.5)*a), 0); root.keyframe_insert('rotation_euler', frame=f)
        rot('hips', f, 6*lift, 0, 4*math.sin(w*.5)*a); rot('spine', f, -4*lift+6*lim, 0, 0); rot('chest', f, -7*lift+9*lim+tremble, 0, 0); rot('neck', f, -20*lift*hold+4*lim, 0, 0); rot('head', f, (-24+tremble*3)*lift*hold+30*lim, 26*lim, 20*lim)
        for k, s in (('L', 1), ('R', -1)):
            t, c = tg[k]; reach = tr(f, f0+1, f0+9)*(1-tr(f, snap, snap+7)); t.location = Vector((s*.055, -.235+.01*math.sin(w+s), 1.40+.012*math.sin(w*1.3+s))); t.keyframe_insert('location', frame=f); c.influence = reach; c.keyframe_insert('influence', frame=f)
            kick = a*(.75+.25*math.sin(w*.37)); ph = w+(0 if s > 0 else math.pi); L.put(k, f, (.02*s, .10*lift+.20*math.sin(ph)*kick-.05*lim*lift, .03*lift+.075*(1+math.cos(ph))*kick), math.radians(38*lift+14*math.sin(ph+.7)*kick), 0)
    for k in 'LR':                                                                      # ankles hang from the body, not from the floor
        L.T[k].parent = root
    for o in [rig, root]+list(L.T.values()):
        for fc in o.animation_data.action.fcurves:
            for p in fc.keyframe_points: p.interpolation = 'LINEAR'
    # her: one straight arm, the head slowly tilting as she watches
    G, gp = g['root'], g['pb']; inv = place.matrix_world.inverted() if place else Matrix(); C.curve(G, 'location', [(f0-1, (0, -60, 0)), (f0, HER), (f0+n, HER)], 'CONSTANT'); C.curve(G, 'rotation_euler', [(f0, (0, 0, 0))], 'CONSTANT'); q = bpy.data.objects.new('Ghost_Grip', None); G.users_collection[0].objects.link(q); q.parent = place; c = gp['fore.R'].constraints.new('IK'); c.target = q; c.chain_count = 2
    dg = lambda: bpy.context.view_layer.update(); hr = g['rig'].data.bones['hand.R']; ln = (hr.tail_local-hr.head_local).length
    for f in range(f0, f0+n+1, 2):
        bpy.context.scene.frame_set(f); dg(); nk = inv @ (rig.matrix_world @ (pb['neck'].head*.35+pb['neck'].tail*.65)); d = (nk-(HER+Vector((.15, 0, 1.55)))).normalized(); rel = tr(f, fall-1, fall+3); q.location = (nk-d*(ln+.058)+Vector((0, 0, -.010)))*(1-rel)+(HER+Vector((.25, .42, 1.40)))*rel; q.keyframe_insert('location', frame=f)
    # the hand itself points at the throat: aim it along the arm
    al = gp['hand.R'].constraints.new('DAMPED_TRACK'); nt = bpy.data.objects.new('Ghost_Throat', None); G.users_collection[0].objects.link(nt); nt.parent = rig; nt.parent_type = 'BONE'; nt.parent_bone = 'neck'; nt.location = (0, -.06, 0); al.target = nt; al.track_axis = 'TRACK_Y'; al.influence = 1.; al.keyframe_insert('influence', frame=fall-1); al.influence = 0; al.keyframe_insert('influence', frame=fall+3)
    C.grot(g, 'head', 2, [(f0, -4), (up+14, -5), (up+20, 11), (snap, 13), (snap+30, 21)]); C.grot(g, 'head', 0, [(f0, -2), (up, 6), (fall, 5), (fall+12, -16)])
    for j, (nm, a1) in enumerate((('index', -34), ('middle', -38), ('ring', -40), ('pinky', -40), ('thumb', -18))):
        for i in (1, 2): C.grot(g, '%s%d.R' % (nm, i), 0, [(f0, 0), (f0+3, a1*.8), (fall-1, a1*.8), (fall+4, 0)])
    return dict(up=up, snap=snap, fall=fall, clutch=tg, grip=q, aim=al)
if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; cM, cG, cL = [bpy.data.collections.new(n) for n in ('Man', 'Ghost', 'Lights')]; [sc.collection.children.link(c) for c in (cM, cG, cL)]
    m = C.man(cM, cL); L = AM.Legs(m['rig'], cM); g = C.ghost(cG); T = setup(m, L, g, 1); bpy.data.objects['Ghost_Mist'].hide_render = True; m['phone'].hide_render = True; [setattr(o, 'hide_render', True) for o in cM.objects if o.name.startswith('Phone')]; worst = 0
    for f in range(24, T['snap'], 6): sc.frame_set(f); bpy.context.view_layer.update(); h = g['rig'].matrix_world @ g['pb']['hand.R'].tail; nk = m['rig'].matrix_world @ (m['rig'].pose.bones['neck'].head*.35+m['rig'].pose.bones['neck'].tail*.65); worst = max(worst, (h-nk).length)
    print('MEASURE her hand to his throat, worst %.1f cm' % (worst*100)); c = C.camera(sc, cL, 'side', 38, 8, [(1, (3.3, -2.0, 1.15), (-.5, -3.4, 1.12), None)], shake=0); b = C.camera(sc, cL, 'low', 30, 8, [(200, (-.05, -.9, .35), (-.5, -3.3, 1.25), None)], shake=0)
    sc.frame_end = 210; bpy.ops.wm.save_as_mainfile(filepath=os.path.join(D, 'kill.blend')); print('SET kill saved', T['snap'], T['fall'])
