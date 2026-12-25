"""How the skeleton and the blanket move in one part of the film, as plain numbers for the crease solver and for the hand test.
blender -b film/PART.blend --python film/motion_out.py -- OUT.npz [first last]
bones: M (frames, bones, 4, 4) = pose matrix x inverse rest matrix, in the space of the clothes; duvet: smooth blanket of every frame; cuts: first frames of the shots"""
import bpy, sys, os, time, numpy as np
A = sys.argv[sys.argv.index('--')+1:]; sc = bpy.context.scene; t0 = time.time(); a, b = (int(A[1]), int(A[2])) if len(A) > 2 else (sc.frame_start, sc.frame_end); rig = bpy.data.objects['Rig']; keep = {'Duvet'}; out = {}
def base(o): v = np.empty(len(o.data.vertices)*3, 'f4'); o.data.vertices.foreach_get('co', v); return v.reshape(-1, 3)
def quads(o): return np.array([p.vertices[:] for p in o.data.polygons])
names = [n.name for n in rig.data.bones]; inv = np.array([np.array(b_.matrix_local.inverted()) for b_ in rig.data.bones])
for n in ('Hoodie', 'Hood', 'Jeans'):
    o = bpy.data.objects.get(n)
    if not o: continue
    g = [v.name for v in o.vertex_groups]; W = np.zeros((len(o.data.vertices), len(names)), 'f4')
    for v in o.data.vertices:
        for q in v.groups:
            if g[q.group] in names: W[v.index, names.index(g[q.group])] = q.weight
    W /= np.maximum(W.sum(1, keepdims=True), 1e-6); out.update({n+'_V': base(o), n+'_F': quads(o), n+'_W': W, n+'_rel': np.array(rig.matrix_world.inverted() @ o.matrix_world)})
    if o.modifiers and any(m.type == 'ARMATURE' and m.use_deform_preserve_volume for m in o.modifiers): print('NOTE', n, 'uses volume-preserving skinning')
du = bpy.data.objects.get('Duvet')
for o in bpy.data.objects:
    if o.type in ('MESH', 'CURVE', 'CURVES', 'LIGHT', 'VOLUME') and o.name not in keep: o.hide_viewport = True
if du:
    for m in du.modifiers: m.show_viewport = False
    out['Duvet_F'] = quads(du)
sh = [o for o in bpy.data.objects if o.name.startswith('Shoe') and o.type == 'MESH'] if du else []
for o in sh: o.hide_viewport = False
M = np.empty((b-a+1, len(names), 4, 4), 'f4'); D = []; H = []; BM = []; SV = []; hd = bpy.data.objects.get('PhoneInHand')
for i, f in enumerate(range(a, b+1)):
    sc.frame_set(f); M[i] = np.array([np.array(rig.pose.bones[n].matrix) for n in names]) @ inv
    if hd: H.append(np.array(rig.matrix_world.inverted() @ hd.matrix_world))
    if du:
        BM.append(np.array(du.matrix_world.inverted() @ rig.matrix_world)); q = []
        for o in sh: ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); w = np.empty(len(ev.data.vertices)*3, 'f4'); ev.data.vertices.foreach_get('co', w); T_ = np.array(du.matrix_world.inverted() @ ev.matrix_world); q.append(w.reshape(-1, 3) @ T_[:3, :3].T+T_[:3, 3])
        SV.append(np.concatenate(q).astype('f4') if q else np.zeros((0, 3), 'f4'))
        me = du.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; v = np.empty(len(me.vertices)*3, 'f4'); me.vertices.foreach_get('co', v); D.append(v.reshape(-1, 3))
if du: out.update(Duvet_G=np.array(D), bed=np.array(BM), feet=np.array(SV))
np.savez(A[0], M=M, names=np.array(names), first=a, last=b, cuts=np.array(sorted(m.frame for m in sc.timeline_markers if m.camera)), phone=np.array(H), **out); print('MOTION', os.path.basename(A[0]), M.shape, [k for k in out], 'cuts', sorted(m.frame for m in sc.timeline_markers if m.camera), '%.0f s' % (time.time()-t0))
