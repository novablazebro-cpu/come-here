"""Full-detail head and hands for the man (nails, knuckles, eyelids), in exactly the pose his clothes were made for.
blender -b --python man_body.py -> man_work/body.npz"""
import bpy, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human as H, ghost_body as GB
D = H.D; OUT = os.path.join(D, 'man_work'); os.makedirs(OUT, exist_ok=True); T0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True); col = bpy.context.scene.collection
(mo, eye), M = GB.raw(col, 'male'); mb, e1, e2 = H.load_body(col, 1, 'MaleL1'); rig = H.build_rig(mb, col, 'ManRig'); W1, names = GB.groups(mb)
n0 = len(mo.data.vertices); a = GB.arr(mb.data)[:n0]; c = mo.data.copy(); c.transform(M @ mo.matrix_world); print('coarse points come first:', bool(np.abs(a-GB.arr(c)).max() < .02))
for n in names: mo.vertex_groups.new(name=n)
for j in range(len(names)):
    for i in np.nonzero(W1[:n0, j] > .002)[0]: mo.vertex_groups[j].add([int(i)], float(W1[i, j]), 'REPLACE')
for m in mo.modifiers:
    if m.type == 'MULTIRES': m.levels = m.render_levels = 3
bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(mo.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg); me.transform(M @ mo.matrix_world); o = bpy.data.objects.new('L3', me)
for n in names:
    if n not in o.vertex_groups: o.vertex_groups.new(name=n)
V, F = GB.arr(me), GB.quads(me); W, _ = GB.groups(o); uv = np.empty(len(me.loops)*2, 'f4'); me.uv_layers[0].data.foreach_get('uv', uv); H.pose_man(rig); P = GB.skin(V, W, names, rig); B = list(rig.data.bones)
np.savez(os.path.join(OUT, 'body.npz'), V3=V, posed3=P, F3=F, uv3=uv.reshape(-1, 4, 2), W3=W, names=np.array(names), scale=H.SCALE, bone_names=np.array([b.name for b in B]), rest_head=np.array([b.head_local[:] for b in B]), rest_tail=np.array([b.tail_local[:] for b in B]), rest_z=np.array([b.z_axis[:] for b in B]))
print('MAN saved', len(V), '%.0f s' % (time.time()-T0))
