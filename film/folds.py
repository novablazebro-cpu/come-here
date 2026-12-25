"""gives the clothes and the blanket their solved folds at render time (film/fold_part.py made them): attach()"""
import bpy, os
def sleeves(keep=.085):
    """the skin of the arms is only needed near the wrists: everything further up lies inside the sleeve and must never show through it"""
    o, rig = bpy.data.objects.get('ManForearms'), bpy.data.objects.get('Rig')
    if not o or not rig or o.vertex_groups.get('in_sleeve'): return
    W = {k: rig.data.bones['hand.'+k].head_local for k in 'LR'}; E = {k: rig.data.bones['fore.'+k].head_local for k in 'LR'}; hide = []
    for v in o.data.vertices:
        k = 'L' if v.co.x > 0 else 'R'; a = (E[k]-W[k]); l = a.length; t = (v.co-W[k]).dot(a)/l
        if t > keep: hide.append(v.index)
    g = o.vertex_groups.new(name='in_sleeve'); g.add(hide, 1., 'REPLACE'); m = o.modifiers.new('InSleeve', 'MASK'); m.vertex_group = 'in_sleeve'; m.invert_vertex_group = True; print('SLEEVES skin points hidden inside them:', len(hide), 'of', len(o.data.vertices), flush=True)
def creases(o, ny=96, nx=132, rng=.024):
    """the small creases of slept-in linen (film/crumple.py) as real relief on the blanket; they stick to the cloth"""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'crumple.png')
    if not o or not os.path.exists(p) or len(o.data.vertices) != ny*nx: print('CREASES none'); return
    import numpy as np; li = np.empty(len(o.data.loops), 'i4'); o.data.loops.foreach_get('vertex_index', li); u = o.data.uv_layers.new(name='Crease', do_init=False); u.data.foreach_set('uv', np.stack([li % nx/(nx-1), li//nx/(ny-1)], 1).astype('f4').ravel()); u0 = o.data.uv_layers.get('UVMap'); u0.active = True; u0.active_render = True
    im = bpy.data.images.load(p); im.colorspace_settings.name = 'Non-Color'; t = bpy.data.textures.new('Crease', 'IMAGE'); t.image = im; t.extension = 'EXTEND'; m = o.modifiers.new('Creases', 'DISPLACE'); m.texture = t; m.texture_coords = 'UV'; m.uv_layer = 'Crease'; m.mid_level = 0.; m.strength = rng
    for s in o.modifiers:
        if s.type == 'SUBSURF': s.render_levels = 2
    print('CREASES on the blanket', [k.type for k in o.modifiers], flush=True)
def attach(d='/content/h/fin/cache', part=None):
    sleeves(); part = part or os.path.splitext(os.path.basename(bpy.data.filepath))[0]; n = 0
    for k in ('Hoodie', 'Hood', 'Jeans', 'Duvet'):
        o = bpy.data.objects.get(k); p = os.path.join(d, '%s_%s.pc2' % (part, k))
        if not o or not os.path.exists(p): continue
        import struct
        with open(p, 'rb') as f: h = struct.unpack('<iiffi', f.read(32)[12:])
        if h[1] != len(o.data.vertices): print('FOLDS wrong size', k, h[1], len(o.data.vertices), flush=True); continue
        for m in list(o.modifiers):
            if m.type in ('ARMATURE', 'MESH_CACHE'): o.modifiers.remove(m)
        m = o.modifiers.new('Folds', 'MESH_CACHE'); m.cache_format = 'PC2'; m.filepath = p; m.frame_start = h[2]; m.frame_scale = 1.; m.time_mode = 'FRAME'; m.play_mode = 'SCENE'; m.interpolation = 'LINEAR'; m.forward_axis = 'POS_Y'; m.up_axis = 'POS_Z'; m.deform_mode = 'OVERWRITE'
        while o.modifiers.find('Folds') > 0: o.modifiers.move(o.modifiers.find('Folds'), o.modifiers.find('Folds')-1)
        for s in o.modifiers:
            if s.type == 'SUBSURF': s.render_levels = max(s.render_levels, 2 if k != 'Duvet' else 1)
        n += 1
    creases(bpy.data.objects.get('Duvet')); print('FOLDS attached to', n, 'pieces of', part, flush=True); return n
