"""The hallway with its lights and mist, taken from make_scene.py so the look stays identical. build(house, lights, light, end) -> dict of lights"""
import bpy, os, sys, math, random
import numpy as np
from mathutils import Vector, Matrix
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D); sys.path[:0] = [D, R]
import house as HS
def fkeys(idb, path, ks, index=-1, interp='BEZIER'):
    for f, v in ks:
        if index >= 0: a = getattr(idb, path); a[index] = v; idb.keyframe_insert(path, index=index, frame=f)
        else: setattr(idb, path, v); idb.keyframe_insert(path, frame=f)
    for fc in idb.animation_data.action.fcurves:
        if fc.data_path.endswith(path):
            for k in fc.keyframe_points: k.interpolation = interp
def build(sc, cH, cL, light, end):
    HS.build(cH); import real; (real.runner(), real.weather(), real.mirror_glass()) if real.ON else None; s = open(os.path.join(R, 'make_scene.py'), encoding='utf8').read(); h = '# ---------------------------------------------------------------- '; a = s.index(h+'lights'); b = s.index(h+'story')
    ns = dict(bpy=bpy, os=os, sys=sys, math=math, random=random, np=np, Vector=Vector, Matrix=Matrix, HS=HS, D=R, cH=cH, cL=cL, sc=sc, light=light, fkeys=fkeys, END=end, GX=-.56, rnd=random.Random(3)); exec(compile(s[a:b], 'make_scene.py(lights)', 'exec'), ns)
    return {k: ns[k] for k in ('moon', 'win', 'side', 'up', 'fill', 'front', 'cand', 'flame', 'du')}
def candle(M, end, off=None):
    r = random.Random(8); C = [(f, 5.*(1+.22*math.sin(f*1.1)+.12*r.gauss(0, 1))*(1 if off is None or f < off else 0)) for f in range(1, end+1, 3)]; fkeys(M['cand'].data, 'energy', C, interp='LINEAR')
    if off: [(setattr(M['flame'], 'scale', (v,)*3), M['flame'].keyframe_insert('scale', frame=f)) for f, v in ((1, 1), (off-6, 1.2), (off-2, .35), (off, .001))]
def look(sc):
    r = sc.render; r.resolution_x, r.resolution_y = 1920, 816; r.fps = 24; v = sc.view_settings; v.view_transform = 'Filmic'; v.look = 'Medium High Contrast'; v.exposure = 1.45; c = sc.cycles; c.use_adaptive_sampling = True; c.adaptive_threshold = .04; c.use_denoising = True; c.max_bounces = 6; c.diffuse_bounces = 3; c.glossy_bounces = 4; c.volume_bounces = 0; c.transparent_max_bounces = 32; c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 4; c.volume_step_rate = 4; c.volume_max_steps = 72
