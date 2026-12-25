"""blender -b HorrorHouse.blend --python gpu.py -- OUTDIR SAMPLES PCT frames(list a,b,c or a:b:step)"""
import bpy, sys, os, time
o, n, pct, fr = sys.argv[sys.argv.index('--')+1:][:4]; sc = bpy.context.scene; os.makedirs(o, exist_ok=True)
F = [int(x) for x in fr.split(',')] if ':' not in fr else list(range(*[int(v)+(1 if i == 1 else 0) for i, v in enumerate(fr.split(':'))]))
p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = 'OPTIX'; p.get_devices(); dv = [d for d in p.devices if d.type == 'OPTIX']; assert dv, 'no gpu'
for d in p.devices: d.use = d.type == 'OPTIX'
sc.render.engine = 'CYCLES'; c = sc.cycles; c.device = 'GPU'; c.samples = int(n); c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_use_gpu = True; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.use_auto_tile = False; sc.render.use_persistent_data = True; sc.render.resolution_percentage = int(pct); t0 = time.time(); k = 0; step = lambda n: print('STEP %s at %.0f s' % (n, time.time()-t0), flush=True)
if os.environ.get('PRE'): c.denoising_prefilter = os.environ['PRE']                             # NONE keeps single hairs, ACCURATE smooths them
if os.environ.get('THR'): c.adaptive_threshold = float(os.environ['THR'])
if os.environ.get('RES'): sc.render.resolution_x, sc.render.resolution_y = (int(v) for v in os.environ['RES'].split('x'))      # e.g. RES=1600x2000 for upright pictures
try: sys.path.insert(0, '/content/h/film'); import ground; ground.papers()                      # floor papers rest on the floor
except Exception as e: print('ground skipped', e, flush=True)
step('papers done')
try: import tufts; tufts.loops()
except Exception as e: print('tufts skipped', e, flush=True)
try: import folds; folds.attach()
except Exception as e: print('folds skipped', e, flush=True)
step('folds done')
try:
    if os.environ.get('LITE', '1') != '0': import lite; lite.apply()
except Exception as e: print('lite skipped', e, flush=True)
step('lite done')
if os.environ.get('MB'): sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = float(os.environ['MB']); c.motion_blur_position = 'START'
CUTS = dict(act1=(121, 265, 361, 481, 581), act2a=(85, 301), act2b=(109, 205, 349, 457), act3a=(145, 253), act3b=(93, 217, 351)).get(os.path.splitext(os.path.basename(bpy.data.filepath))[0], ())
for f in F:
    if sc.render.use_motion_blur: c.motion_blur_position = 'END' if f+1 in CUTS else 'START'                  # the shutter never looks across a cut
    q = os.path.join(o, '%04d.png' % f)
    if os.path.exists(q): continue
    sc.frame_set(f); step('frame %d set' % f) if k == 0 else None; m = [x for x in sc.timeline_markers if x.camera and x.frame <= f]; sc.camera = max(m, key=lambda x: x.frame).camera; sc.render.filepath = q+'.part.png'; bpy.ops.render.render(write_still=True); os.rename(q+'.part.png', q); k += 1; print('FRAME', f, sc.camera.name, '%.1f s avg' % ((time.time()-t0)/k), flush=True)
print('ALL DONE', flush=True)
