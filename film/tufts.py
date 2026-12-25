"""Real loops of wool on the runner wherever the camera lies on the floor. Runs at render time (Blender 4.5), after the papers were laid on the old surface.
loops(y0, y1): the flat carpet is lowered by the height of the pile between y0 and y1, the loops end exactly where its surface was: hand, phone and papers still touch it"""
import bpy, math, os
import numpy as np
PILE = .0056; REGION = dict(act3b=(-5.9, -3.30))


def noise(x, y, seed, n=14, wave=.10):
    r = np.random.default_rng(seed); a, k, p = r.uniform(0, 6.28, n), 2*np.pi/(wave*r.uniform(.5, 1.8, n)), r.uniform(0, 6.28, n); return np.sin(x[:, None]*k*np.cos(a)+y[:, None]*k*np.sin(a)+p).sum(1)/n**.5


def yarn(src):
    """the colours of the runner, looked up from where a loop stands"""
    m = src.copy(); m.name = 'RunnerYarn'; t = m.node_tree; N = t.nodes; L = t.links; b = next(n for n in N if n.type == 'BSDF_PRINCIPLED'); new = N.new
    pos = new('ShaderNodeNewGeometry').outputs['Position']; sp = new('ShaderNodeSeparateXYZ'); L.new(pos, sp.inputs[0])
    def mt(op, a, b_=None): q = new('ShaderNodeMath'); q.operation = op; [(L.new(v, q.inputs[i]) if hasattr(v, 'links') else setattr(q.inputs[i], 'default_value', v)) for i, v in enumerate((a, b_)) if v is not None]; return q.outputs[0]
    u = mt('SUBTRACT', mt('ADD', sp.outputs[0], 1.10), mt('MULTIPLY', mt('SINE', mt('MULTIPLY', sp.outputs[1], .9)), .02)); v = mt('SUBTRACT', 2.2, sp.outputs[1]); c = new('ShaderNodeCombineXYZ'); L.new(u, c.inputs[0]); L.new(v, c.inputs[1])
    for n in list(N):
        if n.type == 'UVMAP':
            for l in list(n.outputs[0].links): L.new(c.outputs[0], l.to_socket)
        if n.type == 'NORMAL_MAP' or n.type == 'BUMP': [L.remove(l) for l in list(n.outputs[0].links)]
        if n.type == 'TEX_IMAGE' and n.image and 'dirty_carpet' in n.image.name:                       # the photo of the pile is not needed here: the loops are real
            for o in n.outputs:
                for l in list(o.links): s = l.to_socket; L.remove(l); hasattr(s, 'default_value') and s.type == 'RGBA' and setattr(s, 'default_value', (.030, .030, .030, 1))
    h = new('ShaderNodeHairInfo'); i = h.outputs['Intercept']; e = mt('MINIMUM', i, mt('SUBTRACT', 1., i)); r = new('ShaderNodeMapRange'); L.new(e, r.inputs[0]); r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = .05, .38, .28, 1.12; rd = new('ShaderNodeMapRange'); L.new(h.outputs['Random'], rd.inputs[0]); rd.inputs[3].default_value, rd.inputs[4].default_value = .55, 1.45; f = mt('MULTIPLY', r.outputs[0], rd.outputs[0]); cc = new('ShaderNodeCombineXYZ'); [L.new(f, cc.inputs[k]) for k in range(3)]; vm = new('ShaderNodeVectorMath'); vm.operation = 'MULTIPLY'; s = b.inputs['Base Color'].links[0].from_socket; L.new(s, vm.inputs[0]); L.new(cc.outputs[0], vm.inputs[1]); L.new(vm.outputs[0], b.inputs['Base Color']); return m


def loops(y0=None, y1=None, part=None):
    o = bpy.data.objects.get('Runner'); part = part or os.path.splitext(os.path.basename(bpy.data.filepath))[0]
    if not o or (y0 is None and part not in REGION): return
    y0, y1 = (y0, y1) if y0 is not None else REGION[part]; me = o.data; V = np.empty(len(me.vertices)*3); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3); nx = 25; ny = len(V)//nx; G = V.reshape(ny, nx, 3); Z = G[..., 2].copy(); r = np.random.default_rng(3)
    dx, dy = .0042, .0047; a, b = np.meshgrid(np.arange(0, 1.074, dx), np.arange(y0, y1, dy)); a = a+np.where(np.arange(a.shape[0]) % 2, dx/2, 0)[:, None]; u, y = a.ravel()+r.normal(0, .0005, a.size), b.ravel()+r.normal(0, .0005, a.size); k = r.random(u.size) < np.clip((y-y0)/.45, .0, 1.)*.97; u, y = u[k], y[k]                                # thins out into the haze at the far end
    fj = np.clip((2.2-y)/12.4*(ny-1), 0, ny-1.001); fi = np.clip(u/1.08*(nx-1), 0, nx-1.001); j, i = fj.astype(int), fi.astype(int); tj, ti = fj-j, fi-i; z = Z[j, i]*(1-tj)*(1-ti)+Z[j+1, i]*tj*(1-ti)+Z[j, i+1]*(1-tj)*ti+Z[j+1, i+1]*tj*ti; x = -1.10+u+.02*np.sin(y*.9)
    n = len(x); wear = np.clip(.80+.24*noise(x, y, 5, wave=.35)-.35*np.exp(-((u-.54)/.20)**2)*np.clip(.6+.5*noise(x, y, 8, wave=.8), 0, 1), .38, 1.); an = r.normal(math.pi/2, .55, n)+.5*noise(x, y, 9, wave=.05); hl = r.uniform(.0019, .0027, n); lean = np.stack([noise(x, y, 11, wave=.12), noise(x, y, 12, wave=.12)], 1)*.0011+r.normal(0, .0005, (n, 2)); K = 6; Q = 4; t = np.linspace(0, math.pi, K); P = np.empty((n, Q, K, 3), 'f4'); d = np.stack([np.cos(an), np.sin(an)], 1); s = np.stack([-d[:, 1], d[:, 0]], 1)
    for q in range(Q):
        of = (q-(Q-1)/2)*.00062+r.normal(0, .00016, n); tw = r.normal(0, .00035, (n, 1)); c = -np.cos(t)[None]*hl[:, None]*(1+.12*r.normal(0, 1, (n, 1))); hgt = np.sin(t)[None]**.72*(PILE*wear*r.uniform(.86, 1.02, n))[:, None]; top = np.sin(t)[None]
        P[:, q, :, 0] = x[:, None]+d[:, :1]*c+s[:, :1]*(of[:, None]+tw*top)+lean[:, :1]*top; P[:, q, :, 1] = y[:, None]+d[:, 1:]*c+s[:, 1:]*(of[:, None]+tw*top)+lean[:, 1:]*top; P[:, q, :, 2] = (z-PILE)[:, None]+hgt
    m = n*Q; cu = bpy.data.hair_curves.new('RunnerLoops'); cu.add_curves([K]*m); cu.attributes['position'].data.foreach_set('vector', P.reshape(-1)); a_ = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT'); a_.data.foreach_set('value', np.repeat(r.uniform(.00050, .00066, m).astype('f4'), K)); ob = bpy.data.objects.new('RunnerLoops', cu); (o.users_collection[0] if o.users_collection else bpy.context.scene.collection).objects.link(ob); ob.matrix_world = o.matrix_world
    if o.data.materials: cu.materials.append(yarn(o.data.materials[0]))
    w = np.clip((G[..., 1]-(y0-.02))/.45, 0, 1)*(G[..., 1] < y1+.06); G[..., 2] = np.maximum(Z-PILE*w, .0012); me.vertices.foreach_set('co', G.ravel()); me.update(); print('TUFTS %d loops, %d threads between y %.1f and %.1f' % (n, m, y0, y1), flush=True)
