"""gives hoodie and jeans real skeleton weights (they had none): blender -b man.blend --python film/bind_clothes.py -> film/man_film.blend"""
import bpy, os, numpy as np
from mathutils.kdtree import KDTree
D=os.path.dirname(os.path.abspath(__file__)); b=bpy.data.objects['Body']; names=[g.name for g in b.vertex_groups if g.name!='visible']; ix={g.index:names.index(g.name) for g in b.vertex_groups if g.name in names}
W=np.zeros((len(b.data.vertices),len(names)))
for v in b.data.vertices:
    for g in v.groups:
        if g.group in ix: W[v.index,ix[g.group]]=g.weight
co=[v.co.copy() for v in b.data.vertices]; no=[v.normal.copy() for v in b.data.vertices]; kd=KDTree(len(co)); [kd.insert(c,i) for i,c in enumerate(co)]; kd.balance()
fold=[names.index(n) for n in names if n[:-3] in ('thumb','index','middle','ring','pinky')]
for n in names:                                                  # fingers never pull cloth: hand over to the hand bone
    if n[:-3] in ('thumb','index','middle','ring','pinky'): W[:,names.index('hand.'+n[-1])]+=W[:,names.index(n)]; W[:,names.index(n)]=0
for on,ban in (('Hoodie',('head','shin','foot')),('Jeans',('arm','fore','hand','head','neck'))):
    o=bpy.data.objects[on]; me=o.data; w=np.zeros((len(me.vertices),len(names))); w0=W.copy(); w0[:,[i for i,n in enumerate(names) if n.split('.')[0] in ban]]=0; ok=w0.sum(1)>.5
    for v in me.vertices:
        s=0
        for c,i,d in kd.find_n(v.co,40):
            if not ok[i]: continue
            k=max(0,no[i].dot(v.normal)+.1)**2/(d+.004)**2; w[v.index]+=w0[i]*k; s+=k
        if s==0: i=min((r for r in kd.find_n(v.co,400) if ok[r[1]]),key=lambda r:r[2])[1]; w[v.index]=w0[i]
    w/=w.sum(1,keepdims=True); e=np.array([x.vertices[:] for x in me.edges]); dg=np.bincount(e.ravel(),minlength=len(w))[:,None]
    for _ in range(12): s=np.zeros_like(w); np.add.at(s,e[:,0],w[e[:,1]]); np.add.at(s,e[:,1],w[e[:,0]]); w=.5*w+.5*s/dg
    w[w<.01]=0; w/=w.sum(1,keepdims=True); o.vertex_groups.clear()
    for j,n in enumerate(names):
        q=np.nonzero(w[:,j])[0]
        if len(q): g=o.vertex_groups.new(name=n); [g.add([int(i)],float(w[i,j]),'REPLACE') for i in q]
    print('BOUND',on,'verts',len(w),'bones',len(o.vertex_groups),'weight sum min %.3f'%w.sum(1).min())
import bmesh
hd=bpy.data.objects['Hood']; nz,ns=46,61; assert len(hd.data.vertices)==nz*ns; bm=bmesh.new(); bm.from_mesh(hd.data); bm.verts.ensure_lookup_table(); T={}
for row,k in ((nz-1,1.),(nz-2,.55),(nz-3,.25)):
    for b_ in range(ns//2):
        a,c=bm.verts[row*ns+b_],bm.verts[row*ns+ns-1-b_]; m=(a.co+c.co)/2; a.co=a.co.lerp(m,k); c.co=c.co.lerp(m,k)
        if row==nz-1: T[c]=a
bmesh.ops.weld_verts(bm,targetmap=T); bmesh.ops.recalc_face_normals(bm,faces=bm.faces); open_=sum(e.is_boundary for e in bm.edges); 
hv=[v for v in b.data.vertices if v.co.z>1.44 and v.co.y>-.30]; kh=KDTree(len(hv)); [kh.insert(v.co,i) for i,v in enumerate(hv)]; kh.balance(); moved=0; front={v.index for e in bm.edges if e.is_boundary for v in e.verts}
for _ in range(6):                                                   # room for the thickness of the cloth and for the head to turn
    for v in bm.verts:
        if v.co.z<1.50: continue
        c,i,d=kh.find(v.co); n=hv[i].normal; h=(v.co-hv[i].co).dot(n); need=.021 if v.index not in front else .012
        if h<need and d<.06: v.co+=n*(need-h)*.7; moved+=1
    if _<5:
        q={v:sum((e.other_vert(v).co for e in v.link_edges),v.co*0)/len(v.link_edges) for v in bm.verts if v.index not in front and v.co.z>1.50}
        for v,c in q.items(): v.co=v.co.lerp(c,.25)
rimv=[v for v in bm.verts if v.is_boundary and v.co.z>1.66]
for _ in range(90):                                                  # a soft round crown instead of a box corner
    q={} if _>24 else {v:sum((e.other_vert(v).co for e in v.link_edges if e.is_boundary),v.co*0)/max(1,sum(e.is_boundary for e in v.link_edges)) for v in rimv}
    q.update({v:sum((e.other_vert(v).co for e in v.link_edges),v.co*0)/len(v.link_edges) for v in bm.verts if not v.is_boundary and v.co.z>1.60})
    for v,c in q.items(): v.co=v.co.lerp(c,.45)
    for v in bm.verts:
        if v.co.z>1.60:
            c,i,d=kh.find(v.co); h=(v.co-hv[i].co).dot(hv[i].normal); need=.019 if not v.is_boundary else .012
            if h<need and d<.06: v.co+=hv[i].normal*(need-h)
for _ in range(5):                                                   # take the point off the crown
    bm.verts.ensure_lookup_table(); X=np.array([v.co[:] for v in bm.verts]); ar=np.array([sum(f.calc_area() for f in v.link_faces)/4 for v in bm.verts]); pk=X[X[:,2].argmax()]; near=np.nonzero(np.linalg.norm(X-pk,axis=1)<.13)[0]
    for i in near:
        if bm.verts[i].is_boundary: continue
        d2=((X-X[i])**2).sum(1); w_=ar*np.exp(-d2/(2*.032**2)); m_=(X*w_[:,None]).sum(0)/w_.sum(); t_=max(0,1-np.linalg.norm(X[i]-pk)/.13); bm.verts[i].co=X[i]+(m_-X[i])*min(1,t_*1.8)
    for v in bm.verts:
        if v.co.z>1.60:
            c,i,d=kh.find(v.co); h_=(v.co-hv[i].co).dot(hv[i].normal)
            if h_<.019 and d<.06 and not v.is_boundary: v.co+=hv[i].normal*(.019-h_)
low=min((v.co-hv[kh.find(v.co)[1]].co).dot(hv[kh.find(v.co)[1]].normal) for v in bm.verts if v.co.z>1.62 and v.index not in front)
bm.to_mesh(hd.data); bm.free(); [setattr(p,'use_smooth',True) for p in hd.data.polygons]; print('BOUND hood sewn, open edges left',open_,'| points moved out',moved,'| tightest gap to the head %.1f mm'%(low*1e3))
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(D,'man_film.blend'))
