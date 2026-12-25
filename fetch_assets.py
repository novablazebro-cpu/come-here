"""Downloads the free (CC0) files: Poly Haven textures (2k jpg) and models (1k .blend), Blender human base meshes."""
import json, os, urllib.request, concurrent.futures as cf, hashlib
H={'User-Agent':'generic-client'}; D=os.path.dirname(os.path.abspath(__file__))
def raw(u): return urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=90).read()
TX=['decrepit_wallpaper','old_wood_floor','old_wooden_floor_02','dark_paneled_wood','damaged_plaster','floral_jacquard','cotton_jersey','denim_fabric']
MD=['vintage_grandfather_clock_01','ClassicConsole_01','WoodenChair_01','GothicCabinet_01','fancy_picture_frame_01','fancy_picture_frame_02','hanging_picture_frame_01','ornate_mirror_01','Chandelier_03','wooden_candlestick','ArmChair_01','antique_ceramic_vase_01']
jobs=[]
for k in TX:
    f=json.loads(raw('https://api.polyhaven.com/files/'+k))
    for m in ('Diffuse','nor_gl','Rough'): q=f[m]['2k']['jpg']; jobs.append((q['url'],os.path.join(D,'textures','%s_%s.jpg'%(k,m)),q['md5']))
for k in MD:
    g=json.loads(raw('https://api.polyhaven.com/files/'+k))['blend']['1k']['blend']; jobs.append((g['url'],os.path.join(D,'assets',k,k+'.blend'),g['md5']))
    for p,v in g.get('include',{}).items():
        assert '..' not in p; jobs.append((v['url'],os.path.join(D,'assets',k,p),v['md5']))
jobs.append(('https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.1.0.zip',os.path.join(D,'human','bundle.zip'),None))
def go(j):
    u,p,h=j; os.makedirs(os.path.dirname(p),exist_ok=True)
    if not os.path.exists(p):
        b=raw(u); assert h is None or hashlib.md5(b).hexdigest()==h,u; open(p,'wb').write(b)
    return os.path.getsize(p)
with cf.ThreadPoolExecutor(6) as ex: s=list(ex.map(go,jobs))
print(len(s),'files, %.0f MB, checksums ok'%(sum(s)/1e6))
