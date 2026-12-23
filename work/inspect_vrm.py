"""python3 -I inspect.py x.zip : zip内のVRMを実行せず構造だけ読む"""
import sys,zipfile,json,struct,io
from PIL import Image
z=zipfile.ZipFile(sys.argv[1]);[print(i.filename,i.file_size) for i in z.infolist()]
n=[i for i in z.namelist() if i.lower().endswith(('.vrm','.glb'))][0];b=z.read(n);assert b[:4]==b'glTF'
L=struct.unpack('<I',b[12:16])[0];J=json.loads(b[20:20+L]);B=b[28+L:]
v=J['extensions']['VRM'];print('META',json.dumps(v['meta'],ensure_ascii=False))
print('bones',{h['bone']:J['nodes'][h['node']]['name'] for h in v['humanoid']['humanBones']})
for m in J['meshes']:
    print('MESH',m['name'],len(m['primitives']),'morph',len(m['primitives'][0].get('targets',[])))
    for p in m['primitives']: print('   ',J['materials'][p['material']]['name'],J['accessors'][p['attributes']['POSITION']]['count'],J['accessors'][p['indices']]['count']//3)
print('blend',[(g['name'],g['presetName'],len(g['binds'])) for g in v['blendShapeMaster']['blendShapeGroups']])
print('spring',[(g.get('comment'),len(g['bones'])) for g in v['secondaryAnimation']['boneGroups']])
T=[]
for k,i in enumerate(J['images']):
    w=J['bufferViews'][i['bufferView']];o=w.get('byteOffset',0);im=Image.open(io.BytesIO(B[o:o+w['byteLength']]));print('IMG',k,i.get('name'),im.size,im.mode);T.append(im.convert('RGBA').resize((250,250)))
S=Image.new('RGB',(250*8,250*((len(T)+7)//8)),(120,120,130))
for k,i in enumerate(T): S.paste(i,(k%8*250,k//8*250),i)
S.save(sys.argv[2])
