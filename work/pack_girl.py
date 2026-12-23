# 立ち姿・衣装・骨・表情をまとめて girl/ へ書き出す。 GLBは VRM 0.x の印(表情・揺れ・視線)を残す
import io,copy
import bpy
from mathutils.bvhtree import BVHTree
from PIL import Image,ImageDraw,ImageFilter
import sleeve as SL
from kimono import *
import trimesh_lite as tl
from vrm import Q as QM
OUT=os.path.dirname(HERE)+'/girl/'; os.makedirs(OUT,exist_ok=True); S=np.load(HERE+'/out/sleeve.npz')
# ---- 絵
def src(i): return Image.open(io.BytesIO(v.view(v.j['images'][i]['bufferView']))).convert('RGBA')
import colorsys
def iris(im):                                            # 青緑 -> 琥珀
  a=np.asarray(im,float)/255; hsv=np.asarray(im.convert('RGB').convert('HSV'),float)/255; h=hsv[...,0]; H=np.interp(h,[0,.15,.25,.5,.62,1],[.09,.115,.115,.065,.035,.05]); q=np.stack([H,np.clip(hsv[...,1]*1.0+.02,0,1),np.clip(hsv[...,2]*.94,0,1)],-1); o=Image.fromarray((q*255).astype(np.uint8),'HSV').convert('RGB'); o.putalpha(im.getchannel('A')); return o
def skin_tex(im):                                        # 使う面の周りだけ残し, 残り(下着や靴の絵)は肌色で塗りつぶす
  W=1024; im=im.resize((W,W),Image.LANCZOS).convert('RGB'); m=Image.new('L',(W,W)); d=ImageDraw.Draw(m)
  for t in skinI: d.polygon([tuple(p) for p in (body['uv'][t]%1.0001)*W],fill=255,outline=255)
  m=m.filter(ImageFilter.MaxFilter(9)); a=np.asarray(im,float); k=np.asarray(m)>0; base=np.median(a[k],0); a[~k]=base; return Image.fromarray(a.astype(np.uint8)).resize((512,512),Image.LANCZOS)
def kimono_tex():                                        # 黄八丈ふうの格子。一枚 = 6cm
  n=1024; a=np.zeros((n,n,3))+np.array([222,164,62]); u=np.arange(n)/n
  def line(c,w,col,k):
    for ax in (0,1): m=np.clip((w/2-abs((u-c+.5)%1-.5))*n+.5,0,1)*k; a[:]=a*(1-(m[:,None] if ax else m[None,:])[...,None])+np.array(col)*(m[:,None] if ax else m[None,:])[...,None]
  line(.5,.16,(150,84,34),.55); line(.385,.022,(86,42,26),.8); line(.615,.022,(86,42,26),.8); line(0,.030,(248,216,140),.75)
  r=np.random.default_rng(1); a*=1+.03*np.sin(np.arange(n)*2*np.pi/8)[:,None,None]*np.sin(np.arange(n)*2*np.pi/8)[None,:,None]; return Image.fromarray(np.clip(a,0,255).astype(np.uint8)).resize((512,512),Image.LANCZOS)
def obi_tex():                                           # 茜に, 独鈷ふうの縞とひし形
  w,h=1024,1024; im=Image.new('RGB',(w,h),(150,34,38)); d=ImageDraw.Draw(im); c=(236,206,150); dk=(108,20,28)
  for y,t,q in ((90,14,c),(122,5,c),(902,5,c),(934,14,c),(300,5,dk),(724,5,dk)): d.rectangle([0,y-t//2,w,y+t//2],fill=q)
  for i in range(4):
    x=(i+.5)*w/4; d.polygon([(x-104,512),(x,372),(x+104,512),(x,652)],fill=c); d.polygon([(x-78,512),(x,407),(x+78,512),(x,617)],fill=(150,34,38)); d.polygon([(x-44,512),(x,453),(x+44,512),(x,571)],fill=c)
    x=i*w/4
    for x in (x,x+w): d.polygon([(x-22,512),(x,482),(x+22,512),(x,542)],fill=c)
  return im.resize((512,512),Image.LANCZOS)
def apron_tex():                                         # 紺の前掛けに, 提灯と同じ「茶」の字
  w,h=768,1024; a=Image.new('RGB',(w,h),(44,60,112)); d=ImageDraw.Draw(a); d.rectangle([0,h-92,w,h-80],fill=(226,216,192)); d.rectangle([0,h-68,w,h-63],fill=(226,216,192))
  L=Image.open(os.path.dirname(HERE)+'/tex/lamp_c.webp').convert('L'); box=(160,108,354,396); g=np.asarray(L.crop(box),float); g=np.clip((np.percentile(g,85)*.62-g)/18+.5,0,1); m=Image.fromarray((g*255).astype(np.uint8)); s=300; m=m.resize((s,int(s*(box[3]-box[1])/(box[2]-box[0])*.72)),Image.LANCZOS).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(4)).point(lambda x: max(0,min(255,(x-128)*6))); a.paste((232,222,198),((w-m.size[0])//2,395),m); return a
tiny=lambda c: Image.new('RGB',(4,4),c)
hx=src(22).resize((256,512),Image.LANCZOS); sp=src(24).convert('L').resize((256,512),Image.LANCZOS); hx=Image.merge('RGB',[hx.convert('L'),sp,hx.convert('L')])
hb=src(19).resize((512,512),Image.LANCZOS); hb=Image.merge('RGBA',[hb.convert('L'),Image.new('L',(512,512)),hb.convert('L'),hb.getchannel('A')])
TEX={'skin':skin_tex(src(15)),'face':src(11).convert('RGB'),'mouth':src(0).resize((256,256),Image.LANCZOS).convert('RGB'),'white':src(4).resize((512,256),Image.LANCZOS).convert('RGB'),'iris':iris(src(9)),'high':src(10).resize((512,256),Image.LANCZOS),'line':src(5),'lash':src(7),'brow':src(8),'extra':src(14),'hair':hx,'hairback':hb,'kimono':kimono_tex(),'obi':obi_tex(),'apron':apron_tex(),'plain':tiny((255,255,255))}
MATS=list(TEX); FACEM={0:'mouth',1:'white',2:'line',3:'lash',4:'brow',5:'iris',6:'high',7:'face',8:'extra'}
# ---- 衣装をまとめ, 法線と, 物かげの暗さ(AO)を求める
G={}
for p in parts:
  g=G.setdefault(p['mat'],dict(P=[],uv=[],I=[],J=[],W=[],col=[],N=[])); o=sum(len(q) for q in g['P']); P=p['P']; w=tl.weld(P); Pu=np.zeros((w.max()+1,3)); Pu[w]=P; N=tl.vnormals(Pu,w[p['I']])[w]
  for k,x in (('P',P),('uv',p['uv']),('I',p['I']+o),('J',p['J']),('W',p['W']),('col',p['col']),('N',N)): g[k].append(x)
G={k:{q:np.concatenate(x) for q,x in g.items()} for k,g in G.items()}; G['kimono']['uv']/=.045
def ringI(n,m,rev): I=grid(n,m,True); return I[:,::-1] if rev else I
sl=[]
for s,A in (('L',S['L'][None]),('R',S['R'])):
  n,m=A.shape[1:3]; I=ringI(n,m,s=='R'); uv=np.stack(np.broadcast_arrays((np.arange(n)*SL.W_/(n-1))[:,None],(np.minimum(np.arange(m),m-np.arange(m))*2*SL.H_/m)[None]),-1); sl.append(dict(side=s,A=A,I=I,uv=uv.reshape(-1,2)))
occ=[(p['P'],p['I']) for p in parts]+[(face['P'],face['I'][7]),(hair['P'],HI)]+[(q['A'][0].reshape(-1,3),q['I']) for q in sl]
off=0; VV,FF=[],[]
for P,I in occ: VV.append(P); FF.append(I+off); off+=len(P)
BV=BVHTree.FromPolygons(np.concatenate(VV).tolist(),np.concatenate(FF).tolist(),all_triangles=True)
rng=np.random.default_rng(5); H=rng.normal(size=(28,3)); H/=np.linalg.norm(H,axis=1,keepdims=True)
def ao(P,N,R=.10):
  o=np.zeros(len(P))
  for i,(p,n) in enumerate(zip(P,N)):
    d=H+n*1.02; q=p+n*.0035; o[i]=np.mean([1-(1-h/R) if (h:=BV.ray_cast(q.tolist(),x.tolist(),R)[3]) is not None else 1 for x in d])
  return o
for k,g in G.items(): g['ao']=ao(g['P'],g['N'])
su=np.unique(skinI); sao=np.ones(len(BP)); sao[su]=ao(BP[su],body['N'][su],.07)
for q in sl: X=q['A'][0].reshape(-1,3); q['ao']=ao(X,tl.vnormals(X,q['I']),.07); q['ao']=gf(gf(q['ao'].reshape(q['A'].shape[1:3]),1.2,axis=0),1.2,axis=1,mode='wrap').ravel()
# ---- GLB
j=v.j; J2=dict(asset=dict(version='2.0',generator='hakone-chaya work/pack_girl.py'),scene=0,scenes=j['scenes'],bufferViews=[],accessors=[],meshes=[],materials=[],textures=[],images=[],samplers=[dict(magFilter=9729,minFilter=9987,wrapS=10497,wrapT=10497)],extensionsUsed=['VRM','EXT_texture_webp'],extensionsRequired=['EXT_texture_webp'],nodes=copy.deepcopy(j['nodes'])); buf=bytearray()
def bv(b,t=None): 
  while len(buf)%4: buf.append(0)
  J2['bufferViews'].append(dict(buffer=0,byteOffset=len(buf),byteLength=len(b),**({'target':t} if t else {}))); buf.extend(b); return len(J2['bufferViews'])-1
def acc(a,typ,t=None,norm=False):
  a=np.ascontiguousarray(a); d=dict(bufferView=bv(a.tobytes(),t),componentType={np.dtype(k):c for c,k in CT.items()}[a.dtype],count=len(a),type=typ)
  if norm: d['normalized']=True
  if typ=='VEC3' and a.dtype==np.float32: d['min']=a.min(0).tolist(); d['max']=a.max(0).tolist()
  J2['accessors'].append(d); return len(J2['accessors'])-1
for n,im in TEX.items():
  b=io.BytesIO(); im.save(b,'WEBP',quality=88,method=6,alpha_quality=95); J2['images'].append(dict(bufferView=bv(b.getvalue()),mimeType='image/webp')); k=len(J2['images'])-1; J2['textures'].append(dict(sampler=0,extensions={'EXT_texture_webp':{'source':k}})); J2['materials'].append(dict(name=n,pbrMetallicRoughness=dict(baseColorTexture=dict(index=k),metallicFactor=0),doubleSided=True)); print(n,len(b.getvalue())//1024,'KB')
JT=[i for i in range(len(j['nodes'])) if i not in(0,1,158,159,160)]; JX={n:i for i,n in enumerate(JT)}
def prim(P,N,uv,I,J,W,mat,ao=None,col=None,morph=None):
  use,inv=np.unique(I,return_inverse=True); c=np.ones((len(use),4)); c[:,3]=1 if ao is None else ao[use]
  if col is not None: c[:,:3]=np.sqrt(col[use])
  w=W[use]/W[use].sum(1,keepdims=True); w8=np.floor(w*255).astype(int); w8[np.arange(len(w8)),w.argmax(1)]+=255-w8.sum(1); jj=np.vectorize(lambda x: JX.get(x,0))(J[use]); jj[w8==0]=0
  A=dict(POSITION=acc(toG(P[use]).astype('f4'),'VEC3',34962),NORMAL=acc(toG(N[use]).astype('f4'),'VEC3',34962),TEXCOORD_0=acc(uv[use].astype('f4'),'VEC2',34962),COLOR_0=acc((np.clip(c,0,1)*255).round().astype(np.uint8),'VEC4',34962,True),JOINTS_0=acc(jj.astype(np.uint8),'VEC4',34962),WEIGHTS_0=acc(w8.astype(np.uint8),'VEC4',34962,True))
  d=dict(attributes=A,indices=acc(inv.reshape(-1).astype(np.uint16 if len(use)<65535 else np.uint32),'SCALAR',34963),material=MATS.index(mat))
  if morph is not None: d['targets']=[dict(POSITION=acc(toG(m[use]).astype('f4'),'VEC3',34962)) for m in morph]
  return d
VX=copy.deepcopy(j['extensions']['VRM']); keepG={'Neutral','A','Blink','Blink_L','Blink_R','Fun','Joy'}; VX['blendShapeMaster']['blendShapeGroups']=[g for g in VX['blendShapeMaster']['blendShapeGroups'] if g['name'] in keepG]
mu=sorted({b['index'] for g in VX['blendShapeMaster']['blendShapeGroups'] for b in g['binds']}); tg=v.j['meshes'][0]['primitives'][0]['targets']; MO=[np.einsum('nij,nj->ni',face['A'],toT(v.acc(tg[i]['POSITION']))) for i in mu]
for g in VX['blendShapeMaster']['blendShapeGroups']:
  g['materialValues']=[]
  for b in g['binds']: assert b['mesh']==0; b['index']=mu.index(b['index'])
byM={}
for I,m in zip(face['I'],face['mat']): byM.setdefault(FACEM[m],[]).append(I)
# ＞＜の目の飾りは使わない
J2['meshes'].append(dict(name='Face',primitives=[prim(face['P'],face['N'],face['uv'],np.concatenate(I),face['J'],face['W'],m,morph=MO) for m,I in byM.items() if m!='extra'],weights=[0]*len(MO)))
bp=[prim(BP,body['N'],body['uv'],skinI,body['J'],body['W'],'skin',ao=sao),prim(BP,body['N'],body['uv'],np.concatenate([body['I'][3],body['I'][6]]),body['J'],body['W'],'hairback')]+[prim(g['P'],g['N'],g['uv'],g['I'],g['J'],g['W'],k,ao=g['ao'],col=g['col']) for k,g in G.items()]
J2['meshes'].append(dict(name='Body',primitives=bp)); J2['meshes'].append(dict(name='Hair',primitives=[prim(hair['P'],hair['N'],hair['uv'],HI,hair['J'],hair['W'],'hair')]))
Qg=lambda R: QM.T@R@QM
def G4(M): O=np.eye(4); O[:3,:3]=QM.T@M[:3,:3]@QM; O[:3,3]=QM.T@M[:3,3]; return O
ibm=np.array([np.linalg.inv(G4(M1[i])).T for i in JT],'f4').reshape(-1,16); a=acc(ibm,'MAT4'); J2['skins']=[dict(joints=JT,inverseBindMatrices=a,skeleton=2)]
for i,n in enumerate(J2['nodes']):
  for k in('mesh','skin'): n.pop(k,None)
  n['rotation']=[float(x) for x in quat(Qg(R0[n['name']]))] if n['name'] in R0 else [0,0,0,1]
for i,m in ((0,0),(1,1),(159,2)): J2['nodes'][i].update(mesh=m,skin=0)
VX['materialProperties']=[dict(name=n,shader='VRM_USE_GLTFSHADER',renderQueue=2000,floatProperties={},vectorProperties={},textureProperties={},keywordMap={},tagMap={}) for n in MATS]; VX['meta'].pop('texture',None); VX['meta']['title']='箱根の茶屋の看板娘(VRoid公式サンプルを改変)'
VX['firstPerson']['meshAnnotations']=[]; PUFF={31,34,37,40,43}; sa=VX['secondaryAnimation']; sa['boneGroups']=[g for g in sa['boneGroups'] if g['comment'] not in('Bust','Sleeve','Skirt') and not all(b in PUFF for b in g['bones'])]
J2['extensions']={'VRM':VX}
while len(buf)%4: buf.append(0)
J2['buffers']=[dict(byteLength=len(buf))]; t=json.dumps(J2,ensure_ascii=False,separators=(',',':')).encode(); t+=b' '*(-len(t)%4); open(OUT+'girl.glb','wb').write(struct.pack('<III',0x46546C67,2,28+len(t)+len(buf))+struct.pack('<II',len(t),0x4E4F534A)+t+struct.pack('<II',len(buf),0x004E4942)+bytes(buf))
# ---- 袖の動きと, 腕の動き (z上の座標のまま)
allp=np.concatenate([q['A'].reshape(-1,3) for q in sl]); lo,hi=allp.min(0)-.001,allp.max(0)+.001; b=bytearray(); meta=dict(lo=lo.round(5).tolist(),hi=hi.round(5).tolist(),fps=FPS,parts=[])
for q in sl:
  f,n,m=q['A'].shape[:3]; meta['parts'].append(dict(side=q['side'],frames=f,n=n,m=m,uvw=SL.W_,uvh=SL.H_,rev=q['side']=='R')); X=((q['A'].reshape(-1,3)-lo)/(hi-lo)*65535).round().astype('<u2'); b+=X.tobytes(); 
  while len(b)%4: b.append(0)
for q in sl: b+=(np.clip(q['ao'],0,1)*255).round().astype(np.uint8).tobytes()
nf=S['R'].shape[0]; bones=sorted({k for k in right(1,0)}); cl={k:[] for k in bones}
for i in range(nf):
  R=pose(*clip(min(i/FPS,DUR)))
  for k in bones:
    x=quat(Qg(R[k])); x=-x if cl[k] and np.dot(cl[k][-1],x)<0 else x; cl[k].append(x)
meta['clip']={k:np.array(c).round(4).ravel().tolist() for k,c in cl.items()}
open(OUT+'sleeve.bin','wb').write(b); json.dump(meta,open(OUT+'motion.json','w'),separators=(',',':'))
for f in sorted(os.listdir(OUT)): print(f,os.path.getsize(OUT+f)//1024,'KB')
