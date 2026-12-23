# 彼女の立つ場所に届く光を, 茶屋の焼き付け済みの画像から測る(焼き直しはしない)。 -> girl/light.json
import json,re,base64,gzip,subprocess,os,numpy as np
from PIL import Image
import bpy
from mathutils.bvhtree import BVHTree
from mathutils import Vector as V
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
D=json.loads(subprocess.check_output(['node','--input-type=module','-e',f'import D from "{R}data.js";console.log(JSON.stringify(D))'],text=True)); E=[D['E'][k] for k in ('sky','sun','lamp')]
def load(n):
  s=re.search(r'["\'`]([A-Za-z0-9+/=\s]+)["\'`]',open(R+f'geo/{n}.js').read()).group(1); b=np.frombuffer(gzip.decompress(base64.b64decode(s)),np.uint8); at=0; o=[]
  for t,c,m in D['mesh'][n]['arr']:
    A=np.zeros((m,c),np.int64)
    for k in range(c):
      if t==1: A[:,k]=b[at:at+m]
      else: z=sum(b[at+q*m:at+(q+1)*m].astype(np.int64)<<(8*q) for q in range(t)); A[:,k]=np.cumsum((z>>1)^-(z&1))
      at+=m*t
    o.append(A)
  M=D['mesh'][n]; lo,hi=np.array(M['lo']),np.array(M['hi']); return lo+(o[0][:,:3]&0xffff)/65535*(hi-lo),((o[1][:,:3]+128)%256-128)/127.,(o[3][:,:3]&255)/255.,(o[4][:,:2]&0xffff)/65535.,o[5].reshape(-1,3),M['parts']
P,N,C,L,I=[],[],[],[],[]; mid=[]; off=0; IM=[]
for q,n in enumerate(['house','props','ground','paving','trees']):
  p,nn,c,l,i,parts=load(n); keep=np.ones(len(i),bool)
  for nm,s,cn in parts:
    if nm in('lamp','andon','fire','sign'): keep[s//3:(s+cn)//3]=0
  i=i[keep]; P.append(p);N.append(nn);C.append(c);L.append(l);I.append(i+off);mid.append(np.full(len(i),q)); off+=len(p); IM.append([np.asarray(Image.open(R+f'lm/{n}_{k}.webp').convert('L'),float)/255 for k in('sky','sun','lamp')])
P,N,C,L,I,mid=[np.concatenate(a) for a in (P,N,C,L,I,mid)]
bvh=BVHTree.FromPolygons(P.tolist(),I.tolist(),all_triangles=True)
def hit(o,d,far=60.):
  h=bvh.ray_cast(V(o),V(d),far)
  if h[0] is None: return None
  t=I[h[2]]; A=P[t]; w=np.linalg.lstsq(np.c_[A.T,][:, :],np.array(h[0]),rcond=None)[0]; w=np.clip(w,0,1); w/=w.sum(); uv=w@L[t]; q=mid[h[2]]; v=[]
  for im in IM[q]: H,W=im.shape; v.append(im[min(H-1,int((1-uv[1])*H)),min(W-1,int(uv[0]*W))])
  n=w@N[t]; return h[3],np.array(v)**2*E,(w@C[t])**2*2,n/np.linalg.norm(n)
SUN=np.array([-.595,-.761,.259]); SUN/=np.linalg.norm(SUN); LP=np.array([[-1.62,-.42,1.78,9],[-2.55,-1.7,.62,7],[4.15,-1.75,.62,7],[-.05,1.55,1.55,20],[2.1,1.2,1.35,24],[-2.32,1.75,.3,8]])
if __name__=='__main__':
  rng=np.random.default_rng(3)
  # ものさし合わせ: 開けた面の 夕日と灯りの焼き付け値
  s=[]; lampfit=[]
  for k in range(5000):
    o=np.array([rng.uniform(-5,5),rng.uniform(-4,-.3),2.]); d=rng.normal(size=3); d/=np.linalg.norm(d); h=hit(o+[0,0,-.7],d,9.)
    if not h: continue
    p=o+[0,0,-.7]+d*h[0]; nl=h[3]@SUN
    if nl>.2: s.append(h[1][1]/nl)
    e=0
    for l in LP[:3]:
      q=l[:3]-p; r=np.linalg.norm(q); c=max(0,h[3]@q/r)
      if c>.2 and r<2.2 and bvh.ray_cast(V(p+h[3]*.01),V(q/r),r-.12)[0] is None: lampfit.append(h[1][2]/(l[3]*c/r**2))
  sunK=float(np.percentile(s,97)); lampK=float(np.median(lampfit)); print('sunK',sunK,'lampK',lampK,len(lampfit))
  X0,Y0=-.55,-.47; hs=[.12,.45,.8,1.1,1.4]; sph=rng.normal(size=(420,3)); sph/=np.linalg.norm(sph,axis=1,keepdims=True); AX=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1.]]); cube=[]; lv=[]
  for z in hs:
    B=np.zeros((420,3))
    for i,d in enumerate(sph):
      h=hit([X0,Y0,z],d)
      if h is None: B[i]=[E[0]*.72 if d[2]>0 else 0,0,0]
      else: B[i]=h[1]*np.clip(h[2].mean(),.04,.6)
    c=np.maximum(AX@sph.T,0); cube.append(((c@B)/c.sum(1,keepdims=True)).round(4).tolist()); lv.append([round(float(np.mean([bvh.ray_cast(V((X0+dx,Y0+dy,z)),V((q:=l[:3]-[X0+dx,Y0+dy,z])/np.linalg.norm(q)),np.linalg.norm(q)-.14)[0] is None for dx in(-.08,.08) for dy in(-.08,.08)])),2) for l in LP])
  # 夕日の当たり方: 体の各点から光の進む先の面を見る
  gx,gz=np.linspace(-.3,.3,13),np.linspace(.0,1.6,33); vis=np.zeros((33,13))
  for a,z in enumerate(gz):
    for b,x in enumerate(gx):
      v=[]
      for dy in (-.12,0,.06):
        h=hit([X0+x,Y0+dy,z],-SUN)
        if h: v.append(np.clip(h[1][1]/(max(h[3]@SUN,.12)*sunK),0,1.1))
      vis[a,b]=np.mean(v) if v else 0
  from scipy.ndimage import gaussian_filter; vis=gaussian_filter(vis,.7)
  h=hit([X0,Y0,.5],[0,0,-1]); foot=.5-h[0]; print('ground',foot); print((vis*9).round().astype(int)[::-2]); print(np.array(cube).round(3)); print(lv)
  os.makedirs(R+'girl',exist_ok=True); json.dump(dict(at=[X0,Y0,round(float(foot),4)],h=hs,cube=cube,lamp=lv,sunK=round(sunK,4),lampK=round(lampK,5),sun=dict(x=[-.3,.3,13],z=[0,1.6,33],v=(np.clip(vis,0,1)*255).round().astype(int).ravel().tolist())),open(R+'girl/light.json','w'))
