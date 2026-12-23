# 看板娘の衣装づくり: 元モデル(CC0)を立ち姿へ曲げ, 体の線から小袖・帯・前掛け・足袋・草履を起こす
#   python3 work/kimono.py   -> work/out/girl.npz (このあと sleeve.py, pack_girl.py)
import os,sys,json; sys.path.insert(0,os.path.dirname(__file__))
import numpy as np
from vrm import *
from scipy.ndimage import gaussian_filter1d as gf, map_coordinates
from scipy.spatial import cKDTree
HERE=os.path.dirname(os.path.abspath(__file__)); os.makedirs(HERE+'/out',exist_ok=True)
v=Vrm(HERE+'/model/AvatarSample_E.vrm'); ID=v.id; M0=v.fk({})
pos=lambda M,b: M[ID[b]][:3,3]
sm=lambda a,b,x: (lambda t: t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))

# ---- 姿勢: 手首の位置と手の向きから腕を解く
def arm(side,wrist,pole,fdir,palm,shrug=0.,curl=(.12,.16,.1),spread=.0,thumb=(.25,.1,.1)):
  S='J_Bip_%s_'%side; sg=1 if side=='L' else -1; R={}; ax=np.array([sg,0,0.])
  Rs=axis([0,1,0],-sg*shrug); R[S+'Shoulder']=Rs
  sh=pos(M0,S+'Shoulder')+Rs@(pos(M0,S+'UpperArm')-pos(M0,S+'Shoulder')); u0=pos(M0,S+'LowerArm')-pos(M0,S+'UpperArm'); f0=pos(M0,S+'Hand')-pos(M0,S+'LowerArm')
  a,b=np.linalg.norm(u0),np.linalg.norm(f0); d=np.asarray(wrist,float)-sh; L=min(np.linalg.norm(d),(a+b)*.995); d/=np.linalg.norm(d); c=(a*a+L*L-b*b)/(2*a*L); p=np.asarray(pole,float); p=p-d*(p@d); p/=np.linalg.norm(p)
  el=sh+d*a*c+p*a*np.sqrt(max(0,1-c*c)); wr=sh+d*L; n=np.cross(el-sh,wr-el); n/=np.linalg.norm(n)
  # 曲がる面の法線を, Tポーズでは「前へ曲がる」軸(上下)に合わせる
  n0=np.array([0,0,1.])*(-sg); Gu=frame(el-sh,n)@frame(u0,n0).T; Gf=frame(wr-el,n)@frame(f0,n0).T
  Gh=frame(fdir,palm)@frame([sg,0,0],[0,0,-1]).T
  # 前腕のひねりは手首へ半分だけ伝える
  R[S+'UpperArm']=Rs.T@Gu; tw=Gf.T@Gh; from_ax=ax; w=np.array([tw[2,1]-tw[1,2],0,0])[0]; t=np.arctan2(w,tw[1,1]+tw[2,2]); Gf2=Gf@axis([1,0,0],t*.55)
  R[S+'LowerArm']=Gu.T@Gf2; R[S+'Hand']=Gf2.T@Gh
  for k,f in enumerate(['Index','Middle','Ring','Little']):
    for i in range(3): R[S+f+str(i+1)]=axis([0,1,0],sg*curl[i]*(1+.18*k))@(axis([0,0,1],sg*spread*(-1.5+k)*-1) if i==0 else np.eye(3))
  for i in range(3): R[S+'Thumb%d'%(i+1)]=axis([0,0,1],sg*thumb[i])
  return R
# 立ち姿: 前掛けの上で手を重ねる。左手が下, 右手が上
LEFT=arm('L',[.086,-.184,.838],[.93,.22,-.1],[-.86,-.16,-.46],[.10,.97,-.12],curl=(.10,.14,.08))
def right(k,w):                                        # k: 0=立ち姿 1=手を上げきる, w: 振り(-1..1)
  s=lambda a,b: np.asarray(a,float)*(1-k)+np.asarray(b,float)*k; h=np.sin(np.pi*k)
  wr=s([-.078,-.207,.850],[-.255,-.125,1.105])+h*np.array([-.045,-.055,.0])+k*w*np.array([.030,0,-.006])
  fd=s([.86,-.10,-.50],[-.12,-.10,.99])+h*np.array([.2,-.55,.25])+k*w*np.array([.42,0,0]); pl=s([-.10,.97,-.12],[.05,-.99,-.10])+h*np.array([-.75,-.1,-.2])
  return arm('R',wr,s([-.93,.22,-.1],[-.62,.22,-.75]),fd,pl,shrug=.10*k,curl=tuple(s((.10,.14,.08),(.10,.12,.08))),spread=.075*k,thumb=tuple(s((.25,.1,.1),(-.05,.0,.0))))
def pose(k=0.,w=0.): return {**LEFT,**right(k,w),'J_Bip_C_Neck':axis([1,0,0],.03),'J_Bip_C_Head':axis([1,0,0],.02)}
R0=pose(); M1=v.fk(R0)
FPS,DUR=20,3.7
def clip(t):
  up=float(sm(.0,.62,t)*(1-sm(2.75,3.45,t))); w=float(np.sin((t-.55)*2*np.pi/.62)*sm(.5,.8,t)*(1-sm(2.45,2.8,t))); return up,w

# ---- 元の体を立ち姿へ
def grab(mi,prims=None):
  m=v.j['meshes'][mi]; ps=m['primitives']; a=ps[0]['attributes']; sk=v.j['skins'][[n for n in v.j['nodes'] if n.get('mesh')==mi][0]['skin']]
  P,N,U,J,W=toT(v.acc(a['POSITION'])),toT(v.acc(a['NORMAL'])),v.acc(a['TEXCOORD_0']).astype(float),np.array(sk['joints'])[v.acc(a['JOINTS_0']).astype(int)],v.acc(a['WEIGHTS_0']).astype(float); W/=W.sum(1,keepdims=True)
  P1,A=skin(P,J,W,M1,np.linalg.inv(M0)); N1=np.einsum('nij,nj->ni',A,N); N1/=np.linalg.norm(N1,axis=1,keepdims=True)+1e-9
  return dict(P=P1,N=N1,uv=U,J=J,W=W,A=A,P0=P,I=[v.acc(p['indices']).astype(int).reshape(-1,3) for p in ps],mat=[p['material'] for p in ps])
body=grab(1); hair=grab(2); face=grab(0)
SK=np.concatenate(body['I'][:3]); BP=body['P']
def side_w(mesh,keys):                                 # 指定した骨の重みの合計
  k=np.array([any(q in n for q in keys) for n in v.name]); return (mesh['W']*k[mesh['J']]).sum(1)
arms=side_w(body,['UpperArm','LowerArm','Hand','Index','Middle','Ring','Little','Thumb'])
def dense(T,P,n=5):
  a=np.array([(i/n,j/n) for i in range(n+1) for j in range(n+1-i)]); w=np.c_[a,1-a.sum(1)]; return np.einsum('kq,tqd->tkd',w,P[T]).reshape(-1,3)

# ---- 体の線: 高さごとの凸包を極座標の半径で持つ
TH=np.linspace(-np.pi,np.pi,128,endpoint=False)          # 0 = 正面(-y), + = 本人の左(+x)
DIR=np.c_[np.sin(TH),-np.cos(TH)]; CY=lambda z: np.interp(z,[0,.2,.5,.8,.9,1.0,1.13],[.0,.025,.005,-.008,-.022,-.022,.0])
Z=np.arange(.02,1.20,.01)
def loft(pts,zs,win=.013):
  R=np.full((len(zs),128),np.nan)
  for i,z in enumerate(zs):
    q=pts[abs(pts[:,2]-z)<win][:,:2]-[0,CY(z)]
    if len(q)<8: continue
    h=(q@DIR.T).max(0); C=np.cos(TH[:,None]-TH[None]); C=np.where(C>.05,C,np.nan); R[i]=np.nanmin(np.maximum(h,.004)/C,axis=1)
  for t in range(128): k=np.isnan(R[:,t]); R[k,t]=np.interp(zs[k],zs[~k],R[~k,t])
  return R
def env(R,lo,hi,p=1.):                                  # 縦方向に凹みを張り渡す
  k=np.where((Z>=lo-1e-6)&(Z<=hi+1e-6))[0]; O=R.copy()
  for t in range(R.shape[1]):
    y=R[k,t]; st=[]
    for i in range(len(k)):
      while len(st)>1 and (y[st[-1]]-y[st[-2]])*(i-st[-2])<=(y[i]-y[st[-2]])*(st[-1]-st[-2]): st.pop()
      st.append(i)
    O[k,t]=y+(np.interp(np.arange(len(k)),st,y[st])-y)*p
  return O
wrap=lambda R,s: gf(R,s,axis=1,mode='wrap')
tor=BP[SK][:, :].reshape(-1,3); torso=dense(SK[(arms[SK]<.25).all(1)],BP)
Rt=loft(torso,Z); Rb=env(Rt,.80,1.06,.9); Rb=gf(wrap(Rb,1.5),1.2,axis=0)
Rk=env(Rt,.10,.88,.85)
# 裾: ひざ下でややすぼめ, 裾は足首より広い筒
hem=np.interp(Z,[0,.06,.30,.70],[1.,1.,.55,0.]); tube=1/np.sqrt((np.sin(TH)/.098)**2+(np.cos(TH)/.080)**2); Rk=np.maximum(Rk,tube[None]*hem[:,None]); Rk=gf(wrap(Rk,2.),2.5,axis=0)+.012
def at(R,z,th):
  zi=(np.asarray(z)-Z[0])/.01; ti=(np.asarray(th)+np.pi)/(2*np.pi)*128; zi,ti=np.broadcast_arrays(zi,ti); return map_coordinates(np.c_[R,R[:,:1]],[zi.ravel(),ti.ravel()%128],order=1,mode='nearest').reshape(zi.shape)
def pt(z,th,r): z,th,r=np.broadcast_arrays(z,th,r); return np.stack([np.sin(th)*r,-np.cos(th)*r+CY(z),z],-1)

parts=[]                                                # (名前, 材質, P, uv, I, J, W, 色, 裏地)
def grid(n,m,wrapu=False,flip=False):                    # n行 m列の面
  I=[]; mm=m if wrapu else m-1
  for i in range(n-1):
    for j in range(mm): a,b,c,d=i*m+j,i*m+(j+1)%m,(i+1)*m+j,(i+1)*m+(j+1)%m; I+=[[a,b,d],[a,d,c]]
  I=np.array(I); return I[:,::-1] if flip else I
bone=lambda *b: np.array([ID[x] for x in b])
def add(name,mat,P,uv,I,J=None,W=None,col=(1,1,1),lining=0.):
  P=np.asarray(P,float).reshape(-1,3); n=len(P); col=np.broadcast_to(np.asarray(col,float),(n,3)).copy()
  if J is None: J=np.zeros((n,4),int)+ID['J_Bip_C_Hips']; W=np.zeros((n,4)); W[:,0]=1
  parts.append(dict(name=name,mat=mat,P=P,uv=np.asarray(uv,float).reshape(-1,2),I=np.asarray(I),J=J,W=W,col=col,lining=np.zeros(n)+lining))
def outward(P,I,c):                                      # 面の向きを外へそろえる (cは内側の点の並び)
  T=P[I]; n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); f=(n*(T.mean(1)-c(T.mean(1)))).sum(1).sum(); return I if f>0 else I[:,::-1]
core=lambda q: np.c_[np.zeros(len(q)),CY(q[:,2]),q[:,2]]

# ---- 小袖の下半身。本人の左が上前(右前に着る)
zs=np.r_[np.linspace(.862,.12,32),.095,.078]; ths=np.linspace(-np.pi,np.pi,97)
def skirt_r(z,th,over=True):
  r=at(Rk,z,th); k=sm(.84,.30,z); r=r+k*(.0030*np.sin(th*5+1.)+.0022*np.sin(th*9+z*4.))*(1-.5*np.exp(-(th/.7)**2))
  if over: e=-.62+.25*sm(.8,.1,z); r=r+.0065*sm(e-.035,e+.02,th)*sm(1.9,1.0,th)       # 上前の重なり
  return r
ztop=zs[:,None]+0*ths; lift=.030*np.exp(-((ths+.42)/.30)**2)*(ths>-.60); ztop=ztop+lift[None]*sm(.35,.07,zs)[:,None]
P=pt(ztop,ths[None],skirt_r(ztop,ths[None])); arc=np.interp(ths,TH,np.cumsum(np.r_[0,np.linalg.norm(np.diff(pt(.5,TH,at(Rk,.5,TH)),axis=0),axis=1)])); arc-=np.interp(0,ths,arc)
uv=np.stack([np.broadcast_to(arc,ztop.shape)+(ths>-.60+.0)*.021,ztop],-1); I=outward(P.reshape(-1,3),grid(len(zs),97),core); add('skirt','kimono',P,uv,I)
# 裾の裏
Q=pt(np.stack([ztop[-1],ztop[-1]+.004,ztop[-1]+.10]),ths[None],np.minimum(skirt_r(np.stack([ztop[-1],ztop[-1]+.004,ztop[-1]+.10]),ths[None]),skirt_r(ztop[-1:],ths[None]))-np.array([0,.004,.010])[:,None]); add('hem','plain',Q,uv[:3],outward(Q.reshape(-1,3),grid(3,97),core)[:,::-1],col=(.62,.12,.10))
# 上前の端の厚み(縁)
e=np.where(ths>-.62)[0][0]

# 襟の中心線: 首の後ろ -> 肩 -> 胸の中央を越えて反対の帯際へ (本人の左から始まる側。右は左右反転)
from scipy.interpolate import CubicSpline
KL=np.array([[-.012,.050,1.139],[.030,.043,1.141],[.049,.018,1.141],[.0535,-.012,1.127],[.044,-.045,1.098],[.022,-.083,1.060],[-.004,-.104,1.020],[-.028,-.113,.975],[-.043,-.113,.935],[-.050,-.110,.905]])
_s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(KL,axis=0),axis=1))]; ET=np.linspace(0,_s[-1],46); EC=CubicSpline(_s,KL)(ET); ETn=np.gradient(EC,axis=0); ETn/=np.linalg.norm(ETn,axis=1,keepdims=True)
EN=np.c_[EC[:,0],(EC[:,1]-CY(EC[:,2]))*1.25,np.interp(EC[:,2],[1.05,1.12,1.14],[.12,.45,.30])*np.linalg.norm(EC[:,:2]-np.c_[0*ET,CY(EC[:,2])],axis=1)]; EN-=ETn*(EN*ETn).sum(1,keepdims=True); EN/=np.linalg.norm(EN,axis=1,keepdims=True)
EB=np.cross(EN,ETn); EB*=np.sign(EB[:,2].sum())           # 首側を +
# ---- 小袖の上半身: 胴の筒と肩の丸みを一つにまとめて面を張る
from skimage.measure import marching_cubes
h=.0065; gx,gy,gz=np.arange(-.21,.2101,h),np.arange(-.16,.1501,h),np.arange(.84,1.18,h); X=np.stack(np.meshgrid(gx,gy,gz,indexing='ij'),-1)
rho=np.hypot(X[...,0],X[...,1]-CY(X[...,2])); th=np.arctan2(X[...,0],-(X[...,1]-CY(X[...,2])))
nk=pos(M1,'J_Bip_C_Neck')
Rb2=Rb.copy(); top=sm(1.055,1.10,Z)[:,None]; slope=1/np.sqrt((np.sin(TH)/.047)**2+(np.cos(TH)/.044)**2); Rb2=Rb*(1-top)+slope*top
d=rho-(at(Rb2,X[...,2],th)+.010); d=np.maximum(d,X[...,2]-1.150)
def caps(X,a,b,ra,rb): ab=b-a; t=np.clip(((X-a)@ab)/(ab@ab),0,1); return np.linalg.norm(X-a-t[...,None]*ab,axis=-1)-(ra+(rb-ra)*t)
smin=lambda a,b,k: (lambda h: b*(1-h)+a*h-k*h*(1-h))(np.clip(.5+.5*(b-a)/k,0,1))
SEAM={}
for s,sg in (('L',1),('R',-1)):
  a,b=pos(M1,'J_Bip_%s_UpperArm'%s),pos(M1,'J_Bip_%s_LowerArm'%s); q=a+(b-a)*.42; n=(b-a)/np.linalg.norm(b-a); SEAM[s]=(q,n)
  c=caps(X,np.array([sg*.030,.006,1.099]),a+[0,.002,.0],.040,.047); d=smin(d,c,.030); c=np.maximum(caps(X,a+[0,.002,0],q+n*.03,.047,.048),(X-q)@n-.0); d=smin(d,c,.022)
P,F,N_,_=marching_cubes(d,0.,spacing=(h,)*3); P+= [gx[0],gy[0],gz[0]]
def lap(P,F,n,l=.5):
  import scipy.sparse as sp; E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); A=sp.coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(len(P),)*2).tocsr(); A.data[:]=1; D=np.asarray(A.sum(1))
  for i in range(n): P=P+(A@P/D-P)*(l if i%2==0 else -l*1.04)
  return P
P=lap(P,F,8)
# 襟ぐりを切り, 首の後ろは少し抜く。袖の輪の内側と底も切る
Vline=lambda x: np.interp(abs(x),[0,.022,.040,.052,.3],[1.034,1.070,1.108,1.128,1.130])
C=P[F].mean(1)
def inside(C,sg):                                        # 襟の線より首側か
  d,i=cKDTree(EC*[sg,1,1]).query(C); return ((C-EC[i]*[sg,1,1])*(EB[i]*[sg,1,1])).sum(1)>-.003
vneck=inside(C,1)&inside(C,-1)&(C[:,2]>1.0)&(abs(C[:,0])<.07); loop=np.where(C[:,0]>0,inside(C,1),inside(C,-1))&(C[:,2]>1.09)&(abs(C[:,0])<.07); cut=loop|vneck|(C[:,2]<.852)|(C[:,2]>1.16)
rc=np.hypot(C[:,0],C[:,1]-CY(C[:,2])); outside=rc>at(Rb2,C[:,2],np.arctan2(C[:,0],-(C[:,1]-CY(C[:,2]))))+.013
for s in 'LR': q,n=SEAM[s]; cut|=((C-q)@n>-.0055)&(np.linalg.norm(C-q,axis=1)<.075)&outside
F=F[~cut]
E_=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1); eu,ec=np.unique(E_,axis=0,return_counts=True); rim=np.unique(eu[ec==1])
for s in 'LR':                                          # 袖付けの切り口を平らにそろえる
  q,n=SEAM[s]; k=rim[np.linalg.norm(P[rim]-q,axis=1)<.066]; P[k]-=(((P[k]-q)@n+.006)*sm(.022,.010,abs((P[k]-q)@n+.006)))[:,None]*n
be=eu[ec==1]; P=np.array(P,float)
for _ in range(14):
  a=np.zeros_like(P); c=np.zeros(len(P)); [(np.add.at(a,be[:,i],P[be[:,1-i]]),np.add.at(c,be[:,i],1)) for i in (0,1)]; P[rim]+=(a[rim]/c[rim,None]-P[rim])*.5
use,inv=np.unique(F,return_inverse=True); P=P[use]; F=inv.reshape(-1,3)
F=outward(P,F,core)
sk=np.unique(SK[(arms[SK]<.3).all(1)]); tree=cKDTree(BP[sk])
def weights(P,k=12,power=2,sleeve=False):                             # 近い肌の重みを写してならす
  dd,ii=tree.query(P,k); w=1/(dd+.012)**power; w/=w.sum(1,keepdims=True); n=len(v.name); F=np.zeros((len(P),n))
  for q in range(k): 
    for c in range(4): np.add.at(F,(np.arange(len(P)),body['J'][sk[ii[:,q]],c]),w[:,q]*body['W'][sk[ii[:,q]],c])
  for i,nm in enumerate(v.name):                          # 胸や袖の補助骨は使わない
    if 'Bust' in nm: F[:,ID['J_Bip_C_UpperChest']]+=F[:,i]; F[:,i]=0
    if '_Sec_' in nm and 'Arm' in nm: F[:,v.par[i]]+=F[:,i]; F[:,i]=0
    if ('Head' in nm) : F[:,ID['J_Bip_C_Neck']]+=F[:,i]; F[:,i]=0
    if 'C_Neck' in nm: F[:,ID['J_Bip_C_UpperChest']]+=F[:,i]*.9; F[:,i]*=.1
  k=np.array([('Shoulder' in q or 'UpperArm' in q) for q in v.name]); u=ID['J_Bip_C_UpperChest']; k[u]=True; F[:,u]+=F[:,~k].sum(1); F[:,~k]=0   # 動くのは肩と上腕だけ。骨を絞って継ぎ目を防ぐ
  if sleeve is not False:                                             # 肩先だけ上腕へつける
    for s in 'LR':
      a,b=pos(M1,'J_Bip_%s_UpperArm'%s),pos(M1,'J_Bip_%s_LowerArm'%s); n=(b-a)/np.linalg.norm(b-a); t=(P-a)@n; e=np.linalg.norm(P-a-t[:,None]*n,axis=1); w=sm(-.030,.050,t)*sm(.074,.056,e)*sm(.030,.075,abs(P[:,0]))*sm(.125,.092,t)*sm(.955,1.0,P[:,2]); F*=(1-w)[:,None]; F[:,ID['J_Bip_%s_UpperArm'%s]]+=w
  if sleeve is not False:                                 # 布の上で重みをならし, 腕を上げても裂けて見えないように
    import scipy.sparse as sp; E=np.concatenate([sleeve[:,[0,1]],sleeve[:,[1,2]],sleeve[:,[2,0]]]); A=sp.coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(len(P),)*2).tocsr(); A.data[:]=1; D=np.asarray(A.sum(1))
    q=np.zeros(len(P)); 
    for s in 'LR': c,n=SEAM[s]; q=np.maximum(q,sm(.012,.004,abs((P-c)@n+.006))*sm(.075,.066,np.linalg.norm(P-c,axis=1)))
    F0=F.copy(); q=q[:,None]
    for _ in range(40): F=(F*.4+.6*(A@F/D))*(1-q)+F0*q
    d=np.minimum(cKDTree(EC).query(P)[0],cKDTree(EC*[-1,1,1]).query(P)[0]); k=sm(.020,.055,d)[:,None]; u=ID['J_Bip_C_UpperChest']; G_=F*k; G_[:,u]+=(F*(1-k)).sum(1); F=G_   # 襟のきわは動かさない
  J=np.argsort(-F,1)[:,:4]; W=np.take_along_axis(F,J,1); return J,W/W.sum(1,keepdims=True)
J,W=weights(P,24,sleeve=F)
uv=np.c_[P[:,0]+np.sign(P[:,0])*.6*(P[:,1]+.02),P[:,2]]; add('bodice','kimono',P,uv,F,J,W,col=(1,1,0)); BOD=(P.copy(),F.copy())

# ---- 襟: 面の上に帯を這わせる。黒い掛け衿と, 内に白の半衿
import trimesh_lite as tl
skU=np.unique(SK[(BP[SK][:,:,2]>.95).all(1)&(arms[SK].max(1)<.3)]); skT=cKDTree(BP[skU])
def on_bodice(z,th): return pt(z,th,at(Rb2,z,th)+.010)
def collar(sgn,lift,w0,w1,col,name,shift=0.,back=0.):   # sgn: 始まる肩(+1=本人の左)
  t,c,nrm,B=ET,EC,EN,EB; s=[ET[-1]]
  k=np.linspace(-1,1,7); wd=np.interp(t/s[-1],[0,.25,.5,1],[w0,w0,w1,w1]); Q=c[:,None]+B[:,None]*(k[None,:,None]*wd[:,None,None]*.5+shift)
  # 胸の面より内へ入らないよう押し出す
  dd,ii=cKDTree(BOD[0]).query(Q.reshape(-1,3),6); w=1/(dd+.004)**2; w/=w.sum(1,keepdims=True); vn=tl.vnormals(*BOD); sp=(BOD[0][ii]*w[...,None]).sum(1); sn=(vn[ii]*w[...,None]).sum(1); sn/=np.linalg.norm(sn,axis=1,keepdims=True); q=Q.reshape(-1,3); hgt=((q-sp)*sn).sum(1); lay=(lift+.0022*np.tile(1-k**4,len(t)))*(.15+.85*sm(.945,.985,q[:,2])); nape=sm(.012,.030,dd[:,0])*sm(-.045,-.010,q[:,1])
  q=q+sn*((lay-hgt)*(1-nape))[:,None]+np.repeat(nrm,7,0)*(nape*back)[:,None]
  for _ in range(3): dd,ii=cKDTree(BOD[0]).query(q,4); w=1/(dd+.003)**2; w/=w.sum(1,keepdims=True); hgt=((q[:,None]-BOD[0][ii])*vn[ii]).sum(2); hgt=(hgt*w).sum(1); q=q+(vn[ii]*w[...,None]).sum(1)*(np.maximum(0,lay-hgt)*sm(.022,.012,dd[:,0]))[:,None]
  sd,si=skT.query(q); under=((q-BP[skU][si])*body['N'][skU][si]).sum(1); q=q+body['N'][skU][si]*np.where(sd<.03,np.maximum(0,.0035+lift*.5-under),0)[:,None]; q=q.reshape(len(t),7,3); q[:]=gf(q,1.7,axis=0,mode='nearest'); q*= [sgn,1,1]
  I=grid(len(t),7); nn=np.cross(q[1,3]-q[0,3],q[0,4]-q[0,3]); I=outward(q.reshape(-1,3),I,core); J,W=weights(q.reshape(-1,3),24); add(name,'plain',q,np.zeros((q.size//3,2)),I,J,W,col=col)
WHITE=(.93,.90,.84); INK=(.050,.042,.060)
collar(-1,.0026,.026,.026,WHITE,'eri_in_r',shift=.013,back=-.0045); collar(-1,.0048,.036,.040,INK,'eri_r',back=.0002); collar(1,.0072,.026,.026,WHITE,'eri_in_l',shift=.013,back=-.0030); collar(1,.0096,.036,.040,INK,'eri_l',back=.0022)

# ---- 帯と, 後ろの結び
obz=np.linspace(.838,.984,9); Ro=np.maximum(at(Rb,np.linspace(.84,.98,15)[:,None],ths[None]).max(0),at(Rk,.85,ths)-.004)+.017; Ro=gf(Ro,2,mode='wrap'); prof=np.array([-.010,-.002,0,.001,.0015,.001,0,-.002,-.010])
P=pt(obz[:,None],ths[None],Ro[None]+prof[:,None]); a2=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[4],axis=0),axis=1))]; add('obi','obi',P,np.stack(np.broadcast_arrays((a2/a2[-1]*6)[None],((obz-.838)/.146)[:,None]),-1),outward(P.reshape(-1,3),grid(9,97),core))
ob_back=pt(.915,np.pi,at(np.tile(Ro[:-1:1][np.newaxis],(len(Z),1))[:, np.linspace(0,95,128).astype(int)],.915,np.pi-.001))[1]
def blob(c,rx,ry,rz,name,mat,col=(1,1,1),e1=.55,e2=.7,bend=None,uvs=(1,1),n=22,m=28,**k):
  a=np.linspace(-np.pi/2,np.pi/2,n)[:,None]; b=np.linspace(-np.pi,np.pi,m)[None]; f=lambda x,p: np.sign(x)*abs(x)**p
  Q=np.stack(np.broadcast_arrays(rx*f(np.cos(a),e1)*f(np.cos(b),e2),ry*f(np.cos(a),e1)*f(np.sin(b),e2),rz*f(np.sin(a),e1)),-1); uv=np.stack([Q[...,0]/rx*uvs[0],Q[...,2]/rz*uvs[1]],-1)
  if bend is not None: Q=bend(Q)
  Q=Q+c
  if mat=='obi': uv=np.stack([(Q[...,0]+Q[...,1]*.9)/.19,(Q[...,2]-.862)/.146],-1)
  I=outward(Q.reshape(-1,3),grid(n,m),lambda q: np.zeros_like(q)+np.asarray(c)+(0 if bend is None else bend(np.zeros((1,1,3)))[0,0])); add(name,mat,Q,uv,I,**k,col=col)
by=ob_back
for sg in (1,-1):                                        # 文庫の羽根
  def bend(q,sg=sg):
    x=q[...,0]+.072; o=np.empty_like(q); o[...,0]=sg*x*(1-1.2*x*.6); o[...,2]=q[...,2]*(1+2.6*np.clip(x,0,.2))-1.9*x**2+.012; o[...,1]=q[...,1]*(1+4*x)+.012+.9*x*(.11-x); return o
  blob([0,by+.018,.935],.074,.013,.046,'bow%d'%sg,'obi',bend=bend,uvs=(.5,.45),e1=.35,e2=.45)
  def tail(q,sg=sg): o=q.copy(); o[...,0]=sg*(.030+q[...,0]+(.0-q[...,2]+.06)*.10); o[...,1]=q[...,1]+.010+.03*(q[...,2]+.05); return o
  blob([0,by+.012,.845],.030,.005,.075,'tail%d'%sg,'obi',bend=tail,uvs=(.25,.6),e1=.2,e2=.35)
blob([0,by+.026,.940],.024,.022,.030,'knot','obi',uvs=(.15,.3),e1=.6,e2=.6)

# ---- 前掛け: 帯の下から膝まで
az=np.linspace(.850,.395,24)[:,None]; at_=np.linspace(-1,1,33)[None]; aw=np.interp(az,[.39,.60,.85],[1.02,1.02,1.10]); ath=at_*aw
def rr(z,th): return np.maximum(skirt_r(z,th),np.where(z>.835,np.interp(th,ths,Ro)*0,0))
ar=rr(az,ath)+.0085+.0035*sm(.75,.40,az)*(1+np.sin(ath*6.5+.6))+.010*sm(.86,.83,az)*0; P=pt(az+.004*np.cos(ath*3)*sm(.5,.4,az),ath,ar)
add('apron','apron',P,np.stack(np.broadcast_arrays(at_*.5+.5,(.850-az)/.455),-1),outward(P.reshape(-1,3),grid(24,33),core))
sz=np.linspace(.826,.856,5); P=pt(sz[:,None],ths[None],np.maximum(Ro-.010,at(Rk,.84,ths)+.012)[None]+.0065+np.array([-.004,.001,.002,.001,-.004])[:,None]); add('string','plain',P,np.zeros((P.size//3,2)),outward(P.reshape(-1,3),grid(5,97),core),col=(.075,.095,.20))
obi_r=np.maximum(Ro+.004,0)

# ---- 足袋と草履
FT=np.unique(np.concatenate([body['I'][1].ravel(),body['I'][0][(BP[body['I'][0]][:,:,2]<.17).all(1)].ravel()])); feet=BP[FT]
for s,sg in (('L',1),('R',-1)):
  f=dense(np.concatenate([t for t in body['I'][:2]])[(BP[np.concatenate(body['I'][:2])][:,:,2]<.34).all(1)],BP,9); f=f[f[:,0]*sg>0]; bones=bone('J_Bip_%s_Foot'%s)
  J=np.zeros((1,4),int)+ID['J_Bip_%s_Foot'%s]; W=np.array([[1.,0,0,0]])
  # かかとからつま先へ, 甲の断面を並べる
  ys=np.linspace(f[f[:,2]<.09][:,1].max()+.003,f[:,1].min()-.004,30); ph=np.linspace(-np.pi,np.pi,29); Q=[]
  low=f[f[:,2]<.118]; bx=np.interp
  for i,y in enumerate(ys):
    yy=np.clip(y,ys[-1]+.012,ys[0]-.008); q=low[abs(low[:,1]-yy)<.007]; x0,x1,z0,z1=q[:,0].min(),q[:,0].max(),q[:,2].min(),q[:,2].max(); en=np.sqrt(max(0,1-max(0,(yy-y)/.012)**2))if y<yy else np.sqrt(max(0,1-max(0,(y-yy)/.0085)**2)); en=max(en,.004); cx,cz=(x0+x1)/2,(z0+z1)/2
    rx,rz=(x1-x0)/2+.0025,(z1-z0)/2+.0022; Q.append(np.c_[cx+rx*en*np.sign(np.sin(ph))*abs(np.sin(ph))**.85,y+0*ph,cz+rz*(.6+.4*en)*en**.3*np.sign(np.cos(ph))*abs(np.cos(ph))**.85])
  Q=np.array(Q); Q=gf(Q,1.0,axis=0,mode='nearest'); col=np.zeros((*Q.shape[:2],3))+WHITE
  # 指の股
  mid=(Q[:,:,0].min(1)+Q[:,:,0].max(1))/2-sg*.006; k=np.exp(-((Q[:,:,0]-mid[:,None])/.0022)**2)*sm(ys[-1]+.034,ys[-1]+.022,Q[:,:,1])*(Q[:,:,2]>Q[:,:,2].mean(1,keepdims=True)-.004); Q[:,:,2]-=.005*k; col*=(1-.55*k)[...,None]
  n=Q.shape[0]*29; cc=Q.mean(1); I=outward(Q.reshape(-1,3),grid(30,29),lambda q: np.c_[np.zeros(len(q))+cc[:,0].mean(),q[:,1],np.interp(-q[:,1],-cc[:,1],cc[:,2])]); add('tabi'+s,'plain',Q,np.zeros((n,2)),I,np.tile(J,(n,1)),np.tile(W,(n,1)),col=col.reshape(-1,3))
  # 足首の筒
  zz=np.linspace(.085,.20,9); Q=[]
  for z in zz:
    q=f[abs(f[:,2]-z)<.02]; q=q[q[:,1]>-.030]; c=(q.min(0)+q.max(0))/2; r=(q.max(0)-q.min(0))/2+.003; Q.append(np.c_[c[0]+r[0]*np.sin(ph),c[1]-r[1]*np.cos(ph),z+0*ph])
  Q=gf(np.array(Q),1.,axis=0,mode='nearest'); n=Q.size//3; add('ankle'+s,'plain',Q,np.zeros((n,2)),outward(Q.reshape(-1,3),grid(9,29),lambda q: np.c_[np.zeros(len(q))+Q[:,:,0].mean(),np.zeros(len(q))+Q[:,:,1].mean(),q[:,2]]),np.tile(J,(n,1)),np.tile(W,(n,1)),col=WHITE)
  # 草履: かかとの高い台と鼻緒
  cx=(low[:,0].min()+low[:,0].max())/2; y0,y1=low[:,1].max()+.010,low[:,1].min()-.012; t=np.linspace(0,1,34); yl=y0+(y1-y0)*(1-np.cos(np.pi*t))/2; u=(yl-y0)/(y1-y0); hw=(.0335+.0035*np.sin(u*3.1-.9))*np.sqrt(np.clip(1-abs(2*u-1)**3.2,0,1)); sole=lambda y: np.interp(-y,[-.063,-.02,.045,.085,.11],[.0565,.049,.031,.0285,.0290])-.0025
  sec=np.array([[0,0],[.6,0],[.93,0],[1.,-.25],[1.,-.8],[.95,-1],[.5,-1],[0,-1]]); sec=np.r_[sec,sec[-2:0:-1]*[-1,1]]; Q=np.array([[[cx+a*w,y,(sole(y)+b*(sole(y)-.003))] for a,b in np.r_[sec,sec[:1]]] for y,w in zip(yl,hw)]); m=Q.shape[1]; n=Q.size//3
  col=np.where((np.arange(m)<=2)|(np.arange(m)>=m-3),1.,0.)[None,:,None]*np.array([.50,.36,.17])+np.where((np.arange(m)<=2)|(np.arange(m)>=m-3),0,1)[None,:,None]*np.array([.13,.028,.026]); col=np.broadcast_to(col,Q.shape).reshape(-1,3); add('zori'+s,'plain',Q,np.zeros((n,2)),outward(Q.reshape(-1,3),grid(34,m),lambda q: np.c_[np.zeros(len(q))+cx,q[:,1],np.zeros(len(q))+.02]),np.tile(J,(n,1)),np.tile(W,(n,1)),col=col)
  tb=[p for p in parts if p['name']=='tabi'+s][0]['P'].reshape(30,29,3); tr=cKDTree(tb.reshape(-1,3)); m0=[cx-sg*.006,y1+.040]
  for e in (-1,1):                                       # 鼻緒: 股から甲の脇へ
    A=np.array([m0[0],m0[1],0]); B=np.array([cx+e*.036,.000,0]); L=[]
    for q in np.linspace(0,1,16):
      p=A+(B-A)*q+np.array([e*.007*np.sin(np.pi*q),0,0]); r=np.argmin(abs(ys-p[1])); ring=tb[r]; up=ring[ring[:,2]>ring[:,2].mean()-.002]; o=np.argsort(up[:,0]); z=np.interp(p[0],up[o,0],up[o,2],left=sole(p[1]),right=sole(p[1])); L.append([p[0],p[1],max(z,sole(p[1]))+.0035])
    L=gf(np.array(L),1.0,axis=0,mode='nearest'); a=np.linspace(0,2*np.pi,9); T=np.gradient(L,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True); S=np.cross(T,[0,0,1]); S/=np.linalg.norm(S,axis=1,keepdims=True); U=np.cross(S,T); Q=L[:,None]+S[:,None]*np.cos(a)[None,:,None]*.0052+U[:,None]*np.sin(a)[None,:,None]*.0036; n=Q.size//3; LL=L; add('hanao'+s+str(e),'plain',Q,np.zeros((n,2)),outward(Q.reshape(-1,3),grid(16,9),lambda q: LL[cKDTree(LL).query(q)[1]]),np.tile(J,(n,1)),np.tile(W,(n,1)),col=(.62,.055,.05))

# ---- 髪飾り: 布の花(つまみ細工)と下がり, 後ろの小さなまとめ髪
HD=bone('J_Bip_C_Head')[0]; one=lambda n,b=HD: (np.zeros((n,4),int)+b,np.tile([1.,0,0,0],(n,1)))
Hm=M1[ID['J_Bip_C_Head']]@np.linalg.inv(M0[ID['J_Bip_C_Head']]); hp=lambda p: (Hm[:3,:3]@np.asarray(p,float).T).T+Hm[:3,3]
keep=[k for k in range(len(hair['I'])) if not 50<=k<=71]; HI=np.concatenate([hair['I'][k] for k in keep]); hs=cKDTree(dense(HI,hair['P'],3))
def flower(dirn,size,cols,name):
  o=hp([0,.035,1.285]); dirn=np.asarray(dirn,float)/np.linalg.norm(dirn); S=dense(HI,hair['P'],3); q=S-o; k=(q@dirn)/np.linalg.norm(q,axis=1)>.985; r=np.percentile((q@dirn)[k],96); c=o+dirn*(r+.004); X=np.cross([0,0,1],dirn); X/=np.linalg.norm(X); Y=np.cross(dirn,X)
  for ring,(nn,rad,col) in enumerate(cols):
    for i in range(nn):
      a=2*np.pi*(i+.5*ring)/nn; u=X*np.cos(a)+Y*np.sin(a); w=np.cross(dirn,u); s=np.linspace(0,1,8)[:,None]; t=np.linspace(-1,1,7)[None]; wd=np.sin(np.pi*np.clip(s,0,1)**.75)**.7*rad*.46; L=s*rad
      Q=c+u*(L[...,None])+w*(t*wd)[...,None]+dirn*((.0035+.0045*ring+.010*(1-(t*1.0)**2)*np.sin(np.pi*np.clip(s*.9+.05,0,1))*rad/.022-.004*s)[...,None]); n=56; cl=np.asarray(col)*(.62+.38*s*np.ones_like(t))[...,None]; I=grid(8,7); I=I if (np.cross(Q[1,3]-Q[0,3],Q[4,4]-Q[4,3])@dirn>0)==(np.cross((Q.reshape(-1,3)[I[20,1]]-Q.reshape(-1,3)[I[20,0]]),(Q.reshape(-1,3)[I[20,2]]-Q.reshape(-1,3)[I[20,0]]))@dirn>0) else I[:,::-1]
      T=Q.reshape(-1,3)[I]; nn_=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]).sum(0); I=I if nn_@dirn>0 else I[:,::-1]; add(name,'plain',Q,np.zeros((n,2)),I,*one(n),col=cl.reshape(-1,3))
  blob(c+dirn*.012,.0045,.0045,.0045,name,'plain',col=(.85,.55,.12),e1=1,e2=1,n=8,m=10,**dict(zip('JW',one(80)))); return c,X,Y
RED=(.68,.055,.060); PINK=(.90,.42,.38); c,X_,Y_=flower([.80,-.42,.50],.024,[(6,.026,RED),(6,.017,(.93,.88,.80))],'hana'); flower([.86,-.18,.40],.016,[(5,.017,PINK)],'hana')
for i in range(3):                                       # 下がり
  p=c+np.array([.004,-.004+.008*i,-.012]); L=6-i%2
  for j in range(L): blob(p+[.0015*j,0,-.0085*j-.004],.0042,.0030,.0050,'sagari','plain',col=[RED,(.93,.88,.80)][(j+i)%2],e1=.9,e2=.9,n=7,m=8,**dict(zip('JW',one(56))))
o=hp([0,.128,1.352]); m=30; n=24; a=np.linspace(.0,np.pi,n)[:,None]; b=np.linspace(-np.pi,np.pi,m)[None]; ax_=np.array([0,.80,.60]); r=.043*(1+.035*np.sin(b*5+a*5)*np.sin(a)); u1=np.array([1.,0,0]); u2=np.cross(ax_,u1); Q=o+(np.sin(a)*np.cos(b)*r)[...,None]*u1+(np.sin(a)*np.sin(b)*r)[...,None]*u2+(np.cos(a)*r*.80*np.ones_like(b))[...,None]*ax_; add('bun','hair',Q,np.stack(np.broadcast_arrays(b/np.pi*1.5+a*.35,.15+.55*a/np.pi),-1),outward(Q.reshape(-1,3),grid(n,m),lambda q: np.zeros_like(q)+o),*one(n*m))
a=np.linspace(0,2*np.pi,30)[:,None]; b=np.linspace(0,2*np.pi,9)[None]; rc=.036+.0060*np.cos(b); cc=o-ax_*.022; Q=cc+(rc*np.cos(a))[...,None]*u1+(rc*np.sin(a))[...,None]*u2+(.0075*np.sin(b)*np.ones_like(a))[...,None]*ax_; ring=(cc,ax_); add('tegara','plain',Q,np.zeros((270,2)),outward(Q.reshape(-1,3),grid(30,9),lambda q: cc+(lambda d: d/np.linalg.norm(d,axis=1,keepdims=True)*.036)((q-cc)-((q-cc)@ax_)[:,None]*ax_)),*one(270),col=RED)

# ---- 体は, 見える首もと・前腕・手だけを残す
T=SK; cz=BP[T].mean(1); fore=side_w(body,['LowerArm','Hand','Index','Middle','Ring','Little','Thumb'])
neck=(cz[:,2]>1.045)&(abs(cz[:,0])<np.where(cz[:,2]>1.10,.052,.058))&(arms[T].max(1)<.2); hand=(fore[T].min(1)>.5)
skinI=T[neck|hand]
# 当たり判定に使う外形(帯・前掛けを含む)
Rc=np.maximum(np.where((Z>1.0)[:,None],Rb2+.012,0),skirt_r(np.clip(Z,.078,.862)[:,None],TH[None])*(Z<.87)[:,None]); Rc=np.maximum(Rc,np.where((abs(TH)<1.1)[None]&(Z>.39)[:,None]&(Z<.86)[:,None],at(Rk,Z[:,None],TH[None])+.022,0)); Rc=np.maximum(Rc,np.where((Z>.825)&(Z<.99),1,0)[:,None]*(np.interp(TH,ths,Ro)+.004)); Rc=np.maximum(Rc,Rb+.010)
if __name__=='__main__':
  for p in parts: print(p['name'],p['mat'],len(p['P']),len(p['I']),p['P'].min(0).round(3),p['P'].max(0).round(3))
