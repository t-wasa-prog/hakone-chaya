# 袖: 平らな袋(実際の袖と同じ裁ち方)を腕に通し, 布の計算で垂らす。右袖は手を振る間の動きもこま送りで残す
import numpy as np
from kimono import *
from scipy.spatial.transform import Rotation, Slerp
from scipy.interpolate import RectBivariateSpline
NU,NV=15,30; W_,H_=.262,.285; OPEN,ATT=.105,.142; SUB=26; DT=1/FPS/SUB
hv=np.minimum(np.arange(NV),NV-np.arange(NV))*(2*H_/NV); back=np.arange(NV)>NV//2
idx=np.arange(NU*NV).reshape(NU,NV); mir=(NV-np.arange(NV))%NV
def cons():
  L=[]
  def put(a,b,r,k):
    L.append((a.ravel(),b.ravel(),np.broadcast_to(r,a.shape).ravel().astype(float),k))
  du=W_/(NU-1); dv=2*H_/NV
  for o in (0,1): put(idx[o:-1:2],idx[o+1::2],du,0.)
  for o in (0,1): put(idx[:,o::2],np.roll(idx,-1,1)[:,o::2],dv,0.)
  dg=np.hypot(du,dv)
  for o in (0,1):
    put(idx[o:-1:2],np.roll(idx,-1,1)[o+1::2],dg,2e-6); put(idx[o+1::2],np.roll(idx,-1,1)[o:-1:2],dg,2e-6)
  for o in (0,1,2,3): put(idx[o:-2:4],idx[o+2::4],2*du,6e-5)
  bl=np.abs(hv-H_)<dv*1.01
  for o in (0,1,2,3): 
    j=np.array([q for q in range(o,NV,4) if not (abs(hv[(q+1)%NV]-H_)<1e-6 or hv[(q+1)%NV]<1e-6)]); 
    if len(j): put(idx[:,j],idx[:,(j+2)%NV],2*dv,6e-5)
  s=np.array([j for j in range(1,NV//2)]); 
  c=s[hv[s]>OPEN]; put(idx[-1,c],idx[-1,mir[c]],.003,0.); c=s[hv[s]>ATT+.01]; put(idx[0,c],idx[0,mir[c]],.004,0.)
  return L
CONS=cons()
def arms_at(R,side):
  M=v.fk(R); S='J_Bip_%s_'%side; a,b,w,t=[M[ID[S+n]][:3,3] for n in ('UpperArm','LowerArm','Hand','Middle3_end')]; return a,b,w,t,M[ID[S+'UpperArm']][:3,:3]
def blendR(A,B,t):
  O={}
  for k in B: O[k]=Slerp([0,1],Rotation.from_matrix(np.stack([A.get(k,np.eye(3)),B[k]])))([t])[0].as_matrix()
  return O
def ring(R,side):
  a,b,w,t,G=arms_at(R,side); n=(b-a)/np.linalg.norm(b-a); q=a+(b-a)*.40; up=G@[0,0,1.]; fr=G@[0,-1.,0]; r=.0415; an=np.pi*np.minimum(hv,ATT)/ATT*np.where(back,-1,1); return q+(up*np.cos(an)[:,None]+fr*np.sin(an)[:,None])*r-n*.020
PIN=hv<=ATT+1e-6
def collide(X,C,side):
  y=X[:,1]-CY(X[:,2]); rho=np.hypot(X[:,0],y); R=at(Rc,X[:,2],np.arctan2(X[:,0],-y))+.0045; k=(rho<R)&(X[:,2]<1.02)
  f=(R[k]/rho[k]); X[k,0]*=f; X[k,1]=CY(X[k,2])+y[k]*f
  a,b,w,t=C
  for p,q,ra,rb in ((a,b,.036,.034),(b,w,.034,.027),(w,w+(t-w)*.8,.027,.024)):
    d=q-p; s=np.clip(((X-p)@d)/(d@d),0,1); c=p+s[:,None]*d; e=X-c; l=np.linalg.norm(e,axis=1); r=ra+(rb-ra)*s; k=l<r; X[k]+=e[k]*((r[k]-l[k])/(l[k]+1e-9))[:,None]
  return X
def run(side,seq):                                       # seq: 姿勢の列(1こまごと) -> 位置の列
  sg=1 if side=='L' else -1; a,b,w,t,G=arms_at(seq[0],side); X=np.zeros((NU,NV,3)); u=np.linspace(0,W_,NU)
  st=ring(seq[0],side); X[...,0]=st[:,0].mean()+sg*u[:,None]; X[...,1]=.004+np.where(back,1,-1)*.030*np.sin(np.pi*np.clip(hv/H_,0,1))**.5; X[...,2]=st[:,2].max()-hv; X[0,PIN]=st[PIN]; X=X.reshape(-1,3); V=np.zeros_like(X); im=np.ones(len(X)); im[idx[0,PIN]]=0; out=[]
  for f in range(1,len(seq)):
    A0,A1=arms_at(seq[f-1],side)[:4],arms_at(seq[f],side)[:4]; r0,r1=ring(seq[f-1],side),ring(seq[f],side)
    for s in range(SUB):
      k=(s+1)/SUB; V[:,2]-=9.8*DT; V*=np.exp(-DT*5.0); sp=np.linalg.norm(V,axis=1); V*=np.minimum(1,2.5/(sp+1e-9))[:,None]; P=X+V*DT; P[idx[0,PIN]]=(r0+(r1-r0)*k)[PIN]
      for it in range(2):
        for i,j,r,c in CONS:
          d=P[i]-P[j]; l=np.linalg.norm(d,axis=1)+1e-9; wi,wj=im[i],im[j]; q=((l-r)/(l*(wi+wj+c/DT**2+1e-12)))[:,None]*d; P[i]-=q*wi[:,None]; P[j]+=q*wj[:,None]
        P=collide(P,[p+(q-p)*k for p,q in zip(A0,A1)],side)
        P[idx[0,PIN]]=(r0+(r1-r0)*k)[PIN]
      V=(P-X)/DT; X=P
    out.append(X.reshape(NU,NV,3).copy())
  return np.array(out)
def fine(G,a=2,b=2):                                     # 目を細かくしてなめらかに
  Q=np.concatenate([G[:,-4:],G,G[:,:5]],1); u=np.arange(NU); w=np.arange(-4,NV+5); uu=np.linspace(0,NU-1,(NU-1)*a+1); ww=np.arange(NV*b)/b
  Q=gf(Q,.45,axis=1); return np.stack([RectBivariateSpline(u,w,Q[...,c],s=0)(uu,ww) for c in range(3)],-1)
if __name__=='__main__':
  T0=pose(); start=[blendR({},T0,float(sm(0,1.5,i/FPS))) for i in range(int(1.5*FPS)+1)]+[T0]*int(1.6*FPS); n0=len(start)
  L=run('L',start)[-1]; n=int(round(DUR*FPS))+1; seq=[pose(*clip(i/FPS)) for i in range(n)]; A=run('R',start+seq+[T0]*8)[n0-1:]
  rest=A[0].copy(); m=len(A); A=np.array([a+(rest-a)*float(sm(m-16,m-1,i)) for i,a in enumerate(A)]); print('frames',m,'rest error',np.linalg.norm(A[-1]-rest,axis=-1).max(),'move/frame',np.linalg.norm(np.diff(A,axis=0),axis=-1).max())
  A=gf(A,.7,axis=0,mode='nearest'); A[0]=A[-1]=rest
  np.savez(HERE+'/out/sleeve.npz',L=fine(L),R=np.array([fine(a) for a in A]))
