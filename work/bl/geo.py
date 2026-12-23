"""形づくりの道具: 頂点列へためて, 最後にBlenderのメッシュにする。単位はm, zが上, 正面は-y"""
import numpy as np
from math import *
def n2(x,y,s=0):
    """なめらかな2次元の雑音 0..1"""
    x=np.asarray(x,float);y=np.asarray(y,float);i=np.floor(x).astype(np.int64);j=np.floor(y).astype(np.int64);f=x-i;g=y-j;u=f*f*(3-2*f);v=g*g*(3-2*g)
    def h(a,b):
        k=(a*374761393+b*668265263+s*1274126177)&0xffffffff;k=((k^(k>>13))*1274126177)&0xffffffff;return ((k^(k>>16))&0xffffffff)/4294967296.
    return (h(i,j)*(1-u)+h(i+1,j)*u)*(1-v)+(h(i,j+1)*(1-u)+h(i+1,j+1)*u)*v
fb=lambda x,y,s=0:n2(x,y,s)*.53+n2(np.multiply(x,2.03)+7,np.multiply(y,2.03),s)*.27+n2(np.multiply(x,4.1)+3,np.multiply(y,4.1),s)*.13+n2(np.multiply(x,8.3),np.multiply(y,8.3)+5,s)*.07
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
class Mesh:
    """材質ごとの面の集まり。頂点は面ごとに独立(法線とUVを持つ)"""
    def __init__(s): s.P=[];s.N=[];s.U=[];s.C=[];s.F=[];s.k=0
    def add(s,P,N,U,F,C=(1,1,1)):
        P=np.asarray(P,np.float32).reshape(-1,3);n=len(P);C=np.broadcast_to(np.asarray(C,np.float32),(n,3));s.P.append(P);s.N.append(np.asarray(N,np.float32).reshape(-1,3));s.U.append(np.asarray(U,np.float32).reshape(-1,2));s.C.append(C);s.F.append(np.asarray(F,np.int64).reshape(-1,3)+s.k);s.k+=n
    def arrays(s): return [np.concatenate(a) for a in (s.P,s.N,s.U,s.C,s.F)]
def grid(P,U,wrap=False,flip=False):
    """格子の点から面と法線を作る。P: (m,n,3)"""
    m,n=P.shape[:2]; a=np.gradient(P,axis=1) if n>2 else np.repeat(np.diff(P,axis=1),2,1)
    if wrap: a[:,0]=a[:,-1]=P[:,1]-P[:,-2]
    b=np.gradient(P,axis=0) if m>2 else np.repeat(np.diff(P,axis=0),2,0); N=nrm(np.cross(a,b)); i=np.arange(m*n).reshape(m,n);q=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[:-1,:-1],i[1:,1:],i[1:,:-1]],-1).reshape(-1,3)
    if flip: N=-N;q=q[:,::-1]
    return P,N,U,q
class Kit:
    def __init__(s,seed=1): s.M={};s.r=np.random.default_rng(seed)
    def m(s,name): return s.M.setdefault(name,Mesh())
    def beam(s,mat,a,b,w,h,c=.008,up=(0,0,1),col=1.,uv=1.2,wob=.0,seg=1):
        """角材: a→bへ, 断面w×h, 角を落とす"""
        a=np.array(a,float);b=np.array(b,float);L=np.linalg.norm(b-a);t=(b-a)/L;up=np.array(up,float)
        if abs(t@up)>.95: up=np.array([0,1.,0])
        x=np.cross(t,up);x/=np.linalg.norm(x);y=np.cross(x,t);c=min(c,w*.3,h*.3);W,H=w/2,h/2
        S=[(-W+c,-H),(W-c,-H),(W,-H+c),(W,H-c),(W-c,H),(-W+c,H),(-W,H-c),(-W,-H+c)];o=s.r.random(2)*7;K=np.ones(3)*col*(.88+.24*s.r.random());M=s.m(mat);seg=max(seg,1);T=np.linspace(0,1,seg+1);wx=wob*(n2(T*L*1.3+o[0]*9,o[1]*5)-.5)*2;wy=wob*(n2(T*L*1.3+o[1]*9,o[0]*5)-.5)*2;d=0
        for i in range(8):
            p,q=S[i],S[(i+1)%8];l=hypot(q[0]-p[0],q[1]-p[1]);nn=(x*(q[1]-p[1])-y*(q[0]-p[0]))/l;A=[];U=[]
            for k,tt in enumerate(T):
                base=a+t*L*tt+x*wx[k]+y*wy[k];A+=[base+x*p[0]+y*p[1],base+x*q[0]+y*q[1]];U+=[((d+o[0])*uv,(tt*L+o[1])*uv*.5),((d+l+o[0])*uv,(tt*L+o[1])*uv*.5)]
            F=[];[F.extend([(2*k,2*k+1,2*k+3),(2*k,2*k+3,2*k+2)]) for k in range(seg)];M.add(A,[nn]*len(A),U,F,K);d+=l
        for e,z,kk in ((a,-t,0),(b,t,seg)):
            A=[e+x*(p[0]+wx[kk])+y*(p[1]+wy[kk]) for p in S];U=[(p[0]*uv+o[0],p[1]*uv*.2+o[1]) for p in S];F=[(0,i,i+1) if kk else (0,i+1,i) for i in range(1,7)];M.add(A,[z]*8,U,F,K*.8)
    def box(s,mat,c,size,col=1.,uv=1.,ch=.006):
        """x方向に長い箱"""
        c=np.array(c,float);s.beam(mat,c-[size[0]/2,0,0],c+[size[0]/2,0,0],size[1],size[2],ch,col=col,uv=uv)
    def tube(s,mat,pts,r,n=12,col=1.,uv=(1,1),cap=True,bump=0,seed=0):
        P=np.array(pts,float);m=len(P);T=nrm(np.gradient(P,axis=0));R=np.broadcast_to(np.asarray(r,float),(m,));ref=np.array([0,0,1.]) if abs(T[0][2])<.8 else np.array([1.,0,0]);u=nrm(np.cross(T[0],ref));X=[]
        for i in range(m): u=u-T[i]*(u@T[i]);u/=np.linalg.norm(u);X.append((u,np.cross(T[i],u)))
        a=np.linspace(0,2*pi,n+1);d=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]);o=s.r.random(2)*5;G=np.zeros((m,n+1,3));U=np.zeros((m,n+1,2))
        for i in range(m):
            k=1+(bump*(fb(np.cos(a)*2.2+9+seed,np.sin(a)*2.2+d[i]*3)-.5)*2 if bump else 0);G[i]=P[i]+(np.outer(np.cos(a)*k,X[i][0])+np.outer(np.sin(a)*k,X[i][1]))*R[i];U[i,:,0]=a/(2*pi)*uv[0]+o[0];U[i,:,1]=d[i]*uv[1]+o[1]
        s.m(mat).add(*grid(G,U,True),np.ones(3)*col)
        if cap:
            for i,z in ((0,-T[0]),(m-1,T[-1])): A=np.concatenate([[P[i]],G[i]]);F=[(0,k+1,k+2) if i else (0,k+2,k+1) for k in range(n)];s.m(mat).add(A,[z]*len(A),(A[:,:2]*2+A[:,2:3]),F,np.ones(3)*col*.85)
    def lathe(s,mat,c,prof,n=32,col=1.,uv=(2,1),sx=1,sy=1,wob=None,tilt=None):
        q=np.array(prof,float);a=np.linspace(0,2*pi,n+1);k=1 if wob is None else wob(a);G=np.stack([np.outer(q[:,0],np.cos(a)*k)*sx,np.outer(q[:,0],np.sin(a)*k)*sy,np.repeat(q[:,1:2],n+1,1)],-1)
        if tilt is not None: G=G@np.asarray(tilt).T
        d=np.concatenate([[0],np.cumsum(np.hypot(*np.diff(q,axis=0).T))]);U=np.stack(np.broadcast_arrays(a[None]/(2*pi)*uv[0],d[:,None]*uv[1]),-1);s.m(mat).add(*grid(G+np.array(c),U,True),np.ones(3)*col)
    def quad(s,mat,p,uv=((0,0),(1,0),(1,1),(0,1)),col=1.,n=None):
        p=np.array(p,float);n=nrm(np.cross(p[1]-p[0],p[3]-p[0])) if n is None else n;s.m(mat).add(p,[n]*4,uv,[(0,1,2),(0,2,3)],np.ones(3)*col)
    def sheet(s,mat,f,nu,nv,uv=(1,1),col=1.,flip=False,color=None):
        """f(u,v)→点 の曲面"""
        u,v=np.meshgrid(np.linspace(0,1,nu+1),np.linspace(0,1,nv+1));G=np.stack(f(u,v),-1);a=grid(G,np.stack([u*uv[0],v*uv[1]],-1),flip=flip);s.m(mat).add(*a,(np.ones(3)*col if color is None else color(u,v).reshape(-1,3)))
