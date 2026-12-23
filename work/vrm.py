# VRM(glTF)の読み書きと骨の計算。座標は作業用に z上・正面 -y (x は本人の左が +) へ回して扱う
import json,struct,numpy as np
CT={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}; NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
Q=np.array([[-1,0,0],[0,0,1],[0,1,0]],float)            # gltf -> 作業座標 (回転のみ)
def toT(p): return np.asarray(p,float)@Q.T
def toG(p): return np.asarray(p,float)@Q
class Vrm:
  def __init__(s,f):
    b=open(f,'rb').read(); n=struct.unpack('<I',b[12:16])[0]; s.j=json.loads(b[20:20+n]); s.bin=b[28+n:]
    N=s.j['nodes']; s.name=[n['name'] for n in N]; s.par=[-1]*len(N)
    for i,n in enumerate(N):
      for c in n.get('children',[]): s.par[c]=i
    s.off=np.array([toT(n.get('translation',[0,0,0])) for n in N]); s.id={n:i for i,n in enumerate(s.name)}
    s.order=[]; st=[i for i,p in enumerate(s.par) if p<0]
    while st: i=st.pop(); s.order.append(i); st+=N[i].get('children',[])
  def view(s,i): v=s.j['bufferViews'][i]; return s.bin[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']]
  def acc(s,i):
    a=s.j['accessors'][i]; v=s.j['bufferViews'][a['bufferView']]; t=CT[a['componentType']]; c=NC[a['type']]; o=v.get('byteOffset',0)+a.get('byteOffset',0); st=v.get('byteStride') or t().nbytes*c
    r=np.frombuffer(s.bin,np.uint8,count=st*(a['count']-1)+t().nbytes*c,offset=o); r=np.lib.stride_tricks.as_strided(r,(a['count'],t().nbytes*c),(st,1)).copy(); return r.view(t).reshape(a['count'],c)
  def fk(s,rot):                                         # rot: {骨名:3x3(親から見た回転)} -> 全体行列
    M=np.zeros((len(s.par),4,4))
    for i in s.order:
      L=np.eye(4); L[:3,3]=s.off[i]; L[:3,:3]=rot.get(s.name[i],np.eye(3)); M[i]=L if s.par[i]<0 else M[s.par[i]]@L
    return M
def skin(P,J,W,M,B):                                     # B: 逆バインド
  A=(M@B)[J]; A=(A*W[...,None,None]).sum(1); return np.einsum('nij,nj->ni',A[:,:3,:3],P)+A[:,:3,3], A[:,:3,:3]
def axis(a,t):
  a=np.asarray(a,float); a=a/np.linalg.norm(a); K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K
def frame(d,u):                                          # d方向と, それに近いuから直交行列
  d=np.asarray(d,float); d=d/np.linalg.norm(d); u=np.asarray(u,float); u=u-d*(u@d); u=u/np.linalg.norm(u); return np.stack([d,u,np.cross(d,u)],1)
def quat(R):
  from scipy.spatial.transform import Rotation; return Rotation.from_matrix(R).as_quat()
