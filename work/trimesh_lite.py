import numpy as np
def vnormals(P,F):
  T=P[F]; n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); N=np.zeros_like(P); [np.add.at(N,F[:,i],n) for i in range(3)]; return N/(np.linalg.norm(N,axis=1,keepdims=True)+1e-12)
def weld(P,tol=1e-5):                                    # 継ぎ目の法線をそろえるための同じ場所の番号
  _,i=np.unique(np.round(P/tol).astype(np.int64),axis=0,return_inverse=True); return i.ravel()
