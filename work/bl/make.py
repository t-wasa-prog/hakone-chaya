"""python3 bl/make.py [束...] : 形を計算して bake/束.npz に置く"""
import sys,numpy as np,time
import geo,scene as S
for n,f,s in (('house',S.house,1),('props',S.props,2),('ground',S.ground,3),('paving',S.paving,6),('trees',S.trees,4),('plants',S.plants,5)):
    if len(sys.argv)>1 and n not in sys.argv[1:]: continue
    t=time.time();k=geo.Kit(s);r=f(k);d={}
    # 器と鉄は小さいので, 目の細かい小物の束で焼く
    if n in('house','props'):
        if n=='props': h=geo.Kit(1);S.house(h)
        for m in ('glaze','iron'):
            if n=='house': k.M.pop(m,None)
            elif m in h.M:
                q=k.m(m)
                for j in range(len(h.M[m].P)): q.add(h.M[m].P[j],h.M[m].N[j],h.M[m].U[j],h.M[m].F[j]-sum(len(x) for x in h.M[m].P[:j]),h.M[m].C[j])
    for m,q in k.M.items():
        P,N,U,C,F=q.arrays();a=P[F];F=F[np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)>1e-10]
        a=P[F];w=(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])*N[F].sum(1)).sum(1)<0;F[w]=F[w][:,::-1]   # 面の向きを法線にそろえる
        for x,y in zip('PNUCF',(P,N,U,C,F)): d[m+'/'+x]=y
    np.savez(f'bake/{n}.npz',**d);print(n,{m:len(d[m+'/F']) for m in k.M},round(time.time()-t,1),'s')
    if n=='trees': np.save('bake/tips.npy',r);print('tips',len(r))
