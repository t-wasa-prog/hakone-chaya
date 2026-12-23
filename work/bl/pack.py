"""python3 bl/pack.py : 頂点と焼き付けた光を, 軽い形に詰めて site/ へ"""
import numpy as np,json,re,gzip,base64
from PIL import Image
from scipy.ndimage import gaussian_filter as gf
src=open('bl/build.py').read();ns={};[exec(re.search(r'^'+k+r'=.*$',src,re.M).group(0),ns) for k in ('TEXD','BASE','ROUGH')]
E=dict(sky=1.4,sun=3.6,lamp=0);out=dict(mesh={},mat={k:dict(t=v,r=ns['ROUGH'].get(k,.85)) for k,v in ns['TEXD'].items()});enc=lambda a,m:(np.sqrt(np.clip(a/m,0,1))*255+.5).astype(np.uint8)
import os,sys;TMP='--tmp' in sys.argv;g=lambda n,l:np.load(f'bake/{n}_{l}.npy') if not TMP or l=='sky' else np.load(f'bake/{n}_sky.npy')*.5
# --tmp: 焼き上がる前の仮データ
lum={'sky':lambda a:a.mean(-1),'sun':lambda a:a.mean(-1),'lamp':lambda a:a[...,0]};E['lamp']=float(np.percentile(np.concatenate([lum['lamp'](g(n,'lamp')).ravel()[::7] for n in ('house','props','ground','paving')]),99.7));E['lamp']=min(E['lamp'],.8);E['sun']=float(max(np.percentile(lum['sun'](g(n,'sun')).ravel()[::7],99.9) for n in ('house','ground')));out['E']=E;print(E)
for n in ('house','props','ground','paving','trees','plants'):
    z=np.load(f'bake/{n}_v.npz');P,N,U,C,L,V,F,M=[z[k] for k in 'PNUCLVFM'];names=list(z['names']);k=np.array([[ns['BASE'].get(x,(1,1,1))][0] for x in names],np.float32);vm=np.zeros(len(P),int);vm[F.ravel()]=np.repeat(M,3);C=C*k[vm]
    if n in ('house',) : C=np.where(np.array([x=='noren' for x in names])[vm][:,None],1.,C)
    lo,hi=P.min(0),P.max(0);p=np.zeros((len(P),4),np.uint16);p[:,:3]=np.round((P-lo)/(hi-lo)*65535)
    nn=np.zeros((len(P),4),np.int8);nn[:,:3]=np.round(N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-6)*127)
    for i in range(len(names)):  # UVを材質ごとに0付近へ寄せる
        q=vm==i
        if q.any(): U[q]-=np.floor(U[q].min(0))
    c=np.zeros((len(P),4),np.uint8);c[:,:3]=np.clip(np.sqrt(np.clip(C/2,0,1))*255+.5,0,255);
    if n=='plants': c[:,3]=np.clip(U[:,1]*255,0,255);l=np.zeros((len(P),4),np.uint8);l[:,0],l[:,1],l[:,2]=[enc(lum[x](g(n,x))[V],E[x]) for x in ('sky','sun','lamp')]
    else: l=np.round(np.clip(L,0,1)*65535).astype(np.uint16)
    o=np.argsort(M,kind='stable');F=F[o];M=M[o];us=float(max(U.max(),1e-3));u=np.round(np.clip(U/us,0,1)*65535).astype(np.uint16);parts=[];
    for i,x in enumerate(names): a,b=np.searchsorted(M,[i,i+1]);parts.append([x,int(a*3),int((b-a)*3)])
    # 使う順に頂点を並べ直し, 列ごとに差分を取ってから圧縮する
    _,first=np.unique(F.ravel(),return_index=True);order=F.ravel()[np.sort(first)];new=np.empty(len(P),np.int64);new[:]=-1;new[order]=np.arange(len(order));F=new[F];p,nn,u,c,l=[a[order] for a in (p,nn,u,c,l)];nv=len(order)
    buf=[];shape=[]
    for a in (p[:,:3],nn[:,:3].view(np.uint8),u,c,l,F.reshape(-1,1).astype(np.uint32)):
        t=a.dtype.itemsize;d=np.diff(a.astype(np.int64),axis=0,prepend=0) if t>1 else a.astype(np.int64);d=d.astype({1:np.uint8,2:np.int16,4:np.int32}[t]);d=((d<<1)^(d>>(t*8-1))).astype({2:np.uint16,4:np.uint32}[t]) if t>1 else d
        shape.append([t,a.shape[1],a.shape[0]]);buf+=[((d[:,k]>>(8*b))&255).astype(np.uint8).tobytes() for k in range(a.shape[1]) for b in range(t)]
    buf=gzip.compress(b''.join(buf),9,mtime=0)
    open(f'site/geo/{n}.js','w').write('// 圧縮した立体データ\nexport default "'+base64.b64encode(buf).decode()+'";\n');out['mesh'][n]=dict(v=nv,i=int(F.size),us=us,arr=shape,lo=lo.tolist(),hi=hi.tolist(),parts=parts);print(n,nv,len(F),round(len(buf)/1e6,1),'MB')
    if n!='plants':
        for x in ('sky','sun','lamp'): a=lum[x](g(n,x));a=gf(a,.8);Image.fromarray(enc(a,E[x])[::-1]).save(f'site/lm/{n}_{x}.webp',quality=86)
sys.path.insert(0,'bl');import scene as S
X,Y=np.meshgrid(np.linspace(-15,15,121),np.linspace(-13,13,105));out['h']=np.round(S.ground_z(X,Y)*1000).astype(int).ravel().tolist();out['trees']=S.TREES
open('site/data.js','w').write('// 形の並びと材質\nexport default '+json.dumps(out,separators=(',',':'))+';\n')
