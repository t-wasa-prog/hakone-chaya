"""blender -b chaya.blend -P bl/dump.py : 焼き付け用UVつきの頂点を bake/束_v.npz へ"""
import bpy,os,numpy as np
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for n in ('house','props','ground','paving','trees','plants'):
    o=bpy.data.objects[n];me=o.data;nv=len(me.vertices);nl=len(me.loops);g=lambda c,k,w,t:(lambda a:(c.foreach_get(k,a),a.reshape(-1,w) if w>1 else a)[1])(np.empty(len(c)*w,t));P=g(me.vertices,'co',3,np.float32);vi=g(me.loops,'vertex_index',1,np.int32);N=g(me.corner_normals,'vector',3,np.float32);U=g(me.uv_layers['UV'].data,'uv',2,np.float32);C=g(me.color_attributes['Col'].data,'color',4,np.float32)[:,:3];mi=g(me.polygons,'material_index',1,np.int32);L=g(me.uv_layers['LM'].data,'uv',2,np.float32) if 'LM' in me.uv_layers else np.zeros((nl,2),np.float32)
    key=np.c_[vi,np.round(L*65535).astype(np.int64),np.repeat(mi,3)];_,f,inv=np.unique(key,axis=0,return_index=True,return_inverse=True);np.savez(f'{R}/bake/{n}_v.npz',P=P[vi[f]],N=N[f],U=U[f],C=C[vi[f]],L=L[f],V=vi[f],F=inv.reshape(-1,3),M=mi,names=[s.material.name for s in o.material_slots]);print('DUMP',n,nv,len(f),len(mi))
