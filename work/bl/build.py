"""blender -b -P bl/build.py : 場面を組み, 焼き付け用の展開をして chaya.blend に保存する"""
import bpy,sys,os,numpy as np,time
D=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,D)
R=os.path.dirname(D);T=R+'/site/tex/'
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene
IMG={}
def img(f,data=False):
    if f not in IMG: IMG[f]=bpy.data.images.load(f);IMG[f].colorspace_settings.name='Non-Color' if data else 'sRGB'
    return IMG[f]
TEXD=dict(wood='wood',plaster='plaster',thatch='thatch',stone='stone',bark='bark',bark2='bark',soil='soil',paper='paper',felt='cloth',noren='noren',straw='',straw2='thatch',bamboo='',iron='',glaze='',lacquer='',tea='',dango='',kaki='',water='',rope='',cutwood='',sign='stone',maple='',grass='',spray='spray',lamp='lamp',andon='paper',fire='',ground='moss')
BASE=dict(straw=(.30,.235,.14),bamboo=(.33,.25,.12),iron=(.03,.03,.032),glaze=(1,1,1),lacquer=(.02,.014,.012),tea=(.10,.12,.03),dango=(1,1,1),kaki=(1,1,1),water=(.03,.035,.03),rope=(.3,.22,.12),cutwood=(.42,.29,.17),fire=(0,0,0),bark2=(.8,.8,.85),felt=(1,1,1),straw2=(1.5,1.35,1.0))
ROUGH=dict(iron=.42,glaze=.22,lacquer=.18,tea=.05,water=.04,kaki=.38,bamboo=.45,dango=.3)
EMIT=('lamp','andon','fire','paper')
def material(n):
    m=bpy.data.materials.new(n);m.use_nodes=True;t=m.node_tree;b=t.nodes.get('Principled BSDF');vc=t.nodes.new('ShaderNodeVertexColor');vc.layer_name='Col';f=TEXD[n]
    b.inputs['Roughness'].default_value=ROUGH.get(n,.8);uv=t.nodes.new('ShaderNodeUVMap');uv.uv_map='UV'
    def mul(a,c):
        x=t.nodes.new('ShaderNodeMix');x.data_type='RGBA';x.blend_type='MULTIPLY';x.inputs[0].default_value=1;t.links.new(a,x.inputs[6]);(t.links.new(c,x.inputs[7]) if hasattr(c,'links') or hasattr(c,'is_linked') else setattr(x.inputs[7],'default_value',(*c,1)));return x.outputs[2]
    if n=='ground':
        a,c=[t.nodes.new('ShaderNodeTexImage') for _ in 'ab'];a.image=img(T+'soil_c.webp');c.image=img(T+'moss_c.webp');[t.links.new(uv.outputs[0],q.inputs[0]) for q in (a,c)];x=t.nodes.new('ShaderNodeMix');x.data_type='RGBA';t.links.new(vc.outputs[0],x.inputs[0]);t.links.new(a.outputs[0],x.inputs[6]);t.links.new(c.outputs[0],x.inputs[7]);col=x.outputs[2]
    elif f:
        a=t.nodes.new('ShaderNodeTexImage');a.image=img(T+f+'_c.webp');t.links.new(uv.outputs[0],a.inputs[0]);col=mul(a.outputs[0],vc.outputs[0])
        if n in BASE: col=mul(col,BASE[n])
        if n=='spray': t.links.new(a.outputs[1],b.inputs['Alpha'])
        if n in ('spray','lamp','noren'): t.links.new(col,b.inputs['Base Color']);return m
        nt=t.nodes.new('ShaderNodeTexImage');nt.image=img(T+f+'_n.webp',True);t.links.new(uv.outputs[0],nt.inputs[0]);sp=t.nodes.new('ShaderNodeSeparateColor');t.links.new(nt.outputs[0],sp.inputs[0]);t.links.new(sp.outputs[2],b.inputs['Roughness']);cb=t.nodes.new('ShaderNodeCombineColor');cb.inputs[2].default_value=1;t.links.new(sp.outputs[0],cb.inputs[0]);t.links.new(sp.outputs[1],cb.inputs[1]);nm=t.nodes.new('ShaderNodeNormalMap');nm.uv_map='UV';t.links.new(cb.outputs[0],nm.inputs[1]);nm.inputs[0].default_value=.8;t.links.new(nm.outputs[0],b.inputs['Normal'])
    else: col=mul(vc.outputs[0],BASE.get(n,(1,1,1)))
    t.links.new(col,b.inputs['Base Color']);return m
MATS={n:material(n) for n in TEXD}
def to_obj(name,kit,lm):
    P=[];N=[];U=[];C=[];F=[];mi=[];k=0;names=[q[:-2] for q in kit.files if q.endswith('/P')]
    for i,n in enumerate(names): p,nn,u,c,f=[kit[n+'/'+q] for q in 'PNUCF'];P.append(p);N.append(nn);U.append(u);C.append(c);F.append(f+k);mi.append(np.full(len(f),i));k+=len(p)
    P,N,U,C,F,mi=[np.concatenate(a) for a in (P,N,U,C,F,mi)];me=bpy.data.meshes.new(name);me.vertices.add(len(P));me.vertices.foreach_set('co',P.ravel());me.loops.add(F.size);me.loops.foreach_set('vertex_index',F.ravel().astype(np.int32));me.polygons.add(len(F));me.polygons.foreach_set('loop_start',np.arange(0,F.size,3,dtype=np.int32));me.polygons.foreach_set('material_index',mi.astype(np.int32));me.polygons.foreach_set('use_smooth',np.ones(len(F),bool));me.update();L=F.ravel()
    uv=me.uv_layers.new(name='UV');uv.data.foreach_set('uv',U[L].ravel());ca=me.color_attributes.new('Col','FLOAT_COLOR','POINT');ca.data.foreach_set('color',np.c_[C,np.ones(len(C))].astype(np.float32).ravel())
    for n in names: me.materials.append(MATS[n])
    me.validate(clean_customdata=False);me.normals_split_custom_set_from_vertices(N.astype(np.float32));ob=bpy.data.objects.new(name,me);sc.collection.objects.link(ob)
    if lm=='plane':
        q=P[L];l=me.uv_layers.new(name='LM');l.data.foreach_set('uv',np.c_[(q[:,0]+15)/30,(q[:,1]+13)/26].astype(np.float32).ravel());me.uv_layers.active=l
    elif lm:
        l=me.uv_layers.new(name='LM');me.uv_layers.active=l;bpy.context.view_layer.objects.active=ob;ob.select_set(True);bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');t=time.time()
        bpy.ops.uv.smart_project(angle_limit=1.15,island_margin=lm,area_weight=.3,scale_to_bounds=False);bpy.ops.object.mode_set(mode='OBJECT');ob.select_set(False);print('UNWRAP',name,round(time.time()-t,1))
    print('OBJ',name,len(P),len(F),flush=True);return ob
if __name__=='__main__':
    for n,lm in (('house',.0012),('props',.002),('ground','plane'),('paving',.0012),('trees',.003),('plants',0)): to_obj(n,np.load(R+f'/bake/{n}.npz'),lm)
    bpy.ops.wm.save_as_mainfile(filepath=R+'/chaya.blend')
