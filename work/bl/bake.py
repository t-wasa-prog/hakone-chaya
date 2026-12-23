"""blender -b chaya.blend -P bl/bake.py -- 光(sky|sun|lamp) : 各束の拡散光だけを焼き, bake/束_光.npy に置く"""
import bpy,sys,os,time,numpy as np
D=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,D);import light
R=os.path.dirname(D);L=sys.argv[sys.argv.index('--')+1];SP=dict(sky=128,sun=64,lamp=224)[L];SIZE=dict(house=2048,ground=2048,paving=2048,props=2048,trees=1024)
light.cycles(SP);sc=bpy.context.scene;light.setup(**{L:1.0});sc.cycles.use_denoising=False;sc.cycles.sample_clamp_indirect=2;bk=sc.render.bake;bk.use_pass_direct=bk.use_pass_indirect=True;bk.use_pass_color=False;bk.margin=6
for n in (sys.argv[sys.argv.index('--')+2:] or ('house','props','ground','paving','trees','plants')):
    t=time.time();o=bpy.data.objects[n];bpy.ops.object.select_all(action='DESELECT');o.select_set(True);bpy.context.view_layer.objects.active=o
    if n in SIZE:
        im=bpy.data.images.new('bk_'+n,SIZE[n],SIZE[n],float_buffer=True,alpha=True);im.colorspace_settings.name='Non-Color'
        for s in o.material_slots: nt=s.material.node_tree;q=nt.nodes.new('ShaderNodeTexImage');q.image=im;q.name='BK';nt.nodes.active=q
        o.data.uv_layers.active=o.data.uv_layers['LM'];bk.target='IMAGE_TEXTURES';bpy.ops.object.bake(type='DIFFUSE',pass_filter={'DIRECT','INDIRECT'},margin=6,use_clear=True,target='IMAGE_TEXTURES')
        a=np.empty(SIZE[n]**2*4,np.float32);im.pixels.foreach_get(a);a=a.reshape(SIZE[n],SIZE[n],4)
        for s in o.material_slots: s.material.node_tree.nodes.remove(s.material.node_tree.nodes['BK'])
    else:
        c=o.data.color_attributes.new('light','FLOAT_COLOR','POINT');o.data.color_attributes.active_color=c;bpy.ops.object.bake(type='DIFFUSE',pass_filter={'DIRECT','INDIRECT'},target='VERTEX_COLORS');c=o.data.color_attributes['light'];a=np.empty(len(c.data)*4,np.float32);c.data.foreach_get('color',a);a=a.reshape(-1,4)
    np.save(f'{R}/bake/{n}_{L}.npy',a[...,:3]);print('BAKED',L,n,round(time.time()-t),'s mean',a[...,:3].mean().round(4),'max',a[...,:3].max().round(2),flush=True)
