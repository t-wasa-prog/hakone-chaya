"""光の三組: sky=空の光, sun=低い夕日, lamp=灯り"""
import bpy
from math import *
def cycles(samples,sc=None):
    sc=sc or bpy.context.scene;sc.render.engine='CYCLES';p=bpy.context.preferences.addons['cycles'].preferences;p.compute_device_type='METAL';p.get_devices()
    for d in p.devices: d.use=d.type=='METAL'
    sc.cycles.device='GPU';sc.cycles.samples=samples;sc.cycles.use_denoising=True;sc.cycles.max_bounces=5;sc.cycles.diffuse_bounces=4;sc.cycles.glossy_bounces=2;sc.cycles.transparent_max_bounces=4;sc.cycles.sample_clamp_indirect=4;sc.cycles.caustics_reflective=False;sc.cycles.caustics_refractive=False
LAMPS=[((-1.62,-.42,1.78),9,.12),((-2.55,-1.7,.62),7,.07),((4.15,-1.75,.62),7,.07),((-.05,1.55,1.55),20,.16),((2.1,1.2,1.35),24,.2),((-2.32,1.75,.3),8,.08)]
WARM=(1,.56,.22)
def clear():
    for o in list(bpy.data.objects):
        if o.type=='LIGHT': bpy.data.objects.remove(o)
def emit(k):
    for n,s in (('lamp',5.),('andon',5.),('fire',30.),('paper',0.)):
        m=bpy.data.materials.get(n)
        if m: b=m.node_tree.nodes['Principled BSDF'];b.inputs['Emission Color'].default_value=(*WARM,1);b.inputs['Emission Strength'].default_value=s*k
def setup(sky=0.,sun=0.,lamp=0.,skycol=(1,1,1),suncol=(1,1,1)):
    clear();sc=bpy.context.scene;w=sc.world or bpy.data.worlds.new('W');sc.world=w;w.use_nodes=True;b=w.node_tree.nodes.get('Background') or w.node_tree.nodes.new('ShaderNodeBackground');b.inputs[0].default_value=(*skycol,1);b.inputs[1].default_value=sky
    if sun:
        l=bpy.data.lights.new('sun','SUN');l.energy=sun;l.angle=radians(1.2);l.color=suncol;o=bpy.data.objects.new('sun',l);sc.collection.objects.link(o);o.rotation_euler=(radians(90-15),0,radians(-38))
    emit(lamp)
    if lamp:
        for i,(p,e,r) in enumerate(LAMPS): l=bpy.data.lights.new(f'lamp{i}','POINT');l.energy=e*lamp;l.shadow_soft_size=r;l.color=WARM;o=bpy.data.objects.new(f'lamp{i}',l);o.location=p;sc.collection.objects.link(o)
