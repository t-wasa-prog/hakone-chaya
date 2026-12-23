"""blender -b chaya.blend -P bl/open.py : 開いてすぐ見られる形(カメラ・灯り・質感入り)で保存する"""
import bpy,sys,os
from mathutils import Vector
D=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,D);import light
sc=bpy.context.scene;light.cycles(128);light.setup(.35,1.6,2.,(.42,.55,.95),(1,.55,.3));c=bpy.data.cameras.new('camera');c.angle=1.05;o=bpy.data.objects.new('camera',c);sc.collection.objects.link(o);o.location=(-3.3,-7,1.62);o.rotation_euler=(Vector((.55,.1,1.42))-o.location).to_track_quat('-Z','Y').to_euler();sc.camera=o
sc.render.resolution_x,sc.render.resolution_y=1920,1200;sc.view_settings.view_transform='AgX';sc.view_settings.exposure=.6;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.dirname(D),'out','hakone_chaya.blend'),compress=True)
