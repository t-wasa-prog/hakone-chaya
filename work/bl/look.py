"""blender -b chaya.blend -P bl/look.py -- 名 目x 目y 目z 先x 先y 先z 画角 標本数"""
import bpy,sys,os
from mathutils import Vector
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import light
a=sys.argv[sys.argv.index('--')+1:];n=a[0];v=list(map(float,a[1:8]));sc=bpy.context.scene;light.cycles(int(a[8]));light.setup(.35,1.6,2.,(.42,.55,.95),(1,.55,.3))
c=bpy.data.cameras.new('c');c.angle=v[6]*3.14159/180;o=bpy.data.objects.new('c',c);sc.collection.objects.link(o);o.location=v[:3];o.rotation_euler=(Vector(v[3:6])-Vector(v[:3])).to_track_quat('-Z','Y').to_euler();sc.camera=o
sc.render.resolution_x,sc.render.resolution_y=1200,760;sc.render.resolution_percentage=100;sc.view_settings.view_transform='AgX';sc.view_settings.exposure=.6;sc.render.filepath=os.path.join(os.path.dirname(bpy.data.filepath),'out',n+'.png');bpy.ops.render.render(write_still=True)
