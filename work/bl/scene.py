"""箱根の茶屋。家(house)・道と地面(ground)・小物(props)・木(tree) の4束に分けて形を作る"""
import numpy as np
from math import *
from scipy.spatial import Voronoi
from geo import *
HX,HY,PH=3.2,3.8,2.3            # 家の半幅, 奥行き, 柱の高さ
path_y=lambda x:-4.1+.35*np.sin(np.asarray(x)*.28+.6)+.12*np.sin(np.asarray(x)*.83)
def ground_z(x,y):
    """地面の高さ。道は少しくぼみ, 奥と手前は土手になる"""
    x=np.asarray(x,float);y=np.asarray(y,float);d=np.abs(y-path_y(x));h=.10*ss(1.15,2.1,d)+.045*(fb(x*1.1,y*1.1,3)-.5)*ss(1.,2.,d)+.02*(fb(x*5,y*5,4)-.5)
    front=ss(-6.1,-10.,y)*1.05*(.6+.8*fb(x*.3,y*.3,6));back=ss(4.6,11,y)*2.6*(.55+.9*fb(x*.22,y*.22,7));sd=ss(5.2,11,np.abs(x))*ss(-2.4,2.5,y)*1.3*(.5+fb(x*.3,y*.3,8));yard=ss(3.9,3.3,np.abs(x))*ss(-1.7,-1.1,y)*ss(4.6,4.,y)
    return (h+front+back+sd)*(1-yard)+yard*(.05+.008*(fb(x*4,y*4,9)-.5))-.045
def house(k):
    r=k.r;g0=.0;W='wood'
    X=[-HX,-1.15,1.05,HX]
    for x in X:
        for y in (0,HY): k.beam(W,(x,y,g0+.12),(x,y,PH),.135,.135,.012,col=.8,seg=4,wob=.004); k.lathe('stone',(x,y,-.06),[(.17,0),(.19,.09),(.165,.165),(.0,.175)],14,.8,wob=lambda a:1+.08*np.sin(a*3+x))
    for y in (0,HY): k.beam(W,(-HX-.25,y,PH-.02),(HX+.25,y,PH-.02),.13,.2,.012,col=.72,seg=6,wob=.006); k.beam(W,(-HX,y,.32),(HX,y,.32),.11,.13,.01,col=.75)
    for x in X: k.beam(W,(x,-.18,PH+.1),(x,HY+.18,PH+.1),.13,.18,.012,col=.7,seg=4,wob=.006)
    k.beam(W,(-HX,.0,1.86),(HX,.0,1.86),.085,.10,.008,col=.8)
    # 土壁
    def wall(a,b,z0,z1,t=.05,mat='plaster'):
        a=np.array(a,float);b=np.array(b,float);L=np.linalg.norm(b-a);d=(b-a)/L;n=np.array([d[1],-d[0]])
        for s in (1,-1): p=[(*(a+n*t*s),z0),(*(b+n*t*s),z0),(*(b+n*t*s),z1),(*(a+n*t*s),z1)]; p=p if s>0 else p[::-1]; u=[(0,z0),(L,z0),(L,z1),(0,z1)]; k.quad(mat,p,np.array(u if s>0 else u[::-1])*.55+r.random(2),1.)
    wall((-HX,0),(-HX,HY),.38,PH-.1);wall((HX,HY),(HX,0),.38,PH-.1);wall((HX,HY),(-HX,HY),.38,PH-.1)
    for y in (1.27,2.53):
        for x in (-HX,HX): k.beam(W,(x,y,.3),(x,y,PH),.11,.11,.01,col=.8)
    for x in (-HX,HX): k.beam(W,(x,0,1.3),(x,HY,1.3),.115,.075,.008,col=.8)
    for i in range(24): y=.08+i*.157;[k.beam(W,(sx*(HX+.062),y,.05),(sx*(HX+.062),y,1.0),.02,.15,.004,up=(1,0,0),col=.62) for sx in (-1,1)]   # 腰板
    # 床と土間
    k.sheet('soil',lambda u,v:(-HX+u*2.05,v*HY,.03+.01*fb(u*8,v*8,2)),16,20,(2,3.6),.8)
    for i in range(18): y=.11+i*.21;k.beam(W,(-1.12,y,.44),(HX-.05,y,.44),.205,.035,.004,col=1.05,uv=1.4)
    k.beam(W,(-1.15,-.02,.40),(HX,-.02,.40),.06,.12,.01,col=.85);k.beam(W,(-1.12,0,.40),(-1.12,HY,.40),.06,.12,.01,col=.85)
    for a,b in ((-1.15,1.05),(1.05,HX)): k.quad(W,[(a,.02,.06),(b,.02,.06),(b,.02,.36),(a,.02,.36)],[(0,0),(1.2,0),(1.2,.2),(0,.2)],.35)
    # 障子: 右の間に二枚, 奥の仕切りに二枚
    def shoji(x0,x1,y,z0=.47,z1=1.81,nx=3,nz=6):
        k.quad('paper',[(x0,y+.006,z0),(x1,y+.006,z0),(x1,y+.006,z1),(x0,y+.006,z1)],[(0,0),(.7,0),(.7,1),(0,1)],1.)
        for x in (x0+.018,x1-.018): k.beam(W,(x,y,z0),(x,y,z1),.036,.03,.003,col=1.15)
        for z in (z0+.03,z1-.02): k.beam(W,(x0,y,z),(x1,y,z),.03,.045,.003,col=1.15)
        k.box(W,((x0+x1)/2,y-.003,z0+.15),(x1-x0-.05,.014,.2),1.1)
        for i in range(1,nx+1): x=x0+(x1-x0)*i/(nx+1);k.beam(W,(x,y-.004,z0+.25),(x,y-.004,z1),.011,.014,.002,col=1.2)
        for i in range(0,nz): z=z0+.26+(z1-z0-.28)*i/nz;k.beam(W,(x0,y-.004,z),(x1,y-.004,z),.014,.011,.002,col=1.2)
    shoji(1.12,2.13,-.015);shoji(2.11,3.12,.03);shoji(-1.05,.0,2.52);shoji(.0,1.02,2.56);shoji(1.08,2.1,2.52);shoji(2.1,3.12,2.56)
    k.beam(W,(-1.15,2.54,1.86),(HX,2.54,1.86),.1,.1,.008,col=.8);wall((-1.15,2.54),(HX,2.54),1.9,PH,.03)
    # 欄間と格子窓(左の壁の表側)
    for i in range(17): x=1.13+i*.124;k.beam(W,(x,0,1.91),(x,0,2.2),.022,.03,.003,col=.9)
    for i in range(15): x=-HX+.1+i*.066;k.beam(W,(x,-.01,1.0),(x,-.01,1.82),.028,.035,.003,col=.85)
    k.beam(W,(-HX,-.01,.98),(-2.14,-.01,.98),.07,.07,.006,col=.85);k.beam(W,(-2.14,0,.3),(-2.14,0,1.86),.08,.08,.008,col=.85)
    for i in range(7): x=-HX+.13+i*.147;k.beam(W,(x,-.012,.36),(x,-.012,.95),.145,.018,.003,col=.7)
    # のれん
    for i in range(4):
        x0=-1.05+i*.52
        def f(u,v,x0=x0,i=i): z=1.80-.62*v;return x0+u*.505,-.05-.022*np.sin(u*9+i*2)*v-.02*v*v*np.sin(i*1.7+1),z+0*u
        k.sheet('noren',f,14,8,(.25,1),1.,flip=True);M=k.m('noren');M.U[-1]=np.stack([(i+M.U[-1][:,0]/.25)*.25,1-M.U[-1][:,1]],-1)
    k.tube('bamboo',[(-1.12,-.05,1.81),(1.02,-.05,1.81)],.014,10,uv=(1,1))
    # 屋根: 寄棟の茅。下地, 垂木, 茅の段
    ex,ey=HX+.95,HY/2+1.0;cy=HY/2;ez,rz=PH+.02,PH+2.35;rx=1.55
    rz2=lambda v:ez+.06+(rz-ez)*(v-.1*sin(v*pi))-.07*v
    for i in range(27): x=-HX-.75+i*(2*HX+1.5)/26;v=min(.72,(ex-abs(x))/(ex-rx)-.06);[k.tube('bamboo',[(x,cy+s*(ey*(1-v*t)-.1),rz2(v*t)) for t in (0,.35,.7,1)],.024,8,.75) for s in (-1,1) if v>.04]
    for i in range(13): y=cy-ey+.3+i*(2*ey-.6)/12;v=min(.72,(ey-abs(y-cy))/ey-.06);[k.tube('bamboo',[(s*(ex-(ex-rx)*v*t-.1),y,rz2(v*t)) for t in (0,.35,.7,1)],.024,8,.75) for s in (-1,1) if v>.04]
    for j in range(5): t=.03+j*.12;[k.tube('bamboo',[(-ex*(1-t)-rx*t,cy+s*ey*(1-t),ez+.06+t*1.75),(ex*(1-t)+rx*t,cy+s*ey*(1-t),ez+.06+t*1.75)],.016,7,.8) for s in (-1,1)]
    def roof(u,v,off,sag=1.):
        """u: 周囲(0-1) v: 軒0→棟1"""
        a=(u*4)%4;i=np.floor(a).astype(int)%4;f=a-np.floor(a);c=np.array([[-ex,-ey],[ex,-ey],[ex,ey],[-ex,ey]]);t=np.array([[-rx,0],[rx,0],[rx,0],[-rx,0]]);A=c[i]*(1-f)[...,None]+c[(i+1)%4]*f[...,None];B=t[i]*(1-f)[...,None]+t[(i+1)%4]*f[...,None];Q=A*(1-v)[...,None]+B*v[...,None];z=ez+(rz-ez)*(v+.10*np.sin(v*pi)*-1)+.05*(fb(Q[...,0]*1.2,Q[...,1]*1.2+z0,12)-.5)*2;nx=np.where(i==0,0,np.where(i==1,1,np.where(i==2,0,-1)));ny=np.where(i==0,-1,np.where(i==1,0,np.where(i==2,1,0)));return Q[...,0]+nx*off*.62,cy+Q[...,1]+ny*off*.62,z+off*.75
    z0=0
    k.sheet('thatch',lambda u,v:roof(u,v,.0),120,16,(16,2.6),.45,flip=True)                      # 軒裏
    def top(u,v): st=.05*(1-((v*7)%1))*(v<.97);return roof(u,v,.36-.1*v+st+.03*(fb(u*160,v*22,13)-.5))
    k.sheet('thatch',top,360,84,(16,2.6),1.)
    k.sheet('thatch',lambda u,v:roof(u,v*0-.0,v*.41),360,5,(22,.45),.8)                               # 切り口
    r1=np.random.default_rng(5);n=26000;u=r1.random(n);v=r1.random(n)**1.5*.97;v[:15000]=r1.random(15000)*.012;off=np.where(np.arange(n)<15000,r1.random(n)*.42,.36-.1*v+.05*(1-((v*7)%1)));p=np.stack(roof(u,v,off),-1);q=np.stack(roof(u,np.clip(v-.03,-.05,1),off+.01),-1);d=nrm(q-p);d[:15000]=nrm(d[:15000]*.8+np.array([0,0,-.25]));L=np.where(np.arange(n)<15000,.05+.13*r1.random(n),.09+.12*r1.random(n))[:,None];d=nrm(d+(r1.random((n,3))-.5)*.35);sd=nrm(np.cross(d,[0,0,1.]))*.0035;w=np.stack([p-sd-d*.04,p+sd-d*.04,p+d*L],1);nn=nrm(np.cross(sd,d));nn*=np.sign(nn[:,2:3]+1e-6);c=(.75+.9*r1.random((n,1)))*np.ones(3)
    k.m('straw').add(w.reshape(-1,3),np.repeat(nn,3,0),np.tile([[0,0],[1,0],[.5,1]],(n,1)),np.arange(n*3).reshape(-1,3),np.repeat(c,3,0))
    # 棟
    k.sheet('bark',lambda u,v:((u*2-1)*(rx+.42),cy+.36*np.sin((v-.5)*pi*.98),rz+.12+.34*np.cos((v-.5)*pi*.98)+.02*np.sin(u*40)),60,12,(1.3,2),.62,flip=False)
    for i in range(7): x=-rx-.2+i*(2*rx+.4)/6;k.tube('bamboo',[(x+.02*sin(t*3),cy+.42*sin(t),rz+.10+.40*cos(t)) for t in np.linspace(-1.5,1.5,12)],.035,8,.8)
    for y,z in ((-.2,.42),(.2,.42),(0,.5)): k.tube('bamboo',[(-rx-.5,cy+y,rz+z),(rx+.5,cy+y,rz+z)],.033,9,.9)
    # 土間の竈と釜
    k.lathe('plaster',(-2.3,2.5,0),[(.62,0),(.615,.15),(.6,.3),(.58,.44),(.55,.55),(.53,.595),(.5,.62),(.45,.63),(.3,.63),(.27,.6)],64,.55,(2,.6),sx=1.25);k.lathe('iron',(-2.55,2.5,.6),[(.1,0),(.26,.02),(.29,.1),(.24,.2),(.13,.24),(.12,.27),(.05,.29),(.03,.33),(0,.34)],56)
    k.quad('fire',[(-2.5,1.862,.1),(-2.14,1.862,.1),(-2.14,1.862,.36),(-2.5,1.862,.36)]);k.lathe('iron',(-2.0,2.55,.62),[(.0,0),(.2,.02),(.24,.12),(.25,.13),(.235,.135),(.2,.09),(0,.08)],56)
    # 棚と茶道具
    for z in (1.15,1.55): k.beam(W,(-.95,2.36,z),(.95,2.36,z),.26,.025,.004,col=.95)
    for i in range(11): x=-.85+i*.17;z=1.1625+(i%2)*.4 if i<6 else 1.1625;s=.8+.5*r.random();k.lathe('glaze',(x,2.36,z),[(.026*s,0),(.028*s,.008),(.042*s,.02*s),(.052*s,.042*s),(.056*s,.07*s),(.0545*s,.074*s),(.052*s,.07*s),(.045*s,.04*s),(.0,.025)],36,[(.5,.42,.3),(.18,.24,.22),(.62,.6,.52)][i%3])
    # 囲炉裏の代わりの火鉢, 軸の代わりに行灯
    k.lathe('glaze',(.35,1.2,.46),[(.16,0),(.205,.02),(.235,.055),(.25,.11),(.252,.2),(.245,.228),(.232,.236),(.217,.228),(.2,.2),(0,.19)],64,(.1,.14,.2));k.lathe('iron',(.35,1.2,.68),[(.07,0),(.118,.02),(.138,.065),(.128,.105),(.09,.135),(.062,.142),(.062,.15),(.03,.158),(.011,.162),(.016,.175),(.012,.186),(0,.188)],56);k.tube('iron',[(.35+.115*cos(t),1.2,.80+.13*sin(t)) for t in np.linspace(.12,pi-.12,14)],.006,7);k.tube('iron',[(.47,1.2,.75),(.52,1.2,.79),(.545,1.2,.825)],[.018,.013,.009],9)
def chochin(k,c,s=1.,mat='lamp'):
    p=[];n=44
    for i in range(n+1): t=i/n;R=.155*s*(1-abs(t*2-1)**3.2*.42);p.append((R+.0035*s*cos(i*pi),(t-.5)*.46*s))
    k.lathe(mat,c,p,40,1.,(1,1/(.62*s)));
    for z in (-.245,.215): k.lathe('lacquer',(c[0],c[1],c[2]+z*s),[(0,0),(.1*s,0),(.102*s,.03*s),(0,.031*s)],28)
    k.tube('rope',[(c[0],c[1],c[2]+.24*s),(c[0],c[1],c[2]+.36*s)],.004,6)
def props(k):
    r=k.r;W='wood'
    chochin(k,(-1.62,-.42,1.78),1.12);k.beam(W,(-1.62,.05,2.17),(-1.62,-.55,2.17),.04,.05,.005)
    # 縁台と緋毛氈
    for cx,cy,a in ((-.2,-1.35,.04),(2.35,-1.42,-.06)):
        R=np.array([[cos(a),-sin(a)],[sin(a),cos(a)]]);T=lambda x,y,z:(*(R@[x,y]+[cx,cy]),z+.0)
        for x in (-.8,.8):
            for y in (-.32,.32): k.beam(W,T(x,y,.0),T(x,y,.36),.06,.06,.006,col=.9)
            k.beam(W,T(x,-.36,.2),T(x,.36,.2),.035,.05,.004,col=.9)
        for y in (-.36,.36): k.beam(W,T(-.95,y,.365),T(.95,y,.365),.045,.06,.005,col=.95)
        for i in range(6): y=-.35+i*.14;k.beam(W,T(-.94,y,.405),T(.94,y,.405),.132,.022,.004,col=1.1)
        def f(u,v):
            x=(u-.5)*1.62;y=(v-.5)*1.22;dr=np.clip(np.abs(y)-.415,0,1);z=.424-dr*1.0+.004*np.sin(x*14)*np.sin(y*9)-.012*dr*np.sin(x*17);y2=np.clip(y,-.425,.425)+np.sign(y)*dr*.12*(1+.35*np.sin(x*17));q=np.stack([x,y2],-1)@R.T;return q[...,0]+cx,q[...,1]+cy,z
        k.sheet('felt',f,70,44,(3.2,2.4),(.40,.030,.022))
        # 盆と湯呑み, 団子
        for j,(dx,dy) in enumerate(((.18,-.05),(-.42,.08))):
            c=T(dx,dy,.43)
            if j==0 or cx<1:
                k.lathe('lacquer',c,[(0,0),(.155,0),(.17,.018),(.165,.022),(.15,.008),(0,.007)],36,(.12,.012,.01))
                for q in ((-.05,.03),(.055,-.03)): k.lathe('glaze',(c[0]+q[0],c[1]+q[1],c[2]+.008),[(.019,0),(.022,.004),(.034,.03),(.036,.07),(.034,.071),(.031,.03),(0,.02)],26,(.42,.40,.33));k.lathe('tea',(c[0]+q[0],c[1]+q[1],c[2]+.062),[(0,0),(.033,0)],20)
        if cx<1:
            c=T(.52,.05,.43);k.lathe('glaze',c,[(.05,0),(.09,.012),(.105,.02),(.09,.017),(0,.012)],30,(.5,.5,.46))
            for i in range(3):
                y=-.035+i*.035;k.tube('bamboo',[(c[0]-.12,c[1]+y,c[2]+.03),(c[0]+.1,c[1]+y*.8,c[2]+.03)],.0018,5)
                for j in range(4): k.lathe('dango',(c[0]-.07+j*.03,c[1]+y,c[2]+.016),[(0,0),(.0105,.004),(.0145,.0145),(.0105,.025),(0,.029)],16,(.55,.30,.12))
    # 菅笠と杖
    c=np.array([.62,-1.32,.43]);k.lathe('straw2',c,[(.225,0),(.21,.012),(.12,.075),(.05,.112),(0,.125)],48,1.,(26,1));k.tube('bamboo',[(1.30,-.66,.0),(1.22,-.40,.7),(1.13,-.085,1.45)],.012,9,.9)
    # 行灯(道ぎわ)
    for x,y,s in ((-2.55,-1.7,1.),(4.15,-1.75,1.)):
        z=float(ground_z(x,y))+.0
        for dx in (-.13,.13):
            for dy in (-.13,.13): k.beam('lacquer',(x+dx,y+dy,z),(x+dx,y+dy,z+.80),.018,.018,.003)
        for h in (.2,.5,.79): [k.beam('lacquer',(x+a[0],y+a[1],z+h),(x+b[0],y+b[1],z+h),.014,.018,.002) for a,b in (((-.13,-.13),(.13,-.13)),((-.13,.13),(.13,.13)),((-.13,-.13),(-.13,.13)),((.13,-.13),(.13,.13)))]
        q=.124;P=[(-q,-q),(q,-q),(q,q),(-q,q)]
        for i in range(4): a,b=P[i],P[(i+1)%4];k.quad('andon',[(x+a[0],y+a[1],z+.22),(x+b[0],y+b[1],z+.22),(x+b[0],y+b[1],z+.78),(x+a[0],y+a[1],z+.78)],[(0,0),(1,0),(1,1),(0,1)])
        k.box('lacquer',(x,y,z+.215),(.27,.27,.016))
    # 吊るし柿
    for i in range(6):
        x=1.35+i*.31;y=-.33;L=.75+.1*r.random();k.tube('rope',[(x,y,2.24),(x+.005,y,2.24-L)],.003,5)
        for j in range(6): z=2.13-j*.115;sd=1 if j%2 else -1;s=.9+.25*r.random();k.lathe('kaki',(x+sd*.024,y,z-.03),[(0,0),(.018*s,.005),(.03*s,.02),(.031*s,.036),(.022*s,.05),(.008*s,.053),(0,.054)],18,np.array([.52,.13,.025])*(.7+.5*r.random()));k.lathe('straw2',(x+sd*.024,y,z+.02),[(.02*s,0),(.008,.006),(0,.012)],10,.4)
    # 薪の山
    for j in range(8):
        for i in range(12-(j%2)):
            y=.5+i*.135+(j%2)*.065;z=.07+j*.115;R=.05+.018*r.random();x=-HX-.42+.05*(r.random()-.5);a=r.random()*6;k.tube('bark',[(x-.24,y,z),(x+.24,y+.01*(r.random()-.5),z)],R,9,.9,(.3,.6),False);k.lathe('cutwood',(x-.241,y,z),[(0,0),(R*.98,0)],12,.8+.5*r.random(),(1,1),tilt=[[0,0,-1],[0,1,0],[1,0,0]]);M=k.m('cutwood');q=M.P[-1];M.U[-1]=np.stack([(q[:,1]-y)/R*.5+.5,(q[:,2]-z)/R*.5+.5],-1);M.N[-1][:]=(-1,0,0)
    # 手水鉢とひしゃく
    c=(4.05,-.55,float(ground_z(4.05,-.55))-.03);w=lambda a:1+.07*np.sin(a*3+1)+.05*np.sin(a*5);k.lathe('stone',c,[(.3,0),(.36,.15),(.35,.4),(.31,.5),(.24,.51),(.2,.46),(.17,.4),(0,.39)],40,.85,(2,1),wob=w);k.lathe('water',(c[0],c[1],c[2]+.465),[(0,0),(.205,0)],30);k.tube('bamboo',[(c[0]-.3,c[1]-.1,c[2]+.535),(c[0]+.33,c[1]+.05,c[2]+.53)],.008,8);k.lathe('bamboo',(c[0]-.3,c[1]-.1,c[2]+.5),[(0,0),(.035,0),(.036,.06),(.032,.06),(.03,.01),(0,.01)],18)
    # 桶
    c=(-2.75,-.55,float(ground_z(-2.75,-.55)));k.lathe('wood',c,[(0,0),(.145,0),(.17,.24),(.155,.24),(.135,.03),(0,.03)],30,1.1,(3,1));[k.lathe('bamboo',(c[0],c[1],c[2]+z),[(.148+z*.1,0),(.158+z*.1,.004),(.158+z*.1,.018),(.148+z*.1,.022)],30) for z in (.04,.17)]
    # 道しるべと地蔵
    c=(-5.1,-2.35,float(ground_z(-5.1,-2.35)));k.beam('stone',(c[0],c[1],c[2]-.1),(c[0]+.02,c[1],c[2]+1.02),.23,.2,.02,col=.95,uv=.9);k.quad('sign',[(c[0]-.085+.003,c[1]-.1012,c[2]+.2),(c[0]+.085+.003,c[1]-.1012,c[2]+.2),(c[0]+.085+.017,c[1]-.1012,c[2]+.9),(c[0]-.085+.017,c[1]-.1012,c[2]+.9)])
    for x,s in ((-5.75,1.),(-6.12,.86)):
        y=-2.2;z=float(ground_z(x,y))-.02;k.lathe('stone',(x,y,z),[(.2*s,0),(.21*s,.1*s),(.17*s,.13*s),(.135*s,.14*s),(.14*s,.25*s),(.12*s,.45*s),(.06*s,.53*s)],26,.9,(1.5,1),sy=.85);k.lathe('stone',(x,y,z+.51*s),[(.03*s,0),(.075*s,.03*s),(.092*s,.1*s),(.08*s,.17*s),(.04*s,.205*s),(0,.212*s)],22,.95);k.lathe('felt',(x,y-.005,z+.3*s),[(.15*s,0),(.142*s,.1*s),(.09*s,.2*s),(.06*s,.215*s)],24,(.36,.03,.025),(2,2),sy=.88)
def stones(k):
    """石畳: 母点を均してから割り付け, 一枚ずつ丸みと傾きを付ける"""
    r=np.random.default_rng(21);x0,x1,h=-13,13,1.32;n=440;p=np.stack([x0+r.random(n)*(x1-x0),(r.random(n)*2-1)*h],1)
    def mirror(p): return np.concatenate([p,p*[1,-1]+[0,2*h],p*[1,-1]-[0,2*h],p*[-1,1]+[2*x0,0],p*[-1,1]+[2*x1,0]])
    for it in range(3):
        V=Voronoi(mirror(p));q=[]
        for i in range(n): a=V.vertices[V.regions[V.point_region[i]]];q.append(a.mean(0))
        p=p+(np.array(q)-p)*.75
    V=Voronoi(mirror(p))
    for i in range(n):
        a=V.vertices[V.regions[V.point_region[i]]];c=a.mean(0);t=np.arctan2(*(a-c).T[::-1]);a=a[np.argsort(t)]
        if abs(c[1])>1.02 and r.random()<.35: continue
        m=32;e=np.concatenate([a,a[:1]]);d=np.concatenate([[0],np.cumsum(np.hypot(*np.diff(e,axis=0).T))]);s=np.linspace(0,d[-1],m*4+1)[:-1];b=np.stack([np.interp(s,d,e[:,0]),np.interp(s,d,e[:,1])],1);w=6;B=sum(np.roll(b,j,0) for j in range(-w,w+1))/(2*w+1);B=B[::4];gap=.016+.014*r.random();v=B-c;l=np.hypot(*v.T);ang=np.arctan2(v[:,1],v[:,0]);l=(l-gap)*(1+.05*(fb(np.cos(ang)*2+i,np.sin(ang)*2,31)-.5)*2);dirs=v/np.hypot(*v.T)[:,None]
        top=.035+.03*r.random();tx,ty=(r.random(2)-.5)*.07;rings=[(1.,-.14),(1.,-.02),(.985,.35),(.95,.72),(.88,.93),(.7,1.0),(.45,1.02),(.2,1.03),(.0,1.03)];G=[]
        for f,z in rings:
            q=c+dirs*(l*f)[:,None];hz=z*top if z>0 else z;x=q[:,0];y=q[:,1];zz=hz+(.012*(fb(x*7+i,y*7,32)-.5)*2+.016*(fb(x*2.6+i,y*2.6,33)-.5)*2+(x-c[0])*tx+(y-c[1])*ty)*(z>.3);G.append(np.stack([x,y+path_y(x),zz-.035],-1))
        G=np.array(G);G=np.concatenate([G,G[:,:1]],1);o=r.random(2)*5;e2=np.r_[0,np.cumsum(np.linalg.norm(np.diff(G,axis=0),axis=2).mean(1))];rr=(e2[-1]-e2)[:,None,None];U=np.concatenate([dirs,dirs[:1]])[None]*rr*.62+o;col=np.array([1,.985,.955])*(.62+.55*r.random());k.m('stone').add(*grid(G,U,True),col)
def ground(k):
    n=260;gx=np.linspace(-15,15,n+1);gy=np.linspace(-13,13,221);X,Y=np.meshgrid(gx,gy);G=np.stack([X,Y,ground_z(X,Y)],-1);d=np.abs(Y-path_y(X));mo=np.clip(ss(1.05,1.7,d)*ss(.36,.6,fb(X*.55,Y*.55,41)+.25*ss(1.4,3.,d))*(1-ss(4.1,3.4,np.abs(X))*ss(-2.4,-1.9,Y)*ss(4.8,4.2,Y)),0,1);k.m('ground').add(*grid(G,G[...,:2]*.42),np.stack([mo,mo,mo],-1).reshape(-1,3))
    for i,(x,y,s) in enumerate(((-.55,-2.32,.34),(.05,-2.05,.3),(-1.7,-.75,.36),(-1.6,-.2,.3),(1.6,-2.2,.3))):
        w=lambda a,i=i:1+.12*np.sin(a*2+i)+.07*np.sin(a*3+i*2);k.lathe('stone',(x,y,float(ground_z(x,y))-.03),[(s,0),(s*1.0,.05),(s*.93,.085),(s*.6,.098),(0,.1)],34,.95,(2,1.4),wob=w,sy=.75)
    r=np.random.default_rng(44)
    for i in range(210):
        x=r.uniform(-12,12);y=float(path_y(x))+r.choice([-1,1])*(1.35+abs(r.normal())*.7) if i<150 else r.uniform(-9,6)
        if abs(x)<4.2 and -2.1<y<5: continue
        s=.05+.17*r.random()**2.5;w=lambda a,i=i:1+.16*np.sin(a*2+i)+.1*np.sin(a*3+i*2)+.05*np.sin(a*7+i);k.lathe('stone',(x,y,float(ground_z(x,y))-s*.3),[(s*.8,0),(s,.3*s),(s*.9,.62*s),(s*.55,.86*s),(0,.95*s)],20,.6+.6*r.random(),(1.2,1.4),wob=w,sy=.7+.3*r.random())
TREES=[(-4.7,1.6,.42),(-6.4,4.6,.5),(-8.6,.6,.46),(-1.9,6.6,.55),(3.1,6.2,.45),(6.4,3.4,.52),(8.8,.4,.44),(6.9,-1.9,.40),(-9.4,-6.6,.5),(-4.4,-7.7,.44),(3.6,-8.1,.52),(8.6,-7.1,.46),(11.4,-2.0,.5),(-11.6,-1.6,.52),(.6,9.2,.48),(10.6,5.4,.5),(-10.8,6.2,.5)]
def trees(k):
    for i,(x,y,R) in enumerate(TREES):
        z=np.concatenate([np.linspace(-.3,2.2,26),np.linspace(2.5,17,26)]);a=np.linspace(0,2*pi,73);g=float(ground_z(x,y));o=i*7.1;A,Z=np.meshgrid(a,z);fl=1+.75*np.exp(-np.clip(Z,0,9)/.42)*(.55+.45*np.sin(A*5+o)*np.sin(A*2+o*2));rid=1+.035*np.abs(np.sin(A*17+3*fb(Z*.7,o,52)+o))+.05*(fb(np.cos(A)*3+o,np.sin(A)*3+Z*.35,53)-.5);q=R*(1-.028*Z)*fl*rid;lx=.05*np.sin(Z*.3+o);G=np.stack([x+np.cos(A)*q+lx,y+np.sin(A)*q,g+Z],-1);c=max(2,round(R*2*pi/.9));k.m('bark').add(*grid(G,np.stack([A/(2*pi)*c,Z*.42+o],-1),True),.95)
    # 楓の幹と枝。葉を付ける枝先を返す
    r=np.random.default_rng(61);tips=[]
    def br(p,d,L,R,lv):
        n=7;pts=[p]
        for i in range(n): d=nrm(d+(r.random(3)-.5)*.32+np.array([0,0,.05 if lv<2 else -.02]));pts.append(pts[-1]+d*L/n)
        k.tube('bark2',pts,np.linspace(R,R*.6,n+1),10 if lv<2 else 6,.9,(max(1,round(R*14)),.9),False,.08,lv)
        if lv>=3: tips.extend(pts[2:]);return
        for j in range(4 if lv else 5): t=.4+.6*(j+r.random())/(4 if lv else 5);i=min(n,int(t*n));a=r.random()*2*pi;e=nrm(d*.55+np.array([cos(a),sin(a),.12+.25*r.random()])*(.85));br(pts[i],e,L*(.62+.15*r.random()),R*.55*(1.1-.3*t),lv+1)
        if lv: br(pts[-1],d,L*.7,R*.55,lv+1)
    g=float(ground_z(4.9,-.1));br(np.array([4.9,-.1,g-.1]),nrm(np.array([-.18,-.12,1.])),2.5,.135,0);return np.array(tips)

def paving(k): stones(k)
LEAF=np.array([[0,0],[.16,.05],[.42,-.12],[.27,.2],[.62,.34],[.3,.42],[.34,.8],[.12,.56],[0,1.0],[-.12,.56],[-.34,.8],[-.3,.42],[-.62,.34],[-.27,.2],[-.42,-.12],[-.16,.05]])
def frames(d,up):
    """d: 葉の伸びる向き, up: 葉の表。直交する三軸を返す"""
    d=nrm(d);n=nrm(up-d*(up*d).sum(1,keepdims=True));return nrm(np.cross(d,n)),d,n
def maple(k,name,p,d,up,s,col,curl,smooth=None):
    m=len(p);x,y,n=frames(d,up);L=LEAF;z=-(L[:,0]**2)*curl[:,None]*1.2-(L[:,1]**2)*curl[:,None]*.5;P=p[:,None]+s[:,None,None]*(x[:,None]*L[None,:,:1]+y[:,None]*L[None,:,1:2]+n[:,None]*z[...,None]);c=p+s[:,None]*y*.3;P=np.concatenate([c[:,None],P],1);q=17;f=np.array([(0,i,i%16+1) for i in range(1,17)]);N=np.repeat((n if smooth is None else smooth)[:,None],q,1);C=np.repeat(col[:,None],q,1)*np.r_[.85,np.where(np.hypot(*L.T)>.6,1.1,.9)][None,:,None];k.m(name).add(P,N,np.zeros((m*q,2)),(f[None]+np.arange(m)[:,None,None]*q),C.reshape(-1,3))
RED=np.array([[.42,.028,.012],[.52,.075,.014],[.56,.17,.02],[.34,.018,.014],[.50,.26,.035]])
def plants(k):
    r=np.random.default_rng(71);tips=np.load('bake/tips.npy');un=lambda n:nrm(r.normal(size=(n,3)));cc=tips.mean(0)
    n=9500;p=tips[r.integers(len(tips),size=n)]+r.normal(size=(n,3))*[.17,.17,.10];o=nrm(p-cc+[0,0,.4]);d=nrm(un(n)*.9+[0,0,-.45]+o*.3);maple(k,'maple',p,d,nrm(o*.5+[0,0,1.]+un(n)*.5),.046+.034*r.random(n),RED[r.choice(5,n,p=[.34,.3,.2,.1,.06])]*(.65+.7*r.random((n,1))),.3+.5*r.random(n),nrm(o+[0,0,.35]+un(n)*.35))
    # 落ち葉: 地面・縁台・屋根
    n=2300;x=4.6+r.normal(size=n)*3.1;y=-2.2+r.normal(size=n)*2.0;ok=(np.abs(x)<12)&(y>-9)&((y<-.35)|(np.abs(x)>3.5));x,y=x[ok],y[ok];z=ground_z(x,y)+.012;on=np.abs(y-path_y(x))<1.25;z=np.where(on,np.maximum(z,-.035+.052),z);b=(np.abs(x-2.35)<.78)&(np.abs(y+1.42)<.4);z=np.where(b,.434,z);n=len(x);maple(k,'maple',np.stack([x,y,z],1),np.c_[r.normal(size=(n,2)),np.zeros(n)],nrm(np.c_[r.normal(size=(n,2))*.22,np.ones(n)]),.042+.030*r.random(n),RED[r.choice(5,n,p=[.3,.3,.2,.12,.08])]*(.45+.6*r.random((n,1))),.15-.5*r.random(n))
    def spots(n,ymin,ymax,near):
        """土手と道ぎわに多く。庭と道は避ける"""
        x=r.uniform(-13,13,n*8);y=r.uniform(ymin,ymax,n*8);d=np.abs(y-path_y(x));h=(np.abs(x)<4.3)&(y>-2.35)&(y<4.6);w=np.exp(-((d-1.75)/near)**2)*.9+.55*ss(1.7,3.5,d)*fb(x*.6,y*.6,73)**1.5*2;w[(d<1.42)|h]=0;i=np.where(r.random(len(x))<w)[0][:n];return x[i],y[i]
    # 草
    x,y=spots(8200,-9.5,6,.5);B=7;n=len(x)*B;x=np.repeat(x,B)+r.normal(size=n)*.035;y=np.repeat(y,B)+r.normal(size=n)*.035;h=(.06+.17*r.random(n)**1.6);a=r.random(n)*2*pi;l=.3+.9*r.random(n);D=np.c_[np.cos(a),np.sin(a),np.zeros(n)];sd=np.c_[-np.sin(a),np.cos(a),np.zeros(n)]*.0032;b=np.c_[x,y,ground_z(x,y)-.01];m1=b+D*(h*l*.22)[:,None]+[0,0,1]*(h*.62)[:,None];e=b+D*(h*l*.8)[:,None]+[0,0,1]*(h*(1-.3*l))[:,None];P=np.stack([b-sd,b+sd,m1-sd*.85,m1+sd*.85,e],1);c=np.array([[.10,.15,.03],[.17,.18,.05],[.26,.215,.09]])[r.choice(3,n,p=[.45,.33,.22])]*(.7+.6*r.random((n,1)));C=c[:,None]*np.array([.45,.45,.9,.9,1.25])[None,:,None];k.m('grass').add(P,np.repeat(nrm(D*.25+[0,0,1.])[:,None],5,1),np.tile([[0,0],[0,0],[0,.6],[0,.6],[0,1]],(n,1)),np.array([(0,1,3),(0,3,2),(2,3,4)])[None]+np.arange(n)[:,None,None]*5,C.reshape(-1,3))
    # 箱根笹
    x,y=spots(640,-10,8,.6);T=r.integers(9,16,len(x));x=np.repeat(x,T)+r.normal(size=T.sum())*.12;y=np.repeat(y,T)+r.normal(size=T.sum())*.12;n=len(x);h=.12+.42*r.random(n);b=np.c_[x,y,ground_z(x,y)+h];a=r.random(n)*2*pi;D=nrm(np.c_[np.cos(a),np.sin(a),.35-.9*r.random(n)]);X,Y,Z=frames(D,np.tile([0,0,1.],(n,1))+un(n)*.25);L=.13+.10*r.random(n);W=L*.11;tv=np.array([0,.18,.5,.8,1.]);wv=np.array([.12,.85,1.,.6,0.]);P=[];C=[];U=[];g=np.array([[.07,.125,.03],[.10,.15,.04],[.20,.19,.07]])[r.choice(3,n,p=[.55,.33,.12])]*(.75+.5*r.random((n,1)))
    for i in range(5):
        for s_,hh,edge in ((-1,.28,1),(0,0,0),(1,.28,1)): P.append(b+Y*(L*tv[i])[:,None]+X*(W*wv[i]*s_)[:,None]+Z*(W*wv[i]*hh-L*.38*tv[i]**2)[:,None]);C.append(np.where(edge,g*.45+np.array([.33,.31,.17])*.62,g));U.append(np.c_[np.zeros(n),h+tv[i]*.2])
    f=[(i*3+a,i*3+a+1,i*3+a+4,i*3+a,i*3+a+4,i*3+a+3) for i in range(4) for a in (0,1)];k.m('grass').add(np.stack(P,1),np.repeat(Z[:,None],15,1),np.stack(U,1),np.array(f).reshape(-1,3)[None]+np.arange(n)[:,None,None]*15,np.stack(C,1).reshape(-1,3))
    n=len(x);sd=np.array([.0016,0,0]);q=np.c_[x,y,ground_z(x,y)-.02];k.m('grass').add(np.stack([q-sd,q+sd,b],1),np.tile([0,-.7,.7],(n*3,1)),np.stack([np.zeros((n,2)),np.zeros((n,2)),np.c_[np.zeros(n),h]],1),np.arange(n*3),np.array([.12,.12,.045]))
    # 杉の枝葉: 幹の上のほうから垂れる
    P=[];N=[];U=[];C=[]
    for i,(tx,ty,R) in enumerate(TREES):
        g=float(ground_z(tx,ty))
        for j in range(30):
            z=g+4.9+11.5*(j/30)**.95+r.random()*.4;a=r.random()*2*pi;L=(1.5+1.5*r.random())*(1-.35*j/30);h=np.array([cos(a),sin(a),0.]);p=np.array([tx,ty,z])+h*R*.6;sl=-.05-.25*r.random();ax=[p]
            for q in range(6): sl-=.10;p=p+nrm(h+[0,0,sl])*L/6;ax.append(p)
            k.tube('bark2',ax,np.linspace(.032,.006,7),5,.7,(1,1),False)
            for q in range(9):
                t=.22+.78*q/8;i0=min(5,int(t*6));p=ax[i0]*(1-(t*6-i0))+ax[i0+1]*(t*6-i0) if t<1 else ax[6];sg=1 if q%2 else -1;s_=nrm(np.cross(h,[0,0,1.]));d=nrm(h*(.75+.5*r.random())+s_*sg*(.9*(1-t)+.25)+[0,0,-.35-.55*r.random()]);l=(.62+.5*r.random())*(1.15-.35*t);w=nrm(np.cross(d,[0,0,1.])+np.array([0,0,1.])*(r.random()-.5)*1.3)*l*.42;P+=[p-w,p+d*l-w,p+d*l+w,p+w];nn=nrm(h*.45+[0,0,1.]+r.normal(size=3)*.2);N+=[nn]*4;U+=[(0,0),(1,0),(1,1),(0,1)];C+=[np.ones(3)*(.8+.6*r.random())]*4
    P=np.array(P);q=np.arange(len(P)//4)[:,None,None]*4;k.m('spray').add(P,N,U,np.array([(0,1,2),(0,2,3)])[None]+q,np.array(C))
