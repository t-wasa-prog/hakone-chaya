"""質感の素材(継ぎ目なし): 色・凹凸(法線)・粗さを数式から作る。 python3 bl/tex.py"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter as gf, map_coordinates
from scipy.spatial import cKDTree
N=1024; OUT='site/tex/'
def noise(seed,beta=2.,sx=1.,sy=1.,lo=1,hi=9999,n=N):
    """周波数空間で作る継ぎ目なしの雑音(平均0,標準偏差1)。sx,sy で一方向へ伸ばす"""
    r=np.random.default_rng(seed); f=np.fft.fftfreq(n)*n; X,Y=np.meshgrid(f*sx,f*sy); k=np.hypot(X,Y); k[0,0]=1; a=k**(-beta/2); a[(k<lo)|(k>hi)]=0; a[0,0]=0
    z=np.fft.ifft2(np.fft.fft2(r.standard_normal((n,n)))*a).real; return ((z-z.mean())/z.std()).astype(np.float32)
def cells(seed,m,n=N,jx=1.,jy=1.):
    r=np.random.default_rng(seed); p=r.random((m,2)); q=np.concatenate([p+[i,j] for i in (-1,0,1) for j in (-1,0,1)])*[jx,jy]; g=(np.arange(n)+.5)/n; X,Y=np.meshgrid(g*jx,g*jy); d,i=cKDTree(q).query(np.stack([X.ravel(),Y.ravel()],1),k=2,workers=-1); return d[:,0].reshape(n,n),d[:,1].reshape(n,n),r.random(m)[i[:,0]%m].reshape(n,n)
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def mix(a,b,t): t=np.asarray(t)[...,None]; return np.asarray(a,np.float32)*(1-t)+np.asarray(b,np.float32)*t
def warp(h,dx,dy): n=h.shape[0]; Y,X=np.mgrid[:n,:n].astype(np.float32); return map_coordinates(h,[Y+dy,X+dx],order=1,mode='grid-wrap')
def save(name,col,h,rough,bump,cav=.0):
    """h: 高さ, bump: 凹凸の強さ。粗さは法線画像のBに詰める(zは復元できる)"""
    if cav: c=h-np.pad(gf(np.pad(h,32,'wrap'),7),0)[32:-32,32:-32]; col=col*(1+cav*np.clip(c/ (c.std()+1e-6),-2.5,1.5)/2.5)[...,None]
    dx=(np.roll(h,-1,1)-np.roll(h,1,1))*bump; dy=(np.roll(h,-1,0)-np.roll(h,1,0))*bump; l=1/np.sqrt(dx*dx+dy*dy+1); nm=np.stack([-dx*l*.5+.5,dy*l*.5+.5,np.clip(rough,0,1)],-1)
    Image.fromarray((np.clip(col,0,1)**(1/2.2)*255).astype(np.uint8)).save(f'{OUT}{name}_c.webp',quality=88); Image.fromarray((nm*255).clip(0,255).astype(np.uint8)).save(f'{OUT}{name}_n.webp',quality=92); print(name,col.mean((0,1)).round(3))
def wood():
    w=noise(1,4,1,1.6,1,7)*22; g=warp(noise(2,1.5,1,42,3),w,0); f=warp(noise(3,.9,1,90,30),w,0); ring=np.sin((np.arange(N)/N*2*np.pi*13)[None,:]+noise(4,4,1,2.2,1,8)*2.2); cr=ss(1.75,2.5,warp(noise(5,1.2,1,30,14),w,0)); worn=noise(6,2.6); h=g*.34+f*.22+ring*.2-cr*3.
    c=mix([.115,.074,.046],[.27,.195,.135],ss(-1.6,1.7,g*.6+ring*.55+f*.35)); c=mix(c,[.25,.235,.21],ss(-.1,1.9,worn)*.6); c=mix(c,[.018,.012,.009],cr*.9); save('wood',c,h,.62+.12*ss(-1,1,worn)+.1*cr,.9,.35)
def plaster():
    a=noise(11,2.4); s=noise(12,.4,1,1,60); b=noise(13,1.6,1,1,8); st=np.zeros((N,N),np.float32); im=Image.new('L',(N*3,N*3)); d=ImageDraw.Draw(im); r=np.random.default_rng(14)
    for _ in range(1500):
        x,y,t,l=r.random()*N,r.random()*N,r.random()*6.3,6+r.random()*26
        for i in range(3):
            for j in range(3): d.line([x+i*N,y+j*N,x+i*N+np.cos(t)*l,y+j*N+np.sin(t)*l],fill=int(120+r.random()*130),width=1)
    st=np.asarray(im,np.float32)[N:2*N,N:2*N]/255; h=b*.45+s*.42+st*1.3; c=mix([.36,.26,.155],[.52,.40,.255],ss(-1.8,1.8,a+s*.5)); c=mix(c,[.62,.5,.32],st*.6); c=mix(c,[.2,.15,.1],ss(.9,2.4,noise(15,2.8,1.6,.6))*.6); save('plaster',c,h,np.full((N,N),.93),.62,.2)
def thatch():
    w=noise(21,4,1,1.5,1,9)*10; f=warp(noise(22,.7,1,60,26),w,0); g=warp(noise(23,1.3,1,26,4),w,0); t=noise(24,2.5); h=f*.6+g*.5; c=mix([.055,.043,.03],[.36,.285,.18],ss(-1.7,2.1,f*.85+g*.6)); c=mix(c,[.12,.115,.095],ss(-.3,1.6,t)*.6); c=mix(c,[.075,.105,.035],ss(1.,2.1,noise(25,2.2,1,1.5))*.65); save('thatch',c,h,np.full((N,N),.9),1.5,.4)
def stone():
    a=noise(31,2.3); b=noise(32,1.7,1,1,10); s=noise(33,.35,1,1,90); d1,_,_=cells(34,900); pit=ss(.011,.004,d1)*ss(0,1,noise(35,2)); h=a*1.1+b*.75+s*.16-pit*2.2; c=mix([.125,.125,.12],[.27,.265,.25],ss(-2,2,a*.6+b*.6+s*.6)); c=mix(c,[.3,.27,.215],ss(.5,2,noise(36,2.4))*.55); c=mix(c,[.055,.075,.028],ss(.95,1.7,noise(37,2.1)+b*.35)*.8); c=mix(c,[.42,.43,.39],ss(1.9,2.4,noise(38,1.3,1,1,14))*.6); c*=(1-.5*pit)[...,None]; save('stone',c,h,.6+.14*ss(-1,1.5,b),.75,.3)
def soil():
    a=noise(41,2.2); b=noise(42,1.3,1,1,12); s=noise(43,.4,1,1,80); d1,d2,k=cells(44,2600); peb=ss(.0,.006,d2-d1-.003)*(k>.86)*np.sqrt(np.clip(1-(d1/.012)**2,0,1)); h=a*.8+b*.8+s*.35+peb*3; c=mix([.045,.03,.02],[.135,.095,.06],ss(-2,2,a*.5+b*.6+s*.5)); c=mix(c,mix([.075,.066,.055],[.15,.138,.12],(k-.86)/.14),ss(.2,.5,peb)); im=Image.new('L',(N*3,N*3)); d=ImageDraw.Draw(im); r=np.random.default_rng(45)
    for _ in range(2600):
        x,y,t,l=r.random()*N,r.random()*N,r.random()*6.3,8+r.random()*30; v=int(90+r.random()*165)
        for i in range(3):
            for j in range(3): d.line([x+i*N,y+j*N,x+i*N+np.cos(t)*l,y+j*N+np.sin(t)*l],fill=v,width=1+(l>28))
    st=np.asarray(im,np.float32)[N:2*N,N:2*N]/255; c=mix(c,[.2,.105,.05],st*.75); save('soil',c,h+st*1.6,.82-.1*peb,.8,.35)
def moss():
    a=noise(51,2.); b=noise(52,1.1,1,1,18); s=noise(53,.2,1,1,110); d1,d2,k=cells(54,7000); h=a*.9+b*.8+s*.4+np.sqrt(np.clip(1-(d1/.009)**2,0,1))*1.4; c=mix([.022,.034,.009],[.125,.165,.036],ss(-1.7,2.1,b*.6+s*.5+a*.3+h*.1)); c=mix(c,[.17,.15,.05],ss(.8,2.2,noise(55,2.2))*.55); save('moss',c,h,np.full((N,N),.93),.95,.45)
def bark():
    w=noise(61,3.6,1,1.4,1,10)*16; g=warp(noise(62,1.6,1,17,5),w,0); f=warp(noise(63,.8,1,50,30),w,0); r1=1-np.abs(warp(noise(64,1.8,1,13,7),w,0)); r2=ss(-.9,.75,r1); h=r2*2.3+g*.5+f*.42; c=mix([.03,.02,.015],[.205,.13,.088],ss(-.1,2.5,h*.75+f*.25)); c=mix(c,[.19,.175,.155],ss(.1,1.6,noise(65,2.4,1,1.6)+f*.3)*.55); c=mix(c,[.06,.085,.028],ss(.9,1.9,noise(66,2.1,1,1.3))*.6); save('bark',c,h,np.full((N,N),.88),1.5,.4)
def cloth():
    y,x=np.mgrid[:N,:N]; wv=np.sin(x/N*2*np.pi*170)*np.sin(y/N*2*np.pi*170); a=noise(71,2.2); s=noise(72,.5,1,1,70); h=wv*.5+s*.6; c=np.ones((N,N,3),np.float32)*(.72+.13*ss(-1.5,1.5,s)+.07*ss(-1.5,1.5,a)+.05*wv)[...,None]; save('cloth',c,h,np.full((N,N),.96),.5,.12)
def paper():
    im=Image.new('L',(N*3,N*3)); d=ImageDraw.Draw(im); r=np.random.default_rng(81)
    for _ in range(1300):
        x,y,t,l=r.random()*N,r.random()*N,r.random()*6.3,30+r.random()*110; p=[]
        for q in range(7): p.append((np.cos(t)*l*q/6,np.sin(t)*l*q/6)); t+=(r.random()-.5)*.35
        for i in range(3):
            for j in range(3): d.line([(x+i*N+u,y+j*N+v) for u,v in p],fill=int(80+r.random()*140),width=1)
    st=gf(np.asarray(im,np.float32),.7)[N:2*N,N:2*N]/255; c=np.ones((N,N,3),np.float32)*[.8,.74,.62]*(.9+.05*np.clip(noise(82,2.2),-2,2)-.2*st)[...,None]; save('paper',c,st,np.full((N,N),.9),.6)
FONT='/System/Library/Fonts/ヒラギノ明朝 ProN.ttc'
def words():
    f=lambda z:ImageFont.truetype(FONT,z,index=1);fib=noise(91,.8,1,1,40)
    def out(n,im): a=np.asarray(im,np.float32)/255;Image.fromarray((np.clip(a*(1+.05*fib[:a.shape[0],:a.shape[1],None]),0,1)*255).astype(np.uint8)).save(f'{OUT}{n}_c.webp',quality=90)
    im=Image.new('RGB',(1024,1024),(38,55,92));d=ImageDraw.Draw(im)
    for i,t in enumerate('お休み処'): L=Image.new('L',(256,256));ImageDraw.Draw(L).text((128,124),t,fill=235,font=f(172),anchor='mm');L=L.resize((256,430));im.paste((226,218,198),(i*256,300),L)
    out('noren',im);im=Image.new('RGB',(1024,512),(236,222,190));d=ImageDraw.Draw(im)
    for x in (256,768):
        L=Image.new('L',(300,300));ImageDraw.Draw(L).text((150,146),'茶',fill=245,font=f(270),anchor='mm');L=L.resize((210,330));im.paste((26,18,16),(x-105,92),L)
    for y in range(0,512,12): d.line([0,y,1024,y],fill=(196,176,136),width=1)
    out('lamp',im);im=Image.new('L',(256,1024));d=ImageDraw.Draw(im)
    for i,t in enumerate('箱根八里'): d.text((128,140+i*245),t,fill=255,font=f(215),anchor='mm')
    im.save(OUT+'sign_a.png')
def spray():
    """杉の枝先: 透ける絵"""
    r=np.random.default_rng(95);S=2;im=Image.new('RGBA',(N*S,N*S),(40,52,30,0));d=ImageDraw.Draw(im)
    def rope(x,y,a,L,z,bend):
        """細い葉が密に付いた一本の小枝。先へ細る"""
        n=int(L/(2.2*S))
        for q in range(n):
            t=q/n;b=a+bend*t;x+=np.cos(b)*2.2*S;y+=np.sin(b)*2.2*S
            for sg in (-1,1): c=b+sg*(.42+.3*r.random());l=(7+6*r.random())*S*(1-.65*t**2);g=z*(.6+.55*r.random()+.25*t);d.line([x,y,x+np.cos(c)*l,y+np.sin(c)*l],fill=(int(58*g),int(80*g),int(40*g),255),width=2*S)
    def tw(x,y,a,L,lv):
        sp=(27 if lv else 17)*S;n=max(2,int(L/sp));bend=(r.random()-.5)*.5
        for q in range(n):
            t=(q+.6*r.random())/n;b=a+bend*t;x+=np.cos(b)*L/n;y+=np.sin(b)*L/n;sg=1 if q%2 else -1;c=b+sg*(.65+.35*r.random());l=L*(.62 if lv else .55)*(1-.8*t)*(.6+.55*r.random())+12*S
            d.line([x,y,x-np.cos(b)*L/n,y-np.sin(b)*L/n],fill=(66,50,34,255),width=(3 if lv else 2)*S)
            if lv and l>70*S: tw(x,y,c,l,0)
            else: rope(x,y,c,l,.7+.5*r.random(),-sg*.5*r.random())
        rope(x,y,a+bend,L*.2+20*S,1.1,0)
    tw(N*S*.02,N*S*.5,0,N*S*.9,1);im=im.resize((N,N),Image.LANCZOS);a=np.asarray(im).copy();al=a[...,3:]/255.;c=a[...,:3]*al;w=al.copy()
    for s in (3,9,27): c=c+gf(a[...,:3]*al,(s,s,0))*(1-np.clip(w,0,1));w=w+gf(al,(s,s,0))*(1-np.clip(w,0,1))
    a[...,:3]=np.clip(c/np.maximum(w,1e-3),0,255);Image.fromarray(a).save(OUT+'spray_c.webp',quality=86,alpha_quality=90)
    # 遠くの杉: 枝先を重ねて一本に
    im=Image.fromarray(a);T=Image.new('RGBA',(1024,1024),(30,38,26,0))
    for v in range(2):
        X0=256+v*512;ImageDraw.Draw(T).polygon([(X0-13,1024),(X0+13,1024),(X0+3,60),(X0-3,60)],fill=(62,45,34,255))
        for y in np.linspace(860,20,120): t=1-y/1024;w=int((40+190*(1-t)**.75)*(.65+.5*r.random()));q=im.resize((w,int(w*.62)),Image.LANCZOS);q=q.rotate(-18-14*r.random(),expand=True,resample=Image.BICUBIC);q=q if r.random()<.5 else q.transpose(Image.FLIP_LEFT_RIGHT);k=np.asarray(q).copy();k[...,:3]=np.clip(k[...,:3]*(.5+.65*r.random()),0,255);q=Image.fromarray(k);sd=k is not None and (np.asarray(q)[:,:q.width//2,3].sum()>np.asarray(q)[:,q.width//2:,3].sum());T.alpha_composite(q,(int(np.clip(X0-(q.width*.14 if sd else q.width*.86),v*512,v*512+512-q.width)),int(min(y,1023-q.height))))
    a=np.asarray(T).copy();al=a[...,3:]/255.;c=a[...,:3]*al;w=al.copy()
    for s in (3,9,27): c=c+gf(a[...,:3]*al,(s,s,0))*(1-np.clip(w,0,1));w=w+gf(al,(s,s,0))*(1-np.clip(w,0,1))
    a[...,:3]=np.clip(c/np.maximum(w,1e-3),0,255);Image.fromarray(a).save(OUT+'sugi_c.webp',quality=86,alpha_quality=90)
if __name__=='__main__':
    import sys
    for f in (sys.argv[1:] or 'wood plaster thatch stone soil moss bark cloth paper words spray'.split()): globals()[f]()
    T='wood plaster thatch stone soil moss bark cloth paper'.split(); S=Image.new('RGB',(1500,680))
    for i,t in enumerate(T): S.paste(Image.open(f'{OUT}{t}_c.webp').resize((512,512)).crop((0,0,300,340)),((i%5)*300,(i//5)*340))
    S.save('out/tex.png')
