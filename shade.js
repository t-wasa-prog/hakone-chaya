// 質感: 焼き付けた三つの光(空・夕日・灯り)を時刻の色で混ぜ, 反射と霧をその場で足す
export const LAMPS = [[-1.62,-.42,1.78,9],[-2.55,-1.7,.62,7],[4.15,-1.75,.62,7],[-.05,1.55,1.55,20],[2.1,1.2,1.35,24],[-2.32,1.75,.3,8]];
export const COMMON = `precision highp float; precision highp int;
uniform vec3 skyT, sunT, lampT, fogC, fogW, eye, sunD; uniform float fogK, time, E[3], fl[6];
const vec4 LP[6] = vec4[6](${LAMPS.map(l => `vec4(${l.map(v => v.toFixed(3)).join(",")})`).join(",")});
float h1(vec2 p){ p = fract(p*vec2(.1031,.1030)); p += dot(p,p.yx+33.33); return fract((p.x+p.y)*p.x); }
float ns(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f); return mix(mix(h1(i),h1(i+vec2(1,0)),f.x),mix(h1(i+vec2(0,1)),h1(i+1.),f.x),f.y); }
float fb(vec2 p){ return ns(p)*.53+ns(p*2.03+7.)*.27+ns(p*4.1+3.)*.13+ns(p*8.3)*.07; }
vec3 fog(vec3 c, vec3 P){ vec3 d = P-eye; float l = length(d), a = 1.-exp(-pow(l*fogK,1.35)*mix(1.25,.55,clamp(P.z/9.,0.,1.))); float s = pow(max(dot(d/l,sunD),0.),6.); return mix(c,fogC+fogW*s,a); }`;
export const VS = `precision highp float; in vec4 position, normal, color; in vec2 uv; 
#ifdef PLANT
in vec4 light; out vec4 vl;
#else
in vec2 lm; out vec2 vl;
#endif
uniform vec3 lo, span; uniform float us; uniform mat4 viewMatrix, projectionMatrix; uniform float time; out vec3 P, N; out vec2 U; out vec4 C;
void main(){ P = lo+position.xyz*span; N = normal.xyz; U = uv*us; C = color; vl = 
#ifdef PLANT
 light; float h = color.a; P.xy += vec2(sin(time*1.3+P.x*1.7+P.y*.9),cos(time*1.1+P.y*1.9))*h*h*.05;
#else
 lm;
#endif
 gl_Position = projectionMatrix*viewMatrix*vec4(P,1.); }`;
export const FS = COMMON+`
in vec3 P, N; in vec2 U; in vec4 C; out vec4 o;
#ifdef PLANT
in vec4 vl;
#else
in vec2 vl; uniform sampler2D l0, l1, l2;
#endif
uniform sampler2D map, nmap, map2, nmap2, refl; uniform samplerCube env; uniform float rough, metal, clipZ, wet; uniform vec2 res; uniform int kind;
float D(float nh, float a){ a *= a; float d = nh*nh*(a-1.)+1.; return a/(3.1416*d*d); }
#ifndef PLANT
// 看板娘が落とす影: 足元の接地, 夕日の影(光の側から描いた形), 提灯の影
uniform vec4 girlP; uniform sampler2D girlSun;
float capsule(vec3 p, vec3 l){ vec3 a = girlP.xyz+vec3(0.,0.,.12), d = l-p; float best = 1.; for (int i=0;i<3;i++){ vec3 c = a+vec3(0.,0.,.32+.44*float(i)); float t = clamp(dot(c-p,d)/dot(d,d),0.,1.), r = i==2?.13:.15; vec3 q = p+d*t-c; q.z *= .62; best = min(best,mix(1.,smoothstep(r*.55,r*(1.25+1.2*t),length(q)),smoothstep(.0,.08,t))); } return best; }
vec3 girlShade(vec3 p, vec3 n){ vec3 k = vec3(1.), r = p-girlP.xyz; float d2 = dot(r.xy,r.xy); if (d2>12.) return k;
  float low = exp(-max(r.z,0.)*7.); vec2 e = r.xy/vec2(.27,.22); float wide = 1.-.68*exp(-dot(e,e))*low; vec2 f = vec2(abs(r.x)-.044,r.y+.018)/vec2(.050,.105); float foot = 1.-.88*exp(-pow(dot(f,f),1.6))*low; k *= wide*foot;
  float a = dot(r,sunD); if (a<.12&&sunT.r>0.){ vec3 u = normalize(cross(vec3(0.,0.,1.),sunD)), v = cross(sunD,u); vec2 q = vec2(dot(r,u)/1.1+.5,(dot(r,v)+.45)/2.2); if (q.x>.0&&q.x<1.&&q.y>0.&&q.y<1.) k.g *= 1.-.96*textureLod(girlSun,q,clamp(1.2+log2(1.+max(-a,0.)*2.2),0.,5.)).r*smoothstep(.12,.02,a); }
  float e0 = LP[0].w/(dot(LP[0].xyz-p,LP[0].xyz-p)+.05), all = .0; for (int i=0;i<5;i++) all += LP[i].w/(dot(LP[i].xyz-p,LP[i].xyz-p)+.05)*(i<3?1.:.35); k.b *= 1.-.9*(1.-capsule(p,LP[0].xyz))*e0/all; return k; }
#endif
void main(){ if (P.z<clipZ) discard; vec3 V = normalize(eye-P), n = normalize(N), n0; vec3 al = C.rgb*C.rgb*2.; float r = rough, gap = 0.;
#ifdef PLANT
  if (dot(n,V)<0.) n = -n; n0 = n;
#ifdef SPRAY
  vec4 q = texture(map,U); vec2 dx = dFdx(U*1024.), dy = dFdy(U*1024.); float lod = max(0.,.5*log2(max(dot(dx,dx),dot(dy,dy)))); q.a = mix((q.a-.45)/max(fwidth(q.a),1e-3)+.5,smoothstep(.18,1.05,q.a+(ns(U*150.)-.5)*.75),clamp(lod*.6,0.,1.)); if (q.a<.06) discard; al *= q.rgb*2.1; o.a = min(q.a,1.);
#else
  o.a = 1.;
#endif
  vec3 L = vec3(vl.r,vl.g,vl.b); r = .5;
#else
  n0 = n; o.a = 1.; vec3 L = vec3(texture(l0,vl).r,texture(l1,vl).r,texture(l2,vl).r);
#ifdef MAP
  vec3 tx = texture(map,U).rgb; 
#ifdef NMAP
  vec3 nt = texture(nmap,U).rgb;
#endif
#ifdef GROUND
  float m = smoothstep(.25,.75,C.r*C.r*2.*.72+(nt.b-.5)*.3+(ns(P.xy*9.)-.5)*.35); tx = mix(tx,texture(map2,U*1.3).rgb,m); nt = mix(nt,texture(nmap2,U*1.3).rgb,m); al = tx;
#else
  al *= tx;
#endif
#ifdef NMAP
  { vec3 dp = dFdx(P), dq = dFdy(P); vec2 a = dFdx(U), b = dFdy(U); vec3 p1 = cross(dq,n), p2 = cross(n,dp), T = p1*a.x+p2*b.x, B = p1*a.y+p2*b.y; float k = inversesqrt(max(max(dot(T,T),dot(B,B)),1e-12)); vec2 t = nt.rg*2.-1.; n = normalize(n*sqrt(max(1.-dot(t,t),.04))+(T*t.x+B*t.y)*k); r = nt.b; }
#endif
#endif
#endif
  L = L*L*vec3(E[0],E[1],E[2]); if (kind==5&&P.z>4.6) L *= .22;   // 細い枝は焼き付けの目より細いので控えめに
#ifndef PLANT
  if (girlP.w>.5) L *= girlShade(P,n0);
#endif
  // 濡れ: 石の低い所と目地に水がたまる
  float w = 0.;
#ifdef WET
  { float pd = smoothstep(.40,.66,fb(P.xy*.8+3.)); float open = smoothstep(.03,.12,L.r); w = open*wet*mix(.62,1.,pd)*smoothstep(.2,.75,n0.z); 
#ifdef GROUND
    gap = open*wet*smoothstep(-.026,-.036,P.z)*smoothstep(1.7,1.2,abs(P.y+4.1-.35*sin(P.x*.28+.6))); w = max(w*.55*(1.-C.r),gap); 
#endif
    al *= mix(1.,.5,w); r = mix(r,mix(.34,.1,pd),w); if (gap>0.) r = mix(r,.05,gap); n = normalize(mix(n,n0,w*mix(.35,.8,pd))); if (gap>.5) n = normalize(vec3((ns(P.xy*14.+time*.4)-.5)*.02,(ns(P.xy*14.-time*.3)-.5)*.02,1.)); }
#endif
  // 細かな凹凸へ, 光の来る向きに応じた明暗を付け直す
  vec3 ld = vec3(0.), sp = vec3(0.); float vis = smoothstep(.0006,.008,L.b), a = max(r*r,.006), nv = max(dot(n,V),.02); float f = 0.;
  for (int i=0;i<6;i++){ vec3 d = LP[i].xyz-P; float q = dot(d,d)+.02; vec3 l = d*inversesqrt(q); float e = LP[i].w*fl[i]/q; ld += l*e; f += e; vec3 h = normalize(l+V); sp += lampT*e*.0085*D(max(dot(n,h),0.),max(a,.012))*max(dot(n,l),0.)*vis*(.04+.96*pow(1.-max(dot(h,V),0.),5.)); }
  float flick = 0., fw = 0.; for (int i=0;i<6;i++){ vec3 d = LP[i].xyz-P; float e = LP[i].w/(dot(d,d)+.05); flick += e*fl[i]; fw += e; } ld = normalize(ld+1e-5);
  L.b *= clamp(1.+1.15*(dot(n,ld)-dot(n0,ld)),.15,2.2)*flick/fw; L.g *= clamp(1.+1.5*(dot(n,sunD)-dot(n0,sunD)),.1,2.4); L.r *= clamp(1.+.55*(n.z-n0.z),.4,1.6);
  vec3 irr = skyT*L.r+sunT*L.g+lampT*L.b; 
#ifdef PLANT
  irr += (skyT*L.r+sunT*L.g+lampT*L.b)*.25+skyT*.02; 
#endif
  vec3 c = al*irr*(1.-metal*.8);
  // 映り込み
  vec3 F0 = mix(vec3(.04),vec3(.42,.40,.37),metal), F = F0+(max(vec3(1.-r),F0)-F0)*pow(1.-nv,5.); vec3 R = reflect(-V,n); vec3 ev = textureLod(env,R,sqrt(r)*5.5).rgb*clamp(L.r*1.9,0.,1.)+lampT*L.b*.22; 
#ifdef WET
  if (w>.01){ vec2 s = gl_FragCoord.xy/res; s += n.xy*vec2(.10,.16)*(1.-gap*.8); vec3 pr = textureLod(refl,s,r*7.5).rgb; ev = mix(ev,pr,smoothstep(.15,.6,w)); F *= 1.+w*1.1; }
#endif
  c += ev*F+sp*mix(1.,3.2,metal);
  // 自ら光るもの
  if (kind>0&&kind<5){ float g = 0.; vec3 g3 = lampT; if (kind==1){ for (int i=3;i<5;i++){ vec3 d = LP[i].xyz-P; g += fl[i]*(1.05/(1.+dot(d,d)*1.1)); } g = g*.62+.05; g *= .86+.28*ns(P.xz*3.); } else if (kind==2){ vec3 d = P-LP[0].xyz; g = fl[0]*2.5*exp(-d.z*d.z*26.)+fl[0]*.55; } else if (kind==3){ int i = P.x<0.?1:2; vec3 d = P-LP[i].xyz; g = fl[i]*2.3*exp(-dot(d,d)*13.)+fl[i]*.5; } else if (kind==4){ vec2 q = vec2((P.x+2.32)/.17,(P.z-.1)/.26); if (length(vec2(q.x,max(q.y-.4,0.)/.6))>1.) discard; float z = ns(vec2(q.x*3.,q.y*2.-time*2.6))*ns(vec2(q.x*6.+4.,q.y*3.-time*4.)); g = .95*smoothstep(1.,.25,length(vec2(q.x,max(q.y-.4,0.)/.6)))*smoothstep(1.1,.0,q.y-z*.9)*(.12+z*2.6); g3 = lampT*vec3(1.25,.6,.2); al = vec3(1.); } c = c*(kind==4?0.:.7)+al*g3*g; }
  o.rgb = fog(max(c,0.),P); }`;
export const SKY = COMMON+`in vec2 v; out vec4 o; uniform mat4 inv; uniform vec3 top, mid, hor; uniform float star, glow;
void main(){ vec4 q = inv*vec4(v,1.,1.); vec3 d = normalize(q.xyz/q.w-eye); float z = d.z; vec3 c = mix(hor,mid,smoothstep(-.02,.2,z)); c = mix(c,top,smoothstep(.12,.7,z)); float az = max(dot(normalize(d.xy+1e-5),normalize(sunD.xy)),0.); c += fogW*pow(az,3.)*exp(-max(z,0.)*5.)*glow;
  if (z>.0){ vec2 p = d.xy/(z+.16)*1.1; float n = fb(p*vec2(.8,1.5)+time*.004), m = fb(p*2.6+n*2.); float k = smoothstep(.46,.78,n*.7+m*.35); vec3 cc = mix(mid*1.05+hor*.12,hor*1.15+fogW*glow*(.3+az),smoothstep(.75,.35,m)*exp(-z*1.6)); c = mix(c,cc,k*.75*smoothstep(0.,.12,z)); }
  if (star>0.){ vec2 p = d.xy/(abs(z)+.4)*70.; vec2 i = floor(p); float h = h1(i); c += star*step(.955,h)*smoothstep(.13,.0,length(fract(p)-.5))*vec3(.8,.88,1.)*smoothstep(.08,.35,z)*(.6+.4*sin(time*2.+h*300.))*1.3; }
  // 箱根の山なみ
  float a = atan(d.y,d.x); for (int i=0;i<3;i++){ float f = float(i), h = .17-.045*f; float r = (fb(vec2(a*(2.2+f*1.6)+f*9.,f))*.9+.25*fb(vec2(a*11.+f*3.,2.)))*h-.012*f; float e = smoothstep(.003,-.003,z-r); vec3 mc = mix(fogC*.55+top*.18,fogC,.62-.2*f+.3*smoothstep(r,-.02,z)); c = mix(c,mc,e); } o = vec4(c,1.); }`;
export const FAR = { vs:COMMON.replace("precision highp float; precision highp int;","precision highp float;")+`in vec3 position; in vec4 inst; in vec2 sty; uniform mat4 viewMatrix, projectionMatrix; out vec2 U; out vec3 P; out float s; void main(){ vec2 d = normalize(eye.xy-inst.xy), t = vec2(-d.y,d.x); P = vec3(inst.xy+t*position.x*inst.w*.5,inst.z+position.y*inst.w); U = vec2((position.x*.5+.5)*.5+sty.x*.5,position.y); s = sty.y; gl_Position = projectionMatrix*viewMatrix*vec4(P,1.); }`,
  fs:COMMON+`in vec2 U; in vec3 P; in float s; out vec4 o; uniform sampler2D map; uniform float clipZ; void main(){ if (P.z<clipZ) discard; vec4 q = texture(map,U); vec2 dx = dFdx(U*1024.); q.a *= 1.+max(0.,.5*log2(dot(dx,dx)))*.2; q.a = (q.a-.45)/max(fwidth(q.a),1e-3)+.5; if (q.a<.02) discard; vec3 c = q.rgb*s*(skyT*(.16+.5*U.y*U.y)+sunT*.22*smoothstep(.35,.9,U.y)+lampT*.0); o = vec4(fog(c,P),min(q.a,1.)); }` };
