// 看板娘: 骨・表情・髪の揺れは three-vrm, 塗りは茶屋の光(空・夕日・灯り)を受けるアニメ調の陰影
import * as THREE from "three";
import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";
import {VRMLoaderPlugin} from "@pixiv/three-vrm";
import {COMMON} from "./shade.js";
const SCALE = 1.1, clamp = (x,a=0,b=1) => Math.min(b,Math.max(a,x)), sm = (a,b,x) => { x = clamp((x-a)/(b-a)); return x*x*(3-2*x); };

// 頂点: 骨と表情を当ててから, 呼吸とわずかな揺れを全体に同じ式で足す(服と体がずれない)
const VERT = `out vec3 P, N; out vec2 U; out vec4 K; out float H; uniform vec4 stand; uniform float breath, sway, line, deep;
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
void main(){ vec3 transformed = position, objectNormal = normal;
#include <morphtarget_vertex>
#include <skinbase_vertex>
#include <skinnormal_vertex>
#include <skinning_vertex>
 P = (modelMatrix*vec4(transformed,1.)).xyz; N = normalize(mat3(modelMatrix)*objectNormal); U = uv; K = color; float h = (P.z-stand.z)/stand.w; H = h;
 P.z += breath*.0032*smoothstep(.86,1.08,h); P.y -= breath*.0028*exp(-pow((h-1.02)/.085,2.))*smoothstep(.02,-.08,P.y-stand.y); P.x += sway*h*h*.010; P.y += sway*sway*h*h*.004;
 if (line>0.){ float d = distance(P,cameraPosition); P += N*line*clamp(d*.55,.35,1.25)+normalize(P-cameraPosition)*deep; }
 gl_Position = projectionMatrix*viewMatrix*vec4(P,1.);
 if (line>0.) gl_Position.z += .00004*gl_Position.w; }`;
const FRAG = COMMON+`in vec3 P, N; in vec2 U; in vec4 K; in float H; out vec4 o; uniform sampler2D map, sunMap; uniform vec4 stand; uniform vec3 tint, cube[30], face3; uniform vec4 lampV[5]; uniform vec2 lampV2[5]; uniform float sunK, lampK, clipZ, line, mask, glint; uniform int part;
// 立つ場所で測った, 向きごとの回り込みの光 (x=空 y=夕日の照り返し z=灯りの照り返し)
vec3 around(vec3 n, float h){ float f = h<.45?(h-.12)/.33:h<.8?1.+(h-.45)/.35:h<1.1?2.+(h-.8)/.3:3.+(h-1.1)/.3; f = clamp(f,0.,3.999); int i = int(f); f -= float(i); vec3 q = n*n; ivec3 s = ivec3(n.x>0.?0:1,n.y>0.?2:3,n.z>0.?4:5); 
  vec3 a = cube[i*6+s.x]*q.x+cube[i*6+s.y]*q.y+cube[i*6+s.z]*q.z, b = cube[i*6+6+s.x]*q.x+cube[i*6+6+s.y]*q.y+cube[i*6+6+s.z]*q.z; return mix(a,b,f); }
void main(){ if (P.z<clipZ) discard; if (mask>.5){ o = vec4(1.); return; } bool front = gl_FrontFacing!=(clipZ>-50.); if (line>0.&&front) discard;
  vec4 t = texture(map,U); if (part==5){ t.a = (t.a-.5)/max(fwidth(t.a),1e-3)+.5; if (t.a<.05) discard; } o.a = part==6||part==7||part==5||part==4?clamp(t.a,0.,1.):1.; if (part==4&&t.a<.4) discard;
  vec3 V = normalize(eye-P), n = normalize(N); if (!front) n = -n; float spec = 0., ao = K.a; vec3 kc = K.rgb; bool lin = false; if (part==2&&K.r>.99&&K.g>.99){ lin = K.b>.5; kc = vec3(1.); } vec3 al = t.rgb*kc*kc*tint; if (part==3||part==5){ spec = t.g; al = tint*mix(.42,1.12,t.r)*K.rgb; }
  if (part==2&&!front){ if (lin) al = vec3(.36,.035,.038); ao *= .7; }
  vec3 nf = part==1||part==4||part==6||part==7?normalize(mix(n,face3,part==1?.72:.92)):n; float h = H;
  // 回り込みの光はやわらかく, 直接の光は二段に分ける
  vec3 w = around(normalize(nf+vec3(0.,-.25,.35)),h), amb = skyT*w.x+sunT*w.y+lampT*w.z; vec3 dir = vec3(0.), back = vec3(0.); float soft = part==0||part==1?.16:.10;
  float sv = texture(sunMap,vec2((P.x-stand.x)/.6+.5,h*stand.w/1.6)).r; float nl = dot(nf,sunD); dir += sunT*sunK*sv*smoothstep(.02,.02+soft,nl-(1.-ao)*.35)*(.62+.38*max(nl,0.));
  float f = clamp(h/.36,0.,3.999); vec4 lv = mix(lampV[int(f)],lampV[int(f)+1],fract(f)); vec2 l2 = mix(lampV2[int(f)],lampV2[int(f)+1],fract(f));
  for (int i=0;i<6;i++){ vec3 d = LP[i].xyz-P; float q = dot(d,d)+.02; vec3 l = d*inversesqrt(q); float v = i<4?lv[i]:l2[i-4], e = LP[i].w*fl[i]*lampK/q*v, c = dot(nf,l); dir += lampT*e*smoothstep(-.05,.05+soft*1.6,c-(1.-ao)*.3)*(.55+.45*max(c,0.)); back += lampT*e*max(dot(-V,l),0.); }
  vec3 shade = part==0||part==1?vec3(1.06,.90,.86):part==3||part==5?vec3(.95,.88,.94):vec3(1.,.93,.92); float a2 = mix(.38,1.,smoothstep(.15,.95,ao));
  vec3 irr = amb*shade*a2*1.06+dir; float nv = max(dot(n,V),0.), rim = pow(1.-nv,3.5); vec3 c = al*irr;
  // 縁の光: 空と, うしろの座敷の灯り
  if (part<4||part==5) c += (al*.6+.10)*rim*(amb*.55+back*1.5+sunT*sunK*sv*.35*smoothstep(-.35,.25,dot(n,sunD)))*a2;
  if (part==3) c += spec*(al*1.4+.05)*(amb*.9+dir*.45)*smoothstep(.25,.7,nv);
  if (part==7) c = t.rgb*(irr*1.15+.004); if (part==4) c = al*(irr*.72+amb*.45);
  if (line>0.) c = mix(al,vec3(.10,.03,.02),.35)*irr*.16;
  o.rgb = fog(max(c,0.),P); }`;
// 部位: 0 肌 1 顔 2 布 3 髪 4 瞳 5 後ろ髪 6 線(まゆ・まつげ) 7 瞳の光
const LOOK = {skin:[0,[.80,.71,.67]],face:[1,[.80,.71,.67]],mouth:[1,[.9,.8,.8]],white:[4,[.88,.88,.90]],iris:[4,[1.1,1.1,1.1]],high:[7,[1,1,1]],line:[6,[.060,.022,.022]],lash:[6,[.060,.022,.022]],brow:[6,[.075,.038,.032]],hair:[3,[.066,.033,.029]],hairback:[5,[.056,.028,.025]],kimono:[2,[.76,.76,.76]],obi:[2,[.82,.80,.80]],apron:[2,[.82,.82,.82]],plain:[2,[.80,.80,.80]]};

export async function girl(G, scene, noRefl, calm){
  const at = f => new URL("girl/"+f,import.meta.url).href, get = async f => { const r = await fetch(at(f)); if (!r.ok) throw new Error(f); return r; };
  const loader = new GLTFLoader(); loader.register(p => new VRMLoaderPlugin(p));
  const [gltf,light,mo,bin] = await Promise.all([loader.loadAsync(at("girl.glb")),get("light.json").then(r => r.json()),get("motion.json").then(r => r.json()),get("sleeve.bin").then(r => r.arrayBuffer())]);
  const vrm = gltf.userData.vrm, root = new THREE.Group(), body = new THREE.Group(), [x0,y0,z0] = light.at;
  vrm.humanoid.autoUpdateHumanBones = false; root.position.set(x0,y0,z0-.007*SCALE); root.scale.setScalar(SCALE);
  body.matrixAutoUpdate = false; body.matrix.set(-1,0,0,0, 0,0,1,0, 0,1,0,0, 0,0,0,1); body.matrixWorldNeedsUpdate = true; body.add(vrm.scene); root.add(body); scene.add(root);

  const sunTex = new THREE.DataTexture(new Uint8Array(light.sun.v),light.sun.x[2],light.sun.z[2],THREE.RedFormat); sunTex.minFilter = sunTex.magFilter = THREE.LinearFilter; sunTex.unpackAlignment = 1; sunTex.needsUpdate = true;
  const own = {stand:{value:new THREE.Vector4(x0,y0,root.position.z,SCALE)},breath:{value:0},sway:{value:0},mask:{value:0},face3:{value:new THREE.Vector3(0,-1,0)},sunMap:{value:sunTex},sunK:{value:light.sunK},lampK:{value:light.lampK},cube:{value:light.cube.flat().map(c => new THREE.Vector3(...c))},lampV:{value:light.lamp.map(l => new THREE.Vector4(...l.slice(0,4)))},lampV2:{value:light.lamp.map(l => new THREE.Vector2(l[4],l[5]))}};
  const mats = {}, tex = {}, outlines = [];
  const mat = (name,line=0) => { const k = name+line; if (mats[k]) return mats[k]; const [part,tint] = LOOK[name], blend = part===6||part===7; const m = new THREE.ShaderMaterial({glslVersion:THREE.GLSL3,vertexShader:VERT,fragmentShader:FRAG,vertexColors:true,side:THREE.DoubleSide,transparent:blend,depthWrite:!blend,alphaToCoverage:part===5&&!line,uniforms:{...G,...own,map:{value:tex[name]},tint:{value:new THREE.Vector3(...tint)},part:{value:part},line:{value:line},deep:{value:part===3?.022:.002}}}); m.name = k; return mats[k] = m; };
  const meshes = []; vrm.scene.traverse(o => { if (o.isMesh) meshes.push(o); });
  const edge = (o,name) => { if (["skin","face","hair","kimono","obi","apron","plain"].includes(name)){ const e = o.isSkinnedMesh?new THREE.SkinnedMesh(o.geometry,mat(name,.0011)):new THREE.Mesh(o.geometry,mat(name,.0011)); if (o.isSkinnedMesh) e.bind(o.skeleton,o.bindMatrix); if (o.morphTargetInfluences) e.morphTargetInfluences = o.morphTargetInfluences; e.frustumCulled = false; o.parent.add(e); outlines.push(e); noRefl.push(e); } };
  for (const o of meshes){ const name = [].concat(o.material)[0].name.replace(/ \(Outline\)$/,""); tex[name] ||= [].concat(o.material)[0].map; if (tex[name]) tex[name].anisotropy = 8; o.material = mat(name); o.frustumCulled = false; if (LOOK[name][0]>=6) o.renderOrder = name==="high"?4:3; edge(o,name); }

  // ---- 袖: 布の計算で作ったこま送り
  let off = 0; const sleeves = mo.parts.map(p => { const n = p.frames*p.n*p.m*3, a = new Uint16Array(bin,off,n); off += Math.ceil(n*2/4)*4; return {...p,a}; }), span = mo.hi.map((h,i) => (h-mo.lo[i])/65535);
  for (const s of sleeves){ const c = s.n*s.m, ao = new Uint8Array(bin,off,c); off += c; const g = new THREE.BufferGeometry(), uv = new Float32Array(c*2), col = new Uint8Array(c*4).fill(255), ix = []; s.hang = new Float32Array(c);
    for (let i=0;i<s.n;i++) for (let j=0;j<s.m;j++){ const k = i*s.m+j, d = Math.min(j,s.m-j)*2*s.uvh/s.m; uv[k*2] = i*s.uvw/(s.n-1)/.045; uv[k*2+1] = (d+(j>s.m/2?.03:0))/.045; col[k*4+3] = ao[k]; col[k*4+2] = i>s.n-7?255:0; s.hang[k] = Math.pow(d/s.uvh,2)*(i/(s.n-1)); if (i<s.n-1){ const b = i*s.m+(j+1)%s.m, q = [k,b,b+s.m,k,b+s.m,k+s.m]; ix.push(...(s.rev?q.reverse():q)); } }
    s.pos = new Float32Array(c*3); s.nor = new Float32Array(c*3); g.setAttribute("position",new THREE.BufferAttribute(s.pos,3).setUsage(THREE.DynamicDrawUsage)); g.setAttribute("normal",new THREE.BufferAttribute(s.nor,3).setUsage(THREE.DynamicDrawUsage)); g.setAttribute("uv",new THREE.BufferAttribute(uv,2)); g.setAttribute("color",new THREE.BufferAttribute(col,4,true)); g.setIndex(ix); s.g = g; const me = new THREE.Mesh(g,mat("kimono")); me.frustumCulled = false; me.name = "sleeve"+s.side; root.add(me); edge(me,"kimono"); }
  function drape(s,f,wind){ f = clamp(f,0,s.frames-1); const i0 = Math.min(s.frames-1,Math.floor(f)), i1 = Math.min(s.frames-1,i0+1), k = f-i0, c = s.n*s.m, A = i0*c*3, B = i1*c*3, p = s.pos, q = s.nor, a = s.a;
    for (let i=0;i<c*3;i++) p[i] = mo.lo[i%3]+(a[A+i]+(a[B+i]-a[A+i])*k)*span[i%3]; for (let i=0;i<c;i++){ p[i*3] += wind*s.hang[i]; p[i*3+1] += wind*.6*s.hang[i]; }
    const sg = s.rev?-1:1, m = s.m; for (let i=0;i<s.n;i++) for (let j=0;j<m;j++){ const u0 = (Math.max(0,i-1)*m+j)*3, u1 = (Math.min(s.n-1,i+1)*m+j)*3, v0 = (i*m+(j+m-1)%m)*3, v1 = (i*m+(j+1)%m)*3, ax = p[v1]-p[v0], ay = p[v1+1]-p[v0+1], az = p[v1+2]-p[v0+2], bx = p[u1]-p[u0], by = p[u1+1]-p[u0+1], bz = p[u1+2]-p[u0+2]; let x = ay*bz-az*by, y = az*bx-ax*bz, z = ax*by-ay*bx; const l = sg/(Math.hypot(x,y,z)||1), t = (i*m+j)*3; q[t] = x*l; q[t+1] = y*l; q[t+2] = z*l; } s.g.attributes.position.needsUpdate = s.g.attributes.normal.needsUpdate = true; }

  // ---- 腕の動き
  const node = n => vrm.scene.getObjectByName(n), clip = Object.entries(mo.clip).map(([n,q]) => ({o:node(n),q})), qa = new THREE.Quaternion(), qb = new THREE.Quaternion(), last = mo.parts[1].frames-1;
  function arm(f){ const i = Math.floor(clamp(f,0,last)), j = Math.min(last,i+1); for (const c of clip){ qa.fromArray(c.q,i*4); qb.fromArray(c.q,j*4); c.o.quaternion.copy(qa.slerp(qb,f-i)); } }
  const neck = node("J_Bip_C_Neck"), head = node("J_Bip_C_Head"), nq = neck.quaternion.clone(), hq = head.quaternion.clone(), eu = new THREE.Euler(0,0,0,"YXZ"), v = new THREE.Vector3(), aim = new THREE.Object3D(); scene.add(aim); if (vrm.lookAt) vrm.lookAt.target = aim;
  const E = vrm.expressionManager, joints = [...(vrm.springBoneManager?.joints||[])]; let yaw = 0, pitch = 0, waveAt = -1, frame = 0, smile = 0, blink = 2.2, bt = -1, winked = 0, t = 0;

  // 夕日の影: 光の側から見た形を一枚に描き, 茶屋の側の質感で使う
  const sunRT = new THREE.WebGLRenderTarget(256,512,{generateMipmaps:true,minFilter:THREE.LinearMipmapLinearFilter}), D = G.sunD.value, sunCam = new THREE.OrthographicCamera(-.55,.55,1.75,-.45,.1,8); sunCam.up.set(0,0,1); sunCam.position.set(x0,y0,z0).addScaledVector(D,4); sunCam.lookAt(x0,y0,z0); G.girlSun.value = sunRT.texture;
  function shadow(r){ if (G.sunT.value.x<=0) return; const hid = outlines.filter(o => o.visible); hid.forEach(o => o.visible = false); own.mask.value = 1; const c = G.clipZ.value; G.clipZ.value = -99; r.setRenderTarget(sunRT); r.clear(); scene.updateMatrixWorld(); r.render(root,sunCam); own.mask.value = 0; G.clipZ.value = c; hid.forEach(o => o.visible = true); }

  function face(dt,cam){ const h = 1.27*SCALE; v.set(cam.position.x-x0,cam.position.y-y0,cam.position.z-(z0+h)); const d = Math.hypot(v.x,v.y); let ya = Math.atan2(v.x,-v.y), pi = Math.atan2(v.z,d); const far = Math.abs(ya)>1.75; if (far){ ya = 0; pi = 0; } const k = calm&&dt===0?1:1-Math.exp(-dt*4.5); yaw += (clamp(ya,-.95,.95)*.62-yaw)*k; pitch += (clamp(pi,-.5,.45)*.55-pitch)*k;
    // z上で左(+x)を向くのは, 元の座標では y軸まわりの +
    eu.set(-pitch*.4,yaw*.38,0); neck.quaternion.copy(nq).multiply(qa.setFromEuler(eu)); eu.set(-pitch*.6,yaw*.62,.035*Math.sin(t*.5)*(calm?0:1)+smile*.05); head.quaternion.copy(hq).multiply(qa.setFromEuler(eu));
    if (far) aim.position.set(x0+Math.sin(yaw)*3,y0-Math.cos(yaw)*3,z0+h); else aim.position.copy(cam.position); own.face3.value.set(Math.sin(yaw)*.95,-Math.cos(yaw)*.95,.12+pitch*.5).normalize(); }
  function update(dt,cam){ if (calm) dt = 0; t += dt; const wind = calm?0:.5+.5*Math.sin(t*.63)*Math.sin(t*.27+1);
    if (waveAt>=0&&!calm){ waveAt += dt; frame = waveAt*mo.fps; if (frame>=last){ frame = 0; waveAt = -1; } arm(frame); }
    if (calm&&waveAt>=0&&performance.now()-waveAt>3200) waveAt = -1;
    smile = calm?+(waveAt>=0):smile+((waveAt>=0&&waveAt<3.1?1:0)-smile)*(1-Math.exp(-dt*7));
    if (!calm){ blink -= dt; if (blink<0&&bt<0) bt = 0; if (bt>=0){ bt += dt; winked = sm(0,.07,bt)*(1-sm(.10,.22,bt)); if (bt>.22){ bt = -1; winked = 0; blink = Math.random()<.18?.12:2+Math.random()*3.6; } } }
    E.setValue("relaxed",smile*.85); E.setValue("aa",smile*.13); E.setValue("blink",winked*(1-smile*.2));
    own.breath.value = calm?0:.5+.5*Math.sin(t*1.55); own.sway.value = calm?0:Math.sin(t*.47)*.5+Math.sin(t*.29+2)*.5; face(dt,cam);
    for (const j of joints){ j.settings.gravityPower = calm?0:.012+.05*wind; j.settings.gravityDir.set(Math.sin(t*1.1)*.7,-.2,Math.cos(t*.8)*.7).normalize(); }
    drape(sleeves[0],0,calm?0:.004*Math.sin(t*1.2)*wind); drape(sleeves[1],frame,frame||calm?0:.004*Math.sin(t*1.2)*wind); vrm.update(dt); }
  function wave(){ if (waveAt<0) waveAt = calm?performance.now():0; }
  arm(0); drape(sleeves[0],0,0); drape(sleeves[1],0,0); root.updateMatrixWorld(true); vrm.springBoneManager?.setInitState?.(); vrm.springBoneManager?.reset(); G.girlP.value.set(x0,y0,z0,1);
  return {root,vrm,update,wave,shadow,outlines,own,at:[x0,y0,z0],seek:f => { frame = f; waveAt = f>0?f/mo.fps:-1; smile = f>0?1:0; arm(f); }};
}
