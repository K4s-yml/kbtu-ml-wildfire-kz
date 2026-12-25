// Сцена: страна из чёрного стекла, тонкие столбы огня, настоящее свечение.
// Один файл и для страницы-прототипа, и для Streamlit. Без React и сборщика.
import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/addons/controls/OrbitControls.js';
import { EffectComposer } from './vendor/addons/postprocessing/EffectComposer.js';
import { RenderPass } from './vendor/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from './vendor/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from './vendor/addons/postprocessing/OutputPass.js';
import { RoomEnvironment } from './vendor/addons/environments/RoomEnvironment.js';

export const THRESHOLDS = [0.0287, 0.1872, 0.3286];
const REPORTED = THRESHOLDS.join();
// пороги приходят от модели вместе с картой; массив меняется на месте, шейдеры читают его как uniform uTh
export const setThresholds = (t) => { if (t?.length === 3) THRESHOLDS.splice(0, 3, ...t); };
export const reported = () => THRESHOLDS.join() === REPORTED;
export const LEVELS = [{ id: 'Low', ru: 'Низкий', color: '#6B6F7A' }, { id: 'Moderate', ru: 'Умеренный', color: '#D99A3D' }, { id: 'High', ru: 'Высокий', color: '#FF7A1F' }, { id: 'Extreme', ru: 'Критический', color: '#FF2E4C' }];
export const levelOf = (p) => (p > THRESHOLDS[2] ? 3 : p > THRESHOLDS[1] ? 2 : p > THRESHOLDS[0] ? 1 : 0);
export const pct = (p) => (p * 100).toLocaleString('ru-RU', { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + ' %';

const KX = Math.cos((48 * Math.PI) / 180), LON0 = 67, LAT0 = 48, HK = 7.6, BG = '#060709';
const X = (lon) => (lon - LON0) * KX, Z = (lat) => -(lat - LAT0);
const CITIES = [['Астана', 51.13, 71.43], ['Алматы', 43.24, 76.92], ['Костанай', 53.21, 63.63], ['Семей', 50.41, 80.25], ['Шымкент', 42.34, 69.59], ['Атырау', 47.11, 51.92], ['Караганда', 49.8, 73.1], ['Актобе', 50.28, 57.17], ['Кызылорда', 44.85, 65.5], ['Актау', 43.65, 51.17]];
const NOISE = `
float h31(vec3 p){p=fract(p*vec3(.1031,.1030,.0973));p+=dot(p,p.yxz+33.33);return fract((p.x+p.y)*p.z);}
float vn(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(mix(h31(i),h31(i+vec3(1,0,0)),f.x),mix(h31(i+vec3(0,1,0)),h31(i+vec3(1,1,0)),f.x),f.y),mix(mix(h31(i+vec3(0,0,1)),h31(i+vec3(1,0,1)),f.x),mix(h31(i+vec3(0,1,1)),h31(i+vec3(1,1,1)),f.x),f.y),f.z);}`;
const HEAT = `uniform sampler2D uHeat;uniform float uMix;
float hs(vec2 u){vec4 t=texture2D(uHeat,u);return mix(t.r,t.g,uMix);}
float heat(vec2 u,float r){vec2 d=vec2(1./84.,1./32.)*r;return hs(u)*.25+(hs(u+vec2(d.x,0.))+hs(u-vec2(d.x,0.))+hs(u+vec2(0.,d.y))+hs(u-vec2(0.,d.y)))*.125+(hs(u+d)+hs(u-d)+hs(u+vec2(d.x,-d.y))+hs(u+vec2(-d.x,d.y)))*.0625;}
vec3 burn(float h){return mix(mix(vec3(.16,.030,.006),vec3(1.,.17,.02),smoothstep(.05,.22,h)),vec3(1.,.014,.03),smoothstep(.20,.40,h))*smoothstep(.02,.34,h);}`;
const ANIM = `attribute float aPrev,aNext,aBase,aDelay;uniform float uT,uMin,uMinPrev,uF,uFlat;uniform vec3 uTh;
float lvl(float p){return step(uTh.x,p)+step(uTh.y,p)+step(uTh.z,p);}
float prob(){float t=clamp((uT-aDelay)/1.1,0.,1.);float e=1.-pow(1.-t,4.);return max(0.,mix(aPrev,aNext,e));}
float vis(float p){float l=lvl(p);return mix(step(uMinPrev,l),step(uMin,l),uF);}
float rod(float p){return p*${HK.toFixed(1)}*vis(p)*step(uTh.x,p)*(1.-uFlat);}`;

export class Scene {
  constructor(el, geo, opt = {}) {
    Object.assign(this, { el, geo, opt, n: geo.cells.length, min: 0, sel: -1, hov: -1, fires: true, fire: null, inset: { l: 0, r: 0, t: 0, b: 0 } });
    this.reduced = matchMedia('(prefers-reduced-motion: reduce)').matches; this.p = new Float32Array(this.n);
    const r = (this.r = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' })); this.dpr = Math.min(devicePixelRatio || 1, 1.5); r.setPixelRatio(this.dpr); r.toneMapping = THREE.NoToneMapping;
    const c = r.domElement; c.style.cssText = 'display:block;width:100%;height:100%;outline:none;cursor:grab;touch-action:pan-y'; c.setAttribute('role', 'img'); c.setAttribute('aria-label', 'Трёхмерная карта Казахстана: чем выше и ярче столб, тем вероятнее пожар в ячейке'); el.appendChild(c);
    this.scene = new THREE.Scene(); this.scene.background = new THREE.Color(BG); this.scene.fog = new THREE.FogExp2(BG, 0.0065);
    const pm = new THREE.PMREMGenerator(r); this.scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture; this.scene.environmentIntensity = 0.11;
    this.cam = new THREE.PerspectiveCamera(28, 1, 1, 400); this.w = new THREE.Group(); this.scene.add(this.w);
    this.ctl = new OrbitControls(this.cam, c); Object.assign(this.ctl, { enableDamping: true, dampingFactor: 0.06, maxPolarAngle: 1.32, minAzimuthAngle: -1.3, maxAzimuthAngle: 1.3, zoomToCursor: true, screenSpacePanning: false, enableZoom: opt.zoom !== false, minDistance: 14, maxDistance: 120 });
    this.u = { uTh: { value: THRESHOLDS }, uT: { value: 99 }, uMin: { value: 0 }, uMinPrev: { value: 0 }, uF: { value: 1 }, uFlat: { value: 0 }, uTime: { value: 0 }, uHov: { value: -1 }, uSel: { value: -1 }, uOn: { value: 0 }, uMix: { value: 1 }, uHeat: { value: null }, uPx: { value: 1 }, uK: { value: 0 } };
    this._heat(); this._land(); this._cells(); this._fires(); this._embers(); this._marks(); this._events();
    const fail = (why) => { if (this.alive !== false) { this.alive = false; opt.onFail?.(why); } }; r.debug.onShaderError = () => fail('шейдер'); c.addEventListener('webglcontextlost', (e) => { e.preventDefault(); fail('видеокарта отключилась'); });
    if (r.extensions.has('EXT_color_buffer_float') || r.extensions.has('EXT_color_buffer_half_float')) { const rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 }); this.comp = new EffectComposer(r, rt); this.comp.addPass(new RenderPass(this.scene, this.cam)); this.bloom = new UnrealBloomPass(new THREE.Vector2(4, 4), 0.5, 0.6, 0.62); this.comp.addPass(this.bloom); this.comp.addPass(new OutputPass()); }
    this.view('3d', true); this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(el); this.resize(); this.clock = new THREE.Clock(); this.slow = 0; this.alive = true;
    // шейдеры собираются в фоне, страница не замирает
    const go = () => { if (!this.ready) { this.ready = true; this.clock.getDelta(); } }; if (this.comp) r.setRenderTarget(this.comp.renderTarget1); r.compileAsync(this.scene, this.cam).then(go, go); r.setRenderTarget(null); setTimeout(go, 6000);
    let last = 0, seen = 0, sum = 0; const loop = () => { if (!this.alive) return; requestAnimationFrame(loop);
      // без видеокарты 3D превращается в слайд-шоу: меряем первые кадры и честно уходим на запасную карту
      if (this.ready && this.drawn && !this.manual && !document.hidden && seen < 9) { const t = performance.now(); if (last && ++seen > 2) sum += t - last; last = t; if (seen === 9 && sum / 7 > 200) return fail('слишком медленно, ' + Math.round(sum / 7) + ' мс на кадр'); } else if (document.hidden) last = 0;
      if (this.ready && !document.hidden && !this.manual && this._due()) this.frame(Math.min(this.clock.getDelta(), 0.1)); }; loop();
  }
  hz(lon, lat) { const R = this.geo.relief, x = (lon - R.lon0) / R.step, y = (lat - R.lat0) / R.step, i = Math.min(R.nx - 2, Math.max(0, Math.floor(x))), j = Math.min(R.ny - 2, Math.max(0, Math.floor(y))), a = Math.min(1, Math.max(0, x - i)), b = Math.min(1, Math.max(0, y - j)), q = (u, v) => R.z[v * R.nx + u]; return 1.5 * Math.pow(((q(i, j) * (1 - a) + q(i + 1, j) * a) * (1 - b) + (q(i, j + 1) * (1 - a) + q(i + 1, j + 1) * a) * b) / 190, 0.85); }
  _heat() { this.hd = new Uint8Array(84 * 32 * 4); this.ht = new THREE.DataTexture(this.hd, 84, 32, THREE.RGBAFormat); this.ht.minFilter = this.ht.magFilter = THREE.LinearFilter; this.u.uHeat.value = this.ht; this.hi = this.geo.cells.map((c) => (Math.round((c[0] - 40.25) * 2) * 84 + Math.round((c[1] - 46.25) * 2)) * 4); }
  _land() {
    const g = this.geo, S = 96, W = 42 * S, H = 16 * S, c = document.createElement('canvas'); c.width = W; c.height = H; const k = c.getContext('2d'), px = (q) => [(q[0] - 46) * S, (56 - q[1]) * S], path = (p) => { k.beginPath(); p.forEach((q, i) => k[i ? 'lineTo' : 'moveTo'](...px(q))); };
    path(g.outline[0]); k.fillStyle = '#08090C'; k.fill(); k.save(); k.clip();
    k.strokeStyle = '#14161C'; k.lineWidth = 1.6; for (let i = 0; i <= 84; i++) { k.beginPath(); k.moveTo((i * S) / 2, 0); k.lineTo((i * S) / 2, H); k.stroke(); } for (let i = 0; i <= 32; i++) { k.beginPath(); k.moveTo(0, (i * S) / 2); k.lineTo(W, (i * S) / 2); k.stroke(); }
    g.lakes.forEach((l) => { path(l); k.fillStyle = '#1A2836'; k.fill(); }); k.strokeStyle = '#18222E'; k.lineWidth = 3; g.rivers.forEach((l) => { path(l); k.stroke(); });
    k.strokeStyle = '#383C48'; k.lineWidth = 2.6; g.borders.forEach((l) => { path(l); k.stroke(); }); k.restore();
    const tx = new THREE.CanvasTexture(c); tx.colorSpace = THREE.SRGBColorSpace; tx.anisotropy = 8;
    const nx = 253, ny = 97, geo = new THREE.PlaneGeometry(1, 1, nx - 1, ny - 1), P = geo.attributes.position, U = geo.attributes.uv;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const a = i / (nx - 1), b = j / (ny - 1), lon = 46 + 42 * a, lat = 56 - 16 * b, t = j * nx + i; P.setXYZ(t, X(lon), this.hz(lon, lat), Z(lat)); U.setXY(t, a, 1 - b); } geo.computeVertexNormals();
    const m = new THREE.MeshPhysicalMaterial({ map: tx, roughness: 0.38, metalness: 0.2, clearcoat: 0.7, clearcoatRoughness: 0.2, alphaTest: 0.5, alphaToCoverage: true });
    m.onBeforeCompile = (s) => { Object.assign(s.uniforms, { uHeat: this.u.uHeat, uMix: this.u.uMix, uTime: this.u.uTime, uFlat: this.u.uFlat }); s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform float uTime,uFlat;' + HEAT + NOISE).replace('#include <emissivemap_fragment>', 'vec3 q=vec3(vMapUv*vec2(84.,32.),uTime*.12);float hh=heat(vMapUv,1.1);float nn=vn(q*1.1)*.6+vn(q*2.9)*.4;totalEmissiveRadiance+=burn(hh)*(.10+.72*nn*nn)*(1.-uFlat*.85);'); };
    this.w.add(new THREE.Mesh(geo, m));
    const o = g.outline[0], N = o.length - 1, v = [], uv = [], ix = [], wv = [], wu = [], wx = [], hU = (q) => [(q[0] - 46) / 42, (q[1] - 40) / 16];
    for (let i = 0; i <= N; i++) { const a = o[(i - 1 + N) % N], b = o[(i + 1) % N], q = o[i % N], dx = X(b[0]) - X(a[0]), dz = Z(b[1]) - Z(a[1]), l = Math.hypot(dx, dz) || 1, ox = (-dz / l) * 0.022, oz = (dx / l) * 0.022, y = this.hz(q[0], q[1]) + 0.012, x = X(q[0]), z = Z(q[1]); v.push(x + ox, y, z + oz, x - ox, y, z - oz); uv.push(...hU(q), ...hU(q)); wv.push(x, y, z, x, -1.5, z); wu.push(...hU(q), 0, ...hU(q), 1); if (i < N) { const t = i * 2; ix.push(t, t + 1, t + 2, t + 1, t + 3, t + 2); wx.push(t, t + 1, t + 2, t + 1, t + 3, t + 2); } }
    const rg = new THREE.BufferGeometry(); rg.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); rg.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); rg.setIndex(ix);
    this.w.add(new THREE.Mesh(rg, new THREE.ShaderMaterial({ uniforms: this.u, side: THREE.DoubleSide, vertexShader: 'varying vec2 vU;void main(){vU=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}', fragmentShader: HEAT + 'varying vec2 vU;void main(){float h=heat(vU,1.6);gl_FragColor=vec4(vec3(.42,.45,.54)+burn(h)*2.2,1.);}' })));
    const wg = new THREE.BufferGeometry(); wg.setAttribute('position', new THREE.Float32BufferAttribute(wv, 3)); wg.setAttribute('aU', new THREE.Float32BufferAttribute(wu, 3)); wg.setIndex(wx);
    this.w.add(new THREE.Mesh(wg, new THREE.ShaderMaterial({ uniforms: this.u, side: THREE.DoubleSide, vertexShader: 'attribute vec3 aU;varying vec3 vU;void main(){vU=aU;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}', fragmentShader: HEAT + 'varying vec3 vU;void main(){float f=pow(clamp(1.-vU.z,0.,1.),3.6);float h=heat(vU.xy,2.);gl_FragColor=vec4(mix(vec3(.0021,.0024,.0031),vec3(.028,.031,.042)+burn(h)*.9,f),1.);}' })));
    // отсвет огня на полу под страной
    const fl = new THREE.PlaneGeometry(90, 60); fl.rotateX(-Math.PI / 2); fl.translate(0, -2.6, 0);
    this.w.add(new THREE.Mesh(fl, new THREE.ShaderMaterial({ uniforms: this.u, transparent: true, depthWrite: false, vertexShader: 'varying vec3 vP;void main(){vP=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}', fragmentShader: HEAT + `varying vec3 vP;void main(){vec2 u=vec2((vP.x/${KX.toFixed(5)}+21.)/42.,(-vP.z+8.)/16.);float h=0.;for(int i=0;i<4;i++)h+=heat(u,3.+float(i)*2.6)*.25;vec2 e=smoothstep(vec2(-.25),vec2(.12),u)*(1.-smoothstep(vec2(.88),vec2(1.25),u));gl_FragColor=vec4(vec3(1.,.16,.05)*h*.42*e.x*e.y,1.);}`, blending: THREE.AdditiveBlending })));
    const d = new THREE.DirectionalLight('#C9D6FF', 1.1); d.position.set(-10, 7, -16); this.scene.add(d);
  }
  _inst(b, attrs) { const g = new THREE.InstancedBufferGeometry(); g.index = b.index; for (const k in b.attributes) g.setAttribute(k, b.attributes[k]); for (const k in attrs) g.setAttribute(k, attrs[k]); g.instanceCount = this.n; return g; }
  _add(g, m, o = 0) { const q = new THREE.Mesh(g, m); q.frustumCulled = false; q.renderOrder = o; this.w.add(q); return q; }
  _cells() {
    const n = this.n, A = (s) => new THREE.InstancedBufferAttribute(new Float32Array(n * s), s), a = (this.a = { aXZ: A(2), aPrev: A(1), aNext: A(1), aBase: A(1), aDelay: A(1), aId: A(1) });
    this.geo.cells.forEach((c, i) => { let m = 0; for (const u of [-0.2, 0, 0.2]) for (const v of [-0.2, 0, 0.2]) m = Math.max(m, this.hz(c[1] + u, c[0] + v)); a.aXZ.setXY(i, X(c[1]), Z(c[0])); a.aBase.setX(i, m + 0.012); a.aId.setX(i, i); }); this.cx = (i) => a.aXZ.getX(i); this.cz = (i) => a.aXZ.getY(i);
    const q = new THREE.PlaneGeometry(1, 1), hex = new THREE.CylinderGeometry(1, 1, 1, 6, 1, false); hex.translate(0, 0.5, 0);
    // точка на земле в 3D, плитка в виде сверху
    this.tiles = this._add(this._inst(q, a), new THREE.ShaderMaterial({ uniforms: this.u, transparent: true, depthWrite: false,
      vertexShader: ANIM + `attribute vec2 aXZ;attribute float aId;varying vec2 vU;varying float vP,vV,vId;void main(){vP=prob();vV=vis(vP);vId=aId;vU=position.xy*vec2(${(0.5 * KX).toFixed(4)},.5);gl_Position=projectionMatrix*modelViewMatrix*vec4(aXZ.x+vU.x,aBase+.012,aXZ.y-vU.y,1.);}`,
      fragmentShader: `varying vec2 vU;varying float vP,vV,vId;uniform float uFlat,uHov,uSel;uniform vec3 uTh;void main(){float l=(step(uTh.x,vP)+step(uTh.y,vP)+step(uTh.z,vP));float r=l<.5?.030:mix(.045,.075,smoothstep(.03,.35,vP));vec2 b=abs(vU)-vec2(${(0.25 * KX - 0.045).toFixed(4)},.205);float box=length(max(b,0.))+min(max(b.x,b.y),0.)-.03;float d=mix(length(vU)-r,box,uFlat);float w=fwidth(d);float a=1.-smoothstep(-w*.5,w*.7,d);
        vec3 c=l<.5?vec3(.115,.125,.155):l<1.5?vec3(.40,.17,.035):l<2.5?vec3(1.,.165,.012):vec3(1.,.012,.035);vec3 f=l<.5?vec3(.014,.0155,.020):l<1.5?vec3(.17,.075,.018):c*.86;c=mix(c,f*(l<1.5?1.:1.),uFlat);c=mix(vec3(.05,.055,.07),c,vV);
        float s=step(abs(vId-uHov),.5)+step(abs(vId-uSel),.5);if(s>.5){float ring=1.-smoothstep(0.,w*1.5,abs(box)-.010);c=mix(c,vec3(1.3),ring);a=max(a,ring);}if(a<.01)discard;gl_FragColor=vec4(c,a);}` }), 1);
    this.rods = this._add(this._inst(hex, a), new THREE.ShaderMaterial({ uniforms: this.u,
      vertexShader: ANIM + `attribute vec2 aXZ;attribute float aId;varying float vP,vY,vN,vId,vH;void main(){float p=prob();vP=p;vId=aId;float h=rod(p);vH=h;vY=position.y;float r=mix(.042,.088,smoothstep(.03,.34,p))*step(.001,h);vec3 q=vec3(aXZ.x+position.x*r,aBase+position.y*h,aXZ.y+position.z*r);vec4 v=modelViewMatrix*vec4(q,1.);vN=abs(dot(normalize(normalMatrix*normal),normalize(-v.xyz)));gl_Position=projectionMatrix*v;}`,
      fragmentShader: `varying float vP,vY,vN,vId,vH;uniform float uTime,uHov,uSel;uniform vec3 uTh;void main(){float l=step(uTh.y,vP)+step(uTh.z,vP);vec3 c=l<.5?vec3(.62,.27,.05):l<1.5?vec3(1.,.185,.012):vec3(1.,.012,.030);
        float y=clamp(vY,0.,1.);float g=pow(y,l<.5?3.6:2.0);float run=pow(fract(y*.8-uTime*.22+vId*.371),9.)*step(.5,l);float e=mix(.006,l<.5?.62:l<1.5?1.0:1.5,g)+run*.45;e*=.62+.5*vN;vec3 o=c*e;o+=mix(vec3(1.,.40,.10),vec3(1.,.22,.08),step(1.5,l))*pow(y,18.)*(l<.5?.10:.5);
        if(abs(vId-uHov)<.5||abs(vId-uSel)<.5)o=o*1.2+vec3(.55,.5,.46)*(.25+.75*g);gl_FragColor=vec4(o,1.);}` }), 0);
  }
  _fires() {
    const A = (s) => new THREE.InstancedBufferAttribute(new Float32Array(this.n * s), s), f = (this.f = { aXZ: A(2), aPrev: A(1), aNext: A(1), aBase: A(1), aDelay: A(1), aId: A(1) }), q = new THREE.PlaneGeometry(1, 1), o = { uniforms: this.u, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending };
    this.ring = this._add(this._inst(q, f), new THREE.ShaderMaterial({ ...o, vertexShader: ANIM + `attribute vec2 aXZ;attribute float aId;varying vec2 vU;varying float vS;void main(){vU=position.xy*2.;vS=fract(aId*.618);gl_Position=projectionMatrix*modelViewMatrix*vec4(aXZ.x+position.x*.92,aBase+.03,aXZ.y-position.y*.92,1.);}`,
      fragmentShader: `varying vec2 vU;varying float vS;uniform float uTime,uOn,uFlat;void main(){float d=length(vU),w=fwidth(d);float a=1.-smoothstep(.045,.045+w*1.3,abs(d-.34));float t=fract(uTime*.42+vS);float b=(1.-smoothstep(.02,.02+w*1.6,abs(d-(.36+.6*t))))*(1.-t)*.7;gl_FragColor=vec4(vec3(.62,.93,1.)*(a*.6+b*.7)*uOn*(1.-.35*uFlat),1.);}` }), 3);
    this.cap = this._add(this._inst(q, f), new THREE.ShaderMaterial({ ...o, depthTest: false, vertexShader: ANIM + `attribute vec2 aXZ;uniform float uOn;varying vec2 vU;void main(){float p=prob();vU=position.xy*2.;vec4 v=modelViewMatrix*vec4(aXZ.x,aBase+rod(p)+.05,aXZ.y,1.);v.xy+=position.xy*.62*uOn;gl_Position=projectionMatrix*v;}`,
      fragmentShader: `varying vec2 vU;uniform float uOn;void main(){float d=length(vU);float a=(1.-smoothstep(.09,.15,d))*1.1+exp(-d*d*18.)*.20+exp(-abs(vU.y)*34.)*exp(-vU.x*vU.x*9.)*.35;gl_FragColor=vec4(vec3(.70,.95,1.)*a*uOn,1.);}` }), 6);
  }
  _embers() {
    const N = (this.N = 900), g = new THREE.BufferGeometry(), s = new Float32Array(N * 2).map(() => Math.random()); this.eb = new Float32Array(N * 3); g.setAttribute('position', new THREE.BufferAttribute(this.eb, 3)); g.setAttribute('aS', new THREE.BufferAttribute(s, 2));
    this.emb = new THREE.Points(g, new THREE.ShaderMaterial({ uniforms: this.u, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, vertexShader: `attribute vec2 aS;uniform float uTime,uPx,uK,uFlat;varying float vA;void main(){float l=fract(uTime*(.07+.10*aS.y)+aS.x);vec3 w=position;w.y+=l*(1.6+2.8*aS.y);w.x+=l*l*(1.5+.8*sin(uTime*.6+aS.x*40.))+sin(l*9.+aS.x*20.)*.09;w.z+=sin(l*7.+aS.y*30.)*.11;vA=smoothstep(0.,.1,l)*(1.-smoothstep(.4,1.,l))*uK*(1.-uFlat);vec4 v=modelViewMatrix*vec4(w,1.);gl_Position=projectionMatrix*v;gl_PointSize=uPx*(.035+.05*aS.y*aS.y)/-v.z;}`, fragmentShader: 'varying float vA;void main(){float d=length(gl_PointCoord-.5)*2.;gl_FragColor=vec4(vec3(1.7,.42,.09)*(1.-smoothstep(.1,1.,d))*vA,1.);}' })); this.emb.frustumCulled = false; this.emb.renderOrder = 7; this.w.add(this.emb);
  }
  _marks() {
    const d = (c) => { const e = document.createElement('div'); e.className = c; this.el.appendChild(e); return e; }; this.lb = d('w-lb'); this.labels = CITIES.map(([n, la, lo]) => { const e = document.createElement('span'); e.textContent = n; this.lb.appendChild(e); return { e, v: new THREE.Vector3(X(lo), this.hz(lo, la) + 0.05, Z(la)) }; }); this.pin = d('w-pin'); this.pin.hidden = true; this.tip = d('w-tip'); this.tip.hidden = true;
  }
  _events() {
    const c = this.r.domElement; let down = null; const touch = () => { this.tween = null; this.idle = 0; };
    c.addEventListener('pointermove', (e) => { this.mouse = e.pointerType === 'mouse' ? [e.offsetX, e.offsetY] : null; if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) down = null; }); c.addEventListener('pointerleave', () => { this.mouse = null; this.hover(-1); });
    c.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; touch(); }); c.addEventListener('wheel', touch, { passive: true });
    c.addEventListener('pointerup', (e) => { if (!down) return; down = null; const i = this.pick(e.offsetX, e.offsetY); if (i >= 0) { this.select(i); this.opt.onSelect?.(i); } });
  }
  hAt(i) { const l = levelOf(this.p[i]); return l > 0 && l >= this.min ? this.p[i] * HK * (1 - this.u.uFlat.value) : 0; }
  pick(x, y) {
    const w = this.el.clientWidth, h = this.el.clientHeight, r = (this.rc ??= new THREE.Raycaster()); this.w.updateMatrixWorld(); r.setFromCamera({ x: (x / w) * 2 - 1, y: 1 - (y / h) * 2 }, this.cam); const ray = r.ray.clone().applyMatrix4(this.w.matrixWorld.clone().invert()), o = ray.origin, d = ray.direction; let best = 1e9, hit = -1;
    for (let i = 0; i < this.n; i++) { const H = this.hAt(i); if (H < 0.05) continue; let a = -1e9, b = 1e9; const X0 = this.cx(i), Z0 = this.cz(i), B = this.a.aBase.getX(i), lo = [X0 - 0.12, B, Z0 - 0.12], hi = [X0 + 0.12, B + H, Z0 + 0.12], O = [o.x, o.y, o.z], D = [d.x, d.y, d.z]; for (let k = 0; k < 3 && a <= b; k++) { const s = (lo[k] - O[k]) / D[k], t = (hi[k] - O[k]) / D[k]; a = Math.max(a, Math.min(s, t)); b = Math.min(b, Math.max(s, t)); } if (a <= b && b > 0 && a < best) { best = a; hit = i; } }
    if (hit < 0) { let yy = 0.1, lon, lat; for (let k = 0; k < 4; k++) { const t = (yy - o.y) / d.y; lon = (o.x + d.x * t) / KX + LON0; lat = LAT0 - (o.z + d.z * t); yy = this.hz(lon, lat); } let m = 0.27; this.geo.cells.forEach((c, i) => { const q = Math.max(Math.abs(c[0] - lat), Math.abs(c[1] - lon)); if (q < m) { m = q; hit = i; } }); } return hit;
  }
  hover(i) {
    if (i !== this.hov) { this.hov = i; this.u.uHov.value = i; this.r.domElement.style.cursor = i >= 0 ? 'pointer' : 'grab'; this.tip.hidden = i < 0; if (i >= 0) { const L = LEVELS[levelOf(this.p[i])], c = this.geo.cells[i], add = (n, s, col) => { const e = document.createElement(n); e.textContent = s; if (col) e.style.color = col; this.tip.appendChild(e); }; this.tip.replaceChildren(); add('b', pct(this.p[i])); add('strong', L.ru, L.color); add('span', this.geo.regions[c[2]] + ', ' + (this.opt.cellId?.(i) ?? i)); if (this.fire) add('span', this.fire[i] ? 'Реальный пожар: да' : 'Реальный пожар: нет', this.fire[i] ? '#A9EBFF' : ''); } }
    if (i >= 0 && this.mouse) { const [x, y] = this.mouse, W = this.el.clientWidth, t = this.tip, a = t.offsetWidth, b = t.offsetHeight; t.style.transform = `translate(${Math.min(W - a - 8, x + 18)}px,${y - b - 14 < 4 ? y + 22 : y - b - 14}px)`; }
  }
  setData({ p, fire }) {
    const first = !this.has, a = this.a; this.has = true; for (let i = 0; i < this.n; i++) { a.aPrev.setX(i, first ? 0 : this.p[i]); a.aNext.setX(i, p[i]); a.aDelay.setX(i, first ? 0.5 + Math.hypot(this.cx(i) - 9, this.cz(i) + 2.5) * 0.055 : (this.cx(i) + 14) * 0.012); const h = this.hi[i]; this.hd[h] = first ? 0 : this.hd[h + 1]; this.hd[h + 1] = Math.min(255, p[i] * 340); this.hd[h + 3] = 255; }
    this.ht.needsUpdate = true; this.u.uMix.value = this.reduced ? 1 : 0; this.p = Float32Array.from(p); this.fire = fire || null; this.u.uT.value = this.reduced ? 99 : 0; this.firstRun = first; let k = 0; if (fire) for (let i = 0; i < this.n; i++) if (fire[i]) { for (const s of ['aPrev', 'aNext', 'aBase', 'aDelay']) this.f[s].setX(k, a[s].getX(i)); this.f.aXZ.setXY(k, this.cx(i), this.cz(i)); this.f.aId.setX(k, i); k++; }
    for (const o of [this.a, this.f]) for (const s in o) o[s].needsUpdate = true; this.ring.geometry.instanceCount = this.cap.geometry.instanceCount = k; this._hot(); this._pin();
  }
  _hot() { const src = []; for (let i = 0; i < this.n; i++) if (this.p[i] > THRESHOLDS[2] && 3 >= this.min) src.push(i); const m = this.reduced || !src.length ? 0 : Math.min(this.N, 60 + src.length * 14); for (let i = 0; i < m; i++) { const c = src[(Math.random() * src.length) | 0]; this.eb[i * 3] = this.cx(c) + (Math.random() - 0.5) * 0.3; this.eb[i * 3 + 1] = this.a.aBase.getX(c) + this.p[c] * HK * Math.random(); this.eb[i * 3 + 2] = this.cz(c) + (Math.random() - 0.5) * 0.4; } this.emb.geometry.setDrawRange(0, m); this.emb.geometry.attributes.position.needsUpdate = true; this.u.uK.value = 0; }
  // не рисовать чаще нужного: на 144 Гц сцена отнимала процессор у сервера на том же ноутбуке
  _due() { const t = performance.now(), gap = 1000 / (this.fps || 60); if (t - (this.painted || 0) < gap - 4) return false; this.painted = t; return true; }
  setMin(l) { if (l === this.min) return; this.u.uMinPrev.value = this.min; this.min = l; this.u.uMin.value = l; this.u.uF.value = this.reduced ? 1 : 0; }
  setFires(on) { this.fires = on; }
  select(i) { this.sel = i; this.u.uSel.value = i; this._pin(); }
  _pin() { this.pin.hidden = this.sel < 0; if (this.sel >= 0) this.pin.textContent = pct(this.p[this.sel]); }
  setInset(o) { this.inset = o; this.resize(); if (!this.tween) this.view(this.mode, true); }
  _pose(name) { const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1, I = this.inset, fw = Math.max(200, w - I.l - I.r), fh = Math.max(160, h - I.t - I.b), t = Math.tan((this.cam.fov * Math.PI) / 360), top = name === 'top', a = w / h, d = Math.max((top ? 14.3 : 14.8) / (t * a) * (w / fw), ((top ? 8.3 : 6.2) / t) * (h / fh)), pol = top ? 0.001 : 1.0, az = top ? 0 : -0.13, g = new THREE.Vector3(0, 0, top ? 0 : -0.2); return { g, s: new THREE.Spherical(d, pol, az) }; }
  _go(s, g, d, now) { if (now || this.reduced) { this.ctl.target.copy(g); this.cam.position.setFromSpherical(s).add(g); this.ctl.update(); this.tween = null; } else this.tween = { t: 0, s0: new THREE.Spherical().setFromVector3(this.cam.position.clone().sub(this.ctl.target)), s1: s, g0: this.ctl.target.clone(), g1: g, d }; }
  view(name, now) { this.mode = name; const { g, s } = this._pose(name); this.flat = name === 'top' ? 1 : 0; if (now) this.u.uFlat.value = this.flat; this._go(s, g, 1.5, now); }
  intro() { if (this.reduced) return; const { g, s } = this._pose('3d'); this._go(new THREE.Spherical(s.radius * 0.42, 1.36, -0.75), new THREE.Vector3(8, 0.9, -2), 0, true); this._go(s, g, 3.6); }
  flyTo(i) { const { s } = this._pose(this.mode), g = new THREE.Vector3(this.cx(i) * 0.7, 0, this.cz(i) * 0.7); s.radius *= 0.66; this._go(s, g, 1.4); }
  resize() { const w = this.el.clientWidth, h = this.el.clientHeight; if (!w || !h) return; const ch = w !== this.ww || h !== this.hh; this.ww = w; this.hh = h; this.r.setSize(w, h, false); this.comp?.setPixelRatio(this.dpr); this.comp?.setSize(w, h); this.bloom?.resolution.set(w / 2, h / 2); this.cam.aspect = w / h; const I = this.inset; this.cam.setViewOffset(w, h, (I.r - I.l) / 2, (I.b - I.t) / 2, w, h); this.cam.updateProjectionMatrix(); this.u.uPx.value = (h * this.dpr) / Math.tan((this.cam.fov * Math.PI) / 360) / 2; if (ch && this.ctl && !this.tween) this.view(this.mode || '3d', true); }
  frame(dt) {
    const u = this.u; u.uTime.value += this.reduced ? 0 : dt; u.uT.value += dt; u.uF.value = Math.min(1, u.uF.value + dt * 3); u.uMix.value = Math.min(1, u.uMix.value + dt / (this.firstRun ? 2.4 : 0.9)); u.uOn.value += ((this.fires && this.fire && (!this.firstRun || u.uT.value > 1.6) ? 1 : 0) - u.uOn.value) * Math.min(1, dt * 7); this.ring.visible = this.cap.visible = u.uOn.value > 0.02; u.uFlat.value += (this.flat - u.uFlat.value) * Math.min(1, dt * 4.5); if (u.uT.value > 1) u.uK.value = Math.min(1, u.uK.value + dt);
    if (this.tween) { const w = this.tween; w.t = Math.min(1, w.t + dt / w.d); const e = w.t < 0.5 ? 4 * w.t ** 3 : 1 - (-2 * w.t + 2) ** 3 / 2, m = THREE.MathUtils.lerp, s = new THREE.Spherical(m(w.s0.radius, w.s1.radius, e), m(w.s0.phi, w.s1.phi, e), m(w.s0.theta, w.s1.theta, e)).makeSafe(); this.ctl.target.lerpVectors(w.g0, w.g1, e); this.cam.position.setFromSpherical(s).add(this.ctl.target); if (w.t >= 1) this.tween = null; }
    if (!this.reduced) this.w.rotation.y = Math.sin(u.uTime.value * 0.16) * 0.05 * (1 - u.uFlat.value); this.ctl.update(dt); if (this.mouse) this.hover(this.pick(...this.mouse)); if (this.comp) { this.bloom.strength = 0.5 - 0.34 * u.uFlat.value; this.comp.render(dt); } else this.r.render(this.scene, this.cam); if (!this.drawn) { this.drawn = true; this.opt.onFirst?.(); } this._place();
    if (dt > 0.034) { if (++this.slow > 12) { this.slow = 0; if (this.dpr > 1) { this.dpr = 1; this.r.setPixelRatio(1); this.resize(); } else if (this.bloom?.enabled && dt > 0.05) this.bloom.enabled = false; else if (dt > 0.09 && this.dpr > 0.6) { this.dpr = 0.6; this.r.setPixelRatio(0.6); this.resize(); } } } else this.slow = Math.max(0, this.slow - 1);
  }
  _place() { const w = this.ww, h = this.hh, v = new THREE.Vector3(), M = this.w.matrixWorld, put = (e, x = '') => { v.applyMatrix4(M).project(this.cam); e.style.transform = `translate(${(((v.x + 1) / 2) * w).toFixed(1)}px,${(((1 - v.y) / 2) * h).toFixed(1)}px)${x}`; }; const seen = []; for (const l of this.labels) { v.copy(l.v); put(l.e); const x = ((v.x + 1) / 2) * w, y = ((1 - v.y) / 2) * h, wide = (l.wide ||= l.e.offsetWidth) + 14, hit = seen.some((q) => x < q[0] + q[2] && x + wide > q[0] && Math.abs(y - q[1]) < 12); if (!hit) seen.push([x, y, wide]); l.e.style.visibility = hit ? 'hidden' : ''; } /* названия городов не наезжают друг на друга */ if (this.sel >= 0) { const i = this.sel; v.set(this.cx(i), this.a.aBase.getX(i) + this.hAt(i) + 0.22, this.cz(i)); put(this.pin, ' translate(-50%,-100%)'); } }
  destroy() { this.alive = false; this.ro.disconnect(); this.ctl.dispose(); this.r.dispose(); this.el.replaceChildren(); }
}
