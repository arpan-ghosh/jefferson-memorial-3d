import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { grounds } from './grounds.js';

const FT = .3048, Q = new URLSearchParams(location.search), $ = s => document.querySelector(s);
const LM_RANGE = 2.2, SUN = 5.2, AZ = 72.5 * Math.PI / 180, ALT = 16 * Math.PI / 180;
// plan feet (x right, y south, z up) -> three metres
const V = (x, y, z) => new THREE.Vector3(x * FT, z * FT, -y * FT);
const sunDir = V(-Math.sin(AZ) * Math.cos(ALT), -Math.cos(AZ) * Math.cos(ALT), Math.sin(ALT)).normalize();

const canvas = $('#c'), renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: Q.has('shot') });
renderer.toneMapping = THREE.AgXToneMapping; renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap; renderer.shadowMap.autoUpdate = false;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(62, 1, .08, 3500); camera.rotation.order = 'YXZ';
const coarse = matchMedia('(pointer:coarse)').matches;

let done = 0; const total = 13, tick = () => { done++; $('#bar i').style.width = Math.min(100, done / total * 100) + '%'; };
const tl = new THREE.TextureLoader(), tex = async (u, srgb = true, rep = true) => { const t = await tl.loadAsync(u); if (srgb) t.colorSpace = THREE.SRGBColorSpace; if (rep) t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy()); tick(); return t; };

const STONE = ['marble', 'column', 'plain', 'limestone', 'floor', 'floorgrid', 'granite', 'grass', 'roof'];
const ROUGH = { floor: .3, floorgrid: .22, blackgranite: .12, greymarble: .3, column: .7, marble: .72 };
let walk; const W = { nx: 864, ny: 876, x0: -216, y0: -222, c: .5 };

async function load() {
  const gl = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const [g, light, sky, wb, ...tx] = await Promise.all([gl.loadAsync('memorial.glb').then(r => (tick(), r)), tex('light.webp', true, false), tex('sky.webp', true, false), fetch('walk.bin').then(r => r.arrayBuffer()).then(r => (tick(), r)), ...STONE.map(n => tex(`tex/${n}.webp`))]);
  walk = new Uint16Array(wb); light.flipY = false; light.channel = 1; light.generateMipmaps = false; light.minFilter = THREE.LinearFilter; light.anisotropy = 1;
  sky.mapping = THREE.EquirectangularReflectionMapping;
  const map = Object.fromEntries(STONE.map((n, i) => (tx[i].flipY = false, [n, tx[i]])));
  g.scene.traverse(o => {
    if (!o.isMesh) return; const n = o.material.name; let m;
    if (n === 'letters' || n === 'bronze') m = new THREE.MeshStandardMaterial({ color: n === 'bronze' ? 0x41372c : 0x33271b, metalness: n === 'bronze' ? 1 : .85, roughness: n === 'bronze' ? .42 : .5 });
    else if (n === 'carved') m = new THREE.MeshStandardMaterial({ color: 0x6f6350, roughness: .9 });
    else { m = new THREE.MeshStandardMaterial({ map: map[n] || null, color: n === 'blackgranite' ? 0x15161a : n === 'greymarble' ? 0x5c5d60 : 0xffffff, roughness: ROUGH[n] ?? .9, lightMap: light, lightMapIntensity: LM_RANGE * Math.PI }); if (n === 'grass') m = new THREE.MeshLambertMaterial({ map: map.grass, lightMap: light, lightMapIntensity: LM_RANGE * Math.PI }); }
    m.name = n; if (m.isMeshStandardMaterial) m.envMapIntensity = 0; m.shadowSide = THREE.DoubleSide; o.material = m; o.castShadow = n !== 'letters' && n !== 'carved'; o.receiveShadow = true;
  });
  scene.add(g.scene);
  scene.background = sky; scene.backgroundIntensity = 2.4;
  const sun = new THREE.DirectionalLight(new THREE.Color().setRGB(1, .80, .58), SUN); sun.position.copy(sunDir).multiplyScalar(160); sun.castShadow = true;
  const s = sun.shadow; s.mapSize.set(coarse ? 2048 : 4096, coarse ? 2048 : 4096); Object.assign(s.camera, { left: -46, right: 46, top: 34, bottom: -34, near: 40, far: 290 }); s.bias = -.0004; s.normalBias = .035; s.radius = 1.6;
  sun.target.position.set(0, 4, 6); scene.add(sun, sun.target);
  grounds(scene, { THREE, V, FT, sunDir, sky });
  renderer.shadowMap.needsUpdate = true;
  // what the polished stone and bronze reflect: one capture from inside the room
  const cube = new THREE.WebGLCubeRenderTarget(256, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter }), cc = new THREE.CubeCamera(.3, 3000, cube);
  resize(); const tm = renderer.toneMapping; renderer.toneMapping = THREE.NoToneMapping; cc.position.copy(V(0, -22, 9)); cc.update(renderer, scene); renderer.toneMapping = tm;
  const pm = new THREE.PMREMGenerator(renderer), env = pm.fromCubemap(cube.texture).texture;
  // the bronze gets its own capture, taken where the statue stands, with floodlights that exist only in its reflection
  const flood = new THREE.Group(), fl = (x, y, z, w, h, k, c) => { const o = new THREE.Mesh(new THREE.PlaneGeometry(w * FT, h * FT), new THREE.MeshBasicMaterial({ color: new THREE.Color(c).multiplyScalar(k), side: THREE.DoubleSide })); o.position.copy(V(x, y, z)); o.lookAt(V(0, 0, 18)); flood.add(o); };
  fl(-26, -26, 40, 13, 9, 26, 0xffe6c4); fl(30, -14, 34, 8, 12, 13, 0xffeedd); fl(8, 32, 42, 16, 7, 14, 0xdfeaff); fl(-34, 14, 26, 6, 14, 8, 0xffffff); scene.add(flood);
  const statue = []; scene.traverse(o => o.material?.name === 'bronze' && statue.push(o)); statue.forEach(o => o.visible = false);
  renderer.toneMapping = THREE.NoToneMapping; cc.position.copy(V(0, 0, 18)); cc.update(renderer, scene); renderer.toneMapping = tm; statue.forEach(o => o.visible = true); scene.remove(flood); const envB = pm.fromCubemap(cube.texture).texture;
  scene.traverse(o => { const m = o.material; if (m?.isMeshStandardMaterial && ['floor', 'floorgrid', 'blackgranite', 'greymarble', 'bronze', 'letters', 'carved'].includes(m.name)) { m.envMap = m.name === 'bronze' ? envB : env; m.envMapIntensity = 1; m.needsUpdate = true; if (m.lightMap) specOnly(m); } });
}
// surfaces with a lightmap take only reflections from the environment, not a second helping of ambient light
function specOnly(m) { m.onBeforeCompile = s => { s.fragmentShader = s.fragmentShader.replace('#include <lights_fragment_maps>', THREE.ShaderChunk.lights_fragment_maps.replace('iblIrradiance += getIBLIrradiance( geometryNormal );', '')); }; }

// ---- walking ---------------------------------------------------------------
const pos = { x: 6, y: -196, z: -20.35 }, look = { yaw: 0, pitch: .06 }, vel = { x: 0, y: 0 }; const EYE = 5.6; let eyeZ = pos.z + EYE, mode = 'intro', expo = .9;
const ground = (x, y) => { const i = Math.floor((x - W.x0) / W.c), j = Math.floor((y - W.y0) / W.c); if (i < 0 || j < 0 || i >= W.nx || j >= W.ny) return null; const v = walk[j * W.nx + i]; return v ? v / 400 - 30 : null; };
const can = (x, y) => { const h = ground(x, y); return h !== null && Math.abs(h - pos.z) < 1.3; };
const PLACES = { Steps: [0, -196, 0, .06], Portico: [0, -88, 0, .22], Rotunda: [0, -33, 0, .3], Inscriptions: [6, 14, -45, .3], Colonnade: [-60, 26, -26, .1], 'South lawn': [40, 128, 162, .12] };
function goto([x, y, yaw, pitch]) { pos.x = x; pos.y = y; pos.z = ground(x, y) ?? pos.z; eyeZ = pos.z + EYE; look.yaw = yaw * Math.PI / 180; look.pitch = pitch; vel.x = vel.y = 0; }
// yaw 0 faces south, into the memorial; positive turns left
const fwd = () => [-Math.sin(look.yaw), Math.cos(look.yaw)];
const keys = new Set(), joy = { x: 0, y: 0 };
addEventListener('keydown', e => { if (e.metaKey || e.ctrlKey) return; keys.add(e.code); if (/Arrow|Space/.test(e.code) && mode !== 'intro') e.preventDefault(); if (mode === 'tour' && /Key[WASD]|Arrow|Escape/.test(e.code)) start(); });
addEventListener('keyup', e => keys.delete(e.code)); addEventListener('blur', () => keys.clear());
let drag = null;
canvas.addEventListener('pointerdown', e => { if (mode === 'tour') start(); if (mode !== 'walk') return; drag = { id: e.pointerId, x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); canvas.focus(); });
canvas.addEventListener('pointermove', e => { if (!drag || drag.id !== e.pointerId) return; const k = .0032 * (coarse ? 1.5 : 1); look.yaw += (e.clientX - drag.x) * k; look.pitch = Math.max(-1.3, Math.min(1.5, look.pitch + (e.clientY - drag.y) * k)); drag.x = e.clientX; drag.y = e.clientY; });
for (const t of ['pointerup', 'pointercancel']) canvas.addEventListener(t, () => drag = null);
const st = $('#stick'), knob = st.firstElementChild; const stick = e => { const r = st.getBoundingClientRect(); let x = (e.clientX - r.left - 56) / 44, y = (e.clientY - r.top - 56) / 44; const l = Math.max(1, Math.hypot(x, y)); joy.x = x / l; joy.y = y / l; knob.style.transform = `translate(${joy.x * 34}px,${joy.y * 34}px)`; };
st.addEventListener('pointerdown', e => { st.setPointerCapture(e.pointerId); stick(e); }); st.addEventListener('pointermove', e => { if (e.buttons) stick(e); }); for (const t of ['pointerup', 'pointercancel']) st.addEventListener(t, () => { joy.x = joy.y = 0; knob.style.transform = ''; });

function step(dt) {
  const k = (...c) => c.some(x => keys.has(x)) ? 1 : 0; let f = k('KeyW', 'ArrowUp') - k('KeyS', 'ArrowDown') - joy.y, s = k('KeyD') - k('KeyA') + joy.x; look.yaw += (k('ArrowLeft') - k('ArrowRight')) * dt * 1.6;
  const l = Math.max(1, Math.hypot(f, s)), sp = (k('ShiftLeft', 'ShiftRight') ? 22 : 10) / l, [fx, fy] = fwd(), a = 1 - Math.exp(-dt * 9);
  vel.x += ((fx * f - fy * s) * sp - vel.x) * a; vel.y += ((fy * f + fx * s) * sp - vel.y) * a;
  const n = Math.max(1, Math.ceil(Math.hypot(vel.x, vel.y) * dt / .2));
  for (let i = 0; i < n; i++) { const dx = vel.x * dt / n, dy = vel.y * dt / n; if (can(pos.x + dx, pos.y + dy)) { pos.x += dx; pos.y += dy; } else for (const r of [.5, -.5, 1, -1, 1.35, -1.35]) { const c = Math.cos(r), q = Math.sin(r), ex = (dx * c - dy * q) * c, ey = (dx * q + dy * c) * c; if (can(pos.x + ex, pos.y + ey)) { pos.x += ex; pos.y += ey; break; } } pos.z = ground(pos.x, pos.y) ?? pos.z; }
  eyeZ += (pos.z + EYE - eyeZ) * (1 - Math.exp(-dt * 10));
}
// ---- tour: camera positions and look targets, plan feet, seconds ----------
const TOUR = [[0, 70, -236, 6, 0, 0, 34], [9, 22, -205, -13, 0, 0, 34], [17, 0, -150, -8, 0, -40, 30], [25, 0, -104, 0, 0, 0, 28], [32, 0, -76, 5, 0, 0, 24], [38, 0, -47, 6, 0, 0, 20], [41, 0, -38, 6, 0, 0, 18], [45.5, -13, -28, 6, 0, 0, 17], [51, -29, -4, 6, 4, 2, 20], [58, -17, 20, 6, 26, 26, 22], [65, 2, 17, 6, 28, 28, 23], [72, 17, 6, 6, 8, 20, 58], [79, 17, -13, 6, 4, 6, 88], [86, 6, -26, 6, -8, 4, 66], [93, 20, -20, 6, -28, -16, 34], [100, 34, -2, 6, 62, 6, 14], [107, 62, 3, 4, 52, 52, 14], [114, 57, 28, 4, 30, 80, 14], [119, 48.5, 45, 5, 0, 74, 16], [122, 46.8, 55.8, 6, 0, 60, 18], [129, 60, 108, 16, 0, 0, 30], [139, -50, 190, 66, 0, 0, 28]];
const cp = [], ct = []; for (const [, x, y, z, a, b, c] of TOUR) { cp.push(V(x, y, z)); ct.push(V(a, b, c)); }
const cr = (a, i, u, o) => { const p = j => a[Math.max(0, Math.min(a.length - 1, j))]; const h = c => { const p0 = p(i - 1)[c], p1 = p(i)[c], p2 = p(i + 1)[c], p3 = p(i + 2)[c]; return .5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (3 * p1 - p0 - 3 * p2 + p3) * u * u * u); }; return o.set(h('x'), h('y'), h('z')); };
let tt = 0; const tgt = new THREE.Vector3();
function tourAt(t) { let i = 0; while (i < TOUR.length - 2 && TOUR[i + 1][0] <= t) i++; const u = Math.min(1, (t - TOUR[i][0]) / (TOUR[i + 1][0] - TOUR[i][0])); cr(cp, i, u, camera.position); cr(ct, i, u, tgt); camera.lookAt(tgt); }
// eyes adjust: the rotunda is several stops darker than the plaza
function exposure(dt) { const x = camera.position.x / FT, y = -camera.position.z / FT, z = camera.position.y / FT, r = Math.hypot(x, y); const inside = z < 52 ? THREE.MathUtils.smoothstep(66 - r, 0, 26) : 0, porch = Math.abs(x) < 46 && y < -40 && y > -100 && z < 50 ? .3 : 0; const e = .62 + 1.25 * Math.max(inside, porch); expo += (e - expo) * (dt < 0 ? 1 : 1 - Math.exp(-dt * 1.6)); renderer.toneMappingExposure = expo; }

function start(place) { mode = 'walk'; $('#intro').classList.add('off'); $('#hud').classList.add('on'); st.classList.add('on'); if (place) goto(place); else if (camera.position.lengthSq()) { const x = camera.position.x / FT, y = -camera.position.z / FT, h = ground(x, y); if (h !== null && camera.position.y / FT - h < 12) { pos.x = x; pos.y = y; pos.z = h; eyeZ = camera.position.y / FT; const d = camera.getWorldDirection(tgt); look.yaw = Math.atan2(-d.x, -d.z); look.pitch = Math.asin(d.y); } else goto(PLACES.Steps); } canvas.focus(); }
function tour() { mode = 'tour'; tt = 0; $('#intro').classList.add('off'); $('#hud').classList.remove('on'); st.classList.remove('on'); }
function resize() { const w = innerWidth, h = innerHeight; renderer.setPixelRatio(Math.min(devicePixelRatio, +Q.get('dpr') || (coarse ? 1.5 : 1.75))); renderer.setSize(w, h, false); camera.aspect = w / h; camera.fov = w < h ? 78 : 62; camera.updateProjectionMatrix(); } addEventListener('resize', resize);
const place = () => { camera.position.copy(V(pos.x, pos.y, eyeZ)); camera.rotation.set(look.pitch, look.yaw, 0); };
let last = 0, t0 = 0;
function frame(now) { const dt = Math.min(.05, (now - last) / 1000 || 0); last = now;
  if (mode === 'walk') { step(dt); place(); } else if (mode === 'tour') { tt += dt; tourAt(tt); if (tt > TOUR.at(-1)[0] + 1) { mode = 'intro'; $('#intro').classList.remove('off'); } } else { t0 += dt; const a = Math.sin(t0 * .05) * .16; camera.position.copy(V(-96 + a * 160, -262, -6 + 3 * Math.sin(t0 * .07))); camera.lookAt(tgt.copy(V(innerWidth > 900 ? 26 : 0, 0, 14))); }
  exposure(dt); scene.userData.tick?.(now / 1000); renderer.render(scene, camera); }

for (const [n, p] of Object.entries(PLACES)) { const b = document.createElement('button'); b.textContent = n; b.onclick = () => { goto(p); canvas.focus(); }; $('#places').append(b); }
{ const b = document.createElement('button'); b.textContent = 'Tour'; b.onclick = tour; $('#places').append(b); }
$('#walk').onclick = () => start(PLACES.Steps); $('#tour').onclick = tour;
try {
  await load(); resize(); $('#walk').textContent = 'Walk in'; $('#walk').disabled = $('#tour').disabled = false; $('#bar').style.visibility = 'hidden';
  if (Q.has('shot')) { $('#intro').classList.add('off'); }
  else renderer.setAnimationLoop(frame);
  // still frames for checking and for rendering the tour to video
  window.memorial = { ready: true, info: () => ({ ...renderer.info.render }), still(p, l, fov = 62) { camera.fov = fov; camera.updateProjectionMatrix(); camera.position.copy(V(...p)); camera.lookAt(V(...l)); exposure(-1); scene.userData.tick?.(3); renderer.render(scene, camera); }, at(t) { const v = new THREE.Vector3(); let i = 0; while (i < TOUR.length - 2 && TOUR[i + 1][0] <= t) i++; cr(cp, i, Math.min(1, (t - TOUR[i][0]) / (TOUR[i + 1][0] - TOUR[i][0])), v); return [v.x / FT, -v.z / FT, v.y / FT]; }, tour(t) { tourAt(t); exposure(-1); scene.userData.tick?.(t); renderer.render(scene, camera); }, walk: { pos, look, can, ground, step, goto }, length: TOUR.at(-1)[0] };
} catch (e) { console.error(e); $('#walk').textContent = 'The memorial could not load'; window.memorial = { error: String(e) }; }
