// Everything beyond the measured building: basin, far shore, Washington Monument, trees. Placed by eye, not surveyed.
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
export function grounds(scene, { THREE, V, FT, sunDir, sky }) {
  const rnd = (s => () => ((s = Math.imul(s ^ s >>> 15, 2246822507) + 0x6d2b79f5 | 0, (s ^ s >>> 13) >>> 0) / 4294967296))(77);
  const lit = (c, k = 1) => new THREE.MeshLambertMaterial({ color: c, emissive: new THREE.Color(c).multiplyScalar(.42 * k), emissiveIntensity: 1 });
  // land: south, east and west of the memorial, cut away on the basin side
  const sh = new THREE.Shape(), n = 40; sh.moveTo(-3200, 900); sh.lineTo(-3200, -150); sh.lineTo(-320, -170); for (let i = 0; i <= n; i++) { const a = Math.PI * (1.25 + .5 * i / n); sh.lineTo(Math.cos(a) * 232, Math.sin(a) * 232); } sh.lineTo(320, -170); sh.lineTo(3200, -150); sh.lineTo(3200, 3000); sh.lineTo(-3200, 3000);
  const land = new THREE.Mesh(new THREE.ShapeGeometry(sh), lit(0x55653f)); land.rotation.x = -Math.PI / 2; land.scale.set(FT, FT, 1); land.position.y = -25.0 * FT; land.material.side = THREE.DoubleSide; land.receiveShadow = true; scene.add(land);
  // water
  const wm = new THREE.ShaderMaterial({ uniforms: { t: { value: 0 }, sky: { value: sky }, sun: { value: sunDir } }, vertexShader: 'varying vec3 p;void main(){vec4 w=modelMatrix*vec4(position,1.);p=w.xyz;gl_Position=projectionMatrix*viewMatrix*w;}', fragmentShader: `
    uniform float t;uniform sampler2D sky;uniform vec3 sun;varying vec3 p;
    vec2 g2(vec2 p){p=vec2(dot(p,vec2(127.1,311.7)),dot(p,vec2(269.5,183.3)));return fract(sin(p)*43758.5453)*2.-1.;}
    float gn(vec2 p){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);return mix(mix(dot(g2(i),f),dot(g2(i+vec2(1,0)),f-vec2(1,0)),u.x),mix(dot(g2(i+vec2(0,1)),f-vec2(0,1)),dot(g2(i+1.),f-1.),u.x),u.y);}
    float h(vec2 q){float a=0.,w=1.;mat2 r=mat2(.8,.6,-.6,.8);vec2 d=vec2(t*.35,t*.22);for(int i=0;i<4;i++){a+=w*gn(q*vec2(.55,.9)+d);q=r*q*1.93;d=-d*1.25;w*=.5;}return a;}
    void main(){vec3 v=normalize(p-cameraPosition);float d=length(p-cameraPosition),k=.13/(1.+d*.045);vec2 q=p.xz*.9;float e=.06;
      vec3 n=normalize(vec3(-(h(q+vec2(e,0.))-h(q))/e*k,1.,-(h(q+vec2(0.,e))-h(q))/e*k));vec3 r=reflect(v,n);r.y=abs(r.y)+.02;r=normalize(r);
      vec2 uv=vec2(atan(r.z,r.x)*.15915494+.5,asin(clamp(r.y,-1.,1.))*.31830989+.5);vec3 s=texture2D(sky,uv).rgb*4.;
      float f=.03+.97*pow(1.-max(dot(-v,n),0.),5.);vec3 c=mix(vec3(.035,.06,.055),s*.9,f);c+=vec3(1.,.8,.55)*pow(max(dot(r,sun),0.),700.)*14.*f;
      gl_FragColor=vec4(c,1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }` });
  const water = new THREE.Mesh(new THREE.PlaneGeometry(7000 * FT, 5000 * FT), wm); water.rotation.x = -Math.PI / 2; water.position.copy(V(0, -1900, -26.6)); scene.add(water); scene.userData.tick = t => { wm.uniforms.t.value = t; };
  // far shore across the basin, a hazy band of trees, and the Washington Monument
  const haze = (c, h) => new THREE.MeshBasicMaterial({ color: new THREE.Color(c).lerp(new THREE.Color(0xb9c3c6), h) });
  const shore = new THREE.Mesh(new THREE.BoxGeometry(9000 * FT, 4 * FT, 1600 * FT), haze(0x55703a, .35)); shore.position.copy(V(0, -2900, -25)); scene.add(shore);
  const blob = [], dm = new THREE.Matrix4(), base = new THREE.IcosahedronGeometry(1, 1);
  for (let i = 0; i < 520; i++) { const g = base.clone(), s = 26 + rnd() * 26, x = (rnd() - .5) * 9000, y = -2130 - rnd() * 260; g.applyMatrix4(dm.makeScale(s * FT * 1.2, s * FT, s * FT)); const p = V(x, y, -20 + s * .55); g.translate(p.x, p.y, p.z); blob.push(g); }
  scene.add(new THREE.Mesh(mergeGeometries(blob), haze(0x33502a, .42)));
  const ob = new THREE.CylinderGeometry(17.2 * FT * Math.SQRT2, 27.5 * FT * Math.SQRT2, 500 * FT, 4, 1); ob.rotateY(Math.PI / 4); const cap = new THREE.ConeGeometry(17.2 * FT * Math.SQRT2, 55 * FT, 4); cap.rotateY(Math.PI / 4); cap.translate(0, 277.5 * FT, 0);
  const wmnt = new THREE.Mesh(mergeGeometries([ob, cap]), new THREE.MeshLambertMaterial({ color: 0xd9d2c4, emissive: 0x77818a, emissiveIntensity: .9 })); wmnt.position.copy(V(-340, -2960, 262)); scene.add(wmnt);
  // trees near the memorial: trunk plus leaf cards on a few canopy lobes
  const cv = document.createElement('canvas'); cv.width = cv.height = 256; const c = cv.getContext('2d');
  for (let i = 0; i < 520; i++) { const a = rnd() * 6.283, r = Math.sqrt(rnd()) * 112, g = 70 + rnd() * 90; c.fillStyle = `rgb(${g * .78 | 0},${g * .98 | 0},${g * .5 | 0})`; c.save(); c.translate(128 + Math.cos(a) * r, 128 + Math.sin(a) * r); c.rotate(rnd() * 6.283); c.beginPath(); c.ellipse(0, 0, 9 + rnd() * 5, 4 + rnd() * 2, 0, 0, 6.283); c.fill(); c.restore(); }
  const lt = new THREE.CanvasTexture(cv); lt.colorSpace = THREE.SRGBColorSpace; lt.anisotropy = 4;
  const cards = [], q = new THREE.Quaternion(), eu = new THREE.Euler(), one = new THREE.Vector3(1, 1, 1);
  const lobes = []; for (let i = 0; i < 9; i++) { const a = i * 2.4, r = i ? 4.4 + rnd() * 4.5 : 0; lobes.push([Math.cos(a) * r, 15 + rnd() * 8 + (i ? 0 : 5), Math.sin(a) * r, 4.4 + rnd() * 2]); }
  for (const [x, y, z, r] of lobes) for (let i = 0; i < 26; i++) { const g = new THREE.PlaneGeometry(4.6 * FT, 4.6 * FT), u = rnd() * 2 - 1, a = rnd() * 6.283, s = Math.sqrt(1 - u * u), d = new THREE.Vector3(Math.cos(a) * s, u, Math.sin(a) * s); g.applyMatrix4(dm.compose(new THREE.Vector3((x + d.x * r) * FT, (y + d.y * r * .8) * FT, (z + d.z * r) * FT), q.setFromEuler(eu.set(rnd() * 6, rnd() * 6, rnd() * 6)), one)); const no = g.attributes.normal; d.y += .35; d.normalize(); for (let k = 0; k < 4; k++) no.setXYZ(k, d.x, d.y, d.z); cards.push(g); }
  const leaf = mergeGeometries(cards), tr = new THREE.CylinderGeometry(.5 * FT, .95 * FT, 17 * FT, 7); tr.translate(0, 8.5 * FT, 0);
  const spots = []; const add = (x, y, z, s) => spots.push([x, y, z, s]);
  for (let i = 0; i < 34; i++) { const a = -2.35 + 4.7 * i / 43 + (rnd() - .5) * .07; if (Math.abs(a) < .24) continue; const r = 168 + rnd() * 6; add(Math.sin(a) * r, Math.cos(a) * r, -20.35, .8 + rnd() * .45); }
  for (let i = 0; i < 95; i++) { const a = -2.0 + 4.0 * rnd(), r = 250 + rnd() * 420; add(Math.sin(a) * r, Math.cos(a) * r, -25, .9 + rnd() * .8); }
  for (const s of [1, -1]) for (let i = 0; i < 4; i++) add(s * (112 + rnd() * 18), -66 + i * 21 + rnd() * 6, -8.4, .62 + rnd() * .22);
  const mk = (g, m) => { const im = new THREE.InstancedMesh(g, m, spots.length); spots.forEach(([x, y, z, s], i) => im.setMatrixAt(i, dm.compose(V(x, y, z - .3), q.setFromEuler(eu.set(0, i * 2.4, 0)), one.clone().multiplyScalar(s)))); im.castShadow = im.receiveShadow = true; im.frustumCulled = false; scene.add(im); return im; };
  const lm = new THREE.MeshLambertMaterial({ map: lt, alphaTest: .5, side: THREE.DoubleSide, emissive: 0xffffff, emissiveMap: lt, emissiveIntensity: .36 }); mk(leaf, lm); mk(tr, lit(0x4a3b2d));
}
