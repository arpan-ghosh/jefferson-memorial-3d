"""scene.npz + bake -> site/public: memorial.glb (compressed), lightmap, sky, walk map"""
import os, sys, json, struct, subprocess, numpy as np
from PIL import Image
from textures import TILE
HERE = os.path.dirname(os.path.abspath(__file__)); PUB = os.path.join(HERE, '..', 'site', 'public'); OUT = os.path.join(HERE, 'out'); FT = .3048
RANGE = 2.2      # lightmap value stored as white (radiance off a pure white surface)
def glb(path, meshes):
    J = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[], buffers=[]); B = bytearray()
    def acc(a, ty, ct, tgt, mm=False):
        while len(B) % 4: B.append(0)
        J['bufferViews'].append(dict(buffer=0, byteOffset=len(B), byteLength=a.nbytes, target=tgt)); B.extend(a.tobytes()); d = dict(bufferView=len(J['bufferViews'])-1, componentType=ct, count=len(a) if ty != 'SCALAR' else a.size, type=ty)
        if mm: d['min'] = a.min(0).tolist(); d['max'] = a.max(0).tolist()
        J['accessors'].append(d); return len(J['accessors'])-1
    for n, (P, N, U, L, I) in meshes.items():
        sw = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1).astype(np.float32); t = TILE.get(n, (16, 16)); u = (U/np.array(t)+(.5 if n == 'floorgrid' else 0)).astype(np.float32); J['materials'].append(dict(name=n))
        at = dict(POSITION=acc(sw(P)*np.float32(FT), 'VEC3', 5126, 34962, True), NORMAL=acc(sw(N), 'VEC3', 5126, 34962))
        if n not in ('letters', 'carved', 'bronze'): at.update(TEXCOORD_0=acc(u, 'VEC2', 5126, 34962), TEXCOORD_1=acc(L.astype(np.float32), 'VEC2', 5126, 34962))
        J['meshes'].append(dict(name=n, primitives=[dict(attributes=at, indices=acc(I.astype(np.uint32).ravel(), 'SCALAR', 5125, 34963), material=len(J['materials'])-1)])); J['nodes'].append(dict(mesh=len(J['meshes'])-1, name=n)); J['scenes'][0]['nodes'].append(len(J['nodes'])-1)
    while len(B) % 4: B.append(0)
    J['buffers'] = [dict(byteLength=len(B))]; j = json.dumps(J).encode(); j += b' '*(-len(j) % 4)
    open(path, 'wb').write(struct.pack('<4sII', b'glTF', 2, 12+8+len(j)+8+len(B))+struct.pack('<I4s', len(j), b'JSON')+j+struct.pack('<I4s', len(B), b'BIN\0')+bytes(B))
def model():
    d = np.load(os.path.join(OUT, 'scene.npz')); m = {k: [d[f'{k}/{c}'] for c in 'PNULI'] for k in sorted({k.split('/')[0] for k in d.files})}; raw = os.path.join(OUT, 'raw.glb'); glb(raw, m)
    subprocess.run([os.path.join(HERE, '..', 'site', 'node_modules', '.bin', 'gltfpack'), '-i', raw, '-o', os.path.join(PUB, 'memorial.glb'), '-cc', '-kv', '-km', '-kn', '-vp', '16', '-vtf', '-vn', '10'], check=True, stdout=subprocess.DEVNULL)
    open(os.path.join(PUB, 'walk.bin'), 'wb').write(open(os.path.join(OUT, 'walk.bin'), 'rb').read())
def enc(a): return (np.clip(np.where(a <= .0031308, a*12.92, 1.055*np.power(np.maximum(a, 1e-9), 1/2.4)-.055), 0, 1)*255+np.random.default_rng(2).random(a.shape)*.98).clip(0, 255).astype(np.uint8)
def light():
    b = os.path.join(OUT, 'bake'); L = np.load(b+'/lm_sky_dn.npy').astype(np.float32)+np.load(b+'/lm_ind_dn.npy').astype(np.float32)
    print('lightmap mean', L.mean(), 'p50 p95 p99', np.percentile(L[::4, ::4], [50, 95, 99])); Image.fromarray(enc(L/RANGE)).save(os.path.join(PUB, 'light.webp'), quality=93, method=4)
    s = np.load(b+'/sky.npy').astype(np.float32)[::-1]; print('sky p50 max', np.percentile(s[:512], [50, 99]), s.max()); Image.fromarray(enc(s/4)).save(os.path.join(PUB, 'sky.webp'), quality=98)
if __name__ == '__main__':
    os.makedirs(PUB, exist_ok=True); w = sys.argv[1:] or ['model', 'light']; [globals()[k]() for k in w]; print({f: os.path.getsize(os.path.join(PUB, f))//1024 for f in os.listdir(PUB) if '.' in f}, 'KB')
