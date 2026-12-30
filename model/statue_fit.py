"""statue.glb -> refs/statue.npz : level the base, scale to 19 ft, turn to plan axes (faces north, -y)"""
import struct, json, os, numpy as np
from PIL import Image
H = os.path.dirname(os.path.abspath(__file__)); b = open(H+'/out/statue.glb', 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20+n]); B = b[28+n:]
def acc(i): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; k = {'VEC3': 3, 'SCALAR': 1}[a['type']]; return np.frombuffer(B, {5126: 'f4', 5125: 'u4', 5123: 'u2'}[a['componentType']], a['count']*k, v.get('byteOffset', 0)+a.get('byteOffset', 0)).reshape(-1, k)
p = j['meshes'][0]['primitives'][0]; V = acc(p['attributes']['POSITION']).astype(float); F = acc(p['indices']).reshape(-1, 3).astype(np.int64)
u, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True); V = u; F = inv.ravel()[F]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
vol = np.einsum('ij,ij->i', V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()/6; F = F if vol > 0 else F[:, ::-1]
def rot(t, r): c, s = np.cos(t), np.sin(t); C, S = np.cos(r), np.sin(r); return np.array([[C, -S, 0], [S, C, 0], [0, 0, 1]])@np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
T = V[F]; fn = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]); A = np.linalg.norm(fn, axis=1)/2; C = T.mean(1); best = (-1,); dn = fn/(2*A[:, None]+1e-15)
for t in np.radians(np.arange(-25, 25.1, .5)):       # the pitch and roll that leave the widest flat underside
    for r in np.radians(np.arange(-4, 4.1, 1)):
        R = rot(t, r); y = C@R[1]; k = (y < np.quantile(y, .0005)+.02) & (dn@R[1] < -.97); s = A[k].sum(); best = max(best, (s, t, r))
print('volume', round(vol, 4), 'pitch', np.degrees(best[1]), 'roll', np.degrees(best[2]), 'flat area', best[0]); V = V@rot(*best[1:]).T
V[:, 1] -= V[:, 1].min(); V *= 19/V[:, 1].max(); base = V[V[:, 1] < .8]; V[:, 0] -= (base[:, 0].min()+base[:, 0].max())/2; V[:, 2] -= (base[:, 2].min()+base[:, 2].max())/2
P = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1); N = np.zeros_like(P); f = np.cross(P[F[:, 1]]-P[F[:, 0]], P[F[:, 2]]-P[F[:, 0]])
for k in range(3): np.add.at(N, F[:, k], f)
N /= np.linalg.norm(N, axis=1)[:, None]+1e-12; print('size ft', np.ptp(P, 0), 'base', np.ptp(base, 0), len(F), 'tris'); np.savez_compressed(H+'/../refs/statue.npz', P=P.astype('f4'), N=N.astype('f4'), I=F.astype('u4'))
rg = np.random.default_rng(0); A = np.linalg.norm(f, axis=1); k = rg.choice(len(F), 2500000, p=A/A.sum()); a, c = rg.random((2, len(k))); q = a+c > 1; a[q], c[q] = 1-a[q], 1-c[q]; w = np.stack([1-a-c, a, c], 1); Q = np.einsum('ij,ijk->ik', w, P[F[k]]); M = np.einsum('ij,ijk->ik', w, N[F[k]]); out = []
for g in (0, 40, 90, 180, 270):
    c_, s_ = np.cos(np.radians(g)), np.sin(np.radians(g)); X = Q[:, 0]*c_-Q[:, 1]*s_*-1; D = -(Q[:, 0]*-s_+Q[:, 1]*c_); m = M[:, 0]*c_+M[:, 1]*s_; d = -(M[:, 0]*-s_+M[:, 1]*c_); x = (X*47+230).astype(int).clip(0, 459); y = (920-Q[:, 2]*47).astype(int).clip(0, 939); o = np.argsort(D); im = np.zeros((940, 460)); im[y[o], x[o]] = .15+.85*np.clip(m*-.5+M[:, 2]*.6+d*.6, 0, 1)[o]; out.append(im)
Image.fromarray((np.hstack(out)*255).astype('uint8')).save(H+'/out/st.png')
