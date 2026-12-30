"""Jefferson Memorial, built from the HABS DC-4 measured drawings.

Units are feet. x = right on the plan, y = up on the plan (SOUTH), z = up.
The portico faces -y (north). z = 0 is the memorial room floor.
Angles are measured from +y (south) towards +x.
Every surface is a grid patch, so each gets its own clean lightmap rectangle.
Writes out/scene.npz (per material: P, N, UV0, UV1, I) and out/walk.npz.
"""
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
rad = math.radians
ATLAS = 4096

# ---- levels and radii read from the drawings -------------------------------
COL_TOP = 39.25                    # sheet 25: interior order 39'-3"
AMB = COL_TOP - 41.07              # sheet 24: exterior order 41'-0 7/8"; tops align
R_FRIEZE = 41.07; R_OUT_COL = 72.8; R_OUT_FACE = 74.95
INNER_COLS = [(sx*6.5, sy*y) for sy in (1, -1) for y in (42.7, 51.8) for sx in (1, -1)] + \
             [(sy*y, sx*6.5) for sy in (1, -1) for y in (42.7, 51.8) for sx in (1, -1)]
OUTER_COLS = [(R_OUT_COL*math.sin(rad(a)), R_OUT_COL*math.cos(rad(a)), a) for a in range(-125, 126, 10)]
PORTICO_COLS = [(s*x, -92.8) for x in (43.0, 31.1, 19.0, 6.57) for s in (1, -1)] + [(s*x, -81.35) for x in (43.0, 19.0) for s in (1, -1)]
Z1, Z2, Z3, Z4, Z5 = -7.92, -10.49, -17.22, -20.35, -24.76     # sheet 16: "bottom of steps"
LAWN = -8.4

patches = []   # (mat, P[nu,nv,3], UV0[nu,nv,2], flat, chart_id, (u0..)[nu], (v0..)[nv])
charts = []    # (w, h) in feet * density

def chart(w, h, dens): charts.append((max(w*dens, 1.5), max(h*dens, 1.5))); return len(charts)-1

def cum(P):
    d = np.linalg.norm(np.diff(P, axis=0), axis=1); return np.concatenate([[0], np.cumsum(d)])

def add_grid(P, mat, uv0=None, dens=8, flat=False, flip=False, ch=None, cu=None, cv=None, away=None):
    """P[nu,nv,3]. Chart coordinates follow arc length through the middle of the patch."""
    P = np.asarray(P, float)
    if away is not None:      # orient so the surface faces away from this point
        n = np.cross(P[1:, :-1]-P[:-1, :-1], P[:-1, 1:]-P[:-1, :-1]); c = (P[1:, 1:]+P[:-1, :-1])/2; flip = float((n*(c-np.asarray(away))).sum()) < 0
    if flip: P = P[::-1]; uv0 = None if uv0 is None else uv0[::-1]; cu = None if cu is None else cu[::-1]
    lu = max((cum(P[:, j]) for j in (0, P.shape[1]//2, -1)), key=lambda a: a[-1])
    lv = max((cum(P[i]) for i in (0, P.shape[0]//2, -1)), key=lambda a: a[-1])
    if uv0 is None: uv0 = np.stack(np.meshgrid(lu, lv, indexing='ij'), -1)
    if ch is None:
        ch = chart(lu[-1], lv[-1], dens); cu = lu/max(lu[-1], 1e-6); cv = lv/max(lv[-1], 1e-6)
    patches.append((mat, P, np.asarray(uv0, float), flat, ch, np.asarray(cu, float), np.asarray(cv, float)))

def arc(r, a0, a1, step=2.5, cx=0, cy=0):
    n = max(2, int(abs(a1-a0)/step)+1); a = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx+r*np.sin(a), cy+r*np.cos(a)], 1)

def curve(d0, z0, d1, z1, kind, n=5):
    """small moulding curves between two profile points"""
    t = np.linspace(0, 1, n)
    if kind == 'ovolo': s, c = np.sin(t*np.pi/2), 1-np.cos(t*np.pi/2); return [(d0+(d1-d0)*a, z0+(z1-z0)*b) for a, b in zip(s, c)]
    if kind == 'cavetto': s, c = np.sin(t*np.pi/2), 1-np.cos(t*np.pi/2); return [(d0+(d1-d0)*b, z0+(z1-z0)*a) for a, b in zip(s, c)]
    return [(d0+(d1-d0)*(t_-math.sin(2*math.pi*t_)/(2*math.pi)*.9), z0+(z1-z0)*t_) for t_ in t]    # cyma

def polyseg(pts):  # straight profile -> one hard-edged segment per edge
    return [[pts[i], pts[i+1]] for i in range(len(pts)-1)]

def joined(segs):
    out = []
    for s in segs:
        if out and math.dist(out[-1][-1], s[0]) > .008: out.append([out[-1][-1], s[0]])
        out.append(list(s))
    return out

def sweep(path, segs, mat, dens=8, side=1, closed=False, hard=20, v0=None):
    """Sweep profile segments [(d,z)...] along a plan path. d is offset to the right of travel * side."""
    P = np.asarray(path, float); segs = joined(segs)
    if len(P) > 3 and np.allclose(P[0], P[-1]): P = P[:-1]; closed = True
    n = len(P)
    T = np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    Nrm = np.stack([T[:, 1], -T[:, 0]], 1)*side
    M = np.zeros_like(P); cut = [0]
    for i in range(n):
        a = Nrm[(i-1) % len(Nrm)] if (closed or i > 0) else Nrm[0]
        b = Nrm[i % len(Nrm)] if (closed or i < n-1) else Nrm[-1]
        M[i] = (a+b)/max(1+a@b, .15)
        if 0 < i < n-1 and a@b < math.cos(rad(hard)): cut.append(i)
    if closed: P = np.vstack([P, P[:1]]); M = np.vstack([M, M[:1]]); n += 1
    cut.append(n-1); lu = cum(P)
    segs = [np.asarray(s, float) for s in segs]; hs = [cum(s) for s in segs]; H = sum(h[-1] for h in hs)
    rising = segs[-1][-1, 1] > segs[0][0, 1]   # profiles drawn upward wind the other way
    for a, b in zip(cut[:-1], cut[1:]):
        w = max(cum(P[a:b+1]+M[a:b+1]*s[0, 0])[-1] for s in segs)
        ch = chart(w, H, dens); cu = (lu[a:b+1]-lu[a])/(lu[b]-lu[a]); h0 = 0
        for s, h in zip(segs, hs):
            G = np.zeros((b-a+1, len(s), 3))
            G[:, :, :2] = P[a:b+1, None] + M[a:b+1, None]*s[None, :, :1]; G[:, :, 2] = s[None, :, 1]
            horiz = abs(s[-1, 1]-s[0, 1]) < abs(s[-1, 0]-s[0, 0])
            vv = (s[:, 0] if horiz else s[:, 1])
            uv = np.stack(np.meshgrid(lu[a:b+1], vv, indexing='ij'), -1)
            add_grid(G, mat, uv, flip=((side > 0) != rising), ch=ch, cu=cu, cv=(h0+h)/H); h0 += h[-1]

def rect(x0, x1, y0, y1, z, mat, up=True, dens=6, n=(2, 2)):
    X, Y = np.meshgrid(np.linspace(x0, x1, n[0]), np.linspace(y0, y1, n[1]), indexing='ij')
    add_grid(np.stack([X, Y, np.full_like(X, z)], -1), mat, np.stack([X, Y], -1), dens, flip=not up)

def ring(r0, r1, a0, a1, z, mat, up=True, dens=6, step=2.5, nr=2):
    a = np.radians(np.linspace(a0, a1, max(2, int(abs(a1-a0)/step)+1))); r = np.linspace(r0, r1, nr)
    A, R = np.meshgrid(a, r, indexing='ij'); X, Y = R*np.sin(A), R*np.cos(A)
    uv = np.stack([X, Y], -1) if mat in ('floorgrid', 'grass') else np.stack([A*round((r0+r1)/2*2*np.pi/4.3)*4.3/(2*np.pi), R], -1)
    add_grid(np.stack([X, Y, np.full_like(X, z)], -1), mat, uv, dens, flip=not up)

def steps(d0, z0, run, rise, n):
    """n risers going down and outward"""
    pts = [(d0, z0)]; t = run/n; r = rise/n
    for i in range(n): pts += [(d0+t*i, z0-r*(i+1)), (d0+t*(i+1), z0-r*(i+1))]
    return pts

# ---- columns ----------------------------------------------------------------
def column(x, y, z0, h, rb, rt, mat, face, dens=8):
    """Attic base, entasis shaft, Ionic capital. face = plan angle the volutes face."""
    k = rb/2.42; th = np.linspace(0, 2*np.pi, 41)
    base = [[(3.17, 0), (3.17, .22)], [(3.17, .22), (3.05, .25)],
            [(3.05+.16*math.sin(t), .25+.32*(1-math.cos(t))) for t in np.linspace(0, np.pi, 9)],
            [(2.86, .89), (2.86, .95)], curve(2.86, .95, 2.74, 1.10, 'cavetto', 4)+curve(2.74, 1.10, 2.78, 1.25, 'ovolo', 4)[1:],
            [(2.78+.1*math.sin(t), 1.25+.21*(1-math.cos(t))) for t in np.linspace(0, np.pi, 7)],
            [(2.66, 1.67), (2.66, 1.9)], [(2.66, 1.9), (2.55, 1.9)], curve(2.55, 1.9, 2.42, 2.4, 'cavetto', 5)]
    base = [[(a*k, b*k) for a, b in s] for s in base]
    zs = np.linspace(2.4*k, h-1.45*k, 12); t = (zs-zs[0])/(zs[-1]-zs[0])
    shaft = [(rt+(rb-rt)*(1-max(0, (q-.28)/.72)**1.7), z) for q, z in zip(t, zs)]
    neck = [(rt, h-1.45*k), (rt*1.05, h-1.42*k), (rt*1.05, h-1.3*k)]
    ech = curve(rt*1.05, h-1.3*k, rt*1.32, h-.75*k, 'ovolo', 6)
    segs = joined(base+[shaft]+polyseg(neck)+[ech]); L = [cum(np.array(s)) for s in segs]; H = sum(l[-1] for l in L)
    ch = chart(2*np.pi*rb, H, dens); acc = 0
    for s, l in zip(segs, L):
        s = np.array(s); G = np.zeros((len(th), len(s), 3))
        G[..., 0] = x+np.outer(np.sin(th), s[:, 0]); G[..., 1] = y+np.outer(np.cos(th), s[:, 0]); G[..., 2] = z0+s[None, :, 1]
        add_grid(G, mat, np.stack(np.meshgrid(th*rb*1.05, z0+s[:, 1], indexing='ij'), -1), flip=True, ch=ch, cu=th/(2*np.pi), cv=(acc+l)/H); acc += l[-1]
    capital(x, y, z0+h, rt, k, mat, face, dens)

def capital(x, y, ztop, rt, k, mat, face, dens):
    a = rad(face); f = np.array([math.sin(a), math.cos(a)]); s = np.array([math.cos(a), -math.sin(a)])
    def W(u, w, z): u, w, z = np.broadcast_arrays(np.asarray(u, float), np.asarray(w, float), np.asarray(z, float)); return np.stack([x+u*s[0]+w*f[0], y+u*s[1]+w*f[1], ztop+z], -1)
    ctr = np.array([x, y, ztop-.9*k])
    def at(u, w, z): return W(u, w, z).reshape(3)
    # abacus
    hw = 2.45*k
    c = [(-hw, -hw), (-hw, hw), (hw, hw), (hw, -hw)]
    for (u0, w0), (u1, w1) in zip(c, c[1:]+c[:1]):
        q = 1-.16/2.45
        add_grid(np.stack([W(np.array([u0, u1])*m, np.array([w0, w1])*m, z) for m, z in ((q, -.3*k), (q*1.01, -.2*k), (1, -.08*k), (1, 0))], 1), mat, dens=dens*.7, away=ctr)
    g = np.array([-hw, hw])*.94; add_grid(W(g[:, None], g[None, :], -.3*k), mat, dens=dens*.7, away=ctr+[0, 0, 5])
    # bolsters: a scroll cylinder each side, waisted in the middle, with a spiral ridge on the two faces
    R0 = 1.12*k; cx = 2.17*k; cz = -1.46*k; depth = 2.12*k
    th = np.linspace(0, 2*np.pi, 25); w = np.linspace(-1, 1, 11); rr = R0*(.66+.34*np.abs(w)**1.6)
    for sg in (-1, 1):
        U = sg*cx+np.outer(np.cos(th), rr); Z = cz+(R0-rr)[None, :]*.55+np.outer(np.sin(th), rr)
        add_grid(W(U, (w*depth)[None, :], Z), mat, dens=dens*.6, away=at(sg*cx, 0, cz))
        for fr in (-1, 1):
            r = np.array([1, .97, .9])*R0
            face_w = fr*depth
            add_grid(W(sg*cx+np.outer(np.cos(th), [R0, 0.02]), face_w-fr*.004, cz+np.outer(np.sin(th), [R0, .02])), mat, dens=dens*.7, away=ctr)
            n = 64; t = np.linspace(0, 1, n); ph = t*2*np.pi*2.6; rs = .81*k*(1-t)**1.05+.17*k; wd = (.13-.07*t)*k
            c0, s0 = np.cos(np.pi/2-ph*sg), np.sin(np.pi/2-ph*sg)     # winds outward and down from the top
            prof = [(-1, -.06), (-.6, .07), (.6, .07), (1, -.06)]
            add_grid(np.stack([W(sg*cx+(rs+wd*p)*c0, face_w+fr*q*k, cz+(rs+wd*p)*s0) for p, q in prof], 1), mat, dens=dens*.35, away=ctr)
            e = np.linspace(0, np.pi/2, 4); add_grid(np.stack([W(sg*cx+.2*k*math.cos(b)*np.cos(th), face_w+fr*.14*k*math.sin(b), cz+.2*k*math.cos(b)*np.sin(th)) for b in e], 1), mat, dens=dens*.4, away=ctr)
    # the band joining the scrolls, front and back, and the egg row under it
    for fr in (-1, 1):
        u = np.linspace(-cx, cx, 9)
        dip = -.10*k*(1-(u/cx)**2)
        add_grid(np.stack([W(u, fr*(depth-.02), -.34*k), W(u, fr*(depth-.02), -.62*k+dip)], 1), mat, dens=dens*.7, away=ctr)
        add_grid(np.stack([W(u, fr*(depth-.02), -.62*k+dip), W(u, fr*(depth-.32*k), -.70*k+dip)], 1), mat, dens=dens*.7, away=ctr)
        for i in (-1, 0, 1):
            t2 = np.linspace(0, np.pi, 9); b = np.linspace(0, np.pi, 7)
            add_grid(W(i*.62*k+.25*k*np.outer(np.sin(b), np.cos(t2)), fr*(rt*1.12)+fr*.3*k*np.outer(np.sin(b), np.sin(t2)), -1.02*k+.33*k*np.cos(b)[:, None]*np.ones(9)[None]), mat, dens=dens*.35, away=ctr)

# ---- entablatures -----------------------------------------------------------
def ext_entab(z, scale=1.0, cyma=True):
    """sheet 24, d = projection from the frieze face"""
    s = polyseg([(-.02, z), (-.02, z+.62), (.04, z+.62), (.04, z+1.45), (.09, z+1.45), (.09, z+2.75)])
    s += [curve(.09, z+2.75, .34, z+3.25, 'cyma')]+polyseg([(.34, z+3.25), (.42, z+3.25), (.42, z+3.45), (0, z+3.48), (0, z+6.44)])
    s += [curve(0, z+6.44, .38, z+6.86, 'cyma')]+polyseg([(.38, z+6.86), (.45, z+6.86), (.45, z+7.55), (.85, z+7.55)])
    s += [curve(.85, z+7.62, 1.22, z+8.05, 'ovolo')]+polyseg([(1.22, z+8.05), (2.24, z+8.0), (2.24, z+8.85), (2.4, z+8.85), (2.4, z+9.1)])
    return s+[curve(2.4, z+9.1, 3.05, z+9.95, 'cyma', 7)]+polyseg([(3.05, z+9.95), (3.1, z+10.3), (0, z+10.36)])

def int_entab(z):
    """sheet 25, d = projection into the room"""
    s = polyseg([(-.04, z), (-.04, z+.78), (0, z+.78), (0, z+1.7), (.04, z+1.7), (.04, z+2.65)])
    s += [curve(.04, z+2.65, .27, z+3.1, 'cyma')]+polyseg([(.27, z+3.1), (.27, z+3.26), (0, z+3.26), (0, z+6.09)])
    s += [curve(0, z+6.09, .38, z+6.45, 'cyma')]+polyseg([(.38, z+6.45), (.42, z+6.45), (.42, z+7.1), (.76, z+7.1)])
    s += [curve(.76, z+7.1, 1.05, z+7.34, 'ovolo')]+polyseg([(1.05, z+7.34), (1.95, z+7.34), (1.95, z+8.15), (2.1, z+8.15), (2.1, z+8.4)])
    s += [curve(2.1, z+8.4, 2.86, z+9.2, 'cyma', 7)]+polyseg([(2.86, z+9.2), (2.9, z+9.46), (.55, z+9.46), (.55, z+11.4)])
    return s+[curve(.55, z+11.4, .22, z+11.95, 'cyma')]+polyseg([(.22, z+11.95), (0, z+11.98)])

def boxes(centres, tang, norm, w, d, z0, z1, mat, dens=5):
    """dentils: small boxes, front, two sides and underside"""
    for c, t, n in zip(centres, tang, norm):
        A = c-t*w/2; B = c+t*w/2; F = n*d
        front = np.array([[[*(A+F), z0], [*(A+F), z1]], [[*(B+F), z0], [*(B+F), z1]]])
        wrap = np.array([[[*p, z0], [*p, z1]] for p in (A, A+F, B+F, B)])
        add_grid(wrap, mat, dens=dens, flat=True, away=(*(c-n), z0))
        add_grid(np.array([[[*A, z0], [*(A+F), z0]], [[*B, z0], [*(B+F), z0]]]), mat, dens=dens*.6, flat=True, away=(*c, z1+5))

def dentils(path, off, pitch, w, d, z0, z1, mat, side):
    P = np.asarray(path, float)
    for a, b in zip(P[:-1], P[1:]):
        L = np.linalg.norm(b-a)
        t = (b-a)/L; n = np.array([t[1], -t[0]])*side; m = max(1, int(round(L/pitch)))
        c = [a+t*(L*(i+.5)/m)+n*off for i in range(m)]
        boxes(c, [t]*m, [n]*m, w, d, z0, z1, mat)

# ---- coffers ----------------------------------------------------------------
def coffer(surf, u0, u1, v0, v1, mu, mv, depth, mat, dens, levels=((1, 0), (.77, 1), (.46, 2), (.33, 3)), flip=True):
    """surf(u, v, depth)->xyz. One cell with a stepped square recess; mu, mv = margin fraction of the cell."""
    def axis(m):
        h = .5-m; br = [(0, 0), (.5-h, 0)]
        for (f, _), k in zip(levels[:3], (1, 2, 3)): br.append((.5-h*f+.012, k)); br.append((.5-h*(levels[k][0])-.0, k))
        br = br[:-1]; pts = [b[0] for b in br]
        return pts+[1-p for p in pts[::-1]], [b[1] for b in br]+[b[1] for b in br[::-1]]
    pu, ku = axis(mu); pv, kv = axis(mv)
    K = np.minimum.outer(np.array(ku), np.array(kv)).astype(float)
    U, V = np.meshgrid(u0+(u1-u0)*np.array(pu), v0+(v1-v0)*np.array(pv), indexing='ij')
    add_grid(surf(U, V, K*depth/3), mat, dens=dens, flat=True, flip=flip)

# ============================ THE BUILDING ===================================
RAKE = True; CHEEK = False
W, F, L, G, S = 'marble', 'floor', 'limestone', 'granite', 'plain'

def columns():
    for x, y, a in OUTER_COLS: column(x, y, AMB, 41.07, 2.42, 2.05, 'column', a)
    for x, y in PORTICO_COLS: column(x, y, AMB, 41.07, 2.42, 2.05, 'column', 0)
    for x, y in INNER_COLS: column(x, y, 0, 39.25, 2.28, 1.96, 'column', 0 if abs(y) > 20 else 90)

def pier_profile(z0, dado=False):
    h = COL_TOP-z0
    s = polyseg([(.62, z0), (.62, z0+.25)])+[[(.62-.14+.14*math.sin(t), z0+.25+.32*(1-math.cos(t))) for t in np.linspace(0, np.pi, 7)]]
    s += polyseg([(.36, z0+.89), (.36, z0+1.0)])+[curve(.36, z0+1.0, .3, z0+1.25, 'cavetto', 4)]
    s += [[(.3+.08*math.sin(t), z0+1.25+.2*(1-math.cos(t))) for t in np.linspace(0, np.pi, 6)]]+polyseg([(.2, z0+1.65), (.2, z0+1.85)])+[curve(.2, z0+1.85, 0, z0+2.3, 'cavetto', 4)]
    if dado: s += polyseg([(0, z0+2.3), (0, z0+5.1)])+[curve(0, z0+5.1, .22, z0+5.5, 'cyma')]+polyseg([(.22, z0+5.5), (.22, z0+5.8), (0, z0+6)])
    s += polyseg([(0, z0+(6 if dado else 2.3)), (0, COL_TOP-1.95), (.07, COL_TOP-1.95), (.07, COL_TOP-1.75), (0, COL_TOP-1.7), (0, COL_TOP-1.25)])
    s += [curve(0, COL_TOP-1.25, .3, COL_TOP-.7, 'ovolo')]+polyseg([(.3, COL_TOP-.7), (.3, COL_TOP-.3), (.38, COL_TOP-.12), (.38, COL_TOP)])
    return s

def piers():
    ri, rp, ro = 41.95, 41.35, 54.5
    for m in (1, -1):                       # mirror east/west
        for north in (False, True):
            a0, a1 = 22.0, 68.0
            if north: a0, a1 = 112.0, 158.3
            pil = 5.2                       # pilaster width in degrees at the inner face
            inner = np.vstack([arc(rp, a0, a0+pil), arc(ri, a0+pil, a1-pil), arc(rp, a1-pil, a1)])
            side0 = arc(ro, a0+.6, a0+.6)[:1]
            if not north:
                side1 = arc(ro, a1-.6, a1-.6)[:1]
                inside = np.vstack([arc(ro, a0+.9, a0+.9)[:1], side0, inner, side1, arc(ro, a1-.9, a1-.9)[:1]]); outer = np.vstack([arc(ro-.2, a0+.6, a0+.6)[:1], arc(ro, a0+.6, a0+5), arc(ro-.6, a0+5, a1-5), arc(ro, a1-5, a1-.6), arc(ro-.2, a1-.6, a1-.6)[:1]])
            else:
                inside = np.vstack([arc(ro, a0+.9, a0+.9)[:1], side0, inner, [[15.6, -41.0], [15.6, -56.0], [15.8, -56.0]]])
                outer = np.vstack([arc(ro-.2, a0+.6, a0+.6)[:1], arc(ro, a0+.6, a0+5), arc(ro-.6, a0+5, 133.4), [[54.2, -51.1], [45.6, -58.6], [45.6, -72.2], [39.4, -72.2]]])
            SOLID.append(np.vstack([inside, ([[17, -56], [17, -72.2]] if north else np.zeros((0, 2))), outer[::-1]])*[m, 1])
            for path, z0, dado, sd in ((inside, 0, True, 1), (outer, AMB, False, -1)):
                p = path*np.array([m, 1]); sweep(p, pier_profile(z0, dado), W, side=sd*m, dens=9)
            if north:
                p = np.array([[23.2, -72.2], [17.0, -72.2], [17.0, -56.0], [15.6, -56.0], [15.6, -55.8]])*np.array([m, 1])
                sweep(p, pier_profile(AMB), W, side=-m, dens=9); niche(m*31.3, m)

def niche(cx, m):
    R, zs, yf = 7.3, 24.6, -72.2
    a = np.linspace(-np.pi/2, np.pi/2, 25); z = np.array([AMB, zs])
    G0 = np.zeros((25, 2, 3)); G0[..., 0] = cx+R*np.sin(a)[:, None]; G0[..., 1] = yf+R*np.cos(a)[:, None]; G0[..., 2] = z
    add_grid(G0, W, np.stack(np.meshgrid(a*R, z, indexing='ij'), -1), 8, flip=False)
    e = np.linspace(0, np.pi/2, 13); H = np.zeros((25, 13, 3))
    H[..., 0] = cx+R*np.outer(np.sin(a), np.cos(e)); H[..., 1] = yf+R*np.outer(np.cos(a), np.cos(e)); H[..., 2] = zs+R*np.sin(e)
    add_grid(H, W, np.stack(np.meshgrid(a*R, zs+e*R, indexing='ij'), -1), 8, flip=False)
    t = np.linspace(0, np.pi, 41); rows = []
    for q in (0, 1):
        X = R*np.cos(t); Z = R*np.sin(t)
        if q:
            s = np.minimum(8.1/np.maximum(np.abs(np.cos(t)), 1e-6), (COL_TOP-zs)/np.maximum(np.sin(t), 1e-6)); X = s*np.cos(t); Z = s*np.sin(t)
        rows.append(np.stack([cx+X, np.full(41, yf), zs+Z], 1))
    Q = np.stack(rows, 1); add_grid(Q, W, Q[..., [0, 2]], 8, flip=True)
    for s in (-1, 1): 
        Q = np.array([[[cx+s*R, yf, AMB], [cx+s*R, yf, zs]], [[cx+s*8.1, yf, AMB], [cx+s*8.1, yf, zs]]]); add_grid(Q, W, Q[..., [0, 2]], 8, flip=(s < 0))
    for r0, r1, y in ((R, R+.35, -.22), (R+.35, R+.8, -.12)):            # archivolt
        Q = np.stack([np.stack([cx+r*np.cos(t), np.full(41, yf+dy), zs+r*np.sin(t)], 1) for r, dy in ((r0, 0), (r0, y), (r1, y), (r1, 0))], 1)
        add_grid(Q, S, dens=6, flat=True, flip=True)
    a2 = arc(R, -90, 90, 7.5, cx, yf); sweep(a2, polyseg([(0, zs-.9), (.18, zs-.8), (.18, zs-.25), (.3, zs-.1), (.3, zs), (0, zs)]), S, side=1, dens=6)

def interior():
    full = arc(R_FRIEZE, 0, 360, 2.5)
    sweep(full, int_entab(COL_TOP), L, side=1, dens=9)
    c = arc(R_FRIEZE-.42, 0, 360, 360/250); dentils(c, 0, 9, .62, .34, COL_TOP+6.5, COL_TOP+7.1, L, 1)
    # dome: hemisphere r 41, springing at 51.25; 24 x 5 coffers
    zc, R = COL_TOP+11.98, 41.05
    def dome(U, V, d): A, E = np.radians(U), np.radians(V); r = R+d; return np.stack([r*np.cos(E)*np.sin(A), r*np.cos(E)*np.cos(A), zc+r*np.sin(E)], -1)
    rows = [(3.2, 15.0), (18.0, 28.9), (31.6, 41.0), (43.3, 51.3), (53.1, 59.4)]
    edges = [1.7, 16.5, 30.2, 42.2, 52.2, 60.6]
    for i, (lo, hi) in enumerate(rows):
        e0, e1 = edges[i], edges[i+1]
        for k in range(24):
            # shift cells so the margins on either side of the recess are right
            c = (lo+hi)/2; h = max(c-e0, e1-c); 
            coffer(dome, k*15-7.5, k*15+7.5, e0, e1, .1, ((lo-e0)+(e1-hi))/2/(e1-e0), 1.15-.12*i, L, 7, flip=False)
    def plain(e0, e1, n):
        a = np.linspace(0, 360, 97); e = np.linspace(e0, e1, n); U, V = np.meshgrid(a, e, indexing='ij'); add_grid(dome(U, V, 0*U), L, dens=7)
    plain(0, 1.7, 2); plain(60.6, 89.9, 12)
    # floor
    ring(0.05, 34.2, 0, 360, 0, 'floorgrid', dens=9, nr=6); ring(34.2, 55.6, 0, 360, 0, F, dens=9, nr=4)
    rect(-16, 16, -55.0, -50, .004, F)
    for a in (0, 90, 180, 270):          # close the ends of each opening above the pier tops
        for e in (-22, 22):
            t = rad(a+e); o = np.array([math.sin(t), math.cos(t)]); m_ = arc(47, a, a)[0]
            add_grid(np.array([[[*(o*r_), z_] for z_ in (COL_TOP-.02, COL_TOP+3.35)] for r_ in (45.1, 50.1)]), S, dens=6, away=(*(2*o*47-m_), COL_TOP+1.6))
    # openings: beams over the two column rows, ceiling between
    for a in (0, 90, 180, 270):
        ring(R_FRIEZE, 45.2, a-24, a+24, COL_TOP, S, up=False); ring(50.0, 54.9, a-24, a+24, COL_TOP, S, up=False)
        ring(45.2, 50.0, a-24, a+24, COL_TOP+3.3, S, up=False)
        z = COL_TOP; pr = polyseg([(0, z), (0, z+.8), (.05, z+.8), (.05, z+1.7), (.1, z+1.7), (.1, z+2.7), (.35, z+3.0), (.35, z+3.3)])
        sweep(arc(45.2, a-24, a+24), pr, S, side=-1, dens=7); sweep(arc(50.0, a-24, a+24), pr, S, side=1, dens=7)
    for a in (45, 135, 225, 315):
        ring(R_FRIEZE, 42.6, a-24, a+24, COL_TOP-.01, S, up=False); ring(53.4, 54.95, a-24, a+24, COL_TOP-.01, S, up=False)
    # benches on the four walls
    for a in (45, 135, 225, 315):
        bench(a)

def bench(a):
    w = 8.2; r0, r1 = 36.6, 39.0
    da = math.degrees(w/2/38); z = 1.55
    sweep(np.vstack([arc(r0, a-da, a+da), arc(r1, a+da, a-da)]), polyseg([(-1.2, z-.38), (0, z-.38), (.12, z-.3), (.12, z-.05), (.05, z), (-1.2, z)]), S, side=1, closed=True, dens=6)
    for t in (-.82, -.28, .28, .82):
        c = arc(37.8, a+da*t, a+da*t)[0]; f = c/np.linalg.norm(c); s = np.array([f[1], -f[0]])
        p = [c-f*.95-s*.32, c-f*.95+s*.32, c+f*.95+s*.32, c+f*.95-s*.32]
        sweep(p, polyseg([(.1, 0), (.1, .2), (0, .25), (0, z-.45), (.08, z-.38)]), S, side=1, closed=True, dens=5)

def ambulatory():
    ring(52.5, 76.0, -150, 150, AMB, F, dens=8, nr=4)
    # three low steps up to each opening (south, east, west), and straight ones on the north
    for a in (0, 90, 270):
        for i in range(2): 
            r = 55.6+(1.35*(2-i)); z = AMB+(-AMB)*(i+1)/3
            sweep(arc(r, a-21.8, a+21.8), polyseg([(0, AMB), (0, z), (-2.6, z)]), F, side=-1, dens=7)
        sweep(arc(55.6, a-21.8, a+21.8), polyseg([(0, AMB), (0, 0), (-.8, 0)]), F, side=-1, dens=7)
    sweep([(-15.6, -55.0), (15.6, -55.0)], [[(p[0]-0, p[1]) for p in s] for s in polyseg([(0, 0)]+steps(0, 0, 3.6, -AMB, 3)[1:])], F, side=1, dens=7)
    rng = 134
    z = COL_TOP; prof = polyseg([(0, z), (0, z+.7), (.05, z+.7), (.05, z+1.5), (.1, z+1.5), (.1, z+2.6)])+[curve(.1, z+2.6, .4, z+3.2, 'cyma')]
    top = [(.4, z+3.3), (.9, z+3.3), (.9, z+4.6), (1.5, z+4.9), (1.5, z+5.8), (2.2, z+6.1), (2.2, z+6.9)]
    sweep(arc(54.9, -rng, rng), prof+polyseg([(.4, z+3.2)]+top), S, side=-1, dens=7)
    sweep(arc(70.75, -rng, rng), prof+polyseg([(.4, z+3.2)]+top), S, side=1, dens=7)
    ring(57.1, 68.55, -rng, rng, z+6.9, S, up=False, dens=7, nr=5)
    ring(70.75, R_OUT_FACE+.05, -143, 143, z, S, up=False, dens=7)

def exterior():
    E = arc(R_OUT_FACE, -143.05, 143.05)
    side = [[45.05, -59.9], [45.05, -94.85], [-45.05, -94.85], [-45.05, -59.9]]
    en = ext_entab(COL_TOP); block = polyseg([(0, COL_TOP+10.36), (.02, COL_TOP+13.4), (-.12, COL_TOP+13.65), (-.12, COL_TOP+13.9), (-2.2, COL_TOP+13.9), (-2.2, COL_TOP+12.6)])
    sweep(E, en+block, W, side=-1, dens=6); sweep(side, en, W, side=-1, dens=6)
    fine = arc(R_OUT_FACE+.45, -143, 143, 286/int(R_OUT_FACE*rad(286)/.98)); dentils(fine, 0, 9, .66, .4, COL_TOP+6.92, COL_TOP+7.56, W, -1)
    for a, b in zip(side[:-1], side[1:]):
        o = np.array(b)-np.array(a); o = np.array([o[1], -o[0]])/np.linalg.norm(o)*-1
        dentils([np.array(a)+o*.45, np.array(b)+o*.45], 0, .98, .66, .4, COL_TOP+6.92, COL_TOP+7.56, W, -1)
    # roof ring, drum, stepped courses and the shallow outer dome (sheets 11, 12)
    ring(54, 73.2, -150, 150, COL_TOP+12.6, S, dens=2)
    prof = polyseg([(54.7, 51), (54.7, 62.1)])+[curve(54.7, 62.1, 55.4, 62.9, 'cyma')]+polyseg([(55.4, 62.9), (55.4, 63.3), (54.7, 63.4), (54.7, 64.2), (47.2, 64.2), (47.2, 69.0)])
    prof += [curve(47.2, 69.0, 47.9, 69.6, 'cyma')]+polyseg([(47.9, 69.6), (47.9, 70.2), (45.35, 70.2), (45.35, 72.3), (43.3, 72.4), (43.3, 74.4), (41.4, 74.5), (41.4, 76.2), (39.7, 76.3), (39.7, 77.8), (38.1, 77.9)])
    Rk = 49.5; a0 = math.asin(38.1/Rk); prof += [[(Rk*math.sin(q), 95.69-Rk+Rk*math.cos(q)) for q in np.linspace(a0, .001, 16)]]
    sweep(arc(1.0, 0, 360, 3.75)*1, [[(r-1.0, z) for r, z in s] for s in prof], W, side=-1, dens=3)

def portico():
    z = COL_TOP; H = 6.8
    rect(-46.4, 46.4, -96.16, -54.0, AMB, F, dens=8)
    # soffits of the beams, then their inner faces
    for x0, x1, y0, y1 in ((-45.1, 45.1, -94.9, -90.75), (-45.1, -40.95, -90.75, -72), (40.95, 45.1, -90.75, -72), (-21.05, -16.95, -90.75, -72), (16.95, 21.05, -90.75, -72)):
        rect(x0, x1, y0, y1, z, S, up=False, dens=7)
    pr = polyseg([(0, z), (0, z+.7), (.05, z+.7), (.05, z+1.5), (.1, z+1.5), (.1, z+2.6)])+[curve(.1, z+2.6, .5, z+3.3, 'cyma')]+polyseg([(.5, z+3.3), (.5, z+3.6), (.15, z+3.6), (.15, z+H)])
    for m in (1, -1):
        sweep(np.array([[21.05, -72.2], [21.05, -90.75], [40.95, -90.75], [40.95, -72.2]])*[m, 1], pr, S, side=-m, closed=True, dens=7)
        f = lambda U, V, d: np.stack([U, V, z+H+d], -1)
        xs = np.linspace(21.2, 40.8, 3)*m
        for i in range(2):
            for j in range(2): coffer(f, *sorted((xs[i], xs[i+1])), -90.6+j*9.1, -90.6+(j+1)*9.1, .13, .13, .9, S, 7)
    sweep([(16.95, -55.0), (16.95, -90.75), (-16.95, -90.75), (-16.95, -55.0)], pr, S, side=1, closed=True, dens=7)
    # barrel vault over the centre bay: segment, half span 16.8, rise 9.4
    hs, rise = 16.8, 9.4; Rv = (hs*hs+rise*rise)/(2*rise); zc = z+H+rise-Rv; am = math.degrees(math.asin(hs/Rv))
    def vault(U, V, d): A = np.radians(U); r = Rv+d; return np.stack([r*np.sin(A), V, zc+r*np.cos(A)], -1)
    ed = np.linspace(-am, am, 6)
    for i in range(5):
        for j in range(4): coffer(vault, ed[i], ed[i+1], -90.6+j*8.0, -90.6+(j+1)*8.0, .14, .14, 1.0, S, 7)
    A, V = np.meshgrid(np.linspace(-am, am, 21), [-58.6, -55.0], indexing='ij'); add_grid(vault(A, V, 0*A), S, dens=7, flip=True)
    x = hs*np.sin(np.radians(np.linspace(-am, am, 21)))/math.sin(rad(am)); zt = zc+np.sqrt(np.maximum(Rv**2-x**2, 0))
    for y, fl in ((-55.05, True), (-90.7, False)):
        Q = np.stack([np.stack([x, np.full(21, y), np.full(21, z+3)], 1), np.stack([x, np.full(21, y), zt], 1)], 1); add_grid(Q, S, dens=6, away=(0, y+(5 if fl else -5), z+6))
    rect(-17, 17, -55.05, -49.5, z, S, up=False, dens=7)
    # pediment: raking cornice, tympanum, gable roof (sheet 21)
    apex, eave, hw, yf = z+21.25, z+10.45, 48.5, -94.85
    sl = (apex-eave)/hw; q = 1/math.sqrt(1+sl*sl)
    prof = polyseg([(-.9, -4.3), (0.38, -4.0), (.45, -3.95), (.45, -3.25), (.85, -3.25)])+[curve(.85, -3.2, 1.22, -2.75, 'ovolo')]+polyseg([(1.22, -2.75), (2.24, -2.8), (2.24, -1.7), (2.4, -1.65), (2.4, -1.4)])+[curve(2.4, -1.4, 3.05, -.4, 'cyma', 7)]+polyseg([(3.05, -.4), (3.1, 0)])
    for m in (1, -1):
        for s in joined(prof):
            s = np.array(s); Q = np.zeros((2, len(s), 3))
            for i, xx in enumerate((hw, 0)): Q[i, :, 0] = m*xx; Q[i, :, 1] = yf-s[:, 0]; Q[i, :, 2] = (apex if i else eave)+s[:, 1]/q
            add_grid(Q, W, dens=6, flip=(m < 0) != RAKE)
        e = np.array([q_ for s_ in joined(prof) for q_ in s_]); Q = np.stack([np.stack([np.full(len(e), m*hw), yf-e[:, 0], eave+e[:, 1]/q], 1), np.stack([np.full(len(e), m*hw), np.full(len(e), yf+.9), eave+e[:, 1]/q], 1)], 1); add_grid(Q, W, dens=4, away=(0, yf, eave))
        n = 48
        for i in range(n):
            xx = m*(hw-6-(hw-6)*(i+.5)/n)*1.0; zz = apex-abs(xx)*sl-3.2/q; t = np.array([1, 0, -sl*m]); a = np.array([xx, yf-.45, zz])
            if zz < z+9.6: continue
            c = [a-t*.33, a+t*.33]; o = np.array([0, -.4, 0]); dn = np.array([0, 0, -.62])
            add_grid(np.array([[c[0]+dn, c[0]], [c[0]+o+dn, c[0]+o], [c[1]+o+dn, c[1]+o], [c[1]+dn, c[1]]]), W, dens=5, flat=True, flip=False)
        Q = np.array([[[m*48.6, yf-3.1, eave-1.5*sl], [m*48.6, -43.5, eave-1.5*sl]], [[0, yf-3.1, apex], [0, -43.5, apex]]]); add_grid(Q, 'roof', np.array([[[0, 0], [0, 60]], [[50, 0], [50, 60]]], float), 3, away=(0, -60, 0))
    Q = np.array([[[-hw, yf+.9, eave-1.2], [-hw, yf+.9, eave-1.1]], [[0, yf+.9, eave-1.2], [0, yf+.9, apex-2]], [[hw, yf+.9, eave-1.2], [hw, yf+.9, eave-1.1]]]); add_grid(Q, W, Q[..., [0, 2]], 6)
    rect(-45, 45, yf-2.3, yf+1, z+9.4, S, dens=3)

PANELS = {45: """WE HOLD THESE TRUTHS TO BE SELF-|EVIDENT: THAT ALL MEN ARE CREATED|EQUAL, THAT THEY ARE ENDOWED BY THEIR|CREATOR WITH CERTAIN INALIENABLE|RIGHTS, AMONG THESE ARE LIFE, LIBERTY|AND THE PURSUIT OF HAPPINESS, THAT|TO SECURE THESE RIGHTS GOVERNMENTS|ARE INSTITUTED AMONG MEN. WE···|SOLEMNLY PUBLISH AND DECLARE, THAT|THESE COLONIES ARE AND OF RIGHT|OUGHT TO BE FREE AND INDEPENDENT|STATES···AND FOR THE SUPPORT OF THIS|DECLARATION, WITH A FIRM RELIANCE|ON THE PROTECTION OF DIVINE|PROVIDENCE, WE MUTUALLY PLEDGE|OUR LIVES, OUR FORTUNES AND OUR|SACRED HONOUR.""",
135: """ALMIGHTY GOD HATH CREATED THE|MIND FREE. ALL ATTEMPTS TO INFLUENCE|IT BY TEMPORAL PUNISHMENTS OR|BURTHENS···ARE A DEPARTURE FROM|THE PLAN OF THE HOLY AUTHOR OF|OUR RELIGION···NO MAN SHALL BE|COMPELLED TO FREQUENT OR SUPPORT|ANY RELIGIOUS WORSHIP OR MINISTRY|OR SHALL OTHERWISE SUFFER ON|ACCOUNT OF HIS RELIGIOUS OPINIONS|OR BELIEF, BUT ALL MEN SHALL BE|FREE TO PROFESS AND BY ARGUMENT|TO MAINTAIN, THEIR OPINIONS IN|MATTERS OF RELIGION. I KNOW|BUT ONE CODE OF MORALITY FOR|MEN WHETHER ACTING SINGLY OR|COLLECTIVELY.""",
225: """GOD WHO GAVE US LIFE GAVE US|LIBERTY. CAN THE LIBERTIES OF A|NATION BE SECURE WHEN WE HAVE|REMOVED A CONVICTION THAT THESE|LIBERTIES ARE THE GIFT OF GOD?|INDEED I TREMBLE FOR MY COUNTRY|WHEN I REFLECT THAT GOD IS JUST,|THAT HIS JUSTICE CANNOT SLEEP FOR-|EVER. COMMERCE BETWEEN MASTER|AND SLAVE IS DESPOTISM. NOTHING|IS MORE CERTAINLY WRITTEN IN THE|BOOK OF FATE THAN THAT THESE|PEOPLE ARE TO BE FREE. ESTABLISH|THE LAW FOR EDUCATING THE COMMON|PEOPLE. THIS IT IS THE BUSINESS|OF THE STATE TO EFFECT AND ON|A GENERAL PLAN.""",
315: """I AM NOT AN ADVOCATE FOR FREQUENT|CHANGES IN LAWS AND CONSTITUTIONS,|BUT LAWS AND INSTITUTIONS MUST GO|HAND IN HAND WITH THE PROGRESS|OF THE HUMAN MIND. AS THAT BECOMES|MORE DEVELOPED, MORE ENLIGHTENED,|AS NEW DISCOVERIES ARE MADE, NEW|TRUTHS DISCOVERED AND MANNERS AND|OPINIONS CHANGE, WITH THE CHANGE|OF CIRCUMSTANCES, INSTITUTIONS|MUST ADVANCE ALSO TO KEEP PACE|WITH THE TIMES. WE MIGHT AS WELL|REQUIRE A MAN TO WEAR STILL THE|COAT WHICH FITTED HIM WHEN A BOY|AS CIVILIZED SOCIETY TO REMAIN|EVER UNDER THE REGIMEN OF THEIR|BARBAROUS ANCESTORS."""}
FRIEZE = "I HAVE SWORN UPON THE ALTAR OF GOD ETERNAL HOSTILITY AGAINST EVERY FORM OF TYRANNY OVER THE MIND OF MAN"
SOLID = []; letters = []   # (mat, P, N, I) loose triangles, unlit by the lightmap
_g = {}
def glyph(ch):
    """triangulated outline of one letter: verts (em units), tris, advance"""
    if ch in _g: return _g[ch]
    from fontTools.ttLib import TTFont; from fontTools.pens.recordingPen import DecomposingRecordingPen
    import mapbox_earcut as ec
    if 'font' not in _g: _g['font'] = TTFont(os.path.join(HERE, '..', 'refs', 'Cinzel.ttf'))
    f = _g['font']; gs = f.getGlyphSet(); em = f['head'].unitsPerEm; nm = f.getBestCmap()[ord(ch)]; pen = DecomposingRecordingPen(gs); gs[nm].draw(pen); loops, cur = [], []
    for op, a in pen.value:
        if op == 'moveTo': cur = [a[0]]
        elif op == 'lineTo': cur.append(a[0])
        elif op == 'qCurveTo':
            p = list(a); on = []
            for i in range(len(p)-1): on.append((p[i], p[i+1] if i == len(p)-2 else ((p[i][0]+p[i+1][0])/2, (p[i][1]+p[i+1][1])/2)))
            for c, e in on:
                s = cur[-1]
                for t in (.25, .5, .75, 1): cur.append(((1-t)**2*s[0]+2*t*(1-t)*c[0]+t*t*e[0], (1-t)**2*s[1]+2*t*(1-t)*c[1]+t*t*e[1]))
        elif op in ('closePath', 'endPath') and len(cur) > 2: loops.append(np.array(cur if cur[0] != cur[-1] else cur[:-1], float)/em)
    area = lambda q: .5*np.sum(q[:, 0]*np.roll(q[:, 1], -1)-np.roll(q[:, 0], -1)*q[:, 1])
    V, T, n = [], [], 0
    if loops:
        sg = np.sign(area(max(loops, key=lambda q: abs(area(q))))); outer = [q for q in loops if np.sign(area(q)) == sg]; holes = [q for q in loops if np.sign(area(q)) != sg]
        for o in outer:
            lo, hi = o.min(0), o.max(0); hs = [h for h in holes if (h.mean(0) > lo).all() and (h.mean(0) < hi).all()]
            v = np.vstack([o]+hs).astype(np.float64); T.append(np.asarray(ec.triangulate_float64(v, np.cumsum([len(q) for q in [o]+hs]).astype(np.uint32))).reshape(-1, 3).astype(int)+n); V.append(v); n += len(v)
    _g[ch] = (np.vstack(V) if V else np.zeros((0, 2)), np.vstack(T) if T else np.zeros((0, 3), int), f['hmtx'][nm][0]/em, loops); return _g[ch]

CAP = .70     # Cinzel cap height, em
def line_layout(txt, size, width=None):
    adv = [glyph(c)[2]*size if c != ' ' else .32*size for c in txt]; extra = 0 if width is None else (width-sum(adv))/max(1, len(txt)-1); x = []; q = 0
    for a in adv: x.append(q); q += a+extra
    return x, q-extra
def put(ch, size, place, mat):
    """place(u, v, h) -> xyz (n,3), u to the reader's right, h = out of the wall"""
    V, T, _, loops = glyph(ch)
    if not len(V): return
    P = place(V[:, 0]*size, V[:, 1]*size, .03); fn = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); out = place(np.zeros(1), np.zeros(1), 1.)[0]-place(np.zeros(1), np.zeros(1), 0.)[0]
    T = np.where((fn@out)[:, None] < 0, T[:, ::-1], T); letters.append((mat, P, np.repeat(out[None], len(P), 0), T))
def curved(r, a0, z):       # inside of a cylinder; the reader's right is increasing plan angle
    def place(u, v, h): t = rad(a0)+np.asarray(u)/r; q = r-h; return np.stack([q*np.sin(t), q*np.cos(t), z+np.broadcast_to(v, t.shape)], 1)
    return place

def inscriptions():
    r = 41.95
    for a, txt in PANELS.items():
        L_ = txt.split('|'); s = .57
        for i, t in enumerate(L_):
            last = i == len(L_)-1; xs, w = line_layout(t, s, None if last else 10.6)
            for ch, x in zip(t, xs): put(ch, s, curved(r, a+math.degrees((x-w/2)/r), 27.1-1.027*i), 'letters')
        wreath(a, r, 29.9)
    s = 2.0/CAP; t = FRIEZE; xs, w = line_layout(t, s); C = 2*math.pi*R_FRIEZE; ex = (C-13-w)/(len(t)-1)
    for i, (ch, x) in enumerate(zip(t, xs)): put(ch, s, curved(R_FRIEZE, math.degrees((6.5+x+ex*i)/R_FRIEZE), 42.95), 'carved')
    q = np.radians(90+36*np.arange(10)); st = np.stack([np.cos(q), np.sin(q)], 1)*np.where(np.arange(10) % 2, .3, .78)[:, None]; 
    for sa in (-2.6, 2.6):
      pl = curved(R_FRIEZE, sa, 43.9); P = pl(np.r_[0, st[:, 0]], np.r_[0, st[:, 1]], .03); T = np.array([[0, 1+i, 1+(i+1) % 10] for i in range(10)]); letters.append(('carved', P, np.repeat([[0, -1., 0]], 11, 0), T if np.cross(P[1]-P[0], P[2]-P[0])[1] < 0 else T[:, ::-1]))
    for txt, s, z in (("THOMAS JEFFERSON", .36, 4.45), ("1743 – 1826", .27, 3.95)):
        xs, w = line_layout(txt, s, None); ys = lambda zz: -3.15-.1*(5.55-zz)/2.95
        for ch, x in zip(txt, xs):
            put(ch, s, (lambda x0, z0: lambda u, v, h: np.stack([x0+np.asarray(u), np.broadcast_to(ys(z0+np.asarray(v)), np.shape(u))-h, np.broadcast_to(z0+np.asarray(v), np.shape(u))], 1))(x-w/2, z), 'letters')

def wreath(a, r, z):
    pl = curved(r, a, z); R = 1.25
    for sg in (-1, 1):
        for i in range(17):
            t = -math.pi/2+sg*(.12+i*.158); c = np.array([R*math.cos(t), R*math.sin(t)]); d = np.array([-math.sin(t), math.cos(t)])*sg; n = np.array([math.cos(t), math.sin(t)])
            for k, o in ((0, 0), (1, .75), (-1, -.75)):
                e = d*math.cos(o)+n*math.sin(o); e /= np.linalg.norm(e); q = np.array([-e[1], e[0]]); b = c+n*.10*k; ln = .46
                pts = np.array([b, b+e*ln*.45+q*.115, b+e*ln, b+e*ln*.45-q*.115, b+e*ln*.5]); h = np.array([.05, .06, .07, .06, .15+.03*(k == 0)])
                P = pl(pts[:, 0], pts[:, 1], h); T = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]); ctr = pl(np.zeros(1), np.zeros(1), 5.)[0]
                fn = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); T = np.where((fn@(ctr-P[4]))[:, None] < 0, T[:, ::-1], T); P = P[T].reshape(-1, 3); fn = np.cross(P[1::3]-P[0::3], P[2::3]-P[0::3]); letters.append(('letters', P, np.repeat(fn/np.linalg.norm(fn, axis=1)[:, None], 3, 0), np.arange(12).reshape(-1, 3)))

def statue_base():
    """octagonal black granite pedestal on a grey marble ring (sheets 8, 12, 16)"""
    def octo(hx, hy, c): return np.array([(-hx+c, -hy), (hx-c, -hy), (hx, -hy+c), (hx, hy-c), (hx-c, hy), (-hx+c, hy), (-hx, hy-c), (-hx, -hy+c)])
    sweep(octo(7.4, 7.4, 3.5)*[1, 1], polyseg([(0, 0), (0, .5), (-3.0, .5)]), 'greymarble', side=1, closed=True, dens=9)
    p = polyseg([(1.9, .5), (1.9, 1.2)])+[curve(1.9, 1.2, .75, 2.1, 'cavetto', 7)]+polyseg([(.75, 2.1), (.6, 2.25), (.6, 2.45), (.1, 2.6), (0, 5.55), (.22, 5.65), (.22, 6.0), (-.4, 6.05), (-3.2, 6.05)])
    sweep(octo(3.15, 3.15, 1.0), p, 'blackgranite', side=1, closed=True, dens=9)
    s = np.load(os.path.join(HERE, '..', 'refs', 'statue.npz')); letters.append(('bronze', s['P'].astype(float)+[0, 0, 6.03], s['N'].astype(float), s['I'].astype(int)))

def grounds():
    for i in range(3):
        r = 76.0+5.333*i; z = AMB-(AMB-LAWN)*i/3; z1 = AMB-(AMB-LAWN)*(i+1)/3
        sweep(arc(r, -152, 152), polyseg([(0, z), (0, z1), (5.34, z1)]), G, side=-1, dens=5)
    # north stairs (sheets 7, 16)
    U = [[46.4, -58], [46.4, -96.16], [-46.4, -96.16], [-46.4, -58]]
    p = steps(0, AMB, 14.68, AMB-Z1, 12)+[(20.06, Z1)]; q = steps(20.06, Z1, 5.375, Z1-Z2, 5)
    sweep(U, polyseg(p+q[1:]+[(29, Z2)]), G, side=-1, dens=5)
    rect(-86.9, 86.9, -136.8, -93.6, Z2+.01, G, dens=5)
    sweep([(84.9, -136.8), (-84.9, -136.8)], polyseg(steps(0, Z2, 16.0, Z2-Z3, 13)+[(24.0, Z3)]), G, side=-1, dens=5)
    sweep([[97, -136], [97, -160.8], [-97, -160.8], [-97, -136]], polyseg([(-14, Z3)]+steps(0, Z3, 6.66, Z3-Z4, 6)), G, side=-1, dens=5)
    front = np.vstack([[[126, -186]], arc(210, 154.0, 206.0, 2, 0, 2.7), [[-126, -186]]])
    sweep(front, polyseg([(-1.5, Z4)]+steps(0, Z4, 9.2, Z4-Z5, 8)), G, side=-1, dens=4)
    x = front[1:-1, 0]; Q = np.stack([np.stack([x, np.full(len(x), -150.0), np.full(len(x), Z4)], 1), np.stack([x, front[1:-1, 1]-.2, np.full(len(x), Z4)], 1)], 1); add_grid(Q, G, Q[..., :2], 4, flip=False)
    for m in (1, -1):
        rect(*sorted((m*91, m*126)), -186.2, -140, Z4, G, dens=4)
        b = np.array([[84.9, -134.2], [100.4, -134.2], [100.4, -149.7], [84.9, -149.7]])*[m, 1]
        sweep(b[::-1] if CHEEK else b, polyseg([(0, Z4), (0, -11.6), (.45, -11.3), (.45, -10.6), (0, -10.5), (0, -9.4), (-7.75, -9.4)]), G, side=-m, closed=True, dens=5)
        w = np.vstack([arc(147, 0, 138.4), [[97.4, -110.0], [97.4, -134.3]]])*[m, 1]
        sweep(w, polyseg([(0, Z4), (0, LAWN+.3), (.35, LAWN+.5), (.35, LAWN+1.4), (-1.6, LAWN+1.4), (-1.6, LAWN)]), G, side=-m, dens=3)
        rect(*sorted((m*86.9, m*97.4)), -134, -93.6, LAWN-.01, 'grass', dens=2); rect(*sorted((m*66.4, m*97.4)), -93.6, -58, LAWN-.01, 'grass', dens=2)
        lw = np.array([[86.9, -134.3], [86.9, -93.6], [66.4, -93.6]])*[m, 1]
        sweep(lw, polyseg([(0, Z2), (0, LAWN+.5), (-1.2, LAWN+.5), (-1.2, LAWN)]), G, side=m, dens=4)
        o = np.vstack([arc(210.7, 0, 141.5), [[126, -168], [126, -186.2]]])*[m, 1]
        sweep(o, polyseg([(0, -28), (0, Z4+.2), (.3, Z4+.4), (.3, Z4+1.1), (-1.5, Z4+1.1), (-1.5, Z4)]), G, side=-m, dens=2)
    ring(92, 145.6, -139, 139, LAWN, 'grass', dens=2, nr=4)
    ring(147, 188, -147, 147, Z4, 'grass', dens=1.5, nr=3); ring(188, 199, -147, 147, Z4+.02, G, dens=2); ring(199, 209.5, -147, 147, Z4, 'grass', dens=1.5)

def walk():
    """floor height and blocked cells for the walkthrough, 0.5 ft grid"""
    c = .5; xs = np.arange(-216, 216, c)+c/2; ys = np.arange(-222, 216, c)+c/2; X, Y = np.meshgrid(xs, ys); R = np.hypot(X, Y); ax = np.abs(X); H = np.full(X.shape, -99.)
    def up(mask, z): H[mask] = np.maximum(H, z)[mask]
    ramp = lambda t, a, b: a+(b-a)*np.clip(t, 0, 1)
    up(R < 209, Z4); fr = np.where(ax < 92, np.sqrt(np.maximum(210**2-X**2, 0))-2.7, 186.); d = -Y-fr
    up((ax < 125) & (Y < -138) & (d < 0), Z4); up((ax < 125) & (d >= 0) & (d < 9.4), ramp(d/9.2, Z4, Z5))
    d = np.maximum(ax-97, -160.8-Y); up((Y < -134) & (d < 0), Z3); up((Y < -134) & (d >= 0) & (d < 6.66), ramp(d/6.66, Z3, Z4))
    up((ax < 85) & (Y > -152.8) & (Y < -136.8), ramp((-136.8-Y)/16, Z2, Z3)); up((ax < 86.4) & (Y >= -136.8) & (Y < -93.6), Z2)
    up(((R < 145) & ((Y > -60) | (ax > 67))) | ((ax > 87.5) & (ax < 95.5) & (Y > -134) & (Y < -90)), LAWN)
    d = np.maximum(ax-46.4, -96.16-Y); m = Y < -56
    up(m & (d < 0), AMB); up(m & (d >= 0) & (d < 20.06), ramp(d/14.68, AMB, Z1)); up(m & (d >= 20.06) & (d < 25.5), ramp((d-20.06)/5.375, Z1, Z2))
    up((R >= 76) & (R < 92) & (Y > -62), ramp((R-76)/16, AMB, LAWN)); up(R < 76, AMB)
    g = np.abs((np.degrees(np.arctan2(X, Y))+45) % 90-45) < 21.8; up((R < 58.4) & g & (Y > -50), ramp((R-55.6)/2.8, 0, AMB)); up((ax < 15.6) & (Y > -58.6) & (Y < 0), ramp((-55-Y)/3.6, 0, AMB)); up(R < 55, 0)
    B = H < -90; pad = 1.1
    for x, y, rr in [(x, y, 3.1) for x, y, _ in OUTER_COLS]+[(x, y, 3.1) for x, y in PORTICO_COLS]+[(x, y, 3.) for x, y in INNER_COLS]: B |= np.hypot(X-x, Y-y) < rr+pad*.6
    S_ = np.zeros_like(B)
    for P in SOLID:
        q = np.roll(P, -1, 0); ins = np.zeros_like(B); dist = np.full(X.shape, 1e9)
        for a, b in zip(P, q):
            with np.errstate(divide='ignore', invalid='ignore'): ins ^= ((a[1] > Y) != (b[1] > Y)) & (X < (b[0]-a[0])*(Y-a[1])/(b[1]-a[1])+a[0])
            v = b-a; t = np.clip(((X-a[0])*v[0]+(Y-a[1])*v[1])/max(v@v, 1e-9), 0, 1); dist = np.minimum(dist, np.hypot(X-a[0]-t*v[0], Y-a[1]-t*v[1]))
        S_ |= ins | (dist < pad+.4)
    nich = np.hypot(ax-31.3, Y+72.2) < 6.2; B |= S_ & ~nich
    B |= (np.maximum(ax, np.abs(Y)) < 7.4+pad) & (ax+np.abs(Y) < 11.3+pad*1.4)
    for a in (45, 135, 225, 315): dl = np.abs((np.degrees(np.arctan2(X, Y))-a+180) % 360-180); B |= (R > 36.4-pad) & (dl < 7.5) & (R < 45)
    B |= (ax > 84.9-pad) & (ax < 100.9+pad) & (Y > -150.2-pad) & (Y < -133.7+pad)
    Hq = np.clip(np.round((H+30)*400), 1, 65535).astype(np.uint16); Hq[B] = 0; Hq.tofile(os.path.join(OUT, 'walk.bin')); print('walk', Hq.shape, 'x0', -216, 'y0', -222, 'cell', c, 'open cells', int((Hq > 0).sum()))

# ---------------------------------------------------------------- assembly ---
def pack():
    """shelf packer with 2 px gutters; scales every chart until the atlas is full"""
    order = sorted(range(len(charts)), key=lambda i: -min(charts[i]))
    def attempt(s):
        pos = {}; x = y = sh = 0
        for i in order:
            w, h = charts[i]; rot = h > w
            if rot: w, h = h, w
            w = max(2, w*s)+4; h = max(2, h*s)+4
            if w > ATLAS: w = ATLAS
            if x+w > ATLAS: x = 0; y += sh; sh = 0
            pos[i] = (x+2, y+2, w-4, h-4, rot); x += w; sh = max(sh, h)
            if y+sh > ATLAS: return None
        return pos
    lo, hi = .05, 4
    for _ in range(18):
        mid = (lo+hi)/2
        if attempt(mid): lo = mid
        else: hi = mid
    print(f'lightmap scale {lo:.2f}: main surfaces get about {8*lo:.1f} px per foot'); return attempt(lo)

def assemble():
    pos = pack(); by = {}
    for mat, P, uv, flat, ch, cu, cv in patches:
        nu, nv = P.shape[:2]; px, py, w, h, rot = pos[ch]
        A, B = np.meshgrid(cu, cv, indexing='ij'); X, Y = (B, A) if rot else (A, B)
        lm = np.stack([(px+X*w)/ATLAS, (py+Y*h)/ATLAS], -1)
        i, j = np.meshgrid(np.arange(nu-1), np.arange(nv-1), indexing='ij'); a = (i*nv+j).ravel(); q = np.stack([a, a+nv, a+nv+1, a+1], 1)
        p, u0, u1 = P.reshape(-1, 3), uv.reshape(-1, 2), lm.reshape(-1, 2)
        if flat:
            p, u0, u1 = p[q].reshape(-1, 3), u0[q].reshape(-1, 2), u1[q].reshape(-1, 2); q = np.arange(len(p)).reshape(-1, 4)
        t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        fn = np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]); ok = np.linalg.norm(fn, axis=1) > 1e-9; t, fn = t[ok], fn[ok]
        n = np.zeros_like(p)
        for k in range(3): np.add.at(n, t[:, k], fn)
        # weld normals across a closed seam (first row == last row)
        if not flat and np.allclose(P[0], P[-1], atol=1e-4): s = n[:nv]+n[-nv:]; n[:nv] = s; n[-nv:] = s
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
        d = by.setdefault(mat, dict(P=[], N=[], U=[], L=[], I=[], n=0)); d['P'].append(p); d['N'].append(n); d['U'].append(u0); d['L'].append(u1); d['I'].append(t+d['n']); d['n'] += len(p)
    for m, P, N, T in letters:
        d = by.setdefault(m, dict(P=[], N=[], U=[], L=[], I=[], n=0)); d['P'].append(P); d['N'].append(N); z = np.zeros((len(P), 2)); d['U'].append(z); d['L'].append(z); d['I'].append(T+d['n']); d['n'] += len(P)
    out = {}
    for m, d in by.items():
        for k in 'PNUL': out[f'{m}/{k}'] = np.concatenate(d[k]).astype(np.float32)
        out[f'{m}/I'] = np.concatenate(d['I']).astype(np.uint32)
        print(f'{m:13s} {d["n"]:8d} verts {len(out[m+"/I"]):8d} tris')
    np.savez(os.path.join(OUT, 'scene.npz'), **out); walk()

if __name__ == '__main__':
    for f in (columns, piers, interior, ambulatory, exterior, portico, statue_base, grounds, inscriptions): f()
    print(len(patches), 'patches', len(charts), 'charts'); assemble()
