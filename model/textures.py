"""Tiling stone, floor and grass textures, made from noise. Sizes in feet are in TILE."""
import os, numpy as np
from PIL import Image, ImageFilter
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'site', 'public', 'tex'); os.makedirs(OUT, exist_ok=True)
TILE = dict(marble=(17.0, 16.48), column=(15.2, 6.3), plain=(16, 16), limestone=(14, 14), floor=(17.2, 17.2), granite=(16, 16), grass=(24, 24), floorgrid=(68.4, 68.4), roof=(16, 16))
def noise(n, beta, seed, ax=1, ay=1):
    g = np.random.default_rng(seed); f = np.fft.fft2(g.standard_normal((n, n))); k = np.fft.fftfreq(n)*n; K = np.hypot(k[None]*ax, k[:, None]*ay); K[0, 0] = 1
    x = np.fft.ifft2(f/K**beta).real; x -= x.mean(); return x/x.std()
def warp(img, dx, dy):
    n = img.shape[0]; y, x = np.mgrid[0:n, 0:n]; return img[(y+dy).astype(int) % n, (x+dx).astype(int) % n]
def veins(n, seed, ax=1, ay=2.2):
    a = warp(noise(n, 1.7, seed, ax, ay), 26*noise(n, 1.9, seed+1), 26*noise(n, 1.9, seed+2)); return np.exp(-np.abs(a)*7)*np.clip(noise(n, 1.6, seed+3)*.5+.45, 0, 1)
def save(name, rgb, q=88): Image.fromarray((np.clip(rgb, 0, 1)*255+np.random.default_rng(1).random(rgb.shape)-.5).clip(0, 255).astype(np.uint8)).save(os.path.join(OUT, name+'.webp'), quality=q); return name
def stone(n, seed, base, vein, vs=.10, cl=.022, gr=.008, ax=1, ay=2.2):
    c = np.array(base)[None, None]*np.ones((n, n, 1)); c = c*(1+cl*noise(n, 1.7, seed+9)[..., None])*(1+gr*noise(n, .3, seed+8)[..., None]); v = veins(n, seed, ax, ay)[..., None]*vs*4; return c*(1-v)+np.array(vein)*v
def joints(c, cols, rows, seed, stagger=True, w=1.6, dark=.72, tone=.016):
    n = c.shape[0]; y, x = np.mgrid[0:n, 0:n]; g = np.random.default_rng(seed); r = (y*rows//n); xo = (x+(r % 2)*(n/cols/2 if stagger else 0)) % n; k = (xo*cols/n).astype(int) % cols
    t = 1+tone*g.standard_normal((rows, cols)); warm = 1+.004*g.standard_normal((rows, cols)); c = c*t[r, k][..., None]*np.stack([warm[r, k], np.ones((n, n)), 1/warm[r, k]], -1)
    # give each block its own piece of veining
    dy = np.minimum(y % (n/rows), n/rows-y % (n/rows)); dx = np.minimum(xo % (n/cols), n/cols-xo % (n/cols)) if cols > 1 else np.full((n, n), 99.); e = np.minimum(dx, dy); return c*(1-(1-dark)*np.exp(-(e/w)**2))[..., None]
def shuffle(c, cols, rows, seed, stagger=True):
    n = c.shape[0]; y, x = np.mgrid[0:n, 0:n]; g = np.random.default_rng(seed); r = y*rows//n; k = (((x+(r % 2)*(n/cols/2 if stagger else 0)) % n)*cols/n).astype(int) % cols; o = g.integers(0, n, (2, rows, cols)); return c[(y+o[0][r, k]) % n, (x+o[1][r, k]) % n]
W = (.86, .845, .81); V = (.60, .60, .61)
def marble(): return save('marble', joints(shuffle(stone(2048, 11, W, V, .085), 4, 8, 5), 4, 8, 6))
def column(): return save('column', joints(stone(1024, 21, (.87, .855, .825), V, .06, ay=1.2), 1, 1, 7, w=1.3, dark=.7, tone=0))
def plain(): return save('plain', stone(1024, 31, (.86, .845, .81), V, .05))
def limestone(): return save('limestone', stone(1024, 41, (.81, .78, .715), (.66, .62, .55), .02, .02, .02, 1, 1))
def floor(): return save('floor', joints(shuffle(stone(2048, 51, (.69, .585, .54), (.50, .40, .37), .08, .03), 4, 4, 8, False), 4, 4, 9, False, 1.4, .7, .026))
def granite(): return save('granite', joints(stone(1024, 61, (.66, .645, .62), (.45, .45, .45), .015, .025, .06, 1, 1), 3, 1, 3, False, 1.2, .74, .015))
def grass(): a = noise(1024, .55, 71)[..., None]; b = noise(1024, 1.5, 72)[..., None]; return save('grass', np.array([.27, .33, .16])*(1+.17*a+.13*b)+np.array([.05, .03, 0])*np.clip(b, 0, 2)*.4)
def roof(): return save('roof', joints(stone(512, 81, (.80, .79, .76), V, .03), 4, 4, 5, True, 1, .75))
def floorgrid():
    """the memorial room floor: joints taken from measured drawing sheet 8"""
    n = 2048; Image.MAX_IMAGE_PIXELS = None; im = Image.open(os.path.join(HERE, '..', 'refs', 'sheet08.tif')).convert('L'); W_, H_ = im.size
    s = (0.83*W_)/2000; cx, cy = .10*W_+968*s, .03*H_+923*s; R = 34.2*8.826*s; k = im.crop((int(cx-R), int(cy-R), int(cx+R), int(cy+R))).resize((n, n), Image.LANCZOS); ln = 1-np.asarray(k, float)/255; ln = np.flipud(ln)
    c = stone(n, 51, (.70, .595, .55), (.50, .40, .37), .08, .03); return save('floorgrid', c*(1-.42*np.clip(ln*1.6, 0, 1))[..., None])
if __name__ == '__main__':
    with ThreadPoolExecutor(4) as ex: print(list(ex.map(lambda f: f(), (marble, floor, floorgrid, column, plain, limestone, granite, grass, roof))))
