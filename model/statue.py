"""Turn the survey photo of the statue into a mesh with Pixal3D in a ComfyUI server on 127.0.0.1:8188 (if it runs on another machine: ssh -L 8188:127.0.0.1:8188 that-machine).
   statue.py photo.png out.glb [seed]"""
import sys, json, time, os, urllib.request as u, uuid
H = 'http://127.0.0.1:8188'; img, out = sys.argv[1:3]; seed = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 42
def post(p, b, h): return json.load(u.urlopen(u.Request(H+p, b, h)))
b = uuid.uuid4().hex; body = (f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{os.path.basename(img)}"\r\nContent-Type: image/png\r\n\r\n').encode()+open(img, 'rb').read()+f'\r\n--{b}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{b}--\r\n'.encode()
nm = post('/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={b}'})['name']; info = json.load(u.urlopen(H+'/object_info')); W = {}
def node(i, t, links=None, *vals, **kw):
    """widget values go by position, in the order the node lists them"""
    s = info[t]['input']; o = info[t].get('input_order', {k: list(v) for k, v in s.items()}); names = [(k, s[g][k]) for g in ('required', 'optional') if g in s for k in o[g]]; inp = {k: [str(a), b_] for k, (a, b_) in (links or {}).items()}
    w = [k for k, d in names if (isinstance(d[0], list) or d[0] in ('INT', 'FLOAT', 'BOOLEAN', 'STRING', 'COMBO', 'COLOR')) and k not in inp]; inp.update(dict(zip(w, vals))); inp.update(kw); W[str(i)] = dict(class_type=t, inputs=inp)
node(1, 'UNETLoader', None, 'pixal3d_int8.safetensors', 'default'); node(2, 'CLIPVisionLoader', None, 'dino.safetensors'); node(3, 'VAELoader', None, 'shape_vae.safetensors')
node(4, 'LoadBackgroundRemovalModel', None, 'birefnet.safetensors'); node(5, 'LoadMoGeModel', None, 'moge_2_vitl_normal_fp16.safetensors'); node(6, 'LoadImage', None, nm)
node(7, 'RemoveBackground', {'bg_removal_model': (4, 0), 'image': (6, 0)}); node(8, 'ImageCropToMask', {'images': (6, 0), 'masks': (7, 0)}, 1024, 1024, 1.1, 0, '#000000')
node(9, 'MoGeInference', {'moge_model': (5, 0), 'image': (8, 0)}, 9, 0, 4, True, True, 3); node(10, 'MoGeGeometryToFOV', {'moge_geometry': (9, 0)}, 'horizontal', 'degrees')
node(11, 'Pixal3DConditioning', {'clip_vision_model': (2, 0), 'image': (8, 0), 'camera_angle_x': (10, 0)}); node(12, 'EmptyTrellis2LatentStructure', None, 1)
node(13, 'CFGOverride', {'model': (1, 0)}, 1, .667, 1); node(14, 'RescaleCFG', {'model': (13, 0)}, .7); node(15, 'ModelSamplingSD3', {'model': (14, 0)}, 5); node(16, 'CFGOverride', {'model': (1, 0)}, 1, .769, 1); node(17, 'RescaleCFG', {'model': (16, 0)}, .5)
def ks(i, m, p, n, l, seed, steps, sch='normal'): W[str(i)] = dict(class_type='KSampler', inputs=dict(model=[str(m), 0], positive=[str(p[0]), p[1]], negative=[str(n[0]), n[1]], latent_image=[str(l[0]), l[1]], seed=seed, steps=steps, cfg=7.5, sampler_name='euler', scheduler=sch, denoise=1))
ks(20, 15, (11, 0), (11, 1), (12, 0), seed+14, 12); node(21, 'VaeDecodeStructureTrellis2', {'samples': (20, 0), 'vae': (3, 0)}, '32'); node(22, 'Trellis2ShapeStage', {'positive': (11, 0), 'negative': (11, 1), 'voxel': (21, 0)}); ks(23, 17, (22, 0), (22, 1), (22, 2), seed, 20)
node(24, 'Trellis2UpsampleStage', {'positive': (22, 0), 'negative': (22, 1), 'shape_latent': (23, 0), 'vae': (3, 0)}, 1536); ks(25, 17, (24, 0), (24, 1), (24, 2), seed, 12, 'simple'); node(26, 'VaeDecodeShapeTrellis', {'samples': (25, 0), 'vae': (3, 0)})
node(31, 'RemeshMesh', {'mesh': (26, 0)}, 768); W['31']['inputs'].update({'sign_mode': 'solid', 'sign_mode.fill': 20, 'sign_mode.qef': False, 'band': 1.0, 'project_back': 0.0, 'fix_poles': False, 'smooth_iters': 5, 'drop_small_components': .01, 'precluster_max_verts': 20000000}); node(27, 'DecimateMesh', {'mesh': (31, 0)}, 220000, placement_mode='midpoint'); node(29, 'SaveGLB', {'mesh': (27, 0)}, 'statue'); node(30, 'SaveImage', {'images': (8, 0)}, 'statue_in')
if '--show' in sys.argv: print(json.dumps(W, indent=1)); [print(t, json.dumps(info[t]['input'])[:700]) for t in ('Save3DAdvanced', 'DecimateMesh', 'ImageCropToMask', 'MoGeInference')]
t = time.time()
try: r = post('/prompt', json.dumps(dict(prompt=W)).encode(), {'Content-Type': 'application/json'})
except u.HTTPError as e: sys.exit(e.read().decode()[:3000])
except Exception as e: sys.exit(repr(e)+' '+getattr(e, 'read', lambda: b'')().decode()[:3000])
while True:
    h = json.load(u.urlopen(H+'/history/'+r['prompt_id'])).get(r['prompt_id'])
    if h: break
    time.sleep(3)
print(h['status']['status_str'], round(time.time()-t), 's'); [print(json.dumps(m)[:1500]) for m in h['status']['messages'] if 'error' in m[0]]; print(json.dumps(h['outputs'])[:600]); from urllib.parse import urlencode
for o in h['outputs'].values():
    for v in o.values():
        for f in v if isinstance(v, list) else []:
            if isinstance(f, dict) and 'filename' in f: dst = out if f['filename'].endswith('.glb') else os.path.splitext(out)[0]+'_in.png'; open(dst, 'wb').write(u.urlopen(H+'/view?'+urlencode({k: f[k] for k in ('filename', 'subfolder', 'type')})).read()); print('saved', dst)
