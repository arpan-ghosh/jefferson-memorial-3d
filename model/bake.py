"""blender -b -P bake.py -- scene.npz outdir samples : lightmap (sky + all bounced light, sun kept separate) and a sky panorama"""
import bpy, sys, os, math, time, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--')+1:]; src, out, spp = os.path.abspath(a[0]), os.path.abspath(a[1]), int(a[2]); N = int(a[3]) if len(a) > 3 else 4096
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; r = sc.render; r.engine = 'CYCLES'
p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = 'OPTIX'; p.get_devices()
for x in p.devices: x.use = x.type == 'OPTIX'
sc.cycles.device = 'GPU'
COL = dict(marble=(.70,.68,.63), column=(.72,.70,.65), plain=(.70,.68,.63), limestone=(.60,.53,.41), floor=(.39,.27,.22), floorgrid=(.38,.26,.21), granite=(.39,.37,.34), greymarble=(.12,.12,.13), blackgranite=(.01,.01,.01), grass=(.035,.075,.01), roof=(.6,.59,.55), bronze=(.03,.02,.012), letters=(.03,.02,.012), carved=(.35,.3,.22))
d = np.load(src); names = sorted({k.split('/')[0] for k in d.files}); img = bpy.data.images.new('lm', N, N, float_buffer=True, alpha=False)
def mat(n, bake):
    m = bpy.data.materials.new(n); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*COL.get(n, (.2, .2, .2)), 1); b.inputs['Roughness'].default_value = .9; b.inputs['Specular IOR Level'].default_value = 0
    if bake: t = nt.nodes.new('ShaderNodeTexImage'); t.image = img; u = nt.nodes.new('ShaderNodeUVMap'); u.uv_map = 'L'; nt.links.new(u.outputs[0], t.inputs[0]); nt.nodes.active = t
    return m
def mesh(name, parts, bake):
    P = np.concatenate([q[0] for q in parts]); o = np.cumsum([0]+[len(q[0]) for q in parts]); I = np.concatenate([q[2]+k for q, k in zip(parts, o)]).astype(np.int32); L = np.concatenate([q[1] for q in parts])
    me = bpy.data.meshes.new(name); me.vertices.add(len(P)); me.vertices.foreach_set('co', P.ravel()); me.loops.add(I.size); me.loops.foreach_set('vertex_index', I.ravel()); me.polygons.add(len(I)); me.polygons.foreach_set('loop_start', np.arange(0, I.size, 3, dtype=np.int32))
    for q in parts: me.materials.append(mat(q[4], bake))
    me.polygons.foreach_set('material_index', np.repeat(np.arange(len(parts)), [len(q[2]) for q in parts]).astype(np.int32)); me.update(calc_edges=True)
    if bake: uv = me.uv_layers.new(name='L'); uv.data.foreach_set('uv', L[I.ravel()].ravel())
    me.normals_split_custom_set_from_vertices(np.concatenate([q[3] for q in parts]).tolist()); ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); return ob
get = lambda m: (d[m+'/P'], d[m+'/L'], d[m+'/I'].astype(np.int64), d[m+'/N'], m)
main = mesh('main', [get(m) for m in names if m not in ('letters', 'carved', 'bronze')], True)
extra = [m for m in ('letters', 'bronze') if m in names]; mesh('extra', [get(m) for m in extra], False)
bpy.ops.mesh.primitive_plane_add(size=6000, location=(0, 0, -25.2)); g = bpy.context.object; g.data.materials.append(mat('ground', False))
# early light on a late-June morning in Washington: sun 72 degrees east of north, 16 degrees up. North is -y, east is -x.
az, alt = math.radians(72.5), math.radians(16); sd = Vector((-math.sin(az)*math.cos(alt), -math.cos(az)*math.cos(alt), math.sin(alt)))
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; nt = w.node_tree; bg = nt.nodes['Background']; sky = nt.nodes.new('ShaderNodeTexSky')
types = [e.identifier for e in sky.bl_rna.properties['sky_type'].enum_items]; print('bake sky types', types); sky.sky_type = next(t for t in ('MULTIPLE_SCATTERING', 'NISHITA', 'SINGLE_SCATTERING') if t in types); sky.sun_disc = False; sky.sun_elevation = alt; sky.sun_rotation = math.atan2(sd.x, sd.y); wb = nt.nodes.new('ShaderNodeMix'); wb.data_type = 'RGBA'; wb.blend_type = 'MULTIPLY'; wb.inputs[0].default_value = 1; wb.inputs[7].default_value = (1.42, 1.0, .70, 1); nt.links.new(sky.outputs[0], wb.inputs[6]); nt.links.new(wb.outputs[2], bg.inputs[0])   # camera white balance, partway to neutral
sc.view_settings.view_transform = 'Raw'
# panorama first: gives the sky brightness, so sun and sky can be balanced
for o in sc.objects: o.hide_render = True
c = bpy.data.cameras.new('c'); c.type = 'PANO'
try: c.panorama_type = 'EQUIRECTANGULAR'
except Exception: c.cycles.panorama_type = 'EQUIRECTANGULAR'
cam = bpy.data.objects.new('c', c); sc.collection.objects.link(cam); sc.camera = cam; cam.rotation_euler = (math.pi/2, 0, 0); r.resolution_x, r.resolution_y = 2048, 1024; sc.cycles.samples = 8; r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '32'; r.filepath = os.path.join(out, 'sky.exr'); bpy.ops.render.render(write_still=True)
im = bpy.data.images.load(r.filepath); q = np.empty(2048*1024*4, np.float32); im.pixels.foreach_get(q); q = q.reshape(1024, 2048, 4)[..., :3]; el = (np.arange(1024)+.5)/1024*np.pi-np.pi/2; up = el > 0
E = (q[up].mean(1)*(np.sin(el)*np.cos(el))[up][:, None]).sum(0)*2*np.pi*np.pi/1024; k = 1.25/E.mean(); bg.inputs[1].default_value = k; print('bake sky irradiance', E, 'scale', k); np.save(os.path.join(out, 'sky.npy'), (q*k).astype(np.float16)); im.name = 'skyimg'
for o in sc.objects: o.hide_render = False
S = bpy.data.lights.new('sun', 'SUN'); S.energy = 5.2; S.color = (1, .80, .58); S.angle = .0095; so = bpy.data.objects.new('sun', S); sc.collection.objects.link(so); so.rotation_euler = (-sd).to_track_quat('-Z', 'Y').to_euler()
# the rotunda's own lights: a warm ring hidden on the cornice, shining up into the dome, and a spot on each inscription
bpy.ops.mesh.primitive_circle_add(vertices=96, radius=39.4, location=(0, 0, 49.0)); bpy.ops.object.convert(target='CURVE'); ro = bpy.context.object; ro.data.dimensions = '3D'; ro.data.bevel_depth = .28; ro.data.bevel_resolution = 1
em = bpy.data.materials.new('em'); em.use_nodes = True; e_ = em.node_tree.nodes['Principled BSDF']; e_.inputs['Base Color'].default_value = (0, 0, 0, 1); e_.inputs['Emission Color'].default_value = (1, .88, .72, 1); e_.inputs['Emission Strength'].default_value = 5.5; ro.data.materials.append(em)
for a_ in (45, 135, 225, 315):
    u_ = Vector((math.sin(math.radians(a_)), math.cos(math.radians(a_)), 0)); l_ = bpy.data.lights.new('spot', 'SPOT'); l_.energy = 42000; l_.color = (1, .92, .80); l_.spot_size = math.radians(40); l_.spot_blend = 1; l_.shadow_soft_size = .8; o_ = bpy.data.objects.new('spot', l_); sc.collection.objects.link(o_)
    f_ = u_*-36+Vector((0, 0, 50)); o_.location = f_; o_.rotation_euler = (u_*41+Vector((0, 0, 20))-f_).to_track_quat('-Z', 'Y').to_euler()
sc.cycles.max_bounces = 10; sc.cycles.diffuse_bounces = 10; sc.cycles.sample_clamp_indirect = 6; b = r.bake; b.margin = 2; b.margin_type = 'EXTEND'; b.use_clear = True; b.use_pass_color = False
bpy.ops.object.select_all(action='DESELECT'); main.select_set(True); bpy.context.view_layer.objects.active = main
def run(name, direct, indirect, n):
    t = time.time(); b.use_pass_direct = direct; b.use_pass_indirect = indirect; sc.cycles.samples = n; bpy.ops.object.bake(type='DIFFUSE'); z = np.empty(N*N*4, np.float32); img.pixels.foreach_get(z); print('bake', name, round(time.time()-t), 's', float(z.max()), flush=True); return z.reshape(N, N, 4)[..., :3].copy()
so.hide_render = True; skyd = run('sky direct', True, False, max(64, spp//2)); so.hide_render = False; ind = run('bounced', False, True, spp)
np.save(os.path.join(out, 'lm_sky.npy'), skyd.astype(np.float16)); np.save(os.path.join(out, 'lm_ind.npy'), ind.astype(np.float16)); 
# clean the remaining grain with the Open Image Denoise that ships with Blender
def clean(name, z):
    g_ = bpy.data.node_groups.new('dn', 'CompositorNodeTree'); g_.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor'); im_ = bpy.data.images.new(name, N, N, float_buffer=True, alpha=False); im_.colorspace_settings.name = 'Non-Color'
    im_.pixels.foreach_set(np.dstack([z, np.ones((N, N, 1), np.float32)]).astype(np.float32).ravel()); im_.update(); f = os.path.join(out, 'tmp.exr'); im_.filepath_raw = f; im_.file_format = 'OPEN_EXR'; im_.save(); im_ = bpy.data.images.load(f); im_.colorspace_settings.name = 'Non-Color'
    s2 = bpy.data.scenes.new('dn'); s2.render.resolution_x = s2.render.resolution_y = N; s2.view_settings.view_transform = 'Raw'; s2.camera = cam; a_ = g_.nodes.new('CompositorNodeImage'); a_.image = im_; d_ = g_.nodes.new('CompositorNodeDenoise'); o_ = g_.nodes.new('NodeGroupOutput'); g_.links.new(a_.outputs[0], d_.inputs[0]); g_.links.new(d_.outputs[0], o_.inputs[0]); s2.compositing_node_group = g_
    s2.render.image_settings.file_format = 'OPEN_EXR'; s2.render.image_settings.color_depth = '32'; s2.render.filepath = os.path.join(out, name+'.exr'); bpy.ops.render.render(write_still=True, scene=s2.name); os.remove(f)
    r_ = bpy.data.images.load(s2.render.filepath); q_ = np.empty(N*N*4, np.float32); r_.pixels.foreach_get(q_); q_ = q_.reshape(N, N, 4)[..., :3]; print('bake cleaned', name, 'mean before, after', z.mean(), q_.mean(), flush=True); return q_
for nm, z in (('lm_sky', skyd), ('lm_ind', ind)): np.save(os.path.join(out, nm+'_dn.npy'), clean(nm, z).astype(np.float16))
print('bake sun dir', tuple(sd), 'done')
