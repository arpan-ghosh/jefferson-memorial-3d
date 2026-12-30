"""blender -b --factory-startup -P preview.py -- scene.npz outdir [check] : quick looks at the model"""
import bpy, sys, os, math, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--')+1:]; src, out = os.path.abspath(a[0]), os.path.abspath(a[1]); check = 'check' in a; only = [x for x in a[2:] if x != 'check']
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
COL = dict(marble=(.78,.77,.74), column=(.8,.79,.76), plain=(.78,.76,.72), limestone=(.7,.66,.58), floor=(.6,.5,.46), floorgrid=(.62,.52,.48), granite=(.5,.5,.5), greymarble=(.35,.35,.36), blackgranite=(.02,.02,.022), grass=(.08,.16,.04), roof=(.7,.7,.68), bronze=(.05,.035,.02), letters=(.05,.035,.02), carved=(.3,.27,.23))
d = np.load(src)
for m in sorted({k.split('/')[0] for k in d.files}):
    P, I = d[m+'/P'], d[m+'/I'].astype(np.int32); me = bpy.data.meshes.new(m); me.vertices.add(len(P)); me.vertices.foreach_set('co', P.ravel())
    me.loops.add(I.size); me.loops.foreach_set('vertex_index', I.ravel()); me.polygons.add(len(I)); me.polygons.foreach_set('loop_start', np.arange(0, I.size, 3, dtype=np.int32))
    me.update(calc_edges=True); me.normals_split_custom_set_from_vertices(d[m+'/N'].tolist())
    mt = bpy.data.materials.new(m); mt.use_nodes = True; nt = mt.node_tree; nt.nodes.clear(); o = nt.nodes.new('ShaderNodeOutputMaterial'); b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.inputs['Base Color'].default_value = (*COL.get(m, (.7,.7,.7)), 1); b.inputs['Roughness'].default_value = .25 if m in ('blackgranite', 'floor', 'floorgrid', 'bronze') else .7
    if m == 'bronze': b.inputs['Metallic'].default_value = .8
    if check:
        g = nt.nodes.new('ShaderNodeNewGeometry'); e = nt.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value = (1, 0, 0, 1); x = nt.nodes.new('ShaderNodeMixShader')
        nt.links.new(g.outputs['Backfacing'], x.inputs[0]); nt.links.new(b.outputs[0], x.inputs[1]); nt.links.new(e.outputs[0], x.inputs[2]); nt.links.new(x.outputs[0], o.inputs[0])
    else: nt.links.new(b.outputs[0], o.inputs[0])
    me.materials.append(mt); sc.collection.objects.link(bpy.data.objects.new(m, me))
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.55, .7, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .9
L = bpy.data.lights.new('sun', 'SUN'); L.energy = 4; L.angle = .009; s = bpy.data.objects.new('sun', L); sc.collection.objects.link(s); s.rotation_euler = Vector((.62, -.35, -.62)).to_track_quat('-Z', 'Y').to_euler()
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.clip_end = 5000
V = dict(front=((-60, -330, 8), (0, 0, 30), 60), stairs=((0, -190, -14), (0, 0, 22), 75), room=((0, -30, 5.6), (0, 20, 32), 95), dome=((2, -12, 5.6), (0, 8, 80), 95), wall=((-12, -8, 5.6), (29, 29, 20), 80), amb=((-62, 22, 4), (-20, 66, 16), 85), portico=((14, -88, 4), (-12, -52, 36), 90), aerial=((-210, -300, 190), (0, -30, 0), 60), back=((130, 230, 10), (0, 0, 25), 60), panel=((9, 9, 6), (29.6, 29.6, 21), 48), frieze=((0, 6, 6), (-40, 0, 45), 60), ped=((-6, -16, 5), (0, 0, 4), 45), jamb=((3, -70, 3), (17, -56, 14), 70), step=((-66, 8, 4), (-55, 0, -1), 80), cheek=((-140, -200, 0), (-85, -120, -10), 55), cap=((10, -118, 26), (6.5, -92.8, 40), 30))
r = sc.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y = 960, 630; sc.cycles.samples = 20; sc.cycles.use_denoising = True; sc.view_settings.view_transform = 'AgX'
p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = 'OPTIX'; p.get_devices()
for x in p.devices: x.use = x.type == 'OPTIX'
sc.cycles.device = 'GPU'; r.use_persistent_data = True; r.image_settings.file_format = 'JPEG'
for n, (c, t, f) in V.items():
    if only and n not in only: continue
    cam.location = c; cam.rotation_euler = (Vector(t)-Vector(c)).to_track_quat('-Z', 'Y').to_euler(); cam.data.angle = math.radians(f); r.filepath = os.path.join(out, n+'.jpg'); bpy.ops.render.render(write_still=True)
