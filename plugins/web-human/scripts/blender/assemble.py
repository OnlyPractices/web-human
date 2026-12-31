# Bust.blend from the solved arrays: head, hair strands, materials, photo and orbit cameras, and the photo's light once it is solved: -- PROJECT
import sys, os; sys.path.insert(0, os.path.dirname(__file__))  # fmt: skip
from common import *
import math
from mathutils import Matrix, Vector

empty()
S = bpy.context.scene
S.name = "Bust"
SKIN = {**dict(bump=0.55, pores=0.55, subsurface=0.85), **CFG.get("render", {}).get("skin", {})}


def group(name):
    c = bpy.data.collections.new(name)
    S.collection.children.link(c)
    return c


def nodes(m):
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()

    def new(kind, **kw):
        n = t.nodes.new(kind)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    return t, new, t.links.new


def image(name, data=True):
    i = bpy.data.images.load(str(MAPS / name), check_existing=True)
    if data:
        i.colorspace_settings.name = "Non-Color"
    return i


# head ------------------------------------------------------------------------------------------------------------
c = group("Head")
r = np.load(WK / "raw.npz")
head = mesh("Head", np.load(WK / "high.npz")["p"], r["f"], r["uv"], link=False)
c.objects.link(head)
m = bpy.data.materials.new("Skin and cloth")
head.data.materials.append(m)
t, new, link = nodes(m)
bsdf, out = new("ShaderNodeBsdfPrincipled"), new("ShaderNodeOutputMaterial")
link(bsdf.outputs[0], out.inputs[0])
base = "BaseColor_Hair_4K.png" if (MAPS / "BaseColor_Hair_4K.png").exists() else "BaseColor_Delit_4K.png"
col = new("ShaderNodeTexImage", image=image(base, False))
link(col.outputs[0], bsdf.inputs["Base Color"])
if (MAPS / "Head_Roughness_4K.png").exists():
    rough, mask, relief = (new("ShaderNodeTexImage", image=image(f"Head_{k}_4K.png")) for k in ("Roughness", "SkinMask", "Bump"))
    link(rough.outputs[0], bsdf.inputs["Roughness"])
    b1 = new("ShaderNodeBump")
    b1.inputs["Strength"].default_value, b1.inputs["Distance"].default_value = SKIN["bump"], 0.0011
    link(relief.outputs[0], b1.inputs["Height"])
    # pores and grain on skin only, in object space: the photo texture is too soft for close views
    pos, cell, grain = new("ShaderNodeTexCoord"), new("ShaderNodeTexVoronoi", feature="SMOOTH_F1"), new("ShaderNodeTexNoise")
    cell.inputs["Scale"].default_value, cell.inputs["Smoothness"].default_value = 330, 0.35
    grain.inputs["Scale"].default_value, grain.inputs["Detail"].default_value = 900, 3
    link(pos.outputs["Object"], cell.inputs["Vector"])
    link(pos.outputs["Object"], grain.inputs["Vector"])
    add, power = new("ShaderNodeMath", operation="MULTIPLY_ADD"), new("ShaderNodeMath", operation="MULTIPLY")
    add.inputs[1].default_value, power.inputs[1].default_value = 0.45, SKIN["pores"]
    link(grain.outputs[0], add.inputs[0])
    link(cell.outputs["Distance"], add.inputs[2])
    link(mask.outputs[0], power.inputs[0])
    b2 = new("ShaderNodeBump")
    b2.inputs["Distance"].default_value = 0.00042
    link(power.outputs[0], b2.inputs["Strength"])
    link(add.outputs[0], b2.inputs["Height"])
    link(b1.outputs[0], b2.inputs["Normal"])
    link(b2.outputs[0], bsdf.inputs["Normal"])
    sss = new("ShaderNodeMath", operation="MULTIPLY")
    sss.inputs[1].default_value = SKIN["subsurface"]
    link(mask.outputs[0], sss.inputs[0])
    link(sss.outputs[0], bsdf.inputs["Subsurface Weight"])
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.18)
    bsdf.inputs["Subsurface Scale"].default_value = 0.0036  # about 1.4 mm
bsdf.inputs["Specular IOR Level"].default_value = 0.34
t.nodes.active = col

# hair ------------------------------------------------------------------------------------------------------------
if (WK / "hair_attrs.npz").exists():
    z = np.load(WK / "hair_attrs.npz")
    n, K = z["position"].shape[:2]
    d = bpy.data.hair_curves.new("Hair")
    d.add_curves([K] * n)
    for k, kind, f in (("position", "FLOAT_VECTOR", "vector"), ("radius", "FLOAT", "value"), ("color", "FLOAT_COLOR", "color")):
        a = d.attributes.get(k) or d.attributes.new(k, kind, "POINT")
        a.data.foreach_set(f, np.ascontiguousarray(z[k]).ravel())
    hair = bpy.data.objects.new("Hair", d)
    group("Hair").objects.link(hair)
    hair.parent = head
    hm = bpy.data.materials.new("Hair")
    d.materials.append(hm)
    t, new, link = nodes(hm)
    at = new("ShaderNodeAttribute", attribute_name="color")
    hb = new("ShaderNodeBsdfHairPrincipled", parametrization="COLOR")
    hb.model = "CHIANG"
    for k, v in (
        ("Roughness", 0.26),
        ("Radial Roughness", 0.28),
        ("Coat", 0.14),
        ("IOR", 1.55),
        ("Offset", 0.035),
        ("Random Roughness", 0.1),
    ):
        hb.inputs[k].default_value = v
    link(at.outputs["Color"], hb.inputs["Color"])
    final = new("ShaderNodeOutputMaterial", target="CYCLES", name="Render")
    link(hb.outputs[0], final.inputs[0])
    # EEVEE has no real hair shading and draws strands at least one pixel wide: a plain, half-transparent look for the viewport
    tint, pb, live = (
        new("ShaderNodeVectorMath", operation="MULTIPLY"),
        new("ShaderNodeBsdfPrincipled"),
        new("ShaderNodeOutputMaterial", target="EEVEE", name="Live preview"),
    )
    tint.inputs[1].default_value = (0.60, 0.74, 0.90)
    pb.inputs["Alpha"].default_value, pb.inputs["Roughness"].default_value, pb.inputs["Specular IOR Level"].default_value = (
        0.42,
        0.55,
        0.12,
    )
    link(at.outputs["Color"], tint.inputs[0])
    link(tint.outputs[0], pb.inputs["Base Color"])
    link(pb.outputs[0], live.inputs[0])
    hm.surface_render_method = "DITHERED"
    say("hair strands", n, "points", n * K)

# cameras ---------------------------------------------------------------------------------------------------------
J = json.loads((D / "cameras.json").read_text())
cams = group("Cameras")
fw, fh = J["image_size"]


def camera(name, M, lens):
    k = bpy.data.cameras.new(name)
    k.sensor_fit, k.sensor_height, k.lens, k.clip_start, k.display_size = "VERTICAL", 24, lens, 0.1, 0.1
    o = bpy.data.objects.new(name, k)
    cams.objects.link(o)
    o.matrix_world = M
    return o


v = J["views"][J["photo_view"]]
main = camera("photo", camera_matrix(v["world_to_camera_rows"], v["camera_position"]), J["focal_px"] / fh * 24)
main.data.show_background_images = True
g = main.data.background_images.new()
g.image, g.alpha = bpy.data.images.load(str(path(CFG["photo"]["file"])), check_existing=True), 0.5
for name, yaw, el in (("Front", 0, 4), ("Left", 90, 4), ("Right", -90, 4), ("Back", 180, 6), ("Left_3-4", 45, 8), ("Right_3-4", -45, 8), ("Back_left", 135, 14), ("Back_right", -135, 14)):  # fmt: skip
    y, e = math.radians(yaw), math.radians(el)
    q = Vector((math.cos(y) * math.cos(e), math.sin(y) * math.cos(e), math.sin(e)))
    camera(name, Matrix.Translation(Vector((0, 0, 0.74)) + q * 4.2) @ (-q).to_track_quat("-Z", "Y").to_matrix().to_4x4(), 105)
S.camera = main

# light -----------------------------------------------------------------------------------------------------------
w = bpy.data.worlds.new("Photo light")
S.world = w
w.use_nodes = True
t = w.node_tree
t.nodes.clear()
bg, wo = t.nodes.new("ShaderNodeBackground"), t.nodes.new("ShaderNodeOutputWorld")
t.links.new(bg.outputs[0], wo.inputs[0])
if (WK / "key_light.json").exists():
    e = t.nodes.new("ShaderNodeTexEnvironment")
    e.image = bpy.data.images.load(str(MAPS / "Photo_Light.hdr"), check_existing=True)
    t.links.new(e.outputs[0], bg.inputs[0])
    k = json.loads((WK / "key_light.json").read_text())
    sun = bpy.data.lights.new("Key sun (from the photo)", "SUN")
    sun.energy, sun.angle = max(k["irradiance"]), 0.06
    sun.color = [x / sun.energy for x in k["irradiance"]]
    so = bpy.data.objects.new(sun.name, sun)
    group("Lights").objects.link(so)
    so.rotation_euler = Vector(k["direction"]).to_track_quat("Z", "Y").to_euler()
    so.location = Vector(k["direction"]) * 2 + Vector((0, 0, 0.7))
else:
    bg.inputs[0].default_value, bg.inputs[1].default_value = (1, 1, 1, 1), 0.8

# render settings -------------------------------------------------------------------------------------------------
S.render.engine = "CYCLES"
S.render.resolution_x, S.render.resolution_y = fw, fh
S.render.film_transparent = True
S.render.image_settings.color_mode = "RGBA"
S.view_settings.view_transform, S.view_settings.look = "Standard", "None"  # colours are matched to a photograph: no film curve
y = S.cycles
y.use_adaptive_sampling, y.adaptive_threshold = True, 0.012
y.max_bounces, y.transparent_max_bounces, y.transmission_bounces, y.glossy_bounces = 16, 32, 12, 8
y.sample_clamp_indirect, y.filter_width = 6, 1.35
y.use_denoising, y.denoiser, y.denoising_input_passes, y.denoising_prefilter = (
    True,
    "OPENIMAGEDENOISE",
    "RGB_ALBEDO_NORMAL",
    "ACCURATE",
)
bpy.context.view_layer.cycles.denoising_store_passes = True
share = float(CFG.get("render", {}).get("noisy_share", 0.62))
q = bpy.data.node_groups.new(
    "Light denoise", "CompositorNodeTree"
)  # part of the untouched render is mixed back: full denoising wipes out single hairs
q.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
rl, mx, go = q.nodes.new("CompositorNodeRLayers"), q.nodes.new("ShaderNodeMix"), q.nodes.new("NodeGroupOutput")
rl.scene, mx.data_type, mx.inputs[0].default_value = S, "RGBA", share
a, b = [i for i in mx.inputs if i.type == "RGBA"]
q.links.new(rl.outputs["Image"], a)
q.links.new(rl.outputs["Noisy Image"], b)
q.links.new(next(i for i in mx.outputs if i.type == "RGBA"), go.inputs[0])
S.compositing_node_group = q

# viewport: textured preview through the photo camera ---------------------------------------------------------------
S.render.preview_pixel_size = "1"
S.eevee.taa_samples = 48
for s in bpy.data.screens:
    for ar in s.areas:
        if ar.type == "VIEW_3D":
            sp = ar.spaces.active
            sp.shading.type, sp.shading.use_scene_lights, sp.shading.use_scene_world = "MATERIAL", True, True
            sp.shading.use_compositor = "DISABLED"  # the viewport has no noisy pass, the mix above would turn it grey
            sp.region_3d.view_perspective = "CAMERA"
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(D / "Bust.blend"), compress=True)
say("saved Bust.blend with", base, "| light:", "photo" if (WK / "key_light.json").exists() else "plain")
