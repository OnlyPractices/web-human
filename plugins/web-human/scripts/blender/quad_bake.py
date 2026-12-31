# New UVs for the quad mesh and its maps, baked from the high mesh: -- PROJECT
import sys, os; sys.path.insert(0, os.path.dirname(__file__))  # fmt: skip
from common import *

empty()
S = bpy.context.scene
z = np.load(WK / "quad.npz")
low = mesh("quad", z["p"], z["q"])
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.003, area_weight=0.3)
bpy.ops.object.mode_set(mode="OBJECT")
np.savez(WK / "quad.npz", p=z["p"], q=z["q"], uv=uvs(low, 4))
r = np.load(WK / "raw.npz")
high = mesh("high", np.load(WK / "high.npz")["p"], r["f"], r["uv"])
say("device", gpu())
S.cycles.samples = 4
S.cycles.use_denoising = False
S.view_settings.view_transform = "Standard"
mh = bpy.data.materials.new("high")
mh.use_nodes = True
t = mh.node_tree
t.nodes.clear()
tex, em, out = (t.nodes.new(k) for k in ("ShaderNodeTexImage", "ShaderNodeEmission", "ShaderNodeOutputMaterial"))
t.links.new(tex.outputs[0], em.inputs[0])
t.links.new(em.outputs[0], out.inputs[0])
high.data.materials.append(mh)
ml = bpy.data.materials.new("quad")
ml.use_nodes = True
low.data.materials.append(ml)
for kind, name, src in (("EMIT", "Quad_BaseColor_Delit_4K", "BaseColor_Delit_4K"), ("NORMAL", "Quad_Normal_4K", None)):
    im = bpy.data.images.new(name, 4096, 4096, alpha=False)
    im.colorspace_settings.name = "Non-Color" if kind == "NORMAL" else "sRGB"
    n = ml.node_tree.nodes.new("ShaderNodeTexImage")
    n.image = im
    ml.node_tree.nodes.active = n
    if src:
        tex.image = bpy.data.images.load(str(MAPS / f"{src}.png"), check_existing=True)
    for x in S.objects:
        x.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.object.bake(type=kind, use_selected_to_active=True, cage_extrusion=0.006, max_ray_distance=0.014, margin=16)
    im.filepath_raw, im.file_format = str(MAPS / f"{name}.png"), "PNG"
    im.save()
    say("baked", name)
