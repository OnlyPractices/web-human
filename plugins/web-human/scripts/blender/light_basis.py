# One small render of the bare head per light, for the light solve: -- PROJECT
import sys, os; sys.path.insert(0, os.path.dirname(__file__))  # fmt: skip
from common import *
import math
from mathutils import Vector

S = bpy.context.scene
say("device", gpu())
S.cycles.samples, S.cycles.use_denoising, S.render.use_compositing = 24, True, False
S.camera = bpy.data.objects["photo"]
S.render.resolution_percentage = max(5, round(34560 / S.render.resolution_x))  # about 346 pixels wide
S.view_settings.exposure = -1.5  # keep the bright suns below clipping; light_fit undoes it
S.render.image_settings.color_depth = "16"
for o in S.objects:
    o.hide_render = o.name != "Head"
t = S.world.node_tree
bg = next(n for n in t.nodes if n.type == "BACKGROUND")
for l in list(bg.inputs[0].links):
    t.links.remove(l)
bg.inputs[0].default_value = (1, 1, 1, 1)
sun = bpy.data.lights.new("basis", "SUN")
sun.angle, sun.energy = math.radians(9), 0
o = bpy.data.objects.new("basis", sun)
S.collection.objects.link(o)


def shot(name):
    S.render.filepath = str(WK / "light_basis" / f"{name}.png")
    bpy.ops.render.render(write_still=True)


bg.inputs[1].default_value = 1
shot("sky")
co, xyz, up = (t.nodes.new(k) for k in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeMapRange"))
up.inputs["From Min"].default_value, up.inputs["From Max"].default_value = -0.1, 0.6
t.links.new(co.outputs["Generated"], xyz.inputs[0])
t.links.new(xyz.outputs[2], up.inputs["Value"])
t.links.new(up.outputs[0], bg.inputs[1])
shot("top")
t.links.remove(bg.inputs[1].links[0])
bg.inputs[1].default_value, sun.energy = 0, 3
for e in (8, 30, 58):
    for a in range(-180, 180, 30):
        ce, ca = math.radians(e), math.radians(a)
        q = Vector((math.cos(ce) * math.cos(ca), math.cos(ce) * math.sin(ca), math.sin(ce)))
        o.rotation_euler = q.to_track_quat("Z", "Y").to_euler()
        shot(f"sun_{a}_{e}")
say("basis renders", len(list((WK / "light_basis").glob("*.png"))))
