# Hair alone through the solved picture cameras under plain white light, for scoring: -- PROJECT.  Pictures already newer than the scene are skipped.
import sys, os; sys.path.insert(0, os.path.dirname(__file__))  # fmt: skip
from common import *

S = bpy.context.scene
say("device", gpu())
S.cycles.samples, S.cycles.use_denoising, S.cycles.denoising_use_gpu, S.render.use_compositing = 64, True, False, False
S.render.resolution_x = S.render.resolution_y = 1024
S.render.resolution_percentage = 100
bpy.data.objects["Head"].is_holdout = True
for o in S.objects:
    if o.type == "LIGHT":
        o.hide_render = True
t = S.world.node_tree
bg = next(n for n in t.nodes if n.type == "BACKGROUND")
for l in list(bg.inputs[0].links):
    t.links.remove(l)
bg.inputs[0].default_value, bg.inputs[1].default_value = (1, 1, 1, 1), 1
scene_time = os.path.getmtime(bpy.data.filepath)
for k, c in json.loads((WK / "hair_cams.json").read_text()).items():
    out = WK / "pair" / f"hair_{k}.png"
    if out.exists() and out.stat().st_mtime > scene_time:
        continue
    m = bpy.data.cameras.new(k)
    m.sensor_width, m.sensor_fit, m.lens, m.clip_start = 36, "HORIZONTAL", c["lens"], 0.1
    m.shift_x, m.shift_y = 0.5 - c["cx"], c["cy"] - 0.5
    q = bpy.data.objects.new(k, m)
    S.collection.objects.link(q)
    q.matrix_world = camera_matrix(c["R"], c["eye"])
    S.camera = q
    S.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    say("hair view", k)
