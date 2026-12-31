# One still, nothing saved back: -- PROJECT CAMERA PERCENT SAMPLES OUTPUT
import sys, os; sys.path.insert(0, os.path.dirname(__file__))  # fmt: skip
from common import *
import time

cam, pc, sm, out = ARGS[0], int(ARGS[1]), int(ARGS[2]), ARGS[3]
S = bpy.context.scene
dev = gpu()
S.cycles.samples = sm
S.cycles.denoising_use_gpu = False
S.cycles.use_auto_tile, S.cycles.tile_size = True, 1024
S.camera = bpy.data.objects[cam]
S.render.resolution_percentage = pc
S.render.filepath = out
t = time.time()
bpy.ops.render.render(write_still=True)
say(cam, dev, round(time.time() - t), "s")
