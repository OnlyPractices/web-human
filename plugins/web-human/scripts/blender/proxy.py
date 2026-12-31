# Lighter copies of a surface: -- PROJECT SOURCE.npz TARGET.npz COUNT.  COUNT > 0: triangles after edge collapse; COUNT < 0: voxel size in 1e-5 units (even, fold-free mesh).
import sys, os; sys.path.insert(0, os.path.dirname(__file__))  # fmt: skip
from common import *

src, dst, n = ARGS[0], ARGS[1], int(ARGS[2])
empty()
f = np.load(WK / "raw.npz")["f"]
o = mesh("h", np.load(WK / src)["p"], f, scale=20)
if n < 0:
    v = o.modifiers.new("v", "REMESH")
    v.mode, v.voxel_size, v.adaptivity = "VOXEL", -n * 1e-5 * 20, 0
    bpy.ops.object.modifier_apply(modifier="v")
    o.modifiers.new("t", "TRIANGULATE")
    bpy.ops.object.modifier_apply(modifier="t")
else:
    o.modifiers.new("d", "DECIMATE").ratio = min(1.0, n / len(f))
    bpy.ops.object.modifier_apply(modifier="d")
p, q = arrays(o, 3, 20)
np.savez(WK / dst, p=p, f=q)
say(dst, "faces", len(q), "edge use", edge_use(q))
