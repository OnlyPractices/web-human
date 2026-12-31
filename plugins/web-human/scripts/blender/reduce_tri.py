# Weighted edge collapse of the high mesh, original UVs kept; the weights hold eyes, lips, nose and ears: -- PROJECT TRIANGLES
import sys, os; sys.path.insert(0, os.path.dirname(__file__))  # fmt: skip
from common import *

n = int(ARGS[0])
empty()
r = np.load(WK / "raw.npz")
o = mesh("t", np.load(WK / "high.npz")["p"], r["f"], r["uv"], scale=10)
g = o.vertex_groups.new(name="keep")
w = np.rint(np.load(WK / "reduce_w.npy") * 100).astype(int)
for v in np.unique(w):
    g.add(np.flatnonzero(w == v).tolist(), float(v / 100), "REPLACE")
d = o.modifiers.new("d", "DECIMATE")
d.ratio, d.vertex_group, d.vertex_group_factor = n / len(r["f"]), "keep", 0.5
d.invert_vertex_group = d.use_collapse_triangulate = True
bpy.ops.object.modifier_apply(modifier="d")
p, f = arrays(o, 3, 10)
np.savez(WK / "tri.npz", p=p, f=f, uv=uvs(o))
say("triangles", len(f), "edge use", edge_use(f))
