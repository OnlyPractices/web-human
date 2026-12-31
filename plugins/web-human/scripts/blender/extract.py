# The generated GLB -> welded arrays in Blender axes; textures that bust.json does not name are taken from the GLB.
import sys, os; sys.path.insert(0, os.path.dirname(__file__))  # fmt: skip
from common import *

empty()
src = path(CFG["mesh"])
{".glb": lambda s: bpy.ops.import_scene.gltf(filepath=s), ".gltf": lambda s: bpy.ops.import_scene.gltf(filepath=s),
 ".fbx": lambda s: bpy.ops.import_scene.fbx(filepath=s), ".obj": lambda s: bpy.ops.wm.obj_import(filepath=s)}[src.suffix.lower()](str(src))  # fmt: skip
obs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
P, F, U, base = [], [], [], 0
for o in obs:
    m = o.data
    m.calc_loop_triangles()
    p, _ = np.empty(len(m.vertices) * 3, "f4"), None
    m.vertices.foreach_get("co", p)
    M = np.array(o.matrix_world)
    t = np.empty(len(m.loop_triangles) * 3, "i4")
    m.loop_triangles.foreach_get("loops", t)
    v = np.empty(len(m.loops), "i4")
    m.loops.foreach_get("vertex_index", v)
    u = np.empty(len(m.loops) * 2, "f4")
    m.uv_layers[0].data.foreach_get("uv", u)
    P.append(p.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
    F.append(v[t].reshape(-1, 3) + base)
    U.append(u.reshape(-1, 2)[t].reshape(-1, 3, 2))
    base += len(P[-1])
p, f, uv = np.vstack(P), np.vstack(F), np.vstack(U)
size = np.ptp(p, axis=0).max()
_, i, inv = np.unique(np.rint(p / size * 2**20).astype("i8"), axis=0, return_index=True, return_inverse=True)
g = inv.ravel()[f]
ok = (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 2] != g[:, 0])
np.savez(WK / "extracted.npz", p=p[i], f=g[ok].astype("i4"), uv=uv[ok])
say(
    "vertices",
    len(p),
    "->",
    len(i),
    "faces",
    len(f),
    "->",
    int(ok.sum()),
    "edge use",
    edge_use(g[ok]),
    "size",
    np.ptp(p, axis=0).round(3),
)
