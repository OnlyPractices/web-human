# QuadriFlow in the magnified space written by `quad_space`: more quads fall on eyes, lips, nose and ears: -- PROJECT QUADS
import sys, os; sys.path.insert(0, os.path.dirname(__file__))  # fmt: skip
from common import *
import bmesh

empty()
z = np.load(WK / "quad_space.npz")
o = mesh("q", z["w"], z["f"], scale=20)
b = bmesh.new()
b.from_mesh(o.data)
bmesh.ops.dissolve_degenerate(b, edges=b.edges[:], dist=3e-4)
for _ in range(6):  # QuadriFlow needs a closed surface where every edge has two faces
    bad = [e for e in b.edges if not e.is_manifold or not e.is_contiguous]
    if not bad:
        break
    bmesh.ops.delete(b, geom=list({f for e in bad for v in e.verts for f in v.link_faces}), context="FACES")
    bmesh.ops.delete(b, geom=[v for v in b.verts if not v.link_faces], context="VERTS")
    bmesh.ops.holes_fill(b, edges=[e for e in b.edges if e.is_boundary], sides=0)
    bmesh.ops.triangulate(b, faces=[f for f in b.faces if len(f.verts) > 3])
bmesh.ops.triangulate(b, faces=[f for f in b.faces if len(f.verts) > 3])
bmesh.ops.recalc_face_normals(b, faces=b.faces[:])
say("input faces", len(b.faces), "bad edges", sum(not e.is_manifold for e in b.edges))
b.to_mesh(o.data)
b.free()
r = bpy.ops.object.quadriflow_remesh(use_mesh_symmetry=False, use_preserve_sharp=False, use_preserve_boundary=False, smooth_normals=False, mode="FACES", target_faces=int(ARGS[0]), seed=1)  # fmt: skip
n = np.empty(len(o.data.polygons), "i4")
o.data.polygons.foreach_get("loop_total", n)
assert "FINISHED" in r and (n == 4).all(), "QuadriFlow failed; try another quad count"
p, q = arrays(o, 4, 20)
np.savez(WK / "quad_raw.npz", w=p, q=q)
say("quads", len(q), "edge use", edge_use(q))
