"""Helpers shared by the background Blender scripts. Arguments after `--`: project folder, then the script's own."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

ARGS = sys.argv[sys.argv.index("--") + 1 :]
D = Path(ARGS[0]).resolve()
ARGS = ARGS[1:]
WK, MAPS, RENDERS = D / "work", D / "maps", D / "renders"
CFG = json.loads((D / "bust.json").read_text())


def say(*a):
    print("CHK", *a, flush=True)


def empty():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def path(p):
    return None if not p else (Path(p) if Path(p).is_absolute() else D / p)


def mesh(name, p, f, uv=None, scale=1.0, link=True):
    """Mesh object from arrays; f has 3 or 4 columns, uv is per corner."""
    m = bpy.data.meshes.new(name)
    m.vertices.add(len(p))
    m.vertices.foreach_set("co", (np.asarray(p) * scale).astype("f4").ravel())
    m.loops.add(f.size)
    m.loops.foreach_set("vertex_index", f.ravel().astype("i4"))
    m.polygons.add(len(f))
    m.polygons.foreach_set("loop_start", np.arange(0, f.size, f.shape[1], dtype="i4"))
    m.update(calc_edges=True)
    m.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    if uv is not None:
        m.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype("f4").ravel())
    o = bpy.data.objects.new(name, m)
    if link:
        bpy.context.scene.collection.objects.link(o)
        bpy.context.view_layer.objects.active = o
        o.select_set(True)
    return o


def arrays(o, sides=3, scale=1.0):
    m = o.data
    p = np.empty(len(m.vertices) * 3, "f4")
    m.vertices.foreach_get("co", p)
    f = np.empty(len(m.loops), "i4")
    m.loops.foreach_get("vertex_index", f)
    return p.reshape(-1, 3) / scale, f.reshape(-1, sides)


def uvs(o, sides=3):
    u = np.empty(len(o.data.loops) * 2, "f4")
    o.data.uv_layers[0].data.foreach_get("uv", u)
    return u.reshape(-1, sides, 2)


def edge_use(f):
    k = f.shape[1]
    e = np.sort(np.vstack([f[:, [i, (i + 1) % k]] for i in range(k)]), 1)
    return np.bincount(np.unique(e, axis=0, return_counts=True)[1]).tolist()


def gpu():
    """Cycles on the graphics card when there is one."""
    S = bpy.context.scene
    S.render.engine = "CYCLES"
    pr = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            pr.compute_device_type = kind
        except TypeError:
            continue
        pr.get_devices()
        if any(d.type == kind for d in pr.devices):
            for d in pr.devices:
                d.use = d.type == kind
            S.cycles.device = "GPU"
            return kind
    S.cycles.device = "CPU"
    return "CPU"


def camera_matrix(R, eye):
    """World matrix from camera rows (x right, y down, z forward)."""
    from mathutils import Matrix

    R, M = np.array(R), np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = R[0], -R[1], -R[2], eye
    return Matrix(M.tolist())
