"""The finished high surface, its landmarks, and small mesh reports used by the reductions."""

from .fair import *

_c = {}


def surface():
    if "hi" not in _c:
        _c["hi"] = (np.load(WK / "high.npz")["p"].astype("f8"), raw()[1])
    return _c["hi"]


def landmarks3d():
    """Landmarks on the final surface; eye rings and lips come from the front photos."""
    c = np.load(WK / "canonical.npy").copy()
    L = np.load(WK / "photo_lm3d.npy")
    ids = EYES[0] + EYES[1] + LIPO[0] + LIPI[0] + LIPI[1]
    c[ids] = L[ids]
    P, F = surface()
    fi, bw, _ = closest(c, P, F, 8)
    return (P[F[fi]] * bw[..., None]).sum(1)


def tris(q):
    return np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def audit(p, q):
    """Edge use, valence, corner angles and folds of a quad mesh."""
    e = np.sort(np.vstack([q[:, [k, (k + 1) % 4]] for k in range(4)]), 1)
    u, n = np.unique(e, axis=0, return_counts=True)
    val = np.bincount(u.ravel(), minlength=len(p))
    x = p[q]
    a = []
    for k in range(4):
        s, t = x[:, (k + 1) % 4] - x[:, k], x[:, k - 1] - x[:, k]
        c = (s * t).sum(1) / np.maximum(np.linalg.norm(s, axis=1) * np.linalg.norm(t, axis=1), 1e-12)
        a.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    n0 = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    n1 = np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])
    return dict(
        quads=len(q),
        edges_not_shared_by_two=int((n != 2).sum()),
        regular_vertices_pct=round(float((val == 4).mean() * 100), 1),
        corner_angle_p1_p50_p99=np.percentile(np.array(a), [1, 50, 99]).round(1).tolist(),
        folded=int(((n0 * n1).sum(1) < 0).sum()),
    )
