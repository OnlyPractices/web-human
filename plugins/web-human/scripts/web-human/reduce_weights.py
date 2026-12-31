"""Protection weight per high-mesh vertex for the edge-collapse reduction: orbit first, then lips, nose and ears, then the open face; skull, neck and cloth give up most triangles."""

from .surface import *

P, F = surface()
c = landmarks3d()
L = np.load(WK / "lids.npz")
LID = np.vstack([L[k] for k in ("up0", "lo0", "up1", "lo1")])
w = np.full(len(P), 0.02)
hd = tilt(P) > 0.43
w[hd] = 0.06
k = np.flatnonzero((P[:, 0] > 0.1) & (P[:, 2] > 0.36) & (P[:, 2] < 0.86))
x = P[k]
w[k] = np.maximum.reduce(
    [
        w[k],
        0.14 * np.ones(len(k)),
        0.9 * near(x, LID, 2, 9),
        0.5 * near(x, LID, 6, 20),
        0.32 * near(x, curve(c, BROW), 6, 12),
        0.60 * near(x, curve(c, LIPO), 2, 8),
        0.75 * near(x, curve(c, LIPI), 1.5, 4),
        0.55 * near(x, curve(c, NOSE), 3, 9),
        0.65 * near(x, curve(c, NOST), 2, 5),
    ]
)
w = np.maximum(w, 0.42 * ear_mask(P))
G = graph(F, len(P))
for _ in range(10):
    w = 0.5 * w + 0.5 * (G @ w)
w = 0.55 * w / w.max()
np.save(WK / "reduce_w.npy", w.astype("f4"))
print("weights", np.percentile(w, [5, 50, 95, 100]).round(3))
