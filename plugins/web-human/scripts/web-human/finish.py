"""Open the last pinched triangles, report surface health, save the final high mesh."""

from .fair import *

Q = np.load(WK / "fair.npz")["p"]
P = np.load(WK / "fit_eyes.npz")["p"].astype("f8")
F = raw()[1]
G = graph(F, len(Q))
hs = np.load(WK / "skin.npy") > 0.5


def bad(Q):
    n = normals(Q, F)
    fn = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]])
    a = np.linalg.norm(fn, axis=1)
    return ((fn / np.maximum(a, 1e-20)[:, None] * n[F].mean(1)).sum(1) < 0.35) | (a < 1e-11)


le = np.load(WK / "lids.npz")
LID = np.vstack([le[k] for k in ("up0", "lo0", "up1", "lo1")])
c = np.load(WK / "canonical.npy")
safe = np.vstack([curve(c, LIPI), curve(c, NOST)])
area = hs & (ear_mask(Q) < 0.3) & (Q[:, 2] > 0.37)
prot = np.zeros(len(Q), bool)
k = np.flatnonzero(area)
prot[k] = (near(Q[k], safe, 1.5, 3) > 0.01) | (near(Q[k], LID, 1.2, 2.0) > 0.01)
for it in range(8):
    b = bad(Q) & area[F].all(1) & ~prot[F].any(1)
    print("pinched open-skin triangles", int(b.sum()))
    if not b.any():
        break
    z = np.zeros(len(Q))
    z[F[b].ravel()] = 1
    for _ in range(3 + it):
        z = (G @ z + z > 0) * 1.0
    z *= ~prot
    for _ in range(40):
        Q += 0.7 * z[:, None] * (G @ Q - Q)


# last pass on the original vertices themselves: weighted least squares (cotangent Laplacian) over the open skin, lids / lip seam / nostrils / ears held
def last(Q, base=5.5):
    k = np.flatnonzero(hs & (tilt(Q) > 0.40) & (Q[:, 0] > -0.05))
    r = np.full(len(Q), -1)
    r[k] = np.arange(len(k))
    f = r[F]
    f = f[(f >= 0).all(1)]
    u, i = np.unique(f, return_inverse=True)
    k = k[u]
    f = i.reshape(-1, 3)
    x = Q[k]
    e, n = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True)
    rim = np.zeros(len(k))
    rim[e[n == 1]] = 1
    g = graph(f, len(k))
    hold = np.maximum.reduce(
        [near(x, LID, 2.0, 6.5), near(x, safe, 2.0, 5.0), 0.9 * ear_mask(x, 1.05), near(x, curve(c, NOSE), 1.5, 4)]
    )
    for _ in range(12):
        rim = np.maximum(rim, g @ rim * 0.97)
    hold = np.maximum(hold, rim)
    browL, browR = curve(c, BROW[2:]), curve(c, BROW[:2])
    L = np.full(len(k), base)
    put = lambda m, v: np.exp(np.log(L) * (1 - m) + np.log(v) * m)
    L = put(near(x, np.vstack([browL, browR]), 5, 13), 10.0)
    lam = (L / MM / (2 * np.pi)) ** 4 * np.exp(-12 * hold)
    C, m = cotan(x, f)
    lu = factor(sparse.diags(m) + C.T @ sparse.diags(lam / m) @ C)
    y = lu.solve(m[:, None] * x)
    y += lu.solve(m[:, None] * (x - y))
    print(
        "last pass on", len(k), "vertices, moved mm p50/p99", (np.percentile(np.linalg.norm(y - x, axis=1), [50, 99]) * MM).round(3)
    )
    Q = Q.copy()
    Q[k] = y
    return Q


t0 = time.time()
Q = last(Q)
print(round(time.time() - t0, 1), "s")
for it in range(10):
    b = bad(Q) & area[F].all(1) & ~prot[F].any(1)
    if not b.any():
        break
    z = np.zeros(len(Q))
    z[F[b].ravel()] = 1
    for _ in range(3):
        z = (G @ z + z > 0) * 1.0
    z *= ~prot
    for _ in range(25):
        Q += 0.6 * z[:, None] * (G @ Q - Q)
print("pinched open-skin triangles left", int((bad(Q) & area[F].all(1) & ~prot[F].any(1)).sum()))
np.savez(WK / "high.npz", p=Q.astype("f4"))
d = np.linalg.norm(Q - P, axis=1) * MM
print(
    "final change against the fitted mesh, mm: median",
    np.median(d[area]).round(3),
    "p95",
    np.percentile(d[area], 95).round(2),
    "max",
    d[area].max().round(2),
)
N_ = normals(Q, F)
L = np.load(WK / "photo_lm3d.npy")
e0, e1 = [tuple(L[EYES[s]][:-1].mean(0)) for s in (0, 1)]
v = [
    (0, 9, e0),
    (0, 9, e1),
    (35, 7, e1),
    (0, 5.5, (0, 0.012, 0.51)),
    (30, 5.5, (0, 0.012, 0.53)),
    (-30, 5.5, (0, 0.012, 0.53)),
    (0, 5, (0, 0, 0.76)),
    (0, 1.5, (0, 0, 0.66)),
]
sheet(pmap(lambda a: clay(Q, F, a[0], a[1], a[2], (900, 760), N_=N_), v, 3), WK / "clay_high.jpg", 600, 4)
