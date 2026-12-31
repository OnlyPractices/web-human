"""Weighted least-squares fairing of the fitted head:  min  sum w m |x-x0|^2 + sum lam/m |Lx|^2   (L cotangent, m vertex area).
lam varies over the surface and sets the shortest relief wavelength that survives; w is reweighted so that hair clumps and stubble count as outliers.
"""

from .pose import *
from scipy import sparse
from scipy.sparse.linalg import splu

MM = 400.0
EYES = [
    [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33],
    [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263],
]
LIPO = [[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61]]
LIPI = [[78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308], [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]]
NOSE = [[129, 48, 64, 98, 97, 2, 326, 327, 294, 278, 358]]
NOST = [[64, 98, 97, 2, 326, 327, 294]]
BROW = [[70, 63, 105, 66, 107], [46, 53, 52, 65, 55], [300, 293, 334, 296, 336], [276, 283, 282, 295, 285]]


def curve(c, paths, step=0.0008):
    out = []
    for q in paths:
        x = c[q]
        for a, b in zip(x[:-1], x[1:]):
            out.append(a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step)))[:, None])
    return np.vstack(out)


def near(x, pts, r0, r1):
    d = cKDTree(pts).query(x, workers=-1)[0] * MM
    return ramp((r1 - d) / (r1 - r0))  # radii in mm


def ear_mask(x, grow=1.0):
    e = np.hypot((x[:, 0] - 0.005) / (0.055 * grow), (x[:, 2] - 0.640) / (0.095 * grow))
    return ramp((1.35 - e) / 0.35) * ramp((np.abs(x[:, 1]) - 0.165) / 0.025)


def cotan(p, f):
    n = len(p)
    R, C, V = [], [], []
    area = np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1) / 2
    for a in range(3):
        i, j, k = f[:, a], f[:, (a + 1) % 3], f[:, (a + 2) % 3]
        u, v = p[i] - p[k], p[j] - p[k]
        c = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-14), -2, 10) / 2
        R += [i, j]
        C += [j, i]
        V += [c, c]
    S = sparse.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (n, n))
    return S - sparse.diags(np.asarray(S.sum(1)).ravel()), np.maximum(np.bincount(f.ravel(), np.repeat(area / 3, 3), n), 1e-11)


def factor(A):
    return splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


def closest(q, p, f, k=8):
    """Nearest point on a mesh (candidate faces from nearest centroids) as face id, barycentrics, distance."""
    tree = cKDTree(p[f].mean(1))
    cand = tree.query(q, k=k, workers=-1)[1]
    best = np.full(len(q), 1e9)
    fi = np.zeros(len(q), int)
    bw = np.zeros((len(q), 3))
    for j in range(k):
        t = cand[:, j]
        a, b, d = p[f[t, 0]], p[f[t, 1]], p[f[t, 2]]
        e0, e1, r = b - a, d - a, q - a
        d00, d01, d11, d20, d21 = [np.einsum("ij,ij->i", *v) for v in ((e0, e0), (e0, e1), (e1, e1), (r, e0), (r, e1))]
        den = np.maximum(d00 * d11 - d01 * d01, 1e-24)
        v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
        B = np.clip(np.column_stack([1 - v - w, v, w]), 0, 1)
        B /= B.sum(1, keepdims=True)
        s = np.linalg.norm(a * B[:, :1] + b * B[:, 1:2] + d * B[:, 2:] - q, axis=1)
        u = s < best
        best[u], fi[u], bw[u] = s[u], t[u], B[u]
    return fi, bw, best


def graph(f, n):
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    G = sparse.csr_matrix((np.ones(2 * len(e), "f4"), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))
    return sparse.diags(1 / np.maximum(np.asarray(G.sum(1)).ravel(), 1)) @ G


def spots(x):
    # single lumps named in bust.json as [y, z] seen from the front
    return np.array([x[np.argmin(np.hypot(x[:, 1] - y, x[:, 2] - z) - 0.02 * x[:, 0])] for y, z in CFG["smooth_spots"]])


def wavelength(x, c):
    """Shortest surviving relief, in mm."""
    fore = ramp((x[:, 2] - 0.735) / 0.03)
    L = 13.0 * (1 - fore) + 9.5 * fore
    put = lambda m, v: np.exp(np.log(L) * (1 - m) + np.log(v) * m)
    skull = np.maximum(ramp((x[:, 2] - 0.80) / 0.06), ramp((0.12 - x[:, 0]) / 0.08))
    L = put(skull, 26.0)
    L = put(near(x, curve(c, BROW), 5, 11), 10.0)
    L = put(near(x, curve(c, EYES), 9, 16), 8.5)
    L = put(near(x, curve(c, NOSE), 5, 12), 5.0)
    L = put(near(x, curve(c, NOST), 2.5, 6), 2.6)
    L = put(near(x, curve(c, LIPO), 3, 8), 5.0)
    L = put(near(x, curve(c, LIPI), 1.2, 4), 2.2)
    L = put(ear_mask(x), 1.8)
    beard = ramp((0.53 - x[:, 2]) / 0.02) * ramp((x[:, 0] - 0.02) / 0.05) * (1 - near(x, curve(c, LIPO), 2, 6))
    L = put(beard, 11.0)
    L = put(near(x, spots(x), 4.0, 8.0), 15.0) if len(CFG.get("smooth_spots", [])) else L
    L = put(ramp((0.36 - x[:, 2]) / 0.03) * ramp((0.47 - tilt(x)) / 0.05), 15.0)
    return L


if __name__ == "__main__":
    t = time.time()
    z = np.load(WK / "proxy_eyes.npz")
    p, f = z["p"].astype("f8"), z["f"]
    c = np.load(WK / "canonical.npy")
    vc = np.load(WK / "skin.npy")
    sk = vc[cKDTree(np.load(WK / "fit_eyes.npz")["p"]).query(p, workers=-1)[1]]
    hv = (tilt(p) > 0.43) | ((sk > 0.5) & (tilt(p) > 0.22))
    f = f[hv[f].all(1)]
    u, inv = np.unique(f, return_inverse=True)
    p, f, sk = p[u], inv.reshape(-1, 3), sk[u]
    print("proxy head vertices", len(p), flush=True)
    e, k = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True)
    rim = np.zeros(len(p), bool)
    rim[e[k == 1]] = 1
    C, m = cotan(p, f)
    G = graph(f, len(p))
    head = np.where(rim, 0.0, 1.0)
    for _ in range(6):
        head = np.minimum(head, G @ head + 0.0)
        head[rim] = 0
    for _ in range(6):
        head = 0.5 * head + 0.5 * (G @ head)
        head[rim] = 0
    head = ramp(head)
    lg = np.log(wavelength(p, c))
    for _ in range(30):
        lg = 0.5 * lg + 0.5 * (G @ lg)
    lam = (np.exp(lg) / MM / (2 * np.pi)) ** 4
    w = np.ones(len(p))
    hold = np.where(rim, 1e4, 1.0)
    n0 = normals(p, f)
    soft = near(p, np.vstack([curve(c, NOST), curve(c, LIPI)]), 2, 5)
    soft = np.maximum(soft, ear_mask(p))
    le = np.load(WK / "lids.npz")
    LID = np.vstack([le[k] for k in ("up0", "lo0", "up1", "lo1")])
    eye = near(p, LID, 4.5, 8.5)
    lam *= np.exp(-9 * eye)
    R = C.T @ sparse.diags(lam / m) @ C
    for it in range(4):
        lu = factor(sparse.diags(m * w * hold) + R)
        S = lambda v: lu.solve(m[:, None] * (w * hold)[:, None] * v)
        y = S(p)
        x = y + S(p - y) if it == 3 else y
        r = np.abs(((p - y) * n0).sum(1)) * MM
        sg = 0.13 + 0.6 * soft
        w = np.maximum(1 / (1 + (r / sg) ** 2), 0.02)
        w = np.maximum(w, 20 * eye)
        print(
            "round",
            it,
            "residual mm p50/p95/max",
            np.percentile(r, [50, 95, 100]).round(3),
            round(time.time() - t, 1),
            "s",
            flush=True,
        )
    d = (x - p) * head[:, None]
    print("moved mm p50/p95/max", np.percentile(np.linalg.norm(d, axis=1)[head > 0.9] * MM, [50, 95, 100]).round(2))
    j = np.load(WK / "fit_eyes.npz")
    P = j["p"].astype("f8")
    F = raw()[1]
    hs = np.load(WK / "skin.npy")
    hi = np.flatnonzero((tilt(P) > 0.43) | ((hs > 0.5) & (tilt(P) > 0.22)))
    fi, bw, dist = closest(P[hi], p, f, 10)
    near_ = dist < 0.006
    hi, fi, bw = hi[near_], fi[near_], bw[near_]
    Q = P.copy()
    Q[hi] += (d[f[fi]] * bw[..., None]).sum(1)
    print("transfer", round(time.time() - t, 1), flush=True)
    g = np.zeros(len(P))
    g[hi] = (
        (head[f[fi]] * bw).sum(1)
        * (1 - 0.92 * near(P[hi], np.vstack([curve(c, LIPI), curve(c, NOST)]), 1.0, 3.0))
        * (1 - 0.85 * ear_mask(P[hi]))
        * (1 - near(P[hi], LID, 4.0, 8.0))
    )
    Gh = graph(F, len(P))
    g = g[:, None]
    for _ in range(45):
        Q += 0.6 * g * (Gh @ Q - Q)
        Q -= 0.61 * g * (Gh @ Q - Q)
    for _ in range(10):
        Q += 0.5 * g * (Gh @ Q - Q)
    safe = np.vstack([curve(c, LIPI), curve(c, NOST)])
    zone = (
        (1 - near(P[hi], safe, 3, 6))
        * (1 - near(P[hi], LID, 6, 9))
        * (1 - ear_mask(P[hi], 1.15))
        * ramp((P[hi, 0] + 0.06) / 0.05)
        * ramp((tilt(P[hi]) - 0.43) / 0.03)
    )
    z1 = np.zeros((len(P), 1))
    z1[hi, 0] = zone
    k = hi[zone > 0.01]
    B0 = Q.copy()  # open skin: vertices sit on the faired surface itself and only slide along it, so folded hair clumps disappear
    for r_ in range(9):
        fi, bw, _ = closest(Q[k], x, f, 8)
        Q[k] = (x[f[fi]] * bw[..., None]).sum(1)
        for _ in range(12):
            Q += 0.6 * z1 * (Gh @ Q - Q)
    fi, bw, _ = closest(Q[k], x, f, 8)
    Q[k] = (x[f[fi]] * bw[..., None]).sum(1)
    Q = B0 * (1 - z1) + Q * z1
    for _ in range(12):
        Q += 0.5 * np.minimum(g, z1) * (Gh @ Q - Q)
        Q -= 0.5 * np.minimum(g, z1) * (Gh @ Q - Q)
    nq = normals(Q, F)
    a, b_, c_ = Q[F[:, 0]], Q[F[:, 1]], Q[F[:, 2]]
    fn = np.cross(b_ - a, c_ - a)
    flip = ((fn * nq[F].mean(1)).sum(1) < 0) & (z1[F[:, 0], 0] > 0.5)
    print("open-skin vertices", len(k), "flipped triangles", int(flip.sum()))
    np.savez(WK / "fair.npz", p=Q)
    print("done", round(time.time() - t, 1), "s")
    N_ = normals(Q, F)
    v = [
        (0, 1.5, (0, 0, 0.66)),
        (0, 4.2, (0, 0.012, 0.69)),
        (0, 4.5, (0, 0.012, 0.52)),
        (40, 3, (0.1, 0, 0.62)),
        (-40, 3, (0.1, 0, 0.62)),
        (90, 3, (0.15, 0, 0.62)),
    ]
    sheet(pmap(lambda a: clay(Q, F, a[0], a[1], a[2], (1000, 1000), N_=N_), v, 3), WK / "clay_fair.jpg", 900, 3)
