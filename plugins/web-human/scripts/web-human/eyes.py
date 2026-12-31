"""Rebuild both eyes on the original mesh: the fused lash flaps are cut out of an eye-facing depth map, skin is refilled by a thin-plate least-squares fit,
the lid margin follows the landmarks of the front photos and the eyeball becomes a sphere. Mesh connectivity and UVs stay as they are.
"""

from .fair import *
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, gaussian_filter, distance_transform_edt

G = 0.12
UW, VLO, VHI = 27.0, -19.0, 17.0
LEDGE = 1.0  # mm: grid step, window, width of the lid edge


def spline(x, n, closed=False):
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1) ** 0.5)]
    q = CubicSpline(t, x)(np.linspace(0, t[-1], 4 * n))
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return np.column_stack([np.interp(np.linspace(0, d[-1], n), d, q[:, k]) for k in range(x.shape[1])])


def frame(c, s):
    a = np.radians(12 if s else -12)
    n = np.array([np.cos(a), np.sin(a), 0])
    u = np.array([-np.sin(a), np.cos(a), 0])
    return np.column_stack([u, [0, 0, 1.0], n])


class Eye:
    def __init__(e, P, F, L, s, log=print):
        ring = L[EYES[s]]
        up = ring[8:]
        lo = ring[:9]
        e.o = ring[:-1].mean(0)
        e.R = frame(e.o, s)
        loc = lambda x: (x - e.o) @ e.R * MM
        e.loc = loc
        e.up, e.lo = spline(loc(up)[::-1], 300), spline(loc(lo), 300)
        poly = np.vstack([e.lo, e.up[::-1][1:-1]])
        e.poly = poly  # both arcs run from the outer to the inner corner
        nu, nv = int(2 * UW / G) + 1, int((VHI - VLO) / G) + 1
        e.shape = (nv, nu)
        uu, vv = np.meshgrid(-UW + G * np.arange(nu), VLO + G * np.arange(nv))
        e.uu, e.vv = uu, vv
        m = np.zeros(e.shape, "u1")
        cv2.fillPoly(m, [np.rint((poly[:, :2] - [-UW, VLO]) / G * 16).astype("i4")], 1, 8, 4)
        e.sd = (np.where(m, -distance_transform_edt(m), distance_transform_edt(1 - m)) * G).astype("f4")  # + outside the opening
        Q = loc(P)
        w = np.flatnonzero(
            (np.abs(Q[:, 0]) < UW + 3) & (Q[:, 1] > VLO - 3) & (Q[:, 1] < VHI + 3) & (Q[:, 2] > -45) & (Q[:, 2] < 30)
        )
        e.w = w
        r = np.full(len(P), -1)
        r[w] = np.arange(len(w))
        f = r[F]
        f = f[(f >= 0).all(1)]
        e.f = f
        e.q = Q[w]
        x = np.column_stack([(e.q[:, 0] + UW) / G, (e.q[:, 1] - VLO) / G, 100 - e.q[:, 2]])
        ids, bc, dep = raster(x, f, size=(nu, nv))
        D = np.where(ids >= 0, (e.q[f[ids], 2] * bc).sum(2), np.nan)
        e.raw = D
        ax = np.interp(
            uu,
            e.up[::1, 0] if e.up[0, 0] < e.up[-1, 0] else e.up[::-1, 0],
            np.linspace(e.up[0, 1], e.up[-1, 1], 300) if e.up[0, 0] < e.up[-1, 0] else np.linspace(e.up[-1, 1], e.up[0, 1], 300),
        )
        t = ramp((vv - ax + 1.5) / 3.0)
        cor = np.minimum(np.hypot(uu - e.up[0, 0], vv - e.up[0, 1]), np.hypot(uu - e.up[-1, 0], vv - e.up[-1, 1]))
        e.cor = cor
        e.band = gaussian_filter((8.2 * (1 - t) + 4.0 * t) * (0.62 + 0.38 * ramp((cor - 1.5) / 6)), 6)
        inside = (e.sd < -1.6) & np.isfinite(D)
        X = np.column_stack([uu[inside], vv[inside], D[inside]])[::3]
        rad = 12.2
        from scipy.optimize import least_squares as ls

        fit = ls(lambda c: np.linalg.norm(X - c, axis=1) - rad, X.mean(0) - [0, 0, rad - 1], loss="soft_l1", f_scale=0.2)
        e.c = fit.x
        log(
            "eye",
            s,
            "sphere centre",
            e.c.round(2),
            "residual mm p50/p95",
            np.percentile(np.abs(np.linalg.norm(X - e.c, axis=1) - rad), [50, 95]).round(2),
        )
        rr = np.maximum(rad**2 - (uu - e.c[0]) ** 2 - (vv - e.c[1]) ** 2, 9.0)
        e.ball = e.c[2] + np.sqrt(rr)
        # lid height on the margin: eyeball plus lid thickness, thinner at the corners
        b = lambda c: map_coordinates(e.ball, [(c[:, 1] - VLO) / G, (c[:, 0] + UW) / G], order=1)
        k = np.linspace(0, 1, 300)
        tp = np.clip(np.minimum(k, 1 - k) / 0.30, 0, 1)
        e.thick = 0.5 + 1.5 * ramp(tp)
        hu, hl = b(e.up) + e.thick * 1.05, b(e.lo) + e.thick * 0.9
        good = np.isfinite(D) & (e.sd > e.band)
        n = D.size
        Dx = cv2.dilate((~np.isfinite(D)).astype("u1"), np.ones((5, 5))) > 0
        good &= ~Dx
        W_ = np.where(good, 1.0, 0.0)
        T = np.where(good, D, 0.0)
        rows = []
        # corners of the raw surface pull the margin height so that it joins the skin without a step
        ci = np.vstack([np.column_stack([e.up[:, :2], hu]), np.column_stack([e.lo[:, :2], hl])])
        iu, iv = np.rint((ci[:, 0] + UW) / G).astype(int), np.rint((ci[:, 1] - VLO) / G).astype(int)
        wc = 25 * np.r_[ramp((tp - 0.45) / 0.55), ramp((tp - 0.45) / 0.55)]
        np.add.at(W_, (iv, iu), wc)
        np.add.at(T, (iv, iu), ci[:, 2] * wc)
        T = T / np.maximum(W_, 1e-9)
        Iu, Iv = sparse.identity(nu), sparse.identity(nv)
        d2 = lambda k: sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], (k - 2, k))
        d1 = lambda k: sparse.diags([-1.0, 1.0], [0, 1], (k - 1, k))
        lam = (7.0 / G / (2 * np.pi)) ** 4
        K = sparse.kron(Iv, d2(nu))
        M_ = sparse.kron(d2(nv), Iu)
        N = sparse.kron(d1(nv), d1(nu))
        A = sparse.diags(W_.ravel() + 1e-7) + lam * (K.T @ K + M_.T @ M_ + 2 * N.T @ N)
        skin = (
            factor(A.tocsr())
            .solve((W_ * np.where(W_ > 0, T, 0) + 1e-7 * np.nan_to_num(D, nan=np.nanmean(D))).ravel())
            .reshape(e.shape)
        )
        k = ramp(1 + e.sd / LEDGE)
        e.skin = skin
        base = np.logaddexp(e.ball * 4, (skin - 0.5 - 0.22 * np.maximum(e.cor - 1, 0) ** 1.5) * 4) / 4
        base = np.minimum(base, np.maximum(skin - 0.25, e.ball))
        e.inner = base
        H_ = np.where(e.sd >= 0, skin, base * (1 - k) + np.maximum(skin, base) * k)
        e.h = gaussian_filter(H_, 0.22 / G)

    def place(e, log=print):
        q, f = e.q, e.f
        at = lambda a, x: map_coordinates(
            a, [np.clip((x[:, 1] - VLO) / G, 0, e.shape[0] - 1), np.clip((x[:, 0] + UW) / G, 0, e.shape[1] - 1)], order=1
        )
        sd, band = at(e.sd, q), at(e.band, q)
        g = graph(f, len(q))
        a2 = lambda x: (x[f[:, 1], 0] - x[f[:, 0], 0]) * (x[f[:, 2], 1] - x[f[:, 0], 1]) - (x[f[:, 1], 1] - x[f[:, 0], 1]) * (
            x[f[:, 2], 0] - x[f[:, 0], 0]
        )
        X = q[:, :2].copy()
        sg = np.sign(np.median(a2(X)))
        free = (sd < band + 1.0) & (sd > -1.5)
        near_ = sd < band + 5
        # flatten folds: free vertices at the mean of their neighbours, the free set grows where triangles still point backwards
        for r in range(8):
            fr = np.flatnonzero(free)
            fx = ~free
            lu = sparse.linalg.splu((sparse.identity(len(fr)) - g[fr][:, fr]).tocsc())
            X[fr] = np.column_stack([lu.solve(g[fr][:, fx] @ q[fx, k]) for k in (0, 1)])
            bad = (a2(X) * sg < 1e-7) & near_[f].all(1)
            if not bad.any():
                break
            z = np.zeros(len(q))
            z[f[bad].ravel()] = 1
            for _ in range(3 + r):
                z = np.maximum(z, g @ z > 0)
            free |= (z > 0) & near_
        log("   folds left", int(bad.sum()), "free vertices", int(free.sum()))
        grid = np.gradient(gaussian_filter(e.sd, 1.5), G)
        for it in range(14):  # draw a clean row of vertices onto the lid margin, relax the rest around it
            s = at(e.sd, X)
            snap = np.abs(s) < 0.24
            X[snap] -= 0.7 * (s[snap, None] * np.column_stack([at(grid[1], X[snap]), at(grid[0], X[snap])]))
            mv = free & ~snap
            X[mv] += 0.35 * ((g @ X)[mv] - X[mv])
        h = at(e.h, X)
        s = at(e.sd, X)
        k = ramp((band + 7 - s) / 5.5)[:, None]
        n = np.column_stack([X, h])
        out = q * (1 - k) + n * k
        bad = (a2(out) * sg < 0) & (at(e.sd, out) < 8)[f].all(1)
        log("   flipped after placing", int(bad.sum()))
        return e.w, out @ e.R.T / MM + e.o


if __name__ == "__main__":
    t = time.time()
    P = np.load(WK / "fit_joint.npz")["p"].astype("f8")
    F = raw()[1]
    L = np.load(WK / "photo_lm3d.npy")
    V = P.copy()
    keep = {}
    for s in (0, 1):
        e = Eye(P, F, L, s)
        w, x = e.place()
        V[w] = x
        keep[f"up{s}"], keep[f"lo{s}"] = [
            np.column_stack([c[:, :2], map_coordinates(e.h, [(c[:, 1] - VLO) / G, (c[:, 0] + UW) / G], order=1)]) @ e.R.T / MM + e.o
            for c in (e.up, e.lo)
        ]
        keep[f"c{s}"] = e.c @ e.R.T / MM + e.o
    np.savez(WK / "lids.npz", **keep)
    z = dict(np.load(WK / "fit_joint.npz"))
    z["p"] = V.astype("f4")
    np.savez(WK / "fit_eyes.npz", **z)
    print(round(time.time() - t, 1), "s")
    ims = []
    for s in (0, 1):
        c = L[EYES[s]][:-1].mean(0)
        for y, pt in ((0, 0), (35 if s else -35, 0), (0, -35), (-30 if s else 30, 0)):
            ims.append(clay(V, F, y, 11, tuple(c), (760, 560), pt))
    sheet(ims, WK / "eye_new.jpg", 480, 4)
