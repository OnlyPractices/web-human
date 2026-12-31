"""Joint robust least squares (Gauss-Newton, reweighted) over all head cameras and one focal length, a per-photo torso pose joined
to the head by a neck twist (alignment only, never exported) and a smooth cubic B-spline displacement lattice that reshapes the mesh.
"""

from .pose import *
from scipy import sparse
from scipy.sparse.linalg import lsmr
from scipy.spatial.transform import Rotation as Rn

PIVOT = np.array([-0.02, 0, 0.42])
MM = 400.0  # about 400 mm per unit for a 250 mm tall head


def bend(p, s, tor):
    """Torso transform applied with fraction s: rotation about the neck pivot plus translation."""
    out = np.array(p, "f8")
    m = s > 0
    if m.any() and np.abs(tor).max() > 0:
        out[m] = Rn.from_rotvec(s[m, None] * tor[:3]).apply(p[m] - PIVOT) + PIVOT + s[m, None] * tor[3:]
    return out


class Lattice:
    def __init__(s, h, p):
        lo, hi = p.min(0) - 0.05, p.max(0) + 0.05
        s.h, s.lo = h, np.array(lo) - h
        s.n = np.ceil((np.array(hi) - s.lo) / h).astype(int) + 3
        s.c = np.zeros((s.n.prod(), 3))

    def basis(s, p):
        u = (p - s.lo) / s.h
        k = np.floor(u).astype(int)
        t = u - k
        w = [np.stack([(1 - x) ** 3, 3 * x**3 - 6 * x**2 + 4, -3 * x**3 + 3 * x**2 + 3 * x + 1, x**3], 1) / 6 for x in t.T]
        W3 = (w[0][:, :, None, None] * w[1][:, None, :, None] * w[2][:, None, None, :]).reshape(len(p), -1)
        o = np.stack(np.meshgrid(*[np.arange(-1, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
        q = np.clip(k[:, None] + o[None], 0, s.n - 1)
        return sparse.csr_matrix(
            (
                W3.ravel(),
                (np.repeat(np.arange(len(p)), 64), (q[..., 0] * s.n[1] * s.n[2] + q[..., 1] * s.n[2] + q[..., 2]).ravel()),
            ),
            (len(p), s.n.prod()),
        )

    def __call__(s, p, b=100000):
        return np.concatenate(pmap(lambda k: s.basis(p[k : k + b]) @ s.c, range(0, len(p), b), 4))

    def bending(s):
        I = [sparse.identity(k) for k in s.n]
        D2 = [sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], (k - 2, k)) for k in s.n]
        return sparse.vstack(
            [
                sparse.kron(sparse.kron(D2[0], I[1]), I[2]),
                sparse.kron(sparse.kron(I[0], D2[1]), I[2]),
                sparse.kron(sparse.kron(I[0], I[1]), D2[2]),
            ]
        ).tocsr()


def classes(a, m):
    """0 backdrop, 1 skin, 2 white shirt, 3 jacket."""
    v = cv2.GaussianBlur(a.astype("f4"), (0, 0), 2)
    hi, lo = v.max(2), v.min(2)
    return np.where(m, np.where((lo > 135) & (hi - lo < 55), 2, np.where(hi < 118, 3, 1)), 0)


def cloth_pairs(im, ids, wn, pho, pm):
    """SIFT matches on shirt and jacket, kept when one similarity-plus-perspective map explains them."""
    S = cv2.SIFT_create(5000, contrastThreshold=0.012)
    A, B = norm_gray(im, ids >= 0, 10), norm_gray(pho, pm, 10)
    ma = ((wn > 0.9) & cv2.erode((ids >= 0).astype("u1"), np.ones((9, 9))).astype(bool)).astype("u1")
    mb = cv2.erode(pm.astype("u1"), np.ones((9, 9)))
    mb[: int(0.555 * H)] = 0
    ka, da = S.detectAndCompute(A, ma)
    kb, db = S.detectAndCompute(B, mb)
    z = np.zeros((0, 2))
    if da is None or db is None or min(len(ka), len(kb)) < 20:
        return z, z
    g = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.8 * n.distance]
    if len(g) < 12:
        return z, z
    a, b = np.array([ka[m.queryIdx].pt for m in g]), np.array([kb[m.trainIdx].pt for m in g])
    _, ok = cv2.findHomography(a, b, cv2.RANSAC, 9)
    if ok is None or ok.sum() < 12:
        return z, z
    ok = ok.ravel() > 0
    return a[ok], b[ok]


class Fit:
    def __init__(s, start=None):
        s.p0, s.f, s.uv = raw()
        s.tex = cv2.imread(str(LIT))
        s.X = Photos()
        s.s = neck(s.p0)
        s.p = s.p0.copy()
        s.base = np.zeros_like(s.p0)
        s.tor = np.zeros((NV, 6))
        z = np.load(WK / (start or "pose0.npz"))
        s.cams, s.lf = z["cams"].copy(), float(np.log(z["foc"]))
        s.d0 = float(np.median(s.cams[:, 5]))
        if start:
            s.p = z["p"].astype("f8")
            s.base = s.p - s.p0
            s.tor = z["tor"].copy()

    def view(s, i, k=1.0):
        return shade(bend(s.p, s.s, s.tor[i]), s.f, s.uv, s.tex, s.cams[i], np.exp(s.lf), k)

    def rest(s, xy, ids, bc):
        a = lift(xy, ids, bc, np.column_stack([s.p, s.p0, s.s]), s.f)
        return a[:, :3], a[:, 3:6], a[:, 6]

    def torso_start(s, log=print, only=None):
        fo = np.exp(s.lf)

        def one(i):
            y0 = s.cams[i][0]
            best = None
            full = {}
            sg = -1 if YAWS[i] < 0 else 1
            # turn of the torso against the head
            opts = (
                [sg * a for a in (0, 12, 24, 36)]
                if i in FACE
                else [y0 - sg * a for a in (120, 130, 140, 150, 160, 168)] if REAR[i] else [0]
            )
            for a in opts:
                v = np.zeros(6)
                v[2] = np.radians(a)
                n = 0
                for k in range(5):
                    s.tor[i] = v
                    im, ids, bc, _ = s.view(i)
                    wn = np.where(ids >= 0, (s.s[s.f[ids]] * bc).sum(2), 0)
                    xy, t = cloth_pairs(im, ids, wn, s.X.im[i], s.X.m[i])
                    P, _, q = s.rest(xy, ids, bc) if len(xy) else (np.zeros((0, 3)), 0, np.zeros(0))
                    ok = np.isfinite(P[:, 0])
                    P, q, t = P[ok], q[ok], t[ok]
                    n = len(P)
                    E, te, ne = edge_pairs(
                        ids, bc, np.column_stack([s.p, s.s]), s.f, s.X.c[i], (110 if REAR.get(i) else 80) if k < 2 else 40, 8
                    )
                    h = E[:, 3] > 0.5
                    E, te, ne = E[h], te[h], ne[h]

                    def fun(v):
                        r = [v[:2] * 40, v[3:] * 30]
                        if n:
                            r.append((project(bend(P, q, v), s.cams[i], fo)[:, :2] - t).ravel() / np.sqrt(n / 60 + 0.1))
                        if len(E):
                            r.append(
                                ((project(bend(E[:, :3], E[:, 3], v), s.cams[i], fo)[:, :2] - te) * ne).sum(1)
                                / np.sqrt(len(E) / 40 + 0.1)
                            )
                        return np.concatenate(r)

                    v = least_squares(fun, v, loss="soft_l1", f_scale=5, x_scale=[0.2] * 3 + [0.1] * 3).x
                s.tor[i] = v
                im, ids, *_ = s.view(i)
                c = (classes(im, ids >= 0)[int(0.54 * H) :] != classes(s.X.im[i], s.X.m[i])[int(0.54 * H) :]).mean()
                if best is None or c < best[0]:
                    best = (c, v.copy(), n)
            s.tor[i] = best[1]
            return i, best

        for i, b in pmap(one, range(NV) if only is None else only, 5):
            log(
                NAMES[i],
                "torso yaw to camera",
                round(float(s.cams[i][0] - np.degrees(b[1][2])), 1),
                "class mismatch",
                round(float(b[0]), 3),
                "cloth matches",
                b[2],
            )

    def gather(s, i, it):
        im, ids, bc, _ = s.view(i)
        posed = bend(s.p, s.s, s.tor[i])
        out = []
        face = i in FACE

        def add(kind, xy, t, n, w, top=False):
            P, P0, q = s.rest(xy, ids, bc)
            ok = np.isfinite(P[:, 0]) & ((q < 0.02) if top else True)
            if ok.sum() > 5:
                out.append((kind, P[ok], P0[ok], q[ok], t[ok], None if n is None else n[ok], w))

        if s.X.L[i] is not None:
            La = lms(im)
            if La is not None:
                inner = cv2.erode((ids >= 0).astype("u1"), np.ones((5, 5)))
                ij = np.clip(np.rint(La).astype(int), 0, [W - 1, H - 1])
                ok = inner[ij[:, 1], ij[:, 0]] > 0
                if abs(s.cams[i][0]) > 30:
                    ok &= (La[:, 0] - La[1, 0]) * np.sign(s.cams[i][0]) > -4
                ok[468:] = 0
                add("lm", La[ok], s.X.L[i][ok], None, 1.3 if i in FRONT else 0.8, True)
        if REAR.get(i, 1):
            q, t, v, _ = ear_pairs(im, ids, bc, s.X.im[i], s.X.m[i], posed, s.f, s.cams[i], np.exp(s.lf), (25, 18))
            if v > 0.35:
                add("ear", q, t, None, 0.8, True)
        x, t = flow_pairs(im, ids >= 0, s.X.im[i], s.X.m[i], reach=25)
        add("flow", x, t, None, 0.7 if i in FRONT else 0.5, True)
        wn = np.where(ids >= 0, (s.s[s.f[ids]] * bc).sum(2), 0)
        xy, t = cloth_pairs(im, ids, wn, s.X.im[i], s.X.m[i])
        add("cloth", xy, t, None, 0.5) if len(xy) else None
        A, t, n = edge_pairs(ids, bc, np.column_stack([s.p, s.p0, s.s]), s.f, s.X.c[i], max(12, 30 - 6 * it))
        h = A[:, 6] < (0.05 if REAR.get(i) else 2)
        A, t, n = A[h], t[h], n[h]
        out.append(("edge", A[:, :3], A[:, 3:6], A[:, 6], t, n, 1.0))
        return out

    def step(s, it, lat, bw, log=print):
        K = lat.n.prod()
        rows, rhs, stats = [], [], {}
        data = pmap(lambda i: s.gather(i, it), range(NV))
        for i in range(NV):
            stats[NAMES[i]] = {"yaw_pitch_roll": s.cams[i][:3].round(2).tolist()}
            for kind, P, P0, q, t, n, w in data[i]:
                full = np.r_[s.cams[i], s.tor[i], s.lf]
                pr = lambda v, P=P: project(bend(P, q, v[6:12]), v[:6], np.exp(v[12]))[:, :2]
                x0 = pr(full)
                e = t - x0
                h = np.array([0.05] * 3 + [1e-3] * 3 + [1e-3] * 6 + [1e-3])
                Jv = np.stack([(pr(full + np.eye(13)[k] * h[k]) - x0) / h[k] for k in range(13)], -1)
                Jp = np.stack([(pr(full, P + np.eye(3)[k] * 1e-4) - x0) / 1e-4 for k in range(3)], -1)
                if n is not None:
                    e = (e * n).sum(1)[:, None]
                    Jv = (Jv * n[..., None]).sum(1)[:, None]
                    Jp = (Jp * n[..., None]).sum(1)[:, None]
                r = np.linalg.norm(e, axis=1)
                ww = w / np.sqrt(1 + (r / 3) ** 2) * np.sqrt(300 / max(len(P), 60))
                stats[NAMES[i]][kind] = [round(float(np.median(r)), 2), len(P)]
                B = lat.basis(P0)
                for d in range(e.shape[1]):
                    V = sparse.lil_matrix((len(P), NV * 12 + 1))
                    V[:, 12 * i : 12 * i + 12] = Jv[:, d, :12] * ww[:, None]
                    V[:, -1] = (Jv[:, d, 12] * ww)[:, None]
                    rows.append(sparse.hstack([*[B.multiply((Jp[:, d, k] * ww)[:, None]) for k in range(3)], V.tocsr()]))
                    rhs.append(e[:, d] * ww)
        L = lat.bending()
        px = 1000 * bw
        M = NV * 12 + 1
        for k in range(3):
            rows.append(
                sparse.hstack([sparse.csr_matrix((L.shape[0], k * K)), L * px, sparse.csr_matrix((L.shape[0], (2 - k) * K + M))])
            )
            rhs.append(-(L @ lat.c[:, k]) * px)
        rows.append(sparse.hstack([sparse.identity(3 * K) * 25, sparse.csr_matrix((3 * K, M))]))
        rhs.append(-lat.c.T.ravel() * 25)
        pri = np.r_[np.tile([0.2, 6, 6, 2, 2, 300, 50, 50, 2, 40, 40, 40], NV), 2e3]
        cur = np.r_[
            np.concatenate([np.r_[0, s.cams[i][1:3], 0, 0, s.cams[i][5] - s.d0, s.tor[i][:2], 0, s.tor[i][3:]] for i in range(NV)]),
            0,
        ]
        rows.append(sparse.hstack([sparse.csr_matrix((M, 3 * K)), sparse.diags(pri)]))
        rhs.append(-cur * pri)
        A = sparse.vstack(rows).tocsr()
        b = np.concatenate(rhs)
        sc = np.sqrt(np.asarray(A.multiply(A).sum(0)).ravel() + 1e-9)
        x = lsmr(A @ sparse.diags(1 / sc), b, atol=1e-5, btol=1e-5, maxiter=400)[0] / sc
        lat.c = lat.c + x[: 3 * K].reshape(3, K).T
        v = x[3 * K :]
        s.cams += v[:-1].reshape(NV, 12)[:, :6]
        s.tor += v[:-1].reshape(NV, 12)[:, 6:]
        s.lf += v[-1]
        s.p = s.p0 + s.base + lat(s.p0)
        d = np.linalg.norm(s.p - s.p0, axis=1)[s.s < 0.01] * MM
        log(
            f"-- step {it} h={lat.h} focal {np.exp(s.lf):.2f}  head moved mm median {np.median(d):.2f} p95 {np.percentile(d, 95):.2f} max {d.max():.2f}",
            flush=True,
        )
        return stats

    def save(s, tag):
        np.savez(WK / f"fit_{tag}.npz", p=s.p.astype("f4"), cams=s.cams, foc=np.exp(s.lf), tor=s.tor, s=s.s.astype("f4"))

    def picture(s, path):
        overlay(s.p, s.f, s.uv, s.tex, s.cams, np.exp(s.lf), path, lambda i: bend(s.p, s.s, s.tor[i]))


if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "torso":
        F = Fit()
        F.torso_start()
        F.save("torso")
        F.picture(WK / "fit_torso.jpg")
    else:
        F = Fit("fit_torso.npz")
        for h, n, bw in ((0.13, 2, 1.3), (0.075, 4, 1.0)):
            lat = Lattice(h, F.p0)
            for it in range(n):
                st = F.step(it + (2 if h < 0.1 else 0), lat, bw)
            F.base = F.p - F.p0
        for k, v in st.items():
            print(k, v)
        F.save("joint")
        (WK / "fit_joint.json").write_text(json.dumps(st, indent=1))
        F.picture(WK / "fit_joint.jpg")
    print(round(time.time() - t, 1), "s")
