"""All photos -> one base colour on the original UVs. Per texel weighted least squares over all photos that see it; per-photo lighting (log gain, second-order
harmonics of the normal) is solved jointly; residual misalignment is measured with optical flow between render and photo and removed; unseen skin is completed from the generator texture.
"""

from .fit import *
from .fair import BROW, curve, near, graph, cotan, factor, EYES, LIPO, LIPI, NOST, MM

T4 = 4096
STR = 0.3  # share of each photo's own lighting that is removed before averaging
LEAD = np.array(LEADS)  # which photo leads for fine detail (bust.json: views[].detail)


def sh(n):
    x, y, z = n.T
    return np.column_stack([np.ones(len(n)), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1]).astype("f4")


class Bake:
    def __init__(s):
        s.p = np.load(WK / "high.npz")["p"].astype("f8")
        _, s.f, s.uv = raw()
        z = np.load(WK / "fit_joint.npz")
        s.cams, s.foc, s.tor, s.s = z["cams"], float(z["foc"]), z["tor"], z["s"].astype("f8")
        u = s.uv.reshape(-1, 2)
        x = np.column_stack([u[:, 0] * T4 - 0.5, (1 - u[:, 1]) * T4 - 0.5, np.ones(len(u))])
        ids, bc, _ = raster(x, np.arange(len(u)).reshape(-1, 3), size=(T4, T4))
        s.j = np.flatnonzero(ids.ravel() >= 0)
        s.t = ids.ravel()[s.j]
        s.b = bc.reshape(-1, 3)[s.j]
        sk = np.load(WK / "skin.npy")
        sk = np.maximum(sk, tilt(s.p) > 0.47)
        from scipy.sparse.csgraph import connected_components as cc

        e = s.f[(sk[s.f] > 0.5).all(1)]
        lab = cc(
            sparse.csr_matrix((np.ones(2 * len(e)), (e[:, [0, 1]].ravel(), e[:, [1, 2]].ravel())), (len(sk), len(sk))),
            directed=False,
        )[1]
        main = np.bincount(lab[e[:, 0]]).argmax()
        sk = ((lab == main) & (sk > 0.5)).astype("f8")
        s.sk = np.maximum(sk, tilt(s.p) > 0.47).astype("f8")
        G = graph(s.f, len(s.p))
        for _ in range(6):
            s.sk = 0.5 * s.sk + 0.5 * (G @ s.sk)
        s.skin = s.at(s.sk[:, None])[:, 0]
        s.k = np.flatnonzero(s.skin > 0.01)
        print("texels", len(s.j), "skin", len(s.k), flush=True)

    def at(s, v, k=None):
        t, b = (s.t, s.b) if k is None else (s.t[k], s.b[k])
        f = s.f[t]
        return (v[f[:, 0]] * b[:, :1] + v[f[:, 1]] * b[:, 1:2] + v[f[:, 2]] * b[:, 2:]).astype("f4")

    def image(s, T, pad=8):
        im = np.zeros((T4 * T4, 3), "f4")
        im[s.j] = T
        im = im.reshape(T4, T4, 3)
        m = np.zeros(T4 * T4, "f4")
        m[s.j] = 1
        m = m.reshape(T4, T4)
        base = im.copy()
        have = m.copy()
        for r in (3, 7, 15, 31):
            b, w = cv2.blur(base * have[..., None], (r, r)), cv2.blur(have, (r, r))
            fill = (have == 0) & (w > 1e-4)
            base[fill] = b[fill] / w[fill][:, None]
            have[fill] = 1
        return base

    def view(s, i, k=1.0):
        return raster(project(bend(s.p, s.s, s.tor[i]), s.cams[i], s.foc, k), s.f, k)


def fetch(a, xy):
    return np.concatenate(
        [
            cv2.remap(a, q[None], None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[0].reshape(len(q), -1)
            for q in np.array_split(xy.astype("f4"), len(xy) // 30000 + 1)
        ]
    )


def observe(B, i, flow=None, calm=None):
    v = bend(B.p, B.s, B.tor[i])
    x = project(v, B.cams[i], B.foc, 2)
    ids, bc, dep = raster(x, B.f, 2)
    xy = B.at(x, B.k)
    n = B.at(normals(v, B.f), B.k)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    R = rot(*B.cams[i][:3])
    eye = CENTER - R.T @ np.array([*B.cams[i][3:5], np.exp(B.cams[i][5])])
    e = eye - B.at(v, B.k)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    cos = (n * e).sum(1)
    ij = np.rint(xy[:, :2]).astype(int)
    ok = (ij >= 1).all(1) & (ij[:, 0] < 2 * W - 1) & (ij[:, 1] < 2 * H - 1) & (cos > 0.12)
    d = np.full(len(xy), 1e9, "f4")
    d[ok] = dep[ij[ok, 1], ij[ok, 0]]
    ok &= xy[:, 2] < d + 0.003
    q = np.flatnonzero(ok)
    a = cv2.imread(str(PHOTOS / f"{NAMES[i]}.png")).astype("f4")
    mk = subject_mask(i, 2)
    dd = np.where(ids >= 0, dep, 99).astype("f4")
    jump = cv2.dilate(dd, np.ones((3, 3))) - cv2.erode(dd, np.ones((3, 3))) > 0.015
    safe = cv2.distanceTransform(((ids >= 0) & ~jump & mk).astype("u1"), cv2.DIST_L2, 5)
    m3 = cv2.erode(mk.astype("u1"), np.ones((5, 5))).astype("f4")
    low = cv2.GaussianBlur(a * m3[..., None], (0, 0), 13) / np.maximum(cv2.GaussianBlur(m3, (0, 0), 13), 1e-3)[..., None]
    uv = xy[q, :2].copy()
    if flow is not None:
        uv += 2 * fetch(flow, (uv + 0.5) / 2 - 0.5)
    e = ramp((fetch(np.minimum(safe, 60).astype("f4"), uv)[:, 0] - 5) / 20)
    C = fetch(a, uv).astype("f4")
    nk = B.nk[q]
    turn = min(abs(np.degrees(B.tor[i][2])) / 25, 1)
    e = e * (1 - nk * (0.35 + 0.6 * turn))
    dark = C.mean(1) / np.maximum(B.lit[B.k][q].mean(1), 20)
    e = e * np.where(nk > 0.01, ramp((dark - 0.62) / 0.2), 1)  # neck: collar and shadow pixels are not skin
    if calm is not None:
        b1, b2 = cv2.GaussianBlur(a, (0, 0), 1.0), cv2.GaussianBlur(a, (0, 0), 5.0)
        # sharpening worms of the generated photos live in this band
        C -= (calm[q] * 0.62)[:, None] * (fetch(b1, uv) - fetch(b2, uv)).astype("f4")
    return q, fetch(low, uv).astype("f4"), C, n[q], np.clip(cos[q], 0, 1), e.astype("f4")


def fuse(B, flows=None, log=print):
    n = len(B.k)
    L = np.load(WK / "lids.npz")
    P = B.at(B.p, B.k)
    face = np.flatnonzero((P[:, 0] > 0.15) & (P[:, 2] > 0.4))
    eye = np.zeros(n, "f4")
    eye[face] = near(P[face], np.vstack([L[a] for a in ("up0", "lo0", "up1", "lo1", "c0", "c1") if L[a].ndim > 1]), 6, 11)
    c = np.load(WK / "canonical.npy")
    lips = np.zeros(n, "f4")
    lips[face] = near(P[face], np.vstack([curve(c, LIPO), curve(c, LIPI)]), 4, 14)
    one = np.maximum(eye, lips)
    brow = np.zeros(n, "f4")
    brow[face] = near(P[face], curve(c, BROW), 5, 10)
    calm = (
        ramp((P[:, 0] - 0.12) / 0.06)
        * ramp((P[:, 2] - 0.50) / 0.03)
        * (1 - np.maximum(brow, np.maximum(eye, lips)))
        * (1 - ramp((P[:, 2] - 0.835) / 0.02))
    )
    obs = pmap(lambda i: observe(B, i, None if flows is None else flows[i], calm.astype("f4")), range(NV), 3)
    st = []
    for i, (q, lo, hi, nn, cs, e) in enumerate(obs):
        only = 1.0 if i == PV else 1 - 0.995 * one[q]
        a = cs**2 * e * (1.5 if LEAD[i] >= 4 else 1.0) * only
        h = cs**8 * e * LEAD[i] ** 2 * only
        st.append((q, a.astype("f4"), h.astype("f4")))
    rng = np.random.default_rng(0)
    pick = rng.choice(n, min(n, 350000), False)
    back = np.full(n, -1)
    back[pick] = np.arange(len(pick))
    S = []
    for (q, lo, hi, nn, cs, e), (_, a, h) in zip(obs, st):
        j = back[q]
        m = (j >= 0) & (a > 0.02)
        S.append((j[m], np.log(np.clip(lo[m], 6, 255)), a[m], sh(nn[m])))
    G = np.zeros((NV, 9, 3))
    for it in range(15):  # alternate: texel colour given lighting, lighting given colour (iteratively reweighted)
        nu, de = np.zeros((len(pick), 3)), np.zeros(len(pick))
        for i, (j, l, a, Y) in enumerate(S):
            for k in range(3):
                nu[:, k] += np.bincount(j, (l[:, k] - Y @ G[i, :, k]) * a, len(pick))
            de += np.bincount(j, a, len(pick))
        A = nu / np.maximum(de, 1e-6)[:, None]
        for i, (j, l, a, Y) in enumerate(S):
            r = l - A[j]
            w = a / (1 + (np.abs(r - Y @ G[i]).max(1) / 0.08) ** 2) * (de[j] > a * 1.05)
            G[i] = np.linalg.solve((Y * w[:, None]).T @ Y + np.eye(9) * 0.004 * len(j), (Y * w[:, None]).T @ r)
        M_ = sum((Y * a[:, None]).T @ Y for j, l, a, Y in S)
        R_ = sum((Y * a[:, None]).T @ (Y @ G[i]) for i, (j, l, a, Y) in enumerate(S))
        G -= np.linalg.solve(M_ + np.eye(9) * 1e-3 * M_[0, 0], R_)  # what all photos share stays in the texture
    log(
        "photo gains relative to the common texture, % (B,G,R):",
        {NAMES[i]: (np.exp(G[i, 0]) * 100 - 100).round(1).tolist() for i in range(NV)},
        flush=True,
    )
    low, high, wl, wh, wl2 = np.zeros((n, 3), "f4"), np.zeros((n, 3), "f4"), np.zeros(n, "f4"), np.zeros(n, "f4"), np.zeros(n, "f4")
    for i, ((q, lo, hi, nn, cs, e), (_, a, h)) in enumerate(zip(obs, st)):
        a2 = a * LEAD[i]
        low[q] += lo * np.exp(-(sh(nn) @ G[i]) * STR).astype("f4") * a2[:, None]
        wl[q] += a
        wl2[q] += a2
        high[q] += (hi - lo) * h[:, None]
        wh[q] += h
    return (
        low / np.maximum(wl2, 1e-6)[:, None] + high / np.maximum(wh, 1e-9)[:, None] * (wh > 1e-7)[:, None],
        ramp((wl - 0.02) / 0.15),
        G,
    )


class Smooth:
    """Least-squares smoothing and harmonic extension of a texel field over the surface (solved on a light copy of the mesh)."""

    def __init__(s, B):
        z = np.load(WK / "light.npz")
        s.p, s.f = z["p"].astype("f8"), z["f"]
        C, s.m = cotan(s.p, s.f)
        O = abs(C - sparse.diags(C.diagonal()))
        s.L = sparse.diags(np.asarray(O.sum(1)).ravel()) - O
        s.B = B
        k = cKDTree(s.p).query(B.p, k=4, workers=-1)
        w = 1 / (k[0] + 1e-5) ** 2
        w /= w.sum(1, keepdims=True)
        s.M = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(len(B.p)), 4), k[1].ravel())), (len(B.p), len(s.p)))
        s.near = k[1][:, 0]
        s.tv = s.near[B.f[B.t][np.arange(len(B.t)), B.b.argmax(1)]]

    def __call__(s, x, w, mm):
        """x per texel, w weight; mm = blending length. Weightless areas receive the harmonic extension."""
        n = len(s.p)
        d = np.bincount(s.tv, w, n)
        num = np.column_stack([np.bincount(s.tv, x[:, k] * w, n) for k in range(x.shape[1])])
        c = np.bincount(s.tv, minlength=n) + 1e-9
        W_ = s.m * np.clip(d / c, 0, 1)
        lu = factor((sparse.diags(W_ + 1e-9 * s.m) + (mm / MM) ** 2 * s.L).tocsr())
        y = np.column_stack([lu.solve(W_ * num[:, k] / np.maximum(d, 1e-9)) for k in range(x.shape[1])])
        return s.B.at(s.M @ y)


def measure(B, tex, log=print):
    def one(i):
        ids, bc, _ = B.view(i)
        im = tex_image(ids, bc, B.uv, tex, 0)
        m = ids >= 0
        head = m & subject_mask(i) & ((B.sk[B.f[np.maximum(ids, 0)]] * bc).sum(2) > 0.9)
        d = np.abs(im - ref(i).astype("f4"))
        return im, m, float(d[head].mean()), float(np.sqrt((d[head] ** 2).mean()))

    r = pmap(one, range(NV), 4)
    log(
        "head MAE per photo",
        {NAMES[i]: round(v[2], 1) for i, v in enumerate(r)},
        "mean",
        round(np.mean([v[2] for v in r]), 2),
        flush=True,
    )
    return r


def flows(B, tex):
    R = measure(B, tex, lambda *a, **k: None)

    def one(i):
        im, m = R[i][:2]
        a, b = norm_gray(im, m, 16), norm_gray(ref(i), subject_mask(i), 16)
        F, K = dis_pair(a, b)
        yy, xx = np.mgrid[0:H, 0:W].astype("f4")
        back = cv2.remap(K, xx + F[..., 0], yy + F[..., 1], cv2.INTER_LINEAR)
        ok = (np.linalg.norm(F + back, axis=2) < 1.2) & (np.linalg.norm(F, axis=2) < 9) & m
        w = ok.astype("f4") * (0.02 + np.sqrt(np.maximum(cv2.cornerMinEigenVal(a, 11), 0)))
        g = cv2.GaussianBlur(w, (0, 0), 6) + 2e-3
        return np.dstack([cv2.GaussianBlur(F[..., k] * w, (0, 0), 6) / g for k in (0, 1)]).astype("f4")

    return pmap(one, range(NV), 4)


if __name__ == "__main__":
    t = time.time()
    B = Bake()
    S = Smooth(B)
    el = lambda: f"{time.time()-t:.0f}s"
    read = lambda f: cv2.imread(str(f)).reshape(-1, 3)[B.j].astype("f4")
    lit, de = read(LIT), read(DELIT)
    B.lit = lit
    B.nk = B.at(B.s[:, None], B.k)[:, 0]
    print("start", el(), flush=True)
    measure(B, cv2.imread(str(LIT)))

    def complete(T, seen):
        full = lit.copy()
        w = np.zeros(len(B.j))
        w[B.k] = seen * (B.skin[B.k] > 0.9)
        X = lit.copy()
        X[B.k] = T
        r = S(np.log(np.clip(X, 4, 255) / np.clip(lit, 4, 255)), w, 5.0)
        fill = np.clip(lit * np.exp(np.clip(r, -0.6, 0.6)), 0, 255)
        a = np.zeros(len(B.j), "f4")
        a[B.k] = seen * ramp((B.skin[B.k] - 0.5) / 0.5)
        return X * a[:, None] + (fill * B.skin[:, None] + lit * (1 - B.skin[:, None])) * (1 - a[:, None])

    T, seen, G = fuse(B)
    X = complete(T, seen)
    im = B.image(X)
    print("first fusion", el())
    measure(B, im)
    T, seen, G = fuse(B, flows(B, im))
    X = complete(T, seen)
    im = B.image(X)
    print("after flow refinement", el())
    measure(B, im)
    cv2.imwrite(str(D / "maps/BaseColor_Lit_4K.png"), np.clip(np.rint(im), 0, 255).astype("u1"))
    np.savez(WK / "gains.npz", G=G)
    # lighting removal: the generator's lit->delit ratio, smoothed over the surface, applied to the photo colour; mean skin colour stays that of the photos
    P = B.at(B.p)
    c = np.load(WK / "canonical.npy")
    L = np.load(WK / "lids.npz")
    LID = np.vstack([L[a] for a in ("up0", "lo0", "up1", "lo1")])
    f = np.flatnonzero((P[:, 0] > 0.12) & (P[:, 2] > 0.4) & (P[:, 2] < 0.8))
    hole = np.zeros(len(P), "f4")
    hole[f] = np.maximum(near(P[f], LID, 5, 9), near(P[f], np.vstack([curve(c, NOST), curve(c, LIPI)]), 2.5, 5))
    rat = np.log(
        np.clip(cv2.GaussianBlur(cv2.imread(str(DELIT)), (0, 0), 4).reshape(-1, 3)[B.j].astype("f4"), 10, 255)
        / np.clip(cv2.GaussianBlur(cv2.imread(str(LIT)), (0, 0), 4).reshape(-1, 3)[B.j].astype("f4"), 10, 255)
    )
    w = (B.skin > 0.95) * (1 - hole) * (P[:, 2] > 0.30) + 1e-4
    nz = B.at(B.s[:, None])[:, 0]
    r = S(np.clip(rat, -0.55, 0.55), w, 3.5)
    far = S(np.clip(rat, -0.55, 0.55), w, 12.0)
    r = r * (1 - nz[:, None]) + far * nz[:, None]
    face = (B.skin > 0.95) & (P[:, 2] > 0.42)
    r -= np.median(r[face], 0)
    lum = r.mean(1, keepdims=True)
    r = lum + 0.6 * (r - lum)
    r = np.clip(r, -0.42, 0.42) * (1 - 0.45 * hole[:, None])
    A = X * np.exp(r) * B.skin[:, None] + de * (1 - B.skin[:, None])
    ia = B.image(np.clip(A, 0, 255))
    cv2.imwrite(str(D / "maps/BaseColor_Delit_4K.png"), np.clip(np.rint(ia), 0, 255).astype("u1"))
    print("done", el())

    def look(tex, y, zoom, at):
        r = rot(y, 0, 0)
        q = (B.p - np.array(at)) @ r.T + [0, 0, 40.0]
        sc = zoom * 900 / 1.05 * 40
        x = np.column_stack([q[:, 0] / q[:, 2] * sc + 380, q[:, 1] / q[:, 2] * sc + 450, q[:, 2]])
        ids, bc, _ = raster(x, B.f, size=(760, 900))
        return tex_image(ids, bc, B.uv, tex, 60)

    sheet(
        [
            look(tx, *v)
            for tx in (im, ia)
            for v in (
                (0, 1.45, (0, 0, 0.68)),
                (0, 4.2, (0, 0.012, 0.68)),
                (60, 1.45, (0, 0, 0.68)),
                (-60, 1.45, (0, 0, 0.68)),
                (0, 2.6, (0, 0.012, 0.42)),
            )
        ],
        WK / "tex.jpg",
        760,
        5,
    )
