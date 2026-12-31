"""Joint robust least squares over all hair pictures: cameras, envelope height over the scalp (B-spline on directions) and the hair border on the skin.
Residuals: outer silhouette, border on the head, crown whorl (weak). The picture cut from the photograph is tied to the photo camera; the border at the ears is tied to the ears of the head.
"""

from .hair_base import *
from .hair_shell import KA, KT, NT_, basisH, basisT
from scipy.optimize import least_squares

E0 = np.load(WK / "hair_start.npz")
Rs = E0["Rs"]
C_ = dict(np.load(WK / "hair_cams0.npz"))
VU = list(VN)
N_ = 512
# the picture cut from the photograph gets its camera from the photo camera
cam, foc = cam0()
M = np.load(WK / "hair_to_photo.npy")
Mi = np.linalg.inv(np.vstack([M, [0, 0, 1]]))
X = np.random.default_rng(0).uniform([-0.25, -0.24, 0.55], [0.32, 0.24, 1.05], (400, 3))
u = project(X, cam, foc, 2)[:, :2]
u = u @ Mi[:2, :2].T + Mi[:2, 2]
r = least_squares(
    lambda c: (proj(X, c)[:, :2] - u).ravel(), np.r_[cam[:3], 0.5, 0.5, np.log(1.6)], x_scale=[10, 10, 10, 0.1, 0.1, 0.1]
)
C_[PHV] = r.x
print("camera of", PHV, "from the photo: rms px at 2048", np.sqrt((r.fun**2).mean()).round(2), r.x.round(3))
# crown whorl marked by eye, pixels in the 2048 px picture (optional)
WH = {k: tuple(v) for k, v in (HAIR.get("whorl") or {}).items() if k in VU}
A_, T_ = np.meshgrid(np.arange(-180, 180, 5.0), np.arange(2, 146, 4.0))
BH = basisH(A_.ravel(), T_.ravel())
on0 = E0["on"]
h0 = np.array(look(E0["H"], A_.ravel(), T_.ravel()))
w0 = (np.array(look(on0 * 1.0, A_.ravel(), T_.ravel())) > 0.9) * 1.0
Dh = []
for j in range(KT):
    for i in range(KA):
        r_ = np.zeros(KT * KA)
        r_[j * KA + i] = -2
        r_[j * KA + (i + 1) % KA] += 1
        r_[j * KA + (i - 1) % KA] += 1
        Dh.append(r_)
        if 0 < j < KT - 1:
            r_ = np.zeros(KT * KA)
            r_[j * KA + i] = -2
            r_[(j + 1) * KA + i] = 1
            r_[(j - 1) * KA + i] = 1
            Dh.append(r_)
Dh = np.array(Dh)
h = np.linalg.lstsq(np.vstack([BH * w0[:, None], 0.25 * Dh]), np.r_[h0 * w0, np.zeros(len(Dh))], rcond=None)[0]
ear_ = np.nan_to_num(surf(*light_head(), -1)) - Rs > 0.009
ear_[:194] = 0
ear_[290:] = 0
ear_[:, (np.abs(AZ_) < 64) | (np.abs(AZ_) > 118)] = 0
ear_ = cv2.morphologyEx(ear_.astype("u1"), cv2.MORPH_OPEN, np.ones((5, 5), "u1")) > 0
etop = np.where(ear_.any(0), ear_.argmax(0) / 2, np.nan)
print(
    "ear top (deg from crown): right",
    np.nanmin(etop[AZ_ < 0]),
    "left",
    np.nanmin(etop[AZ_ > 0]),
    "azimuths",
    AZ_[ear_.any(0)][[0, -1]],
)
bT = np.array([np.flatnonzero(on0[:, i]).max() / 2 for i in range(NA)])
bT = np.where(np.abs(AZ_) > 108, np.maximum(bT, 140), bT)
BT = basisT(AZ_)
D2 = -2 * np.eye(NT_) + np.roll(np.eye(NT_), 1, 1) + np.roll(np.eye(NT_), -1, 1)
tb = np.linalg.lstsq(np.vstack([BT, 0.3 * D2]), np.r_[bT, np.zeros(NT_)], rcond=None)[0]
wh = np.array([170.0, 32.0])
obs = {}
for n in VU:
    m = cv2.morphologyEx(hmask(n, N_).astype("u1"), cv2.MORPH_OPEN, np.ones((7, 7), "u1"))
    q = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float)
    q = gaussian_filter(q, (2, 0), mode="wrap")
    t = np.roll(q, -1, 0) - np.roll(q, 1, 0)
    nn = np.column_stack([t[:, 1], -t[:, 0]])
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6)
    obs[n] = (q, nn, m > 0)
hp_, hf_ = light_head()
C0s = {n: C_[n].copy() for n in VU}
idx = {n: i for i, n in enumerate(VU)}
nh, nt = KT * KA, NT_
nU = 6 * len(VU) + nh + nt + 2


def surfH(h):
    R = (basisH(A2.ravel(), T2.ravel()) @ h).reshape(A2.shape)
    return R


A2, T2 = np.meshgrid(np.arange(-180, 180, 3.0), np.arange(1, 147, 2.0))
B2 = basisH(A2.ravel(), T2.ravel())


def mesh(h, tb):
    H_ = np.maximum((B2 @ h).reshape(A2.shape), 0.003)
    b = basisT(A2[0]) @ tb
    fade = ramp((b[None] - T2) / 7)
    H_ = H_ * fade + 0.002
    P = cart(A2.ravel(), T2.ravel(), look(Rs, A2.ravel(), T2.ravel()) + H_.ravel())
    nr, nk = A2.shape
    i = np.arange(nr * nk).reshape(nr, nk)
    a, b_ = i[:-1], i[1:]
    f = np.concatenate(
        [
            np.stack([a, b_, np.roll(b_, -1, 1)], -1).reshape(-1, 3),
            np.stack([a, np.roll(b_, -1, 1), np.roll(a, -1, 1)], -1).reshape(-1, 3),
        ]
    )
    keep = (T2 <= b[None] + 1).ravel()
    f = f[keep[f].all(1)]
    f = np.vstack([f, np.stack([np.roll(i[0], -1), i[0], np.full(nk, len(P))], -1)])
    return np.vstack([P, cart(np.array([0.0]), np.array([0.0]), np.array([look(Rs, 0.0, 1.0) + H_[0].mean()]))]), f, fade.ravel()


def J_cam(P, c):
    x0 = proj(P, c, N_)[:, :2]
    e = np.array([0.05, 0.05, 0.05, 1e-4, 1e-4, 1e-4])
    return x0, np.stack([(proj(P, c + np.eye(6)[k] * e[k], N_)[:, :2] - x0) / e[k] for k in range(6)], -1)


def J_p(P, d, c):
    return (proj(P + d * 1e-4, c, N_)[:, :2] - proj(P, c, N_)[:, :2]) / 1e-4


stats = {}
for it in range(16):
    P, f, fade = mesh(h, tb)
    rows, rhs = [], []
    gate = max(12, 70 - 5 * it)
    fd = np.r_[fade, 1.0]
    for n in VU:
        c = C_[n]
        q, nn, m = obs[n]
        x = proj(P, c, N_)
        ids, bc, dg = raster(x, f, size=(N_, N_))
        dh = raster(proj(hp_, c, N_), hf_, size=(N_, N_))[2]
        vis = (dg < dh + 0.004) & (dg < 1e8)
        hm = dh < 1e8
        hd = cv2.dilate(hm.astype("u1"), np.ones((3, 3))) > 0
        ij = np.rint(q - 0).astype(int).clip(0, N_ - 1)
        out = np.rint(q + 3 * nn).astype(int).clip(0, N_ - 1)
        s = np.where(m[out[:, 1], out[:, 0]], -1, 1)
        nn_o = nn * s[:, None]
        out = np.rint(q + 4 * nn_o).astype(int).clip(0, N_ - 1)
        inner_o = hd[out[:, 1], out[:, 0]]
        res = [[], []]
        # outer silhouette of the envelope
        cc = cv2.findContours(
            ((dg < 1e8) | hm).astype("u1") * 0 + (vis | (dg < 1e8) * (~hm)).astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )[0]
        k = max(cc, key=cv2.contourArea)[:, 0]
        k = k[::4]
        on_env = ids[k[:, 1], k[:, 0]] >= 0
        k = k[on_env]
        fi = f[ids[k[:, 1], k[:, 0]]]
        w = bc[k[:, 1], k[:, 0]]
        Q = (P[fi] * w[..., None]).sum(1)
        a, t, r = polar(Q)
        near_head = cv2.dilate(hm.astype("u1"), np.ones((3, 3)))[k[:, 1], k[:, 0]] > 0
        bnd = basisT(a) @ tb
        rim = (~near_head) | (t < bnd - 10)
        Q, a, t, r = Q[rim], a[rim], t[rim], r[rim]
        so = ~inner_o
        if so.sum() > 10 and len(Q):
            d, j = cKDTree(q[so]).query(proj(Q, c, N_)[:, :2])
            g = d < gate
            Q, a, t, j = Q[g], a[g], t[g], j[g]
            no = nn[so][j]
            x0, Jc = J_cam(Q, c)
            e = ((q[so][j] - x0) * no).sum(1)
            di = (Q - C0) / np.linalg.norm(Q - C0, axis=1, keepdims=True)
            Jh = (J_p(Q, di, c) * no).sum(1)
            wt = 1 / np.sqrt(1 + (e / 4) ** 2) * np.sqrt(150 / max(len(Q), 40))
            A = np.zeros((len(Q), nU))
            A[:, 6 * idx[n] : 6 * idx[n] + 6] = (Jc * no[..., None]).sum(1)
            A[:, 6 * len(VU) : 6 * len(VU) + nh] = basisH(a, t) * Jh[:, None]
            rows.append(A * wt[:, None])
            rhs.append(e * wt)
            res[0] = np.abs(e)
        # hair border on the skin
        az = np.arange(-180, 180, 1.5)
        tt = basisT(az) @ tb
        Q = cart(az, tt, look(Rs, az, tt) + 0.0025)
        x0 = proj(Q, c, N_)
        ii = np.rint(x0[:, :2]).astype(int)
        ok = (ii >= 0).all(1) & (ii < N_).all(1)
        ok[ok] = x0[ok, 2] < dh[ii[ok, 1], ii[ok, 0]] + 0.012
        nrm_ = (Q - C0) / np.linalg.norm(Q - C0, axis=1, keepdims=True)
        ok &= (nrm_ * (eye_of(c) - Q)).sum(1) / DIST > 0.10
        Q, az, tt = Q[ok], az[ok], tt[ok]
        if inner_o.sum() > 10 and len(Q):
            d, j = cKDTree(q[inner_o]).query(proj(Q, c, N_)[:, :2])
            g = d < gate
            Q, az, tt, j = Q[g], az[g], tt[g], j[g]
            no = nn[inner_o][j]
            x0, Jc = J_cam(Q, c)
            e = ((q[inner_o][j] - x0) * no).sum(1)
            Q2 = cart(az, tt + 0.2, look(Rs, az, tt + 0.2) + 0.0025)
            Jt = (((proj(Q2, c, N_) - proj(Q, c, N_))[:, :2] / 0.2) * no).sum(1)
            wt = 1 / np.sqrt(1 + (e / 4) ** 2) * np.sqrt(120 / max(len(Q), 40))
            A = np.zeros((len(Q), nU))
            A[:, 6 * idx[n] : 6 * idx[n] + 6] = (Jc * no[..., None]).sum(1)
            A[:, 6 * len(VU) + nh : 6 * len(VU) + nh + nt] = basisT(az) * Jt[:, None]
            rows.append(A * wt[:, None])
            rhs.append(e * wt)
            res[1] = np.abs(e)
        if n in WH:
            Q = cart(wh[:1], wh[1:], look(Rs, wh[:1], wh[1:]) + 0.004)
            x0, Jc = J_cam(Q, c)
            e = np.array(WH[n]) / 2048 * N_ - x0[0]
            Jw = np.stack(
                [
                    (
                        proj(
                            cart(
                                wh[:1] + (k == 0) * 0.2,
                                wh[1:] + (k == 1) * 0.2,
                                look(Rs, wh[:1] + (k == 0) * 0.2, wh[1:] + (k == 1) * 0.2) + 0.004,
                            ),
                            c,
                            N_,
                        )[0, :2]
                        - x0[0]
                    )
                    / 0.2
                    for k in range(2)
                ],
                -1,
            )
            A = np.zeros((2, nU))
            A[:, 6 * idx[n] : 6 * idx[n] + 6] = Jc[0]
            A[:, -2:] = Jw
            wt = 0.35 / np.sqrt(1 + (np.linalg.norm(e) / 12) ** 2)
            rows.append(A * wt)
            rhs.append(e * wt)
        stats[n] = [round(float(np.median(v)), 2) if len(v) else None for v in res]
    # priors
    I = np.eye(nU)
    s6 = 6 * len(VU)
    for n in VU:
        k = 6 * idx[n]
        pr = np.array([50, 50, 50, 2e4, 2e4, 2e4]) if n == PHV else np.array([0.10, 0.35, 2.5, 0.1, 0.1, 0.1])
        tgt_ = C0s[n].copy()
        tgt_[1] = tgt_[1] if n == PHV else 3.0
        tgt_[2] = tgt_[2] if n == PHV else 0.0
        rows.append(I[k : k + 6] * pr[:, None])
        rhs.append((tgt_ - C_[n]) * pr)
    rows.append(np.pad(Dh * 900, ((0, 0), (s6, nt + 2))))
    rhs.append(-Dh @ h * 900)
    rows.append(np.pad(np.eye(nh) * 12, ((0, 0), (s6, nt + 2))))
    rhs.append(-(h - 0.045) * 12)
    rows.append(np.pad(D2 * 1.2, ((0, 0), (s6 + nh, 2))))
    rhs.append(-D2 @ tb * 1.2)
    ea = np.r_[np.arange(-96, -79, 3.0), np.arange(80, 97, 3.0)]
    et = np.r_[np.full(6, np.nanmin(etop[AZ_ < 0])), np.full(6, np.nanmin(etop[AZ_ > 0]))] + 0.5
    B_ = basisT(ea)
    rows.append(np.pad(B_ * 3, ((0, 0), (s6 + nh, 2))))
    rhs.append((et - B_ @ tb) * 3)
    rows.append(I[-2:] * 0.3)
    rhs.append((np.array([180.0, 30.0]) - wh) * 0.3)
    A, b = np.vstack(rows), np.concatenate(rhs)
    sc = np.sqrt((A**2).sum(0) + 1e-9)
    x = np.linalg.lstsq(A / sc, b, rcond=None)[0] / sc
    for n in VU:
        C_[n] = C_[n] + np.clip(x[6 * idx[n] : 6 * idx[n] + 6], [-6, -5, -3, -0.06, -0.06, -0.1], [6, 5, 3, 0.06, 0.06, 0.1])
    h = h + x[s6 : s6 + nh]
    tb = tb + np.clip(x[s6 + nh : s6 + nh + nt], -8, 8)
    wh = wh + np.clip(x[-2:], -10, 10)
print("median residual px at 512 (silhouette, border):", stats)
print("whorl at azimuth/polar", wh.round(1))
[print(n, "yaw/pitch/roll", C_[n][:3].round(1), "scale", np.exp(C_[n][5]).round(3)) for n in VU]
P, f, _ = mesh(h, tb)
np.savez(WK / "hair_fit.npz", h=h, tb=tb, wh=wh, **{"cam_" + n: C_[n] for n in VU})
ims = []
I_ = []
for n in VU:
    c = C_[n]
    a = pic(n, 512)
    v = render_mask(P, f, c, 512)[0]
    m = a[..., 3] > 127
    I_.append((v & m).sum() / (v | m).sum())
    im = (a[..., :3] * (a[..., 3:] / 255.0) + 50 * (1 - a[..., 3:] / 255.0)).astype("u1")
    o = raster(proj(hp_, c, 512), hf_, size=(512, 512))[2] < 1e8
    [
        cv2.drawContours(im, cv2.findContours(x.astype("u1"), 0, 1)[0], -1, col, 1)
        for x, col in ((o, (255, 160, 60)), (v, (0, 255, 0)))
    ]
    ims.append(label(im, f"{n} yaw {c[0]:.0f} pitch {c[1]:.0f} IoU {I_[-1]:.3f}", 0.6))
print("IoU", dict(zip(VU, np.round(I_, 3).tolist())), "mean", np.mean(I_).round(3))
sheet(ims, WK / "hair_fit.jpg", 512, 4)
