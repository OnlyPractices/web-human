"""Do the strands match the pictures?  Two measures per view that need no render.

Angle: mean angle between visible strands and the texture of the picture, and the share within 20 degrees.
Outline: overlap, and the parts that are too much (red) or missing (blue) in work/hair_outline.jpg, as shares of the hair area.
Usage: hair_check [strands.npz ...]   several files are compared side by side
"""

import sys

from .hair_base import *

S = 1024
Z = np.load(WK / "hair_fit.npz")
hp_, hf_ = light_head()


def flow(n):
    """Texture direction of a picture and how much it can be trusted."""
    im = pic(n, S).astype("f4")
    al = im[..., 3] / 255
    lg = cv2.GaussianBlur(np.log(cv2.cvtColor(im[..., :3] / 255, cv2.COLOR_BGR2GRAY) + 0.03), (0, 0), 1.0)
    gx, gy = cv2.Sobel(lg, cv2.CV_32F, 1, 0), cv2.Sobel(lg, cv2.CV_32F, 0, 1)
    xx, yy, xy = [cv2.GaussianBlur(q, (0, 0), 4) for q in (gx * gx, gy * gy, gx * gy)]
    trust = np.sqrt((xx - yy) ** 2 + 4 * xy**2) / (xx + yy + 1e-5)
    return 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2, trust * (cv2.erode((al > 0.8).astype("u1"), np.ones((15, 15))) > 0)


def score(n, P):
    K = P.shape[1]
    x = proj(P.reshape(-1, 3), Z["cam_" + n], S).reshape(-1, K, 3)
    dh = raster(proj(hp_, Z["cam_" + n], S), hf_, size=(S, S))[2]
    # angle, on the top layer only
    d, q = x[:, 2:, :2] - x[:, :-2, :2], x[:, 1:-1]
    ij = np.rint(q[..., :2]).astype(int)
    ok = (ij >= 0).all(-1) & (ij < S).all(-1)
    d, q, ij = d[ok], q[ok], ij[ok]
    top, c4 = np.full((S // 4, S // 4), 1e9), ij // 4
    np.minimum.at(top, (c4[:, 1], c4[:, 0]), q[:, 2])
    v = (q[:, 2] < top[c4[:, 1], c4[:, 0]] + 0.006) & (q[:, 2] < dh[ij[:, 1], ij[:, 0]] + 0.002)
    d, ij = d[v], ij[v]
    an, trust = flow(n)
    w = trust[ij[:, 1], ij[:, 0]] * np.linalg.norm(d, axis=1)
    e = np.abs((np.arctan2(d[:, 1], d[:, 0]) - an[ij[:, 1], ij[:, 0]] + np.pi / 2) % np.pi - np.pi / 2)
    angle, near = np.degrees((e * w).sum() / w.sum()), (w * (e < np.radians(20))).sum() / w.sum()
    # outline: half covered counts as hair, like 50 % alpha in a render
    u = np.linspace(0, 1, 6)[None, None, :, None]
    y = (x[:, :-1, None] * (1 - u) + x[:, 1:, None] * u).reshape(-1, 3)
    ij = np.rint(y[:, :2]).astype(int)
    ok = (ij >= 0).all(1) & (ij < S).all(1)
    y, ij = y[ok], ij[ok]
    ok = y[:, 2] < dh[ij[:, 1], ij[:, 0]] + 0.0015
    c = np.zeros((S, S), "f4")
    c[ij[ok, 1], ij[ok, 0]] = 1
    cov, a = cv2.GaussianBlur(c, (0, 0), 1.6) > 0.5, pic(n, S)
    m = a[..., 3] > 127
    im = (a[..., :3] * (a[..., 3:] / 255.0) * 0.6 + 50 * (1 - a[..., 3:] / 255.0)).astype("u1")
    im[cov & ~m], im[m & ~cov] = (60, 60, 230), (230, 140, 40)
    return angle, near, (cov & m).sum() / (cov | m).sum(), (cov & ~m).sum() / m.sum(), (m & ~cov).sum() / m.sum(), im


if __name__ == "__main__":
    for f in sys.argv[1:] or [WK / "hair_strands.npz"]:
        P = np.load(f)["P"].astype("f8")
        t = np.diff(P, axis=1)
        t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9)
        bend = np.degrees(np.arccos(np.clip((t[:, 1:] * t[:, :-1]).sum(-1), -1, 1))).sum(1)
        R = pmap(lambda n: score(n, P), VN, 4)
        print(f"{f if len(sys.argv) > 1 else Path(f).name}: angle error, share within 20 deg | outline overlap, too much, missing")
        for n, r in zip(VN, R):
            print(f"  {n:8}{r[0]:5.1f} {r[1]:.2f} | {r[2]:.3f} {r[3]:.3f} {r[4]:.3f}")
        r = np.mean([r[:5] for r in R], 0)
        print(f"  mean    {r[0]:5.1f} {r[1]:.2f} | {r[2]:.3f} {r[3]:.3f} {r[4]:.3f}   median bend {np.median(bend):.0f} deg")
    sheet([label(r[5], f"{n} {r[2]:.2f}") for n, r in zip(VN, R)], WK / "hair_outline.jpg", 512, 4)
