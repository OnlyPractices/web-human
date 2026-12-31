"""Fast painter: strands as thin lines through the solved cameras, next to the pictures; reports outline overlap."""

from .hair_base import *

Z = np.load(WK / "hair_fit.npz")
s = np.load(WK / "hair_strands.npz")
P = s["P"].astype("f8")
col = s["col"]
K = P.shape[1]
u = np.linspace(0, 1, K)
shade_ = (0.55 + 0.45 * np.clip(s["h"] / 12, 0, 1))[..., None]
C = np.clip(col * shade_, 0, 255)
N_ = 1024
hp_, hf_ = light_head()
T_ = s["P"][:, -1] - s["P"][:, 0]


def one(n):
    c = Z["cam_" + n]
    x = proj(P.reshape(-1, 3), c, N_)
    dh = raster(proj(hp_, c, N_), hf_, size=(N_, N_))[2]
    i, j = np.rint(x[:, 0]).astype(int).clip(0, N_ - 1), np.rint(x[:, 1]).astype(int).clip(0, N_ - 1)
    vis = (x[:, 2] < dh[j, i] + 0.0015).reshape(-1, K)
    X = x.reshape(-1, K, 3)
    im = np.full((N_, N_, 3), 50, "u1")
    im[dh < 1e8] = (95, 105, 120)
    cov = np.zeros((N_, N_), "u1")
    o = np.argsort(-X[..., 2].mean(1))
    q = np.rint(X[..., :2] * 8).astype("i4")
    for k in o:
        v = vis[k]
        if not v.any():
            continue
        a, b = (0, K) if v.all() else (v.argmax(), K - v[::-1].argmax())
        m = (a + b) // 2
        for y0, y1 in ((a, m + 1), (m, b)):
            if y1 - y0 > 1:
                cl = C[k, (y0 + y1) // 2]
                cv2.polylines(im, [q[k, y0:y1]], False, (float(cl[0]), float(cl[1]), float(cl[2])), 1, cv2.LINE_AA, 3)
                cv2.polylines(cov, [q[k, y0:y1]], False, 1, 1, 8, 3)
    a = pic(n, N_)
    m = a[..., 3] > 127
    cv_ = cv2.morphologyEx(cov, cv2.MORPH_CLOSE, np.ones((5, 5), "u1")) > 0
    iou = (cv_ & m).sum() / (cv_ | m).sum()
    r = (a[..., :3] * (a[..., 3:] / 255.0) + 50 * (1 - a[..., 3:] / 255.0)).astype("u1")
    return n, iou, np.vstack([label(r, n), label(im, f"IoU {iou:.3f}")])


R = pmap(one, VN, 4)
print({n: round(float(i), 3) for n, i, _ in R}, "mean", round(float(np.mean([i for _, i, _ in R])), 3))
w = 520
cv2.imwrite(str(WK / "hair_paint.jpg"), np.hstack([cv2.resize(i, (w, 2 * w), interpolation=cv2.INTER_AREA) for _, _, i in R]))
