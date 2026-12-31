"""Per-direction maps on the solved envelope: strand direction (least squares over the planes each picture allows), colour (view gains solved jointly), hair coverage and skin share."""

from .hair_base import *
from . import hair_shell as fe

Z = np.load(WK / "hair_fit.npz")
Rs = np.load(WK / "hair_start.npz")["Rs"]
H, T = fe.maps(Z)
VU = list(VN)
S_ = 1024
A, TH = np.meshgrid(AZ_, TH_)
a, t = A.ravel(), TH.ravel()
fade = ramp(within(T) / 4.5)
Re = Rs + H * fade + 0.002
P = cart(a, t, Re.ravel())
du = cart(a + 1, t, look(Re, a + 1, t)) - cart(a - 1, t, look(Re, a - 1, t))
dv = cart(a, np.minimum(t + 1, 179.0), look(Re, a, t + 1)) - cart(a, np.maximum(t - 1, 0.1), look(Re, a, t - 1))
n = np.cross(dv, du)
n /= np.linalg.norm(n, axis=1, keepdims=True)
n *= np.sign((n * (P - C0)).sum(1, keepdims=True))
ev = dv - (dv * n).sum(1, keepdims=True) * n
ev /= np.linalg.norm(ev, axis=1, keepdims=True)
eu = np.cross(ev, n)
eu *= np.sign((eu * du).sum(1, keepdims=True))  # eu: growing azimuth, ev: away from the crown
Pm, f, _ = fe.mesh(Z)
hp_, hf_ = light_head()
M = len(P)


def view(nm):
    c = Z["cam_" + nm]
    im = pic(nm, S_).astype("f4")
    al = im[..., 3] / 255
    rgb = im[..., :3]
    g = cv2.cvtColor(rgb / 255, cv2.COLOR_BGR2GRAY)
    g = np.where(
        al > 0.5,
        g,
        cv2.GaussianBlur(g * (al > 0.5), (0, 0), 6) / np.maximum(cv2.GaussianBlur((al > 0.5).astype("f4"), (0, 0), 6), 1e-3),
    )
    lg = np.log(g + 0.03)
    gx, gy = cv2.Sobel(cv2.GaussianBlur(lg, (0, 0), 1.0), cv2.CV_32F, 1, 0), cv2.Sobel(
        cv2.GaussianBlur(lg, (0, 0), 1.0), cv2.CV_32F, 0, 1
    )
    b = lambda x: cv2.GaussianBlur(x, (0, 0), 3.2)
    xx, yy, xy = b(gx * gx), b(gy * gy), b(gx * gy)
    ang = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    coh = np.sqrt((xx - yy) ** 2 + 4 * xy**2) / (xx + yy + 1e-5)
    en = np.sqrt(xx + yy)
    conf = coh * np.clip(en / np.percentile(en[al > 0.9], 60), 0, 1.5)
    x = proj(P, c, S_)
    dh = raster(proj(hp_, c, S_), hf_, size=(S_, S_))[2]
    dg = raster(proj(Pm, c, S_), f, size=(S_, S_))[2]
    ij = np.rint(x[:, :2]).astype(int)
    ok = (ij >= 2).all(1) & (ij < S_ - 2).all(1)
    v = eye_of(c) - P
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    cos = (n * v).sum(1)
    ok &= cos > 0.12
    k = np.flatnonzero(ok)
    d = np.minimum(dh, dg)[ij[k, 1], ij[k, 0]]
    k = k[x[k, 2] < d + 0.012]
    uv = x[k, :2].astype("f4")
    get = lambda m: np.concatenate(
        [cv2.remap(m, q[None], None, cv2.INTER_LINEAR)[0].reshape(len(q), -1) for q in np.array_split(uv, len(uv) // 30000 + 1)]
    )
    safe = cv2.distanceTransform((al > 0.5).astype("u1"), cv2.DIST_L2, 5)
    e = ramp(get(np.minimum(safe, 30).astype("f4"))[:, 0] / 8)
    C2, S2 = get((np.cos(2 * ang) * conf).astype("f4"))[:, 0], get((np.sin(2 * ang) * conf).astype("f4"))[:, 0]
    an = 0.5 * np.arctan2(S2, C2)
    cf = np.hypot(C2, S2)
    R = rot(*c[:3])
    d3 = np.cos(an)[:, None] * R[0] + np.sin(an)[:, None] * R[1]
    m = np.cross(d3, v[k])
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    au, av = (m * eu[k]).sum(1), (m * ev[k]).sum(1)
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype("u1"), cv2.COLOR_BGR2HSV).astype("f4")
    skin = (
        (rgb[..., 2] > 135)
        & (rgb[..., 2] - rgb[..., 0] > 42)
        & (rgb[..., 1] > rgb[..., 0] + 6)
        & (cv2.blur(en, (9, 9)) < np.percentile(en[al > 0.9], 45))
    ).astype("f4")
    return dict(
        k=k,
        cos=cos[k].astype("f4"),
        e=e,
        au=au,
        av=av,
        cf=cf,
        col=get(rgb),
        al=get(al.astype("f4"))[:, 0],
        skin=get(cv2.GaussianBlur(skin, (0, 0), 4))[:, 0],
    )


def fillm(m, ok):
    o = np.where(ok, m, 0.0)
    hole = ~ok
    for sg in (3, 6, 12, 24, 48, 90):
        a_, w_ = smooth(np.where(ok, m, 0), ok, sg)
        q = hole & (w_ > 0.04)
        o[q] = a_[q]
        hole &= ~q
    return o


O = dict(zip(VU, pmap(view, VU, 4)))
# the photograph decides wherever it sees the hair well
PRI = {n: 4.0 if n == PHV else 1.3 if abs(HYAW[n]) >= 165 else 1.4 if abs(HYAW[n]) <= 60 else 1.0 for n in VU}
# view gains on log colour, brown hair of the neutral views is the reference
lum = np.zeros((M, len(VU), 3))
ww = np.zeros((M, len(VU)))
for i, nm in enumerate(VU):
    o = O[nm]
    b = o["al"] > 0.95
    k = o["k"][b]
    lum[k, i] = np.log(np.clip(o["col"][b], 6, 255))
    ww[k, i] = (o["cos"][b] ** 2 * o["e"][b]) * (o["skin"][b] < 0.2)
G = np.zeros((len(VU), 3))
for _ in range(20):
    m = ((lum - G) * ww[..., None]).sum(1) / np.maximum(ww.sum(1), 1e-9)[:, None]
    G = np.array(
        [
            np.average(
                (lum[:, i] - m)[(ww[:, i] > 0.02) & (ww.sum(1) > ww[:, i] * 1.05)],
                axis=0,
                weights=ww[:, i][(ww[:, i] > 0.02) & (ww.sum(1) > ww[:, i] * 1.05)],
            )
            for i in range(len(VU))
        ]
    )
    G -= G[[i for i, nm in enumerate(VU) if nm != PHV]].mean(0)
print("view gains (B,G,R):", {nm: np.exp(G[i]).round(2).tolist() for i, nm in enumerate(VU)})
lo, hi = np.zeros((M, 3)), np.zeros((M, 3))
wl, wh, cov, cw, sk = [np.zeros(M) for _ in range(5)]
Tn = np.zeros((M, 3))
Ts = np.zeros((M, 3))
for i, nm in enumerate(VU):
    o = O[nm]
    k = o["k"]
    c = o["col"] * np.exp(-G[i])
    w = o["cos"] ** 2 * o["e"] * (o["al"] > 0.6)
    s = o["cos"] ** 7 * o["e"] * PRI[nm] ** 2 * (o["al"] > 0.6)
    lo[k] += c * w[:, None]
    wl[k] += w
    hi[k] += c * s[:, None]
    wh[k] += s
    q = o["cos"] ** 1.5 * (PRI[nm] if nm == PHV else 1.0)
    cov[k] += o["al"] * q
    cw[k] += q
    sk[k] += o["skin"] * q
    z = np.stack([o["au"] ** 2, o["av"] ** 2, o["au"] * o["av"]], 1) * o["cf"][:, None]
    Tn[k] += z * s[:, None]
    Ts[k] += z * w[:, None]
cmap = np.where(wh[:, None] > 1e-6, hi / np.maximum(wh, 1e-9)[:, None], 0).reshape(NT, NA, 3)
ok = (wh > 1e-4).reshape(NT, NA)
cmap = np.stack([fillm(cmap[..., j], ok) for j in range(3)], -1)
cov = (cov / np.maximum(cw, 1e-6)).reshape(NT, NA)
sk = (sk / np.maximum(cw, 1e-6)).reshape(NT, NA)
nz = lambda z, w: (z / np.maximum(w, 1e-9)[:, None]).reshape(NT, NA, 3)
fine, wide = nz(Tn, wh), nz(Ts, wl)
sm = lambda z, s, w: np.stack([smooth(z[..., j], w, s)[0] for j in range(3)], -1)
has = (wl > 1e-5).reshape(NT, NA) * 1.0
F1 = sm(fine, 1.2, has) + 0.15 * sm(wide, 6, has)
F2 = sm(wide, 9, has) + 0.02 * sm(wide, 30, has)


def direction(F_):
    """Unit direction (azimuth part, polar part) that violates the planes least: smallest eigenvector of the 2x2 tensor."""
    a_, b_, c_ = F_[..., 0], F_[..., 1], F_[..., 2]
    th = 0.5 * np.arctan2(2 * c_, a_ - b_) + np.pi / 2
    return np.cos(th), np.sin(th)


w_a, w_t = Z["wh"]
ref = np.zeros((NT, NA, 2))
wp = cart(np.array([w_a]), np.array([w_t]), np.array([0.24]))[0] - C0
wp /= np.linalg.norm(wp)
dd = (P - C0) / np.linalg.norm(P - C0, axis=1, keepdims=True)
aw = dd - wp
fr = np.exp(-(((a - 5) / 45) ** 2)) * ramp((t - 25) / 20) * ramp((95 - t) / 20)
aw = (
    aw / np.maximum(np.linalg.norm(aw, axis=1, keepdims=True), 1e-6)
    + fr[:, None] * np.array([0.35, 0.9, -0.35])
    + ramp((t - 45) / 30)[:, None] * (1 - fr)[:, None] * np.array([0, 0, -1.2])
)
ref = np.stack([(aw * eu).sum(1), (aw * ev).sum(1)], -1).reshape(NT, NA, 2)
ref /= np.maximum(np.linalg.norm(ref, axis=-1, keepdims=True), 1e-6)


def signed(F_, base, it, s):
    x, y = direction(F_)
    v = np.stack([x, y], -1)
    g = base
    for _ in range(it):
        v = v * np.where((v * g).sum(-1, keepdims=True) < 0, -1, 1)
        g = np.stack([smooth(v[..., j], has, s)[0] for j in range(2)], -1) + 0.25 * base
    return v


V2_ = signed(F2, ref, 12, 6)
V1 = signed(F1, np.stack([smooth(V2_[..., j], has, 3)[0] for j in range(2)], -1), 4, 2.5)
seen = smooth(((wl > 2e-3).reshape(NT, NA)) * 1.0, np.ones((NT, NA)), 2)[0]
seen = ramp((seen - 0.35) / 0.5)[..., None]
gd = np.stack([fillm(V2_[..., j], (wl > 2e-3).reshape(NT, NA)) for j in range(2)], -1) * 0.6 + 0.4 * ref
gd /= np.maximum(np.linalg.norm(gd, axis=-1, keepdims=True), 1e-6)
V1 = V1 * seen + gd * (1 - seen)
V2_ = V2_ * seen + gd * (1 - seen)
E3 = lambda v: (v[..., :1].reshape(-1, 1) * eu + v[..., 1:].reshape(-1, 1) * ev).reshape(NT, NA, 3)
conf = np.clip(1 - np.abs(F1).sum(-1) * 0, 0, 1)
np.savez(
    WK / "hair_maps.npz",
    H=(H * 1.0).astype("f4"),
    T=T,
    Rs=Rs,
    fine=E3(V1).astype("f4"),
    wide=E3(V2_).astype("f4"),
    color=cmap.astype("f4"),
    cov=cov.astype("f4"),
    skin=sk.astype("f4"),
    n=n.reshape(NT, NA, 3).astype("f4"),
)
# pictures: colour map with direction ticks, coverage
big = cv2.resize(np.clip(cmap, 0, 255).astype("u1")[:300], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
big = (big * np.clip(cov[:300, :, None].repeat(3, 0).repeat(3, 1), 0.25, 1)).astype("u1")
for i in range(8, 300, 7):
    for j in range(4, NA, 7):
        if cov[i, j] > 0.5:
            vx, vy = V1[i, j]
            vx = vx / max(np.sin(np.radians(TH_[i])), 0.25)
            l = np.hypot(vx, vy)
            q = (int(j * 3), int(i * 3))
            cv2.arrowedLine(
                big, q, (int(q[0] + vx / l * 17), int(q[1] + vy / l * 17)), (0, 255, 255), 1, cv2.LINE_AA, tipLength=0.35
            )
cv2.polylines(big, [np.column_stack([np.arange(NA) * 3, T * 6]).astype("i4")], False, (0, 0, 255), 2)
cv2.imwrite(str(WK / "hair_maps.jpg"), big)
