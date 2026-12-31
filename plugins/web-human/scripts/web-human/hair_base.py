"""Shared pieces of the hair solve: head surface, direction maps round the cranial centre, scalp radius without ears, hair pictures and their cameras.

Direction maps have half-degree cells. Columns: azimuth from the face (+ = the subject's left). Rows: polar angle from the crown axis.
"""

from scipy.ndimage import gaussian_filter

from .fair import *

C0 = np.array([0.0, 0.005, 0.76])  # cranial centre
NA, NT = 720, 360
AZ_ = np.arange(-180, 180, 0.5) + 0.25
TH_ = (np.arange(NT) + 0.5) / 2
_h = {}


def head():
    """High head: vertices, triangles, UV per corner."""
    if "h" not in _h:
        r = np.load(WK / "raw.npz")
        _h["h"] = (np.load(WK / "high.npz")["p"].astype("f8"), r["f"], r["uv"])
    return _h["h"]


def light_head():
    if "l" not in _h:
        z = np.load(WK / "light.npz")
        _h["l"] = (z["p"].astype("f8"), z["f"])
    return _h["l"]


def cam0():
    """Camera of the reference photograph and the shared focal length."""
    z = np.load(WK / "fit_high.npz")
    return z["cams"][PV], float(z["foc"])


# direction maps --------------------------------------------------------------------------------------------------
def polar(p):
    d = p - C0
    r = np.linalg.norm(d, axis=1)
    return np.degrees(np.arctan2(d[:, 1], d[:, 0])), np.degrees(np.arccos(np.clip(d[:, 2] / np.maximum(r, 1e-9), -1, 1))), r


def cart(a, t, r):
    a, t = np.radians(a), np.radians(t)
    return C0 + np.column_stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)]) * r[:, None]


def smooth(m, w, s):
    """Weighted Gaussian smoothing that wraps in azimuth; returns the smoothed map and the smoothed weight."""
    pad = lambda x: np.hstack([x[:, -90:], x, x[:, :90]])
    a = gaussian_filter(pad(np.where(w > 0, m, 0) * w), s, mode="nearest")
    b = gaussian_filter(pad(w.astype("f8")), s, mode="nearest")
    return (a / np.maximum(b, 1e-9))[:, 90:-90], b[:, 90:-90]


def look(m, a, t):
    """Bilinear lookup, wrapping in azimuth."""
    x = np.asarray(a) * 2 + NA / 2 - 0.5
    y = np.clip(np.asarray(t) * 2 - 0.5, 0, NT - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - x0, y - y0
    g = lambda i, j: m[j, i % NA]
    return (g(x0, y0) * (1 - u) + g(x0 + 1, y0) * u) * (1 - v) + (g(x0, y0 + 1) * (1 - u) + g(x0 + 1, y0 + 1) * u) * v


def surf(p, f, sign):
    """Nearest (sign = 1) or farthest (-1) radius of a mesh per direction; NaN where it is not hit."""
    a, t, r = polar(p)
    x = np.column_stack([a * 2 + NA / 2 - 0.5, t * 2 - 0.5, (r if sign > 0 else 0.1 / np.maximum(r, 1e-6))])
    q = x[f]
    span = np.ptp(q[..., 0], axis=1)
    out = np.full((NT, NA), 1e9, "f4")
    for sh in (0, NA, -NA):
        y = q.copy()
        wrap = span > NA / 2
        y[..., 0] = np.where(wrap[:, None] & (y[..., 0] < NA / 2), y[..., 0] + NA, y[..., 0]) + sh
        z = y[(y[..., 0].max(1) >= 0) & (y[..., 0].min(1) <= NA)].reshape(-1, 3)
        out = np.minimum(out, raster(z, np.arange(len(z)).reshape(-1, 3), size=(NA, NT))[2])
    return np.where(out < 1e8, out if sign > 0 else 0.1 / out, np.nan)


def fill(m, ok, sig=(2, 4, 8, 16, 32, 64)):
    """Close holes from their surroundings, coarse to fine as needed."""
    o = np.where(ok, m, 0.0)
    hole = ~ok
    for s in sig:
        a, w = smooth(np.where(ok, m, 0), ok, s)
        k = hole & (w > 0.03)
        o[k] = a[k]
        hole &= ~k
    return o


def scalp():
    """Skull radius per direction with the ears cut out and bridged; also the ear area."""
    hp, hf, _ = head()
    e = (ear_mask(hp, 1.12) > 0.02) & (np.abs(hp[:, 1]) > 0.165)
    a, t, r = polar(hp[e])
    E = np.zeros((NT, NA), "u1")
    E[np.clip((t * 2).astype(int), 0, NT - 1), np.clip(((a + 180) * 2).astype(int), 0, NA - 1)] = 1
    E = cv2.dilate(cv2.morphologyEx(E, cv2.MORPH_CLOSE, np.ones((9, 9), "u1")), np.ones((5, 5), "u1")) > 0
    R = surf(hp, hf, 1)
    ok = np.isfinite(R) & ~E
    f = fill(np.nan_to_num(R), ok)
    g, _ = smooth(f, np.ones_like(f), 4)
    return np.where(ok, f, g), E


def within(T):
    """Degrees inside the hair border T per direction, negative outside.

    Measured to the nearest point of the border. Measuring along the polar angle alone gives narrow sideburns and steep temples a hard edge."""
    ray = lambda a, t: cart(a, t, np.ones(len(a))) - C0
    x = np.arange(0, NA, 0.05)
    d, _ = cKDTree(ray(-179.75 + x / 2, np.interp(x, np.arange(NA + 1), np.r_[T, T[0]]))).query(
        ray(*[q.ravel() for q in np.meshgrid(AZ_, TH_)]), workers=-1
    )
    d = np.degrees(2 * np.arcsin(np.clip(d / 2, 0, 1))).reshape(NT, NA)
    return np.where(TH_[:, None] < T[None], d, -d)


GROOM = {**dict(layer=0.92, trim=0.30, smooth=10, jitter=0.5, temples=1.0), **HAIR.get("groom", {})}


def temple(a, t, d):
    """0 to 1 near the hairline at both temples, fading out 13 degrees inside it (d: degrees inside the border): hair is short and sparse there.

    A smooth rule on purpose: thinning by detected skin pixels leaves patches."""
    x = np.abs(a - 4)
    band = ramp((x - 28) / 8) * ramp((84 - x) / 10) * ramp((t - 56) / 8) * ramp((106 - t) / 8)
    return GROOM["temples"] * band * (1 - ramp(d / 13))


# hair pictures ---------------------------------------------------------------------------------------------------
DIST = float(np.exp(cam0()[0][5]))  # all hair cameras stand as far away as the photo camera
CH = np.array([0.0, 0.0, 0.78])  # their look-at point


def pic(n, size=2048):
    a = cv2.imread(str(HAIR_PICS / f"{n}.png"), -1)
    return a if size == 2048 else cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)


def hmask(n, size):
    return pic(n, size)[..., 3] > 127


def proj(p, c, size=2048):
    """c: yaw, pitch, roll (deg), centre x, y (fraction of the picture), log scale (picture widths per unit)."""
    q = (p - CH) @ rot(*c[:3]).T
    z = DIST + q[:, 2]
    k = np.exp(c[5]) * size * DIST / z
    return np.column_stack([q[:, 0] * k + c[3] * size - 0.5, q[:, 1] * k + c[4] * size - 0.5, z])


def eye_of(c):
    return CH - rot(*c[:3])[2] * DIST


def grid_mesh(R, on, step=3):
    """Triangle mesh of a radius map where 'on' holds (coarsened)."""
    r, k = np.arange(1, NT, step), np.arange(0, NA, step)
    A, T = np.meshgrid(AZ_[k], TH_[r])
    P = cart(A.ravel(), T.ravel(), R[np.ix_(r, k)].ravel())
    m = on[np.ix_(r, k)].ravel()
    i = np.arange(len(r) * len(k)).reshape(len(r), len(k))
    a, b = i[:-1], i[1:]
    f = [
        np.stack([a, b, np.roll(b, -1, 1)], -1).reshape(-1, 3),
        np.stack([a, np.roll(b, -1, 1), np.roll(a, -1, 1)], -1).reshape(-1, 3),
    ]
    f.append(np.stack([i[0], np.roll(i[0], -1), np.full(len(k), len(P))], -1))
    P = np.vstack([P, cart([0.0], [0.0], np.array([R[1].mean()]))])
    f, m = np.concatenate(f), np.r_[m, True]
    return P, f[m[f].all(1)]


def render_mask(P, f, c, size):
    """Visible hair (True) with the head as occluder; also the hair depth and the head depth."""
    hp, hf = light_head()
    dh = raster(proj(hp, c, size), hf, size=(size, size))[2]
    dg = raster(proj(P, c, size), f, size=(size, size))[2]
    return (dg < dh + 0.004) & (dg < 1e8), dg, dh
