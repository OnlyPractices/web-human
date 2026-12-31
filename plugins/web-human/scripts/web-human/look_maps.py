"""Shading inputs on the head's own UVs: roughness, a skin mask, fine relief from the photo texture; plus the background plate and the pixels used to solve the light."""

from .fair import *

_r = np.load(WK / "raw.npz")
p, f, uv = np.load(WK / "high.npz")["p"].astype("f8"), _r["f"], _r["uv"]
N_ = 4096
U = uv.reshape(-1, 2)
ids, bc, _ = raster(
    np.column_stack([U[:, 0] * N_ - 0.5, (1 - U[:, 1]) * N_ - 0.5, np.ones(len(U))]),
    np.arange(len(U)).reshape(-1, 3),
    size=(N_, N_),
)
on = ids >= 0
at = lambda v: np.where(on, (v[f[ids.clip(0)]] * bc).sum(2), 0).astype("f4")
sk = np.load(WK / "skin.npy").astype("f8")
sk[tilt(p) > 0.47] = 1
G = graph(f, len(p))
for _ in range(8):
    sk = 0.5 * sk + 0.5 * (G @ sk)
L = np.load(WK / "lids.npz")
eye = np.zeros(len(p))
k = np.flatnonzero((p[:, 0] > 0.15) & (p[:, 2] > 0.6) & (p[:, 2] < 0.75))
for s in (0, 1):
    ring = np.vstack([L[f"lo{s}"], L[f"up{s}"][::-1]])[:, 1:]
    eye[k] = np.maximum(
        eye[k],
        [
            cv2.pointPolygonTest((ring * 1e4).astype("f4").reshape(-1, 1, 2), (float(a * 1e4), float(b * 1e4)), True) / 1e4
            for a, b in p[k][:, 1:]
        ],
    )
eye = ramp(eye / 0.0016 - 0.15)
c = np.load(WK / "canonical.npy")
lips = np.zeros(len(p))
q = np.flatnonzero((p[:, 0] > 0.2) & (p[:, 2] > 0.44) & (p[:, 2] < 0.56))
ring = c[LIPO[0]][:, 1:]
lips[q] = [
    cv2.pointPolygonTest((ring * 1e4).astype("f4").reshape(-1, 1, 2), (float(a * 1e4), float(b * 1e4)), True) / 1e4
    for a, b in p[q][:, 1:]
]
lips = ramp(lips / 0.004 + 0.4)
mr = cv2.imread(str(METAL_ROUGH)) if METAL_ROUGH else None
r0 = cv2.resize(mr, (N_, N_))[..., 1].astype("f4") / 255 if mr is not None else np.full((N_, N_), 0.6, "f4")
S, E_, LP = at(sk), at(eye), at(lips)
base = cv2.imread(str(MAPS / "BaseColor_Delit_4K.png"))
g = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype("f4") / 255
wt = on.astype("f4")
bl = lambda x, s: cv2.GaussianBlur(x * wt, (0, 0), s) / np.maximum(cv2.GaussianBlur(wt, (0, 0), s), 1e-3)
fine = bl(g, 0.8) - bl(g, 5)
P3 = p[f[ids.clip(0), 0]]
tz = ramp((P3[..., 0] - 0.22) / 0.08) * (P3[..., 2] > 0.5)
rs = 0.57 - 0.05 * tz - 0.12 * LP
rough = np.where(S > 0.5, 0.55 * rs + 0.45 * np.clip(r0, 0.35, 0.8), np.clip(r0 * 1.0, 0.3, 0.95))
rough = rough * (1 - E_) + 0.06 * E_
bump = np.clip(0.5 + fine * 2.2 * (1 - E_), 0, 1)
pass


def pad(x):
    o, m = x * wt, wt.copy()
    for s in (3, 7, 15):
        b, w = cv2.blur(o * m, (s, s)), cv2.blur(m, (s, s))
        h = (m == 0) & (w > 1e-3)
        o[h] = b[h] / w[h]
        m[h] = 1
    return o


cv2.imwrite(str(MAPS / "Head_Roughness_4K.png"), (pad(rough) * 255).astype("u1"))
cv2.imwrite(str(MAPS / "Head_Bump_4K.png"), (np.where(on, bump, 0.5) * 65535).astype("u2"))
cv2.imwrite(str(MAPS / "Head_SkinMask_4K.png"), (pad(S * (1 - E_)) * 255).astype("u1"))
print("eye texels", int((E_ > 0.5).sum()))
# background plate: the photo without the subject, softly blurred
ph = cv2.resize(cv2.imread(str(PHOTO)), FULL, interpolation=cv2.INTER_AREA)
m = subject_mask(PV, 2).astype("u1") * 255
hm = cv2.imread(str(WK / "photo_hair_mask.png"), 0)
m = m if hm is None else np.maximum(m, hm)
m = cv2.dilate((m > 40).astype("u1"), np.ones((41, 41), "u1"))
a = ph.astype("f4")
o, w = a * (1 - m)[..., None], (1 - m).astype("f4")
fill = a.copy()
hole = m > 0
for s in (31, 91, 211, 451, 901, 1501):
    b, n = cv2.blur(o, (s, s)), cv2.blur(w, (s, s))
    h = hole & (n > 0.02)
    fill[h] = b[h] / n[h][:, None]
    hole &= ~h
sm = cv2.GaussianBlur(
    cv2.resize(
        cv2.GaussianBlur(cv2.resize(fill, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), 26),
        (fill.shape[1], fill.shape[0]),
        interpolation=cv2.INTER_CUBIC,
    ),
    (0, 0),
    6,
)
w2 = cv2.GaussianBlur(m.astype("f4"), (0, 0), 14)[..., None]
cv2.imwrite(str(MAPS / "Backdrop.png"), np.clip(fill * (1 - w2) + sm * w2, 0, 255).astype("u1"))
print("maps done")
