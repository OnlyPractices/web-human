"""Strand attributes for the material and the finishing modifiers; clean hair colour."""

from .hair_base import *

s = np.load(WK / "hair_strands.npz")
P = s["P"].astype("f8")
n, K, _ = P.shape
p = P.reshape(-1, 3)
rng = np.random.default_rng(5)
lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
# colour: hue of real hair only, brightness detail from the pictures, large shading differences between pictures damped
c = lin(s["col"][..., ::-1].astype("f8") / 255)
y = c @ [0.2126, 0.7152, 0.0722]
q = c / np.maximum(y, 1e-5)[..., None]
good = (s["h"] > 6) & (y > 0.02)
med = np.median(q[good], 0)
d = np.abs(np.log(np.maximum(q, 1e-3) / med)).max(-1)
k = np.maximum(ramp((d - 0.03) / 0.14), 0.45)[..., None]
q = q * (1 - k) + med * k
ycell = np.median(y, 1)
tree = cKDTree(P[:, K // 2])
yl = np.exp(np.log(np.maximum(ycell, 0.004))[tree.query(P[:, K // 2], k=400, workers=-1)[1]].mean(1))
Y0 = np.median(ycell[s["h"].max(1) > 6])
lk_ = np.zeros(s["lock"].max() + 1)
np.add.at(lk_, s["lock"], np.log(np.maximum(ycell, 0.003) / yl))
lk_ /= np.maximum(np.bincount(s["lock"], minlength=len(lk_)), 1)
detail = (
    (np.maximum(y, 0.003) / yl[:, None]) ** 0.70
    * np.exp(0.50 * lk_[s["lock"]])[:, None]
    * (0.42 + 0.72 * np.linspace(0, 1, K))[None]
    * (0.20 + 0.82 * np.clip(s["lam"], 0, 1.05) ** 1.3)[:, None]
)
G3_ = float(np.load(WK / "hair_gain.npy")[3]) if (WK / "hair_gain.npy").exists() else 1.0
base = Y0 * (yl / Y0) ** (0.20 / G3_)
# broad shading of the pictures is not hair colour: the scene light makes its own
Y = base[:, None] * np.clip(detail, 0.2, 3.2) * np.exp(rng.normal(0, 0.26, n)).clip(0.5, 1.9)[:, None]
col = np.clip(q / (q @ [0.2126, 0.7152, 0.0722])[..., None] * Y[..., None], 0.004, 0.85)
G_ = np.load(WK / "hair_gain.npy") if (WK / "hair_gain.npy").exists() else np.ones(4)
Yc = (col @ [0.2126, 0.7152, 0.0722])[..., None]
ym = np.median(Yc)
rat = Yc / ym
rat = np.where(rat > 1, 1 + (rat - 1) / (1 + (rat - 1) / 2.2), rat)
col = np.clip(col * G_[:3] * (rat / np.maximum(Yc / ym, 1e-6)) * rat ** (G_[3] - 1), 0.003, 0.9)
yf = (col @ [0.2126, 0.7152, 0.0722])[..., None]
cap = 0.40
col *= np.where(yf > 0.5 * cap, (0.5 * cap + 0.5 * cap * np.tanh((yf - 0.5 * cap) / (0.5 * cap))) / np.maximum(yf, 1e-6), 1)
print("median hair colour (linear)", np.median(col.reshape(-1, 3), 0).round(3))
u = np.linspace(0, 1, K)
prof = np.interp(u, [0, 0.12, 0.5, 0.8, 1], [0.55, 1, 1, 0.8, 0.38])
rad = 1.0e-4 * prof[None] * rng.normal(1, 0.12, n).clip(0.7, 1.3)[:, None]  # 0.08 mm thick, tapered
# one thinner companion per strand: fuller hair at half the solving cost
side = rng.normal(0, 1, (n, 1, 3))
side /= np.linalg.norm(side, axis=2, keepdims=True)
P2 = P + side * (rng.uniform(0.25, 0.7, n)[:, None] * (1 - 0.35 * u) / MM)[..., None]
a2, t2, r2 = polar(P2.reshape(-1, 3))
P2 = cart(a2, t2, np.maximum(r2, look(np.load(WK / "hair_start.npz")["Rs"], a2, t2) + 0.0003)).reshape(P.shape)
P, col, rad, n = (
    np.concatenate([P, P2]),
    np.concatenate([col, col * rng.normal(1, 0.08, (n, 1, 1))]),
    np.concatenate([rad, rad * 0.85]),
    2 * n,
)
np.savez(
    WK / "hair_attrs.npz", position=P.astype("f4"), radius=rad.astype("f4"), color=np.dstack([col, np.ones((n, K, 1))]).astype("f4")
)
Z = np.load(WK / "hair_fit.npz")
(WK / "hair_cams.json").write_text(
    json.dumps(
        {
            k: dict(
                R=rot(*Z["cam_" + k][:3]).tolist(),
                eye=eye_of(Z["cam_" + k]).tolist(),
                cx=float(Z["cam_" + k][3]),
                cy=float(Z["cam_" + k][4]),
                lens=float(36 * np.exp(Z["cam_" + k][5]) * DIST),
            )
            for k in VN
        }
    )
)
