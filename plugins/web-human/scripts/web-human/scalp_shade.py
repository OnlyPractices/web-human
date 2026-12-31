"""Head colour with the scalp under the hair darkened towards the root colour, fading out over the hairline, so gaps between locks read as depth and the border is soft."""

from .hair_base import *

p, f, uv = head()
N_ = 4096
U = uv.reshape(-1, 2)
ids, bc, _ = raster(
    np.column_stack([U[:, 0] * N_ - 0.5, (1 - U[:, 1]) * N_ - 0.5, np.ones(len(U))]),
    np.arange(len(U)).reshape(-1, 3),
    size=(N_, N_),
)
on = ids >= 0
m = np.load(WK / "hair_maps.npz")
T = m["T"].astype("f8")
SK = m["skin"].astype("f8")
a, t, _ = polar(p)
d = look(within(T), a, t)
k = ramp((d + 1.5) / 11) * (1 - 0.45 * np.clip(look(SK, a, t) * 1.6, 0, 1) * ramp((t - 98) / 10))
s = np.load(WK / "hair_strands.npz")
near = cKDTree(s["P"][:, 0]).query(p, k=12, distance_upper_bound=0.03)[0][:, -1] * MM
k *= 1 - 0.8 * temple(a, t, d)
k *= 1 - ramp((near - 2.0) / 3.0)  # only where roots are really dense
w = np.where(on, (k[f[ids.clip(0)]] * bc).sum(2), 0)
w = cv2.dilate(w.astype("f4"), np.ones((3, 3))) * (~on) + w * on
im = cv2.imread(str(MAPS / "BaseColor_Delit_4K.png")).astype("f8") / 255
lin = im**2.2
root = np.array([0.016, 0.030, 0.058])
o = lin * (1 - 0.86 * w[..., None]) + root * 0.86 * w[..., None]
cv2.imwrite(str(MAPS / "BaseColor_Hair_4K.png"), (np.clip(o, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype("u1"))
print(
    "scalp vertices shaded",
    int((k > 0.5).sum()),
    "on the face (x>.2, z<.7)",
    int(((k > 0.05) & (p[:, 0] > 0.2) & (p[:, 2] < 0.70)).sum()),
)
