"""Skin probability per vertex from the lit texture (cloth is held during fairing)."""

from .fair import *

P, F, uv = raw()
tex = cv2.GaussianBlur(cv2.imread(str(LIT)), (0, 0), 3)
c = np.zeros((len(P), 3))
n = np.zeros(len(P))
col = np.concatenate([sample(tex, a[None])[0] for a in np.array_split(uv.reshape(-1, 2), 400)]).astype("f8")
for k in range(3):
    c[:, k] = np.bincount(F.ravel(), col[:, k], len(P))
c /= np.bincount(F.ravel(), minlength=len(P))[:, None]
s = ((c[:, 2] > 120) & (c[:, 2] - c[:, 0] > 38) & (c[:, 1] > 65)).astype("f4")
s[tilt(P) > 0.47] = 1
G = graph(F, len(P))
for _ in range(20):
    s = G @ s
b = s > 0.5
for _ in range(10):
    b = b & ~((G @ (~b).astype("f4")) > 0)
np.save(WK / "skin.npy", b.astype("f4"))
print("skin vertices", b.sum())
a = clay(P, F, 0, 1.3, (0, 0, 0.5), (900, 900))
r = rot(0, 0, 0)
v = np.zeros((len(P), 3))
v[:] = P
ids, bc, _ = raster(
    np.column_stack([(P[:, 1]) * 900 * 1.3 / 1.05 + 450, (0.5 - P[:, 2]) * 900 * 1.3 / 1.05 + 450, 10 - P[:, 0]]),
    F,
    size=(900, 900),
)
m = (b[F[np.maximum(ids, 0), 0]]) & (ids >= 0)
a[m, 2] = np.minimum(a[m, 2].astype(int) + 60, 255)
cv2.imwrite(str(WK / "skin.jpg"), a)
