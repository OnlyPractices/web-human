"""The hair border at full angular resolution. The joint fit keeps the border smooth, which rounds off narrow parts such as sideburns and receding temples.

Here every picture that sees a direction of the scalp votes hair or no hair there. The border is the path over azimuth with the least disagreement (Viterbi):
free to bend, but no jumps without evidence. Adds T_fine to hair_fit.npz; check work/hair_border.jpg (yellow hair, violet none, thin line before, thick line after).
"""

from .hair_base import *
from . import hair_shell as fe

N_ = 1024
Z = dict(np.load(WK / "hair_fit.npz"))
Z.pop("T_fine", None)
Rs = np.load(WK / "hair_start.npz")["Rs"]
T0 = fe.maps(Z)[1]
A, TH = np.meshgrid(AZ_, TH_)
P = cart(A.ravel(), TH.ravel(), look(Rs, A.ravel(), TH.ravel()) + 0.002)
nrm = (P - C0) / np.linalg.norm(P - C0, axis=1, keepdims=True)
hp_, hf_ = light_head()


def view(n):
    """Hair share and weight of one picture for every direction it sees."""
    c = Z["cam_" + n]
    im = pic(n, N_).astype("f4")
    al, rgb = im[..., 3] / 255, im[..., :3]
    x = proj(P, c, N_)
    dh = raster(proj(hp_, c, N_), hf_, size=(N_, N_))[2]
    v = eye_of(c) - P
    cos = (nrm * v).sum(1) / np.linalg.norm(v, axis=1)
    ij = np.rint(x[:, :2]).astype(int)
    k = np.flatnonzero((ij >= 1).all(1) & (ij < N_ - 1).all(1) & (cos > 0.22))
    k = k[x[k, 2] < dh[ij[k, 1], ij[k, 0]] + 0.006]
    # opaque, and not smooth bare skin: some cut-outs carry patches of temple skin
    blur = lambda q, s: cv2.GaussianBlur(q, (0, 0), s)
    g = cv2.cvtColor(np.clip(rgb, 0, 255).astype("u1"), cv2.COLOR_BGR2GRAY).astype("f4")
    texture = np.sqrt(blur((g - blur(g, 3)) ** 2, 5)) / np.maximum(blur(g, 5), 20)
    reddish, bright = ramp((rgb[..., 2] - rgb[..., 0] - 40) / 18), ramp((blur(rgb[..., 2], 3) - 118) / 30)
    bare = reddish * bright * (1 - ramp((texture - 0.035) / 0.035))
    hair = blur(np.where(al > 0.5, 1 - bare, 0).astype("f4"), 0.8)
    h, w = np.zeros(len(P)), np.zeros(len(P))
    h[k], w[k] = hair[ij[k, 1], ij[k, 0]], cos[k] ** 1.5
    return h, w


def viterbi(cost, step):
    n = cost.shape[1]
    best, back = cost[:, 0].copy(), np.zeros(cost.shape, int)
    for i in range(1, n):
        M = best[None] + step
        back[:, i] = M.argmin(1)
        best = cost[:, i] + M.min(1)
    p = np.zeros(n, int)
    p[-1] = best.argmin()
    for i in range(n - 1, 0, -1):
        p[i - 1] = back[p[i], i]
    return p


R = pmap(view, VN, 4)
W_ = sum(w for _, w in R)
share = (sum(h * w for h, w in R) / np.maximum(W_, 1e-6)).reshape(NT, NA)
W_ = np.minimum(W_, 1.5).reshape(NT, NA)
# a border at t disagrees with the hair votes below it and with the bare votes above it; without votes the smooth border decides
hair, bare = np.cumsum(W_ * share, 0), np.cumsum(W_ * (1 - share), 0)
cost = bare + hair[-1] - hair + 0.003 * np.minimum((TH - T0[None]) ** 2, 900.0)
J = np.abs(TH_[:, None] - TH_[None])
step = 0.9 * np.minimum(J, 12) + 0.06 * np.maximum(J - 2, 0) ** 2
half = NA // 2  # the path runs one and a half turns further than needed, so that its ends do not show
T = TH_[viterbi(np.hstack([cost[:, half:], cost, cost[:, :half]]), step)[half : half + NA]]
kern = np.hanning(7)[1:-1]
T = np.convolve(np.r_[T[-6:], T, T[:6]], kern / kern.sum(), "same")[6:-6]
d = T - T0
print(
    f"border moved: mean {d.mean():.1f} deg, most {d.max():.1f} down at azimuth {AZ_[d.argmax()]:.0f}",
    f"and {-d.min():.1f} up at azimuth {AZ_[d.argmin()]:.0f}",
)
np.savez(WK / "hair_fit.npz", **Z, T_fine=T)
im = cv2.applyColorMap((np.clip(share, 0, 1) * 255).astype("u1"), cv2.COLORMAP_VIRIDIS)
im = (im * np.clip(W_ / 0.6, 0.15, 1)[..., None]).astype("u1")[80:310]
im = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
for v, colour, w in ((T0, (160, 160, 255), 1), (T, (0, 0, 255), 2)):
    cv2.polylines(im, [np.column_stack([np.arange(NA) * 3, (v * 2 - 80) * 3]).astype("i4")], False, colour, w, cv2.LINE_AA)
cv2.imwrite(str(WK / "hair_border.jpg"), im)
