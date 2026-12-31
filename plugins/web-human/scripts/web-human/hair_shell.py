"""The hair shell: envelope height over the scalp (periodic B-spline, 10 x 8 degrees) and the hair border (B-spline over azimuth, refined by hair_border), on any grid."""

from .hair_base import *

KA, KT, NT_ = 36, 19, 90


def bs(x):
    return np.stack([(1 - x) ** 3, 3 * x**3 - 6 * x**2 + 4, -3 * x**3 + 3 * x**2 + 3 * x + 1, x**3], -1) / 6


def basisH(a, t):
    x = (np.asarray(a) + 180) / 10
    y = np.asarray(t) / 8 + 1
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    wx, wy = bs(x - i), bs(y - j)
    W_ = np.zeros((len(x), KT * KA))
    rows = np.arange(len(x))
    for p in range(4):
        for q in range(4):
            np.add.at(W_, (rows, np.clip(j - 1 + q, 0, KT - 1) * KA + (i - 1 + p) % KA), wx[:, p] * wy[:, q])
    return W_


def basisT(a):
    x = (np.asarray(a) + 180) / 4
    i = np.floor(x).astype(int)
    w = bs(x - i)
    W_ = np.zeros((len(x), NT_))
    rows = np.arange(len(x))
    [np.add.at(W_, (rows, (i - 1 + p) % NT_), w[:, p]) for p in range(4)]
    return W_


def border(Z, a):
    """Polar angle of the hair border at azimuths a."""
    if "T_fine" not in Z:
        return basisT(a) @ Z["tb"]
    T = Z["T_fine"]
    return np.interp(a, np.r_[AZ_[-1] - 360, AZ_, AZ_[0] + 360], np.r_[T[-1], T, T[0]])


def maps(Z):
    A, T = np.meshgrid(AZ_, np.minimum(TH_, 146))
    H = np.concatenate([basisH(a, t) @ Z["h"] for a, t in zip(A, T)]).reshape(NT, NA)
    return np.maximum(H, 0.003), border(Z, AZ_)


def mesh(Z):
    Rs = np.load(WK / "hair_start.npz")["Rs"]
    A2, T2 = np.meshgrid(np.arange(-180, 180, 3.0), np.arange(1, 147, 2.0))
    H_ = np.maximum((basisH(A2.ravel(), T2.ravel()) @ Z["h"]).reshape(A2.shape), 0.003)
    b = border(Z, A2[0])
    fade = ramp((b[None] - T2) / 7)
    H_ = H_ * fade + 0.002
    P = cart(A2.ravel(), T2.ravel(), look(Rs, A2.ravel(), T2.ravel()) + H_.ravel())
    nr, nk = A2.shape
    i = np.arange(nr * nk).reshape(nr, nk)
    a, c = i[:-1], i[1:]
    f = np.concatenate(
        [
            np.stack([a, c, np.roll(c, -1, 1)], -1).reshape(-1, 3),
            np.stack([a, np.roll(c, -1, 1), np.roll(a, -1, 1)], -1).reshape(-1, 3),
        ]
    )
    keep = (T2 <= b[None] + 1).ravel()
    f = f[keep[f].all(1)]
    f = np.vstack([f, np.stack([np.roll(i[0], -1), i[0], np.full(nk, len(P))], -1)])
    return np.vstack([P, cart(np.array([0.0]), np.array([0.0]), np.array([look(Rs, 0.0, 1.0) + H_[0].mean()]))]), f, fade.ravel()
