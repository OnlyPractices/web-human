"""Hair colour against the photograph under the solved light: one gain per channel and one contrast exponent, on the hair both show.

Mean colours are matched, half on the plain and half on the log scale. A per-pixel least-squares gain looks more exact, but highlights never line up between
render and photo, and that pulls the gain down round after round until the hair is too dark.

Run it after a fresh test render of the photo view; it refuses an older one, because a gain applied twice drifts quickly."""

from .hair_base import *
from .light_fit import lin

if __name__ == "__main__":
    R, blend, gain = RENDERS / "test_photo.png", D / "Bust.blend", WK / "hair_gain.npy"
    order = [gain] * gain.exists() + [WK / "hair_attrs.npz", blend, R]
    if not R.exists() or any(a.stat().st_mtime > b.stat().st_mtime for a, b in zip(order, order[1:])):
        raise SystemExit(
            "needed in this order: gain, strand colours (hair_attrs), scene (assemble_lit), test render of the photo view; use `run color`"
        )
    b = cv2.imread(str(R), -1)
    h, w = b.shape[:2]
    ph = cv2.resize(cv2.imread(str(PHOTO)), (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.resize(cv2.imread(str(WK / "photo_hair_mask.png"), 0), (w, h), interpolation=cv2.INTER_AREA) > 250
    m = (cv2.erode(m.astype("u1"), np.ones((9, 9))) > 0) & (b[..., 3] > 250)
    blur = lambda x: cv2.GaussianBlur(lin(x / 255.0), (0, 0), 5)
    A, T = blur(b[..., 2::-1])[m], blur(ph[..., ::-1])[m]
    g = np.sqrt(T.mean(0) / A.mean(0) * np.exp(np.log(T + 0.004).mean(0) - np.log(A + 0.004).mean(0)))
    lum = lambda x: lin(x / 255.0) @ np.array([0.2126, 0.7152, 0.0722])
    sd = [np.log(lum(x)[m] + 0.004).std() for x in (b[..., 2::-1], ph[..., ::-1])]
    print(
        "mean linear RGB render",
        A.mean(0).round(3),
        "photo",
        T.mean(0).round(3),
        "gain",
        g.round(2),
        "| log contrast render/photo",
        np.round(sd, 2),
    )
    G = np.load(gain) if gain.exists() else np.ones(4)
    G[:3] *= g**1.9  # the render answers a change of strand colour by less than half, the rest is reflected light
    G[3] = np.clip(G[3] * np.clip(sd[1] / sd[0], 0.8, 1.25) ** 0.7, 0.7, 2.0)  # more turns the dark parts of the pictures into black patches
    np.save(gain, G)
    print("gain now", G.round(3), "converged" if np.abs(g - 1).max() < 0.06 else "another round would still change it")
