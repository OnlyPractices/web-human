"""Landmarks in 3D on the fitted mesh: every point from renders of the mesh, and lids and lips again from the front photos themselves."""

from .fair import *

if __name__ == "__main__":
    z = np.load(WK / "fit_joint.npz")
    Q, foc = z["p"].astype("f8"), float(z["foc"])
    _, F, uv = raw()
    can = canonical(Q, F, uv, cv2.imread(str(LIT)))
    gap = ~np.isfinite(can[:, 0])
    if gap.any():
        can[gap] = np.load(WK / "canonical0.npy")[gap]
    np.save(WK / "canonical.npy", can)
    X = []
    for i in FRONT:
        L = landmarks(ref(i))
        if L is None:
            continue
        x = project(Q, z["cams"][i], foc, 2)
        ids, bc, _ = raster(x, F, 2)
        X.append(lift((L[:468] + 0.5) * 2 - 0.5, ids, bc, Q, F))
    if not X:
        raise SystemExit("no face found in any front photo")
    q = np.stack(X)
    m = np.nanmedian(q, 0)
    bad = ~np.isfinite(m[:, 0])
    m[bad] = can[:468][bad]
    np.save(WK / "photo_lm3d.npy", m)
    d = np.linalg.norm(q - m, axis=2) * MM
    say = lambda k: float(np.nanmedian(d[:, k]).round(2))
    print("spread over the front photos, mm: eyes", say(EYES[0] + EYES[1]), "lips", say(LIPO[0] + LIPI[0]), "nose", say(NOSE[0]))
