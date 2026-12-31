"""Torso turn of the rear three-quarter photos.

The torso is often turned differently from the head in these pictures, and a wrong turn looks like a head that does not belong to its clothes. The head camera
stays fixed. For a row of torso turns on both sides of the head's, shift and tilt are fitted to the borders between skin, cloth and backdrop; the best turn wins.
work/torso.jpg shows the candidates: when another one looks right, write it into bust.json as views[].torso_yaw and run the stage again.
"""

from scipy.optimize import minimize

from .fit import *

if __name__ == "__main__":
    z = dict(np.load(WK / "fit_joint.npz"))
    P, F, uv = z["p"].astype("f8"), *raw()[1:]
    q = np.load(WK / "proxy.npz")
    p, f = q["p"].astype("f8"), q["f"]
    j = cKDTree(P).query(p, workers=-1)[1]
    s = z["s"][j].astype("f8")
    kind = np.where((np.load(WK / "skin.npy")[j] > 0.5) | (tilt(p) > 0.47), 1, 2)  # 1 head and skin, 2 cloth
    foc, tex, k = float(z["foc"]), cv2.imread(str(LIT)), 0.5
    y0, y1 = int(0.486 * H * k), int(0.868 * H * k)  # from the nape to the shoulder blades

    def target(i):
        v = cv2.GaussianBlur(ref(i).astype("f4"), (0, 0), 3)
        skin = (v[..., 2] > 150) & (v[..., 2] - v[..., 0] > 40) & (np.arange(H)[:, None] < 0.747 * H)
        T = np.where(subject_mask(i), np.where(skin, 1, 2), 0).astype("u1")
        return cv2.resize(T, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)[y0:y1]

    def pose(i, yaw, x):
        """x: shift to the side, shift up, tilt about the viewing direction, tilt towards the camera."""
        R = rot(*z["cams"][i][:3])
        turn = R[2] * x[2] + R[0] * x[3] + [0, 0, np.radians(z["cams"][i][0] - yaw)]
        return np.r_[turn, R[0] * x[0] + np.array([0, 0, 1.0]) * x[1]]

    def fit_turn(job):
        i, yaw = job
        T = target(i)

        def cost(x):
            c, _, _ = raster(project(bend(p, s, pose(i, yaw, x)), z["cams"][i], foc, k), f, k)
            c = np.where(c >= 0, kind[f[np.maximum(c, 0), 0]], 0)[y0:y1]
            miss = ((c != T) * np.where((T == 2) & (c == 0), 0.35, 1.0)).mean()
            return miss + 0.01 * (np.hypot(x[0], x[1]) / 0.05) ** 2 + 0.01 * (np.hypot(x[2], x[3]) / 0.12) ** 2

        best = None
        for x0 in ([0, 0, 0, 0], [0, -0.03, 0, 0]):
            start = np.array(x0) + np.vstack([np.zeros(4), np.diag([0.03, 0.03, 0.08, 0.08])])
            r = minimize(cost, np.array(x0), method="Nelder-Mead", options=dict(initial_simplex=start, maxfev=70))
            best = r if best is None or r.fun < best.fun else best
        return i, yaw, best.fun, pose(i, yaw, best.x)

    views = [i for i in REAR if REAR[i]]
    jobs = []
    for i in views:
        given = VIEWS[i].get("torso_yaw")
        jobs += [(i, float(given))] if given is not None else [(i, z["cams"][i][0] + d) for d in range(-50, 51, 10)]
    out = pmap(fit_turn, jobs, 5)
    ims = []
    for i in views:
        R_ = sorted((r for r in out if r[0] == i), key=lambda r: r[2])
        z["tor"][i] = R_[0][3]
        print(
            NAMES[i],
            "head",
            z["cams"][i][0].round(1),
            "torso",
            R_[0][1].round(1),
            "| turn: misfit",
            {round(r[1]): round(float(r[2]), 4) for r in sorted(R_, key=lambda r: r[1])},
        )
        ims.append(label(ref(i), f"{NAMES[i]} photo", 1.1))
        for r in (R_ + R_)[:4]:
            im = shade(bend(P, z["s"].astype("f8"), r[3]), F, uv, tex, z["cams"][i], foc)[0]
            ims.append(label(im.astype("u1"), f"torso {r[1]:.0f}  misfit {r[2]:.3f}", 1.1))
    if ims:
        sheet(ims, WK / "torso.jpg", 560, 5)
    np.savez(WK / "fit_joint.npz", **z)
