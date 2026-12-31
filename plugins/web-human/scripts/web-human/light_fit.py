"""Light of the reference photograph.

`light_basis` renders the bare head once per light: even sky, sky from above, and suns from 36 directions. The photograph is then explained as a non-negative
mix of those pictures (least squares on relative error, on skin and cloth away from the hair). Every light may only mix a warm and a cool white, so colour
errors of the texture do not turn into coloured lamps. The result is written as one environment picture with soft lobes plus one key sun.
"""

from scipy.optimize import nnls

from .fair import *

WARM, COOL = np.array([1.0, 0.86, 0.66]), np.array([0.80, 0.94, 1.0])  # linear RGB
KEY_SHARE = float(CFG.get("render", {}).get("key_share", 0.72))  # part of the strongest light that becomes a sharp sun
SUN_POWER, EXPOSURE = 3.0, 1.5  # as set in blender/light_basis.py


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def direction(a, e):
    a, e = np.radians(a), np.radians(e)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


if __name__ == "__main__":
    X = {q.stem: cv2.imread(str(q), cv2.IMREAD_UNCHANGED).astype("f8") / 65535 for q in sorted((WK / "light_basis").glob("*.png"))}
    names = list(X)
    n = len(names)
    assert n == 38, f"{n} of 38 basis renders found; run the light_basis stage"
    h, w = X["sky"].shape[:2]
    ph = lin(cv2.resize(cv2.imread(str(PHOTO)), (w, h), interpolation=cv2.INTER_AREA) / 255.0)[..., ::-1]  # RGB from here on
    m = cv2.erode((X["sky"][..., 3] > 0.99).astype("u1"), np.ones((9, 9))) > 0
    hair = cv2.imread(str(WK / "photo_hair_mask.png"), 0)
    if hair is not None:
        hair = cv2.resize(hair, (w, h), interpolation=cv2.INTER_AREA) > 30
        m &= ~(cv2.dilate(hair.astype("u1"), np.ones((15, 15))) > 0)
    z = np.load(WK / "fit_high.npz")
    hp, hf = z["p"].astype("f8"), raw()[1]
    ids, bc, _ = raster(project(hp, z["cams"][PV], float(z["foc"])), hf)
    height = np.where(ids >= 0, (hp[hf[np.maximum(ids, 0)], 2] * bc).sum(2), 0)
    face = m & (cv2.resize(height.astype("f4"), (w, h), interpolation=cv2.INTER_NEAREST) > 0.40)
    blur = lambda v: cv2.GaussianBlur(v, (0, 0), 2.2)
    G = np.stack([np.stack([blur(lin(X[k][..., 2 - c])) for c in range(3)], -1) * 2**EXPOSURE for k in names], -1)
    T = np.stack([blur(ph[..., c]) for c in range(3)], -1)
    wt = np.sqrt(np.where(face, 1.0, 0.30)[m]) / (T[m].mean(1) + 0.06)  # relative error: shadow and sun count alike
    A = np.vstack([np.hstack([G[..., c, :][m] * wt[:, None] * q[c] for q in (WARM, COOL)]) for c in range(3)])
    b = np.concatenate([T[..., c][m] * wt for c in range(3)])
    soft = np.tile([0.05 if k in ("sky", "top") else 0.35 for k in names], 2)
    x, _ = nnls(np.vstack([A, 2.0 * np.sqrt(len(b) / 500) * np.diag(soft)]), np.r_[b, np.zeros(2 * n)])
    rgb = x[:n, None] * WARM + x[n:, None] * COOL
    est = np.stack([G[..., c, :] @ rgb[:, c] for c in range(3)], -1)
    show = lambda v: np.clip(v, 0, 1) ** (1 / 2.2)
    print("mean error on the face, 0-255:", round(float(np.abs(show(est) - show(T))[face].mean() * 255), 1))
    cv2.imwrite(
        str(WK / "light.jpg"),
        (np.hstack([show(ph), show(np.where(X["sky"][..., 3:] > 0.99, est, 0.2))])[..., ::-1] * 255).astype("u1"),
    )

    # the strongest group of neighbouring suns becomes the key light, the rest goes into the environment picture
    suns = [
        (*map(int, k.split("_")[1:]), rgb[i] * SUN_POWER)
        for i, k in enumerate(names)
        if k.startswith("sun") and rgb[i].max() > 1e-3
    ]
    power = lambda a: sum(c.sum() * max(direction(a, 20) @ direction(q, e) - 0.6, 0) for q, e, c in suns if e <= 35)
    a0 = max(range(-180, 180, 10), key=power)
    key = [s for s in suns if s[1] <= 35 and direction(a0, 20) @ direction(s[0], s[1]) > 0.72] or suns[:1]
    total = sum(s[2] for s in key)
    d = sum(direction(s[0], s[1]) * s[2].sum() for s in key)
    d /= np.linalg.norm(d)
    print(
        "key sun: azimuth",
        np.degrees(np.arctan2(d[1], d[0])).round(1),
        "elevation",
        np.degrees(np.arcsin(d[2])).round(1),
        "power",
        (total * KEY_SHARE).round(2),
    )
    eh, ew = 512, 1024
    U, V = np.meshgrid((np.arange(ew) + 0.5) / ew, (np.arange(eh) + 0.5) / eh)
    az, el = (0.5 - U) * 2 * np.pi, (0.5 - V) * np.pi  # Blender's environment azimuth runs against the picture's x axis
    Q = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    env = np.ones((eh, ew, 3)) * rgb[names.index("sky")] + np.clip((Q[..., 2:] + 0.1) / 0.7, 0, 1) * rgb[names.index("top")]
    sg = np.radians(15)
    for a, e, c in suns:
        part = 1 - KEY_SHARE if any(s[0] == a and s[1] == e for s in key) else 1.0
        env += np.exp((Q @ direction(a, e) - 1) / sg**2)[..., None] * c * part / (2 * np.pi * sg**2)
    cv2.imwrite(str(MAPS / "Photo_Light.hdr"), env[..., ::-1].astype("f4"))
    (WK / "key_light.json").write_text(json.dumps(dict(direction=d.tolist(), irradiance=(total * KEY_SHARE).tolist())))
