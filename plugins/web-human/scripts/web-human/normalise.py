"""Put the generated bust into the working frame: +x face, +y the subject's left, +z up, eyes, chin and ears where the later stages expect them.

The generator may return any scale and any quarter turn. The face landmarker finds the front, then a similarity (scale and shift) brings the
landmarks of the mesh onto the proportions of an average adult head in a bust that is one unit tall. A bust that already fits is left alone.
"""

from .pose import *

# landmark id -> x, y, z in the working frame (rounded average proportions, symmetric)
FRAME = {33: (0.237, -0.114, 0.674), 263: (0.237, 0.114, 0.674), 133: (0.245, -0.04, 0.673), 362: (0.245, 0.04, 0.673),
         1: (0.33, 0.0, 0.57), 152: (0.25, 0.0, 0.375), 10: (0.27, 0.0, 0.805), 234: (0.061, -0.19, 0.628), 454: (0.061, 0.19, 0.628)}  # fmt: skip


def turn(p, k):
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
    return np.column_stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], p[:, 2]])


if __name__ == "__main__":
    z = np.load(WK / "extracted.npz")
    p, f, uv = z["p"].astype("f8"), z["f"], z["uv"]
    tex = cv2.imread(str(LIT))
    assert tex is not None, f"cannot read {LIT}"
    k0 = 1 / np.ptp(p[:, 2])
    p = (p - [(p[:, 0].max() + p[:, 0].min()) / 2, (p[:, 1].max() + p[:, 1].min()) / 2, p[:, 2].min()]) * k0
    seen = []
    for k in range(4):
        im = shade(turn(p, k), f, uv, tex, [0, 0, 0, 0, 0.10, np.log(12.6)], 12.0)[0]
        seen.append(lms(im) is not None)
    print("face found for quarter turns 0-3:", seen)
    if not any(seen):
        raise SystemExit(
            "no face found on the mesh from any side: check that the bust stands upright (+z up) and textures.lit fits its UVs"
        )
    p = turn(p, seen.index(True))
    c = canonical(p, f, uv, tex)
    ids = [i for i in FRAME if np.isfinite(c[i]).all()]
    A, B = c[ids], np.array([FRAME[i] for i in ids])
    a0, b0 = A - A.mean(0), B - B.mean(0)
    s = float((a0 * b0).sum() / (a0 * a0).sum())
    t = B.mean(0) - s * A.mean(0)
    print("scale", round(s, 4), "shift", t.round(4), "landmark misfit", np.linalg.norm(s * A + t - B, axis=1).round(3).max())
    if abs(s - 1) < 0.05 and np.abs(t).max() < 0.05:
        print("already in the working frame, left as it is")
    else:
        p = s * p + t
    np.savez(WK / "raw.npz", p=p.astype("f4"), f=f, uv=uv)
    sheet([clay(p, f, y) for y in (0, 45, 90, 180)], WK / "normalised.jpg", 600, 4)
