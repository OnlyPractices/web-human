"""Bring the input pictures to one size: head photos become RGBA at the project's image size, hair cut-outs RGBA at 2048 x 2048."""

from .core import *


def rgba(p):
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise SystemExit(f"cannot read {p}")
    if a.dtype != np.uint8:
        a = (a / 257).astype("u1")
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    if a.shape[2] == 3 or (a[..., 3] > 250).all():
        raise SystemExit(f"{p} has no transparent background; cut the subject out first (see the head-fit skill)")
    return a


def fit_into(a, size):
    """Same picture, scaled without distortion and centred on a transparent canvas."""
    w, h = size
    k = min(w / a.shape[1], h / a.shape[0])
    if (a.shape[1], a.shape[0]) == (w, h):
        return a
    b = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)[:h, :w]
    out = np.zeros((h, w, 4), "u1")
    y, x = (h - b.shape[0]) // 2, (w - b.shape[1]) // 2
    out[y : y + b.shape[0], x : x + b.shape[1]] = b
    return out


def duplicates(ims):
    """Pairs of hair pictures that are the same picture, slightly moved: they add no information and mislead the solve."""
    S = cv2.SIFT_create(8000, contrastThreshold=0.01)
    F = {}
    for n, a in ims.items():
        F[n] = S.detectAndCompute(cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY), (a[..., 3] > 200).astype("u1"))
    N, out = list(ims), []
    for i, a in enumerate(N):
        for b in N[i + 1 :]:
            (ka, da), (kb, db) = F[a], F[b]
            if da is None or db is None or min(len(ka), len(kb)) < 20:
                continue
            q = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
            if len(q) < 15:
                continue
            A, B = np.float32([ka[m.queryIdx].pt for m in q]), np.float32([kb[m.trainIdx].pt for m in q])
            M, ok = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=4)
            if M is None or ok.sum() < 30:
                continue
            k, r = np.hypot(M[0, 0], M[1, 0]), np.degrees(np.arctan2(M[1, 0], M[0, 0]))
            if abs(k - 1) < 0.15 and abs(r) < 8:
                out.append((a, b, int(ok.sum())))
    return out


if __name__ == "__main__":
    for v in VIEWS:
        a = fit_into(rgba(path(v["file"])), FULL)
        cv2.imwrite(str(PHOTOS / f"{v['name']}.png"), a)
    ph = cv2.imread(str(PHOTO))
    assert ph is not None, f"cannot read {PHOTO}"
    if (ph.shape[1], ph.shape[0]) != FULL:
        print("note: the reference photograph is", ph.shape[1::-1], "and is compared at", FULL)
    print("head photos", NAMES, "at", FULL)
    ims = {}
    for v in HVIEWS:
        a = fit_into(rgba(path(v["file"])), (2048, 2048))
        cv2.imwrite(str(HAIR_PICS / f"{v['name']}.png"), a)
        ims[v["name"]] = a
    if ims:
        print("hair pictures", list(ims))
        for a, b, n in duplicates(ims):
            print(f"WARNING: hair pictures {a} and {b} are the same picture ({n} shared points); remove one from bust.json")
