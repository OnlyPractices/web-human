"""The hair cut-out that was made from the reference photograph, registered onto it: gives the exact hair mask in photo pixels."""

from .hair_base import *

a = pic(PHV)
b = cv2.resize(cv2.imread(str(PHOTO)), FULL, interpolation=cv2.INTER_AREA)
S = cv2.SIFT_create(8000, contrastThreshold=0.01)
al = a[..., 3]
g = lambda x: cv2.cvtColor(x[..., :3], cv2.COLOR_BGR2GRAY)
ka, da = S.detectAndCompute(g(a), (al > 200).astype("u1"))
kb, db = S.detectAndCompute(g(b), None)
q = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.8 * n.distance]
A = np.array([ka[m.queryIdx].pt for m in q])
B = np.array([kb[m.trainIdx].pt for m in q])
M, ok = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=5, maxIters=20000)
ok = ok.ravel() > 0 if M is not None else np.zeros(1, bool)
if ok.sum() < 40:
    raise SystemExit(
        f'only {ok.sum()} shared points between hair picture {PHV} and the photograph: the view marked "photo" must be cut out of that photograph'
    )
e = np.linalg.norm(A @ M[:, :2].T + M[:, 2] - B, axis=1)[ok]
print(
    "inliers",
    ok.sum(),
    "of",
    len(q),
    "median px",
    np.median(e).round(2),
    "scale",
    np.hypot(M[0, 0], M[1, 0]).round(4),
    "rot",
    np.degrees(np.arctan2(M[1, 0], M[0, 0])).round(2),
    "shift",
    M[:, 2].round(1),
)
m = cv2.warpAffine(al, M, (b.shape[1], b.shape[0]), flags=cv2.INTER_AREA)
cv2.imwrite(str(WK / "photo_hair_mask.png"), m)
np.save(WK / "hair_to_photo.npy", M)
c = b.copy()
cv2.drawContours(c, cv2.findContours((m > 127).astype("u1"), 0, 1)[0], -1, (0, 0, 255), 3)
# the bust under the same camera, to see where the hair ends on the head
p, f, uv = head()
cam, foc = cam0()
x = project(p, cam, foc, 2)
ids, bc, _ = raster(x, f, 2)
cv2.drawContours(c, cv2.findContours((ids >= 0).astype("u1"), 0, 1)[0], -1, (255, 120, 0), 2)
cv2.imwrite(str(WK / "hair_mask.jpg"), cv2.resize(c, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
