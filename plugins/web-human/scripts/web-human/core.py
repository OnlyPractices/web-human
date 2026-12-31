"""Shared pieces: photos, perspective cameras, a numba z-buffer, texture lookup, face landmarks.
Axes: +x face, +y subject's left, +z up. The bust is 1 unit tall."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import atexit, json, sys, time, numpy as np, cv2, numba as nb
from .config import *

CENTER = np.array([0.05, 0.0, 0.69])  # head centre


def ref(i, k=1.0):
    im = cv2.imread(str(PHOTOS / f"{NAMES[i]}.png"))
    return cv2.resize(im, (int(W * k), int(H * k)), interpolation=cv2.INTER_AREA) if k != 2 else im


def raw():
    z = np.load(WK / "raw.npz")
    return z["p"].astype("f8"), z["f"], z["uv"]


def rot(yaw, pitch, roll):
    """World to camera (x right, y down, z forward); yaw = azimuth of the camera, + towards the subject's left."""
    y, p, r = np.radians([yaw, pitch, roll])
    d = np.array([np.cos(y) * np.cos(p), np.sin(y) * np.cos(p), np.sin(p)])
    z = -d
    x = np.array([-np.sin(y), np.cos(y), 0.0])
    v = np.cross(z, x)
    c, s = np.cos(r), np.sin(r)
    return np.array([c * x + s * v, -s * x + c * v, z])


# camera vector: yaw, pitch, roll (deg), tx, ty, log distance; focal f in image HEIGHTS
def project(p, cam, f, k=1.0):
    q = (p - CENTER) @ rot(*cam[:3]).T + np.array([cam[3], cam[4], np.exp(cam[5])])
    s = f * H * k
    return np.column_stack([q[:, 0] / q[:, 2] * s + W * k / 2 - 0.5, q[:, 1] / q[:, 2] * s + H * k / 2 - 0.5, q[:, 2]])


@nb.njit(cache=True, fastmath=True, nogil=True)
def _raster(x, f, w, h, ids, bc, dep):
    for t in range(len(f)):
        a, b, c = x[f[t, 0]], x[f[t, 1]], x[f[t, 2]]
        if a[2] <= 1e-3 or b[2] <= 1e-3 or c[2] <= 1e-3:
            continue
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if area == 0:
            continue
        x0 = max(0, int(np.ceil(min(a[0], b[0], c[0]))))
        x1 = min(w - 1, int(np.floor(max(a[0], b[0], c[0]))))
        y0 = max(0, int(np.ceil(min(a[1], b[1], c[1]))))
        y1 = min(h - 1, int(np.floor(max(a[1], b[1], c[1]))))
        for j in range(y0, y1 + 1):
            for i in range(x0, x1 + 1):
                w0 = ((b[0] - i) * (c[1] - j) - (b[1] - j) * (c[0] - i)) / area
                w1 = ((c[0] - i) * (a[1] - j) - (c[1] - j) * (a[0] - i)) / area
                w2 = 1 - w0 - w1
                if w0 < -1e-5 or w1 < -1e-5 or w2 < -1e-5:
                    continue
                z = 1 / (w0 / a[2] + w1 / b[2] + w2 / c[2])
                if z < dep[j, i]:
                    dep[j, i] = z
                    ids[j, i] = t
                    bc[j, i, 0] = w0 * z / a[2]
                    bc[j, i, 1] = w1 * z / b[2]
                    bc[j, i, 2] = w2 * z / c[2]


def raster(x, f, k=1.0, size=None):
    w, h = size or (int(W * k), int(H * k))
    ids = np.full((h, w), -1, "i4")
    bc = np.zeros((h, w, 3), "f4")
    dep = np.full((h, w), 1e9, "f4")
    _raster(x.astype("f8"), f.astype("i4"), w, h, ids, bc, dep)
    return ids, bc, dep


def sample(tex, uv):
    h, w = tex.shape[:2]
    m = np.stack([uv[..., 0] * w - 0.5, (1 - uv[..., 1]) * h - 0.5], -1).astype("f4")
    return cv2.remap(tex, m, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def tex_image(ids, bc, uv, tex, bg=255):
    im = sample(tex, (uv[ids] * bc[..., None]).sum(2)).astype("f4")
    im[ids < 0] = bg
    return im


def shade(p, f, uv, tex, cam, foc, k=1.0, bg=140):
    ids, bc, dep = raster(project(p, cam, foc, k), f, k)
    return tex_image(ids, bc, uv, tex, bg), ids, bc, dep


def lift(xy, ids, bc, p, f):
    """Surface points under pixels; NaN where the pixel misses the mesh."""
    ij = np.rint(xy).astype(int)
    h, w = ids.shape
    out = np.full((len(xy), p.shape[1]), np.nan)
    j = np.where((ij >= 0).all(1) & (ij[:, 0] < w) & (ij[:, 1] < h))[0]
    k = ids[ij[j, 1], ij[j, 0]]
    j = j[k >= 0]
    k = k[k >= 0]
    out[j] = (p[f[k]] * bc[ij[j, 1], ij[j, 0]][..., None]).sum(1)
    return out


def normals(p, f):
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    o = np.column_stack([np.bincount(f.ravel(), np.repeat(n[:, k], 3), len(p)) for k in range(3)])
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-20)


def clay(p, f, yaw, zoom=1.0, at=(0, 0, 0.69), size=(700, 840), pitch=0, N_=None):
    """Grey shaded view with raking light, close to orthographic. zoom 1 shows about 1.05 units of height."""
    global CENTER
    r = rot(yaw, pitch, 0)
    q = (p - np.array(at)) @ r.T + [0, 0, 40.0]
    s = zoom * size[1] / 1.05 * 40
    x = np.column_stack([q[:, 0] / q[:, 2] * s + size[0] / 2, q[:, 1] / q[:, 2] * s + size[1] / 2, q[:, 2]])
    ids, bc, _ = raster(x, f, size=size)
    n = normals(p, f) if N_ is None else N_
    m = (n[f[ids]] * bc[..., None]).sum(2) @ r.T
    m /= np.maximum(np.linalg.norm(m, axis=2, keepdims=True), 1e-9)
    L = lambda v: np.clip(m @ (np.array(v) / np.linalg.norm(v)), 0, 1)
    g = 45 + 130 * L([-0.75, -0.65, -0.45]) + 45 * L([0.8, -0.2, -0.6]) + 22 * L([0, 0, -1.0])
    g[ids < 0] = 25
    return np.repeat(np.clip(g, 0, 255).astype("u1")[..., None], 3, 2)


_lm = {}
atexit.register(lambda: [m.close() for m in _lm.values()])  # MediaPipe complains when it is closed later than this


def landmarks(bgr, conf=0.3):
    """478 MediaPipe points in pixel-centre coordinates, or None."""
    import mediapipe as mp

    v = mp.tasks.vision
    if conf not in _lm:
        _lm[conf] = v.FaceLandmarker.create_from_options(
            v.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
                min_face_detection_confidence=conf,
                min_face_presence_confidence=conf,
            )
        )
    im = np.ascontiguousarray(np.clip(bgr, 0, 255).astype("u1")[..., ::-1])
    r = _lm[conf].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=im))
    return np.array([[q.x * im.shape[1] - 0.5, q.y * im.shape[0] - 0.5] for q in r.face_landmarks[0]]) if r.face_landmarks else None


def label(im, t, s=0.8):
    im = im.copy()
    cv2.putText(im, t, (10, 28), 0, s, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, t, (10, 28), 0, s, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def sheet(ims, path, h=600, cols=4):
    ims = [
        cv2.resize(np.clip(a, 0, 255).astype("u1"), (int(a.shape[1] * h / a.shape[0]), h), interpolation=cv2.INTER_AREA)
        for a in ims
    ]
    while len(ims) % cols:
        ims.append(np.full_like(ims[0], 255))
    cv2.imwrite(str(path), np.vstack([np.hstack(ims[k : k + cols]) for k in range(0, len(ims), cols)]))


def pmap(fn, it, n=5):
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(fn, it))


_mk = {}


def subject_mask(i, k=1.0):
    """Foreground from the photo's own alpha channel."""
    if i not in _mk:
        _mk[i] = cv2.imread(str(PHOTOS / f"{NAMES[i]}.png"), cv2.IMREAD_UNCHANGED)[..., 3]
    return cv2.resize(_mk[i], (int(W * k), int(H * k)), interpolation=cv2.INTER_AREA) > 127
