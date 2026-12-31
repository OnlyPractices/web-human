"""Camera and head pose per photo. Landmark, ear, outline and dense-flow matches between a render of the current estimate
and the photo; all cameras and one shared focal length solved together by robust least squares."""

from .core import *
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
import threading

LOCK = threading.Lock()


def starts(y):
    return (0.6 * y, y) if abs(y) >= 12 else (y - 20, y + 20)  # first guesses for the azimuth of a face view


def ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def tilt(p):
    return p[:, 2] + 0.4 * p[:, 0]  # height above a plane that follows jaw line and nape


def neck(p):
    return 1 - ramp((tilt(p) - 0.36) / 0.11)  # 0 on the rigid head, 1 on the torso


def lms(im):
    with LOCK:
        return landmarks(im)


def norm_gray(im, m, s=12):
    g = cv2.cvtColor(np.clip(im, 0, 255).astype("u1"), cv2.COLOR_BGR2GRAY).astype("f4")
    m = m.astype("f4")
    w = cv2.GaussianBlur(m, (0, 0), s) + 1e-3
    mu = cv2.GaussianBlur(g * m, (0, 0), s) / w
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(((g - mu) * m) ** 2, (0, 0), s) / w, 0)) + 4
    return np.where(m > 0, np.clip((g - mu) / sd * 42 + 128, 0, 255), 128).astype("u1")


def dis_pair(a, b):
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    d.setFinestScale(1)
    return d.calc(a, b, None), d.calc(b, a, None)


def flow_pairs(ren, rm, pho, pm, step=9, reach=40):
    """Textured pixels whose render->photo flow survives the return trip."""
    a, b = norm_gray(ren, rm), norm_gray(pho, pm)
    F, B = dis_pair(a, b)
    yy, xx = np.mgrid[0:H:step, 0:W:step]
    x = np.column_stack([xx.ravel(), yy.ravel()])
    x = x[cv2.erode(rm.astype("u1"), np.ones((13, 13)))[x[:, 1], x[:, 0]] > 0]
    t = x + F[x[:, 1], x[:, 0]]
    back = cv2.remap(B, t.astype("f4")[None], None, cv2.INTER_LINEAR)[0]
    e = cv2.cornerMinEigenVal(a, 13)[x[:, 1], x[:, 0]]
    ok = (np.linalg.norm(t + back - x, axis=1) < 1.2) & (np.linalg.norm(t - x, axis=1) < reach) & (e > np.quantile(e, 0.5))
    return x[ok].astype(float), t[ok]


def contour(m):
    c = max(cv2.findContours(m.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float)
    c = c[(c[:, 0] > 2) & (c[:, 0] < W - 3) & (c[:, 1] < H - 3)]
    q = gaussian_filter1d(c, 2.5, axis=0, mode="nearest")
    t = np.gradient(q, axis=0)
    n = np.column_stack([t[:, 1], -t[:, 0]])
    return q, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)


def canonical(p, f, uv, tex, foc=12.0):
    """3D landmark positions on the mesh: median over renders where each point is well inside the visible face."""
    acc = [[] for _ in range(478)]

    def one(y):
        im, ids, bc, _ = shade(p, f, uv, tex, [y, 0, 0, 0, 0.10, np.log(foc * 1.05)], foc)
        return y, lms(im), ids, bc

    for y, L, ids, bc in pmap(one, range(-50, 51, 10), 4):
        if L is None:
            continue
        q = lift(L, ids, bc, p, f)
        inner = cv2.erode((ids >= 0).astype("u1"), np.ones((11, 11)))
        side = L[:, 0] - L[1, 0]
        for k in range(478):
            i, j = np.rint(L[k]).astype(int)
            if np.isfinite(q[k, 0]) and inner[j, i] and (abs(y) < 25 or side[k] * np.sign(y) > 0):
                acc[k].append(q[k])
    return np.array([np.median(a, 0) if len(a) else [np.nan] * 3 for a in acc])


def ear_vertices(p, s):
    return (p[:, 1] * s > 0.195) & (p[:, 2] > 0.55) & (p[:, 2] < 0.74) & (p[:, 0] > -0.09) & (p[:, 0] < 0.10)


def ear_pairs(im, ids, bc, pho, pm, p, f, cam, foc, reach=(80, 35), step=6):
    """Ear patch of the render located in the photo by normalised correlation, then refined with local flow."""
    s = np.sign(np.sin(np.radians(cam[0]))) or 1
    x = project(p[ear_vertices(p, s)][::15], cam, foc)[:, :2]
    x0, y0 = np.maximum(np.floor(x.min(0)).astype(int) - 8, 0)
    x1, y1 = np.ceil(x.max(0)).astype(int) + 8
    a, b = norm_gray(im, ids >= 0, 16), norm_gray(pho, pm, 16)
    X0, Y0, X1, Y1 = max(0, x0 - reach[0]), max(0, y0 - reach[1]), min(W, x1 + reach[0]), min(H, y1 + reach[1])
    T = a[y0:y1, x0:x1].copy()
    best = None
    for k in (0.85, 0.95, 1.05, 1.15):
        r = cv2.matchTemplate(b[Y0:Y1, X0:X1], cv2.resize(T, None, fx=k, fy=1), cv2.TM_CCOEFF_NORMED)
        _, v, _, at = cv2.minMaxLoc(r)
        if best is None or v > best[0]:
            best = (v, k, X0 + at[0], Y0 + at[1])
    v, k, ox, oy = best
    w = cv2.warpAffine(
        b, np.array([[k, 0, ox], [0, 1, oy]], "f4"), (T.shape[1], T.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    F, B = dis_pair(T, w)
    yy, xx = np.mgrid[6 : T.shape[0] - 6 : step, 6 : T.shape[1] - 6 : step]
    q = np.column_stack([xx.ravel(), yy.ravel()])
    t = q + F[q[:, 1], q[:, 0]]
    ok = np.linalg.norm(t + cv2.remap(B, t.astype("f4")[None], None, cv2.INTER_LINEAR)[0] - q, axis=1) < 1.5
    q, t = q[ok], t[ok]
    return (q + [x0, y0]).astype(float), t * [k, 1] + [ox, oy], v, np.array([ox - x0, oy - y0])


def edge_pairs(ids, bc, attr, f, photo, gate, step=4):
    """Outline pixels of the render with the nearest photo outline point of matching direction. attr columns: position, neck weight."""
    c, n = contour(ids >= 0)
    c, n = c[::step], n[::step]
    A = lift(np.rint(c - 1.2 * n * np.sign((n * (c - c.mean(0))).sum(1, keepdims=True))), ids, bc, attr, f)
    ok = np.isfinite(A[:, 0])
    A, c, n = A[ok], c[ok], n[ok]
    pc, pn, tree = photo
    d, j = tree.query(c)
    ok = (d < gate) & (abs((pn[j] * n).sum(1)) > 0.75)
    return A[ok], pc[j[ok]], pn[j[ok]]


class Photos:
    def __init__(s):
        s.im = pmap(ref, range(NV))
        s.m = pmap(subject_mask, range(NV))
        s.L = [landmarks(a) if i in FACE else None for i, a in enumerate(s.im)]
        c = [contour(m) for m in s.m]
        s.c = [(a, b, cKDTree(a)) for a, b in c]


def solve(p, f, uv, tex, iters=6, foc=3.2, log=print):
    X = Photos()
    foc0 = foc
    can = canonical(p, f, uv, tex)
    np.save(WK / "canonical0.npy", can)
    att = np.column_stack([p, neck(p)])
    cams = np.zeros((NV, 6))
    fin = np.isfinite(can[:, 0])
    log("canonical landmarks", fin.sum())
    for i in FACE:
        L = X.L[i]
        best = None
        for y0 in starts(YAWS[i]):
            c0 = np.array([y0, 0, 0, 0, 0.1, np.log(foc)], float)
            w = np.where((L[:, 0] - L[1, 0]) * np.sign(y0) > -8, 1.0, 0.1)[fin]
            r = least_squares(
                lambda c: ((project(can[fin], c, foc)[:, :2] - L[fin]) * w[:, None]).ravel(),
                c0,
                loss="soft_l1",
                f_scale=4,
                x_scale=[10, 10, 10, 0.1, 0.1, 0.1],
            )
            if best is None or r.cost < best.cost:
                best = r
        cams[i] = best.x
        log(
            NAMES[i],
            "PnP yaw/pitch/roll",
            best.x[:3].round(1),
            "median px",
            np.median(np.linalg.norm(project(can[fin], best.x, foc)[:, :2] - L[fin], axis=1)).round(2),
        )
    d0 = np.median(cams[FACE, 5])

    def scan(i):  # rear views: head box, then outline with near-level cameras, keep the azimuth where outline and ear agree best
        best = None
        cy = X.c[i][0]
        top = cy[:, 1].min()
        band = lambda q, t, d: q[(q[:, 1] > t + 0.10 * d) & (q[:, 1] < t + 0.38 * d)]  # skull above the ears
        for y in (
            np.arange(max(abs(YAWS[i]) - 39, 90), min(abs(YAWS[i]) + 22, 172), 6) * REAR[i] if REAR[i] else np.arange(172, 189, 4)
        ):
            c = np.array([y, 0, 0, 0, 0.1, d0], float)
            for k in range(3):
                q = contour(raster(project(p, c, foc), f)[0] >= 0)[0]
                t = q[:, 1].min()
                h = 900.0
                A, B = band(q, t, h), band(cy, top, h)
                z = np.exp(c[5])
                c[3] += (np.median([B[:, 0].min(), B[:, 0].max()]) - np.median([A[:, 0].min(), A[:, 0].max()])) * z / (foc * H)
                c[4] += (top - t) * z / (foc * H)
            for k in range(6):
                ids, bc, _ = raster(project(p, c, foc), f)
                A, q, n = edge_pairs(ids, bc, att, f, X.c[i], 60 if k < 3 else 25, 8)
                h = A[:, 3] < 0.05
                P, q, n = A[h, :3], q[h], n[h]
                c = np.r_[
                    c[0],
                    least_squares(
                        lambda v: np.r_[((project(P, np.r_[c[0], v], foc)[:, :2] - q) * n).sum(1), v[:2] * 20, (v[4] - d0) * 300],
                        c[1:],
                        loss="soft_l1",
                        f_scale=5,
                        x_scale=[10, 10, 0.1, 0.1, 0.1],
                    ).x,
                ]
                c[1:3] = np.clip(c[1:3], -4, 4)
            r = np.abs(((project(P, c, foc)[:, :2] - q) * n).sum(1))
            s = np.sqrt(np.mean(np.minimum(r, 20) ** 2))
            t = ""
            if REAR[i]:
                im, ids, bc, _ = shade(p, f, uv, tex, c, foc)
                *_, v, off = ear_pairs(im, ids, bc, X.im[i], X.m[i], p, f, c, foc)
                s += np.hypot(*off) * 0.25 + 20 * (1 - v)
                t = f"ear corr {v:.2f} offset {off}"
            if best is None or s < best[0]:
                best = (s, c, t)
        return i, best

    for i, b in pmap(scan, REAR, 3):
        cams[i] = b[1]
        log(NAMES[i], "scan", b[1][:3].round(1), "score", round(b[0], 2), b[2])

    def gather(i, it):
        im, ids, bc, _ = shade(p, f, uv, tex, cams[i], foc)
        out = []

        def add(kind, xy, t, w):
            A = lift(xy, ids, bc, att, f)
            ok = np.isfinite(A[:, 0]) & (A[:, 3] < 0.02)
            out.append((kind, A[ok, :3], t[ok], None, w)) if ok.sum() > 5 else None

        if X.L[i] is not None:
            La = lms(im)
            if La is not None:
                inner = cv2.erode((ids >= 0).astype("u1"), np.ones((5, 5)))
                ij = np.clip(np.rint(La).astype(int), 0, [W - 1, H - 1])
                ok = inner[ij[:, 1], ij[:, 0]] > 0
                if abs(cams[i][0]) > 30:
                    ok &= (La[:, 0] - La[1, 0]) * np.sign(cams[i][0]) > -4
                ok[468:] = 0
                add("lm", La[ok], X.L[i][ok], 1.0)  # irises follow the gaze, not the head
        if REAR.get(i, 1):
            q, t, v, off = ear_pairs(im, ids, bc, X.im[i], X.m[i], p, f, cams[i], foc, (70, 30) if it < 2 else (25, 18))
            if v > 0.35:
                add("ear", q, t, 0.8 if i in FACE else 1.3)
        A, q, n = edge_pairs(ids, bc, att, f, X.c[i], max(10, 40 - 8 * it))
        h = A[:, 3] < 0.05
        out.append(("edge", A[h, :3], q[h], n[h], 0.8))
        if it:
            x, t = flow_pairs(im, ids >= 0, X.im[i], X.m[i], reach=30)
            add("flow", x, t, 0.7 if i in FACE else 1.0)
        return out

    for it in range(iters):
        data = pmap(lambda i: gather(i, it), range(NV))

        def res(v):
            fo = np.exp(v[-1])
            r = [np.array([(v[-1] - np.log(foc0)) * 3])]
            for i in range(NV):
                c = v[6 * i : 6 * i + 6]
                for kind, P, q, n, w in data[i]:
                    e = project(P, c, fo)[:, :2] - q
                    e = (e * n).sum(1) if n is not None else e.ravel()
                    r.append(e * w * np.sqrt(250 / max(len(P), 40)))
                r.append(c[1:3] * (3 if i in FACE else 12))
            return np.concatenate(r)

        from scipy.sparse import lil_matrix

        rows = [1]
        [rows.extend([len(P) * (1 if n is not None else 2) for _, P, _, n, _ in data[i]] + [2]) for i in range(NV)]
        S = lil_matrix((sum(rows), 6 * NV + 1), dtype=int)
        S[:, -1] = 1
        o = 1
        for i in range(NV):
            k = sum(len(P) * (1 if n is not None else 2) for _, P, _, n, _ in data[i]) + 2
            S[o : o + k, 6 * i : 6 * i + 6] = 1
            o += k
        sol = least_squares(
            res,
            np.r_[cams.ravel(), np.log(foc)],
            loss="soft_l1",
            f_scale=3,
            x_scale=np.r_[np.tile([10, 10, 10, 0.1, 0.1, 0.1], NV), 0.3],
            jac_sparsity=S,
            max_nfev=20,
        )
        cams, foc = sol.x[:-1].reshape(NV, 6), float(np.exp(sol.x[-1]))
        log(f"-- round {it}  focal {foc:.3f} heights  cost {sol.cost:.0f}", flush=True)
    q = {}
    for i in range(NV):
        q[NAMES[i]] = {"yaw_pitch_roll": cams[i][:3].round(2).tolist()}
        for kind, P, t, n, w in data[i]:
            e = project(P, cams[i], foc)[:, :2] - t
            e = np.abs((e * n).sum(1)) if n is not None else np.linalg.norm(e, axis=1)
            q[NAMES[i]][kind] = [round(float(np.median(e)), 2), len(P)]
        log(NAMES[i], q[NAMES[i]])
    return cams, foc, q


def overlay(p, f, uv, tex, cams, foc, path, verts=None):
    def one(i):
        im, ids, *_ = shade(verts(i) if verts else p, f, uv, tex, cams[i], foc)
        b = cv2.addWeighted(ref(i), 0.5, im.astype("u1"), 0.5, 0)
        for m, c in ((ids >= 0, (255, 60, 0)), (subject_mask(i), (0, 200, 0))):
            cv2.drawContours(b, cv2.findContours(m.astype("u1"), 0, 1)[0], -1, c, 2)
        return label(b, f"{NAMES[i]} {cams[i][0]:.0f} deg", 1.1)

    sheet(pmap(one, range(NV)), path, 620, 6)


if __name__ == "__main__":
    t = time.time()
    p, f, uv = raw()
    tex = cv2.imread(str(LIT))
    cams, foc, q = solve(p, f, uv, tex)
    np.savez(WK / "pose0.npz", cams=cams, foc=foc)
    (WK / "pose0.json").write_text(json.dumps(q, indent=1))
    overlay(p, f, uv, tex, cams, foc, WK / "pose0.jpg")
    print(round(time.time() - t, 1), "s")
