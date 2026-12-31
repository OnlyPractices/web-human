"""First cameras of the hair pictures: outline search against a plain starting shell of hair, with the head as occluder.
The shell is a generic short haircut (thickness by polar angle, border over forehead, ears and nape); the joint solve reshapes it afterwards.
"""

from scipy.optimize import minimize
from .hair_base import *

Rs, _ = scalp()
A0, T0 = np.meshgrid(AZ_, TH_)
START = {**dict(top=38, side=16, nape=9), **HAIR.get("start_mm", {})}  # thickness of the starting shell, mm
hgt = np.interp(T0, [0, 45, 85, 135], [START["top"], START["top"], START["side"], START["nape"]])
# polar angle of the hairline, from forehead to nape
border = np.interp(np.abs(AZ_), [0, 35, 52, 66, 80, 100, 116, 140, 180], [58, 60, 74, 98, 100, 101, 128, 137, 138])
fade = ramp((border[None] - T0) / 10)
H_ = np.maximum(hgt * fade, 1.0) / MM
on = T0 < border[None]
H_ = np.where(on, H_, 0)
np.savez(WK / "hair_start.npz", H=H_, on=on, Rs=Rs)
P, f = grid_mesh(Rs + H_, on)
print("starting shell", len(P), len(f))
N_ = 256


def iou(c, m):
    v = render_mask(P, f, c, N_)[0]
    return (v & m).sum() / max((v | m).sum(), 1)


def box(m):
    y, x = np.nonzero(m)
    return np.array([x.min(), x.max(), y.min(), y.max()])


def solve(j):
    n, yaws = j
    m = hmask(n, N_)
    bm = box(m)
    best = (-1, None)
    for y in yaws:
        for pt in (-4, 8, 20):
            c = np.array([y, pt, 0, 0.5, 0.5, np.log(1.3)], float)
            for _ in range(3):
                v = render_mask(P, f, c, N_)[0]
                if v.sum() < 50:
                    break
                bv = box(v)
                s = np.sqrt((bm[1] - bm[0]) * (bm[3] - bm[2]) / ((bv[1] - bv[0]) * (bv[3] - bv[2])))
                c[5] += np.log(s)
                v = render_mask(P, f, c, N_)[0]
                bv = box(v)
                c[3] += ((bm[0] + bm[1]) - (bv[0] + bv[1])) / 2 / N_
                c[4] += ((bm[2] + bm[3]) - (bv[2] + bv[3])) / 2 / N_
            s = iou(c, m)
            if s > best[0] - 0.05:
                r = minimize(
                    lambda x: -iou(np.r_[x[0] * 10, x[1] * 10, x[2] * 10, x[3] / 10, x[4] / 10, x[5] / 5], m),
                    np.r_[c[0] / 10, c[1] / 10, c[2] / 10, c[3] * 10, c[4] * 10, c[5] * 5],
                    method="Nelder-Mead",
                    options=dict(maxfev=130, initial_simplex=None),
                )
                x = r.x
                if -r.fun > best[0]:
                    best = (-r.fun, np.r_[x[0] * 10, x[1] * 10, x[2] * 10, x[3] / 10, x[4] / 10, x[5] / 5])
    return n, best


# drawn 'side views' are often turned less than their name says
J = [(n, (float(cam0()[0][0]),) if n == PHV else tuple(HYAW[n] + d for d in (-26, -13, 0, 10))) for n in VN]
t0 = time.time()
R = dict(pmap(solve, J, 8))
print(round(time.time() - t0, 1), "s")
[
    print(n, "IoU", round(float(R[n][0]), 3), "yaw/pitch/roll", R[n][1][:3].round(1), "scale", np.exp(R[n][1][5]).round(3))
    for n in VN
]
np.savez(WK / "hair_cams0.npz", **{n: R[n][1] for n in VN})
ims = []
for n in VN:
    c = R[n][1]
    a = pic(n, 512)
    v = render_mask(P, f, c, 512)[0]
    im = (a[..., :3] * (a[..., 3:] / 255.0) + 50 * (1 - a[..., 3:] / 255.0)).astype("u1")
    hp_, hf_ = light_head()
    o = raster(proj(hp_, c, 512), hf_, size=(512, 512))[2] < 1e8
    [
        cv2.drawContours(im, cv2.findContours(x.astype("u1"), 0, 1)[0], -1, col, 1)
        for x, col in ((o, (255, 160, 60)), (v, (0, 255, 0)))
    ]
    ims.append(label(im, f"{n} yaw {c[0]:.0f} pitch {c[1]:.0f} IoU {R[n][0]:.2f}", 0.6))
sheet(ims, WK / "hair_cams0.jpg", 512, 4)
