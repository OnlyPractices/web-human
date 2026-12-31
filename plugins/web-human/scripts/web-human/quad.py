"""Quad reduction with dense eyes. `space` magnifies eyes, lips, nose and ears before QuadriFlow, so an even remesh there becomes a fine one here;
`back` returns the quads to the real shape and settles them on the high surface."""

from .surface import *


def push(p, spots):
    """Radial magnification round points. One push stays free of folds for strengths below 2.2; stronger ones are made of several."""
    out = p.copy()
    for c, r, k in spots:
        d = p - c
        out += k * np.exp(-((d * d).sum(1)) / r**2)[:, None] * d
    return out


def magnify(p):
    L = landmarks3d()
    eyes = np.array([L[EYES[0]].mean(0), L[EYES[1]].mean(0)])
    ears = [(np.array([0.0, s * 0.21, 0.64]), 0.085, 0.7) for s in (-1, 1)]
    first = [(c, 0.055, 1.3) for c in eyes] + [(L[LIPO[0]].mean(0), 0.060, 1.1), (L[NOST[0]].mean(0), 0.045, 0.7)] + ears
    out, at = push(p, first), push(eyes, first)
    out = push(out, [(c, 0.105, 0.9) for c in at])
    cloth = ramp((0.40 - tilt(p)) / 0.30)[:, None]
    pivot = np.array([-0.02, 0, 0.42])
    return pivot + (out - pivot) * (1 - 0.22 * cloth)  # cloth is shrunk: fewer quads


if __name__ == "__main__":
    z = np.load(WK / "mid.npz")
    p, f = z["p"].astype("f8"), z["f"]
    w = magnify(p)
    if sys.argv[1] == "space":
        np.savez(WK / "quad_space.npz", w=w, f=f)
        a = np.linalg.norm(np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]]), axis=1)
        b = np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1)
        print("area magnification p1/p50/p99", np.percentile(a / np.maximum(b, 1e-12), [1, 50, 99]).round(2))
    else:
        r = np.load(WK / "quad_raw.npz")
        q = r["q"]
        fi, bw, _ = closest(r["w"].astype("f8"), w, f, 12)
        x = (p[f[fi]] * bw[..., None]).sum(1)
        P, F = surface()
        G = graph(tris(q), len(x))
        L = landmarks3d()
        lid = near(x, curve(L, EYES), 1.5, 5)[:, None]
        for _ in range(6):  # relax along the surface, lids held
            y = x + 0.5 * (1 - lid) * (G @ x - x)
            fi, bw, _ = closest(y, P, F, 10)
            x = (P[F[fi]] * bw[..., None]).sum(1)
        np.savez(WK / "quad.npz", p=x.astype("f4"), q=q)
        print(audit(x, q))
        for s in (0, 1):
            print("quads within 20 mm of eye", s, int((np.linalg.norm(x[q].mean(1) - L[EYES[s]].mean(0), axis=1) < 0.05).sum()))
        S = P[::25]
        k = (S[:, 0] > 0.1) & (S[:, 2] > 0.38)
        d = closest(S[k], x, tris(q), 12)[2] * MM
        print("distance to the high face, mm: mean", d.mean().round(3), "p99", np.percentile(d, 99).round(3))
