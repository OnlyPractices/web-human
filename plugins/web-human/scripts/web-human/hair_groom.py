"""Strands from the solved maps. Guides (big and small locks) and strands grow from the scalp along the direction field to their own layer height; strands gather towards their guides near the tip;
lengths follow the cut read from the pictures; everything stays outside the skull, off the ears and inside the pictures' outlines.
"""

from .hair_base import *
from .hair_shell import basisT

rng = np.random.default_rng(11)
m = np.load(WK / "hair_maps.npz")
Z = np.load(WK / "hair_fit.npz")
Rs, H, T = m["Rs"].astype("f8"), m["H"].astype("f8"), m["T"].astype("f8")
FD, WD = m["fine"].astype("f8"), m["wide"].astype("f8")
CM, SK, COV = m["color"].astype("f8"), m["skin"].astype("f8"), m["cov"].astype("f8")
mm = 1 / MM
UNIT = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
MD = UNIT(np.stack([smooth(0.5 * FD[..., j] + 0.5 * WD[..., j], np.ones((NT, NA)), 1.5)[0] for j in range(3)], -1))
NRM = m["n"].astype("f8")


@nb.njit(cache=True)
def lk(M, a, t):
    x = (a + 180) * 2 - 0.5
    y = min(max(t * 2 - 0.5, 0.0), 358.99)
    i, j = int(np.floor(x)), int(y)
    u, v = x - i, y - j
    i0, i1 = i % 720, (i + 1) % 720
    return (M[j, i0] * (1 - u) + M[j, i1] * u) * (1 - v) + (M[j + 1, i0] * (1 - u) + M[j + 1, i1] * u) * v


@nb.njit(cache=True)
def lk3(M, a, t, o):
    x = (a + 180) * 2 - 0.5
    y = min(max(t * 2 - 0.5, 0.0), 358.99)
    i, j = int(np.floor(x)), int(y)
    u, v = x - i, y - j
    i0, i1 = i % 720, (i + 1) % 720
    for k in range(3):
        o[k] = (M[j, i0, k] * (1 - u) + M[j, i1, k] * u) * (1 - v) + (M[j + 1, i0, k] * (1 - u) + M[j + 1, i1, k] * u) * v


@nb.njit(cache=True)
def pol(p, C):
    d = p - C
    r = np.sqrt((d**2).sum())
    return np.degrees(np.arctan2(d[1], d[0])), np.degrees(np.arccos(min(max(d[2] / r, -1.0), 1.0))), r


@nb.njit(parallel=True, cache=True)
def grow(root, L, lam, rise, mixw, turn, lift, K, C, Rs, H, F, W):
    """One polyline of K points per root: step along the field on the shell of height lam*H, height rising over 'rise'; 'turn' rotates the heading, 'lift' raises the tip."""
    n = len(root)
    P = np.zeros((n, K, 3))
    for s in nb.prange(n):
        p = root[s].copy()
        P[s, 0] = p
        d1, d2 = np.zeros(3), np.zeros(3)
        prev = np.zeros(3)
        ds = L[s] / (K - 1)
        for k in range(1, K):
            u = k / (K - 1)
            a, t, r = pol(p, C)
            lk3(F, a, t, d1)
            lk3(W, a, t, d2)
            w = mixw[s]
            d = d1 * w + d2 * (1 - w)
            nn = (p - C) / r
            d = d - (d * nn).sum() * nn
            l = np.sqrt((d**2).sum())
            if l < 1e-6:
                d = prev.copy()
                l = np.sqrt((d**2).sum()) + 1e-9
            d /= l
            cs, sn = np.cos(turn[s]), np.sin(turn[s])
            cr = np.array([nn[1] * d[2] - nn[2] * d[1], nn[2] * d[0] - nn[0] * d[2], nn[0] * d[1] - nn[1] * d[0]])
            d = d * cs + cr * sn
            if k > 1:  # where two flows meet a strand keeps its own course and laps over the other
                pv = prev - (prev * nn).sum() * nn
                pv /= np.sqrt((pv**2).sum()) + 1e-9
                c_ = (d * pv).sum()
                wn = 0.55 * min(max((c_ + 0.05) / 0.75, 0.0), 1.0)
                d = wn * d + (1 - wn) * pv
                d /= np.sqrt((d**2).sum()) + 1e-9
            prev = d.copy()
            h1 = lam[s] * lk(H, a, t)
            x = min(u * L[s] / rise[s], 1.0)
            g = x * x * (3 - 2 * x)
            hcur = r - lk(Rs, a, t)
            q = p + d * ds
            a, t, r = pol(q, C)
            rs = lk(Rs, a, t)
            h1 = lam[s] * lk(H, a, t)
            ht = 0.0010 + h1 * g + lift[s] * max(u - 0.6, 0.0) / 0.4
            hn = hcur + min(max(ht - hcur, -0.5 * ds), 0.92 * ds)
            nn = (q - C) / r
            q = C + nn * (rs + max(hn, 0.0008))
            st = q - p
            l = np.sqrt((st**2).sum())
            p = p + st * (ds / l)
            a, t, r = pol(p, C)
            rs = lk(Rs, a, t)
            if r < rs + 0.0007:
                p = C + (p - C) / r * (rs + 0.0007)
            P[s, k] = p
    return P


def scalp_seeds(n, keep):
    """Random points on the scalp by area, accepted with probability keep(a, t)."""
    out = []
    got = 0
    while got < n:
        z = rng.uniform(-0.86, 1, n * 3)
        a = rng.uniform(-180, 180, n * 3)
        t = np.degrees(np.arccos(z))
        r = look(Rs, a, t)
        ok = rng.random(n * 3) < (r / 0.36) ** 2 * keep(a, t)
        p = cart(a[ok], t[ok], r[ok] - 0.0004)
        out.append(p)
        got += len(p)
    return np.vstack(out)[:n]


front = lambda a, t: ramp((58 - np.abs(a - 4)) / 26) * ramp((92 - t) / 18)
LEN = {**dict(top=70, fringe=85, side_low=10, side_high=40, strands=92000), **HAIR.get("cut_mm", {})}
smooth_border = basisT(AZ_) @ Z["tb"]  # the length follows the smooth border: a sideburn is not a reason for longer hair
Ts = lambda a: np.interp(a, np.r_[AZ_[-1] - 360, AZ_, AZ_[0] + 360], np.r_[smooth_border[-1], smooth_border, smooth_border[0]])
DIN = within(T)
Td = lambda a, t: look(DIN, a, t)


def length(a, t):
    """Cut length in mm: long on top and in the fringe, medium at the upper sides and back, short towards ears, sideburns and nape."""
    d = Ts(a) - t
    fr = front(a, t)
    top = ramp((62 - t) / 26)
    side = LEN["side_low"] + (LEN["side_high"] - LEN["side_low"]) * ramp((d - 10) / 38)
    L = side * (1 - top) + LEN["top"] * top
    L = L * (1 - fr) + (LEN["fringe"] - 5 + 10 * ramp((t - 25) / 30)) * fr
    sk = look(SK, a, t)
    return L * (1 - 0.25 * np.clip(sk * 1.6, 0, 1) * ramp((t - 98) / 10)) * (1 - 0.60 * temple(a, t, Td(a, t)))


def inside(a, t, pad=0.0):
    return Td(a, t) > -pad


CK = [
    (n, Z["cam_" + n], cv2.dilate(cv2.resize((pic(n, 1024)[..., 3] > 90).astype("u1"), (1024, 1024)), np.ones((9, 9), "u1")) > 0)
    for n in VN
]
HPZ = {}
for n, c, _ in CK:
    hp_, hf_ = light_head()
    HPZ[n] = raster(proj(hp_, c, 1024), hf_, size=(1024, 1024))[2]


def outside(p):
    """Share of the views that see a point and show no hair there."""
    a = np.zeros(len(p))
    b = np.zeros(len(p))
    d = UNIT(p - C0)
    for n, c, k in CK:
        x = proj(p, c, 1024)
        i, j = np.rint(x[:, 0]).astype(int), np.rint(x[:, 1]).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < 1024) & (j < 1024)
        ii, jj = i.clip(0, 1023), j.clip(0, 1023)
        see = x[:, 2] < HPZ[n][jj, ii] + 0.002
        cs = np.abs((d * UNIT(eye_of(c) - p)).sum(1))
        w = see * (1.0 if n != PHV else 2.0) * (0.3 + cs)
        a += w * (~(k[jj, ii] & ok))
        b += w
    return a / np.maximum(b, 1e-6)


if __name__ == "__main__":
    t0 = time.time()
    K = 18
    N_ = int(LEN["strands"])
    # hair has to rise through the shell before it can lie down; about three times the depth works, much less stands up and kinks
    fr = front(*np.meshgrid(AZ_, TH_))
    for name, on in (("fringe", fr > 0.7), ("top", (TH_[:, None] < 40) & (fr < 0.3))):
        deep = np.percentile(H[on & (DIN > 6)], 75) * MM
        print(f"{name}: shell {deep:.0f} mm deep, strands {LEN[name]:.0f} mm long")
        if LEN[name] < 2.3 * deep:
            print(f"WARNING hair.cut_mm.{name} is short for that depth, it will look frizzy; about {3 * deep:.0f} mm lies down")
    dens = (
        lambda a, t: inside(a, t, 2.2)
        * ramp((Td(a, t) + 2.2) / 6)
        * (1 - 0.75 * temple(a, t, Td(a, t)))
        * (1 - 0.15 * np.clip(look(SK, a, t) * 1.6, 0, 1) * ramp((t - 98) / 10))
        * (
            1
            + 0.9
            * np.exp(
                -((((a - Z["wh"][0] + 180) % 360 - 180) * np.sin(np.radians(Z["wh"][1])) / 13) ** 2) - ((t - Z["wh"][1]) / 13) ** 2
            )
        )
        / 1.9
    )

    def guides(n, jit):
        g = scalp_seeds(n, lambda a, t: inside(a, t, -1) * 1.0)
        a, t, _ = polar(g)
        L = length(a, t) * rng.normal(1, 0.13, n).clip(0.65, 1.35) * mm
        lam = 0.66 + 0.42 * rng.random(n) ** 0.75
        return g, L, lam, rng.normal(0, jit, n), np.abs(rng.normal(0, 1.3, n)) * mm

    B_, S_ = guides(700, 0.10 * GROOM["jitter"]), guides(4200, 0.15 * GROOM["jitter"])
    B_, S_ = [(g[0], g[1], g[2] * GROOM["layer"], *g[3:]) for g in (B_, S_)]  # layer heights as a share of the solved shell
    gB = grow(B_[0], B_[1], B_[2], np.maximum(0.42 * B_[1], 9 * mm), np.full(700, 0.45), B_[3], B_[4], K, C0, Rs, H, FD, MD)
    gS = grow(S_[0], S_[1], S_[2], np.maximum(0.40 * S_[1], 6 * mm), np.full(4200, 0.55), S_[3], S_[4], K, C0, Rs, H, FD, MD)
    # even cover: a trial set shows where strands flow apart and leave the scalp thin; more roots go there, fewer where they pile up
    tr = scalp_seeds(24000, dens)
    a, t, _ = polar(tr)
    Pt = grow(
        tr,
        length(a, t) * mm * 0.8,
        np.full(24000, 0.7),
        8 * mm * np.ones(24000),
        np.full(24000, 0.9),
        np.zeros(24000),
        np.zeros(24000),
        K,
        C0,
        Rs,
        H,
        FD,
        MD,
    )
    a, t, _ = polar(Pt.reshape(-1, 3))
    cnt = np.zeros((NT, NA))
    np.add.at(cnt, ((t * 2).astype(int).clip(0, NT - 1), ((a + 180) * 2).astype(int) % NA), 1.0)
    tg = (np.arange(NT) + 0.5) / 2
    ag = (np.arange(NA) + 0.5) / 2 - 180
    AG, TG = np.meshgrid(ag, tg)
    ok_ = inside(AG, TG, -4).astype("f8") * np.sin(np.radians(TG))
    cv_ = smooth(cnt / np.maximum(np.sin(np.radians(TG)), 0.05), ok_, 4.0)[0]
    med_ = np.median(cv_[(ok_ > 0) & (TG < 75)])
    NEED = np.clip((med_ / np.maximum(cv_, 1e-6)) ** 0.9, 0.65, 2.6)
    print("cover before p5/50/95", np.percentile(cv_[(ok_ > 0) & (TG < 75)] / med_, [5, 50, 95]).round(2))
    root = scalp_seeds(N_, lambda a, t: dens(a, t) * look(NEED, a, t) / 2.6)
    a, t, _ = polar(root)
    dB, iB = cKDTree(B_[0]).query(root)
    dS, iS = cKDTree(S_[0]).query(root)
    flat = (Td(a, t) < 12) & (front(a, t) < 0.5)
    under = rng.random(N_) < np.where(flat, 0.75, 0.30)
    lam = np.where(under, 0.12 + 0.38 * rng.random(N_), np.clip(S_[2][iS] / GROOM["layer"] + rng.normal(0, 0.13, N_), 0.35, 1.12))
    L = length(a, t) * mm * np.where(under, 0.45 + 0.45 * rng.random(N_), 0.78 + 0.30 * rng.random(N_))
    L = np.where(under, L, 0.45 * L + 0.55 * S_[1][iS] * rng.normal(1, 0.10, N_).clip(0.7, 1.2))
    fly = rng.random(N_) < 0.035
    lam = np.where(fly, 0.98 + 0.30 * rng.random(N_), lam)
    lam *= GROOM["layer"]
    turn = np.where(fly, rng.normal(0, 0.42, N_), rng.normal(0, 0.07, N_) + 0.5 * S_[3][iS])
    P = grow(
        root,
        L,
        lam,
        np.maximum(0.42 * L, 5 * mm),
        np.full(N_, 0.55),
        turn,
        np.where(fly, 7 * mm * rng.random(N_) ** 1.5 + 1 * mm, np.abs(rng.normal(0, 0.9, N_)) * mm),
        K,
        C0,
        Rs,
        H,
        FD,
        MD,
    )
    # gather towards the guides: same arc length along the guide, offset shrinking to the tip
    u = np.linspace(0, 1, K)[None, :, None]

    def gather(P, g, gL, idx, k):
        x = (u[..., 0] * (L / gL[idx])[:, None]).clip(0, 1) * (K - 1)
        i = np.minimum(x.astype(int), K - 2)
        w = (x - i)[..., None]
        q = g[idx[:, None], i] * (1 - w) + g[idx[:, None], i + 1] * w
        off = P - q
        s = k[:, None, None] * ramp((u - 0.12) / 0.80)
        return q + off * (1 - s)

    free = under | fly
    P = gather(P, gB, B_[1], iB, np.where(free, 0.0, 0.30) * (1 - ramp((dB * MM - 10) / 12)))
    P = gather(
        P,
        gS,
        S_[1],
        iS,
        np.where(fly, 0, np.where(under, 0.25, 0.80 + 0.18 * rng.random(N_) ** 0.7)) * (1 - ramp((dS * MM - 6) / 9)),
    )
    P[:, 0] = root
    for _ in range(int(GROOM["smooth"])):  # takes out the kink where a strand turns from rising to lying
        P[:, 1:-1] = 0.25 * P[:, :-2] + 0.5 * P[:, 1:-1] + 0.25 * P[:, 2:]
    q = P.reshape(-1, 3)
    a, t, r = polar(q)
    q = cart(a, t, np.maximum(r, look(Rs, a, t) + 0.0006))
    P = q.reshape(N_, K, 3)
    P[:, 0] = root
    # stop where the pictures show no hair
    a, t, _ = polar(P.reshape(-1, 3))
    bad = (outside(P.reshape(-1, 3)) > GROOM["trim"]).reshape(N_, K)
    bad &= ~(fly[:, None] & (front(a, t) * (t > 60) < 0.05).reshape(N_, K))
    bad[:, :2] = False
    stop = np.where(bad.any(1), bad.argmax(1), K)
    keep = stop >= 5
    print("strands cut at the outline", int((stop < K).sum()), "dropped", int((~keep).sum()))
    P, stop = P[keep], stop[keep]
    idx = np.linspace(0, 1, K)[None] * (stop[:, None] - 1)
    i = np.minimum(idx.astype(int), K - 2)
    w = (idx - i)[..., None]
    r_ = np.arange(len(P))[:, None]
    P = P[r_, i] * (1 - w) + P[r_, i + 1] * w
    ex = dict(lam=lam[keep], under=under[keep], fly=fly[keep], lock=iS[keep], block=iB[keep])
    a, t, r = polar(P.reshape(-1, 3))
    hh = (r - look(Rs, a, t)) * MM
    print(
        "strands", len(P), "height mm p50/95/max", np.percentile(hh, [50, 95, 100]).round(1), "inside skull", int((hh < -0.3).sum())
    )
    c = np.stack([look(CM[..., j], a, t) for j in range(3)], -1)
    np.savez(
        WK / "hair_strands.npz",
        P=P.astype("f4"),
        col=c.reshape(len(P), K, 3).astype("f4"),
        h=hh.reshape(len(P), K).astype("f4"),
        **ex
    )
    print(round(time.time() - t0, 1), "s")
