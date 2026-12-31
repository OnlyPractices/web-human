"""Photo and render side by side for all fitted cameras, tagged, with PSNR and SSIM over the head"""

from .fit import *
from PIL import Image, ImageDraw, ImageFont


def font(s):
    return ImageFont.load_default(s)


def head_mask(i, p, z, f):
    """Rigid head only (jaw line and nape upwards), where photo and render both show the subject."""
    ids, bc, _ = raster(project(bend(p, z["s"].astype("f8"), z["tor"][i]), z["cams"][i], float(z["foc"]), 2), f, 2)
    q = (p[f[np.maximum(ids, 0)]] * bc[..., None]).sum(2)
    return (ids >= 0) & subject_mask(i, 2) & (q[..., 2] + 0.4 * q[..., 0] > 0.47)


def scores(a, b, m):
    """PSNR over the RGB pixels in the mask; SSIM (Gaussian window, sigma 1.5, K 0.01/0.03, mean of the three channels) over windows that lie inside it."""
    a, b = a.astype("f8"), b.astype("f8")
    psnr = 10 * np.log10(255**2 / ((a - b)[m] ** 2).mean())
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, c = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    s = ((2 * ma * mb + 6.5025) * (2 * c + 58.5225)) / ((ma * ma + mb * mb + 6.5025) * (va + vb + 58.5225))
    return float(psnr), float(s[cv2.erode(m.astype("u1"), np.ones((11, 11), "u1")) > 0].mean())


def render(i, p, s, z, f, uv, tex):
    """Unlit texture through the fitted camera at photo size, 2x supersampled, over the photo's own backdrop colour."""
    im, ids, *_ = shade(bend(p, s, z["tor"][i]), f, uv, tex, z["cams"][i], float(z["foc"]), 4.0)
    a = cv2.imread(str(PHOTOS / f"{NAMES[i]}.png"))
    m = cv2.resize((ids >= 0).astype("f4"), (2 * W, 2 * H), interpolation=cv2.INTER_AREA)[..., None]
    bg = np.median(np.concatenate([a[:200, :200].reshape(-1, 3), a[:200, -200:].reshape(-1, 3)]), 0)
    im[ids < 0] = 0
    im = cv2.resize(im, (2 * W, 2 * H), interpolation=cv2.INTER_AREA)
    return a, np.clip(im + (1 - m) * bg, 0, 255).astype("u1"), m[..., 0] > 0.5


if __name__ == "__main__":
    z = dict(np.load(WK / "fit_high.npz"))
    tx = str(MAPS / "BaseColor_Lit_4K.png")
    out = COMPARE / "head_vs_photos.png"
    _, f, uv = raw()
    p, s, tex = z["p"].astype("f8"), z["s"].astype("f8"), cv2.imread(tx)
    R = pmap(lambda i: render(i, p, s, z, f, uv, tex), range(NV), 3)
    num = True
    Q = pmap(lambda i: scores(R[i][0], R[i][1], head_mask(i, p, z, f)), range(NV), 4)
    w, h, g, top, cap = 480, 640, 8, 150 if num else 96, 46
    cols = 3
    X = 2 * w + g
    rows = -(-NV // cols)
    im = Image.new("RGB", (cols * X + (cols + 1) * 28, top + rows * (h + cap + 20) + 16), "#f4f3f0")
    d = ImageDraw.Draw(im)
    d.text((28, 26), "Photo and render", font=font(38), fill="#1f2328")
    if num:
        d.text(
            (28, 84),
            f"Head area only (above jaw line and nape), photo resolution, RGB. Mean PSNR {np.mean([q[0] for q in Q]):.2f} dB, SSIM {np.mean([q[1] for q in Q]):.2f}",
            font=font(25),
            fill="#4a5058",
        )
        print(*[f"{NAMES[i]} PSNR {q[0]:.2f} SSIM {q[1]:.2f}" for i, q in enumerate(Q)], sep="\n")
        print("mean", *np.mean(Q, 0).round(2))
        csvf = open(COMPARE / "head_scores.csv", "w")
        csvf.write(
            "view,psnr_db,ssim\n"
            + "".join(f"{NAMES[i]},{q[0]:.2f},{q[1]:.2f}\n" for i, q in enumerate(Q))
            + f"mean,{np.mean([q[0] for q in Q]):.2f},{np.mean([q[1] for q in Q]):.2f}\n"
        )
        csvf.close()
    for i, (a, b, m) in enumerate(R):
        x, y = 28 + (i % cols) * (X + 28), top + (i // cols) * (h + cap + 20)
        d.text((x, y + 4), f'{NAMES[i]}    camera {z["cams"][i][0]:.0f} deg', font=font(26), fill="#1f2328")
        if num:
            t = f"PSNR {Q[i][0]:.2f} dB    SSIM {Q[i][1]:.2f}"
            d.text((x + X - d.textlength(t, font=font(26)), y + 4), t, font=font(26), fill="#8a3a0c")
        for k, (v, t, c) in enumerate(((a, "photo", "#2563a8"), (b, "render", "#b4531a"))):
            q = x + k * (w + g)
            im.paste(Image.fromarray(v[..., ::-1]).resize((w, h), Image.LANCZOS), (q, y + cap))
            L = d.textlength(t, font=font(26))
            d.rounded_rectangle((q + 10, y + cap + 10, q + 34 + L, y + cap + 52), 8, fill=c)
            d.text((q + 22, y + cap + 13), t, font=font(26), fill="white")
        cv2.imwrite(str(RENDERS / f"lit_{NAMES[i]}.png"), b)
    im.save(out)
    print(im.size)
