"""Stills over the photo's own backdrop, an overview sheet, and hair scores against every hair picture.

Outline overlap comes from the alpha of renders under plain white light. PSNR and SSIM count only where both show hair, after one colour gain for all views,
because the studio light of the pictures is unknown. Single strands never coincide, so SSIM stays low even for a good match: compare versions, not absolutes.
"""

import shutil

from PIL import Image, ImageDraw

from .compare import font, scores
from .fair import *
from .light_fit import lin

STILLS = CFG.get("render", {}).get("stills", ["photo", "Left_3-4", "Left", "Right", "Back_left", "Back"])


def backdrop(name, w, h):
    g = cv2.imread(str(MAPS / "Backdrop.png")).astype("f4")
    if name != "photo":
        g = cv2.GaussianBlur(cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), 16)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)


def compose(name, tag):
    b = cv2.imread(str(RENDERS / f"{tag}_{name}.png"), -1).astype("f4")
    a = b[..., 3:] / 255
    return np.clip(b[..., :3] * a + backdrop(name, b.shape[1], b.shape[0]) * (1 - a), 0, 255).astype("u1")


def tagged(sheet_, d, im, box, text, col):
    x, y, w, h = box
    im = Image.fromarray(im[..., ::-1])
    s = max(w / im.width, h / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    left = (im.width - w) // 2
    sheet_.paste(im.crop((left, 0, left + w, h)), (x, y))
    L = d.textlength(text, font=font(24))
    d.rounded_rectangle((x + 10, y + 10, x + 34 + L, y + 48), 8, fill=col)
    d.text((x + 22, y + 14), text, font=font(24), fill="white")


def overview():
    out = RENDERS / "final"
    out.mkdir(exist_ok=True)
    have = [n for n in STILLS if (RENDERS / f"final_{n}.png").exists()]
    ims = [("photo", cv2.imread(str(PHOTO)), "#2563a8")]
    for n in have:
        c = compose(n, "final")
        cv2.imwrite(str(out / f"{n}.png"), c)
        ims.append(("render, photo view" if n == "photo" else n.replace("_", " "), c, "#b4531a"))
    w, h, cols = 700, 933, 3
    rows = -(-len(ims) // cols)
    s = Image.new("RGB", (cols * (w + 16) + 16, rows * (h + 16) + 16), "#f4f3f0")
    d = ImageDraw.Draw(s)
    for k, (t, im, c) in enumerate(ims):
        tagged(s, d, im, (16 + k % cols * (w + 16), 16 + k // cols * (h + 16), w, h), t, c)
    s.save(D / "preview.png")
    print("stills", have, "-> renders/final, preview.png")


def hair_scores(tag="hair"):
    """Scores for the renders in work/pair/<tag>_<view>.png; keep a copy under another tag to compare versions."""
    files = {n: WK / "pair" / f"{tag}_{n}.png" for n in VN}
    if not VN or not all(p.exists() for p in files.values()):
        return None
    enc = lambda c: np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)
    ref_ = {n: cv2.resize(cv2.imread(str(HAIR_PICS / f"{n}.png"), -1), (1024, 1024), interpolation=cv2.INTER_AREA) for n in VN}
    ren = {n: cv2.imread(str(files[n]), -1) for n in VN}
    both = {n: (ref_[n][..., 3] > 127) & (ren[n][..., 3] > 127) for n in VN}
    X = np.vstack([lin(ren[n][..., :3][both[n]] / 255.0) for n in VN])
    Y = np.vstack([lin(ref_[n][..., :3][both[n]] / 255.0) for n in VN])
    g = (X * Y).sum(0) / (X * X).sum(0)
    out = {}
    for n in VN:
        q = np.clip(enc(lin(ren[n][..., :3] / 255.0) * g), 0, 1) * 255
        either = (ref_[n][..., 3] > 127) | (ren[n][..., 3] > 127)
        out[n] = (both[n].sum() / either.sum(), *scores(ref_[n][..., :3], q, both[n]), ref_[n], np.dstack([q, ren[n][..., 3]]))
    return out


def hair_sheet():
    now = hair_scores()
    if now is None:
        return
    old = hair_scores("previous")
    Z = np.load(WK / "hair_fit.npz")
    mean = lambda r: np.mean([v[:3] for v in r.values()], 0)
    with open(COMPARE / "hair_scores.csv", "w") as f:
        f.write("version,view,camera_deg,outline_iou,psnr_db,ssim\n")
        for t, r in (("previous", old), ("current", now)):
            for n, v in (r or {}).items():
                f.write(f"{t},{n},{float(Z['cam_' + n][0]):.1f},{v[0]:.3f},{v[1]:.2f},{v[2]:.2f}\n")
    for t, r in (("previous", old), ("current", now)):
        if r:
            print("hair", t, "mean outline IoU / PSNR / SSIM", mean(r).round(3))
    w, k = 400, 3 if old else 2
    X_ = k * w + (k - 1) * 6
    s = Image.new("RGB", (2 * X_ + 72, 110 + -(-len(VN) // 2) * (w + 62)), "#f4f3f0")
    d = ImageDraw.Draw(s)
    m = mean(now)
    d.text((24, 16), "Hair: reference picture and render", font=font(34), fill="#1f2328")
    d.text(
        (24, 66),
        f"mean outline IoU {m[0]:.2f}, PSNR {m[1]:.2f} dB, SSIM {m[2]:.2f} (hair both show)",
        font=font(20),
        fill="#4a5058",
    )
    dark = lambda v: (v[..., :3] * (v[..., 3:] / 255.0) + 58 * (1 - v[..., 3:] / 255.0)).astype("u1")
    for i, n in enumerate(VN):
        x, y = 24 + i % 2 * (X_ + 24), 110 + i // 2 * (w + 62)
        d.text(
            (x, y),
            f"{n}   camera {float(Z['cam_' + n][0]):.0f} deg   IoU {now[n][0]:.2f}  PSNR {now[n][1]:.2f}  SSIM {now[n][2]:.2f}",
            font=font(20),
            fill="#1f2328",
        )
        row = (
            [(now[n][3], "reference", "#2563a8")]
            + ([(old[n][4], "previous", "#5b6068")] if old else [])
            + [(now[n][4], "render", "#b4531a")]
        )
        for j, (v, t, c) in enumerate(row):
            tagged(s, d, dark(v), (x + j * (w + 6), y + 32, w, w), t, c)
    s.save(COMPARE / "hair_vs_reference.png")


if __name__ == "__main__":
    if "keep" in sys.argv:  # remember the current hair as "previous" before changing it
        for n in VN:
            shutil.copy(WK / "pair" / f"hair_{n}.png", WK / "pair" / f"previous_{n}.png")
        print("current hair renders kept as 'previous'")
        sys.exit()
    if (MAPS / "Backdrop.png").exists():
        overview()
    hair_sheet()
