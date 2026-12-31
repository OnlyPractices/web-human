"""Project settings. Every stage imports this module; it reads bust.json and turns it into paths and view tables."""

import json
import os
from pathlib import Path


def find_project():
    start = Path(os.environ.get("BUST_PROJECT") or Path.cwd()).resolve()
    for q in (start, *start.parents):
        if (q / "bust.json").exists():
            return q
    raise SystemExit(f"no bust.json in {start} or above; run `bust.py init` first")


D = find_project()
CFG = json.loads((D / "bust.json").read_text())
WK = D / "work"
MAPS = D / "maps"
RENDERS = D / "renders"
COMPARE = D / "compare"
PHOTOS = WK / "photos"  # head photos after `prepare`: RGBA, all the same size
HAIR_PICS = WK / "hair_pictures"  # hair cut-outs after `prepare`: RGBA, 2048 x 2048
for _d in (WK, MAPS, RENDERS, COMPARE, PHOTOS, HAIR_PICS):
    _d.mkdir(parents=True, exist_ok=True)


def path(p):
    """A path from bust.json: absolute, or relative to the project folder."""
    return None if not p else (Path(p) if Path(p).is_absolute() else D / p)


# head photos -----------------------------------------------------------------------------------------------------
VIEWS = CFG["views"]
NAMES = [v["name"] for v in VIEWS]
YAWS = [float(v["yaw"]) for v in VIEWS]  # rough camera azimuth seen from the head, + towards the subject's left
NV = len(NAMES)
FULL = tuple(CFG.get("image_size", [1728, 2304]))  # photo size, width x height
W, H = FULL[0] // 2, FULL[1] // 2  # working size: half of the photos
PHOTO = path(CFG["photo"]["file"])  # the reference photograph
PV = NAMES.index(CFG["photo"]["view"])  # the head view with the same framing as that photograph
FRONT = [i for i, y in enumerate(YAWS) if abs(y) <= 30]
FACE = [i for i, y in enumerate(YAWS) if abs(y) <= 100]  # the face landmarker works on these
REAR = {i: 0 if abs(y) >= 165 else (1 if y > 0 else -1) for i, y in enumerate(YAWS) if abs(y) > 100}


def _lead(i):
    y = abs(YAWS[i])
    if "detail" in VIEWS[i]:
        return float(VIEWS[i]["detail"])
    return 6.0 if i == PV else 1.0 if y <= 30 else 5.0 if 60 <= y <= 100 else 4.0 if y >= 165 else 1.6


LEADS = [_lead(i) for i in range(NV)]  # which photo leads for fine texture detail

# generated mesh --------------------------------------------------------------------------------------------------
LIT = path(CFG["textures"]["lit"])
DELIT = path(CFG["textures"].get("delit")) or LIT
METAL_ROUGH = path(CFG["textures"].get("metallic_roughness"))
MODEL = Path(os.environ.get("BUST_FACE_MODEL") or WK / "face_landmarker.task")

# hair pictures ---------------------------------------------------------------------------------------------------
HAIR = CFG.get("hair") or {}
HVIEWS = HAIR.get("views", [])
VN = [v["name"] for v in HVIEWS]
HYAW = {v["name"]: float(v["yaw"]) for v in HVIEWS}
PHV = next((v["name"] for v in HVIEWS if v.get("photo")), None)  # the hair cut out of the reference photograph
