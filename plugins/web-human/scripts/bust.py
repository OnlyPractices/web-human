#!/usr/bin/env python3
"""WebHuman command line. Needs only the standard library; the stages run in their own Python environment and in background Blender.

  bust.py init [--inputs DIR]        write bust.json in the current folder from the pictures found
  bust.py setup                      Python environment and face landmark model for this project
  bust.py doctor                     check Blender, Python packages, pictures and memory
  bust.py run GROUP|STAGE ...        head, reduce, hair, light, color, stills, report  (finished stages are skipped)
  bust.py render CAMERA ...          single stills:  --percent 100 --samples 256 --tag final
  bust.py keep                       remember the current hair renders as "previous" for the next report
  bust.py status                     what is done, what is next
  bust.py view                       open Bust.blend in a Blender window

Common options: --project DIR, --force (run even if done), --from STAGE (redo from here on)
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
STATES = "4194304"  # path states per GPU queue. Cycles otherwise grows this buffer to about 5 GB, too much beside a dense head on a 16 GB machine

# group -> stages: name, runner, arguments
PY, BL, FILE = "python", "blender", "blender with Bust.blend"
GROUPS = {
    "head": [
        ("prepare", PY, ["prepare"]),
        ("extract", BL, ["extract.py"]),
        ("normalise", PY, ["normalise"]),
        ("pose", PY, ["pose"]),
        ("fit_torso", PY, ["fit", "torso"]),
        ("fit_joint", PY, ["fit", "joint"]),
        ("proxy", BL, ["proxy.py", "fit_joint.npz", "proxy.npz", "420000"]),
        ("skin", PY, ["skin"]),
        ("torso", PY, ["torso"]),
        ("lids", PY, ["lids3d"]),
        ("eyes", PY, ["eyes"]),
        ("proxy_eyes", BL, ["proxy.py", "fit_eyes.npz", "proxy_eyes.npz", "-220"]),
        ("fair", PY, ["fair"]),
        ("finish", PY, ["finish"]),
        ("light_copy", BL, ["proxy.py", "high.npz", "light.npz", "100000"]),
        ("texture", PY, ["texture"]),
        ("save_fit", PY, ["save_fit"]),
        ("compare", PY, ["compare"]),
    ],
    "reduce": [
        ("mid_copy", BL, ["proxy.py", "high.npz", "mid.npz", "420000"]),
        ("tri_weights", PY, ["reduce_weights"]),
        ("tri", BL, ["reduce_tri.py", "{tri}"]),
        ("quad_space", PY, ["quad", "space"]),
        ("quad_remesh", BL, ["quad_remesh.py", "{quad}"]),
        ("quad_back", PY, ["quad", "back"]),
        ("quad_bake", BL, ["quad_bake.py"]),
    ],
    "hair": [
        ("hair_register", PY, ["hair_register"]),
        ("hair_cams", PY, ["hair_cams"]),
        ("hair_fit", PY, ["hair_fit"]),
        ("hair_border", PY, ["hair_border"]),
        ("hair_maps", PY, ["hair_maps"]),
        ("hair_groom", PY, ["hair_groom"]),
        ("hair_check", PY, ["hair_check"]),
        ("hair_paint", PY, ["hair_paint"]),
        ("hair_attrs", PY, ["hair_attrs"]),
        ("scalp_shade", PY, ["scalp_shade"]),
    ],
    "light": [
        ("look_maps", PY, ["look_maps"]),
        ("assemble", BL, ["assemble.py"]),
        ("light_basis", FILE, ["light_basis.py"]),
        ("light_fit", PY, ["light_fit"]),
        ("assemble_lit", BL, ["assemble.py"]),
    ],
    "stills": [],
    "report": [("hair_pair", FILE, ["hair_pair.py"]), ("report", PY, ["report"])],
}
ALL = {s[0]: (g, s) for g, ss in GROUPS.items() for s in ss}
# results a stage takes from another group: when they are newer, the stage runs again
NEEDS = {"mid_copy": "save_fit", "hair_register": "save_fit", "look_maps": "save_fit", "assemble_lit": "scalp_shade"}


def die(msg):
    raise SystemExit(f"error: {msg}")


# project ---------------------------------------------------------------------------------------------------------
class Project:
    def __init__(self, folder):
        d = Path(folder or os.environ.get("BUST_PROJECT") or ".").resolve()
        self.dir = next((q for q in (d, *d.parents) if (q / "bust.json").exists()), None)
        if not self.dir:
            die(f"no bust.json in {d} or above; run `init` there first")
        self.cfg = json.loads((self.dir / "bust.json").read_text())
        self.work = self.dir / "work"
        for k in ("logs", "done", "pair", "light_basis"):
            (self.work / k).mkdir(parents=True, exist_ok=True)
        (self.dir / "renders").mkdir(exist_ok=True)
        (self.dir / "maps").mkdir(exist_ok=True)

    @property
    def python(self):
        p = self.cfg.get("python") or os.environ.get("BUST_PYTHON")
        if p:
            return str(p)
        e = self.work / "env"
        return str(e / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))

    @property
    def blender(self):
        c = [
            self.cfg.get("blender"),
            os.environ.get("BLENDER"),
            shutil.which("blender"),
            "/Applications/Blender.app/Contents/MacOS/Blender",
        ]
        b = next((str(x) for x in c if x and Path(x).exists()), None)
        return b or die('Blender not found; set "blender" in bust.json or the BLENDER variable')

    def stamp(self, stage):
        return self.work / "done" / stage

    def done(self, stage):
        """Finished, and nothing it builds on has been redone since: earlier stages of its group, and those in NEEDS."""
        s = self.stamp(stage)
        if not s.exists():
            return False
        names = [x[0] for x in GROUPS[ALL[stage][0]]]
        before = [self.stamp(n) for n in names[: names.index(stage)]]
        other = self.stamp(NEEDS.get(stage, stage))
        if other.exists():
            before.append(other)
        return all(b.exists() and b.stat().st_mtime <= s.stat().st_mtime for b in before)


# processes -------------------------------------------------------------------------------------------------------
def free_memory():
    """Percent of memory that can still be used, or None when unknown."""
    try:
        if platform.system() == "Darwin":
            return int(
                re.search(r"free percentage: (\d+)", subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout)[1]
            )
        m = dict(re.findall(r"(\w+):\s+(\d+)", Path("/proc/meminfo").read_text()))
        return round(100 * int(m["MemAvailable"]) / int(m["MemTotal"]))
    except Exception:
        return None


def other_blender():
    if os.name == "nt" or not shutil.which("pgrep"):
        return False
    r = subprocess.run(["pgrep", "-fl", "[Bb]lender.* (-b|--background) "], capture_output=True, text=True).stdout
    return any(l for l in r.splitlines() if str(os.getpid()) not in l and "zsh -c" not in l and "bash -c" not in l)


def memory_needed():
    """Percent of memory a full still wants free: about 8 GB, so 50 on a 16 GB machine and little on a large one."""
    try:
        if platform.system() == "Darwin":
            total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
        else:
            total = int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024
        return min(50, round(100 * 8 * 2**30 / total))
    except Exception:
        return 50


def wait_turn(limit=480):
    """Before a GPU job: let other background renders finish and wait for memory. They are never stopped, only waited for."""
    need = memory_needed()
    t, told = time.time(), False
    while time.time() - t < limit:
        m, busy = free_memory(), other_blender()
        if not busy and (m is None or m >= need):
            return
        if not told:
            print(f"   waiting: {'another Blender is rendering' if busy else f'only {m}% memory free'}", flush=True)
            told = True
        time.sleep(3)


def call(P, name, cmd, tries=1, gpu=False):
    env = {
        **os.environ,
        "BUST_PROJECT": str(P.dir),
        "PYTHONPATH": str(HERE),
        "PYTHONUNBUFFERED": "1",
        "CYCLES_CONCURRENT_STATES_MAX": STATES,
    }
    log = P.work / "logs" / f"{name}.log"
    for k in range(tries):
        if gpu:
            wait_turn()
            time.sleep(2 * k)
        t = time.time()
        with open(log, "w") as f:
            r = subprocess.run(cmd, cwd=P.dir, env=env, stdout=f, stderr=subprocess.STDOUT)
        text = log.read_text(errors="replace")
        ok = r.returncode == 0
        short_of_memory = "Insufficient Memory" in text or "out of memory" in text.lower()
        if ok or not short_of_memory:
            break
        print(f"   {name}: graphics memory ran out, try {k + 1} of {tries}", flush=True)
    noise = r"^(INFO|WARNING: All log|W0|I0|E0)|XNNPACK|litert|absl::|RuntimeWarning|feedback_manager|^  \S.*nanmedian"
    lines = [l for l in text.splitlines() if l.strip() and not re.search(noise, l)]
    if cmd[0] == P.blender:
        lines = [l[4:] for l in lines if l.startswith("CHK ")] if ok else [l for l in lines if re.search(r"rror|line \d+", l)]
    print(f"{'ok  ' if ok else 'FAIL'} {name}  {time.time() - t:.0f} s", flush=True)
    warn = [l for l in lines[:-6] if "WARNING" in l] if ok else []
    for l in warn + lines[-(6 if ok else 14) :]:
        print("     " + l[:230], flush=True)
    if not ok:
        die(f"stage {name} failed; full log: {log}")


def run_stage(P, stage):
    name, kind, args = ALL[stage][1]
    r = P.cfg.get("reduce", {})
    args = [a.format(tri=r.get("triangles", 30000), quad=r.get("quads", 13000)) for a in args]
    if kind == PY:
        call(P, name, [P.python, "-m", f"web-human.{args[0]}", *args[1:]])
    else:
        scene = [str(P.dir / "Bust.blend")] if kind == FILE else []
        gpu = stage in ("light_basis", "hair_pair", "quad_bake")
        call(
            P,
            name,
            [
                P.blender,
                "-b",
                *scene,
                "--python-exit-code",
                "3",
                "--python",
                str(HERE / "blender" / args[0]),
                "--",
                str(P.dir),
                *args[1:],
            ],
            4 if gpu else 1,
            gpu,
        )
    P.stamp(stage).touch()


def still(P, cam, percent, samples, tag):
    out = P.dir / "renders" / f"{tag}_{cam}.png"
    if out.exists():
        out.unlink()
    call(P, f"render_{cam}", [P.blender, "-b", str(P.dir / "Bust.blend"), "--python-exit-code", "3", "--python", str(HERE / "blender/render.py"), "--", str(P.dir), cam, str(percent), str(samples), str(out)], 4, True)  # fmt: skip


# commands --------------------------------------------------------------------------------------------------------
def guess(name):
    """View name and rough azimuth from a file name such as F0, L_45, right-90, B, back."""
    n = name.lower()
    d = re.search(r"(45|60|90|120|135|150)", n)
    if re.search(r"(^|[_\- ])(b|back|rear)\d*($|[_\- .])", n):
        return 180
    for k, s in ((r"(^|[_\- ])(l|left)", 1), (r"(^|[_\- ])(r|right)", -1)):
        if re.search(k, n) and d:
            return s * int(d[1])
    return 15 if re.search(r"(^|[_\- ])(f|front)\d*($|[_\- .])", n) else None


def cmd_init(a):
    d = Path(a.project or ".").resolve()
    if (d / "bust.json").exists() and not a.force:
        die("bust.json exists already (use --force to write a new one)")
    src = Path(a.inputs or d / "inputs").resolve()
    if not src.is_dir():
        die(f"{src} is not a folder")
    rel = lambda p: os.path.relpath(p, d)
    ims = sorted(p for p in src.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"))
    views, hair, rest = [], [], []
    for p in ims:
        isdata = re.search(r"base.?color|albedo|delit|delight|normal|rough|metal", p.stem.lower())
        y = None if isdata else guess(re.sub(r"^hair[_\- ]?", "", p.stem, flags=re.I))
        if y is None:
            rest.append(p)
        elif p.stem.lower().startswith("hair"):
            hair.append(dict(name=re.sub(r"^hair[_\- ]?", "", p.stem, flags=re.I) or "F", file=rel(p), yaw=y))
        else:
            views.append(dict(name=p.stem, file=rel(p), yaw=y))
    pick = lambda pat, pool: next((rel(p) for p in pool if re.search(pat, p.stem.lower())), None)
    mesh = next((rel(p) for p in sorted(src.rglob("*")) if p.suffix.lower() in (".glb", ".gltf", ".fbx", ".obj")), None)
    fronts = [v for v in views if abs(v["yaw"]) <= 30]
    photo = pick(r"photo|portrait|reference", [p for p in rest]) or next(
        (rel(p) for p in rest if not re.search(r"base.?color|albedo|delit|delight|normal|rough|metal", p.stem.lower())), None
    )
    for v in hair:
        if abs(v["yaw"]) <= 30:
            v["photo"] = True
            break
    cfg = dict(
        name=d.name,
        blender=None,
        image_size=[1728, 2304],
        mesh=mesh,
        textures=dict(
            lit=pick(r"^(?!.*(delit|delight)).*(base.?color|albedo)", rest),
            delit=pick(r"delit|delight", rest),
            metallic_roughness=pick(r"rough|metal", rest),
        ),
        photo=dict(file=photo, view=fronts[0]["name"] if fronts else None),
        views=views,
        hair=dict(views=hair, cut_mm=dict(top=70, fringe=85, side_low=10, side_high=40), whorl={}),
        reduce=dict(triangles=30000, quads=13000),
        render=dict(stills=["photo", "Left_3-4", "Left", "Right", "Back_left", "Back"], percent=100, samples=256),
    )
    if not hair:
        cfg.pop("hair")
    (d / "bust.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {d / 'bust.json'}: {len(views)} head views, {len(hair)} hair pictures")
    for k, v in (
        ("mesh", mesh),
        ("textures.lit", cfg["textures"]["lit"]),
        ("photo.file", photo),
        ("photo.view", cfg["photo"]["view"]),
    ):
        if not v:
            print(f"  fill in {k}: nothing suitable was found")
    print("check every yaw: camera azimuth in degrees seen from the head, positive towards the subject's own left")


def cmd_setup(a):
    P = Project(a.project)
    env = P.work / "env"
    req = str(HERE / "requirements.txt")
    if P.cfg.get("python") or os.environ.get("BUST_PYTHON"):
        print("using", P.python)
    elif shutil.which("uv"):
        subprocess.run(["uv", "venv", "-q", "--allow-existing", "--python", "3.12", str(env)], check=True)
        subprocess.run(["uv", "pip", "install", "-q", "--python", P.python, "-r", req], check=True)
    else:
        if not (3, 10) <= sys.version_info[:2] <= (3, 12):
            die(
                f"MediaPipe needs Python 3.10 to 3.12, this is {platform.python_version()}; install uv or run setup with another Python"
            )
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
        subprocess.run([P.python, "-m", "pip", "install", "-q", "-r", req], check=True)
    m = Path(os.environ.get("BUST_FACE_MODEL") or P.work / "face_landmarker.task")
    if not m.exists():
        print("downloading the MediaPipe face landmark model")
        urllib.request.urlretrieve(MODEL_URL, m)
    print("ready")
    cmd_doctor(a)


def cmd_doctor(a):
    P = Project(a.project)
    bad = 0

    def line(ok, text):
        nonlocal bad
        bad += not ok
        print(("ok    " if ok else "MISSING ") + text)

    v = subprocess.run([P.blender, "--version"], capture_output=True, text=True).stdout.split("\n")[0]
    n = re.search(r"(\d+)\.(\d+)", v)
    line(bool(n) and int(n[1]) >= 5, f"{v} (5.0 or newer is needed)")
    r = (
        subprocess.run(
            [P.python, "-c", "import numpy, scipy, cv2, PIL, mediapipe, numba; print('packages')"], capture_output=True, text=True
        )
        if Path(P.python).exists()
        else None
    )
    line(bool(r) and r.returncode == 0, "Python packages" + ("" if r and r.returncode == 0 else "; run `setup`"))
    line((Path(os.environ.get("BUST_FACE_MODEL") or P.work / "face_landmarker.task")).exists(), "face landmark model")
    files = [
        ("mesh", P.cfg.get("mesh")),
        ("textures.lit", P.cfg["textures"].get("lit")),
        ("photo.file", P.cfg["photo"].get("file")),
    ]
    files += [(f"view {v['name']}", v["file"]) for v in P.cfg["views"]] + [
        (f"hair {v['name']}", v["file"]) for v in P.cfg.get("hair", {}).get("views", [])
    ]
    lost = [f"{k} ({p})" for k, p in files if not p or not (P.dir / p).exists()]
    line(not lost, "input files" + (": " + ", ".join(lost) if lost else ""))
    ys = [abs(v["yaw"]) for v in P.cfg["views"]]
    line(
        sum(y <= 30 for y in ys) >= 1 and sum(60 <= y <= 100 for y in ys) >= 2 and any(y >= 165 for y in ys),
        "views: at least one front, both sides and the back",
    )
    print(f"      memory free: {free_memory()}%")
    if bad:
        raise SystemExit(1)


def cmd_run(a):
    P = Project(a.project)
    todo = []
    for t in a.targets:
        if t in GROUPS and t not in ("stills",):
            todo += [s[0] for s in GROUPS[t]]
        elif t in ALL or t in ("stills", "color"):
            todo.append(t)
        else:
            die(f"unknown stage or group {t}; groups: {', '.join([*GROUPS, 'color'])}")
    if a.start:
        if a.start not in todo:
            die(f"{a.start} is not among {todo}")
        for s in todo[todo.index(a.start) :]:
            P.stamp(s).unlink(missing_ok=True)
    rear = any(100 < abs(v["yaw"]) < 165 for v in P.cfg["views"])
    for s in todo:
        if s == "color":
            # the gain works through the strand colours, so these are written again before every scene
            def recolour():
                run_stage(P, "hair_attrs")
                P.stamp("scalp_shade").touch()  # does not depend on the colours
                run_stage(P, "assemble_lit")

            for _ in range(a.rounds):
                recolour()
                still(P, "photo", 42, 80, "test")
                call(P, "photo_gain", [P.python, "-m", "web-human.photo_gain"])
            recolour()
        elif s == "stills":
            r = P.cfg.get("render", {})
            for c in r.get("stills", ["photo"]):
                out = P.dir / "renders" / f"final_{c}.png"
                if a.force or not out.exists() or out.stat().st_mtime < (P.dir / "Bust.blend").stat().st_mtime:
                    still(P, c, r.get("percent", 100), r.get("samples", 256), "final")
        elif s == "torso" and not rear:
            P.stamp(s).touch()
        elif ALL[s][0] != "report" and P.done(s) and not a.force:  # scores are always measured again
            print(f"skip {s} (done)")
        else:
            run_stage(P, s)


def cmd_render(a):
    P = Project(a.project)
    for c in a.cameras:
        still(P, c, a.percent, a.samples, a.tag)


def cmd_status(a):
    P = Project(a.project)
    for g, ss in GROUPS.items():
        if ss:
            print(f"{g:8}", " ".join(("+" if P.done(s[0]) else "-") + s[0] for s in ss))
    print("+ done, - to do")


def cmd_keep(a):
    P = Project(a.project)
    call(P, "keep", [P.python, "-m", "web-human.report", "keep"])


def cmd_view(a):
    P = Project(a.project)
    f = P.dir / "Bust.blend"
    if not f.exists():
        die("no Bust.blend yet; run the light group")
    subprocess.Popen([P.blender, str(f)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    print("opened", f, "- do not render in the background while the window is open on a 16 GB machine")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    for n, f in (
        ("init", cmd_init),
        ("setup", cmd_setup),
        ("doctor", cmd_doctor),
        ("run", cmd_run),
        ("render", cmd_render),
        ("keep", cmd_keep),
        ("status", cmd_status),
        ("view", cmd_view),
    ):
        q = s.add_parser(n)
        q.set_defaults(fn=f)
        q.add_argument("--project")
        q.add_argument("--force", action="store_true")
        if n == "init":
            q.add_argument("--inputs")
        if n == "run":
            q.add_argument("targets", nargs="+")
            q.add_argument("--from", dest="start")
            q.add_argument("--rounds", type=int, default=3, help="colour rounds")
        if n == "render":
            q.add_argument("cameras", nargs="+")
            q.add_argument("--percent", type=int, default=42)
            q.add_argument("--samples", type=int, default=96)
            q.add_argument("--tag", default="test")
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
