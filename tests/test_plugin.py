"""Checks that need neither Blender nor pictures: manifests agree, skills are well formed, every script parses, the command line works."""
import ast
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins/web-human"
TOOL = PLUGIN / "scripts/bust.py"
load = lambda p: json.loads((ROOT / p).read_text())


class Manifests(unittest.TestCase):
    def test_same_plugin_for_both_hosts(self):
        a, b = load("plugins/web-human/.claude-plugin/plugin.json"), load("plugins/web-human/.codex-plugin/plugin.json")
        for k in ("name", "version", "description", "license", "repository"):
            self.assertEqual(a[k], b[k], k)
        self.assertTrue((PLUGIN / b["skills"]).is_dir())
        self.assertIn(f'"{a["version"]}"', (PLUGIN / "scripts/web-human/__init__.py").read_text())
        self.assertIn(f'## {a["version"]}', (ROOT / "CHANGELOG.md").read_text())

    def test_names_are_kebab_case(self):
        files = [".claude-plugin/marketplace.json", ".agents/plugins/marketplace.json", "plugins/web-human/.claude-plugin/plugin.json", "plugins/web-human/.codex-plugin/plugin.json"]
        for name in [load(f)["name"] for f in files] + [d.name for d in (PLUGIN / "skills").iterdir()]:
            self.assertRegex(name, r"^[a-z0-9]+(-[a-z0-9]+)*$")

    def test_one_spelling_of_the_name(self):
        other = re.compile("(?i:web[_ ]human)|(?!WebHuman)(?i:webhuman)")  # web-human in names and addresses, WebHuman as the title
        for f in ROOT.rglob("*"):
            if ".git" not in f.parts and "__pycache__" not in f.parts and f != Path(__file__):
                self.assertNotRegex(f.name, other)
                if f.is_file():
                    self.assertNotRegex(f.read_text(), other, str(f.relative_to(ROOT)))

    def test_marketplaces_point_at_the_plugin(self):
        a, b = load(".claude-plugin/marketplace.json"), load(".agents/plugins/marketplace.json")
        self.assertEqual((ROOT / a["plugins"][0]["source"]).resolve(), PLUGIN)
        self.assertEqual((ROOT / b["plugins"][0]["source"]["path"]).resolve(), PLUGIN)


class Skills(unittest.TestCase):
    def test_front_matter_and_links(self):
        files = sorted((PLUGIN / "skills").glob("*/SKILL.md"))
        self.assertEqual(len(files), 4)
        for f in files:
            s = f.read_text()
            m = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n", s)
            self.assertTrue(m, f)
            self.assertEqual(m[1], f.parent.name)
            self.assertLessEqual(len(m[2]), 1024, f)
            for link in re.findall(r"\]\((?!http)([^)#]+)\)", s):
                self.assertTrue((f.parent / link).exists(), f"{f}: {link}")

    def test_stages_named_in_the_skills_exist(self):
        sys.path.insert(0, str(TOOL.parent))
        import bust

        known = {*bust.GROUPS, *bust.ALL, "color"}
        for f in (PLUGIN / "skills").rglob("*.md"):
            for cmd in re.findall(r"(?:bust\.py |`)run ([a-z_]+)(?: --from ([a-z_]+))?", f.read_text()):
                for w in cmd:
                    self.assertTrue(not w or w in known, f"{f.name}: run {w}")


class Scripts(unittest.TestCase):
    def test_everything_parses_and_stage_files_exist(self):
        for f in (PLUGIN / "scripts").rglob("*.py"):
            ast.parse(f.read_text(), str(f))
        sys.path.insert(0, str(TOOL.parent))
        import bust

        for _, (_, kind, args) in bust.ALL.values():
            p = PLUGIN / "scripts" / (f"web-human/{args[0]}.py" if kind == bust.PY else f"blender/{args[0]}")
            self.assertTrue(p.exists(), p)

    def test_hair_stages_run_in_order(self):
        sys.path.insert(0, str(TOOL.parent))
        import bust

        s = [x[0] for x in bust.GROUPS["hair"]]
        order = ["hair_fit", "hair_border", "hair_maps", "hair_groom", "hair_check", "hair_attrs", "scalp_shade"]
        self.assertEqual([x for x in s if x in order], order)

    def test_newer_results_make_later_stages_run_again(self):
        sys.path.insert(0, str(TOOL.parent))
        import os
        import bust

        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "bust.json").write_text("{}")
            P = bust.Project(t)

            def stamp(name, when):
                P.stamp(name).touch()
                os.utime(P.stamp(name), (when, when))

            for g, at in (("head", 100), ("light", 200)):
                [stamp(s[0], at + i) for i, s in enumerate(bust.GROUPS[g])]
            self.assertTrue(P.done("assemble_lit"))  # a bust without hair
            [stamp(s[0], 150 + i) for i, s in enumerate(bust.GROUPS["hair"])]
            self.assertTrue(P.done("assemble_lit") and P.done("hair_register"))
            stamp("scalp_shade", 300)
            self.assertFalse(P.done("assemble_lit"))
            self.assertTrue(P.done("light_basis"))  # the light is solved without hair
            stamp("save_fit", 400)
            self.assertFalse(P.done("hair_register") or P.done("look_maps"))

    def test_memory_needed_is_a_share(self):
        sys.path.insert(0, str(TOOL.parent))
        import bust

        self.assertTrue(1 <= bust.memory_needed() <= 50)

    def test_no_private_paths(self):
        for f in ROOT.rglob("*"):
            if f.is_file() and ".git" not in f.parts and f.suffix in (".py", ".md", ".json", ".yml", ".txt"):
                self.assertNotRegex(f.read_text(), r"/Users/[a-z]|/home/[a-z]|[\w.]+@(gmail|outlook)\.com", str(f.relative_to(ROOT))) if f != Path(__file__) else None

    def test_init_reads_names(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "inputs").mkdir()
            for n in ("F0.png", "L_90.png", "R_45.png", "B.png", "hair_F.png", "hair_R_135.png", "portrait.jpg", "basecolor.jpg", "basecolor_delit.jpg", "bust.glb"):
                (t / "inputs" / n).touch()
            r = subprocess.run([sys.executable, str(TOOL), "init"], cwd=t, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            c = json.loads((t / "bust.json").read_text())
            self.assertEqual({v["name"]: v["yaw"] for v in c["views"]}, {"F0": 15, "L_90": 90, "R_45": -45, "B": 180})
            self.assertEqual({v["name"]: v["yaw"] for v in c["hair"]["views"]}, {"F": 15, "R_135": -135})
            self.assertTrue(c["hair"]["views"][0]["photo"])
            self.assertEqual((c["photo"]["file"], c["photo"]["view"]), ("inputs/portrait.jpg", "F0"))
            self.assertEqual((c["textures"]["lit"], c["textures"]["delit"]), ("inputs/basecolor.jpg", "inputs/basecolor_delit.jpg"))
            self.assertEqual(subprocess.run([sys.executable, str(TOOL), "status"], cwd=t, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
