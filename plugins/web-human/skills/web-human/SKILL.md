---
name: web-human
description: Build a photo-matched 3D head and shoulders bust in Blender from multi-view pictures of a person - generated mesh, fitted cameras, cleaned face, projected textures, hair strands, light solved from the photograph, Cycles stills. Use for "make a 3D bust from these photos", "photo to 3D head", "match the render to the portrait", 照片建模, 头像转 3D, 多视角头模. Start here; it says which of head-fit, hair-fit and photo-light to use when.
---

# WebHuman

Turns one portrait plus turned views of the same person into a Blender scene that can be compared with the portrait pixel by pixel. Every step is a least-squares fit against the pictures, followed by a look at the result.

## Before starting

- **Whose face is it?** A bust is a likeness of a real person. Go on when it is the user, someone who agreed, or a character. Ask when that is unclear. Do not publish pictures or models of a real person without being asked to.
- **Which pictures are there?** See [references/inputs.md](references/inputs.md) for what is needed and how to make missing views and the first mesh. Generating a mesh usually costs credits: name the price and ask first.
- **Work in a folder of its own.** Everything lands in the project folder; input files are only read.

## The tool

All stages run through `scripts/bust.py` in this plugin, two folders above this file (`../../scripts/bust.py`). It needs only Python 3 to start, and Blender 5.0 or newer.

```bash
python3 <plugin>/scripts/bust.py init --inputs inputs   # writes bust.json from the files found
python3 <plugin>/scripts/bust.py setup                  # Python environment, face landmark model, checks
python3 <plugin>/scripts/bust.py run head               # then: reduce, hair, light, color, stills, report
python3 <plugin>/scripts/bust.py status
```

`bust.json` is described in [references/config.md](references/config.md). Check every `yaw` in it by looking at the pictures: positive means the camera stands on the subject's own left.

Run long groups in the background and read their output when they finish. Finished stages are skipped; `--from STAGE` redoes everything from there.

## Order of work

| Step | Command | Skill | Look at before going on |
|---|---|---|---|
| Head | `run head` | `head-fit` | `work/fit_joint.jpg`, `work/clay_high.jpg`, `compare/head_vs_photos.png` |
| Light meshes, if wanted | `run reduce` | `head-fit` | printed face counts and distances |
| Hair, if there are hair pictures | `run hair` | `hair-fit` | `work/hair_border.jpg`, `work/hair_outline.jpg`, printed by `hair_check` |
| Light and materials | `run light` | `photo-light` | `work/light.jpg` |
| Hair colour | `run color` | `photo-light` | printed gains, `renders/test_photo.png` |
| Stills | `run stills` | `photo-light` | every picture in `renders/` |
| Scores | `run report` | `photo-light` | `preview.png`, `compare/` |

## How to judge

1. **Open the pictures.** Good numbers with a wrong face are a failure. Compare at full size: eyes, mouth corners, hairline, collar.
2. **Compare versions the same way.** Same cameras, light, size and formula, or the difference means nothing. `bust.py keep` stores the current hair as "previous" for that.
3. **Say what the scores can show.** Outline overlap measures shape. PSNR and SSIM of hair stay low even for a good match, because single strands never coincide.
4. **Check that a picture is new.** After a failed render the old file is still there. The tool deletes the target first; do the same when rendering by hand.

When something looks wrong, read [references/pitfalls.md](references/pitfalls.md) first: it lists what went wrong before, how it looked, and the cause.

## Handing over

`Bust.blend` (head, strands, cameras, light), `renders/final/`, `preview.png`, `compare/`, `cameras.json`, `maps/`. Report the scores, what is still visibly different from the photograph, and which views were not covered by any picture and are therefore guesses.
