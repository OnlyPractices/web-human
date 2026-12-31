# WebHuman

*We Blend Human.*

**A portrait in, a photo-matched 3D bust in Blender out.** A plugin for [Claude Code](https://code.claude.com) and [Codex](https://developers.openai.com/codex): four skills and the scripts they drive.

[中文说明](README.zh-CN.md)

The agent takes a generated head mesh and a set of turned views of the same person and fits everything to the pictures by least squares:

- **Cameras**: head pose per photo and one shared focal length, from landmarks, ears, outlines and optical flow.
- **Head**: mesh reshaped to the photos, eyes rebuilt, bumps around brows and mouth smoothed, all photos fused into a 4K texture with their lighting removed.
- **Reductions**: a triangle and a quad mesh that keep their faces around eyes, lips, nose and ears.
- **Hair**: about 180,000 strands solved from cut-out pictures of the hairstyle: volume, hairline, direction, colour.
- **Light**: the light of the portrait, as one environment picture and one sun.
- **Stills**: Cycles renders from the portrait's own camera and from all sides, with scores.

## Install

**Claude Code**

```
/plugin marketplace add OnlyPractices/web-human
/plugin install web-human@web-human
```

**Codex**

```bash
codex plugin marketplace add OnlyPractices/web-human
codex plugin add web-human@web-human
```

Start a new session afterwards.

## Use

Put the pictures and the mesh into a folder and ask, for example:

> Build a photo-matched 3D bust from the pictures in ./inputs

Or run the tool yourself:

```bash
python3 plugins/web-human/scripts/bust.py init --inputs inputs
python3 plugins/web-human/scripts/bust.py setup
python3 plugins/web-human/scripts/bust.py run head hair light color stills report
```

[What pictures are needed](plugins/web-human/skills/web-human/references/inputs.md) · [All settings](plugins/web-human/skills/web-human/references/config.md) · [What can go wrong](plugins/web-human/skills/web-human/references/pitfalls.md) · [Changes](CHANGELOG.md)

## The skills

| Skill | For |
|---|---|
| `web-human` | the whole job: inputs, order of work, how to judge the result |
| `head-fit` | cameras, mesh, eyes, texture, reductions |
| `hair-fit` | strand hair from cut-out pictures |
| `photo-light` | light of the photograph, materials, colour, stills, scores |

## Requirements

- Blender 5.0 or newer, Python 3 to start the tool. `setup` makes its own environment (Python 3.10 to 3.12, or [uv](https://docs.astral.sh/uv/)) and downloads the MediaPipe face landmark model.
- 16 GB of memory. Renders peak at about 7 GB; close other Blender windows meanwhile.
- A mesh from any image-to-3D generator. The plugin does not generate one itself.

## Limits

- **Tested on one head so far.** A complete run from the raw inputs gave the same head scores as the hand-made original (PSNR 20.2 dB, SSIM 0.58 over 11 views) and a mean hair outline overlap of 0.88 in the renders over 8 pictures. The hair stages also ran with four pictures (front, both sides, back). Other heads may need the settings in `bust.json`.
- Written for adult heads, short to medium hair and photographs taken from about eye level. Beards are only smoothed; glasses, hats and long loose hair are not handled.
- Developed on an Apple Silicon Mac. Linux with an NVIDIA or AMD card should work but has not been tried.
- The quad mesh has no hand-made edge loops: retopologise it for facial animation.
- Skin is softer than in a photograph, and hair has a little less contrast.

## People in pictures

A bust is a likeness. Use pictures of yourself, of people who agreed, or of characters. This repository contains no pictures or models of anyone.

## License

[MIT](LICENSE). Blender, MediaPipe and the face landmark model come under their own licenses and are not part of this repository.
