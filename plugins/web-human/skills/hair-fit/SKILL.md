---
name: hair-fit
description: Solve a strand hairstyle from hair cut-out pictures of several sides - picture cameras, hair volume, hairline, strand direction and colour by least squares, then about 180,000 curves on the fitted head. Use after head-fit, or for "add hair to the head model", "groom from these pictures", "match the haircut", 头发解算, 发丝, 头发贴合头模.
---

# Hair fit

Needs a finished `run head` and hair pictures in `bust.json`. The tool is `../../scripts/bust.py`.

```bash
python3 <plugin>/scripts/bust.py run hair
```

## What the stages do

| Stage | Result |
|---|---|
| `hair_register` | the cut-out made from the portrait is found again in the portrait: exact hair mask |
| `hair_cams` | camera of every picture, searched against a generic short haircut |
| `hair_fit` | cameras, hair thickness over the scalp and hairline solved together: `work/hair_fit.jpg` |
| `hair_border` | hairline at full resolution: every picture votes hair or no hair per direction, so sideburns and temples keep their shape: `work/hair_border.jpg` |
| `hair_maps` | strand direction (each picture only fixes a plane; several planes give the direction), colour after removing the brightness differences between pictures: `work/hair_maps.jpg` |
| `hair_groom` | guide locks and strands grown along the directions, gathered into locks, trimmed at the picture outlines |
| `hair_check` | without a render: angle between strands and the texture of each picture, outline overlap, too much and missing hair: `work/hair_outline.jpg` |
| `hair_paint` | quick drawing beside the pictures, with outline overlap: `work/hair_paint.jpg` |
| `hair_attrs`, `scalp_shade` | strand colour and thickness; darkened scalp under the hair |

## Check

1. `prepare` printed no warning about two equal pictures.
2. `hair_register`: more than 40 shared points and a median error of no more than about 3 px. Less means the picture marked `photo` was not cut from the portrait.
3. `work/hair_fit.jpg`: overlap around 0.9 or better in every view. One bad view usually has the wrong side in `yaw`.
4. `work/hair_border.jpg`: the thick line follows the edge between yellow (hair) and violet (none). Where the pictures contradict each other the colour is in between.
5. `hair_check`: on the test head the mean angle was 18 degrees with 70 % of the hair within 20 degrees, outline overlap 0.91. A front view above 25 degrees means kinked or wrongly combed hair.
6. `work/hair_paint.jpg`: partings, whorl and fringe run as in the pictures.
7. Printed by `hair_groom`: no points inside the skull.

## Adjusting

- **Length**: `hair.cut_mm`, then `run hair --from hair_groom`. Hair must first rise through the shell and then lie down, so on top and in the fringe it needs about three times the shell depth. `hair_groom` prints the depth and warns when the hair is too short for it: short hair on a deep shell stands up, bends by 90 degrees and looks frizzy.
- **Outline too big or too small** (red or blue all round in `work/hair_outline.jpg`): `hair.groom.layer`. Single parts sticking out: lower `hair.groom.trim`.
- **Temples too thin**, for a full hairline: `hair.groom.temples` 0.
- **Trying settings**: change them, `run hair_groom hair_check`, compare the printed numbers. That takes seconds; render only the best one.
- **Whorl in the wrong place**: open the back and side pictures, note the pixel of the whorl, enter it under `hair.whorl`, then `run hair --from hair_fit`.
- **Long hair**: the shell describes hair that lies on or stands off the head. Hair falling freely onto the shoulders is outside this method.

Colour is finished only under the solved light: `run light`, then `run color` (see `photo-light`).
