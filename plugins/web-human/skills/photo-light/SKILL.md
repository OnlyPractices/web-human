---
name: photo-light
description: Solve the light of a portrait photograph from the fitted head and render photo-like Cycles stills - environment and key sun by non-negative least squares, skin, eye and hair materials, colour matching, memory-safe background rendering, fair before/after scores. Use after head-fit, or for "light it like the photo", "high-fidelity Cycles render", "render runs out of memory", 反解光照, 打光渲染, 高保真渲染.
---

# Photo light and stills

Needs a finished `run head`; hair is optional. The tool is `../../scripts/bust.py`.

```bash
python3 <plugin>/scripts/bust.py run light      # maps, scene, 38 small light renders, light solve, scene with light
python3 <plugin>/scripts/bust.py run color      # hair only: three rounds of test render and colour gain
python3 <plugin>/scripts/bust.py run stills     # full-size stills, one Blender after another
python3 <plugin>/scripts/bust.py run report     # preview.png, renders/final, hair scores
```

## How the light is found

The bare head is rendered once per light: even sky, sky from above, 36 suns. The photograph is explained as a non-negative mix of these pictures on skin and cloth. Each light may only be a mix of warm and cool white; free colours would hide texture errors in coloured lamps. The strongest group becomes a key sun, the rest one environment picture.

Check `work/light.jpg` (photo left, solved right): shadows on the same side of nose and jaw, similar brightness of forehead and shirt. A mean error on the face of about 8 of 255 is good.

## Stills

- Test first: `render photo --percent 42 --samples 80` takes seconds. Go to full size only when the test is right.
- Two parts denoised to three parts untouched is the default mix. Full denoising wipes out single hairs.
- Colours are matched to a photograph, so the view transform is Standard, not a film curve.
- Compare the hair at full size with the portrait. Too soft: more samples and a higher `noisy_share`. Too flat: check that `scalp_shade` ran.

## Hair colour

`run color` ends when the printed gains are near 1. It matches mean colours. Do not replace that with a per-pixel least-squares gain: highlights of render and photo never line up, which pulls such a gain below 1 in every round and darkens the hair without end.

## Memory

A dense head with hair needs about 7 GB with the limits the tool sets. It waits until about 8 GB are free and no other Blender renders in the background, starts a fresh process per picture and tries again when graphics memory runs out. Close Blender windows during renders on machines with 16 GB. Never stop a Blender process you did not start.

## Before changing the hair

`bust.py keep` stores the current hair renders as "previous"; the next `run report` shows both versions side by side, measured the same way.
