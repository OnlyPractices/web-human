# Changelog

## 0.2.0

Hair follows the pictures more closely.

- New stage `hair_border`: the hairline comes from the votes of all pictures at full resolution. Sideburns and temples are no longer rounded off.
- New stage `hair_check`: strand angle and outline against every picture, without a render.
- Smoother locks: longer hair on top and in the fringe, no kink between rising and lying, less jitter, strands kept inside the solved shell. `hair_groom` warns when `hair.cut_mm` is too short for the depth of the hair.
- Density fades with the true distance to the hairline; short sparse hair at the temples (`hair.groom.temples`).
- Fixed: `run color` could darken the hair a little more in every round, and needed many rounds to settle.
- Fixed: `run report` kept old scores after the hair had changed, and a new head did not make the hair and light stages run again.
- The wait before a render asks for about 8 GB of free memory instead of a fixed share.

**Projects made with 0.1.0** keep the old lengths written in their `bust.json`. Set `hair.cut_mm.top` to 70 and `fringe` to 85, or to what `hair_groom` suggests, then `run hair color stills report`.

## 0.1.0

First version.
