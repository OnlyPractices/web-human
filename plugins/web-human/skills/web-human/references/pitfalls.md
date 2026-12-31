# What went wrong before

## Head

| What you see | Cause | What to do |
|---|---|---|
| Head does not belong to the clothes in a rear view | the torso is turned differently from the head in that picture | the `torso` stage solves it; do not narrow its range by assumption, 140 and 168 degrees both occurred in one set |
| Dents and bumps round brows and mouth after fitting | stubble, brow hair and hair clumps are modelled as relief by the generator | `fair`: longer smoothing wavelength there, outliers down-weighted; single lumps go into `smooth_spots` |
| Lids look like torn flaps | lashes fused into the mesh | `eyes` rebuilds socket, lid edge and eyeball from the photo landmarks |
| Double features in the texture | photos averaged where they disagree by a few pixels | optical-flow correction before averaging; eyes and lips come from the photo view alone |

## Hair

| What you see | Cause | What to do |
|---|---|---|
| A dark band or parting that is not a parting | shading of the pictures baked into the strand colour, then darkened again by the scene light | broad brightness is damped in `hair_attrs`; keep only lock-to-lock differences |
| Bald seam at the crown | strands flow apart there and leave the scalp thin | root density is corrected by a trial growth |
| Frizzy, curly hair where the pictures show smooth locks | strands too short for a deep shell: they rise steeply, then bend by 90 degrees | about three times the shell depth as length in `hair.cut_mm`; check with `hair_check` |
| Sideburns end at the top of the ear, temples rounded off | the joint fit keeps the hairline smooth | `hair_border` finds the line by votes of all pictures |
| Bald patches and stripes at the temples | thinning controlled by a skin detector, which also reacts to warm light | a smooth falloff from the hairline (`hair.groom.temples`) |
| Light skin shining through between locks | bright scalp texture under the hair | `scalp_shade` darkens it and softens the hairline |
| Thick painted ribbons instead of hair | too much denoising, too little difference between strands | mix the noisy pass back, vary brightness per strand, darken the lower layers |
| Hair gets darker with every colour round | per-pixel least-squares gain between pictures whose highlights do not line up | match mean colours, as `photo_gain` does |
| Colour drifts to yellow or red after a colour round | the gain was measured on an old render and applied twice | `photo_gain` refuses renders older than the scene |

## Rendering

| What you see | Cause | What to do |
|---|---|---|
| "Insufficient Memory", sometimes | Cycles enlarges its path buffer to about 5 GB; a second Blender or an open window takes the rest | the tool sets `CYCLES_CONCURRENT_STATES_MAX`, renders one picture per process, waits for other renders and retries. Peak fell from 11 to 7 GB at the same speed |
| Still missing after several tries | the same | close the Blender window; never stop a Blender you did not start |
| Grey, washed-out viewport | the viewport compositor runs the denoise mix without a noisy pass | viewport compositor off (set in `Bust.blend`) |
| Orange, coarse hair in the viewport | EEVEE has no real hair shading and draws strands at least a pixel wide | separate preview material; judge hair in Cycles only |
| Light comes from the mirrored side | the azimuth of Blender's environment pictures runs the other way | `light_fit` writes the picture flipped |
