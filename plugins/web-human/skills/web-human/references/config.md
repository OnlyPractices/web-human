# bust.json

`init` writes it; edit it by hand. Paths are relative to the project folder or absolute.

| Key | Meaning |
|---|---|
| `blender` | path of the Blender binary; `null` searches the usual places and the `BLENDER` variable |
| `python` | optional: use this interpreter instead of `work/env` (it must have the packages of `requirements.txt`) |
| `image_size` | width and height of the head photos; one aspect ratio for all |
| `mesh` | generated bust: GLB, glTF, FBX or OBJ |
| `textures.lit` / `delit` / `metallic_roughness` | base colour as generated, base colour without shading, optional roughness (green channel) |
| `photo.file`, `photo.view` | the portrait, and the name of the head view with the same framing |
| `views[]` | `name`, `file`, `yaw` in degrees, optional `torso_yaw` for rear three-quarter views (turn of the torso, when the solved one looks wrong), optional `detail`: how strongly the view leads for fine skin texture (default 6 for the photo view, 5 sides, 4 back, 1 to 1.6 others) |
| `smooth_spots` | optional list of `[y, z]` positions, seen from the front, where a single lump should be smoothed away |
| `hair.views[]` | `name`, `file`, `yaw`, and `photo: true` for the picture cut from the portrait |
| `hair.cut_mm` | `top` (70), `fringe` (85), `side_low` (10), `side_high` (40): strand lengths in mm; optional `strands` (default 92000) |
| `hair.groom` | optional: `layer` (0.92) height of the strands as a share of the solved shell; `trim` (0.30) share of pictures without hair at which a strand is cut; `smooth` (10) passes against kinks; `jitter` (0.5) disorder of the locks; `temples` (1) short sparse hair at the temples, 0 for a full hairline |
| `hair.start_mm` | optional `top`, `side`, `nape`: thickness of the starting shell, for hair much longer or shorter than a short cut |
| `hair.whorl` | optional: pixel of the crown whorl per picture, at 2048 px, for example `{"B": [960, 540]}` |
| `reduce.triangles`, `reduce.quads` | target face counts |
| `render.stills`, `percent`, `samples` | cameras of the final stills: `photo`, `Front`, `Left`, `Right`, `Back`, `Left_3-4`, `Right_3-4`, `Back_left`, `Back_right` |
| `render.noisy_share` | part of the undenoised picture mixed back, default 0.62; lower it when stills are noisy |
| `render.key_share` | part of the strongest light that becomes a sharp sun, default 0.72 |
| `render.skin` | `bump`, `pores`, `subsurface` |

Working frame: +x face, +y the subject's left, +z up, bust one unit tall, 400 mm per unit.
