---
name: head-fit
description: Fit a generated head mesh to multi-view photos - cameras and head pose from landmarks, outline and optical flow, mesh reshaping, cleaned eyes, brows and mouth, texture projected from all photos, triangle and quad reductions that keep the eye area. Use after web-human setup, or for "align the mesh to the photos", "remove bumps from the face", "reproject the texture", 关键点对齐, 高模修整, 减面.
---

# Head fit

Needs a project with `bust.json` (see the `web-human` skill). The tool is `../../scripts/bust.py`.

```bash
python3 <plugin>/scripts/bust.py run head
python3 <plugin>/scripts/bust.py run reduce     # optional: 30k triangles, 13k quads
```

## What the stages do

| Stage | Result |
|---|---|
| `prepare`, `extract`, `normalise` | pictures at one size; mesh welded, turned to the front, scaled to the working frame |
| `pose` | one camera per photo and a shared focal length, from face landmarks, ears, outline and dense flow |
| `fit_torso`, `fit_joint`, `torso` | cameras, torso turn and a smooth reshaping of the mesh, solved together |
| `lids`, `eyes` | lid margins from the front photos; sockets, lids and eyeballs rebuilt |
| `fair`, `finish` | weighted least-squares smoothing: the shortest relief that survives depends on the place (nostrils 2.6 mm, brows 10 mm, skull 26 mm) |
| `texture` | lighting of every photo solved jointly, photos averaged per texel, generator shading removed: `maps/BaseColor_Lit_4K.png`, `BaseColor_Delit_4K.png` |
| `save_fit`, `compare` | `cameras.json`, `compare/head_vs_photos.png`, `head_scores.csv` |

## Check after `run head`

1. `work/fit_joint.jpg`: blue outline (mesh) on green outline (photo) in every view. A view that is off by more than a few pixels usually has a wrong `yaw` sign or belongs to another person or expression.
2. Printed errors of `fit_joint`: median 1 to 3 px at half size is normal for generated views.
3. `work/clay_high.jpg`: raking light over eyes, brows and mouth. No dents, no folds, nostrils and lip line still sharp.
4. `work/torso.jpg`: the turn of collar and shoulders in the rear three-quarter views. The misfit is often nearly equal over 20 to 30 degrees, so decide by eye: when another candidate looks right, set `torso_yaw` for that view in `bust.json` and `run head --from torso`.
5. `compare/head_vs_photos.png`: collar and jaw meet as in the photo in the rear views too.

## If the face is not right

- One lump stays: add its `[y, z]` to `smooth_spots`, then `run head --from fair`.
- One photo damages the texture: lower its `detail`, or remove the view, then `run head --from texture`.
- The landmarks of a view fail (profile, closed eyes): the view still works through ears, outline and flow. Do not force it.

## Reductions

Eyes get the most faces, then lips, nose and ears; skull, neck and cloth give up most. Triangles keep the original UVs. Quads are remeshed in a space where the features are magnified, settled on the high surface and get new UVs with baked colour and normals. Check that no quad is folded and that each eye has at least two hundred faces around it. The quad mesh follows no hand-made edge loops: retopologise by hand for facial animation.
