# Inputs

## Head photos

| Needed | Why |
|---|---|
| The portrait itself | reference for light, colour and the final comparison |
| One view with exactly the portrait's framing (`photo.view`) | ties everything to the portrait |
| Left and right, 60 to 90 degrees | ears, profile, texture of the sides |
| Back | nape, collar |
| Three-quarter front and rear views, 2 or 3 more fronts | better lids and lips, fewer guessed areas |

- Four views (portrait framing, left, right, back) are enough to run. More views steady the focal length and the lids: the same head gave a focal length of 5.5 picture heights from 4 views and 4.6 from 11.
- One size for all (default 1728 x 2304), transparent background. The cut-out is used as the outline in the fit, so check hair edges and collar.
- **Bald views fit better.** With hair in the picture the skull is hidden. If the views come from an image model, ask for the same person with a shaved head, same clothes, same light, and make the hair separately.
- Views from an image model are rarely turned as far as their name says. "90 degrees" may be 64. The fit finds the true angle; the name only starts the search.

## Hair pictures (optional)

- Cut-outs of the hair alone, square, transparent, named `hair_F`, `hair_L_90`, `hair_R_135`, `hair_B` and so on.
- One of them must be cut out of the portrait itself (`"photo": true`). It is registered onto the portrait and fixes the scale.
- `prepare` warns when two pictures are the same picture under two names. Remove one from `bust.json`: it adds nothing and pulls a camera to the wrong side.

## The first mesh

Any generator works if it returns one mesh with UVs and a base colour texture. The fit needs a dense mesh, about one to two million triangles.

With a Tripo connection (MCP or API), what worked:

1. Multiview to model, newest high-detail version, front, left, back and right of the bald head, PBR on, 4K texture.
2. A second texture pass on the same model with delighting. Keep both base colours: `textures.lit` is matched to the photos, `textures.delit` shows which shading to remove.
3. Export as GLB. Keep the task ids, so that a lost download does not cost a second run.

Without a delit texture leave `textures.delit` at `null`: the shading of the photos then stays in the skin colour.
