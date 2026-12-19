# Problem Definition

## Research Question

Given posed multi-view images of an object under fixed, unknown illumination,
can a system recover a representation that both renders accurate novel views
and stays physically credible when the illumination changes, i.e. relights the
object under new environment maps with correct shading, shadows and colour?

The difficulty is that appearance seen under one light mixes geometry, material
and illumination. A system can reproduce the training views well while having
explained shading, shadows or reflections with the wrong factors. Such errors are
invisible in novel views under the capture light but show up as soon as the
light changes.

## Why It Matters

Reliable inverse rendering enables object relighting, material editing, lighting
estimation and scene reuse in graphics, AR/VR and content creation from ordinary
multi-view captures. Reflective and strongly shaded objects are common failure
cases for reconstruction and relighting systems.

## The Task in This Gym

- **Scene:** the TensoIR synthetic *armadillo* object.
- **Training data:**
  - 100 posed RGBA training views, rendered under one environment light that is
    not given. Masks come from the alpha channel.
  - 10 validation views.
- **Environment maps:** HDR maps for every relighting condition are provided in
  `data/downloads/envmaps/`. They are inputs, not answers. The capture light
  itself is not provided.
- **Test poses:** `transforms_render.json` lists all 200 test camera poses. A
  submission renders every pose under:
  - the capture light (`capture`, i.e. novel-view synthesis);
  - each environment map;
  - the two rotated versions of the capture light (`sunset_120`, `sunset_240`).
- **Visible slice:** the ground truth of 50 test poses (`test_000-024`,
  `test_100-124`) under `capture`, `courtyard`, `snow` and `sunset_120` is
  shipped in `data/` for self-checking with `scripts/evaluate_train.sh`.
- **Held-out slice:** the other 150 poses, under `capture`, `bridge`, `city`,
  `fireplace`, `forest`, `night` and `sunset_240`. Its ground truth is not in the
  workspace and is scored by the hidden test.

## Output Contract

`outputs/<attempt>/renders/<condition>/<view_id>.png`, for every condition
above and every `view_id` `test_000` … `test_199`:

- an 8- or 16-bit RGB or RGBA PNG, sRGB-encoded;
- the object on a black background;
- square, at 200 px or 2×, 4× or 8× that size.

The evaluators read nothing else.

## Success Criteria

A successful solution:
- renders held-out views accurately under the capture light;
- produces relit images under held-out environment maps that match ground
  truth up to one global per-channel scale;
- relights correctly when the capture light itself is rotated, so shadows
  and shading directions move.
