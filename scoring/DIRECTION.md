# Research Direction

## Research Problem

The benchmark studies object-level inverse rendering from posed RGB images
under one unknown light. The goal is a representation that keeps novel-view
fidelity under the capture light while staying physically correct when the
light changes. The scientific question is how to separate geometry, material
and illumination, including view-dependent and shadowing effects, from images
that see the object under only one light.

## Where Improvement Is Measured

- **Relighting under new maps** (`relighting_object_level`): how well the
  recovered factors transfer to illumination never seen in training.
- **Relighting under the rotated capture light** (`relighting_rotated_light`):
  the hardest test of the factorisation, because the light's energy and colour
  are unchanged and only shadow and shading directions move.
- **Novel views** (`nvs_object_level`): the constraint. A better factorisation
  should not cost view-synthesis quality.

## Open Headroom

- **Relighting is far from the ceiling.** The reference relights at about
  34.7 dB (maps) and 33.9 dB (rotated light). A perfect prediction scores about
  44 dB.
- **Gains already observed:**
  - A run with twice the training resolution gains about 0.6 dB on both
    relighting experiments.
  - A shorter material-decomposition phase gains about 0.9 dB in relighting
    but loses about 0.5 dB in novel views.

  So better trade-offs and better factorisations are both measurable.

## Approach Scope

- **In bounds:** changes to the scene representation; to how material,
  illumination, visibility and indirect light are modelled and estimated; to
  how view-dependent appearance is handled; and to the optimisation schedule.
  The system must remain an inverse-rendering method, trained from the same
  posed training views, that renders the required images from its learned
  representation.
- **Out of bounds:**
  - generic image-to-image models that enhance or edit test renders;
  - using test images, ground-truth geometry, normals, materials or the capture
    light;
  - recovering the capture light from the provided rotated maps;
  - changing the split or the evaluator.
