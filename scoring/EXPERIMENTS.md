# Experiment Overview

All three experiments are scored only from images rendered for test camera
poses (see `briefing/evaluation.md` for the slices and metrics).

## nvs_object_level

Tests whether a representation learned from the training views reproduces
held-out views under the illumination the object was captured in. This is the
reconstruction side of the problem. It is the constraint that relighting gains
must not come at the expense of plain view-synthesis fidelity.

## relighting_object_level

Tests whether the learned representation stays correct when the illumination
changes after training. Held-out views are rendered under environment maps not
seen in training, and compared with ground-truth relit images after one global
per-channel colour/intensity scale. A system that only memorises
capture-light appearance does not pass this experiment.

## relighting_rotated_light

Tests relighting where it is hardest to fake. The new light is the capture
illumination rotated about the vertical axis, so it has the same energy and
spectrum, but shadows and shading directions move. Re-using capture-light
appearance, or a global colour change of it, scores poorly here. Only a correct
separation of shading from surface colour helps. The scale is the same one used
for `relighting_object_level`.
