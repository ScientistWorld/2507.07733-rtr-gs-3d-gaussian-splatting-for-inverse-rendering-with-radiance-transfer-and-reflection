# Research Direction

## Research Problem

This benchmark studies object-level inverse rendering from posed RGB images:
learn a scene representation that preserves novel-view image quality while
supporting physically meaningful appearance decomposition and relighting. The
central scientific question is how to represent view-dependent material and
illumination effects efficiently without losing reconstruction fidelity.

## Core Contribution Area

Future work should improve the same family of object-level Gaussian-based
inverse-rendering systems that jointly address novel-view synthesis and
relightable appearance. The relevant contribution area is the scene
representation, light/material estimation, and rendering/training procedure used
to recover relightable object appearance from the available images.

## Approach Scope

In-bounds changes include modifying the Gaussian scene representation, radiance
or reflectance parameterization, visibility/transport estimation, regularizers,
optimization schedule, initialization, or rendering implementation, as long as
the system remains an inverse-rendering method trained from the same posed RGB
views and evaluated through the same artifact interface.

## Out of Bounds

- Replacing the task with a generic image-generation or image-restoration model
  that enhances held-out renders without learning the scene representation.
- Using ground-truth geometry, normals, material labels, lighting, or extra
  captured views not available to the original problem setting.
- Switching to a fundamentally different benchmark or training/evaluation split.
- Reporting only reconstruction quality while omitting the resource and
  relightable-representation constraints captured by the scoring files.
