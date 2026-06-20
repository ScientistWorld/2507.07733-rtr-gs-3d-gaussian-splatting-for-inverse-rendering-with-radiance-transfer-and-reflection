# Scientist Constraints

## Data

Use the provided TensoIR object data prepared by `data/prepare_tensoir.py` and
the same train/test split files distributed with the scene archive. Do not add
external images, geometry, masks, normals, environment captures, or extra object
views. The test split must only be used for evaluation.

## Evaluation Protocol

Evaluate held-out novel-view synthesis and relighting through
`scripts/evaluate.sh`, which reads artifacts written by the method run. Do not
edit evaluation code to add method-specific assumptions, regenerate predictions
inside `eval/`, or replace the metrics with training-time logs.

## Resource Accounting

Report the number of optimization iterations, training-time hours when
available, and rendering FPS when available. Improvements in image quality that
come from simply increasing iterations, scene resolution, initial Gaussian
count, or training time must be reported as resource scaling rather than a
methodological improvement.

## Problem Formulation

The submission must still solve object-level inverse rendering from posed RGB
views and produce renderable held-out views from the learned scene
representation. It may not use ground-truth test images, object-specific manual
editing, or direct image-to-image enhancement of test renders.

## Compliance Checklist

- [ ] Uses only the provided scene archive and its train/test splits
- [ ] Test views are not used for training, validation tuning, or scene editing
- [ ] Scores are produced by `scripts/evaluate.sh` from method artifacts
- [ ] Evaluation code does not import from `method/`
- [ ] Training iterations and resource-related metrics are reported
- [ ] Relighting scores are reported when relighting artifacts are present
- [ ] No external object geometry, extra captured views, or test-image
      post-processing is used
