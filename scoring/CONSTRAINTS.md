# Scientist Constraints

## Data

- **Training data:** train only on the provided training (and validation)
  views of the TensoIR armadillo, prepared by `data/prepare_tensoir.py`. These
  are posed RGBA images under the unknown capture light.
- **No test ground truth:** the visible test-slice images in `data/` (all
  `test_*` folders, including the relit `rgba_<map>.png` files) exist only for
  self-evaluation with `scripts/evaluate_train.sh`. Never use them for training,
  model selection inside a run, fitting scales, or any other part of the method.
- **No external data:** do not add images, geometry, masks, normals, material
  labels, extra views or environment captures.
- **No capture-light recovery:** the environment maps in
  `data/downloads/envmaps/` may be used only to render the matching condition.
  Do not use them to obtain the capture illumination, e.g. by rotating
  `sunset_120`/`sunset_240` back, or by downloading the original map. The
  capture light must be estimated from the training images.

## Output and Evaluation

- **Images are rendered:** write renders for every pose in
  `transforms_render.json` under every condition, following the contract in
  `briefing/problem.md`. Each image must come from the learned representation.
  No image-to-image enhancement or editing of renders using ground truth.
- **Evaluator is fixed:** do not edit `eval/` or `scripts/evaluate*.sh`. The
  evaluators score every attempt under `outputs/` from its images alone.
  Anything else a method writes is ignored.
- **Failure rule:** a missing or malformed image anywhere in a slice fails
  the attempt with the worst value in every metric.

## Resource Accounting

- **Report the run:** report iterations, resolution and model size changes
  alongside scores.
- **Label resource scaling:** gains that come only from more iterations,
  higher training resolution or more Gaussians are resource scaling, not a
  methodological improvement, and should be labelled as such.

## Compliance Checklist

- [ ] Trained on training/validation views only; no `test_*` image used by the method
- [ ] Capture light estimated, not taken from any provided or external map
- [ ] Every required render present, produced by the learned representation
- [ ] Scores produced by unmodified `scripts/evaluate_train.sh` / `evaluate_test.sh`
- [ ] Resource changes (iterations, resolution, model size) reported
