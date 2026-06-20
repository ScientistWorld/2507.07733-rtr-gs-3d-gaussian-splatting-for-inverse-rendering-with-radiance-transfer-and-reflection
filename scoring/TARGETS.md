# Evaluation Targets

## Primary: nvs_object_level

Tests whether the reproduced system reconstructs object-level scenes well enough
to synthesize held-out views under the same dataset family used for the paper's
headline inverse-rendering comparison.

- **Metric**: `tensoir_psnr` (higher is better)
- **Supporting benefit metrics**: `tensoir_ssim` (higher is better) and
  `tensoir_lpips` (lower is better)
- **Constraint metrics**: `training_iterations` and `training_time_hours`
  should not be increased without reporting the change, and `fps` should not be
  sacrificed to obtain reconstruction quality.
- **How to run**: run `bash scripts/method.sh` to produce artifacts under a run
  directory, then run `bash scripts/evaluate.sh <run_root> RTR-GS <object>`.
