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

## Primary: relighting_object_level

Tests whether the learned object representation can render the same scene under
held-out illumination conditions, matching the relighting side of the paper's
core inverse-rendering claim.

- **Metric**: `tensoir_psnr` averaged over available relighting environments
  (higher is better)
- **Supporting benefit metrics**: `tensoir_ssim` (higher is better) and
  `tensoir_lpips` (lower is better)
- **Constraint metrics**: `training_iterations` should be reported so relighting
  gains cannot be obtained silently by scaling optimization far beyond the
  reproduced setting.
- **How to run**: run `bash scripts/method.sh` with relighting enabled or
  `bash scripts/reproduce.sh`; both finish by calling
  `bash scripts/evaluate.sh <run_root> RTR-GS <object>`.
