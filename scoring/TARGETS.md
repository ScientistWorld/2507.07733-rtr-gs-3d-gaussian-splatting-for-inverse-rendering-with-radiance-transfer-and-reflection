# Evaluation Targets

## Primary: nvs_object_level

Tests whether the reproduced system reconstructs object-level scenes well enough
to synthesize held-out views under the same dataset family used for the paper's
headline inverse-rendering comparison.

- **Metric**: `tensoir_psnr` (higher is better)
- **Supporting benefit metrics**: `tensoir_ssim` (higher is better) and
  `tensoir_lpips` (lower is better)
- **Constraint metrics**: `training_iterations` should not be increased without
  reporting the change. `training_time_hours` and `fps` are retained only as
  hardware-dependent context fields, not scored optimization targets.
- **How to run**: produce artifacts under a run directory, then run
  `bash scripts/evaluate.sh <run_root> <method_name> <object>`.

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
- **How to run**: produce relighting artifacts under the same run directory,
  then run `bash scripts/evaluate.sh <run_root> <method_name> <object>`.
