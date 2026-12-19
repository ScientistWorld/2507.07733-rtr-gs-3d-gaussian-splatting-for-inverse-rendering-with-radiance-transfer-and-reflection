# Evaluation Targets

Every target below is an experiment in `scoring/scores.json`. The scores come
from `bash scripts/evaluate.sh` (visible slice: `scripts/evaluate_train.sh`;
hidden slice: `scripts/evaluate_test.sh`). Both scripts take no arguments and
score every attempt under `outputs/`.

| Experiment | Kind | Metrics |
|---|---|---|
| `nvs_object_level` | constraint | `tensoir_psnr` ↑ (primary), `tensoir_ssim` ↑, `tensoir_lpips` ↓ |
| `relighting_object_level` | benefit | `tensoir_psnr` ↑ (primary), `tensoir_ssim` ↑, `tensoir_lpips` ↓ |
| `relighting_rotated_light` | benefit | `tensoir_psnr` ↑ (primary), `tensoir_ssim` ↑, `tensoir_lpips` ↓ |

## Experiments

### nvs_object_level (constraint)

Held-out novel views under the capture light. Gains in relighting should not
come from giving up view-synthesis quality.
- **Reference:** 41.77 / 0.991 / 0.009.
- **Paper average over four TensoIR objects:** 39.17 / 0.985 / 0.021.

### relighting_object_level (benefit)

Held-out views relit with the paper's five TensoIR environment maps, after the
evaluator's shared per-channel scale.
- **Reference:** 34.72 / 0.965 / 0.037.
- **Paper:** 30.10 / 0.944 / 0.053.

### relighting_rotated_light (benefit)

Held-out views relit with the capture light rotated by 240°, using the same
scale. This experiment is not in the paper.
- **Reference:** 33.90 / 0.964 / 0.032.

## Context

The reference numbers above are the gym reference (`RTR-GS` in
`scoring/reference.json`). Simple non-relighting baselines score well below it
on the held-out slice:
- **Capture-light render copied to every map:** 29.20 / 0.931 / 0.049 on the
  maps, 28.35 on the rotated light.
- **Capture render with a per-map colour ratio:** 32.11 / 0.951 / 0.043 on the
  maps, 28.36 on the rotated light.

A failed attempt (any required image missing) scores 0 / 0 / 1 everywhere.
