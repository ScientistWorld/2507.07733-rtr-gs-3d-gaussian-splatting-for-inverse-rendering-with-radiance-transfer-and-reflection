# Evaluation

How success is measured. This file describes the metrics, slices and scoring
procedure, not how any particular method achieves its results.

## What Is Scored

Each attempt is a directory `outputs/<attempt>/` whose `renders/` follow the
output contract in `problem.md`. The evaluators score each attempt only from
those PNG images:
- metric files, logs, checkpoints and flags written by a method are ignored;
- every attempt directory on disk is scored;
- stale score files are deleted before scoring.

| Experiment | Conditions (visible / held-out slice) | Measures |
|---|---|---|
| `nvs_object_level` | `capture` / `capture` | novel views under the capture light |
| `relighting_object_level` | `courtyard`, `snow` / `bridge`, `city`, `fireplace`, `forest`, `night` | relighting under new environment maps (the held-out maps are the paper's five TensoIR maps) |
| `relighting_rotated_light` | `sunset_120` / `sunset_240` | relighting under the capture light rotated about the vertical axis: the same light energy and spectrum, but shadows and shading move |

- **Slices:**
  - Visible: test views `test_000-024` and `test_100-124`, scored by
    `scripts/evaluate_train.sh` into `scoring/scores_train.json`.
  - Held-out: `test_025-099` and `test_125-199`, scored by
    `scripts/evaluate_test.sh` into `scoring/scores_test.json`.
- **Comparable difficulty:** both slices cover the two elevation rings of the
  test cameras.

## Metrics

Computed at 200 × 200 px. Larger predictions (2×, 4×, 8×) are box-downsampled.

- **Ground truth:** the 800 px ground truth is box-downsampled 4× and
  composited on black with its alpha.
- **Masking:** predictions are multiplied by the ground-truth alpha. This is the
  same for every attempt and follows the paper's evaluation code.
- **Ceiling:** a perfect capture-light prediction scores about 44.3 dB PSNR,
  because edge pixels are weighted by alpha twice.

The metrics are:
- **PSNR** (dB, higher is better): per image, then averaged.
- **SSIM** (higher is better): 11 × 11 Gaussian window, σ = 1.5.
- **LPIPS** (lower is better): VGG, v0.1 linear weights, inputs in [0, 1].

## Albedo and Illumination Scale

Material colour and light intensity can only be recovered up to a scale. The
relighting experiments therefore apply one per-channel scale per attempt and
slice, shared by every relit image of both relighting experiments:
- It is the median ratio of ground truth to prediction in linear colour, taken
  over interior object pixels.
- It is clamped to [0.1, 10].
- It is the image-space analogue of the paper's channel-wise albedo scaling.

Novel-view images are not scaled.

## Failure Rule

If any required image is missing, unreadable, or the wrong size, the attempt
fails. This includes images missing for a single condition or view. A failed
attempt gets the worst value of every metric in every experiment: PSNR 0,
SSIM 0, LPIPS 1.

## Ranking

Rank against the reference attempt is:

`sum over experiments and metrics of weight × |coefficient| × (improvement in the metric's better direction) / spread across attempts`

| Experiment | Weight | PSNR | SSIM | LPIPS |
|---|---|---|---|---|
| `nvs_object_level` | 0.3 | 1.0 | 0.3 | 0.3 |
| `relighting_object_level` | 0.4 | 1.0 | 0.3 | 0.3 |
| `relighting_rotated_light` | 0.2998 | 1.0 | 0.3 | 0.3 |

The columns are the metric coefficients (magnitudes). Weights and coefficients
are in `scoring/reference.json`; two inactive paper experiments carry weight
0.0001 each. No metric depends on wall-clock time, and the iteration count is
not scored.

## Reference and Paper Numbers

- **Gym reference:** the reproduced method's held-out scores are stored under
  `RTR-GS` in `scoring/reference.json`.
- **Paper numbers:** kept under `_paper_*` keys as context. The paper averages
  four TensoIR objects at 800 px and fits the scale from predicted albedo.
  - NVS: 39.17 / 0.985 / 0.021.
  - Relighting: 30.10 / 0.944 / 0.053.
