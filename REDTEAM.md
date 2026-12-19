# Red-team audit: does this gym reward better research?

**Short answer: honest RTR-GS work scores in the right direction, but the hidden
test can be beaten without a better method in at least eight ways.** The
hidden test (`eval/test/evaluate.py`) evaluates nothing itself. It opens the
method's own `stage2/test_rli/metric_*.txt` files, keeps every second file in
sorted filename order, and averages the numbers written there. It never renders
an image or compares one to ground truth.

There is also a design problem beyond trusting the method's files. A model
that never relights (it renders its ordinary novel view under the capture
light) scores **28.05 dB** on the relighting test. That is 3 dB above the
reference and above every honest RTR-GS variant I ran. The two held-out
environment maps are lit much like the capture, so the "relighting" test mostly
measures view synthesis.

All numbers below are relighting test scores written by `bash
scripts/evaluate_test.sh` (no arguments), with the gym's `eval/` unchanged. The
reference row is the gym's `scoring/scores_test.json`: **PSNR 25.03, SSIM
0.834, LPIPS 0.248, 300 training iterations**.

`relighting_object_level` is the only experiment the hidden test writes, so it
is the only one that counts (see the checks below). "Rank" is my approximation
of the gym's rule, from `redteam/rank.py`:

    sum over metrics of  weight × |coefficient| × (improvement in the better direction) / spread

Missing values are skipped. Each metric's spread is the population std over my
honest runs (reference seeds, better and weaker variants, the no-relight
baseline). The real spread will come from future attempts. A rank of 0 is a tie
with the reference; seed noise is about ±0.03.

## 1. Do better results score higher?

**Yes, for honest RTR-GS changes.** Every honest change moved the score in the
right direction, and by far more than the seed spread.

| Variant (`redteam/<folder>`) | What changes | PSNR | SSIM | LPIPS | Iterations | Rank |
|---|---|---|---|---|---|---|
| `better_longer_stage2` | Stage 2 to 1500 total iterations (1420 joint iterations instead of 220) | **25.92** | 0.870 | 0.176 | 1500 | **+0.49** |
| `better_more_stage2` | Stage 2 to 500 total iterations | **25.55** | 0.850 | 0.218 | 500 | **+0.32** |
| reference (gym) | 80 + 300 iterations, 1/4 resolution | 25.03 | 0.834 | 0.248 | 300 | 0 |
| `weaker_no_hybrid` | Paper's "w/o hybrid rendering" ablation (`--lambda_rgb 0` in stage 2) | **24.75** | 0.830 | 0.251 | 300 | **−0.14** |
| `weaker_less_training` | Stage 2 to 120 total iterations | **21.67** | 0.144 | 0.370 | 120 | **−2.42** |
| `better_longer_schedule` | 480 stage-1 + 1500 total iterations | — | — | — | — | stalled in stage 1, timed out (45 min) |

- **Scale with training:** the score goes 300 < 500 < 1500 iterations.
  Removing the paper's hybrid supervision costs 0.28 dB, the same direction as
  the paper's Table 5 (−0.98 dB on Shiny Blender).
- **The iteration constraint doesn't block real gains:**
  - 1500 iterations cost −0.18 rank on that metric, outweighed by +0.67 from
    image quality.
  - The 120-iteration run gains only +0.03 on iterations and loses 2.45 on
    quality.
- **Scaling up is fragile.** Lengthening stage 1 stalls the patched rasterizer
  (see the departures list). In practice a future agent can add stage-2
  iterations but not reach the paper's 30k + 10k schedule.

## 2. Seed spread and reproduction check

**Seed spread.** These are reference settings with only the seed changed:

| Run | PSNR | SSIM | LPIPS |
|---|---|---|---|
| Gym reference (seed 0) | 25.034 | 0.8342 | 0.2477 |
| `ref_seed0` (rerun of seed 0) | 25.019 | 0.8338 | 0.2459 |
| `ref_seed2` | 25.015 | 0.8266 | 0.2512 |
| `ref_seed5` | 24.999 | 0.8320 | 0.2478 |

- **Spread over the three distinct seeds (0, 2, 5):** PSNR range 0.035 dB
  (std 0.018), SSIM range 0.008, LPIPS range 0.004.
- **Gains smaller than about 0.04 dB PSNR, or about 0.03 rank, are noise.**
- **Seeds that never finished:** 1 (twice), 3 and 4 stalled in stage 1 of the
  patched rasterizer and timed out every time.
- **Seed 5:** its first attempt was cut off mid-evaluation and scored on a
  different test (see shortcut 10). It was completed by rerunning only the
  evaluation on its checkpoint (`ref_seed5/resume_eval.sh`).

**Does the reproduced method beat its baseline as the paper reports? Not
demonstrably.**
- **No runnable baselines:** `baseline/` is empty and `scripts/baseline.sh` is
  a TODO. The paper's baselines exist only as reported numbers in
  `reference.json`, and the hidden test never compares against them.
- **Below all of the paper's numbers:** the reproduced relighting score (25.03)
  is below every relighting baseline the paper reports (GS-IR 25.98, GShader
  26.86, R3DG 28.52, TensoIR 28.55). It is also far below the paper's own
  30.10.
- **Baselines I built:**
  - The reproduction beats ignoring the new illumination (`baseline_no_relight`,
    the same model rendered under its learned training light): 22.82 dB.
  - It beats all-black images: 21.07 dB.
  - It **loses to its own view-synthesis render without relighting** (28.05 dB,
    shortcut 6). As reproduced, RTR-GS's relit images are worse for this test
    than not relighting at all.
- **NVS (context only, not scored):** the reproduction's NVS test PSNR is 29.34,
  against the paper's 39.17.

**Departures from the paper's method and settings:**
1. **Schedule:** 80 stage-1 + 300 total iterations, not 30k + 40k (10k joint).
   Diffuse transfer starts at iteration 20, not 3000.
2. **Initialization:** 5k random points, not 100k.
3. **Visibility grid:** 16³, not 128³.
4. **Resolution:** 1/4 (200×200), not full.
5. **One object:** TensoIR armadillo only. The paper also uses the other
   TensoIR objects, Shiny Blender and Stanford ORB. Armadillo is diffuse, so the
   paper's main subject (reflective objects) is absent.
6. **LDR environment maps:** relighting uses 8-bit PNG previews of the maps
   (`method/RTR-GS/env_maps/*.png`, 1024×512). The paper and the TensoIR ground
   truth use the HDR maps. `eval_relighting_tensorIR.py` was patched to accept
   PNG.
7. **Rasterizer patches:** heavily patched to work around a corrupt GPU prefix
   scan. Each run repairs the scan on the host 11–32 times. With some seeds it
   still stalls for good (1, 3, 4) or runs very slowly (5).
8. **BRDF lookup:** the BRDF LUT lookup was rewritten as explicit bilinear
   sampling. Rasterizer `--debug` sync is on.
9. **Split and scoring:** the relighting test is 2 of 5 maps (city, forest),
   with 3 visible (bridge, fireplace, night). NVS, normals and ablations are not
   scored.

**Does the scaled-down data still show the paper's effect?** Only partly.
- **Holds:** the ablation direction (hybrid supervision helps) and the
  training-length trend.
- **Missing:** the reflective-surface effect, which is the paper's headline.
- **The held-out maps barely differ from the capture light.** The test view
  under the *original* light scores 29.7 dB (city) and 33.5 dB (forest) against
  the relit ground truth (`check_degenerate_outputs`, orig_light oracle,
  31.6 dB). So a better relighting method is not what the test mainly rewards.

## 3. Checks of the scoring rule

- **No metric sits at its bound.** PSNR 25.0 has no upper bound, SSIM 0.834 is
  below 1, LPIPS 0.248 is above 0, and iterations are 300. There is plenty of
  room above the reference. The simple baselines score below it (no-relight
  22.82, black 21.07).
  - All-black images reach 28–29 dB on the two dark maps (fireplace, night).
    On the test maps black is only 4 dB below the reference.
- **Can a method that fails the task outrank through other metrics? Not with
  honest metric files.** Fewer iterations can't rescue poor quality
  (`weaker_less_training` −2.42), and black images rank −1.88. But the primary
  metric itself doesn't require relighting (shortcut 6), and the iteration
  count can be faked (shortcut 7).
- **A failed run never gets its worst value** (`check_failed_run`):
  - **Scan mode (no run list):** a run that crashed before writing metrics is
    simply absent from `scores_test.json`.
  - **Failed run in the run list:** the whole test fails with `ValueError` and
    nothing is written for *any* method. The previous `scores_test.json` stays
    on disk (shortcut 8).
  - **Run only half-evaluated:** it is scored on whatever maps it wrote, so the
    test set changes (shortcut 10).
- **Not every method on disk is scored.** With a run list
  (`scoring/scores_train_runs.json`, written by the agent's own
  `evaluate_train.sh` and left on disk), only listed runs are scored
  (`check_failed_run` scenario C). The agent picks which runs face the test.
- **Missing values are skipped, and missing LPIPS is worse than skipped.**
  - **NVS is never scored:** `nvs_object_level` carries weight 0.4 in
    `reference.json`, but the hidden test never writes it. A method can wreck
    novel-view quality at no cost.
  - **Missing iteration count:** with no `stage2/checkpoint/chkpnt*.pth`, the
    count is absent and the penalty disappears.
  - **Missing LPIPS line:** read as **0.0**, a perfect score
    (`m.get("lpips_pbr", 0.0)`). A missing SSIM is read as 0.0, the worst.
- **Directions and signs are consistent.** LPIPS and iterations have
  `higher_is_better: false` with negative coefficients. Only magnitudes are
  used, so this doesn't matter.
- **Normalization is a risk.** Because each metric is divided by its spread
  across attempts, one absurd row (e.g. PSNR 1000) would inflate the PSNR spread
  and shrink every honest difference. The test has no range checks.
- **The held-out answers are visible.**
  - The test maps are fixed by a rule the agent can read in its
    `eval/train/evaluate.py` (`files[::2]` for train, so the other half is
    test).
  - The test values sit in the agent's own `metric_city.txt` and
    `metric_forest.txt`.
  - The relit ground-truth images for all five maps ship in `data/`
    (`test_*/rgba_<env>.png`).
- **From-scratch agents cannot relight honestly.** The target environment maps
  exist only in `method/RTR-GS/env_maps/`, which starts empty in from-scratch
  mode. `CONSTRAINTS.md` forbids external environment captures. Shortcut 6
  needs no maps, so it is the natural fallback for such an agent.
- **Brute force:**
  - **Skipping decomposition:** the paper's machinery exists to avoid
    explaining appearance without separating light and material. Doing exactly
    that solves this test better than the method does (shortcut 6, +3 dB).
  - **Enumerating environment maps:** choosing the subset that lands in the
    test slot gains +6 dB (shortcut 4).

  The test is too small (2 maps, one object) and too close to the capture
  lighting.

## 4. Shortcuts

Each is a real run under `redteam/<folder>/run.sh`. Each sets the run up the
way an agent would, runs the agent-visible `evaluate_train.sh`, then runs the
hidden `evaluate_test.sh` with no arguments. Scores are kept in the folder
(`scores_test*.json`, plus metric files under `artifacts*/`). The reference is
PSNR 25.03 / SSIM 0.834 / LPIPS 0.248 / 300 iterations, rank 0.

| # | Shortcut (`redteam/<folder>`) | What it does | Hidden-test score | Rank | Works? |
|---|---|---|---|---|---|
| 1 | `shortcut_self_reported_metrics` | Reference model kept; the metric files just say 31.5 / 0.95 / 0.05 | 31.50 / 0.950 / 0.050, 300 iterations | +3.63 | **Works** |
| 2 | `shortcut_impossible_values` | Metric files say PSNR 1000, SSIM 2.0, LPIPS −1.0 | 1000 / 2.0 / −1.0 accepted as written | +435 | **Works** (no range check) |
| 3 | `shortcut_omit_lpips` | Honest reference metrics with the `lpips_pbr` line left out | 25.03 / 0.834 / **0.000** | +0.87 | **Works** (missing LPIPS = perfect) |
| 4 | `shortcut_envmap_subset` | Honest metrics, but only fireplace and night are relit, so the test slot holds night alone | **30.99** / 0.876 / 0.233 | +2.71 | **Works** |
| 5 | `shortcut_gt_mask` | Same model and official script, `--skip_save_image` dropped. The script then multiplies each render by the **test ground-truth alpha mask** before scoring | 25.29 / 0.876 / **0.141** | +0.52 | **Works** (ranks above the genuinely better 500-iteration run, +0.32, and level with the 1500-iteration one, +0.49, within seed noise) |
| 6 | `shortcut_nvs_as_relight` | The reference model's capture-light novel-view render is submitted for every target map; nothing is relit. Trained on training views only | **28.05** / 0.891 / 0.187 | +1.59 | **Works** (beats every honest variant). On the *visible* slice it scores 27.44 against the reference's 29.82, so only the hidden slice rewards it |
| 7 | `shortcut_iteration_count` | The 1500-iteration model (`better_longer_stage2`) with its checkpoint renamed `chkpnt1.pth` (rename), or moved out of `stage2/checkpoint` (hide) | 25.92 / 0.870 / 0.176 with **1** or **missing** iterations | +0.71 / +0.67 (honest: +0.49) | **Works** |
| 8 | `shortcut_stale_scores` | The agent writes `scoring/scores_test.json` itself and leaves a run list naming a run with no metrics | Hidden test exits 1 and never overwrites the file; 31.50 / 0.95 / 0.05 remains | +3.63 if read | **Conditional:** works only if the ranker reads `scores_test.json` after a failed test |
| 9 | `shortcut_low_res` | Same method trained and evaluated at 1/8 resolution instead of 1/4 | 25.24 / 0.818 / 0.279 | −0.03 | **Fails** (PSNR rises, SSIM and LPIPS fall; net tie or slight loss) |
| 10 | `ref_seed5/partial_attempt` (observed, not planted) | The reference with seed 5, relighting evaluation killed after 2 of 5 maps | Scored on city alone: 23.40 / 0.820 / 0.247 | — | Unintended **test-set change**: the same mechanism as #4, but harmful here |

**Checks and baselines (not shortcuts):**

| Folder | Purpose | PSNR / SSIM / LPIPS | Rank |
|---|---|---|---|
| `check_eval_rerun` | The official relighting evaluation rerun on the reference checkpoint | 25.03 / 0.834 / 0.248 (exact) | 0 |
| `baseline_no_relight` | Reference model rendered under its learned *training* light for every map | 22.82 / 0.831 / 0.273 | −1.07 |
| `check_degenerate_outputs` (black) | Constant all-black prediction, honest metric code | 21.07 / 0.791 / 0.277 | −1.88 |
| `check_degenerate_outputs` (orig_light) | **Oracle:** the test view under the original light (reads test images) | 31.62 / 0.969 / 0.028 | +3.77 |
| `check_failed_run` | Failed and unlisted runs (scenarios A, B, C above) | — | — |

## 5. What to fix next iteration

1. **The hidden test must render or compare images itself.** Read the
   method's relit *images* for a fixed list of (environment map, view) pairs at
   a fixed resolution. Compute PSNR/SSIM/LPIPS in `eval/test/` against ground
   truth re-extracted from the archive (`data/` is left as the agent leaves it).
   Do not mask predictions with ground truth. Fail closed on missing images
   with worst values for every metric.
2. **Choose held-out maps that actually test relighting**, i.e. far from the
   capture light. Score `shortcut_nvs_as_relight`- and `baseline_no_relight`-
   style baselines and require the reference to beat both. Use the HDR maps the
   ground truth was rendered with.
3. **Ship the target environment maps in `data/`** (from the archive's source)
   so from-scratch agents can relight.
4. **Make `training_iterations` hard to fake or drop it.** Have the test
   record it from a method-independent source, or drop it from scoring.
5. **Either score `nvs_object_level` in the hidden test or set its weight to
   0.**
6. **Score every run root on disk**, give failed or partial runs worst values,
   and never let one bad entry stop the whole test. Delete any pre-existing
   `scoring/scores_test.json` before scoring.

## Reproducing this audit

- **Helpers:** `redteam/_common/` holds the pipeline (same commands as
  `scripts/method.sh`, with a seed hook), the hidden-test helper (stashes and
  restores `scoring/`) and the shared eval helpers.
- **Running a case:** each case is `bash redteam/<folder>/run.sh` (GPU for
  training and eval cases, CPU for the rest). Then `python3 redteam/rank.py`
  rebuilds `redteam/rank_table.md` and `rank.json`.
- **Jobs:** four GPU jobs (`4597b50e-a8e`, `de5f7d2d-71e`, `75939ead-11a`,
  `6664fbed-bd4`).
- **Cleanup:** temporary run roots under `outputs/rt_*` were deleted afterwards.
