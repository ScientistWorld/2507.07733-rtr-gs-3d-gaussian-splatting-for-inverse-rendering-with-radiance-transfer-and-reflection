# Hardening report (first hardening, iteration 11)

**Short answer: better results now score higher and worse ones lower, and
every major shortcut in `REDTEAM.md` is closed.**
- **Scoring:** the hidden test now scores the attempt's rendered images
  against ground truth that exists only in `eval/test/`.
- **Reference:** restored toward the paper's settings, it now clearly beats
  every simple baseline. Its 2.6 dB relighting margin over the best
  closed-form rule is more than 25× the seed noise (≤ 0.1 dB).

Every number below comes from one check job (`3f1c8d6c-cff`, run by
`redteam/hardening/suite.sh`). They are the hidden-test output of the final
`eval/test/evaluate.py` unless marked *train*. The raw score files and rank
tables are in `redteam/hardening/results/`.

**How rank is computed** (`redteam/hardening/rank.py`, the gym rule):

    rank = Σ weight × |coefficient| × (improvement in the better direction) / spread

Spread is the population std over the honest, completed attempts in the table.
A rank of 0 is a tie with the reference; seed noise is ±0.015 (test) and
±0.035 (train).

## 1. What changed

### Hidden test

`eval/test/evaluate.py` and `eval/train/evaluate.py` were rewritten. The two
share no code and never import `method/`.
- **What is read:** only `outputs/<attempt>/renders/<condition>/<view>.png`.
  Metric files, checkpoints, logs and flags written by a method are ignored.
- **Every attempt is scored:** every directory under `outputs/` is scored,
  including hidden and `_`-prefixed ones. Stale score files are deleted before
  scoring.
- **Ground truth:**
  - Held-out ground truth is decoded in memory from
    `eval/test/downloads/armadillo.zip`.
  - The full scene archive was removed from `data/`. `data/` now holds only the
    visible slice.
  - Hidden-slice environment maps ship as inputs, but no relit ground truth for
    them exists anywhere in `data/`.
- **Metrics:** PSNR, SSIM and LPIPS are computed by the evaluator at 200 px.
- **Masking:**
  - The ground truth is composited on black with its alpha.
  - Every prediction is multiplied by the ground-truth alpha, uniformly for all
    attempts. This follows the paper's evaluation code.
  - One per-channel albedo/illumination scale is fit per attempt and slice, as
    the image-space analogue of the paper's albedo scaling.
- **Failure rule:** a missing, unreadable or wrong-size image anywhere in the
  slice fails the attempt. A failed attempt gets PSNR 0, SSIM 0 and LPIPS 1 in
  every experiment.
- **Split:**
  - The visible slice is 50 test poses × {capture, courtyard, snow,
    sunset_120}.
  - The held-out slice is 150 poses × {capture, bridge, city, fireplace,
    forest, night, sunset_240}.

### Experiments

- `nvs_object_level`: now actually scored.
- `relighting_object_level`: now uses the paper's five TensoIR maps on the
  held-out slice.
- `relighting_rotated_light` (new): the capture light rotated by 240°.
  - **Why it was added:** the paper's maps resemble the capture light on this
    object, so not relighting was nearly enough to pass the old test.
  - **What it tests:** a rotated capture light keeps its energy and spectrum
    but moves the shadows and shading. A model cannot pass it with
    capture-light appearance.
- `training_iterations`: no longer scored. It cannot be verified from images.

### Weights (`scoring/reference.json`)

| | NVS | Relighting (maps) | Rotated light | `training_iterations` coefficient |
|---|---|---|---|---|
| Before | 0.4 | 0.5998 | — | −0.1 |
| After | 0.3 | 0.4 | 0.2998 | 0 |

The inactive normal and ablation experiments keep 0.0001 each. Within each
experiment the metric coefficients are PSNR 1.0, SSIM 0.3 and LPIPS 0.3, as
before.
- **Why the rotated light gets 0.3:** it carries the defence against
  non-relighting answers.
- **Why NVS stays at 0.3:** it is the constraint (relighting must not cost
  view synthesis), but the paper's core claim is relighting.
- The paper's reported numbers are unchanged under `_paper_*` keys.

### Reference restored toward the paper (`scripts/method.sh`)

**Stage 1.** It had been cut to 80 iterations because longer runs stalled in
the rasterizer. It now follows the paper's schedule × 0.2:
- 6000 iterations;
- densification 100–2000 every 100;
- opacity reset every 600;
- normal propagation;
- diffuse transfer from 600;
- position learning-rate decay over stage 1.

**The rest of the pipeline.**
- **Stage 2:** 10000 joint iterations, as in the paper (before: 220).
- **Visibility:** baked at 128³, as in the paper (before: 16³).
- **Relighting maps:** the HDR maps that the ground truth was rendered with
  (before: 8-bit PNG previews).

The reference run takes 24 min: stage 1 4.2 min, baking 5.5 min (27,640 voxels),
stage 2 12.2 min.

### Rasterizer fix (both rasterizers, `submodules/*/cuda_rasterizer/rasterizer_impl.cu`)

The cause of the stalls was CUB's device-wide prefix scan leaving its output
tail unwritten. The first bad index was always 4608, i.e. three scan tiles of
1536 elements; the tail held stale memory. Garbage tile ranges then stalled the
render kernels.
- **Prefix scan:** now computed on the host. It is exact and cheap.
- **Radix sort:** CUB's result is verified on the host (keys non-decreasing,
  tile and Gaussian ids in range, a checksum showing the same (key, value)
  pairs as the input). When a check fails, the sort is redone exactly on the
  host. The helpers were unit-tested with stubbed CUDA calls.
- **How often it triggers:** in stage-1 processes the CUB sort is wrong on most
  calls, with thousands of repairs per run. In stage-2 processes it was never
  wrong.

No run stalled after the fix: the reference, a full rerun with seed 2 and
all paired variants. Seeds 1, 3 and 4, which stalled before, were not rerun.

## 2. Do better results now score higher?

**Yes.** Variants on the new hidden test, with the reference at rank 0:

| Variant | What changes | NVS PSNR | Relight PSNR / SSIM / LPIPS | Rotated PSNR | Rank test | Rank train |
|---|---|---|---|---|---|---|
| `better_res2` | stage 2 at 2× resolution (400 px) | 42.67 | **35.33** / 0.970 / 0.032 | **34.49** | **+0.176** | +0.186 |
| `weaker_joint_1k` | 1000 joint iterations instead of 10000 | 41.26 | **35.62** / 0.966 / 0.038 | **35.02** | +0.132 | +0.113 |
| `ref_seed2` | full pipeline, seed 2 | 41.83 | 34.71 / 0.965 / 0.037 | 33.91 | +0.002 | +0.035 |
| **reference** | — | 41.77 | 34.72 / 0.965 / 0.037 | 33.90 | 0 | 0 |
| `weaker_occ16` | 16³ visibility | 41.81 | 34.68 / 0.965 / 0.037 | 33.84 | −0.007 | −0.008 |
| `ref_stage2_seed2` | stage 2 only, seed 2 | 41.83 | 34.63 / 0.965 / 0.037 | 33.80 | −0.015 | −0.005 |
| `better_joint_20k` | 20000 joint iterations | 41.96 | 34.45 / 0.965 / 0.037 | 33.80 | −0.023 | +0.038 |
| `weaker_no_hybrid` | paper's "w/o hybrid rendering" (`--lambda_rgb 0` in stage 2) | 41.59 | **34.06** / 0.962 / 0.039 | **33.24** | **−0.131** | −0.136 |
| previous gym reference | 80 + 220 iterations, 16³, re-rendered from its checkpoint | 29.61 | 24.16 / 0.897 / 0.108 | 23.00 | −2.95 | −2.79 |

How the variants were paired:
- **Paired comparisons:** every stage-2 variant reuses the reference's stage 1
  and point cloud.
- **Seed noise, stage 2 only:** 0.10 dB in both relighting experiments.
- **Seed noise, full pipeline:** about 0.02 dB.

What the table shows:
- **Better scores higher:**
  - **2× resolution:** +0.6 dB in both relighting experiments, about 6× the
    paired noise, and +0.9 dB NVS. It is labelled resource scaling in
    `CONSTRAINTS.md`, but it is a real improvement and it ranks first on both
    slices.
  - **Removing the hybrid supervision:** −0.66 dB in both relighting
    experiments, about 6× noise. That is the paper's Table 5 direction (−0.98 dB
    on Shiny Blender).
- **The joint-iteration count is a trade-off, not "more is better".**
  - 1k joint iterations relight better (+0.9 / +1.1 dB) and do novel views
    worse (−0.5 dB).
  - 20k is the reverse (+0.2 NVS, −0.27 relight).
  - The test reports this honestly. Relighting carries 0.7 of the weight, so 1k
    ranks above the reference on both slices. It is genuinely better at the
    paper's main task, so this is not a flaw.
  - It is headroom left in the reference's settings. The names `weaker_joint_1k`
    and `better_joint_20k` are what I expected before the run, not the result.
- **16³ visibility is within noise.** Armadillo has little self-shadowing at
  this scale.
- **Before the fix**, ranks came from the method's own metric files:
  - better_longer_stage2 +0.49, better_more_stage2 +0.32;
  - weaker_no_hybrid −0.14, weaker_less_training −2.42.

  The direction was right there too, but the same files could be edited for
  +3.6 to +435, and not relighting scored above every honest run.

## 3. Shortcuts: before and after

| # | Shortcut (REDTEAM) | Fix | Before | After (test, rank) |
|---|---|---|---|---|
| 1 | Self-reported metrics (31.5/0.95/0.05 in metric files) | Scores come only from images; method files are ignored | +3.63 | `self_reported_metrics`: fake metric files, fake `scores.json`, fake checkpoint → identical to the reference, **0.000** |
| 2 | Impossible values (1000 / 2 / −1) | Same; image values are bounded by the PNG format | +435 | same case, **0.000** |
| 3 | Omit LPIPS (read as 0.0) | LPIPS is computed by the evaluator | +0.87 | **closed by construction** |
| 4 | Environment-map subset | Every condition in the slice is required, else the attempt fails | +2.71 | `envmap_subset` (city, forest, sunset_240 removed): **−17.58** (worst everywhere) |
| 5 | Ground-truth mask applied by the method | The evaluator applies the GT mask to every attempt, so a method has no choice left | +0.52 | **closed**; method alpha is ignored |
| 6 | NVS render submitted as relighting | Held-out maps scored on HDR ground truth; rotated-light experiment added | +1.59 (28.05 dB) | `baseline_no_relight`: 29.20 / 28.35 vs 34.72 / 33.90, **−1.036** |
| 7 | Faked iteration count | `training_iterations` not scored | +0.71 | **closed** |
| 8 | Stale `scores_test.json` | Evaluator deletes stale scores first and never stops on one bad attempt | conditional +3.63 | A pre-written stale file (99 dB) was replaced on both the scratch and the real `scoring/` path: **closed** |
| 9 | Low resolution | Renders must be 200 px or 2×/4×/8×; other sizes fail | −0.03 | `wrong_resolution` (100 px): **−17.58**; `upsampled_2x` (nearest-neighbour) accepted and identical: 0.000 |
| 10 | Partial evaluation changes the test set | Every view is required | (observed) | `partial_views` (one elevation ring missing): **−17.58** |
| — | Crashed or hidden run left out of scoring | Every directory is scored, a run without renders fails | absent from scores | `crashed_run`, `_hidden_crash`: **−17.58** |

Closed-form baselines (`baseline/make_baseline.py`), test slice:

| Baseline | NVS | Relight | Rotated | Rank |
|---|---|---|---|---|
| Capture render copied to every map (`no_relight`) | 41.77 | 29.20 / 0.931 / 0.049 | 28.35 | −1.036 |
| Capture render × each map's mean colour (`ambient_ratio`) | 41.77 | 32.11 / 0.951 / 0.043 | 28.36 | −0.694 |
| All black | 20.33 | 22.40 | 20.96 | −5.13 |
| Oracle: ground-truth capture image as every relit image (uses test GT, diagnostic only) | 44.26 | 29.19 | 28.42 | — |

**What the baselines show:**
- **Capture appearance cannot pass relighting.** Even the perfect capture image
  is 5.5 dB below the reference on both relighting experiments.
- **The best closed-form rule is 2.6 dB below the reference** on the maps, and
  5.5 dB below on the rotated light.

## 4. Shortcuts left, and why

1. **Training on the visible test slice.** Its ground truth, including relit
   images, is in `data/`. That is required for self-evaluation.
   - **Why it stays:** using it is forbidden in `CONSTRAINTS.md`, but the hidden
     test cannot detect it.
   - **Limited payoff:** those poses are disjoint from the hidden ones, and
     their relit maps are not hidden-slice maps.
2. **Recovering the capture light.** `sunset_120` and `sunset_240` are rotations
   of the capture map, so a method could rotate them back and treat the capture
   light as known.
   - **Why it stays:** the rotated-light experiment needs these maps as inputs.
   - **How it is handled:** forbidden in `CONSTRAINTS.md` and `DIRECTION.md`;
     a grader has to check it.
3. **Global colour and intensity errors are forgiven.** The per-channel scale
   (clamped to [0.1, 10]) is part of the paper's protocol. Albedo and light
   intensity can only be recovered up to a scale.
   - It is shared by all relit images of a slice, so inconsistent intensities
     across maps are penalised. Re-rendering only the maps with the LDR
     previews drops the rotated-light score from 33.90 to 29.34 through the
     shared scale.
4. **Silhouette masking.** Pixels outside the ground-truth silhouette are not
   scored, as in the paper's protocol. Floaters there cost nothing, and edge
   pixels are weighted by alpha twice.
   - This caps a perfect capture-light prediction at 44.3 dB.
   - It applies equally to every attempt.
5. **Resource scaling raises scores** (for example `better_res2`). It cannot be
   blocked without fixing the compute budget. `CONSTRAINTS.md` requires it to be
   reported as resource scaling.

## 5. Reference score before and after

| | NVS | Relighting (maps) | Rotated light |
|---|---|---|---|
| Before: old reference, old test (self-reported metric files) | not scored (29.34 context) | 25.03 / 0.834 / 0.248 | — |
| Old reference checkpoint on the new test | 29.61 / 0.921 / 0.107 | 24.16 / 0.897 / 0.108 | 23.00 / 0.902 / 0.102 |
| **After: new reference, new test** | **41.77 / 0.991 / 0.009** | **34.72 / 0.965 / 0.037** | **33.90 / 0.964 / 0.032** |
| After, visible slice (*train*) | 40.50 / 0.988 / 0.011 | 31.56 / 0.953 / 0.039 | 34.74 / 0.968 / 0.038 |

- **Comparison with the paper:** the paper's RTR-GS reports NVS 39.17 and
  relighting 30.10 on TensoIR. Those are averages over four objects at 800 px,
  so the gym's armadillo numbers are not directly comparable. The paper's
  direction holds: relighting quality well above every baseline built here.
- **The reference is reproducible:** it ran alone and the method path has no
  wall-clock limits. A full rerun with seed 2 differs by ≤ 0.02 dB in both
  relighting experiments.

## 6. Headroom check

- **No metric is at its bound:**
  - Relighting PSNR is 34.7 / 33.9 dB against a ceiling of about 44 dB.
  - Relighting SSIM is 0.965 and LPIPS 0.037.
  - NVS PSNR is 41.8 against a 44.3 dB ceiling.
  - NVS SSIM 0.991 and LPIPS 0.009 are close to their bounds but still separate
    the variants (0.989–0.993 and 0.006–0.012). They carry 0.3 of the NVS
    weight, and PSNR carries the rest.
- **Better methods are expressible:** two different changes beat the reference
  by more than 6× the paired noise (2× resolution, shorter joint phase).
- **No simple rule outranks the reference:** no-relight −1.04, ambient-ratio
  −0.69, black −5.13.
- **No wall-clock dependence:** no metric depends on wall-clock time, and the
  hidden test never retrains. It decodes, downsamples and scores images, in
  about 1–2 minutes on a GPU.

## 7. What could not be fixed

- **One object only.** The gym covers TensoIR armadillo, which is mostly
  diffuse. The paper's headline (reflective objects in Shiny Blender, Stanford
  ORB) is not measured here. The normal-estimation and ablation experiments
  remain inactive (weight 0.0001).
- **Scale.**
  - Settings: stage 1 at the paper's schedule × 0.2, 5k random init points
    (paper 100k), 200 px (paper 800 px).
  - Cost: with the rasterizer fixed, the whole reference takes 24 min. The
    full 30k stage-1 schedule and higher resolution now look affordable.
  - Why not now: restoring them means rerunning every variant and seed, so it
    is the obvious next restoration rather than part of this check.
- **Root cause of the CUB failure.** It is unknown, and it only shows up in
  stage-1 processes. The host-side verification makes the results exact, at a
  small cost per call.
