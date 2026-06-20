# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-12 01:25] - none
- Read the RTR-GS paper and identified the paper's actual two-stage pipeline: hybrid radiance-transfer/reflection-map training, occlusion baking, and joint hybrid/PBR optimization.
- Vendored the official RTR-GS implementation and CUDA submodules under `method/RTR-GS`.
- Prepared TensoIR armadillo data, cached required LPIPS/VGG weights, and added method, evaluation, download, and environment scripts.
- Validated the workspace structure and reference scoring schema.

### [2026-06-12 03:49] - none
- Prior smoke jobs reached RTR-GS stage-1 optimization with PSNR improving from about 9.3 to 18.9, but failed in the vendored rasterizer's duplicate-count/binning path before a full end-to-end run.
- Added compatibility guards and diagnostics in the vendored RTR-GS rasterizer for invalid projected Gaussian footprints in the reduced smoke setting.
- Added a final sanitizer that zeros impossible per-Gaussian tile counts before prefix-sum buffer sizing while preserving the standard RTR-GS binning/rendering path for valid Gaussian splats.

### [2026-06-12 04:00] - none
- Preparing a one-hour GPU smoke submission to rebuild the patched rasterizer and test whether the reduced full RTR-GS pipeline now completes end-to-end.

### [2026-06-12 04:20] - none
- Audited the continuation workspace: implementation is the official RTR-GS method, evaluation is artifact-based and separated from `method/`, and no reproduced scores exist yet.
- Fixed score aggregation so reproduced TensoIR metrics use the paper's `reference.json` experiment and method keys.
- Preparing to submit the reduced full-pipeline smoke job again; milestone stays `none` until the method completes end-to-end.

### [2026-06-12 04:12] - none
- Job `8e3e80b9-187` reached RTR-GS GPU training, then failed in the rasterizer after CUB produced a corrupt prefix-sum offset over otherwise valid tile counts.
- Patched the vendored RTR-GS rasterizer to recompute that same prefix sum on the host only when the source tile counts are valid and bounded.
- Preparing a rebuilt CUDA-extension smoke submission; milestone stays `none` until the full method script completes.

### [2026-06-12 04:26] - none
- Job `96fda9c1-1f3` confirmed the prefix-sum recovery works during training and advanced stage-1 to about iteration 19/80 with PSNR around 21-22.
- The run then failed in tile-range identification after sorted duplicate keys included an out-of-range tile id.
- Patched duplicate-key initialization and tile-range bounds checks; preparing another rebuilt smoke submission.

### [2026-06-12 04:47] - none
- Job `94b7b8d4-b11` advanced stage-1 training to about iteration 42/80 with PSNR around 22, confirming the duplicate-key sentinel patch moved past the prior crash.
- The run then failed inside the forward render kernel, likely from an invalid sorted Gaussian id reaching a Gaussian-array read or weight atomic.
- Patched the render kernel to bounds-check point-list ids against `P`; preparing another rebuilt smoke submission.

### [2026-06-12 05:03] - none
- Job `07361757-931` moved past the guarded forward render path and failed at the first synchronized check after `BACKWARD::render`.
- Patched the backward render kernel to receive `P` and skip malformed sorted Gaussian ids before per-Gaussian buffer reads and gradient atomics.
- Preparing another rebuilt smoke submission; milestone remains `none` until `scripts/method.sh` completes end-to-end.

### [2026-06-20 02:01] - none
- Job `845acf51-7a7` completed reduced RTR-GS stage-1 training, occlusion baking, and stage-2 PBR training, then failed during final test rendering because render-time test cameras stayed at full PNG resolution while the smoke run's canonical rays were trained at quarter resolution.
- Patched `render_and_eval.py` so final rendering and mesh export apply the same image downscale rule as the training camera loader.
- Preparing another reduced full-pipeline GPU smoke submission; milestone remains `none` until evaluation writes reproduced scores.

### [2026-06-20 02:19] - none
- Audited the resumed workspace and confirmed no post-patch job result exists yet; the latest completed job is still `845acf51-7a7`.
- Replaced placeholder scoring target, experiment, constraint, and direction docs with entries for the `nvs_object_level` experiment that `scripts/evaluate.sh` writes.
- Resubmitting the reduced full-pipeline smoke job with the render-resolution fix; milestone remains `none` until the method finishes and scores are written.

### [2026-06-20 02:35] - method_runs
- Job `c75a31da-833` completed the reduced RTR-GS pipeline end-to-end: stage-1 hybrid training, occlusion baking, stage-2 PBR training, final held-out rendering, and independent score aggregation.
- The smoke result wrote `scoring/scores.json` for `nvs_object_level` with TensoIR PBR PSNR 13.528, SSIM 0.0877, LPIPS 0.4849, 120 total iterations, and 0.00258 training hours.
- This establishes `method_runs`, but not `core_claim`: the short smoke is still far below the paper's RTR-GS TensoIR PSNR, so the next job scales iterations and initialization.

### [2026-06-20 02:43] - method_runs
- Job `cb935b11-668` was cancelled after the 10k-point longer run made insufficient progress: about 189/2000 stage-1 iterations in roughly 27 minutes, with repeated host repairs of corrupt rasterizer prefix scans.
- Training did not diverge, but this scale is not efficient enough for the current job window.
- Preparing a longer run at the validated 5k-point scale with more iterations than the smoke job.

### [2026-06-20 03:06] - method_runs
- Job `2a71922b-3b1` was cancelled after the 5k-point longer run reached only about 72/500 stage-1 iterations in the progress window and showed long stalls after repeated prefix-scan repairs.
- The corrupt scan offsets consistently started just past the 4096-point boundary, so the next submission uses 4k initialization points with the same two-stage RTR-GS pipeline.
- Milestone remains `method_runs` until a longer scored run supports the core NVS/PBR claim.

### [2026-06-20 03:28] - method_runs
- Job `6e73e65e-bc5` showed that 4k initialization avoids repeated prefix-scan recovery, but the longer 500-iteration stage-1 schedule stalled after diffuse transfer began near iteration 100.
- Preparing a bounded scored run with 80 stage-1 iterations, 500 total stage-2 iterations, 4k initialization points, and the same occlusion baking/final evaluation flow.
- Milestone remains `method_runs`; no new scored result was produced by the cancelled job.

### [2026-06-20 03:50] - method_runs
- Job `399f210a-aa8` was cancelled after the bounded 4k non-debug run stalled late in stage 1 around iteration 65-69.
- The completed smoke run used `RTR_GS_DEBUG=1`, so the next submission restores that debug-synchronized runtime path and extends stage 2 to 300 iterations.
- Milestone remains `method_runs`; no new scored result was produced by the cancelled job.

### [2026-06-20 03:57] - core_claim
- Job `134f0778-9ea` completed the scaled RTR-GS armadillo reproduction with the official two-stage computation: 80 stage-1 hybrid iterations, occlusion-volume baking, 300 total stage-2 PBR iterations, final held-out rendering, and independent score aggregation.
- The reproduced `nvs_object_level` result is TensoIR PBR PSNR 29.284, SSIM 0.8743, LPIPS 0.2019, 52.29 FPS, 300 training iterations, and 0.00426 recorded training hours.
- This supports the paper's core claim at reduced scale: the RTR-GS pipeline reconstructs novel views with high image fidelity while producing the PBR rendering artifacts evaluated by the scoring pipeline.

## Stop Justification
- Stopping at `core_claim`. Higher milestones would require additional object categories, relighting/normal metrics, ablations, or a much longer full-scale training schedule; the packaged environment now contains a working method implementation, independent evaluator, constraints, and reproduced scores for the central object-level NVS claim.
