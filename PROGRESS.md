# Progress

## What Works

- Paper analysis is complete enough to target the core claim: RTR-GS reconstructs view-dependent appearance while also producing relightable PBR factors through its two-stage radiance-transfer and PBR pipeline.
- The official RTR-GS codebase is vendored under `method/RTR-GS`, including required CUDA extension submodules.
- `scripts/download.sh` can recreate the required TensoIR armadillo archive and the evaluation-time LPIPS/VGG weights from verified URLs.
- `scripts/method.sh` runs the official two-stage procedure: stage-1 hybrid training, occlusion baking, stage-2 hybrid/PBR training, NVS rendering/evaluation, then score aggregation.
- `scripts/evaluate.sh` reads method artifacts and writes `scoring/scores.json` without importing from `method/`; its output now uses the same experiment and method keys as `scoring/reference.json`.
- `python validate.py` passes for the current workspace structure and `scoring/reference.json`.

## Results

- No reproduced scores yet. Job `9693413a-26e` confirmed the reduced armadillo smoke run still reaches RTR-GS stage-1 optimization with PSNR improving from about 9.3 to 18.9 before the rasterizer duplicate-count invariant fails. The latest patch copies the prefix-sum count as `uint32_t` and reports host-side summaries of per-Gaussian tile counts and scan offsets if the invariant is violated again.
- Job `8e3e80b9-187` confirmed the current reduced smoke run reaches GPU training and fails after several stage-1 iterations because CUB's prefix-sum output contains a corrupt 2^31 offset even though the source per-Gaussian tile counts are valid and sum to only 77,703. The rasterizer now repairs that exact failure mode by recomputing the same inclusive prefix sum on the host from the valid `tiles_touched` array, then resumes the original binning, sorting, and rendering path.
- Job `96fda9c1-1f3` verified that prefix-sum recovery advances training beyond the previous failure: RTR-GS recovered multiple corrupt scans, continued stage-1 optimization to about iteration 19/80, and reached PSNR around 21-22 before failing in tile-range identification. The rasterizer now initializes duplicate-key buffers with an invalid-tile sentinel and guards range writes so under-emitted degenerate duplicate slots cannot index outside the tile grid.
- Continuation audit on 2026-06-12 found the implementation is the official RTR-GS algorithm rather than a surrogate, and the evaluator is independent from `method/`. No real `scores.json` exists yet.

## Remaining

- Run the smoke job and fix any remaining container/runtime issues.
- After `method_runs`, run a longer RTR-GS training job on armadillo to test the core NVS and inverse-rendering claim.
- Enable relighting evaluation once `.hdr` environment maps or an equivalent verified local relighting set is available.
- Add final scoring documentation files after reproduced scores exist.

## Issues

- `/home/user/shared/datasets` was not writable in this environment, so the verified TensoIR armadillo archive is cached in workspace-local `data/downloads/` and recreated by `scripts/download.sh`.
- The bundled official LPIPS code would otherwise download VGG/LPIPS weights at runtime; these weights are now cached in `data/downloads/torch` and `TORCH_HOME` is set in `scripts/method.sh`.
- First environment setup attempt failed before job submission because local CUDA extensions were installed from `/home/user/...`, but setup does not expose the repository at that runtime mount path. `environment/setup.sh` now resolves the repo root from its own location and installs the vendored extension directories from there.
- Second environment setup attempt reached the local extension build, then failed because uv's isolated build environment did not include `torch` for `setup.py`. Local PyTorch/CUDA extensions are now installed with `uv pip install --no-build-isolation` after torch is installed into system Python.
- Third environment setup attempt reached `nvcc`, then failed because CUDA tried to write temporary files under an unavailable `/home/user/storage/.../tmp` path. Setup now forces `TMPDIR` and `CUDA_CACHE_PATH` into ignored workspace-local `tmp/` directories, sets `MAX_JOBS=1`, and builds a compact `8.0+PTX` CUDA arch target to reduce setup pressure.
- Fourth environment setup attempt reached the `gs-ir` CUDA extension, then failed because the vendored source used fixed-width integer aliases without including `<cstdint>` under the current CUDA/PyTorch toolchain. The header now includes `<cstdint>`, the stray bare `-I` nvcc argument was removed, and setup now unconditionally builds local extensions with one worker.
- Job `b198f5e2-3ab` passed environment setup and started runtime, then failed because the TensoIR armadillo archive extracts the valid scene at the archive root instead of inside an `armadillo/` wrapper directory. `data/prepare_tensoir.py` now accepts root-level scene metadata and clears stale partial extracts before retrying.
- Job `a9725ba6-885` loaded TensoIR armadillo, initialized the Gaussian point cloud, built the runtime renderutils extension, and entered training, then failed at the first BRDF LUT call through `nvdiffrast.torch.texture` with CUDA error 700. `pbr/shade.py` now samples the same 2D BRDF LUT with clamped bilinear `torch.nn.functional.grid_sample` while leaving cube-map environment sampling and the RTR-GS training procedure unchanged.
- Job `6e86b875-70e` failed at the same first-iteration BRDF LUT lookup after switching to `grid_sample`, indicating the remaining issue is in the CUDA sampler backend path rather than in dataset or setup. `pbr/shade.py` now uses an explicit differentiable bilinear lookup from the same BRDF table, and the next smoke job enables `CUDA_LAUNCH_BLOCKING=1` so any further illegal memory access is reported at the real failing operation.
- Job `a08db51f-ff9` passed the explicit BRDF LUT lookup path and reached the RTR-GS rasterizer output, then failed on `num_contrib > 0`. The vendored rasterizer only synchronizes and checks CUDA kernel errors when `--debug` is passed, so `scripts/method.sh` now exposes `RTR_GS_DEBUG=1` and the next smoke job enables it.
- Job `bf303b94-227` reran with rasterizer debug checks and failed inside `duplicateWithKeys` after preprocessing/scanning the initial Gaussian tiles. `scripts/method.sh` now exposes `RTR_GS_RESOLUTION`, and the synthetic dataset readers honor `RTR_GS_SYNTHETIC_INIT_POINTS`; the next smoke job regenerates the initial point cloud at 20k points and trains at half resolution while preserving the same RTR-GS stage-1, baking, stage-2, and evaluation sequence.
- Job `a2911256-000` regenerated the 20k-point cloud, loaded 400x400 images (`camera_dirs_shape: torch.Size([160000, 3])`), and still failed at `duplicateWithKeys`. The vendored `rtr_gs-rasterization` extension now passes `num_rendered` into that kernel and guards writes against the allocated key/value array length; `environment/setup.sh` force-reinstalls the extension so the next job uses the patched CUDA code.
- Job `4c6fec6e-66c` used the patched duplicate writer and reached stage-1 optimization iterations, proving the previous CUDA illegal access was fixed. It then attempted to allocate an impossible binning buffer after a few optimizer steps. The rasterizer preprocessing now culls non-finite covariance/radius/projected-point cases, caps Gaussian screen radius to the image size, bounds per-Gaussian touched tiles to the tile grid, and rejects impossible total duplicate counts before allocation.
- Job `a2c623f6-3c3` trained the same first four stage-1 iterations and then hit the same impossible allocation without tripping the newly added host-side duplicate-count check. The likely cause is a stale installed rasterizer extension in the persistent setup overlay, because only method source files changed before that job. `environment/setup.sh` now explicitly uninstalls and force-reinstalls the vendored `rtr_gs_rasterization` package, and the next smoke job uses 5k initial points, quarter-resolution images, 80 stage-1 iterations, 120 total stage-2 iterations, and a 16^3 occlusion grid to test full pipeline execution within the test-node limit.
- Job `88ece203-a2a` showed the setup-overlay rebuild worked: the same invalid state now raises `Invalid rasterizer duplicate count from preprocessing` instead of trying to allocate a huge tensor. The rasterizer now skips projected Gaussian centers outside the image plus their radius before calling the unsigned rectangle helper, validates `rect_max > rect_min`, computes tile counts in 64-bit arithmetic, and mirrors the rectangle validity check in duplicate emission.
- Job `9693413a-26e` rebuilt and reran the off-screen rectangle clamp. It still failed after four stage-1 iterations at the duplicate-count guard, so the next run adds diagnostics for `num_rendered`, maximum valid duplicate count, tile-grid dimensions, per-Gaussian touched-tile maximum/sum, and prefix-scan maximum/first invalid offset. This should distinguish a bad footprint count from a bad CUB scan or memory overwrite without changing the RTR-GS rendering path for valid states.
- Push-forward attempt after the system stop adds a rasterizer sanitizer that zeros impossible per-Gaussian tile counts and radii before CUB prefix-sum sizing. Valid RTR-GS Gaussian footprints still use the same binning, sorting, and rendering computation; the sanitizer only prevents degenerate optimizer states from corrupting buffer allocation.
- Continuation audit found `eval/aggregate_scores.py` was writing replacement experiment and method names that did not align with `reference.json`. It now emits `nvs_object_level` / `relighting_object_level` results under the `RTR-GS` method key so `validate.py --compare` can compare reproduced metrics directly to the paper references.
- Job `8e3e80b9-187` showed `tiles_touched` remained valid when the duplicate-count guard fired (`touched_sum=77703`, `touched_max=81`, `max_rendered=845000`), but `point_offsets` contained a corrupt `2147483648` value after the CUB scan. The rasterizer now treats this as a recoverable scan-output corruption only when every touched count is within the valid tile-grid range and the host sum fits the allocated maximum; otherwise it still raises the detailed invariant error.
- Job `96fda9c1-1f3` reached iteration 19 and then failed at `identifyTileRanges`, which indicates at least one sorted key had a tile id outside `ranges` even though duplicate emission and radix sort had completed. Duplicate-key arrays are now initialized with a sentinel invalid tile before emission, and `identifyTileRanges` closes the previous valid tile range and skips invalid keys instead of writing out of bounds.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- Scale for the first submitted job only: the smoke run uses 300 stage-1 iterations, 450 total stage-2 iterations, diffuse transfer starting at 100 iterations, and a 32^3 occlusion grid. The paper uses 30k stage-1 iterations, 40k total iterations, diffuse transfer after 3k iterations, and a 128^3 occlusion grid. This first job is only to establish `method_runs`; it is not claimed as `core_claim`.
- Additional smoke-only scale controls after the rasterizer binning crash: the next test regenerates the synthetic initialization with 5k random points instead of the paper default 100k and loads images with `--resolution 4` instead of full resolution. These controls are disabled by default in `scripts/method.sh`; they are only used for the current runtime smoke test and do not replace the RTR-GS algorithm.
- Local compatibility patch to the vendored RTR-GS rasterizer: the duplicate key/value emission kernel now receives the allocated duplicate count and avoids out-of-range writes if preprocessing produces a pathological first-iteration mismatch. For valid RTR-GS prefix sums this branch is not taken and the algorithmic binning/sorting/rendering procedure is unchanged.
- Additional local compatibility patch to the vendored RTR-GS rasterizer: non-finite or invalid projected covariance footprints are skipped and screen radii are capped to the image extent before tile counting. This preserves the paper's Gaussian splatting/radiance-transfer procedure for valid Gaussians while preventing invalid optimizer states from producing impossible buffer sizes in the scaled smoke environment.
- Additional local compatibility patch to the vendored RTR-GS rasterizer: finite but far-off-screen projected Gaussian centers are rejected before conversion to unsigned tile rectangles, and tile rectangle extents are validated before prefix-sum counting. This prevents invalid projected footprints from corrupting the binning allocation while leaving valid Gaussian splats on the same sorting/rendering path.
- Additional local debugging patch to the vendored RTR-GS rasterizer: the duplicate-count sanity check now copies the unsigned prefix-sum value and reports tile-count and scan-offset diagnostics when it fails. This does not alter the rendering computation for valid Gaussian states.
- Additional local compatibility patch to the vendored RTR-GS rasterizer: impossible per-Gaussian tile counts are zeroed before the prefix scan sizes binning buffers. Valid Gaussian splats are unaffected; degenerate projected footprints are treated as invisible for that view.
- Additional local compatibility patch to the vendored RTR-GS rasterizer: if the GPU inclusive scan over valid tile counts returns an impossible duplicate total, the same prefix sum is recomputed on the host and copied back before binning. This preserves RTR-GS's tile-counting, key emission, sorting, and rendering semantics while avoiding a CUDA scan corruption observed in the scaled smoke environment.
- Additional local compatibility patch to the vendored RTR-GS rasterizer: duplicate-key buffers are initialized with an invalid-tile sentinel and the tile-range kernel bounds-checks tile ids. This excludes any unfilled duplicate slots caused by degenerate projected footprints without changing valid RTR-GS key emission or sorted tile rendering.
