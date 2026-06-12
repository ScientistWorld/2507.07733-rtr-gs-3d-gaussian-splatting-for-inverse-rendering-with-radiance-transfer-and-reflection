# Reproduction Milestones

**Current: none**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-12 01:25] - none
- Read the RTR-GS paper and identified the two-stage inverse-rendering pipeline: hybrid radiance-transfer/reflection-map training, baked occlusion, then joint hybrid/PBR optimization.
- Cloned the official RTR-GS implementation, including CUDA rasterization submodules and nvdiffrast, into `method/RTR-GS`.
- Prepared a reproducible TensoIR-Synthetic armadillo dataset path and cached the verified Zenodo archive in `data/downloads/tensoir`.
- Added method, evaluation, download, and environment scripts for a first reduced-iteration end-to-end smoke job.
- Cached TorchVision VGG16 and LPIPS VGG weights locally so compute jobs do not need internet during evaluation.
- Validated the workspace structure and reference scoring schema with `python validate.py`.

### [2026-06-12 01:35] - none
- Fixed the first setup failure by changing local CUDA extension installs in `environment/setup.sh` from runtime `/home/user/...` paths to repository-relative paths.
- Added an explicit `TORCH_CUDA_ARCH_LIST` for CUDA extension builds during setup.

### [2026-06-12 01:45] - none
- Fixed the second setup failure by disabling uv build isolation for vendored PyTorch/CUDA extensions whose `setup.py` imports `torch`.

### [2026-06-12 01:55] - none
- Fixed the third setup failure by moving CUDA compiler temporary output and cache paths to workspace-local `tmp/` directories.
- Reduced extension build parallelism and CUDA architecture targets to make setup less likely to time out.

### [2026-06-12 02:05] - none
- Fixed the fourth setup failure in the vendored `gs-ir` CUDA extension by adding the missing fixed-width integer include.
- Removed an invalid bare `-I` nvcc argument from `gs-ir` setup and forced single-worker extension builds for stability.

### [2026-06-12 02:12] - none
- Job `b198f5e2-3ab` passed environment setup and reached runtime, but failed before training during TensoIR extraction.
- Fixed `data/prepare_tensoir.py` to handle root-level TensoIR scene archives and stale partial extraction directories.

### [2026-06-12 02:17] - none
- Job `a9725ba6-885` reached RTR-GS training initialization and failed at the first differentiable BRDF LUT texture lookup.
- Replaced the failing nvdiffrast 2D LUT backend call with equivalent clamped bilinear PyTorch sampling of the same BRDF table.

### [2026-06-12 02:25] - none
- Job `6e86b875-70e` reached the same first RTR-GS training iteration and failed in PyTorch `grid_sample` during BRDF LUT lookup.
- Replaced the LUT sampler with an explicit bilinear lookup from the same BRDF table and enabled synchronous CUDA errors for the next smoke job.

### [2026-06-12 02:36] - none
- Job `a08db51f-ff9` got past BRDF LUT sampling and failed immediately after the RTR-GS rasterizer returned, on the first read of `num_contrib`.
- Added an `RTR_GS_DEBUG` method-script switch and enabled it in the smoke job so the vendored rasterizer performs internal CUDA synchronization and reports the exact failing kernel.

### [2026-06-12 02:44] - none
- Job `bf303b94-227` reran with RTR-GS rasterizer debug checks and localized the CUDA illegal memory access to the Gaussian duplication/binning kernel.
- Added smoke-only controls for synthetic initialization size and training resolution; the next job regenerates a 20k-point initial cloud and trains at half resolution while preserving the official two-stage RTR-GS procedure.

### [2026-06-12 02:49] - none
- Job `a2911256-000` confirmed the same `duplicateWithKeys` rasterizer failure after reducing the smoke run to 20k initial points and half-resolution images.
- Patched the vendored RTR-GS rasterizer to bound duplicate key/value writes by the allocated prefix-sum count and force-reinstall the extension in setup for the next job.

### [2026-06-12 03:05] - none
- Job `4c6fec6e-66c` got past the previous rasterizer illegal access and ran several stage-1 training iterations, with PSNR improving from about 9.3 to 18.8.
- The job then failed with an impossible binning-buffer OOM; patched rasterizer preprocessing to skip non-finite/invalid Gaussian footprints, cap screen radii, and reject impossible duplicate counts before allocation.

### [2026-06-12 03:09] - none
- Job `a2c623f6-3c3` again reached several stage-1 RTR-GS training iterations and failed with the same impossible binning-buffer OOM.
- The expected host-side sanity check did not trigger, so the next job forces the setup overlay to uninstall and rebuild the vendored RTR-GS rasterizer extension, then runs a smaller full-pipeline smoke test.

### [2026-06-12 03:27] - none
- Job `88ece203-a2a` confirmed the rasterizer source patch was rebuilt into the environment by tripping the new duplicate-count guard instead of attempting an impossible allocation.
- Patched the rasterizer to reject far-off-screen projected centers before unsigned rectangle conversion and to validate tile rectangles before counting or emitting duplicates.

### [2026-06-12 03:45] - none
- Job `9693413a-26e` again reached several RTR-GS stage-1 optimization steps with PSNR rising from about 9.3 to 18.9, then failed at the duplicate-count invariant.
- Added unsigned prefix-sum copying and detailed duplicate-count diagnostics to the vendored RTR-GS rasterizer so the next job can identify whether the bad value comes from footprint counting, prefix scanning, or memory overwrite.

### [2026-06-12 03:49] - none
- Reopened the workflow after the push-forward instruction superseded the previous system stop.
- Added a rasterizer sanitizer that zeros impossible per-Gaussian tile counts before prefix-sum buffer sizing, while preserving the standard RTR-GS binning and rendering path for valid Gaussian footprints.

## Stop Justification
- Not stopped. The previous system stop was superseded by a push-forward instruction; current milestone remains `none` until the RTR-GS pipeline runs successfully on a compute node.
