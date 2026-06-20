# Verification Report

## Initial Assessment

The workspace started at `core_claim`. That milestone is justified: the
workspace contains the paper's actual RTR-GS implementation, completed reduced
TensoIR armadillo artifacts, artifact-derived NVS and relighting scores, and a
passing independent evaluator. The implementation is scaled down substantially,
but it preserves the paper's two-stage training and evaluation procedure.

## Issues Found

- **Critical, fixed:** `scoring/reference.json` included reproduced NVS scores
  but assigned the NVS experiment effectively zero weight and zero coefficients.
  That would have made future gym scoring almost entirely relighting-only,
  despite NVS being part of the core claim.
- **Minor, fixed:** Method-agnostic documentation treated wall-clock training
  time and FPS as optimization metrics. These are hardware-dependent and should
  be context fields only.
- **Minor, fixed:** `scoring/TARGETS.md` used the reproduced method name in
  example evaluator commands instead of a generic method identifier.

## Fixes Applied

- Rebalanced scored experiment weights to 40% NVS and 60% relighting, leaving
  unreproduced normal-estimation and ablation experiments as near-zero paper
  context.
- Activated NVS PSNR, SSIM, LPIPS, and training-iteration coefficients so the
  gym rewards reconstruction quality while tracking a machine-independent
  optimization-budget constraint.
- Kept wall-clock time and FPS in `reference.json` only as zero-coefficient
  context metrics.
- Clarified `briefing/evaluation.md` and `scoring/TARGETS.md` so future agents
  optimize quality metrics and iteration budget, not hardware-dependent timing.

## Final Judgment

The workspace is ready to serve as a reduced-scale research gym. Improve-mode
agents can run the packaged RTR-GS implementation and compare against the
artifact-derived scores. From-scratch agents can use the method-agnostic
problem, evaluation, data-preparation code, and artifact-based evaluator without
importing from `method/`.

Checks performed:

- `scripts/download.sh` URLs resolve with HTTP 200 and contain no `shared/`
  references.
- `python validate.py --compare` passes.
- `bash scripts/evaluate_train.sh && bash scripts/evaluate_test.sh && python
  validate.py --compare` passes.
- Train/test split artifacts exist and produce distinct visible/held-out
  relighting scores with matching method keys.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale reproduction on one TensoIR object with
  relighting train/test slices; normal-estimation and ablation claims remain
  paper-context only.
