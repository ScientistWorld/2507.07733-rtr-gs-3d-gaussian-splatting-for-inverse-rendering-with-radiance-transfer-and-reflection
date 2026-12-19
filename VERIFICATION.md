# Verification Report

> **Superseded (2026-12-19 hardening):** the evaluation design described below was replaced.
> The image-based train/test scorers, the rotated-light experiment and the restored reference
> are documented in `HARDENING.md` and `briefing/evaluation.md`.

## Initial Assessment

The workspace started at `core_claim`. That milestone is justified: the
workspace contains the paper's actual RTR-GS implementation, completed reduced
TensoIR armadillo artifacts, artifact-derived NVS and relighting scores, and a
passing independent evaluator. The implementation is scaled down substantially,
but it preserves the paper's two-stage training and evaluation procedure.

## Issues Found

- **Minor, fixed:** `scoring/DIRECTION.md` and `scoring/CONSTRAINTS.md`
  exposed representation-specific wording in high-level guidance that should
  remain suitable for from-scratch scientist agents.
- **Cosmetic, fixed:** `briefing/problem.md` still contained template prompt
  text above the actual problem definition.
- **Pre-existing unrelated worktree noise, not changed:** `README.md`,
  `manifest.json`, and `trajectory/` entries were already dirty before this
  verification pass. They are outside the reproduction gym artifacts reviewed
  here.

## Fixes Applied

- Removed representation-specific language from `scoring/DIRECTION.md` and
  `scoring/CONSTRAINTS.md`, replacing it with problem-level inverse-rendering
  constraints and resource accounting.
- Removed leftover template instructions from `briefing/problem.md`.
- Removed generated `__pycache__` directories from source areas.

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
- Method-agnostic problem, evaluation, and experiment overview files do not
  describe the paper's algorithm or implementation details.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: reduced-scale reproduction on one TensoIR object with
  relighting train/test slices; normal-estimation and ablation claims remain
  paper-context only.
