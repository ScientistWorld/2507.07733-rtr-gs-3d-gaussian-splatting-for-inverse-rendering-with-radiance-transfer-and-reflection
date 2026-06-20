# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 04:08] - core_claim
- Verified that the vendored implementation is the official RTR-GS algorithm, not a surrogate.
- Scored the completed reduced TensoIR armadillo run from method artifacts with `python validate.py --compare`.
- Current reproduced NVS metrics for `RTR-GS` are PSNR 29.284, SSIM 0.8743, and LPIPS 0.2019 with resource metrics recorded in `scoring/scores.json`.

### [2026-06-20 04:08] - core_claim
- Prepared a follow-up relighting evaluation job against the same checkpoint to add Table-2-style relighting coverage.

### [2026-06-20 04:14] - method_runs
- Continuation reset starts this agent at `method_runs`.
- Audit confirmed the method is real RTR-GS and the NVS score is artifact-derived, but relighting has not yet been measured.
- Prepared a self-contained reduced run that retrains RTR-GS, evaluates NVS, runs TensoIR relighting, and aggregates both experiments.

### [2026-06-20 04:27] - core_claim
- Job `4d5327e9-909` completed the self-contained reduced RTR-GS run, including two-stage training, occlusion baking, NVS evaluation, and TensoIR relighting over five environments.
- Fixed score aggregation to omit the non-reference bookkeeping field `relighting_envmaps`.
- `python validate.py --compare` now passes with artifact-derived NVS and relighting scores in `scoring/scores.json`.

### [2026-06-20 05:10] - core_claim
- Final verification confirmed the milestone is justified for a reduced-scale, single-object gym.
- Rebalanced active scoring so reproduced NVS and relighting both affect future gym comparisons, while wall-clock time and FPS remain unscored context fields.
- Verified download URLs, method/eval separation, train/test relighting slices, and `python validate.py --compare`.

### [2026-06-20 04:59] - core_claim
- Re-audited the workspace with paper-method and job-log subagents.
- Confirmed latest validation passes and `scoring/scores.json` contains artifact-derived NVS and relighting results from the actual two-stage RTR-GS pipeline.
- Chose not to submit another GPU scale-up because previous longer/second-scale attempts stalled, while the packaged reduced-scale gym already supports the core claim.
