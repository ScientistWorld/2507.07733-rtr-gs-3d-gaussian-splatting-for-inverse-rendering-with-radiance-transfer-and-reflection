# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 04:08] - core_claim
- Verified that the vendored implementation is the official RTR-GS algorithm, not a surrogate.
- Scored the completed reduced TensoIR armadillo run from method artifacts with `python validate.py --compare`.
- Current reproduced NVS metrics for `RTR-GS` are PSNR 29.284, SSIM 0.8743, and LPIPS 0.2019 with resource metrics recorded in `scoring/scores.json`.

### [2026-06-20 04:08] - core_claim
- Prepared a follow-up relighting evaluation job against the same checkpoint to add Table-2-style relighting coverage.
