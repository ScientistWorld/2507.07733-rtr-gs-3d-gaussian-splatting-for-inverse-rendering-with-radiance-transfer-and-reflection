# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 04:00] - core_claim
- Completed the official RTR-GS two-stage pipeline on the TensoIR armadillo object at reduced scale: hybrid radiance-transfer training, occlusion baking, PBR decomposition training, held-out rendering, and independent score aggregation.
- Reproduced the core claim at environment scale: the method produced high-fidelity held-out PBR renders with PSNR 29.284, SSIM 0.874, LPIPS 0.202, while recording training iterations, training time, and FPS constraints.
- Validation passes with `python validate.py --compare`; `eval/` remains independent of `method/` and reads method artifacts rather than rerunning the algorithm.

## Stop Justification
- Completed at milestone `core_claim`.
- Further expansion would require another large scene download and additional GPU time; prior scale-up attempts showed long stalls in the reduced CUDA rasterizer path, so the reusable core environment is the best stable stopping point.
