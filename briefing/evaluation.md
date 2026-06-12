# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

- **PSNR**: image reconstruction fidelity in dB; higher is better.
- **SSIM**: structural similarity between predicted and ground-truth images; higher is better.
- **LPIPS**: learned perceptual distance; lower is better.
- **Normal MAE**: mean angular error between predicted and ground-truth normals; lower is better.
- **Training time**: wall-clock time reported for training on the benchmark hardware; lower is better when quality is comparable.
- **FPS**: rendered frames per second at the paper's evaluation setting; higher is better.
- **Training iterations**: number of optimization iterations used to obtain a result; lower is a resource constraint when quality is comparable.

## Baselines and Targets

Reference baselines in the paper include NeRO, TensoIR, GS-IR, R3DG, 3DGS-DR, and GaussianShader/GShader where applicable. The paper's primary targets are the reported RTR-GS averages:

- **Object-level NVS**: 39.17/0.985/0.021 on TensoIR, 33.99/0.971/0.061 on Shiny Blender, and 39.81/0.990/0.016 on Stanford ORB for PSNR/SSIM/LPIPS, with 0.5h training time and 133 FPS.
- **Hybrid-rendering NVS reference**: 41.39/0.988/0.017 on TensoIR, 35.24/0.975/0.055 on Shiny Blender, and 40.49/0.991/0.014 on Stanford ORB, with 0.5h training time and 96 FPS.
- **Relighting**: 30.10/0.944/0.053 on TensoIR, 26.16/0.928/0.084 on Shiny Blender, and 28.93/0.967/0.029 on Stanford ORB for PSNR/SSIM/LPIPS.
- **Normal estimation**: 5.347 MAE on TensoIR and 3.091 MAE on Shiny Blender.
- **Ablation target on Shiny Blender**: full model reports 33.99 NVS PSNR and 26.16 relighting PSNR; removing individual claimed components or changing the decomposition protocol should reduce those scores.

## Evaluation Protocol

Evaluate NVS and relighting on the same datasets and held-out views used by the paper: TensoIR, Shiny Blender, Stanford ORB, plus Ref-Real and Mip-NeRF 360 for additional NVS. For synthetic TensoIR and Shiny Blender relighting, average results over all test viewpoints under five environment maps; the Shiny Blender ball object has no relighting ground truth and should not be included in quantitative relighting. For Stanford ORB relighting, use the provided 20 image-environment map pairs and do not apply albedo scaling.

For relighting on TensoIR and Shiny Blender, apply the paper's stated channel-wise albedo scaling to align with ground truth before computing metrics. For NVS and normal estimation, compare directly to the held-out RGB images and normal maps. Report quality metrics together with training time, FPS, and iteration count so that improvements cannot be judged independently of efficiency.
