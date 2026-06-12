# Overview

- **Paper ID:** 2507.07733
- **Title:** RTR-GS: 3D Gaussian Splatting for Inverse Rendering with Radiance Transfer and Reflection
- **Domain:** Computer Vision / Neural Rendering / Inverse Rendering
- **TL;DR:** RTR-GS extends 3D Gaussian Splatting for inverse rendering of diffuse and reflective objects, targeting novel view synthesis, relighting, normal estimation, and material-light decomposition while retaining fast training and real-time rendering.

## Short Summary

The paper addresses inverse rendering from multi-view images, where the goal is to recover geometry, materials, and lighting well enough to synthesize novel views and relight objects. It focuses on scenes and objects with strong view-dependent reflections, where standard 3DGS radiance models can overfit high-frequency appearance and create poor geometry. RTR-GS combines Gaussian splatting with radiance transfer, reflection modeling, deferred physically based rendering, baked visibility, and indirect-light parameters. The reported results improve NVS and relighting quality on TensoIR, Shiny Blender, and Stanford ORB, with especially strong gains on reflective objects and real-time rendering speeds.

## Key Results

- On object-level NVS, the full RTR-GS model reports 39.17 PSNR on TensoIR, 33.99 on Shiny Blender, and 39.81 on Stanford ORB, with 0.5h training time and 133 FPS; the hybrid-rendering branch reports even higher NVS PSNR but lower FPS.
- On relighting, RTR-GS reports 30.10 PSNR on TensoIR, 26.16 on Shiny Blender, and 28.93 on Stanford ORB, outperforming the compared inverse-rendering baselines in the table averages.
- On normal estimation, RTR-GS reports the best Shiny Blender MAE among listed Gaussian methods at 3.091, while on TensoIR it is close to the strongest baseline rather than best.
