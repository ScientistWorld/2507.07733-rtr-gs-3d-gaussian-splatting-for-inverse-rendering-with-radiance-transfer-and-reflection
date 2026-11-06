# RTR-GS: 3D Gaussian Splatting for Inverse Rendering with Radiance Transfer and Reflection

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2507.07733"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2507.07733-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2507.07733](https://arxiv.org/abs/2507.07733) |
|:---|:---|
| **Domain** | Computer Vision / Neural Rendering / Inverse Rendering |
| **TL;DR** | RTR-GS extends 3D Gaussian Splatting for inverse rendering of diffuse and reflective objects, targeting novel view synthesis, relighting, normal estimation, and material-light decomposition while retaining fast training and real-time rendering. |

## Summary

The paper addresses inverse rendering from multi-view images, where the goal is to recover geometry, materials, and lighting well enough to synthesize novel views and relight objects. It focuses on scenes and objects with strong view-dependent reflections, where standard 3DGS radiance models can overfit high-frequency appearance and create poor geometry. RTR-GS combines Gaussian splatting with radiance transfer, reflection modeling, deferred physically based rendering, baked visibility, and indirect-light parameters. The reported results improve NVS and relighting quality on TensoIR, Shiny Blender, and Stanford ORB, with especially strong gains on reflective objects and real-time rendering speeds.

## Problem

Given posed multi-view images of an object or scene under fixed unknown illumination, can a system recover a representation that supports accurate novel view synthesis, physically credible relighting under new environment maps, high-quality surface normals, and useful material-light decomposition, including for highly reflective surfaces?

The central gap is that reflective objects produce high-frequency, view-dependent appearance that can be hard to separate from geometry and lighting. A solution must avoid explaining reflections with incorrect geometry or scene artifacts, because those errors degrade both novel views and downstream relighting.

## The paper's method

RTR-GS is a 3D Gaussian Splatting inverse-rendering framework designed for objects with arbitrary reflectance, including reflective surfaces. Its core contribution is a two-stage rendering and decomposition pipeline that separates high-frequency reflections from lower-frequency radiance during geometry recovery, then uses physically based deferred rendering to recover materials and lighting for relighting and editing.

## Key results of the paper

- On object-level NVS, the full RTR-GS model reports 39.17 PSNR on TensoIR, 33.99 on Shiny Blender, and 39.81 on Stanford ORB, with 0.5h training time and 133 FPS; the hybrid-rendering branch reports even higher NVS PSNR but lower FPS.
- On relighting, RTR-GS reports 30.10 PSNR on TensoIR, 26.16 on Shiny Blender, and 28.93 on Stanford ORB, outperforming the compared inverse-rendering baselines in the table averages.
- On normal estimation, RTR-GS reports the best Shiny Blender MAE among listed Gaussian methods at 3.091, while on TensoIR it is close to the strongest baseline rather than best.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +64.1 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2507.07733 --mode innovate --agent claude-code
sw evaluate 2507.07733
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

