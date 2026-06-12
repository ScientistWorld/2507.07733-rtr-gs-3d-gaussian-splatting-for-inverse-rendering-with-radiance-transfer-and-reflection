# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

RTR-GS is a 3D Gaussian Splatting inverse-rendering framework designed for objects with arbitrary reflectance, including reflective surfaces. Its core contribution is a two-stage rendering and decomposition pipeline that separates high-frequency reflections from lower-frequency radiance during geometry recovery, then uses physically based deferred rendering to recover materials and lighting for relighting and editing.

## Approach

The representation starts from 3D Gaussians initialized from random points or COLMAP sparse points. Each Gaussian's normal is defined as its shortest axis and optimized using both depth-derived pseudo-normal consistency and rendering gradients from reflection-aware deferred shading. A simplified normal propagation step periodically boosts opacity to improve robustness under extreme specular reflections.

For the initial reconstruction, RTR-GS uses a hybrid rendering branch. It computes a radiance color per Gaussian with radiance transfer instead of independent spherical harmonics, using shared spherical-harmonic lighting and a small MLP to decode view-dependent transfer features. It also computes reflection in screen space with deferred rendering from a learnable reflection cubemap, reflection tint, reflection roughness, blended normals, and view direction. The final hybrid RGB blends radiance and reflection using a learned reflection intensity.

After geometry recovery, visibility is baked into a 128^3 voxel grid. A physically based deferred branch then decomposes appearance into albedo, metallic, roughness, an environment cubemap, and per-Gaussian diffuse indirect lighting. This branch uses image-based lighting, split-sum microfacet specular shading, a BRDF LUT, filtered cubemaps, baked visibility, and an indirect-light parameter. During decomposition, the hybrid and PBR branches are supervised jointly instead of freezing geometry or using only PBR.

Optimization uses L1 plus D-SSIM rendering losses, light regularization encouraging neutral incident light, a metal-reflection prior tying metallic values to reflection intensity, normal consistency, bilateral smoothness on material/normal/reflection buffers, and an optional object mask loss. The paper reports 30,000 iterations for the hybrid stage, then 10,000 joint iterations after visibility baking.

## Main Claims

Primary claims:

- The hybrid reconstruction design improves novel view synthesis and geometry recovery for reflective objects by reducing floating artifacts and preserving high-frequency appearance.
- The full inverse-rendering system improves relighting quality on synthetic and real object-level benchmarks while remaining efficient to train and render.

Secondary claims:

- Radiance transfer is a better low-frequency radiance representation than spherical harmonics for this setting.
- Jointly supervising hybrid and PBR branches during decomposition is better than freezing geometry or disabling the hybrid branch.
- The decomposition produces useful albedo, metallic, roughness, normal, and lighting estimates that support material editing.
