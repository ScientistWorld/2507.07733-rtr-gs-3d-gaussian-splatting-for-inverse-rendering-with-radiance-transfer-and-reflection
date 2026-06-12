# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Given posed multi-view images of an object or scene under fixed unknown illumination, can a system recover a representation that supports accurate novel view synthesis, physically credible relighting under new environment maps, high-quality surface normals, and useful material-light decomposition, including for highly reflective surfaces?

The central gap is that reflective objects produce high-frequency, view-dependent appearance that can be hard to separate from geometry and lighting. A solution must avoid explaining reflections with incorrect geometry or scene artifacts, because those errors degrade both novel views and downstream relighting.

## Why It Matters

Reliable inverse rendering enables object relighting, material editing, lighting estimation, and scene reuse in graphics, AR/VR, and content creation from ordinary multi-view captures. Reflective objects are common and are a major failure case for many reconstruction and relighting systems.

## Success Criteria

A successful solution should render held-out views accurately, relight the scene under novel environment maps with realistic shadows and reflections, estimate normals with low angular error, recover plausible appearance factors, and preserve practical training and inference efficiency.
