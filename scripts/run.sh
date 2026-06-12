#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

# Debug only: keep CUDA errors synchronous during this smoke job so any
# remaining backend failure points at the actual operation.
export CUDA_LAUNCH_BLOCKING=1

# Reduced-iteration RTR-GS smoke test. This still executes the paper's
# official two-stage procedure: hybrid rendering, occlusion baking, and
# PBR decomposition, but is intentionally too short for a core-claim score.
OBJECT_NAME=armadillo \
STAGE1_ITERS=300 \
STAGE2_ITERS=450 \
DIFFUSE_ITERATION=100 \
OCCLUSION_RES=32 \
RTR_GS_SYNTHETIC_INIT_POINTS=20000 \
RTR_GS_RESOLUTION=2 \
RUN_RELIGHTING=0 \
CLEAN_RUN_ROOT=1 \
RTR_GS_DEBUG=1 \
RUN_ROOT=outputs/rtr_gs_smoke/tensoir/armadillo \
  bash scripts/method.sh
