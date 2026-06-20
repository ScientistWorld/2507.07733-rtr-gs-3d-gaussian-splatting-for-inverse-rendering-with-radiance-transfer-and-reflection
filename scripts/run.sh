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

# Longer reduced-resolution RTR-GS run. This still executes the paper's
# official two-stage procedure: hybrid rendering, occlusion baking, and
# PBR decomposition. The 5k/10k attempts repeatedly hit corrupt prefix scans
# just past power-of-two point-count boundaries, so this keeps the longer
# iteration schedule but initializes below 4096 points.
OBJECT_NAME=armadillo \
STAGE1_ITERS=500 \
STAGE2_ITERS=1000 \
DIFFUSE_ITERATION=100 \
OCCLUSION_RES=16 \
RTR_GS_SYNTHETIC_INIT_POINTS=4000 \
RTR_GS_RESOLUTION=4 \
RUN_RELIGHTING=0 \
CLEAN_RUN_ROOT=1 \
RTR_GS_DEBUG=0 \
RUN_ROOT=outputs/rtr_gs_core_4k/tensoir/armadillo \
  bash scripts/method.sh
