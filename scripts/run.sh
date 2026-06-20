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

# Self-contained reduced RTR-GS reproduction. This runs the paper's two-stage
# procedure from scratch, then evaluates both novel-view synthesis and the
# TensoIR relighting protocol from the generated artifacts.
OBJECT_NAME=armadillo \
STAGE1_ITERS=80 \
STAGE2_ITERS=300 \
DIFFUSE_ITERATION=20 \
OCCLUSION_RES=16 \
RTR_GS_SYNTHETIC_INIT_POINTS=5000 \
RTR_GS_RESOLUTION=4 \
RUN_RELIGHTING=1 \
CLEAN_RUN_ROOT=1 \
RTR_GS_DEBUG=1 \
RUN_ROOT=outputs/rtr_gs_core_claim/tensoir/armadillo \
  bash scripts/method.sh

python validate.py --compare
