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

# Relighting evaluation for the completed reduced RTR-GS armadillo checkpoint.
# This adds the paper's Table-2-style relighting protocol without retraining.
export TORCH_HOME="/home/user/data/downloads/torch"

RUN_ROOT="outputs/rtr_gs_stage2_debug/tensoir/armadillo"
SCENE_PATH="data/tensoir/armadillo"
STAGE1_ITERS=80
STAGE2_ITERS=300

cd /home/user/method/RTR-GS
python eval_relighting_tensorIR.py \
  -s "/home/user/${SCENE_PATH}" \
  -m "/home/user/${RUN_ROOT}/stage2" \
  -c "/home/user/${RUN_ROOT}/stage2/checkpoint/chkpnt${STAGE2_ITERS}.pth" \
  --occlusion_path "/home/user/${RUN_ROOT}/stage1/checkpoint/occlusion_volumes.pth" \
  -e "/home/user/method/RTR-GS/env_maps/" \
  --ref_map \
  --relight \
  --compute_with_prt \
  --metallic \
  -t render_ref_pbr \
  --resolution 4 \
  --skip_save_image

cd /home/user
STAGE1_ITERS="${STAGE1_ITERS}" STAGE2_ITERS="${STAGE2_ITERS}" \
  bash scripts/evaluate.sh "${RUN_ROOT}" RTR-GS armadillo

python validate.py --compare
