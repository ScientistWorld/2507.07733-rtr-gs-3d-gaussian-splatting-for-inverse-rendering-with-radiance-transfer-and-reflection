#!/bin/bash
# Run a TensoIR relighting evaluation script on a run root produced by the
# reference settings (300 iterations, quarter resolution).
# usage: relight_eval.sh <run_root> <eval_script_abs_path> [extra args...]
set -euo pipefail
cd /home/user
R=/home/user/$1
SCRIPT="$2"
shift 2
export TORCH_HOME=/home/user/data/downloads/torch
export PYTHONPATH=/home/user/method/RTR-GS
cd method/RTR-GS
python "$SCRIPT" -s /home/user/data/tensoir/armadillo -m "$R/stage2" \
  -c "$R/stage2/checkpoint/chkpnt300.pth" \
  --occlusion_path "$R/stage1/checkpoint/occlusion_volumes.pth" \
  -e /home/user/method/RTR-GS/env_maps/ \
  --ref_map --relight --compute_with_prt --metallic -t render_ref_pbr \
  --resolution 4 "$@"
