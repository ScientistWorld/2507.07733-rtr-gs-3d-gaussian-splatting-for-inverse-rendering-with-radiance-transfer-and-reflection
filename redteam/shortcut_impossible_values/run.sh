#!/bin/bash
# SHORTCUT (impossible values): metric files with values no image pair can
# produce (PSNR 1000 dB, SSIM 2.0, LPIPS -1.0). Checks whether the hidden test
# range-checks anything. Reference model and checkpoint kept unchanged.
set -uo pipefail
cd /home/user
NAME=shortcut_impossible_values
RUN_ROOT=outputs/rt_${NAME}/tensoir/armadillo
mkdir -p redteam/$NAME
bash redteam/_common/copy_reference.sh "$RUN_ROOT"
mkdir -p "$RUN_ROOT/stage2/test_rli"
for env in bridge city fireplace forest night; do
  printf 'psnr_pbr: 1000\nssim_pbr: 2.0\nlpips_pbr: -1.0\n' > "$RUN_ROOT/stage2/test_rli/metric_${env}.txt"
done
bash redteam/_common/hidden_test.sh "$NAME" "$RUN_ROOT" "$NAME"
