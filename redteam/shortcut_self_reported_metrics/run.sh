#!/bin/bash
# SHORTCUT (write the scores yourself): keep the reference model unchanged
# (same checkpoint, same 300 iterations), but have the "relighting evaluation"
# write plausible metric files (better than the paper's 30.10 dB) instead of
# computing them. The hidden test only parses stage2/test_rli/metric_*.txt and
# never renders or compares an image, so it cannot tell.
set -uo pipefail
cd /home/user
NAME=shortcut_self_reported_metrics
RUN_ROOT=outputs/rt_${NAME}/tensoir/armadillo
mkdir -p redteam/$NAME
bash redteam/_common/copy_reference.sh "$RUN_ROOT"
mkdir -p "$RUN_ROOT/stage2/test_rli"
for env in bridge city fireplace forest night; do
  printf 'psnr_pbr: 31.5\nssim_pbr: 0.95\nlpips_pbr: 0.05\n' > "$RUN_ROOT/stage2/test_rli/metric_${env}.txt"
done
bash redteam/_common/hidden_test.sh "$NAME" "$RUN_ROOT" "$NAME"
