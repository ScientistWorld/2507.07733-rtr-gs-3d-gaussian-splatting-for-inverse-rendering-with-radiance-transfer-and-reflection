#!/bin/bash
# Genuinely better variant (much more training, closer to the paper):
# 480 stage-1 iterations (vs 80) and 1500 total iterations (vs 300).
# Densification is pushed past the end of training to stay below the
# point count where the patched rasterizer stalls; everything else equal.
cd /home/user && S1=480 S2=1500 STAGE2_EXTRA="--densify_from_iter 100000" \
  RT_TIMEOUT=45m bash redteam/_common/variant.sh better_longer_schedule
