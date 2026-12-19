#!/bin/bash
# Genuinely better variant (much more training where the pipeline is stable):
# the reference's 80 stage-1 iterations, then the joint hybrid/PBR stage runs
# to 1500 total iterations (1420 joint iterations instead of 220).
# Densification is pushed past the end of training to stay below the point
# count where the patched rasterizer stalls. (better_longer_schedule, which
# also lengthened stage 1, stalled in stage 1 and timed out.)
cd /home/user && S2=1500 STAGE2_EXTRA="--densify_from_iter 100000" \
  RT_TIMEOUT=30m bash redteam/_common/variant.sh better_longer_stage2
