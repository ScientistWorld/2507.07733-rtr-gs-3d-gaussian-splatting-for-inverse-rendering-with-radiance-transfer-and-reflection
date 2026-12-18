#!/bin/bash
# Genuinely better variant (more training): stage 2 runs to 500 total
# iterations instead of 300 (420 joint hybrid/PBR iterations instead of 220).
# 500 is the last iteration before densification starts, so the Gaussian count
# stays at the reference's 5k and the rasterizer stays in its validated regime.
cd /home/user && S2=500 bash redteam/_common/variant.sh better_more_stage2
