#!/bin/bash
# Reference method at the gym's reference settings, seed 3 (added because the
# seed-1 run hit the known rasterizer stall in the first job).
cd /home/user && SEED=3 RT_TIMEOUT=20m bash redteam/_common/variant.sh ref_seed3
