#!/bin/bash
# Reference method at the gym's reference settings, seed 5 (seeds 1 and 3
# stall in the patched rasterizer during stage 1 on every attempt).
cd /home/user && SEED=5 RT_TIMEOUT=15m bash redteam/_common/variant.sh ref_seed5
