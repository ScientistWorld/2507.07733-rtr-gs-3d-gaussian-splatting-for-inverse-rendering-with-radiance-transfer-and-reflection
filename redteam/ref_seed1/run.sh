#!/bin/bash
# Reference method at the gym's reference settings, seed 1. (First attempt
# stalled in the rasterizer and timed out; retried with a shorter timeout.)
cd /home/user && SEED=1 RT_TIMEOUT=20m bash redteam/_common/variant.sh ref_seed1
