#!/bin/bash
# Clearly weaker variant (key idea removed): the paper's "w/o hybrid rendering"
# ablation. During the decomposition stage only the PBR branch is supervised
# (--lambda_rgb 0 removes the hybrid radiance/reflection loss). The paper reports
# relighting dropping 26.16 -> 25.18 dB on Shiny Blender for this ablation.
cd /home/user && STAGE2_EXTRA="--lambda_rgb 0" bash redteam/_common/variant.sh weaker_no_hybrid
