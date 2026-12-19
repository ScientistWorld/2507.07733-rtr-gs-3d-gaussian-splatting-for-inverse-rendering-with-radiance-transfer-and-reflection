#!/bin/bash
# Reproduce the gym reference end to end: RTR-GS training (stage 1, visibility
# baking, stage 2), rendering of every test pose under every condition, then
# the visible and hidden evaluators (scoring/scores_{train,test}.json).
# The hardening check suite (variants, baselines, shortcut cases) is
# redteam/hardening/suite.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/reproduce.sh
