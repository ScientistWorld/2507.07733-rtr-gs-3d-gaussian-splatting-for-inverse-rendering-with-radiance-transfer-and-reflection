#!/bin/bash
# Reproduce the gym reference end to end:
#   RTR-GS training (two stages + visibility baking) and rendering of every
#   test pose under the capture light and every environment map, then both
#   evaluators.
#
# Assumes scripts/download.sh has been run and the container is built.
# Settings (scaled from the paper) are documented in scripts/method.sh.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUN_NAME="${RUN_NAME:-RTR-GS}" bash scripts/method.sh
bash scripts/evaluate.sh
