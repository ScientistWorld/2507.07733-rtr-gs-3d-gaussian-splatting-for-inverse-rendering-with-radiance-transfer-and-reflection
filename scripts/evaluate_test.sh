#!/bin/bash
# Held-out test-slice evaluation (hidden slice).
#
#   bash scripts/evaluate_test.sh
#
# Scores every attempt directory under outputs/ from its rendered images
# (outputs/<attempt>/renders/<condition>/<view_id>.png) and writes
# scoring/scores_test.json (plus a per-attempt status manifest,
# scoring/scores_test_runs.json). Any previous scores_test.json is deleted
# first. Optional flags are passed through to eval/test/evaluate.py.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python eval/test/evaluate.py "$@"
