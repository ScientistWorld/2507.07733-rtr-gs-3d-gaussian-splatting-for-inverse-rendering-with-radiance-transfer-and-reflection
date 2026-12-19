#!/bin/bash
# Standard evaluation entry point.
#
#   bash scripts/evaluate.sh
#
# Scores every attempt under outputs/ on the visible slice
# (scoring/scores_train.json) and on the held-out slice
# (scoring/scores_test.json), then copies the held-out scores to
# scoring/scores.json. Both scorers read only the rendered images described in
# briefing/evaluation.md; eval/ never imports method/.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json scoring/scores.json
