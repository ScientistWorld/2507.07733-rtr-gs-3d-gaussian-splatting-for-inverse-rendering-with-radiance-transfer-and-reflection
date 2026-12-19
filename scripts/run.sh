#!/bin/bash
# Designer runner: score the frozen final method artifacts on the visible
# train split and held-out test split.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
