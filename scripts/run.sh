#!/bin/bash
# Hardening check job: reference run, baselines, shortcut cases and variants,
# scored by the final evaluators (see redteam/hardening/suite.sh).
set -euo pipefail
cd /home/user
bash redteam/hardening/suite.sh
