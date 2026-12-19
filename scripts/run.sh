#!/bin/bash
# TEMPORARY red-team job runner (restored to the gym's version afterwards).
# Runs every redteam/<name>/run.sh in sequence; GPU runs are skipped when
# they already finished in an earlier job (resumable).
set -uo pipefail
cd /home/user
mkdir -p tmp
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# keep the dataset's cached init point cloud as the reference left it
PLY=data/tensoir/armadillo/points3d.ply
[ -f tmp/rt_points3d_backup.ply ] || cp -p "$PLY" tmp/rt_points3d_backup.ply

run() {  # run <name> [always]
  local name="$1" always="${2:-}"
  if [ -z "$always" ] && [ -f "redteam/$name/.done" ]; then
    echo "=== skip $name (done)"; return
  fi
  echo "=== $name start $(date -Is)"
  bash "redteam/$name/run.sh"
  echo "rc=$? $(date -Is)" > "redteam/$name/.done"
  echo "=== $name end $(date -Is)"
}

# fourth job: finish seed 5's relighting evaluation (training already done)
echo "=== ref_seed5 resume start $(date -Is)"
bash redteam/ref_seed5/resume_eval.sh
echo "=== ref_seed5 resume end $(date -Is)"

cp -p tmp/rt_points3d_backup.ply "$PLY"
python redteam/rank.py
