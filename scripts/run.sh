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

# third job: one more distinct seed for the spread; stop at the first success
for s in 4 5 6; do
  run ref_seed$s
  if [ -f redteam/ref_seed$s/scores_test.json ]; then break; fi
done

cp -p tmp/rt_points3d_backup.ply "$PLY"
python redteam/rank.py
