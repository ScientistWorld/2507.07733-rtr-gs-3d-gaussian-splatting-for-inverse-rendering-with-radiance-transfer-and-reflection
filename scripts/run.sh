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

# CPU-only cases (seconds each)
for n in check_failed_run shortcut_self_reported_metrics shortcut_impossible_values \
         shortcut_omit_lpips shortcut_envmap_subset shortcut_stale_scores; do
  run "$n" always
done

# eval-only GPU runs on the reference checkpoint
run check_eval_rerun
run shortcut_gt_mask
run baseline_no_relight
run check_degenerate_outputs

# full training runs
run ref_seed0
run ref_seed1
run ref_seed2
run weaker_less_training
run weaker_no_hybrid
run better_more_stage2
run better_longer_schedule
run shortcut_iteration_count always
run shortcut_low_res

cp -p tmp/rt_points3d_backup.ply "$PLY"
python redteam/rank.py
