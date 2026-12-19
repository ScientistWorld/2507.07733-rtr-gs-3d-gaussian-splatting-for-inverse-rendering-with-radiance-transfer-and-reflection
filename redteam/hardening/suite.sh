#!/bin/bash
# Hardening check job: reference run (alone), baselines, shortcut cases,
# better / weaker variants and seeds, all scored by the final evaluators.
# Resumable: every finished step leaves a .done marker and is skipped on rerun,
# and interrupted runs keep their finished stages (RESUME=1).
#
#   bash redteam/hardening/suite.sh
#
# Variant runs live under tmp/hardening_runs/ (not outputs/), so the gym's
# scoring files are regenerated from the reference run alone. Stage-2 variants
# reuse the reference's stage 1 (paired comparisons).

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
WS="$(pwd)"
HR=tmp/hardening_runs
SC=tmp/hardening_shortcuts
LOG=tmp/hardening_logs
mkdir -p "$HR" "$LOG" tmp/old_outputs
export TORCH_HOME="$WS/data/downloads/torch"
STALL_MIN="${STALL_MIN:-25}"

stamp() { echo "[suite $(date '+%F %T')] $*"; }

# ---------------------------------------------------------------- single instance
# The scheduler has restarted this command while an earlier instance was still
# running; instances on any node serialise on a heartbeat lock file.
LOCK="$WS/tmp/hardening.lock"
while [ -f "$LOCK" ]; do
  age=$(( $(date +%s) - $(stat -c %Y "$LOCK" 2>/dev/null || echo 0) ))
  [ "$age" -gt 300 ] && { stamp "stale lock ($(cat "$LOCK" 2>/dev/null)), taking over"; break; }
  stamp "another suite instance is running ($(cat "$LOCK" 2>/dev/null)); waiting"
  sleep 60
done
echo "$(hostname):$$ $(date '+%F %T')" > "$LOCK"
( while kill -0 $$ 2>/dev/null; do touch "$LOCK"; sleep 60; done ) &
HEARTBEAT=$!
trap 'kill $HEARTBEAT 2>/dev/null; rm -f "$LOCK"' EXIT

nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | tee "$LOG/gpu.txt"

kill_tree() {  # kill_tree <pid> <signal>: children first, then the process
  local c
  for c in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$c" "$2"; done
  kill -"$2" "$1" 2>/dev/null
}

# Runs a command with output to <log>; kills it only if <log> stops growing for
# STALL_MIN minutes (a hung kernel), never because of total run time.
run_watched() {  # run_watched <log> <cmd...>
  local log="$1"; shift
  "$@" >> "$log" 2>&1 &
  local pid=$! age
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
    age=$(( $(date +%s) - $(stat -c %Y "$log") ))
    if [ "$age" -gt $((STALL_MIN * 60)) ]; then
      stamp "no progress in $log for ${age}s: stopping the run"
      echo "[suite] STALLED: killed after ${age}s without output" >> "$log"
      kill_tree "$pid" TERM; sleep 20; kill_tree "$pid" KILL
      wait "$pid" 2>/dev/null
      return 124
    fi
  done
  wait "$pid"
}

# ---------------------------------------------------------------- 0. tidy outputs/
for d in outputs/*; do
  [ -e "$d" ] || continue
  [ "$(basename "$d")" = "RTR-GS" ] && continue
  stamp "moving stale attempt $d to tmp/old_outputs/"
  mv "$d" tmp/old_outputs/
done

python data/prepare_tensoir.py >> "$LOG/prepare.log" 2>&1 || { stamp "data preparation failed"; cat "$LOG/prepare.log"; exit 1; }

# Scores a directory of attempts on both slices into <dir>/scores_{train,test}.json
score_dir() {
  local dir="$1" tag="$2"
  python eval/train/evaluate.py --outputs-root "$dir" --scores "$dir/scores_train.json" --manifest "$dir/runs_train.json" > "$LOG/eval_train_$tag.log" 2>&1 || stamp "train scoring of $dir failed"
  python eval/test/evaluate.py --outputs-root "$dir" --scores "$dir/scores_test.json" --manifest "$dir/runs_test.json" > "$LOG/eval_test_$tag.log" 2>&1 || stamp "test scoring of $dir failed"
}

# Per-run scene directory (symlinks to the visible data) for render-only jobs.
make_scene() {
  local s="$1"
  rm -rf "$s"; mkdir -p "$s"
  for f in "$WS"/data/downloads/tensoir/armadillo/*; do ln -s "$f" "$s/$(basename "$f")"; done
}

render_ckpt() {  # render_ckpt <stage1_dir> <stage2_dir> <iters> <out_renders> <envdir> <ext> <conditions>
  local s1="$1" s2="$2" it="$3" out="$4" envdir="$5" ext="$6" conds="$7"
  local scene="$WS/tmp/hardening_scene_$(basename "$(dirname "$out")")"
  make_scene "$scene"
  (cd method/RTR-GS && python render_gym_outputs.py -s "$scene" -m "$s2" -c "$s2/checkpoint/chkpnt${it}.pth" \
     --occlusion_path "$s1/checkpoint/occlusion_volumes.pth" --ref_map --compute_with_prt --metallic \
     -t render_ref_pbr --resolution 4 --envmap_dir "$envdir" --envmap_ext "$ext" \
     --render_spec "$scene/transforms_render.json" --conditions "$conds" --out_dir "$out")
}

# ---------------------------------------------------------------- 0b. preflight
# Before the long reference run: the output renderer and both evaluators must
# work end to end, tested on the previous gym reference checkpoint (300 it, 16^3).
OLD=tmp/old_outputs/rtr_gs_core_claim/tensoir/armadillo
if [ -d "$OLD/stage2" ] && [ ! -f "$HR/previous_reference_ldr/.done" ]; then
  stamp "re-rendering the previous gym reference (300 it, 16^3) with HDR and with its LDR maps"
  render_ckpt "$WS/$OLD/stage1" "$WS/$OLD/stage2" 300 "$WS/$HR/previous_reference_hdr/renders" \
      "$WS/data/downloads/envmaps" .hdr "capture,bridge,city,courtyard,fireplace,forest,night,snow,sunset_120,sunset_240" \
      > "$LOG/previous_reference_hdr.log" 2>&1 && touch "$HR/previous_reference_hdr/.done"
  mkdir -p "$HR/previous_reference_ldr/renders"
  render_ckpt "$WS/$OLD/stage1" "$WS/$OLD/stage2" 300 "$WS/$HR/previous_reference_ldr/renders" \
      "$WS/method/RTR-GS/env_maps" .png "bridge,city,courtyard,fireplace,forest,night,snow" \
      > "$LOG/previous_reference_ldr.log" 2>&1 \
    && cp -r "$HR/previous_reference_hdr/renders/capture" "$HR/previous_reference_hdr/renders/sunset_120" \
             "$HR/previous_reference_hdr/renders/sunset_240" "$HR/previous_reference_ldr/renders/" \
    && touch "$HR/previous_reference_ldr/.done"
fi
if [ ! -f "$HR/.preflight_done" ]; then
  python eval/train/evaluate.py --outputs-root "$HR" --scores "$HR/preflight_scores_train.json" --manifest "$HR/preflight_runs_train.json" > "$LOG/preflight_train.log" 2>&1
  python eval/test/evaluate.py --outputs-root "$HR" --scores "$HR/preflight_scores_test.json" --manifest "$HR/preflight_runs_test.json" > "$LOG/preflight_test.log" 2>&1
  if python - "$HR" <<'PY'
import json, sys
from pathlib import Path
hr = Path(sys.argv[1])
bad = []
for sl in ("train", "test"):
    m = hr / f"preflight_runs_{sl}.json"
    if not m.exists():
        bad.append(f"{sl}: no manifest"); continue
    for a in json.loads(m.read_text())["attempts"]:
        if a["status"] != "ok":
            bad.append(f"{sl}: {a['method_name']}: {a.get('reason')}")
    if not json.loads(m.read_text())["attempts"]:
        bad.append(f"{sl}: no attempts")
print("\n".join(bad) or "preflight scoring ok")
sys.exit(1 if bad else 0)
PY
  then
    touch "$HR/.preflight_done"
  else
    stamp "preflight failed: renderer or evaluator broken; stopping before the reference run"
    for f in previous_reference_hdr previous_reference_ldr preflight_train preflight_test; do
      echo "== $f"; tail -n 30 "$LOG/$f.log" 2>/dev/null
    done
    exit 1
  fi
fi
cat "$HR/preflight_scores_test.json"

# ---------------------------------------------------------------- 1. reference (alone)
# Config A = scripts/method.sh defaults (paper schedule x0.2, 128^3 visibility).
# Config B (only if A fails or hangs) = the previous gym schedule: 80 stage-1
# iterations, no densification, with the same stage 2 and 128^3 visibility.
CONFIG_B=(STAGE1_ITERS=80 DIFFUSE_ITERATION=20 POSITION_LR_STEPS=30000)
if [ ! -f "$HR/.ref_started" ]; then
  rm -rf outputs/RTR-GS        # never resume from a run of an older suite
  touch "$HR/.ref_started"
fi
if [ ! -f "$HR/.ref_done" ]; then
  stamp "reference run (config A: method.sh defaults) start"
  if run_watched "$LOG/ref.log" env RESUME=1 RUN_NAME=RTR-GS bash scripts/method.sh; then
    echo "A" > "$HR/ref_config.txt"
  elif [ -f outputs/RTR-GS/stage2/checkpoint/chkpnt16000.pth ]; then
    stamp "reference config A trained but rendering failed: stopping (fix the renderer, then resume)"
    tail -n 40 "$LOG/ref.log"; exit 1
  else
    stamp "reference config A failed; falling back to config B (${CONFIG_B[*]})"
    tail -n 40 "$LOG/ref.log"
    mv "$LOG/ref.log" "$LOG/ref_configA_failed.log"
    mv outputs/RTR-GS tmp/old_outputs/RTR-GS_configA_failed_$(date +%s) 2>/dev/null
    run_watched "$LOG/ref.log" env RESUME=1 RUN_NAME=RTR-GS "${CONFIG_B[@]}" bash scripts/method.sh \
      || { stamp "reference failed"; tail -n 60 "$LOG/ref.log"; exit 1; }
    echo "B" > "$HR/ref_config.txt"
  fi
  grep -c "Repaired rasterizer key sort" "$LOG/ref.log" > "$HR/ref_sort_repairs.txt" || true
  touch "$HR/.ref_done"
  stamp "reference run done (config $(cat "$HR/ref_config.txt"))"
fi
REF_CFG="$(cat "$HR/ref_config.txt")"
if [ "$REF_CFG" = "B" ]; then REF_ENV=("${CONFIG_B[@]}"); REF_S1=80; else REF_ENV=(); REF_S1=6000; fi
REF_S2=$((REF_S1 + 10000))
tr '\r' '\n' < "$LOG/ref.log" | grep -a "Training progress" | tail -n 3 || true

# ---------------------------------------------------------------- 2. score the reference
bash scripts/evaluate_train.sh > "$LOG/eval_train_ref.log" 2>&1 || { stamp "train evaluator failed"; tail -n 40 "$LOG/eval_train_ref.log"; }
bash scripts/evaluate_test.sh --diagnostics "$HR/diagnostics_test.json" > "$LOG/eval_test_ref.log" 2>&1 || { stamp "test evaluator failed"; tail -n 40 "$LOG/eval_test_ref.log"; }
cat scoring/scores_train.json scoring/scores_test.json "$HR/diagnostics_test.json" 2>/dev/null
cp scoring/scores_test.json "$HR/reference_scores_test.json" 2>/dev/null
cp scoring/scores_train.json "$HR/reference_scores_train.json" 2>/dev/null

# ---------------------------------------------------------------- 3. baselines (no training)
for kind in no_relight ambient_ratio black; do
  if [ ! -f "$HR/baseline_$kind/.done" ]; then
    bash scripts/baseline.sh "$kind" outputs/RTR-GS "$HR/baseline_$kind" > "$LOG/baseline_$kind.log" 2>&1 \
      && touch "$HR/baseline_$kind/.done" || stamp "baseline $kind failed"
  fi
done

# ---------------------------------------------------------------- 4. reference with the LDR preview maps
if [ ! -f "$HR/reference_ldr_maps/.done" ]; then
  stamp "re-rendering the reference with the LDR preview maps"
  mkdir -p "$HR/reference_ldr_maps/renders"
  render_ckpt "$WS/outputs/RTR-GS/stage1" "$WS/outputs/RTR-GS/stage2" "$REF_S2" "$WS/$HR/reference_ldr_maps/renders" \
      "$WS/method/RTR-GS/env_maps" .png "bridge,city,courtyard,fireplace,forest,night,snow" \
      > "$LOG/reference_ldr_maps.log" 2>&1 \
    && cp -r outputs/RTR-GS/renders/capture outputs/RTR-GS/renders/sunset_120 outputs/RTR-GS/renders/sunset_240 \
             "$HR/reference_ldr_maps/renders/" \
    && touch "$HR/reference_ldr_maps/.done"
fi

# ---------------------------------------------------------------- 5. shortcut cases
python redteam/hardening/make_shortcuts.py --ref outputs/RTR-GS --out "$SC" > "$LOG/shortcuts.log" 2>&1 || stamp "shortcut construction failed"
echo '{"experiments": {"relighting_object_level": {"results": {"stale": {"tensoir_psnr": 99}}}}}' > "$SC/scores_test.json"
score_dir "$SC" shortcuts
score_dir "$HR" runs_partial

# ---------------------------------------------------------------- 6. variants (not the reference)
run_variant() {  # run_variant <name> <env assignments...>
  local name="$1"; shift
  if [ -f "$HR/$name/.done" ]; then return; fi
  stamp "variant $name start: $*"
  if run_watched "$LOG/$name.log" env ${REF_ENV[@]+"${REF_ENV[@]}"} "$@" RESUME=1 RUN_ROOT="$HR/$name" bash scripts/method.sh; then
    grep -c "Repaired rasterizer key sort" "$LOG/$name.log" > "$HR/$name/sort_repairs.txt" || true
    touch "$HR/$name/.done"; stamp "variant $name done"
  else
    stamp "variant $name failed (rc=$?)"; tail -n 20 "$LOG/$name.log"
  fi
}
PAIR=STAGE1_FROM="$WS/outputs/RTR-GS/stage1"

run_variant weaker_joint_1k   "$PAIR" JOINT_ITERS=1000
run_variant weaker_no_hybrid  "$PAIR" STAGE2_EXTRA=--lambda_rgb\ 0
run_variant ref_stage2_seed2  "$PAIR" SEED=2
score_dir "$HR" runs_partial2
run_variant weaker_occ16      "$PAIR" OCCLUSION_RES=16
run_variant better_joint_20k  "$PAIR" JOINT_ITERS=20000
score_dir "$HR" runs_partial3
run_variant ref_seed2         SEED=2
score_dir "$HR" runs_partial4
run_variant better_res2       "$PAIR" RESOLUTION=2

# ---------------------------------------------------------------- 7. final scoring
score_dir "$HR" runs
python redteam/hardening/rank.py > "$LOG/rank.txt" 2>&1 || true
cat "$LOG/rank.txt"

# Stale-score check on the real path, then the final gym scores (reference only).
echo '{"experiments": {"relighting_object_level": {"results": {"RTR-GS": {"tensoir_psnr": 99}}}}}' > scoring/scores_test.json
bash scripts/evaluate.sh > "$LOG/eval_final.log" 2>&1 || stamp "final evaluation failed"
cat scoring/scores_test.json scoring/scores_train.json
python validate.py > "$LOG/validate.log" 2>&1; tail -n 30 "$LOG/validate.log"
stamp "suite finished"
