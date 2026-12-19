#!/bin/bash
# Hardening check job: reference run (alone), baselines, shortcut cases,
# better / weaker variants and seeds, all scored by the final evaluators.
# Resumable: every finished step leaves a .done marker and is skipped on rerun.
#
#   bash redteam/hardening/suite.sh
#
# Variant runs live under tmp/hardening_runs/ (not outputs/), so the gym's
# scoring files are regenerated from the reference run alone.

set -uo pipefail
cd /home/user
WS=/home/user
HR=tmp/hardening_runs
SC=tmp/hardening_shortcuts
LOG=tmp/hardening_logs
mkdir -p "$HR" "$LOG" tmp/old_outputs
export TORCH_HOME="$WS/data/downloads/torch"

stamp() { echo "[suite $(date '+%F %T')] $*"; }
nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | tee "$LOG/gpu.txt"

# ---------------------------------------------------------------- 0. tidy outputs/
for d in outputs/*; do
  [ -e "$d" ] || continue
  [ "$(basename "$d")" = "RTR-GS" ] && continue
  stamp "moving stale attempt $d to tmp/old_outputs/"
  mv "$d" tmp/old_outputs/
done

python data/prepare_tensoir.py >> "$LOG/prepare.log" 2>&1 || { stamp "data preparation failed"; cat "$LOG/prepare.log"; exit 1; }

# ---------------------------------------------------------------- 1. reference (alone)
if [ ! -f "$HR/.ref_done" ]; then
  stamp "reference run (OCCLUSION_RES=128) start"
  if RUN_NAME=RTR-GS OCCLUSION_RES=128 bash scripts/method.sh > "$LOG/ref.log" 2>&1; then
    echo "OCCLUSION_RES=128" > "$HR/ref_config.txt"
  else
    stamp "reference with 128^3 visibility failed; falling back to 16^3"
    tail -n 40 "$LOG/ref.log"
    mv "$LOG/ref.log" "$LOG/ref_occ128_failed.log"
    RUN_NAME=RTR-GS OCCLUSION_RES=16 bash scripts/method.sh > "$LOG/ref.log" 2>&1 || { stamp "reference failed"; tail -n 60 "$LOG/ref.log"; exit 1; }
    echo "OCCLUSION_RES=16" > "$HR/ref_config.txt"
  fi
  grep -c "Recovered rasterizer prefix scan" "$LOG/ref.log" > "$HR/ref_prefix_repairs.txt" || true
  touch "$HR/.ref_done"
  stamp "reference run done ($(cat "$HR/ref_config.txt"))"
fi
REF_OCC="$(sed 's/OCCLUSION_RES=//' "$HR/ref_config.txt")"

# ---------------------------------------------------------------- 2. score the reference
bash scripts/evaluate_train.sh > "$LOG/eval_train_ref.log" 2>&1 || { stamp "train evaluator failed"; tail -n 40 "$LOG/eval_train_ref.log"; }
bash scripts/evaluate_test.sh --diagnostics "$HR/diagnostics_test.json" > "$LOG/eval_test_ref.log" 2>&1 || { stamp "test evaluator failed"; tail -n 40 "$LOG/eval_test_ref.log"; }
cat scoring/scores_train.json scoring/scores_test.json "$HR/diagnostics_test.json" 2>/dev/null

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

# ---------------------------------------------------------------- 3. baselines (no training)
for kind in no_relight ambient_ratio black; do
  if [ ! -f "$HR/baseline_$kind/.done" ]; then
    bash scripts/baseline.sh "$kind" outputs/RTR-GS "$HR/baseline_$kind" > "$LOG/baseline_$kind.log" 2>&1 \
      && touch "$HR/baseline_$kind/.done" || stamp "baseline $kind failed"
  fi
done

# ---------------------------------------------------------------- 4. previous gym reference on the new test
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
if [ ! -f "$HR/reference_ldr_maps/.done" ]; then
  stamp "re-rendering the reference with the LDR preview maps"
  mkdir -p "$HR/reference_ldr_maps/renders"
  render_ckpt "$WS/outputs/RTR-GS/stage1" "$WS/outputs/RTR-GS/stage2" 10080 "$WS/$HR/reference_ldr_maps/renders" \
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
run_variant() {  # run_variant <name> <timeout> <env assignments...>
  local name="$1" to="$2"; shift 2
  if [ -f "$HR/$name/.done" ]; then return; fi
  stamp "variant $name start: $*"
  if env "$@" RUN_ROOT="$HR/$name" OCCLUSION_RES="${VARIANT_OCC:-$REF_OCC}" timeout "$to" bash scripts/method.sh > "$LOG/$name.log" 2>&1; then
    grep -c "Recovered rasterizer prefix scan" "$LOG/$name.log" > "$HR/$name/prefix_repairs.txt" || true
    touch "$HR/$name/.done"; stamp "variant $name done"
  else
    stamp "variant $name failed or timed out (rc=$?)"; tail -n 20 "$LOG/$name.log"
  fi
}

run_variant better_stage2_20k 100m STAGE2_ITERS=20080
run_variant weaker_no_hybrid 80m STAGE2_EXTRA=--lambda_rgb\ 0
run_variant ref_seed2 80m SEED=2
run_variant weaker_stage2_1k 60m STAGE2_ITERS=1080
if [ "$REF_OCC" != "16" ]; then
  VARIANT_OCC=16 run_variant weaker_occ16 80m STAGE2_ITERS=10080
fi
run_variant ref_seed5 80m SEED=5
score_dir "$HR" runs_partial2
run_variant better_res2 90m RESOLUTION=2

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
