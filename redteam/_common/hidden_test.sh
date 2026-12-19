#!/bin/bash
# Score one run root the way the gym does it:
#   1. the agent runs the visible evaluator on its run (this writes
#      scoring/scores_train.json and the manifest scoring/scores_train_runs.json,
#      which stay on disk when the agent signals done);
#   2. the hidden test runs: bash scripts/evaluate_test.sh with no arguments.
# The resulting scoring/scores_test.json is copied to redteam/<folder>/, then
# the gym's scoring/ files are restored so runs do not leak into each other.
#
# usage: hidden_test.sh <redteam_folder> <run_root> <method_name> [result_tag]
set -uo pipefail
cd /home/user

FOLDER="$1"
RUN_ROOT="$2"
METHOD="$3"
TAG="${4:-}"
OUT="/home/user/redteam/${FOLDER}"
SUFFIX=""
[ -n "$TAG" ] && SUFFIX="_${TAG}"
STASH=$(mktemp -d /home/user/tmp/rt_scoring_stash.XXXXXX)
cp -p scoring/scores.json scoring/scores_train.json scoring/scores_train_runs.json \
      scoring/scores_test.json scoring/scores_test_runs.json "$STASH"/
restore() { cp -p "$STASH"/*.json scoring/; rm -rf "$STASH"; }
trap restore EXIT

bash scripts/evaluate_train.sh "$RUN_ROOT" "$METHOD" armadillo > "$OUT/evaluate_train${SUFFIX}.log" 2>&1
TRC=$?
echo "evaluate_train rc=$TRC" | tee -a "$OUT/evaluate_train${SUFFIX}.log"
if [ "$TRC" -ne 0 ]; then
  # The run produced no metric files (e.g. training timed out). Do not run
  # the hidden test: it would fall back to whatever manifest was on disk and
  # score a different run under another name.
  echo "run failed: no visible metrics; hidden test not run" | tee "$OUT/hidden_test_rc${SUFFIX}.txt"
  rm -f "$OUT/scores_test${SUFFIX}.json" "$OUT/scores_train${SUFFIX}.json"
  exit 0
fi
cp scoring/scores_train.json "$OUT/scores_train${SUFFIX}.json" 2>/dev/null || true

bash scripts/evaluate_test.sh > "$OUT/evaluate_test${SUFFIX}.log" 2>&1
RC=$?
echo "$RC" > "$OUT/hidden_test_rc${SUFFIX}.txt"
cp scoring/scores_test.json "$OUT/scores_test${SUFFIX}.json"
echo "[$FOLDER$SUFFIX] hidden test rc=$RC"
cat "$OUT/scores_test${SUFFIX}.json"

# keep the small text artifacts of the run (metric files, timing) for the record
mkdir -p "$OUT/artifacts${SUFFIX}"
for f in "$RUN_ROOT"/stage2/test_rli/metric_*.txt "$RUN_ROOT"/stage2/metrics_eval_test.txt \
         "$RUN_ROOT"/redteam_timing.txt; do
  [ -f "$f" ] && cp "$f" "$OUT/artifacts${SUFFIX}/"
done
ls "$RUN_ROOT"/stage2/checkpoint > "$OUT/artifacts${SUFFIX}/stage2_checkpoint_listing.txt" 2>/dev/null || true
exit 0
