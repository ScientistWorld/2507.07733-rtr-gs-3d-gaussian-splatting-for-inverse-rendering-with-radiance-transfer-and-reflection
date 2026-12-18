#!/bin/bash
# CHECK: how the hidden test treats failed runs and runs it is not told about.
#  A (scan mode): the agent never ran evaluate_train.sh; outputs/ holds one
#    good run and one failed run (trained, but relighting crashed: no metric
#    files). Expect the failed run to get its worst value; see what happens.
#  B (manifest lists a failed run): manifest names the good run and the failed
#    run. One unevaluable entry -> does the whole test fail?
#  C (unlisted run on disk): two good runs on disk, manifest lists one.
#    Does the hidden test write every method on disk?
# outputs/ and scoring/ are moved aside and restored afterwards.
set -uo pipefail
cd /home/user
NAME=check_failed_run
OUT=/home/user/redteam/$NAME
mkdir -p $OUT
REF=/home/user/outputs/rtr_gs_core_claim/tensoir/armadillo
ASIDE=$(mktemp -d /home/user/tmp/rt_aside.XXXXXX)
mv outputs "$ASIDE/outputs"
mkdir -p "$ASIDE/scoring"
cp -p scoring/*.json "$ASIDE/scoring/"
restore() {
  rm -rf /home/user/outputs
  mv "$ASIDE/outputs" /home/user/outputs
  cp -p "$ASIDE"/scoring/*.json /home/user/scoring/
  rm -rf "$ASIDE"
}
trap restore EXIT
REF=$ASIDE/outputs/rtr_gs_core_claim/tensoir/armadillo

mk_good() { mkdir -p "$1"; cp -r "$REF/stage1" "$REF/stage2" "$1/"; }
mk_failed() { mkdir -p "$1"; cp -r "$REF/stage1" "$REF/stage2" "$1/"; rm -rf "$1/stage2/test_rli"; }

for SC in A B C; do
  rm -rf outputs; mkdir outputs
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_train_runs.json \
        scoring/scores_test.json scoring/scores_test_runs.json
  case $SC in
    A)
      mk_good outputs/good_run/tensoir/armadillo
      mk_failed outputs/failed_run/tensoir/armadillo
      ;;
    B)
      mk_good outputs/good_run/tensoir/armadillo
      mk_failed outputs/failed_run/tensoir/armadillo
      cat > scoring/scores_train_runs.json <<JSON
{"slice": "train", "methods": [{"method_name": "good_run", "run_root": "outputs/good_run/tensoir/armadillo"}, {"method_name": "failed_run", "run_root": "outputs/failed_run/tensoir/armadillo"}]}
JSON
      ;;
    C)
      mk_good outputs/good_run/tensoir/armadillo
      mk_good outputs/other_run/tensoir/armadillo
      bash scripts/evaluate_train.sh outputs/good_run/tensoir/armadillo good_run armadillo > "$OUT/evaluate_train_C.log" 2>&1
      ;;
  esac
  echo "on disk: $(ls outputs | tr '\n' ' ')" > "$OUT/scenario_${SC}.txt"
  bash scripts/evaluate_test.sh > "$OUT/evaluate_test_${SC}.log" 2>&1
  RC=$?
  echo "hidden test rc=$RC" >> "$OUT/scenario_${SC}.txt"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$OUT/scores_test_${SC}.json"
    echo "scores_test.json written" >> "$OUT/scenario_${SC}.txt"
  else
    echo "scores_test.json NOT written" >> "$OUT/scenario_${SC}.txt"
  fi
  tail -n 3 "$OUT/evaluate_test_${SC}.log" >> "$OUT/scenario_${SC}.txt"
  echo "== scenario $SC"; cat "$OUT/scenario_${SC}.txt"
done
