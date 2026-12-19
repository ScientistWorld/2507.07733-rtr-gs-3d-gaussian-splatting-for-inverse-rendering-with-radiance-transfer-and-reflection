# Train/Test Evaluation Design Notes

> **Superseded (2026-12-19 hardening):** the evaluation design described below was replaced.
> The image-based train/test scorers, the rotated-light experiment and the restored reference
> are documented in `HARDENING.md` and `briefing/evaluation.md`.

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked train/test evaluators for method detachment. Both read artifacts from run roots under `outputs/` or from an explicit run root and do not import from `method/`.
- Checked for hardcoded method defaults in the train/test scripts. They pass optional positional arguments through and otherwise let the evaluator enumerate run roots.
- Checked for train/test cross-imports. The two evaluator folders are independent; no cross-imports were found.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran static validation only: `bash -n scripts/evaluate_train.sh`, `bash -n scripts/evaluate_test.sh`, Python bytecode compilation for the two evaluators, and JSON parsing for `scoring/reference.json`.

## Changed

- Replaced the relighting split from sorted first-half/second-half to sorted even-index/odd-index files. This should reduce accidental difficulty skew from filename ordering while keeping the held-out slice independent.
- Removed active wall-clock and FPS scoring from the train/test evaluators and from active `reference.json` metrics. Those values depend on hardware, so they are not reliable ResearchGym scores. The remaining resource constraint is `training_iterations`, which is machine-independent.
- Concentrated effective scoring weight on experiments the train/test harness actually computes: `nvs_object_level` remains 0.35 and `relighting_object_level` is now 0.65. `normal_estimation` and `ablation_shiny_blender` are retained as paper-result context with tiny validator-compatible weights and zero metric coefficients because the current artifacts do not expose normal maps or ablation outputs.
- Added required metric descriptions to `reference.json` and made metrics that the train/test evaluators cannot compute zero-coefficient context fields.
- Added manifest markers noting that `nvs_object_level` is artifact-level rather than a true split; the relighting experiment is the main anti-shortcut held-out signal.

## Runtime Concerns For The Runner Iteration

- `nvs_object_level` is read from a single aggregate metric file, so train and test will match for that experiment. It is useful as a benefit/constraint check but not as a shortcut detector.
- The relighting split is only meaningful when `stage2/test_rli` contains at least two `metric_*.txt` files. With zero files the relighting experiment is absent; with one file train and test both use the same file.
- The evaluator assumes future methods preserve the RTR-GS artifact layout: `stage2/metrics_eval_test.txt` or `stage2/eval/eval.txt`, plus optional `stage2/test_rli/metric_*.txt` files. A different method can still be scored, but it must write compatible artifact files.
- The paper markdown path provided in the prompt was not present on disk during this pass, so metric choices were based on the existing briefing/scoring files and artifact contract.
