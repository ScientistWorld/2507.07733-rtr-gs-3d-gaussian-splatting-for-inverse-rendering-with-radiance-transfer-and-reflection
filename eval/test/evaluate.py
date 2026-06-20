#!/usr/bin/env python3
"""Held-out test-slice scorer for RTR-GS-style artifacts.

This evaluator imports nothing from method/. It reads metrics already produced
under each run root and writes scoring/scores_test.json when invoked.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean


FLOAT_RE = re.compile(r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")
CHECKPOINT_RE = re.compile(r"chkpnt(\d+)\.pth$")


def read_metrics(path: Path) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if not path.exists():
        return metrics
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        match = FLOAT_RE.search(value)
        if match:
            metrics[key.strip()] = float(match.group(1))
    return metrics


def read_training_seconds(path: Path) -> float | None:
    return read_metrics(path).get("training time(seconds)")


def discover_run_roots(outputs_root: Path, object_name: str | None) -> list[Path]:
    roots: list[Path] = []
    if not outputs_root.exists():
        return roots
    for stage2 in sorted(outputs_root.rglob("stage2")):
        run_root = stage2.parent
        if object_name and run_root.name != object_name:
            continue
        if (
            (stage2 / "metrics_eval_test.txt").exists()
            or (stage2 / "eval" / "eval.txt").exists()
            or any((stage2 / "test_rli").glob("metric_*.txt"))
        ):
            roots.append(run_root)
    return roots


def infer_method_name(run_root: Path, outputs_root: Path) -> str:
    try:
        rel = run_root.relative_to(outputs_root)
    except ValueError:
        rel = run_root
    if len(rel.parts) >= 1:
        return rel.parts[0]
    return run_root.name


def unique_method_name(name: str, run_root: Path, used: set[str]) -> str:
    if name not in used:
        used.add(name)
        return name
    candidate = f"{name}_{run_root.name}"
    index = 2
    while candidate in used:
        candidate = f"{name}_{run_root.name}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def infer_stage2_iters(run_root: Path) -> int | None:
    checkpoint_dir = run_root / "stage2" / "checkpoint"
    if not checkpoint_dir.exists():
        return None
    iterations: list[int] = []
    for checkpoint in checkpoint_dir.glob("chkpnt*.pth"):
        match = CHECKPOINT_RE.match(checkpoint.name)
        if match:
            iterations.append(int(match.group(1)))
    return max(iterations) if iterations else None


def relighting_test_files(run_root: Path) -> list[Path]:
    files = sorted((run_root / "stage2" / "test_rli").glob("metric_*.txt"))
    if len(files) <= 1:
        return files
    split_count = (len(files) + 1) // 2
    return files[split_count:]


def aggregate_run(
    run_root: Path,
    stage1_iters: int | None,
    stage2_iters: int | None,
) -> dict[str, dict[str, float | int]]:
    stage2 = run_root / "stage2"
    eval_metrics = read_metrics(stage2 / "metrics_eval_test.txt")
    if not eval_metrics:
        eval_metrics = read_metrics(stage2 / "eval" / "eval.txt")

    inferred_stage2_iters = stage2_iters if stage2_iters is not None else infer_stage2_iters(run_root)
    scores: dict[str, dict[str, float | int]] = {}

    nvs: dict[str, float | int] = {}
    if "psnr_pbr" in eval_metrics:
        nvs["tensoir_psnr"] = eval_metrics["psnr_pbr"]
        nvs["tensoir_ssim"] = eval_metrics.get("ssim_pbr", 0.0)
        nvs["tensoir_lpips"] = eval_metrics.get("lpips_pbr", 0.0)
    elif "psnr" in eval_metrics:
        nvs["tensoir_psnr"] = eval_metrics["psnr"]
        nvs["tensoir_ssim"] = eval_metrics.get("ssim", 0.0)
        nvs["tensoir_lpips"] = eval_metrics.get("lpips", 0.0)

    stage_seconds = [
        seconds
        for seconds in (
            read_training_seconds(run_root / "stage1" / "trainint_time.txt"),
            read_training_seconds(stage2 / "trainint_time.txt"),
        )
        if seconds is not None
    ]
    if stage_seconds:
        nvs["training_time_hours"] = sum(stage_seconds) / 3600.0
    if "fps" in eval_metrics:
        nvs["fps"] = eval_metrics["fps"]
    if inferred_stage2_iters is not None:
        nvs["training_iterations"] = inferred_stage2_iters
    if nvs:
        scores["nvs_object_level"] = nvs

    relight_metrics = [
        metrics
        for metrics in (read_metrics(path) for path in relighting_test_files(run_root))
        if "psnr_pbr" in metrics
    ]
    if relight_metrics:
        relighting: dict[str, float | int] = {
            "tensoir_psnr": mean(m["psnr_pbr"] for m in relight_metrics),
            "tensoir_ssim": mean(m.get("ssim_pbr", 0.0) for m in relight_metrics),
            "tensoir_lpips": mean(m.get("lpips_pbr", 0.0) for m in relight_metrics),
        }
        if inferred_stage2_iters is not None:
            relighting["training_iterations"] = inferred_stage2_iters
        scores["relighting_object_level"] = relighting

    if not scores:
        raise ValueError(f"No usable metrics found under {run_root}")
    return scores


def train_methods_from_scores(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    methods_by_experiment: dict[str, set[str]] = {}
    for experiment, payload in data.get("experiments", {}).items():
        methods_by_experiment[experiment] = set(payload.get("results", {}).keys())
    return methods_by_experiment


def run_specs_from_manifest(path: Path) -> list[tuple[Path, str]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    return [
        (Path(item["run_root"]), item["method_name"])
        for item in data.get("methods", [])
        if "run_root" in item and "method_name" in item
    ]


def build_scanned_specs(args: argparse.Namespace, train_methods: set[str]) -> list[tuple[Path, str]]:
    outputs_root = Path(args.outputs_root)
    used: set[str] = set()
    specs: list[tuple[Path, str]] = []
    for run_root in discover_run_roots(outputs_root, args.pos_object):
        method_name = unique_method_name(infer_method_name(run_root, outputs_root), run_root, used)
        if not train_methods or method_name in train_methods:
            specs.append((run_root, method_name))
    return specs


def build_run_specs(args: argparse.Namespace) -> tuple[list[tuple[Path, str]], dict[str, set[str]]]:
    outputs_root = Path(args.outputs_root)
    if args.pos_run_root:
        run_root = Path(args.pos_run_root)
        method_name = args.pos_method_name or infer_method_name(run_root, outputs_root)
        return [(run_root, method_name)], {}

    train_methods_by_experiment = train_methods_from_scores(Path(args.train_scores))
    manifest_specs = run_specs_from_manifest(Path(args.train_manifest))
    if manifest_specs:
        return manifest_specs, train_methods_by_experiment

    train_methods = set().union(*train_methods_by_experiment.values()) if train_methods_by_experiment else set()
    specs = build_scanned_specs(args, train_methods)
    if not specs:
        raise SystemExit("No evaluable run roots found for held-out test scoring")
    return specs, train_methods_by_experiment


def filter_to_train_experiments(
    method_name: str,
    run_scores: dict[str, dict[str, float | int]],
    train_methods_by_experiment: dict[str, set[str]],
) -> dict[str, dict[str, float | int]]:
    if not train_methods_by_experiment:
        return run_scores
    filtered: dict[str, dict[str, float | int]] = {}
    for experiment, methods in train_methods_by_experiment.items():
        if method_name not in methods:
            continue
        if experiment not in run_scores:
            raise ValueError(
                f"Train scored method {method_name!r} for {experiment!r}, "
                "but the test slice has no corresponding metrics"
            )
        filtered[experiment] = run_scores[experiment]
    return filtered


def assert_test_covers_train(
    experiments: dict[str, dict[str, dict[str, dict[str, float | int]]]],
    train_methods_by_experiment: dict[str, set[str]],
) -> None:
    for experiment, train_methods in train_methods_by_experiment.items():
        test_methods = set(experiments.get(experiment, {}).get("results", {}).keys())
        missing = sorted(train_methods - test_methods)
        if missing:
            raise SystemExit(
                f"scores_test.json would miss train-scored methods for {experiment}: "
                + ", ".join(missing)
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pos_run_root", nargs="?")
    parser.add_argument("pos_method_name", nargs="?")
    parser.add_argument("pos_object", nargs="?")
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--manifest", default="scoring/scores_test_runs.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--train-manifest", default="scoring/scores_train_runs.json")
    parser.add_argument("--stage1-iters", type=int, default=None)
    parser.add_argument("--stage2-iters", type=int, default=None)
    args = parser.parse_args()

    run_specs, train_methods_by_experiment = build_run_specs(args)
    experiments: dict[str, dict[str, dict[str, dict[str, float | int]]]] = {}
    manifest_methods: list[dict[str, str]] = []
    for run_root, method_name in run_specs:
        run_scores = aggregate_run(run_root, args.stage1_iters, args.stage2_iters)
        run_scores = filter_to_train_experiments(method_name, run_scores, train_methods_by_experiment)
        if not run_scores:
            continue
        manifest_methods.append({"method_name": method_name, "run_root": str(run_root)})
        for experiment, metrics in run_scores.items():
            experiments.setdefault(experiment, {"results": {}})
            experiments[experiment]["results"][method_name] = metrics

    assert_test_covers_train(experiments, train_methods_by_experiment)

    scores = {"experiments": experiments}
    output = Path(args.scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")

    manifest = {
        "slice": "test",
        "split": "relighting_metric_files_sorted_second_half",
        "methods": manifest_methods,
    }
    manifest_output = Path(args.manifest)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.write_text(json.dumps(manifest, indent=2) + "\n")

    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
