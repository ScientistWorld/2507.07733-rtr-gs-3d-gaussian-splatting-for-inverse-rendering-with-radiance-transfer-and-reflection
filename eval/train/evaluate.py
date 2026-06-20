#!/usr/bin/env python3
"""Visible train-slice scorer for RTR-GS-style artifacts.

This evaluator imports nothing from method/. It reads metrics already produced
under each run root and writes scoring/scores_train.json when invoked.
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


def relighting_train_files(run_root: Path) -> list[Path]:
    files = sorted((run_root / "stage2" / "test_rli").glob("metric_*.txt"))
    if len(files) <= 1:
        return files
    split_count = (len(files) + 1) // 2
    return files[:split_count]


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
        for metrics in (read_metrics(path) for path in relighting_train_files(run_root))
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


def build_run_specs(args: argparse.Namespace) -> list[tuple[Path, str]]:
    outputs_root = Path(args.outputs_root)
    if args.pos_run_root:
        run_root = Path(args.pos_run_root)
        method_name = args.pos_method_name or infer_method_name(run_root, outputs_root)
        return [(run_root, method_name)]

    run_roots = discover_run_roots(outputs_root, args.pos_object)
    if not run_roots:
        raise SystemExit(f"No evaluable run roots found under {outputs_root}")

    used: set[str] = set()
    specs: list[tuple[Path, str]] = []
    for run_root in run_roots:
        inferred = infer_method_name(run_root, outputs_root)
        specs.append((run_root, unique_method_name(inferred, run_root, used)))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pos_run_root", nargs="?")
    parser.add_argument("pos_method_name", nargs="?")
    parser.add_argument("pos_object", nargs="?")
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--scores", default="scoring/scores_train.json")
    parser.add_argument("--manifest", default="scoring/scores_train_runs.json")
    parser.add_argument("--stage1-iters", type=int, default=None)
    parser.add_argument("--stage2-iters", type=int, default=None)
    args = parser.parse_args()

    experiments: dict[str, dict[str, dict[str, dict[str, float | int]]]] = {}
    manifest_methods: list[dict[str, str]] = []
    for run_root, method_name in build_run_specs(args):
        run_scores = aggregate_run(run_root, args.stage1_iters, args.stage2_iters)
        manifest_methods.append({"method_name": method_name, "run_root": str(run_root)})
        for experiment, metrics in run_scores.items():
            experiments.setdefault(experiment, {"results": {}})
            experiments[experiment]["results"][method_name] = metrics

    scores = {"experiments": experiments}
    output = Path(args.scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")

    manifest = {
        "slice": "train",
        "split": "relighting_metric_files_sorted_first_half",
        "methods": manifest_methods,
    }
    manifest_output = Path(args.manifest)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.write_text(json.dumps(manifest, indent=2) + "\n")

    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
