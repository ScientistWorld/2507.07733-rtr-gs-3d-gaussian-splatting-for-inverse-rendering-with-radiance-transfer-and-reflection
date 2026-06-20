#!/usr/bin/env python3
"""Aggregate RTR-GS metric files into scoring/scores.json.

This evaluator intentionally imports nothing from method/. It reads artifact
files produced by scripts/method.sh or any future method with the same layout.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean


FLOAT_RE = re.compile(r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")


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
    metrics = read_metrics(path)
    return metrics.get("training time(seconds)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default="outputs/rtr_gs/tensoir/armadillo")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--method-name", default="RTR-GS")
    parser.add_argument("--object", default="armadillo")
    parser.add_argument("--stage1-iters", type=int, default=None)
    parser.add_argument("--stage2-iters", type=int, default=None)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    eval_metrics = read_metrics(run_root / "stage2" / "metrics_eval_test.txt")
    if not eval_metrics:
        eval_metrics = read_metrics(run_root / "stage2" / "eval" / "eval.txt")

    relight_dir = run_root / "stage2" / "test_rli"
    relight_metric_files = sorted(relight_dir.glob("metric_*.txt"))
    relight_metrics = [read_metrics(path) for path in relight_metric_files]

    method_scores: dict[str, float | int] = {}
    if "psnr_pbr" in eval_metrics:
        method_scores["tensoir_psnr"] = eval_metrics["psnr_pbr"]
        method_scores["tensoir_ssim"] = eval_metrics.get("ssim_pbr", 0.0)
        method_scores["tensoir_lpips"] = eval_metrics.get("lpips_pbr", 0.0)
    elif "psnr" in eval_metrics:
        method_scores["tensoir_psnr"] = eval_metrics["psnr"]
        method_scores["tensoir_ssim"] = eval_metrics.get("ssim", 0.0)
        method_scores["tensoir_lpips"] = eval_metrics.get("lpips", 0.0)

    valid_relight = [m for m in relight_metrics if "psnr_pbr" in m]
    if valid_relight:
        method_scores["relight_tensoir_psnr"] = mean(m["psnr_pbr"] for m in valid_relight)
        method_scores["relight_tensoir_ssim"] = mean(m.get("ssim_pbr", 0.0) for m in valid_relight)
        method_scores["relight_tensoir_lpips"] = mean(m.get("lpips_pbr", 0.0) for m in valid_relight)
        method_scores["relighting_envmaps"] = len(valid_relight)

    stage_seconds = [
        seconds
        for seconds in (
            read_training_seconds(run_root / "stage1" / "trainint_time.txt"),
            read_training_seconds(run_root / "stage2" / "trainint_time.txt"),
        )
        if seconds is not None
    ]
    if stage_seconds:
        method_scores["training_time_hours"] = sum(stage_seconds) / 3600.0
    if "fps" in eval_metrics:
        method_scores["fps"] = eval_metrics["fps"]

    if args.stage1_iters is not None:
        method_scores["stage1_iterations"] = args.stage1_iters
    if args.stage2_iters is not None:
        method_scores["training_iterations"] = args.stage2_iters

    if "tensoir_psnr" not in method_scores and "relight_tensoir_psnr" not in method_scores:
        raise SystemExit(f"No usable metrics found under {run_root}")

    scores = {"experiments": {}}
    if "tensoir_psnr" in method_scores:
        scores["experiments"]["nvs_object_level"] = {
            "results": {
                args.method_name: {
                    k: v
                    for k, v in method_scores.items()
                    if k
                    in {
                        "tensoir_psnr",
                        "tensoir_ssim",
                        "tensoir_lpips",
                        "training_time_hours",
                        "fps",
                        "training_iterations",
                    }
                }
            }
        }
    if "relight_tensoir_psnr" in method_scores:
        scores["experiments"]["relighting_object_level"] = {
            "results": {
                args.method_name: {
                    "tensoir_psnr": method_scores["relight_tensoir_psnr"],
                    "tensoir_ssim": method_scores["relight_tensoir_ssim"],
                    "tensoir_lpips": method_scores["relight_tensoir_lpips"],
                    "relighting_envmaps": method_scores["relighting_envmaps"],
                    **(
                        {"training_iterations": method_scores["training_iterations"]}
                        if "training_iterations" in method_scores
                        else {}
                    ),
                }
            }
        }

    output = Path(args.scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
