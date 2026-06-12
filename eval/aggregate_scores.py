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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default="outputs/rtr_gs/tensoir/armadillo")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--method-name", default="rtr_gs_reproduction")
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

    method_scores: dict[str, float | str | int] = {"object": args.object}
    if "psnr_pbr" in eval_metrics:
        method_scores["nvs_psnr"] = eval_metrics["psnr_pbr"]
        method_scores["nvs_ssim"] = eval_metrics.get("ssim_pbr", 0.0)
        method_scores["nvs_lpips"] = eval_metrics.get("lpips_pbr", 0.0)
    elif "psnr" in eval_metrics:
        method_scores["nvs_psnr"] = eval_metrics["psnr"]
        method_scores["nvs_ssim"] = eval_metrics.get("ssim", 0.0)
        method_scores["nvs_lpips"] = eval_metrics.get("lpips", 0.0)

    valid_relight = [m for m in relight_metrics if "psnr_pbr" in m]
    if valid_relight:
        method_scores["relighting_psnr"] = mean(m["psnr_pbr"] for m in valid_relight)
        method_scores["relighting_ssim"] = mean(m.get("ssim_pbr", 0.0) for m in valid_relight)
        method_scores["relighting_lpips"] = mean(m.get("lpips_pbr", 0.0) for m in valid_relight)
        method_scores["relighting_envmaps"] = len(valid_relight)

    if args.stage1_iters is not None:
        method_scores["stage1_iterations"] = args.stage1_iters
    if args.stage2_iters is not None:
        method_scores["stage2_total_iterations"] = args.stage2_iters

    if "nvs_psnr" not in method_scores and "relighting_psnr" not in method_scores:
        raise SystemExit(f"No usable metrics found under {run_root}")

    scores = {
        "experiments": {
            "tensoir_single_object_nvs": {
                "results": {
                    args.method_name: {
                        k: v
                        for k, v in method_scores.items()
                        if k
                        in {
                            "object",
                            "nvs_psnr",
                            "nvs_ssim",
                            "nvs_lpips",
                            "stage1_iterations",
                            "stage2_total_iterations",
                        }
                    }
                }
            }
        }
    }
    if "relighting_psnr" in method_scores:
        scores["experiments"]["tensoir_single_object_relighting"] = {
            "results": {
                args.method_name: {
                    k: v
                    for k, v in method_scores.items()
                    if k
                    in {
                        "object",
                        "relighting_psnr",
                        "relighting_ssim",
                        "relighting_lpips",
                        "relighting_envmaps",
                        "stage1_iterations",
                        "stage2_total_iterations",
                    }
                }
            }
        }

    output = Path(args.scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
