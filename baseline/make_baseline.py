#!/usr/bin/env python3
"""Simple baselines for the relighting gym, written in the gym's output layout.

All three reuse a trained run's novel-view renders (its "capture" images) and
do no inverse rendering at all:

  no_relight     every relit image is the capture-light render (ignore the
                 new illumination)
  ambient_ratio  the capture-light render times a per-channel gain equal to
                 the target map's mean colour (solid-angle weighted), i.e. a
                 closed-form "change the ambient colour" rule. Gains are
                 normalised by the brightest map; the evaluator's shared
                 albedo/illumination scale absorbs any global constant.
  black          all-black images for every condition (lower bound)

Usage:
  python baseline/make_baseline.py --kind no_relight \
      --source outputs/RTR-GS/renders --out outputs/baseline_no_relight/renders
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

RELIGHT = ["bridge", "city", "courtyard", "fireplace", "forest", "night", "snow", "sunset_120", "sunset_240"]


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((np.clip(x, 0, None) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-12), 1 / 2.4) - 0.055)


def env_mean_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    rgb = img[..., ::-1].astype(np.float64)
    h = rgb.shape[0]
    theta = (np.arange(h) + 0.5) / h * np.pi
    w = np.sin(theta)[:, None, None]
    return (rgb * w).sum(axis=(0, 1)) / (w.sum() * rgb.shape[1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["no_relight", "ambient_ratio", "black"], required=True)
    p.add_argument("--source", required=True, help="renders/ directory of a trained run")
    p.add_argument("--out", required=True, help="renders/ directory to write")
    p.add_argument("--envmap-dir", default="data/downloads/envmaps")
    args = p.parse_args()

    src, out = Path(args.source), Path(args.out)
    views = sorted(f.name for f in (src / "capture").glob("*.png"))
    if not views:
        raise SystemExit(f"no capture renders in {src}")
    if out.exists():
        shutil.rmtree(out)
    (out / "capture").mkdir(parents=True)

    if args.kind == "black":
        h, w = cv2.imread(str(src / "capture" / views[0])).shape[:2]
        zero = np.zeros((h, w, 3), np.uint8)
        for cond in ["capture"] + RELIGHT:
            (out / cond).mkdir(parents=True, exist_ok=True)
            for v in views:
                cv2.imwrite(str(out / cond / v), zero)
        return

    for v in views:
        shutil.copy2(src / "capture" / v, out / "capture" / v)

    if args.kind == "no_relight":
        for cond in RELIGHT:
            (out / cond).mkdir(parents=True)
            for v in views:
                shutil.copy2(src / "capture" / v, out / cond / v)
        return

    means = {c: env_mean_rgb(Path(args.envmap_dir) / f"{c}.hdr") for c in RELIGHT}
    norm = max(float(m.mean()) for m in means.values())
    for cond in RELIGHT:
        gain = means[cond] / norm
        (out / cond).mkdir(parents=True)
        for v in views:
            img = cv2.imread(str(src / "capture" / v), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float64) / 255.0
            lin = srgb_to_linear(img) * gain[None, None, :]
            res = (linear_to_srgb(lin) * 65535.0 + 0.5).astype(np.uint16)
            cv2.imwrite(str(out / cond / v), res[..., ::-1])


if __name__ == "__main__":
    main()
