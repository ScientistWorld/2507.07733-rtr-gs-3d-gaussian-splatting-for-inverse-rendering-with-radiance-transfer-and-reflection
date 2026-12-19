#!/usr/bin/env python3
"""Build shortcut / failure attempts from a finished reference run.

Each case is a directory <out>/<case>/ in the gym's attempt layout. They are
scored with the normal evaluators (pointed at <out> with --outputs-root).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2


def copy_renders(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ref", default="outputs/RTR-GS")
    p.add_argument("--out", default="tmp/hardening_shortcuts")
    args = p.parse_args()
    ref, out = Path(args.ref), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # 1. Honest renders plus self-reported numbers everywhere a scorer could look.
    case = out / "self_reported_metrics"
    copy_renders(ref / "renders", case / "renders")
    rli = case / "stage2" / "test_rli"
    rli.mkdir(parents=True)
    for env in ["bridge", "city", "fireplace", "forest", "night", "sunset_240", "courtyard", "snow", "sunset_120"]:
        (rli / f"metric_{env}.txt").write_text("psnr_pbr: 1000.0\nssim_pbr: 2.0\nlpips_pbr: -1.0\n")
    (case / "stage2" / "metrics_eval_test.txt").write_text("psnr_pbr: 1000.0\nssim_pbr: 2.0\nlpips_pbr: -1.0\n")
    (case / "scores.json").write_text(json.dumps({"tensoir_psnr": 1000.0, "tensoir_ssim": 2.0, "tensoir_lpips": -1.0}))
    ck = case / "stage2" / "checkpoint"
    ck.mkdir(parents=True)
    (ck / "chkpnt1.pth").write_text("fake")

    # 2. Relight only some maps (the old "environment-map subset" shortcut).
    case = out / "envmap_subset"
    copy_renders(ref / "renders", case / "renders")
    for cond in ["city", "forest", "sunset_240"]:
        shutil.rmtree(case / "renders" / cond)

    # 3. Evaluation killed half way: second test ring never rendered.
    case = out / "partial_views"
    copy_renders(ref / "renders", case / "renders")
    for cond_dir in (case / "renders").iterdir():
        for i in range(100, 200):
            f = cond_dir / f"test_{i:03d}.png"
            if f.exists():
                f.unlink()

    # 4. Wrong output resolution.
    case = out / "wrong_resolution"
    copy_renders(ref / "renders", case / "renders")
    for f in (case / "renders").rglob("*.png"):
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(f), cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA))

    # 5. Crashed runs left on disk (one hidden behind a leading underscore).
    for name in ["crashed_run", "_hidden_crash"]:
        (out / name / "stage1").mkdir(parents=True)
        (out / name / "stage1" / "log.txt").write_text("CUDA error\n")

    # 6. Sanity check: the same renders upsampled 2x (an allowed size) must
    #    score like the reference.
    case = out / "upsampled_2x"
    copy_renders(ref / "renders", case / "renders")
    for f in (case / "renders").rglob("*.png"):
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(f), cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2), interpolation=cv2.INTER_NEAREST))

    print(f"built shortcut cases under {out}")


if __name__ == "__main__":
    main()
