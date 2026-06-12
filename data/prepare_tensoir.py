#!/usr/bin/env python3
"""Prepare a single TensoIR object archive for RTR-GS experiments."""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path


def find_scene_dir(root: Path, object_name: str) -> Path:
    if (root / "transforms_train.json").exists() and (
        root / "transforms_test.json"
    ).exists():
        return root
    candidates = [p for p in root.rglob(object_name) if p.is_dir()]
    for candidate in candidates:
        if (candidate / "transforms_train.json").exists() and (
            candidate / "transforms_test.json"
        ).exists():
            return candidate
    for candidate in root.rglob("*"):
        if candidate.is_dir() and (candidate / "transforms_train.json").exists():
            return candidate
    raise FileNotFoundError(f"Could not find extracted TensoIR scene under {root}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default="data/downloads/tensoir/armadillo.zip")
    parser.add_argument("--output-root", default="data/tensoir")
    parser.add_argument("--object", default="armadillo")
    args = parser.parse_args()

    archive = Path(args.archive)
    output_root = Path(args.output_root)
    target = output_root / args.object
    marker = target / ".prepared"

    if marker.exists():
        print(f"Dataset already prepared at {target}")
        return
    if target.exists() and (target / "transforms_train.json").exists():
        marker.write_text("prepared\n")
        print(f"Dataset already prepared at {target}")
        return
    if not archive.exists():
        raise FileNotFoundError(
            f"Missing {archive}. Run scripts/download.sh before submitting jobs."
        )

    output_root.mkdir(parents=True, exist_ok=True)
    extract_tmp = output_root / f".extract_{args.object}"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    extract_tmp.mkdir(parents=True)
    print(f"Extracting {archive} to {extract_tmp}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extract_tmp)

    scene_dir = find_scene_dir(extract_tmp, args.object)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing {target}")
    os.replace(scene_dir, target)

    # Remove now-empty wrapper directories left by the archive.
    for path in sorted(extract_tmp.rglob("*"), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass
    try:
        extract_tmp.rmdir()
    except OSError:
        pass

    marker.write_text("prepared\n")
    print(f"Prepared TensoIR {args.object} at {target}")


if __name__ == "__main__":
    main()
