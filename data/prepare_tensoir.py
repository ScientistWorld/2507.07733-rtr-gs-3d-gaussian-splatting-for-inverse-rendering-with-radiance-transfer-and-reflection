#!/usr/bin/env python3
"""Extract the method-visible part of the TensoIR armadillo scene.

Only standard-library modules are used so this runs on any node.

What a method may see (written under data/downloads/tensoir/armadillo/):
  * the 100 training views (capture light only, rgba.png) and the 10 val views
  * transforms_train.json / transforms_val.json
  * transforms_test.json  -> only the 50 *visible* test views (with images)
  * transforms_render.json -> camera poses of all 200 test views (no images);
    a method renders every pose listed here
  * for the visible test views: rgba.png (capture light) and the relit images
    under the visible-slice environment maps (courtyard, snow, sunset_120)

What is NOT extracted: relit images for any other map, any image of the 150
held-out test views, albedo / normal / material images of any view, and the
relit images of the training views. Those stay inside the archive, which
scripts/download.sh keeps under eval/test/downloads/.

Environment maps (data/downloads/envmaps/<name>.hdr) are extracted from the
public TensoIR environment-map archive. The capture light itself (sunset.hdr /
sunset_000.hdr) is not extracted: it is unknown in this task.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

# Visible test views: a 90-degree azimuth arc on each of the two test rings.
VISIBLE_TEST_IDS = [f"test_{i:03d}" for i in list(range(0, 25)) + list(range(100, 125))]
VISIBLE_RELIGHT_MAPS = ["courtyard", "snow", "sunset_120"]

# Every map a method must be able to render with (visible and held-out).
ENVMAPS_1K = ["bridge", "city", "courtyard", "fireplace", "forest", "night", "snow"]
ENVMAPS_2K = ["sunset_120", "sunset_240"]

PREPARED_VERSION = "visible-split-v2"


def find_prefix(names: list[str]) -> str:
    for name in names:
        if name.endswith("transforms_train.json"):
            return name[: -len("transforms_train.json")]
    raise FileNotFoundError("transforms_train.json not found in archive")


def extract_member(zf: zipfile.ZipFile, member: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member) as src, open(dest, "wb") as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)


def prepare_scene(archive: Path, target: Path) -> None:
    marker = target / ".prepared"
    if marker.exists() and marker.read_text().strip() == PREPARED_VERSION:
        print(f"Visible TensoIR data already prepared at {target}")
        return
    if not archive.exists():
        raise FileNotFoundError(f"Missing {archive}. Run scripts/download.sh first.")

    if target.exists():
        shutil.rmtree(target)
    tmp = target.with_name(target.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        prefix = find_prefix(names)
        present = set(names)

        def load_json(rel: str) -> dict:
            with zf.open(prefix + rel) as fh:
                return json.load(fh)

        train = load_json("transforms_train.json")
        val = load_json("transforms_val.json")
        test = load_json("transforms_test.json")

        # Training / validation views: capture-light image only.
        for split in (train, val):
            for frame in split["frames"]:
                rel = frame["file_path"].lstrip("./") + ".png"
                extract_member(zf, prefix + rel, tmp / rel)
        (tmp / "transforms_train.json").write_text(json.dumps(train, indent=2))
        (tmp / "transforms_val.json").write_text(json.dumps(val, indent=2))

        # Poses of all test views (no images): what a method has to render.
        render_frames = []
        visible_frames = []
        for frame in test["frames"]:
            view_id = frame["file_path"].lstrip("./").split("/")[0]
            render_frames.append({
                "view_id": view_id,
                "file_path": frame["file_path"],
                "transform_matrix": frame["transform_matrix"],
            })
            if view_id in VISIBLE_TEST_IDS:
                visible_frames.append(frame)
        render_spec = {
            "camera_angle_x": test["camera_angle_x"],
            "width": 800,
            "height": 800,
            "frames": render_frames,
        }
        (tmp / "transforms_render.json").write_text(json.dumps(render_spec, indent=2))
        visible = dict(test)
        visible["frames"] = visible_frames
        (tmp / "transforms_test.json").write_text(json.dumps(visible, indent=2))

        # Visible test views: capture-light image + visible-slice relit images.
        for view_id in VISIBLE_TEST_IDS:
            for suffix in [""] + [f"_{m}" for m in VISIBLE_RELIGHT_MAPS]:
                rel = f"{view_id}/rgba{suffix}.png"
                if prefix + rel not in present:
                    raise FileNotFoundError(f"{rel} missing from {archive}")
                extract_member(zf, prefix + rel, tmp / rel)

    (tmp / ".prepared").write_text(PREPARED_VERSION + "\n")
    tmp.rename(target)
    print(f"Prepared visible TensoIR data at {target}")


def prepare_envmaps(archive: Path, target: Path) -> None:
    wanted = {f"high_res_envmaps_1k/{n}.hdr": n for n in ENVMAPS_1K}
    wanted.update({f"high_res_envmaps_2k/{n}.hdr": n for n in ENVMAPS_2K})
    if all((target / f"{n}.hdr").exists() for n in wanted.values()):
        print(f"Environment maps already prepared at {target}")
        return
    if not archive.exists():
        raise FileNotFoundError(f"Missing {archive}. Run scripts/download.sh first.")
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        by_suffix = {}
        for name in zf.namelist():
            for suffix in wanted:
                if name.endswith(suffix):
                    by_suffix[suffix] = name
        for suffix, envname in wanted.items():
            if suffix not in by_suffix:
                raise FileNotFoundError(f"{suffix} missing from {archive}")
            extract_member(zf, by_suffix[suffix], target / f"{envname}.hdr")
    print(f"Prepared environment maps at {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default="eval/test/downloads/armadillo.zip")
    parser.add_argument("--output", default="data/downloads/tensoir/armadillo")
    parser.add_argument("--envmap-archive", default="data/downloads/envmaps/tensoir_envmaps.zip")
    parser.add_argument("--envmap-output", default="data/downloads/envmaps")
    parser.add_argument("--skip-scene", action="store_true")
    args = parser.parse_args()

    if not args.skip_scene:
        prepare_scene(Path(args.archive), Path(args.output))
    prepare_envmaps(Path(args.envmap_archive), Path(args.envmap_output))


if __name__ == "__main__":
    main()
