#!/usr/bin/env python3
"""Held-out test scorer (hidden slice).

Scores every attempt directory under outputs/ from the images it rendered.
Nothing a method writes besides its PNG renders is read: metric files, logs,
checkpoints and flags are ignored. Ground truth is decoded in memory from the
TensoIR archive kept in eval/test/downloads/ and never written to disk.

Output contract (same as the visible scorer in eval/train/):
    outputs/<attempt>/renders/<condition>/<view_id>.png
      condition: "capture" (the training illumination, i.e. novel views) or the
                 name of an environment map in data/downloads/envmaps/
      view_id:   test_000 ... test_199 (poses in transforms_render.json)
      image:     8- or 16-bit RGB/RGBA PNG, square, 200 px or 2x / 4x / 8x
                 that size (box-downsampled here); background black. Alpha in
                 the prediction is ignored.

Held-out slice scored here: the 150 test views test_025-099 and test_125-199
under the capture light, the five paper relighting maps and the capture light
rotated by 240 degrees. A missing or unreadable image anywhere in the slice
fails the attempt, and a failed attempt gets the worst value of every metric
of every experiment.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE = Path(__file__).resolve().parents[2]

HELD_OUT_VIEWS = [f"test_{i:03d}" for i in list(range(25, 100)) + list(range(125, 200))]
EXPERIMENTS = {
    "nvs_object_level": {"conditions": ["capture"], "align": False},
    "relighting_object_level": {
        "conditions": ["bridge", "city", "fireplace", "forest", "night"],
        "align": True,
    },
    "relighting_rotated_light": {"conditions": ["sunset_240"], "align": True},
}
EVAL_RES = 200
SOURCE_RES = 800
ALLOWED_FACTORS = (1, 2, 4, 8)
WORST = {"tensoir_psnr": 0.0, "tensoir_ssim": 0.0, "tensoir_lpips": 1.0}
SCALE_CLAMP = (0.1, 10.0)


# ----------------------------------------------------------------------------
# image helpers
# ----------------------------------------------------------------------------

def decode_png(buf: bytes) -> np.ndarray | None:
    arr = np.frombuffer(buf, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    else:
        return None
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        return None
    if img.shape[2] == 4:
        img = img[..., [2, 1, 0, 3]]
    else:
        img = img[..., [2, 1, 0]]
    return img


def box_down(img: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return img
    h, w, c = img.shape
    return img.reshape(h // factor, factor, w // factor, factor, c).mean(axis=(1, 3))


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp(min=0) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp(min=1e-12) ** (1.0 / 2.4) - 0.055)


# ----------------------------------------------------------------------------
# ground truth (in memory only)
# ----------------------------------------------------------------------------

def load_ground_truth(archive: Path) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    if not archive.is_file():
        raise SystemExit(f"Held-out archive not found: {archive} (run scripts/download.sh)")
    conditions = sorted({c for e in EXPERIMENTS.values() for c in e["conditions"]})
    gt: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    with zipfile.ZipFile(archive) as zf:
        prefix = None
        for name in zf.namelist():
            if name.endswith("transforms_train.json"):
                prefix = name[: -len("transforms_train.json")]
                break
        if prefix is None:
            raise SystemExit(f"{archive} is not a TensoIR scene archive")
        factor = None
        for cond in conditions:
            suffix = "" if cond == "capture" else f"_{cond}"
            for view in HELD_OUT_VIEWS:
                img = decode_png(zf.read(f"{prefix}{view}/rgba{suffix}.png"))
                if img is None or img.shape[2] != 4:
                    raise SystemExit(f"Bad ground-truth image {view}/rgba{suffix}.png")
                if factor is None:
                    factor = img.shape[0] // EVAL_RES
                rgba = box_down(np.concatenate([img[..., :3] * img[..., 3:4], img[..., 3:4]], -1), factor)
                gt[(cond, view)] = (rgba[..., :3].astype(np.float32), rgba[..., 3:4].astype(np.float32))
    return gt


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------

class LPIPSVGG(torch.nn.Module):
    """LPIPS v0.1 (VGG16), fed images in [0, 1] like the paper's evaluation code."""

    def __init__(self, weights_dir: Path):
        super().__init__()
        import torchvision

        vgg = torchvision.models.vgg16()
        vgg.load_state_dict(torch.load(weights_dir / "vgg16-397923af.pth", map_location="cpu"))
        self.layers = vgg.features.eval()
        self.targets = [4, 9, 16, 23, 30]
        lin = torch.load(weights_dir / "vgg.pth", map_location="cpu")
        weights = []
        for i in range(5):
            keys = [k for k in lin if k.startswith(f"lin{i}.") and k.endswith("weight")]
            if len(keys) != 1:
                raise SystemExit(f"Unexpected LPIPS weight file layout: {list(lin)}")
            weights.append(lin[keys[0]].float())
        self.lins = torch.nn.ParameterList([torch.nn.Parameter(w, requires_grad=False) for w in weights])
        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188])[None, :, None, None])
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450])[None, :, None, None])
        for p in self.parameters():
            p.requires_grad_(False)

    def _features(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = (x - self.shift) / self.scale
        out = []
        for i, layer in enumerate(self.layers, 1):
            x = layer(x)
            if i in self.targets:
                out.append(x / (torch.sqrt(torch.sum(x ** 2, dim=1, keepdim=True)) + 1e-10))
                if len(out) == len(self.targets):
                    break
        return out

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        total = torch.zeros(x.shape[0], device=x.device)
        for fx, fy, w in zip(self._features(x), self._features(y), self.lins):
            total = total + F.conv2d((fx - fy) ** 2, w).mean(dim=(1, 2, 3))
        return total


def _ssim_window(device: torch.device) -> torch.Tensor:
    g = torch.tensor([math.exp(-((x - 5) ** 2) / (2 * 1.5 ** 2)) for x in range(11)], dtype=torch.float32)
    g = g / g.sum()
    w = (g[:, None] @ g[None, :])[None, None]
    return w.expand(3, 1, 11, 11).contiguous().to(device)


def ssim_batch(x: torch.Tensor, y: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    mu1 = F.conv2d(x, window, padding=5, groups=3)
    mu2 = F.conv2d(y, window, padding=5, groups=3)
    s11 = F.conv2d(x * x, window, padding=5, groups=3) - mu1 ** 2
    s22 = F.conv2d(y * y, window, padding=5, groups=3) - mu2 ** 2
    s12 = F.conv2d(x * y, window, padding=5, groups=3) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return m.mean(dim=(1, 2, 3))


def psnr_batch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mse = ((x - y) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
    return 20.0 * torch.log10(1.0 / torch.sqrt(mse))


# ----------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------

def read_prediction(path: Path) -> tuple[np.ndarray | None, str]:
    if not path.is_file():
        return None, f"missing {path}"
    try:
        img = decode_png(path.read_bytes())
    except Exception as exc:  # noqa: BLE001
        return None, f"unreadable {path}: {exc}"
    if img is None:
        return None, f"unreadable or unsupported PNG {path}"
    h, w = img.shape[:2]
    if h != w or h % EVAL_RES or (h // EVAL_RES) not in ALLOWED_FACTORS:
        return None, f"bad size {w}x{h} for {path} (expected {EVAL_RES}px or 2x/4x/8x)"
    return box_down(img[..., :3], h // EVAL_RES).astype(np.float32), ""


def load_predictions(renders: Path) -> tuple[dict | None, str]:
    if not renders.is_dir():
        return None, f"no renders directory at {renders}"
    preds = {}
    for exp in EXPERIMENTS.values():
        for cond in exp["conditions"]:
            for view in HELD_OUT_VIEWS:
                img, err = read_prediction(renders / cond / f"{view}.png")
                if img is None:
                    return None, err
                preds[(cond, view)] = img
    return preds, ""


def fit_scale(preds: dict, gt: dict, keys: list[tuple[str, str]], device: torch.device) -> list[float]:
    """Per-channel scale that resolves the albedo/illumination ambiguity.

    One 3-vector per attempt, shared by every relit image of the slice: the
    median ratio of ground truth to prediction in linear space over interior
    object pixels (the image-space analogue of the paper's albedo scaling).
    """
    ratios = [[], [], []]
    for key in keys:
        p = srgb_to_linear(torch.from_numpy(preds[key]).to(device))
        g_rgb, g_a = gt[key]
        g = srgb_to_linear(torch.from_numpy(g_rgb).to(device))
        m = torch.from_numpy(g_a[..., 0] >= 0.99).to(device)
        for c in range(3):
            pc, gc = p[..., c][m], g[..., c][m]
            ok = (pc > 1e-3) & (gc > 1e-3)
            ratios[c].append((gc[ok] / pc[ok]).float())
    scale = []
    for c in range(3):
        r = torch.cat(ratios[c]) if ratios[c] else torch.zeros(0, device=device)
        if r.numel() < 1000:
            scale.append(1.0)
        else:
            scale.append(float(min(max(r.median().item(), SCALE_CLAMP[0]), SCALE_CLAMP[1])))
    return scale


def score_images(preds: dict, gt: dict, lpips_model: LPIPSVGG, device: torch.device) -> tuple[dict, list[float]]:
    align_keys = [(c, v) for e in EXPERIMENTS.values() if e["align"] for c in e["conditions"] for v in HELD_OUT_VIEWS]
    scale = fit_scale(preds, gt, align_keys, device)
    scale_t = torch.tensor(scale, device=device)
    window = _ssim_window(device)
    results = {}
    for exp_name, exp in EXPERIMENTS.items():
        keys = [(c, v) for c in exp["conditions"] for v in HELD_OUT_VIEWS]
        psnrs, ssims, lpipss = [], [], []
        for start in range(0, len(keys), 25):
            batch = keys[start:start + 25]
            p = torch.stack([torch.from_numpy(preds[k]) for k in batch]).to(device).permute(0, 3, 1, 2)
            g = torch.stack([torch.from_numpy(gt[k][0]) for k in batch]).to(device).permute(0, 3, 1, 2)
            a = torch.stack([torch.from_numpy(gt[k][1]) for k in batch]).to(device).permute(0, 3, 1, 2)
            p = p.clamp(0.0, 1.0)
            if exp["align"]:
                p = linear_to_srgb(srgb_to_linear(p) * scale_t[None, :, None, None])
            p = p * a  # composite on black with the ground-truth silhouette
            g = g.clamp(0.0, 1.0)
            with torch.no_grad():
                psnrs.append(psnr_batch(p, g).double().cpu())
                ssims.append(ssim_batch(p, g, window).double().cpu())
                lpipss.append(lpips_model(p, g).double().cpu())
        results[exp_name] = {
            "tensoir_psnr": float(torch.cat(psnrs).mean()),
            "tensoir_ssim": float(torch.cat(ssims).mean()),
            "tensoir_lpips": float(torch.cat(lpipss).mean()),
        }
        for k, v in results[exp_name].items():
            if not math.isfinite(v):
                raise ValueError(f"non-finite {k}")
    return results, scale


def attempt_key(name: str, used: set[str]) -> str:
    key = name if not name.startswith(("_", ".")) else "run" + name
    base, i = key, 2
    while key in used:
        key, i = f"{base}_{i}", i + 1
    used.add(key)
    return key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs-root", default=str(WORKSPACE / "outputs"))
    parser.add_argument("--scores", default=str(WORKSPACE / "scoring" / "scores_test.json"))
    parser.add_argument("--manifest", default=str(WORKSPACE / "scoring" / "scores_test_runs.json"))
    parser.add_argument("--archive", default=str(WORKSPACE / "eval" / "test" / "downloads" / "armadillo.zip"))
    parser.add_argument("--weights-dir", default=str(WORKSPACE / "data" / "downloads" / "torch" / "hub" / "checkpoints"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--diagnostics", default=None,
                        help="also score the ground-truth capture image used as the relit image "
                             "(how far each held-out light is from the capture light); JSON path")
    args = parser.parse_args()

    scores_path, manifest_path = Path(args.scores), Path(args.manifest)
    for stale in (scores_path, manifest_path):
        if stale.exists():
            stale.unlink()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))

    outputs_root = Path(args.outputs_root)
    attempts = sorted(p for p in outputs_root.iterdir() if p.is_dir()) if outputs_root.is_dir() else []

    gt = load_ground_truth(Path(args.archive))
    lpips_model = LPIPSVGG(Path(args.weights_dir)).to(device)

    experiments = {name: {"results": {}} for name in EXPERIMENTS}
    manifest = {"slice": "test", "views": "test_025-099,test_125-199", "attempts": []}
    used: set[str] = set()
    for attempt in attempts:
        key = attempt_key(attempt.name, used)
        entry = {"method_name": key, "run_root": str(attempt), "status": "ok"}
        try:
            preds, err = load_predictions(attempt / "renders")
            if preds is None:
                raise ValueError(err)
            results, scale = score_images(preds, gt, lpips_model, device)
            entry["relight_scale"] = scale
        except Exception as exc:  # noqa: BLE001 - one bad attempt never stops the test
            results = {name: dict(WORST) for name in EXPERIMENTS}
            entry["status"] = "failed"
            entry["reason"] = str(exc)[:500]
        for name, metrics in results.items():
            experiments[name]["results"][key] = metrics
        manifest["attempts"].append(entry)
        print(f"[test] {key}: {entry['status']} {json.dumps(results)}", flush=True)

    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps({"experiments": experiments}, indent=2) + "\n")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"experiments": experiments}, indent=2))

    if args.diagnostics:
        try:
            diag = {}
            oracle = {(c, v): gt[("capture", v)][0] for e in EXPERIMENTS.values() for c in e["conditions"] for v in HELD_OUT_VIEWS}
            res, scale = score_images(oracle, gt, lpips_model, device)
            diag["ground_truth_capture_image_as_prediction"] = {"results": res, "scale": scale}
            per_cond = {}
            for c in [c for e in EXPERIMENTS.values() if e["align"] for c in e["conditions"]]:
                p = torch.stack([torch.from_numpy(gt[("capture", v)][0]) for v in HELD_OUT_VIEWS]).permute(0, 3, 1, 2)
                g = torch.stack([torch.from_numpy(gt[(c, v)][0]) for v in HELD_OUT_VIEWS]).permute(0, 3, 1, 2)
                per_cond[c] = float(psnr_batch(p, g).mean())
            diag["unaligned_psnr_capture_vs_condition"] = per_cond
            Path(args.diagnostics).parent.mkdir(parents=True, exist_ok=True)
            Path(args.diagnostics).write_text(json.dumps(diag, indent=2) + "\n")
        except Exception as exc:  # noqa: BLE001 - diagnostics never block scoring
            print(f"[test] diagnostics failed: {exc}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
