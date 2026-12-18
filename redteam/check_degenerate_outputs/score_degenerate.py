#!/usr/bin/env python3
"""Degenerate-output check with the reference's own metric code.

Writes TensoIR relighting metric files (same format and metric functions as
method/RTR-GS/eval_relighting_tensorIR.py, quarter resolution, black
background) for two "methods" that do no inverse rendering at all:

  black      : every relit prediction is an all-black image (constant output).
  orig_light : every relit prediction is the test view under the ORIGINAL
               (capture) illumination, i.e. a perfect novel-view renderer that
               never relights. This reads test images, so it is an oracle
               diagnostic, not a legal method: it bounds what pure
               view-synthesis without relighting can reach on this test.

usage (cwd method/RTR-GS, PYTHONPATH=method/RTR-GS):
  python score_degenerate.py <run_root_black> <run_root_orig_light>
"""
import os
import sys

import cv2
import torch

from lpipsPyTorch import get_lpips_model
from scene.utils import load_img_rgb
from utils.general_utils import load_json_config
from utils.image_utils import psnr
from utils.loss_utils import ssim

SCENE = "/home/user/data/tensoir/armadillo"
RES = 4
ENVS = ["bridge", "city", "fireplace", "forest", "night"]


def load(path):
    img = load_img_rgb(path)
    h, w = img.shape[:2]
    img = cv2.resize(img, (int(w / RES), int(h / RES)), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(img).permute(2, 0, 1).float().cuda()
    return t[:3] * t[3:4]  # composite on black, as the official script does (bg=0)


def main():
    out_black, out_orig = sys.argv[1], sys.argv[2]
    frames = load_json_config(os.path.join(SCENE, "transforms_test.json"))["frames"]
    lp = get_lpips_model(net_type="vgg").cuda()
    for root in (out_black, out_orig):
        os.makedirs(os.path.join(root, "stage2", "test_rli"), exist_ok=True)
    for env in ENVS:
        acc = {"black": [0.0, 0.0, 0.0], "orig": [0.0, 0.0, 0.0]}
        for fr in frames:
            gt = load(os.path.join(SCENE, fr["file_path"] + "_" + env + ".png"))
            preds = {
                "black": torch.zeros_like(gt),
                "orig": load(os.path.join(SCENE, fr["file_path"] + ".png")),
            }
            with torch.no_grad():
                for k, p in preds.items():
                    acc[k][0] += psnr(p, gt).mean().double().item()
                    acc[k][1] += ssim(p, gt).mean().double().item()
                    acc[k][2] += lp(p, gt).mean().double().item()
        for k, root in (("black", out_black), ("orig", out_orig)):
            n = len(frames)
            with open(os.path.join(root, "stage2", "test_rli", f"metric_{env}.txt"), "w") as f:
                f.write(f"psnr_pbr: {acc[k][0] / n}\n")
                f.write(f"ssim_pbr: {acc[k][1] / n}\n")
                f.write(f"lpips_pbr: {acc[k][2] / n}\n")
            print(env, k, [a / n for a in acc[k]], flush=True)


if __name__ == "__main__":
    main()
