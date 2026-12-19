"""Render the gym's output images from a trained RTR-GS checkpoint.

For every test pose in transforms_render.json and every requested condition
this writes <out_dir>/<condition>/<view_id>.png:

  * condition "capture": the physically based (PBR) render under the
    illumination recovered during training (novel-view synthesis, as in
    render_and_eval.py);
  * any other condition: the PBR render relit with the HDR environment map
    <envmap_dir>/<condition>.hdr, following eval_relighting_tensorIR.py
    (map -> 256^2 cubemap, baked visibility, no indirect term).

No ground-truth image of any test view is read, and no albedo rescaling is
applied here: the evaluator resolves the albedo/illumination scale ambiguity
itself. Images are written at the training resolution (canonical rays).
"""

import json
import os
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render_fn_dict
from pbr import CubemapLight, get_brdf_lut
from scene import GaussianModel, Scene
from scene.cameras import Camera
from scene.transfer_mlp import TransferMLP
from utils.graphics_utils import focal2fov, fov2focal, latlong_to_cubemap, read_hdr

ALL_CONDITIONS = "capture,bridge,city,courtyard,fireplace,forest,night,snow,sunset_120,sunset_240"


def load_envmap(path):
    if path.lower().endswith(".hdr"):
        img = read_hdr(path)
    else:  # LDR preview maps (kept only for comparison runs)
        img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return img[..., :3].astype(np.float32)


def save_png(img_chw, path):
    arr = (img_chw.clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(arr).save(path)


if __name__ == "__main__":
    parser = ArgumentParser(description="Render RTR-GS outputs for the gym evaluator")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("-c", "--checkpoint", type=str, required=True)
    parser.add_argument("-t", "--type", choices=["render_ref", "render_ref_pbr", "render_ref_fast"], default="render_ref_pbr")
    parser.add_argument("--occlusion_path", type=str, required=True)
    parser.add_argument("--envmap_dir", type=str, required=True)
    parser.add_argument("--envmap_ext", type=str, default=".hdr")
    parser.add_argument("--render_spec", type=str, required=True)
    parser.add_argument("--conditions", type=str, default=ALL_CONDITIONS)
    parser.add_argument("--out_dir", type=str, required=True)
    args = get_combined_args(parser)
    dataset = model.extract(args)
    pipe = pipeline.extract(args)

    gaussians = GaussianModel(model.sh_degree, render_type=args.type)
    iteration = gaussians.create_from_ckpt(args.checkpoint, restore_optimizer=False)
    gaussians.base_color_scale = torch.ones(3, dtype=torch.float32, device="cuda")

    transfer_net = None
    if pipe.compute_with_prt:
        transfer_net = TransferMLP(sh_degree=gaussians.max_sh_degree, features_n=gaussians.n_featres)
        tn_ckpt = os.path.join(os.path.dirname(args.checkpoint), "transfer_net_" + os.path.basename(args.checkpoint))
        if not os.path.exists(tn_ckpt):
            raise FileNotFoundError(tn_ckpt)
        transfer_net.create_from_ckpt(tn_ckpt)

    occlusion_volumes = torch.load(args.occlusion_path)
    bound = occlusion_volumes["bound"]
    aabb = torch.tensor([-bound, -bound, -bound, bound, bound, bound]).cuda()
    scene = Scene(dataset, gaussians)
    canonical_rays = scene.get_canonical_rays()
    train_cam = scene.getTrainCameras()[0]
    H, W = int(train_cam.image_height), int(train_cam.image_width)
    brdf_lut = get_brdf_lut().cuda()

    def load_light(prefix):
        light = CubemapLight(base_res=128).cuda()
        path = os.path.join(os.path.dirname(args.checkpoint), prefix + os.path.basename(args.checkpoint))
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        light.create_from_ckpt(path, restore_optimizer=True)
        light.build_mips()
        light.eval()
        return light

    train_cubemap = load_light("cubemap_")
    train_refmap = load_light("refmap_") if pipe.ref_map else None

    with open(args.render_spec) as fh:
        spec = json.load(fh)
    fovx = spec["camera_angle_x"]
    fovy = focal2fov(fov2focal(fovx, W), H)

    cameras = []
    for frame in spec["frames"]:
        c2w = np.array(frame["transform_matrix"])
        c2w[:3, 1:3] *= -1  # Blender/OpenGL -> COLMAP camera axes
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3])
        T = w2c[:3, 3]
        cam = Camera(colmap_id=0, R=R, T=T, FoVx=fovx, FoVy=fovy, fx=None, fy=None, cx=None, cy=None,
                     image=torch.zeros(3, H, W), image_name=frame["view_id"], uid=0)
        cameras.append((frame["view_id"], cam))

    bg = 1 if dataset.white_background else 0
    background = torch.tensor([bg, bg, bg], dtype=torch.float32, device="cuda")
    render_fn = render_fn_dict[args.type]

    for condition in [c.strip() for c in args.conditions.split(",") if c.strip()]:
        out = os.path.join(args.out_dir, condition)
        os.makedirs(out, exist_ok=True)
        if condition == "capture":
            pipe.relight = False
            cubemap, refmap, relight = train_cubemap, train_refmap, False
        else:
            pipe.relight = True
            hdri = torch.from_numpy(load_envmap(os.path.join(args.envmap_dir, condition + args.envmap_ext))).cuda()
            cubemap = CubemapLight(base_res=256).cuda()
            cubemap.base.data = latlong_to_cubemap(hdri, [256, 256])
            cubemap.build_mips()
            cubemap.eval()
            cubemap.build_sh(3)
            refmap, relight = cubemap, True

        dict_params = {
            "transfer_net": transfer_net,
            "occlusion_volumes": occlusion_volumes,
            "aabb": aabb,
            "cubemap": cubemap,
            "refmap": refmap,
            "brdf_lut": brdf_lut,
            "canonical_rays": canonical_rays,
            "iteration": iteration,
            "relight": relight,
        }
        for view_id, cam in tqdm(cameras, desc=condition, leave=False):
            with torch.no_grad():
                pkg = render_fn(viewpoint_camera=cam, pc=gaussians, pipe=pipe, bg_color=background,
                                is_training=False, dict_params=dict_params)
            save_png(pkg["pbr"], os.path.join(out, f"{view_id}.png"))
        print(f"rendered {condition}: {len(cameras)} views -> {out}", flush=True)
